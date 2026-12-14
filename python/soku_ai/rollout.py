"""One persistent sampler process per owned game slot. No per-tick IPC to the learner.

Phase 9 (v8) upgrades:
- Full v8 support (FrameTracker, actor_step/actor_heads, EGO-conditioned hold head,
  v8_mode act/log_prob, expose_opp_cards, interruptible hold_durations=(1,2,3,4), infer_elo).
- P0 #3 exact active/alive/boundary masking & true_round_start resets (zero dead-frame leakage).
- Phase A Learner-Hoisted Critic + Anchor: skips worker-side critic & anchor forwards, returns
  `hidden_next`, exact non-mutating post-step `bootstrap_h_T`/`bootstrap_critic` (P1 #10),
  and `reset_anchor_start` for persistent learner-side `anchor_h[W, d]`.
- Phase B Lazy Standby Double-Buffer: boots next BO3 in background on `standby_worker` once
  the active BO3 reaches match-point (`max_wins >= 1` or `steps >= 5000`), swaps in <5ms,
  and exposes `pause_standby()` / `resume_standby()` returning the guaranteed-free worker ID
  for concurrent zero-restart evaluation.
- Production-parity opponent inference via `InferenceSpec.from_checkpoint(ck)` (v4 T=0.7 +
  guard_gate=0.35 + far_a_floor; v8 native contract), while preserving legacy fv<=7 behavior.
"""
from dataclasses import dataclass
import inspect
import random
import sys
import threading
import time

import numpy as np
import torch
from .env import (
    HOLD_DURATIONS_V8,
    HeadlessBattleEnv,
    InputDelay,
    draw_pool_deck,
    is_active_match_state,
    load_deck_pool,
    random_skill_deck,
    side_ext,
)

_REAL_HEADLESS_ENV = HeadlessBattleEnv
LAUNCH_STAGGER_SECONDS = 0.35
LAUNCH_RETRIES = 2


def _is_transient_launch_error(exc: BaseException) -> bool:
    """True for transient cold-HDD process/socket startup failures on env.reset()."""
    if isinstance(exc, (TimeoutError, EOFError, OSError)):
        return True
    if isinstance(exc, RuntimeError) and str(exc).startswith("game exited:"):
        return True
    return False
from .model import (
    ActionHistory,
    FrameTracker,
    checkpoint_feature_version,
    checkpoint_hold_durations,
    checkpoint_infer_elo,
    checkpoint_v12,
    features,
    human_policy_logits,
)
from .opp_pred import opp_pred_labels, opp_pred_tick
from .policy import (
    InferenceSpec,
    act,
    checkpoint_character,
    checkpoint_delay,
    checkpoint_delay8,
    checkpoint_delay_process,
    checkpoint_air_frame_control,
    checkpoint_input_delay,
    load_policy,
    log_prob,
    opponent_temperature,
)
from .rewards import RLReward, is_defense_threat_frame
from .telemetry import Metrics
from .train_bc import collate


# v12 settings that do not change what `features` builds (only the network behind it).
_LAYOUT_IGNORED = frozenset({"hold_lock", "hold_lock_px", "d_ext"})


def feature_layout(ck):
    """What a checkpoint's actor features look like: (feature version, input delay, v12 input settings). Two
    models can share one feature row per tick only when their layouts are equal; v12 inserts the pending-input
    block (15 dims per delayed frame) before the knowledge columns, so a learner and a KL anchor with different
    input delays would otherwise read each other's columns."""
    fv = checkpoint_feature_version(ck)
    if fv >= 13:
        return (fv, int(checkpoint_input_delay(ck) or 0), (("v13", repr(sorted((ck["config"].get("v13") or {}).items()))),))
    v12 = checkpoint_v12(ck) if fv >= 12 else {}
    return (fv, int(checkpoint_input_delay(ck) or 0),
            tuple(sorted((k, repr(v)) for k, v in v12.items() if k not in _LAYOUT_IGNORED and k != "input_delay")))


def layout_knowledge(layout):
    """The game-knowledge version recorded in a `feature_layout` (None: none / older v12)."""
    import ast
    value = dict(layout[2]).get("knowledge")
    return ast.literal_eval(value) if value is not None else None


def pfsp_weights(records, floor=.05, hard_frac=1.):
    """Beta(1,1) smoothed loss probability squared, with a uniform coverage floor.

    hard_frac < 1 mixes in the "even" weighting p(1 - p) (p = smoothed win rate, same floor): the returned
    distribution is hard_frac * hard + (1 - hard_frac) * even, each normalised on its own. hard_frac = 1 is
    exactly the old weighting."""
    if not records:
        return []
    p = [(wins + 1) / (games + 2) for wins, games in records]
    hard = [floor + (1 - q) ** 2 for q in p]
    total = sum(hard)
    hard = [v / total for v in hard]
    if hard_frac >= 1:
        return hard
    even = [floor + q * (1 - q) for q in p]
    total = sum(even)
    return [hard_frac * h + (1 - hard_frac) * e / total for h, e in zip(hard, even)]


def plan_p1_chars(plan):
    """The learner characters of a plan: plan["p1_chars"] (all-character learner) or the single plan["p1_char"]."""
    chars = plan.get("p1_chars")
    return [int(c) for c in chars] if chars else [int(plan.get("p1_char", 0))]


def p1_char_weights(chars, records, floor=.25):
    """Own-character weights of a multi-character learner: floor + (1 - smoothed win rate)^2 per character, so a
    character the learner loses with is played more often, and none drops below floor / (floor + 1) of the
    weakest one's weight. records: {char: [wins, games]} (str or int keys)."""
    raw = []
    for c in chars:
        w, n = (records or {}).get(str(c), (records or {}).get(c, (0, 0)))
        raw.append(floor + (1 - (w + 1) / (n + 2)) ** 2)
    total = sum(raw)
    return [v / total for v in raw]


def pool_char_records(plan, path, chars):
    """PFSP records of (opponent path, opponent character), in the order of chars."""
    per = (plan.get("pool_chars") or {}).get(path) or {}
    return [per.get(str(c), per.get(c, (0, 0))) for c in chars]


def _standby_task_signature(plan):
    """Canonical task fingerprint verified before reusing a pre-booted standby worker.

    Checks mode, learner characters + weights, difficulty, script flags, opponent list, opponent
    sampling weights (com_weights / PFSP pool / mx_draw / anchor share / mirror_keep), deck config,
    and reward config (reward_profile / aggression / aggression_range / aggressive).
    """
    dual = bool(plan.get("dual", False))
    hard_frac = float(plan.get("pfsp_hard_frac", 1.0))
    opponents = tuple(int(c) for c in (plan.get("opponents") or ()))
    p1_chars = tuple(plan_p1_chars(plan))
    p1_cw = plan.get("p1_char_weights")
    p1_cw_sig = tuple(round(float(w), 6) for w in p1_cw) if p1_cw is not None else None
    com_w = plan.get("com_weights")
    com_w_sig = tuple(round(float(w), 6) for w in com_w) if com_w is not None else None
    mx_draw = plan.get("mx_draw")
    mx_sig = (tuple(mx_draw[0]), tuple(round(float(w), 6) for w in mx_draw[1])) if mx_draw else None
    pool = plan.get("pool") or {}
    if dual and pool:
        pool_keys = tuple(sorted(pool.keys()))
        pool_w = tuple(
            round(float(w), 6)
            for w in pfsp_weights([pool[k] for k in pool_keys], hard_frac=hard_frac)
        )
        pool_sig = (pool_keys, pool_w)
    else:
        pool_sig = None
    aggr_rng = plan.get("aggression_range")
    aggr_rng_sig = tuple(float(x) for x in aggr_rng) if aggr_rng is not None else None
    return (
        dual,
        p1_chars,
        p1_cw_sig,
        int(plan.get("difficulty", 3)),
        bool(plan.get("script_com") and not dual),
        bool(plan.get("script_ext") and plan.get("script_com") and not dual),
        opponents,
        com_w_sig,
        pool_sig,
        mx_sig,
        plan.get("anchor_path"),
        round(float(plan.get("bc_anchor_frac", 0.0)), 6),
        bool(plan.get("anchor_quota_only", False)),
        round(hard_frac, 6),
        round(float(plan.get("mirror_keep", 1.0)), 6),
        plan.get("reward_profile", "default"),
        round(float(plan.get("aggression", 1.0)), 6),
        aggr_rng_sig,
        bool(plan.get("aggressive", False)),
        bool(plan.get("random_decks", False)),
        plan.get("deck_pool"),
        round(float(plan.get("pool_p1", 0.0)), 6),
        round(float(plan.get("pool_p2", 0.0)), 6),
        round(float(plan.get("random_skill_decks", 0.0)), 6),
    )


def _standby_spec_matches_plan(spec, plan) -> bool:
    """True iff a pre-booted standby spec still matches `plan`'s opponents, weights, and reward config."""
    if spec.get("task_sig") is not None:
        if spec["task_sig"] != _standby_task_signature(plan):
            return False
    else:
        # Backward compatibility for synthetic specs constructed without task_sig
        if spec["dual"] != bool(plan.get("dual", False)):
            return False
        if spec["p1_char"] not in plan_p1_chars(plan):
            return False
        if spec["difficulty"] != int(plan.get("difficulty", 3)):
            return False
        if bool(spec.get("script_com")) != bool(plan.get("script_com") and not plan.get("dual", False)):
            return False
        if bool(spec.get("script_ext")) != bool(
            plan.get("script_ext") and plan.get("script_com") and not plan.get("dual", False)
        ):
            return False
        if spec.get("reward_profile") is not None and spec["reward_profile"] != plan.get("reward_profile", "default"):
            return False
    if spec["dual"]:
        if plan.get("mx_draw"):
            valid_paths = set(plan["mx_draw"][0])
        else:
            valid_paths = set((plan.get("pool") or {}).keys())
            if plan.get("anchor_path"):
                valid_paths.add(plan["anchor_path"])
        if valid_paths and spec.get("opp_path") not in valid_paths:
            return False
    else:
        opps = plan.get("opponents")
        p2_char = (spec.get("env_kwargs") or {}).get("p2_char")
        if opps and p2_char is not None and p2_char not in opps:
            return False
    return True


@dataclass
class FastForwardResult:
    """Outcome of stepping NOOP across inter-round dead/cutscene frames with zero NN inference."""
    view: object
    info: dict
    term: bool
    trunc: bool
    skipped: int
    reward: float
    round_started: bool
    reset_performed: bool


def fast_forward_inter_round_noop(
    env,
    view,
    info,
    *,
    two: bool = False,
    max_steps: int = 400,
    memory_state: dict | None = None,
    on_reset_fast=None,
) -> FastForwardResult:
    """Elide ~150-250 inter-round dead/cutscene frames after KO with zero NN calls.

    Steps `env.step(NOOP)` until the next round is active (`is_active_match_state(critic)` and all
    players alive with `hp > 0`), or the match terminates/truncates, or `max_steps` is reached.
    Upon reaching the new round, explicitly resets per-round transient state (`Macro`, `InputDelay`,
    `Delay`, and `h_fast`) while strictly preserving match-persistent `h_slow` and `opp_profile`!
    """
    noop_single = (0, 0, 0, 0)
    noop = (noop_single, noop_single) if two else noop_single

    def _is_alive_frame(inf) -> bool:
        c = inf.get("critic") if isinstance(inf, dict) else None
        if c is None:
            return True
        return bool(is_active_match_state(c) and all(p.hp > 0 for p in c.players))

    term = bool(getattr(env, "done", False))
    trunc = False
    skipped = 0
    acc_reward = 0.0
    round_started = False

    while not term and not trunc and not _is_alive_frame(info) and skipped < max_steps:
        view, r, term, trunc, info = env.step(noop)
        skipped += 1
        r0 = r[0] if (two and isinstance(r, (tuple, list))) else r
        acc_reward += float(r0)
        if isinstance(info, dict) and (info.get("true_round_start") or info.get("round_change")):
            round_started = True
            if _is_alive_frame(info):
                break

    if _is_alive_frame(info) and skipped > 0:
        round_started = True

    reset_performed = False
    if round_started and not term and not trunc:
        # Reset Macro queues (clear held inputs / pending motion sequences)
        macros = getattr(env, "macros", None)
        if macros is not None:
            for m in macros:
                if hasattr(m, "clear"):
                    m.clear()
        elif hasattr(env, "macro") and hasattr(env.macro, "clear"):
            env.macro.clear()

        # Reset InputDelay queues to neutral while preserving current delay K
        pending = getattr(env, "pending", None)
        if pending is not None:
            for i, q in enumerate(pending):
                if isinstance(q, InputDelay):
                    pending[i] = InputDelay(q.frames, grow=q.grow, shrink=q.shrink)
                elif hasattr(q, "q"):
                    n_q = len(q.q)
                    q.q.clear()
                    q.q.extend([(0, 0, 0)] * n_q)
                    if hasattr(q, "last"):
                        q.last = (0, 0, 0)

        # Ensure Delay ring buffers do not retain stale pre-KO frames across the round boundary
        buffers = getattr(env, "buffers", None)
        if buffers is not None:
            for buf in buffers:
                if hasattr(buf, "history") and len(buf.history) > 1:
                    last_f = buf.history[-1]
                    buf.history.clear()
                    buf.history.append(last_f)
                if hasattr(buf, "ext_history") and len(buf.ext_history) > 1:
                    last_e = buf.ext_history[-1]
                    buf.ext_history.clear()
                    buf.ext_history.append(last_e)
        elif hasattr(env, "buffer"):
            buf = env.buffer
            if hasattr(buf, "history") and len(buf.history) > 1:
                last_f = buf.history[-1]
                buf.history.clear()
                buf.history.append(last_f)
            if hasattr(buf, "ext_history") and len(buf.ext_history) > 1:
                last_e = buf.ext_history[-1]
                buf.ext_history.clear()
                buf.ext_history.append(last_e)

        # Reset fast recurrent state ONLY; preserve h_slow and opp_profile across rounds!
        if memory_state is not None:
            if "h_fast" in memory_state:
                memory_state["h_fast"] = None
            if "h" in memory_state:
                memory_state["h"] = None
        if on_reset_fast is not None:
            on_reset_fast()
        reset_performed = True

    return FastForwardResult(
        view=view,
        info=info,
        term=term,
        trunc=trunc,
        skipped=skipped,
        reward=acc_reward,
        round_started=round_started,
        reset_performed=reset_performed,
    )


def _accepts_abandon(close):
    """HeadlessBattleEnv.close(abandon=...) (end of a run: an unfinished match is dropped on purpose); other
    games (test stand-ins, older envs) only have close()."""
    try:
        return "abandon" in inspect.signature(close).parameters
    except (TypeError, ValueError):
        return False


class Sampler:
    def __init__(self, worker, anchor, seed, hoist_critic_anchor=False, standby_worker=None, anchor_fv=None,
                 anchor_layout=None):
        torch.set_num_threads(1)
        if standby_worker is not None and standby_worker == worker:
            raise ValueError("standby_worker must differ from active worker")
        self.worker = int(worker)
        self.standby_worker = int(standby_worker) if standby_worker is not None else None
        self.hoist_critic_anchor = bool(hoist_critic_anchor)
        self.anchor = None
        self.aw = None
        self.anchor_fv = anchor_fv
        self.anchor_layout = tuple(anchor_layout) if anchor_layout is not None else None
        self.anchor_elo = 2200.0
        if not self.hoist_critic_anchor:
            self.anchor, self.aw, checkpoint = load_policy(anchor)
            if "training" in checkpoint:
                raise ValueError("--kl-anchor must be a human BC checkpoint, not a learned PPO policy")
            self.anchor.requires_grad_(False)
            self.anchor_fv = self.anchor.feature_version
            self.anchor_layout = feature_layout(checkpoint)
            self.anchor_elo = checkpoint_infer_elo(checkpoint)
        torch.manual_seed(seed + self.worker)
        self.rng = random.Random(seed + self.worker)
        # --script-com: the scripted AI that stands in for the built-in COM in this match (None: the COM itself
        # or a model opponent). Its state belongs to the match, so round resets leave it alone. The scripts get
        # their own random stream; self.rng is drawn exactly as without the flag.
        self.script_predict = None
        self.script_state = None
        self._script_seed = seed + self.worker
        self._script_rng = None
        self._script_counts = [0, 0, 0]  # matches played by a script, matches that fell back to the COM, Lua errors
        self._script_errors_seen = 0
        self._script_warned = set()
        self.env = None
        self.view = None
        self.info = None
        self.opponent = None
        self.ow = None
        self.opponent_path = None
        self.opp_ck = None
        self.opp_spec = None
        self.opp_temperature = 1.0
        self.h = self.ah = self.oh = None
        self.lv13, self._lv_seq = None, None     # v13: live feature state of the learner
        self.hist = ActionHistory()
        self.ohist = ActionHistory()
        self.tracker = FrameTracker()
        self.critic_tracker = FrameTracker()
        self.otracker = FrameTracker()
        self.atracker = FrameTracker()
        self.ep_aggr = 1.0
        self.ep_reward = 0.0
        self.elo = torch.tensor([2200.0])
        self.style = torch.tensor([0])
        self._reset_anchor_start = True
        self._needs_launch_stagger = True
        self._opp_cache = {}
        # Phase B lazy standby double-buffer state
        self._standby_lock = threading.Lock()
        self._standby_env = None
        self._standby_payload = None
        self._standby_thread = None
        self._standby_cancel = threading.Event()
        self._standby_paused = False
        self._standby_error = None

    def _load_opponent_cached(self, path):
        cached = self._opp_cache.get(path)
        if cached is not None:
            return cached
        loaded = load_policy(path)
        self._opp_cache[path] = loaded
        return loaded

    def _clear_standby(self):
        """Cancel and join any booting standby thread and close any parked standby env."""
        self._standby_cancel.set()
        t = self._standby_thread
        if t is not None and t.is_alive():
            t.join(timeout=70.0)
        self._standby_thread = None
        with self._standby_lock:
            s_env = self._standby_env
            self._standby_env = None
            self._standby_payload = None
            self._standby_error = None
        if s_env is not None:
            try:
                s_env.close()
            except Exception:
                pass
        self._standby_cancel.clear()

    def pause_standby(self):
        """Stop/close standby game while keeping active self.env alive; return guaranteed-free worker ID."""
        self._standby_paused = True
        self._clear_standby()
        return self.standby_worker

    def resume_standby(self):
        """Re-enable lazy standby pre-boot after concurrent validation finishes."""
        self._standby_paused = False

    def close(self, abandon=False):
        """Close BOTH active and standby environments safely (never leak a zombie th123.exe). abandon=True: the
        end of a run (close_slot) - an unfinished match is dropped on purpose (HeadlessBattleEnv.close)."""
        err = None
        try:
            self._clear_standby()
        except Exception as exc:
            err = exc
        finally:
            if self.env is not None:
                try:
                    if abandon and _accepts_abandon(self.env.close):
                        self.env.close(abandon=True)
                    else:                   # the plain close (stand-in games without the keyword)
                        self.env.close()
                finally:
                    self.env = None
            self.h = self.ah = self.oh = None
            self.lv13, self._lv_seq = None, None     # v13: live feature state of the learner
            self.hist.reset()
            self.ohist.reset()
            self.tracker.reset()
            self.critic_tracker.reset()
            self.otracker.reset()
            self.atracker.reset()
            self._reset_anchor_start = True
            self._needs_launch_stagger = True
        if err is not None:
            raise err

    def _sample_match_spec(self, plan, learner_ck):
        """Sample next match's opponent, character, aggression, and env kwargs on the main thread."""
        dual = bool(plan.get("dual", False))
        p1_chars = plan_p1_chars(plan)
        if len(p1_chars) > 1:
            # all-character learner: its own character is drawn per match (optionally by its own-character
            # loss rate, train_ppo --p1-char-pfsp), the snapshots it leaves behind play any character
            cw = plan.get("p1_char_weights")
            p1_char = self.rng.choices(p1_chars, cw)[0] if cw else self.rng.choice(p1_chars)
        else:
            p1_char = p1_chars[0]
        difficulty = int(plan.get("difficulty", 3))
        learner_fv = checkpoint_feature_version(learner_ck) if learner_ck else 4
        delay, delay_min = checkpoint_delay(learner_ck) if learner_ck else (14, None)
        p1_input_delay = checkpoint_input_delay(learner_ck) if learner_ck else 0
        p2_input_delay = 0
        p1_holds = checkpoint_hold_durations(learner_ck) if learner_ck else (1, 2, 3, 6)
        p1_v8 = (learner_fv >= 8)
        p1_v12 = checkpoint_v12(learner_ck) if (learner_ck and learner_fv < 13) else {}
        p2_v12 = {}

        opp_path = None
        opp_loaded = None
        opp_spec = None
        opp_temp = 1.0
        p2_delay = p2_delay_min = None
        p2_expose = False
        p2_holds = (1, 2, 3, 6)
        p2_v8 = False

        if dual:
            hard_frac = float(plan.get("pfsp_hard_frac", 1.))
            anchor = plan.get("anchor_path")
            mirror_keep = float(plan.get("mirror_keep", 1.0))
            for _try in range(8):
                if plan.get("mx_draw"):
                    # Already normalised by specialist, then by ladder. No second PFSP/BC/mirror draw.
                    paths, weights = plan["mx_draw"]
                    opp_path = self.rng.choices(paths, weights=weights)[0]
                elif anchor and anchor in plan["pool"] and self.rng.random() < float(plan.get("bc_anchor_frac", 0.)):
                    # the human BC anchor keeps a fixed share of the matches whatever PFSP thinks of it
                    opp_path = anchor
                else:
                    items = [(p, r) for p, r in plan["pool"].items()
                             if not (plan.get("anchor_quota_only") and p == anchor)]
                    paths, records = zip(*items)
                    opp_path = self.rng.choices(paths, pfsp_weights(records, hard_frac=hard_frac))[0]
                opp_loaded = self._load_opponent_cached(opp_path)
                _, _, ock = opp_loaded
                char = checkpoint_character(ock, default=None)
                # a single-character learner keeps only this share of the mirror opponents PFSP draws (its own
                # lineage's snapshots play its character): the population league's Mains must not collapse into
                # mirror matches
                if plan.get("mx_draw") or mirror_keep >= 1.0 or char is None or char != p1_char or self.rng.random() < mirror_keep:
                    break
            if char is None:
                chars = list(plan["opponents"])
                allowed = (ock.get("config") or {}).get("characters")
                if allowed:
                    # an opponent trained on a character subset (an exploiter group, the universal Main) plays those
                    chars = [c for c in chars if c in allowed] or [int(c) for c in allowed]
                if plan.get("pool_chars") is not None:
                    # PFSP per (opponent, character): the characters of a character-agnostic opponent the
                    # learner loses against come up more often
                    weights = pfsp_weights(pool_char_records(plan, opp_path, chars), hard_frac=hard_frac)
                    char = self.rng.choices(chars, weights)[0]
                else:
                    char = self.rng.choice(chars)
            p2_delay, p2_delay_min = checkpoint_delay(ock)
            p2_input_delay = checkpoint_input_delay(ock)
            opp_fv = checkpoint_feature_version(ock)
            p2_v8 = (opp_fv >= 8)
            p2_expose = p2_v8
            p2_holds = checkpoint_hold_durations(ock)
            p2_v12 = checkpoint_v12(ock)
            opp_temp = opponent_temperature(ock)
            prod_parity = bool(plan.get("prod_opponent_parity", p1_v8))
            if prod_parity or p2_v8:
                opp_spec = InferenceSpec.from_checkpoint(ock)
        elif "com_weights" in plan:
            char = self.rng.choices(plan["opponents"], weights=plan["com_weights"])[0]
        else:
            char = self.rng.choice(plan["opponents"])

        script = script_reason = None
        if not dual and plan.get("script_com"):
            # The scripted AI of that character plays instead of the built-in COM; a character whose script
            # cannot be used here falls back to the COM (counted, see collect()).
            from . import script_ai
            if self._script_rng is None:
                self._script_rng = random.Random(f"script-com:{self._script_seed}")
            script, script_reason = script_ai.script_com_predictor(char, seed=self._script_rng.getrandbits(31))

        span = plan.get("aggression_range")
        ep_aggr = self.rng.uniform(*span) if span else plan.get("aggression", 1.0)
        reward_factory = RLReward.factory(plan.get("reward_profile", "default"), ep_aggr)
        env_kwargs = dict(
            mode="selfplay" if dual else "vscom",
            p1_char=p1_char,
            p2_char=char,
            difficulty=difficulty,
            delay=delay,
            delay_min=delay_min,
            p2_delay=p2_delay,
            p2_delay_min=p2_delay_min,
            reward_factory=reward_factory,
            learner_wait=True,
            p1_expose_opp_cards=p1_v8,
            p2_expose_opp_cards=p2_expose,
            p1_hold_durations=p1_holds,
            p2_hold_durations=p2_holds,
            p1_interruptible=p1_v8,
            p2_interruptible=p2_v8,
            p1_v8_macro=p1_v8,
            p2_v8_macro=p2_v8,
            p1_input_delay=p1_input_delay,
            p2_input_delay=p2_input_delay,
        )
        for k, v12 in (("p1", p1_v12), ("p2", p2_v12)):
            # v12: decide every frame in combos and at close range; the game sends its extension packets.
            if v12 and v12.get("hold_lock", True):
                env_kwargs.update({f"{k}_combo_frame_control": True, f"{k}_hold_lock_px": v12["hold_lock_px"]})
            if v12:
                if v12.get("ext"):
                    env_kwargs["ext"] = True
        if learner_fv >= 13 or (opp_loaded is not None and checkpoint_feature_version(opp_loaded[2]) >= 13):
            env_kwargs["ext"] = True          # v13 reads the extension packets; no hold lock (decides as trained)
        # delay-8 (v13): each v13 side observes with its checkpoint's lag process, and a side trained for it gets the
        # per-frame own input delay process when the plan asks (train_ppo --v13-delay-process)
        for k, ck_side in (("p1", learner_ck), ("p2", opp_loaded[2] if opp_loaded is not None else None)):
            if ck_side is None or checkpoint_feature_version(ck_side) < 13:
                continue
            proc = checkpoint_delay_process(ck_side)
            if proc:
                env_kwargs[f"{k}_delay_process"] = proc
            # air-combo frame control: the learner as the plan says (its run's switch), opponents as trained
            if (plan.get("v13_air_fc") if k == "p1" else checkpoint_air_frame_control(ck_side)):
                env_kwargs[f"{k}_air_frame_control"] = True
            if plan.get("v13_k_process") and checkpoint_delay8(ck_side):
                env_kwargs[f"{k}_input_delay_process"] = dict(plan["v13_k_process"]) if isinstance(
                    plan["v13_k_process"], dict) else True
        if plan.get("random_decks"):
            # Both sides draw one of their character's four tournament decks per match; with a fixed deck the
            # learner only ever practises (and only ever faces) the cards of slot 1.
            env_kwargs.update(p1_deck=self.rng.randrange(4), p2_deck=self.rng.randrange(4))
        if plan.get("deck_pool"):
            # Decks of real players (scripts/build_deck_pool.py): the opponent, and sometimes the learner, play a
            # deck drawn from all high-rated decks of their character instead of the four tournament decks.
            pool = self._deck_pool(plan["deck_pool"])
            if self.rng.random() < float(plan.get("pool_p2", 0)) and pool.get(str(char)):
                env_kwargs.update(p2_deck=draw_pool_deck(pool, char, self.rng))
            if self.rng.random() < float(plan.get("pool_p1", 0)) and pool.get(str(p1_char)):
                env_kwargs.update(p1_deck=draw_pool_deck(pool, p1_char, self.rng))
        if plan.get("random_skill_decks") and dual and self.rng.random() < float(plan["random_skill_decks"]):
            # The model opponent brings a random set of skill cards instead of a tournament deck, so that every
            # alternative skill shows up in training (the COM keeps its own deck, the learner keeps its deck).
            env_kwargs.update(p2_deck=random_skill_deck(char, self.rng))
        if script is not None:
            # Player 2 is driven from here, on the true frame, one frame of raw input per tick (what the tool
            # does). Everything of player 1 above is what a COM match gets.
            env_kwargs.update(
                mode="selfplay", p2_delay=0, p2_delay_min=0, p2_expose_opp_cards=True, p2_hold_durations=(1,),
                p2_interruptible=False, p2_v8_macro=True, p2_input_delay=0,
                p2_combo_frame_control=False, p2_hold_lock_px=None,
            )
            deck = script_ai.SCRIPT_DECKS.get(char)
            if deck is not None:
                env_kwargs.update(p2_deck=deck)
            if plan.get("script_ext"):
                # The game also sends its extension packets (SOKU_BRIDGE_EXT=1) and the script reads the real
                # values from them instead of estimating (script_ai, protocol.Ext). Off unless the plan asks.
                env_kwargs.update(ext=True)
        spec = dict(
            dual=dual,
            p1_char=p1_char,
            difficulty=difficulty,
            opp_path=opp_path,
            opp_loaded=opp_loaded,
            opp_spec=opp_spec,
            opp_temp=opp_temp,
            ep_aggr=ep_aggr,
            reward_profile=plan.get("reward_profile", "default"),
            task_sig=_standby_task_signature(plan),
            env_kwargs=env_kwargs,
        )
        if not dual and plan.get("script_com"):
            spec.update(script_com=True, script=script, script_reason=script_reason, script_char=char)
            if plan.get("script_ext"):
                spec.update(script_ext=True)
        return spec

    def _boot_standby_worker(self, spec, standby_worker_id):
        env = None
        try:
            if self._standby_cancel.is_set() or self._standby_paused:
                return
            kw = dict(spec["env_kwargs"], worker=standby_worker_id)
            mode = kw.pop("mode")
            env = HeadlessBattleEnv(mode, **kw)
            view, info = env.reset()
            with self._standby_lock:
                if self._standby_cancel.is_set() or self._standby_paused:
                    env.close()
                    env = None
                    return
                self._standby_env = env
                self._standby_payload = (view, info, spec)
                env = None
        except BaseException as exc:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
            with self._standby_lock:
                self._standby_error = exc

    def _maybe_start_standby(self, plan, learner_ck):
        if (
            self.standby_worker is None
            or self._standby_paused
            or self._standby_env is not None
            or self._standby_thread is not None
            or self.env is None
            or self.env.done
        ):
            return
        cur = self.info.get("critic") if self.info else None
        if cur is None:
            return
        match_point = max(int(cur.p1_wins), int(cur.p2_wins)) >= 1
        long_game = getattr(self.env, "steps", 0) >= 5000
        if not (match_point or long_game):
            return
        spec = self._sample_match_spec(plan, learner_ck)
        self._standby_cancel.clear()
        self._standby_error = None
        t = threading.Thread(
            target=self._boot_standby_worker,
            args=(spec, self.standby_worker),
            name=f"standby-w{self.standby_worker}",
            daemon=True,
        )
        self._standby_thread = t
        t.start()

    def _deck_pool(self, path):
        cache = getattr(self, "_deck_pool_cache", None)
        if cache is None or cache[0] != path:
            cache = (path, load_deck_pool(path))
            self._deck_pool_cache = cache
        return cache[1]

    def _reset_recurrent_state(self):
        self.h = self.ah = self.oh = None
        self.hist.reset()
        self.ohist.reset()
        self.tracker.reset()
        self.critic_tracker.reset()
        self.otracker.reset()
        self.atracker.reset()

    def _count_script_errors(self):
        if self.script_predict is not None:
            n = len(self.script_predict.errors)
            self._script_counts[2] += n - self._script_errors_seen
            self._script_errors_seen = n

    def _start_script_match(self, spec):
        """--script-com bookkeeping at the start of a match; without the flag it only clears two attributes."""
        self._count_script_errors()
        self.script_predict = spec.get("script")
        self.script_state = None
        self._script_errors_seen = 0
        if spec.get("script_com"):
            if self.script_predict is not None:
                self._script_counts[0] += 1
            else:
                self._script_counts[1] += 1
                if spec["script_char"] not in self._script_warned:
                    self._script_warned.add(spec["script_char"])
                    print(
                        f"[rollout] worker={self.worker} no script AI for character {spec['script_char']} "
                        f"({spec['script_reason']}); playing the built-in COM instead",
                        file=sys.stderr,
                        flush=True,
                    )

    def reset(self, plan, learner_ck):
        self.lv13, self._lv_seq = None, None     # a new match: fresh v13 live features
        self._o13 = None                         # ... and for a v13 opponent
        if self.env is not None:
            self.env.close()
            self.env = None

        # Try swapping in an already-booted (or nearly-booted) Phase B standby game.
        swapped = False
        if self.standby_worker is not None and not self._standby_paused:
            t = self._standby_thread
            if t is not None and t.is_alive():
                t.join(timeout=70.0)
            self._standby_thread = None
            with self._standby_lock:
                s_env = self._standby_env
                payload = self._standby_payload
                self._standby_env = None
                self._standby_payload = None
                self._standby_error = None
            if s_env is not None and payload is not None:
                view, info, spec = payload
                same_task = _standby_spec_matches_plan(spec, plan)
                if same_task:
                    self.env = s_env
                    self.view, self.info = view, info
                    self.opponent_path = spec["opp_path"]
                    if spec["opp_loaded"] is not None:
                        self.opponent, self.ow, self.opp_ck = spec["opp_loaded"]
                    else:
                        self.opponent = self.ow = self.opp_ck = None
                    self.opp_spec = spec["opp_spec"]
                    self.opp_temperature = spec["opp_temp"]
                    self.ep_aggr = spec["ep_aggr"]
                    self._start_script_match(spec)
                    # Swap active and standby worker IDs so the newly freed slot becomes the next standby!
                    self.worker, self.standby_worker = self.standby_worker, self.worker
                    swapped = True
                else:
                    try:
                        s_env.close()
                    except Exception:
                        pass

        if not swapped:
            is_real_env = (HeadlessBattleEnv is _REAL_HEADLESS_ENV)
            if is_real_env and self._needs_launch_stagger:
                stagger_rank = self.worker % 16
                if stagger_rank > 0:
                    time.sleep(stagger_rank * LAUNCH_STAGGER_SECONDS)
            self._needs_launch_stagger = False
            spec = self._sample_match_spec(plan, learner_ck)
            self.opponent_path = spec["opp_path"]
            if spec["opp_loaded"] is not None:
                self.opponent, self.ow, self.opp_ck = spec["opp_loaded"]
            else:
                self.opponent = self.ow = self.opp_ck = None
            self.opp_spec = spec["opp_spec"]
            self.opp_temperature = spec["opp_temp"]
            self.ep_aggr = spec["ep_aggr"]
            self._start_script_match(spec)
            kw = dict(spec["env_kwargs"], worker=self.worker)
            mode = kw.pop("mode")
            max_attempts = LAUNCH_RETRIES + 1
            for attempt in range(1, max_attempts + 1):
                cand = HeadlessBattleEnv(mode, **kw)
                try:
                    self.view, self.info = cand.reset()
                    self.env = cand
                    break
                except BaseException as exc:
                    try:
                        cand.close()
                    except Exception:
                        pass
                    if attempt < max_attempts and _is_transient_launch_error(exc):
                        print(
                            f"[rollout] worker={self.worker} transient launch error "
                            f"(attempt {attempt}/{max_attempts}): {exc}; retrying...",
                            file=sys.stderr,
                            flush=True,
                        )
                        if is_real_env:
                            time.sleep(1.0 * attempt)
                        continue
                    raise

        self._reset_recurrent_state()
        self.ep_reward = 0.0

    @torch.inference_mode()
    def collect(self, path, steps, plan):
        net, weights, ck = load_policy(path)
        net_fv = net.feature_version
        is_v8 = (net_fv >= 8)
        is_v12 = (net_fv >= 12)
        is_v13 = (net_fv >= 13)
        if is_v13 and not self.hoist_critic_anchor:
            raise ValueError("v13 learners need the hoisted critic / anchor (train_ppo --hoist-critic-anchor)")
        in_delay = int(getattr(net, "input_delay", 0) or 0)
        kn = getattr(net, "knowledge", None)   # the game-knowledge tables this v12 net was built with
        self.tracker.v12 = self.critic_tracker.v12 = is_v12
        if self.anchor_fv is not None:
            self.atracker.v12 = self.anchor_fv >= 12
        uses_pa = net.uses_prev_action
        has_hold = net.has_hold
        eff_elo = (
            float(plan["infer_elo"])
            if plan.get("infer_elo") is not None
            else (checkpoint_infer_elo(ck) if ck else 2200.0)
        )
        elo_t = torch.tensor([eff_elo], dtype=torch.float32)
        prod_parity = bool(plan.get("prod_opponent_parity", is_v8))
        use_macro = bool(plan.get("use_macro", True))

        # The anchor's own input delay (pending-input block) and v12 input settings; unknown (None): as old code.
        a_layout = self.anchor_layout
        a_delay = int(a_layout[1]) if a_layout is not None else 0
        if self.anchor_fv is not None and self.anchor_fv >= 12 and a_delay and a_delay != in_delay:
            raise ValueError(f"the KL anchor observes {a_delay} pending inputs but the learner's game delays "
                             f"inputs by {in_delay}: give the anchor the learner's input delay or none")
        same_enc = (
            (is_v13 and self.anchor_fv in (None, 13))
            or self.anchor_fv is None
            or {self.anchor_fv, net_fv} <= {4, 5, 6}
            or (self.anchor_fv == net_fv
                and (net_fv < 12 or (a_layout is None and in_delay == 0)
                     or (a_layout is not None and a_layout == feature_layout(ck))))
        )
        a_pend_ok = a_delay == in_delay   # the env's pending queue is the learner's; an undelayed anchor gets none
        a_kn = layout_knowledge(a_layout) if a_layout is not None else kn
        need_sep_anchor = not same_enc
        anchor_elo_t = torch.tensor([self.anchor_elo], dtype=torch.float32)

        actor = []
        critic = []
        anchor_actor = [] if (self.hoist_critic_anchor and need_sep_anchor) else None
        hidden = []
        hidden_next = [] if self.hoist_critic_anchor else None
        behaviour = []
        prior = [] if not self.hoist_critic_anchor else None
        decisions = []
        alives = []
        threats = []
        actions = []
        prev_actions = []
        rewards = []
        values = [] if not self.hoist_critic_anchor else None
        dones = []
        aggressions = []
        m = Metrics()
        episodes = []
        pids = set()
        opponents = set()
        hold_hist = [0, 0, 0, 0]
        # Auxiliary opponent-prediction labels: only when the learner asks for them (plan["opp_pred"] = horizon).
        opp_horizon = plan.get("opp_pred")
        opp_ticks = [] if opp_horizon else None
        episode = 0

        d8_hist = ([0] * 9, [0] * 10)          # v13: frames per own input delay K / per observation lag seen
        fused = bool(plan.get("v13_fused", False))    # v13: one traced call per decision (ppo_v13.fused_act)
        lean_critic = bool(plan.get("v13_lean_critic", False))   # v13: critic column without object pools
        if fused:
            from .ppo_v13 import fused_act
        reset_anchor_start = bool(self._reset_anchor_start or self.env is None or self.env.done)
        self._reset_anchor_start = False

        dual = False
        script = None
        two = False
        self._script_counts = [0, 0, 0]
        for t in range(steps):
            if self.env is None or self.env.done:
                self.reset(plan, ck)
                episode += 1
            dual = self.opponent is not None
            script = self.script_predict      # the scripted stand-in for the COM, when this match has one
            two = dual or script is not None  # the environment runs both players
            view = self.view[0] if two else self.view
            critic_f_raw = self.info["critic"]
            if opp_ticks is not None:
                # The true frame of this tick, for the learner's side (player 0, as everywhere in this loop).
                opp_ticks.append(opp_pred_tick(critic_f_raw, 0, episode))
            pids.add(self.env.proc.pid)
            opponents.add(
                f"{self.opponent_path}:{self.env.chars[1]}"
                if dual else (
                    f"SCRIPT:{self.env.chars[1]}" if script is not None
                    else f"COM:{self.env.difficulty}:{self.env.chars[1]}"
                )
            )

            if is_v13:
                # v13 applies the observation delay itself (live_v13.LiveV13 on the true frames): the actor sees
                # the learner's Delay lag, the critic the undelayed frame; one flat feature column each.
                from .live_v13 import LiveV13
                from .ppo_v13 import current_input_delay, eff_lag, gru_extra, pack
                buf = self.env.buffers[0]
                if self.lv13 is None:
                    self.lv13 = LiveV13(kn)
                if critic_f_raw.seq != self._lv_seq:
                    if len(buf.history) == 1:
                        self.lv13.new_segment()
                    self.lv13.push(critic_f_raw, self.info.get("ext_now"))
                    self._lv_seq = critic_f_raw.seq
                # this frame's own-input delay K (it may change within a round): actor, critic and the KL anchor
                # (which reads the actor column) all see the same K and pending keys
                k_now = current_input_delay(self.env, 0, in_delay)
                d8_hist[0][min(k_now, 8)] += 1
                d8_hist[1][min(eff_lag(buf), 9)] += 1
                pend13 = tuple(self.env.pending_keys(0))[:k_now] if k_now else ()
                xa = self.lv13.features(0, buf.lag, k_now, pend13)
                xc = self.lv13.features(0, 0, k_now, pend13, stems_only=lean_critic)
                fa = pack(xa, gru_extra(critic_f_raw, 0, xa["ext_ok"][0], k_now, eff_lag(buf)))
                fc = pack(xc, gru_extra(critic_f_raw, 0, xc["ext_ok"][0], k_now))
                actor.append([fa])
                critic.append([fc])
                aggressions.append(self.ep_aggr)
                hidden.append(self.h if self.h is not None else torch.zeros(1, net.gru.hidden_size))
                pa_vec = self.hist.vector()
                prev_actions.append(pa_vec)
                if fused:
                    # one traced call per decision (encoder + GRU + fusion + sampling), same distribution
                    self.h, ego, cmd, heads4 = fused_act(net, fa, self.h, view.players[0].face)
                else:
                    enc_a = net.encode_actor([torch.from_numpy(fa)])
                    self.h, feat = net.actor_step(enc_a, h=self.h)
                    ego, cmd, heads4 = net.act(feat, view.players[0].face)
                behaviour.append(torch.cat(human_policy_logits(heads4, weights), 1))
                hidden_next.append(self.h)
            else:
                # The actor's packet goes with its delayed view, the critic's with the undelayed frame.
                ext_now = self.info.get("ext") if is_v12 else None
                ext_critic = self.info.get("ext_now", ext_now) if is_v12 else None
                pend = self.env.pending_keys(0) if (in_delay and hasattr(self.env, "pending_keys")) else None
                if is_v8:
                    self.tracker.update(view, 0)
                    self.critic_tracker.update(critic_f_raw, 0)
                    actor_ft = features(view, 0, "cpu", net_fv, tracker=self.tracker, ext=ext_now, pending=pend,
                                        input_delay=in_delay, knowledge_version=kn)
                    critic_ft = features(critic_f_raw, 0, "cpu", net_fv, tracker=self.critic_tracker, ext=ext_critic,
                                         pending=pend, input_delay=in_delay, knowledge_version=kn)
                else:
                    actor_ft = features(view, 0, "cpu", net_fv)
                    critic_ft = features(critic_f_raw, 0, "cpu", net_fv)
                actor.append(actor_ft)
                critic.append(critic_ft)
                aggressions.append(self.ep_aggr)
                hidden.append(self.h if self.h is not None else torch.zeros(1, net.gru.hidden_size))
                pa_vec = self.hist.vector()
                prev_actions.append(pa_vec)

                if is_v12:
                    enc_a = net.encode_actor(actor_ft)
                    self.h, feat = net.actor_step(enc_a, elo_t, self.style, self.h, self.ep_aggr)
                    ego, cmd, heads4 = act(
                        None, weights, view.players[0].face, macro=use_macro, net=net, policy_feat=feat,
                        v8_mode=True, return_heads=True,
                    )
                    behaviour.append(torch.cat(human_policy_logits(heads4, weights), 1))
                    if self.hoist_critic_anchor:
                        hidden_next.append(self.h)
                    else:
                        v = net.critic_value(self.h, net.encode_critic(critic_ft))
                        values.append(v.item())
                elif is_v8:
                    enc_a = net.encode_actor(actor_ft)
                    self.h, feat = net.actor_step(enc_a, elo_t, self.style, self.h, self.ep_aggr)
                    raw_base = net.actor_heads(feat)
                    ego, cmd, hold_log = act(
                        raw_base,
                        weights,
                        view.players[0].face,
                        macro=use_macro,
                        net=net,
                        policy_feat=feat,
                        v8_mode=True,
                        return_hold_logits=True,
                    )
                    behaviour.append(torch.cat(human_policy_logits((*raw_base, hold_log), weights), 1))
                    if self.hoist_critic_anchor:
                        hidden_next.append(self.h)
                    else:
                        v = net.critic_value(self.h, net.encode_critic(critic_ft))
                        values.append(v.item())
                else:
                    if self.hoist_critic_anchor:
                        enc_a = net.encode_actor(actor_ft)
                        self.h, feat = net.actor_step(
                            enc_a, elo_t, self.style, self.h, self.ep_aggr, pa_vec if uses_pa else None
                        )
                        heads = net.actor_heads(feat, pa_vec if uses_pa else None)
                        hidden_next.append(self.h)
                    else:
                        if uses_pa:
                            heads, v, self.h = net(actor_ft, critic_ft, elo_t, self.style, self.h, self.ep_aggr, pa_vec)
                        else:
                            heads, v, self.h = net(actor_ft, critic_ft, elo_t, self.style, self.h, self.ep_aggr)
                        values.append(v.item())
                    behaviour.append(torch.cat(human_policy_logits(heads, weights), 1))
                    ego, cmd = act(heads, weights, view.players[0].face)

            # Anchor prior: either hoisted to learner (zero worker cost) or evaluated inline (legacy)
            if self.hoist_critic_anchor:
                if anchor_actor is not None:
                    if self.anchor_fv >= 8:
                        self.atracker.update(view, 0)
                        anchor_actor.append(features(view, 0, "cpu", self.anchor_fv, tracker=self.atracker,
                                                     ext=self.info.get("ext"), pending=pend if a_pend_ok else None,
                                                     input_delay=a_delay, knowledge_version=a_kn))
                    else:
                        anchor_actor.append(features(view, 0, "cpu", self.anchor_fv))
            else:
                if same_enc:
                    base = actor_ft
                elif self.anchor_fv >= 8:
                    self.atracker.update(view, 0)
                    base = features(view, 0, "cpu", self.anchor_fv, tracker=self.atracker,
                                    ext=self.info.get("ext"), pending=pend if a_pend_ok else None,
                                    input_delay=a_delay, knowledge_version=a_kn)
                else:
                    base = features(view, 0, "cpu", self.anchor_fv)
                if self.anchor_fv >= 12:
                    if not is_v12:
                        raise ValueError("a v12 KL anchor needs a v12 learner")
                    a_enc = self.anchor.encode_actor(base)
                    self.ah, a_feat = self.anchor.actor_step(a_enc, anchor_elo_t, self.style, self.ah, self.ep_aggr)
                    ref = self.anchor.ar_heads(a_feat, ego[2], ego[0], ego[1])
                elif self.anchor_fv >= 8:
                    a_enc = self.anchor.encode_actor(base)
                    self.ah, a_feat = self.anchor.actor_step(a_enc, anchor_elo_t, self.style, self.ah, self.ep_aggr)
                    ref_base = self.anchor.actor_heads(a_feat)
                    ref_hold = self.anchor.hold_logits(a_feat, ego[0], ego[1])
                    ref = (*ref_base, ref_hold)
                elif self.anchor.uses_prev_action:
                    ref, self.ah = self.anchor.policy_encoded(
                        self.anchor.actor(base), anchor_elo_t, self.style, self.ah, self.ep_aggr, pa_vec
                    )
                else:
                    ref, self.ah = self.anchor.policy_encoded(
                        self.anchor.actor(base), anchor_elo_t, self.style, self.ah, self.ep_aggr
                    )
                ref_h = human_policy_logits(ref, self.aw)
                if has_hold and len(ref_h) == 3:
                    ref_h = (*ref_h, torch.zeros((1, 4), dtype=ref_h[0].dtype))
                elif not has_hold and len(ref_h) == 4:
                    ref_h = ref_h[:3]
                prior.append(torch.cat(ref_h, 1))

            if dual:
                opp = self.view[1]
                opp_fv = self.opponent.feature_version
                opp_elo_t = torch.tensor(
                    [self.opp_spec.elo if self.opp_spec is not None else 2200.0], dtype=torch.float32
                )
                if opp_fv >= 13:
                    # v13 opponent: its own live features on the true frames (ppo_v13.V13Side)
                    if getattr(self, "_o13", None) is None or self._o13.net is not self.opponent:
                        from .ppo_v13 import V13Side
                        self._o13 = V13Side(self.opponent, 1)
                    ospec = self.opp_spec
                    o_temp = ospec.temperature if ospec else self.opp_temperature
                    if fused:
                        self.oh, oego, cmd2 = self._o13.step_act(self.env, self.info, self.oh, opp.players[1].face,
                                                                 o_temp)
                    else:
                        self.oh, o_feat = self._o13.step(self.env, self.info, self.oh)
                        oego, cmd2, _ = self.opponent.act(o_feat, opp.players[1].face, temperature=o_temp)
                elif opp_fv >= 8:
                    self.otracker.v12 = opp_fv >= 12
                    self.otracker.update(opp, 1)
                    o_delay = int(getattr(self.opponent, "input_delay", 0) or 0)
                    o_pend = self.env.pending_keys(1) if (o_delay and hasattr(self.env, "pending_keys")) else None
                    o_ext = side_ext(self.info, 1) if opp_fv >= 12 else None
                    o_enc = self.opponent.encode_actor(features(
                        opp, 1, "cpu", opp_fv, tracker=self.otracker, ext=o_ext, pending=o_pend,
                        input_delay=o_delay, knowledge_version=getattr(self.opponent, "knowledge", None),
                    ))
                    self.oh, o_feat = self.opponent.actor_step(o_enc, opp_elo_t, self.style, self.oh, 1.0)
                    # v12 act() samples from the autoregressive heads itself; the v8 heads only below v12.
                    oh = self.opponent.actor_heads(o_feat) if opp_fv < 12 else None
                    ospec = self.opp_spec
                    oego, cmd2 = act(
                        oh,
                        self.ow,
                        opp.players[1].face,
                        macro=ospec.use_macro if ospec else True,
                        temperature=ospec.temperature if ospec else self.opp_temperature,
                        btn_temperature=ospec.btn_temperature if ospec else 1.0,
                        btn_floor=ospec.btn_floor if ospec else 0.0,
                        guard_gate=ospec.guard_gate if ospec else 0.0,
                        far_a_floor=ospec.far_a_floor if ospec else 0.0,
                        frame=opp,
                        side=1,
                        net=self.opponent,
                        policy_feat=o_feat,
                        v8_mode=True,
                    )
                else:
                    o_enc = self.opponent.actor(features(opp, 1, "cpu", opp_fv))
                    if self.opponent.uses_prev_action:
                        oh, self.oh = self.opponent.policy_encoded(
                            o_enc, opp_elo_t, self.style, self.oh, prev_action=self.ohist.vector()
                        )
                    else:
                        oh, self.oh = self.opponent.policy_encoded(o_enc, opp_elo_t, self.style, self.oh)
                    if prod_parity and self.opp_spec is not None:
                        ospec = self.opp_spec
                        oego, cmd2 = act(
                            oh,
                            self.ow,
                            opp.players[1].face,
                            macro=ospec.use_macro,
                            temperature=ospec.temperature,
                            btn_temperature=ospec.btn_temperature,
                            btn_floor=ospec.btn_floor,
                            guard_gate=ospec.guard_gate,
                            far_a_floor=ospec.far_a_floor,
                            frame=opp,
                            side=1,
                        )
                    else:
                        oego, cmd2 = act(oh, self.ow, opp.players[1].face, temperature=self.opp_temperature)
                cmd = (cmd, cmd2)
            elif script is not None:
                # The tool reads live memory: the script decides on the true frame of this tick.
                # Only when this match asked for it (plan["script_ext"]): a v12 learner's game sends packets too,
                # and the scripted AI must not get true values there that it gets nowhere else.
                script_ext = self.info.get("ext_now") if plan.get("script_ext") else None
                if script_ext is None:
                    cmd2, self.script_state = script(critic_f_raw, 1, self.script_state)
                else:
                    cmd2, self.script_state = script(critic_f_raw, 1, self.script_state, script_ext)
                cmd = (cmd, cmd2)

            # Causal defensive threat flag on actor's fair delayed view (excludes opp_is_crushed)
            is_threat = bool(is_defense_threat_frame(view, 0))
            if is_v12 and ego[2] == 0 and getattr(self.env, "macros", None) and self.env.macros[0].frame_control:
                # Hold lock: this decision's key is held for one frame whatever hold was sampled, so the hold is
                # stored as 'none' (one past the last bucket) and gets no log-prob, KL or entropy in the update.
                ego = (*ego[:3], len(HOLD_DURATIONS_V8))
            prev = critic_f_raw
            self.view, r, term, trunc, self.info = self.env.step(cmd)
            sent_keys = self.info.get("sent")
            if sent_keys:
                self.hist.update_world(sent_keys[0], prev.players[0].face)
                if dual and len(sent_keys) > 1:
                    self.ohist.update_world(sent_keys[1], prev.players[1].face)
            else:
                self.hist.update(ego[0], ego[1])
                if dual:
                    self.ohist.update(oego[0], oego[1])

            e = self.info["events"][0]
            m.add(e)
            reward = r[0] if two else r
            if plan.get("aggressive"):
                # Only a confirmed hit earns the exploiter's extra pressure bonus.
                reward += .12 * e.dealt / 10000
            self.ep_reward += reward
            actions.append(ego)
            rewards.append(reward)
            threats.append(is_threat)

            # P0 #3: Credit active gameplay ticks & the KO-causing input, mask fade-in & post-KO dead ticks.
            is_alive = bool(is_active_match_state(prev) and all(p.hp > 0 for p in prev.players))
            active_dec = bool(e.active_decision and is_alive)
            alives.append(is_alive)
            decisions.append(active_dec)
            if has_hold and active_dec and ego[2] == 0 and ego[3] < len(hold_hist):   # locked holds: not a choice
                hold_hist[ego[3]] += 1

            round_start = bool(self.info.get("true_round_start", self.info.get("round_change", False)))
            boundary = bool(term or trunc or round_start or e.result or not is_alive)
            dones.append(boundary)
            if boundary:
                self._reset_recurrent_state()
            if term or trunc:
                episodes.append(dict(
                    reward=self.ep_reward,
                    opponent=self.opponent_path,
                    aggression=self.ep_aggr,
                    opponent_char=self.env.chars[1],
                    p1_char=self.env.chars[0],
                    decks=list(getattr(self.env, "decks", (0, 0))),
                    # A scripted stand-in is still the COM share of training (PFSP books it in com_pool).
                    mode="vscom" if script is not None else self.env.mode,
                    difficulty=self.env.difficulty,
                    win=self.info["critic"].p1_wins == 2,
                    complete=term,
                ))
                if script is not None:
                    episodes[-1]["script"] = True
            else:
                self._maybe_start_standby(plan, ck)

        # P1 #10: Exact post-step terminal bootstrap V(h_T, critic(s_T)) using non-mutating tracker.peek().
        bootstrap = 0.0
        bootstrap_h_T = None
        bootstrap_critic = None
        if not dones[-1] and is_v13:
            from .ppo_v13 import current_input_delay, eff_lag, gru_extra, pack
            c_T = self.info["critic"]
            buf = self.env.buffers[0]
            if c_T.seq != self._lv_seq:            # pushed here; the next collect() does not push it again
                if len(buf.history) == 1:
                    self.lv13.new_segment()
                self.lv13.push(c_T, self.info.get("ext_now"))
                self._lv_seq = c_T.seq
            k_T = current_input_delay(self.env, 0, in_delay)
            pend_T = tuple(self.env.pending_keys(0))[:k_T] if k_T else ()
            xa = self.lv13.features(0, buf.lag, k_T, pend_T)
            xc = self.lv13.features(0, 0, k_T, pend_T, stems_only=lean_critic)
            fa_T = pack(xa, gru_extra(c_T, 0, xa["ext_ok"][0], k_T, eff_lag(buf)))
            fc_T = pack(xc, gru_extra(c_T, 0, xc["ext_ok"][0], k_T))
            h_T, _ = net.actor_step(net.encode_actor([torch.from_numpy(fa_T)]), h=self.h)
            bootstrap_h_T = h_T.numpy()
            bootstrap_critic = [fc_T]
        elif not dones[-1]:
            f_T = self.view[0] if two else self.view
            c_T = self.info["critic"]
            if is_v8:
                ext_T = self.info.get("ext") if is_v12 else None
                ext_cT = self.info.get("ext_now", ext_T) if is_v12 else None
                pend_T = self.env.pending_keys(0) if (in_delay and hasattr(self.env, "pending_keys")) else None
                fa_T = features(f_T, 0, "cpu", net_fv, tracker=self.tracker.peek(f_T, 0), ext=ext_T, pending=pend_T,
                                input_delay=in_delay, knowledge_version=kn)
                fc_T = features(c_T, 0, "cpu", net_fv, tracker=self.critic_tracker.peek(c_T, 0), ext=ext_cT,
                                pending=pend_T, input_delay=in_delay, knowledge_version=kn)
            else:
                fa_T = features(f_T, 0, "cpu", net_fv)
                fc_T = features(c_T, 0, "cpu", net_fv)
            if self.hoist_critic_anchor:
                enc_T = net.encode_actor(fa_T)
                h_T, _ = net.actor_step(
                    enc_T, elo_t, self.style, self.h, self.ep_aggr, self.hist.vector() if uses_pa else None
                )
                bootstrap_h_T = h_T.numpy()
                bootstrap_critic = [v.numpy() for v in collate([fc_T])]
            elif is_v8:
                enc_T = net.encode_actor(fa_T)
                h_T, _ = net.actor_step(enc_T, elo_t, self.style, self.h, self.ep_aggr)
                bootstrap = net.critic_value(h_T, net.encode_critic(fc_T)).item()
            else:
                bootstrap = (
                    net(fa_T, fc_T, elo_t, self.style, self.h, self.ep_aggr, self.hist.vector())[1].item()
                    if uses_pa
                    else net(fa_T, fc_T, elo_t, self.style, self.h, self.ep_aggr)[1].item()
                )

        actions_t = torch.tensor(actions, dtype=torch.long)
        splits = (9, 6, 9, 4) if is_v12 else ((9, 6, 8, 4) if has_hold else (9, 6, 8))
        old = log_prob(torch.cat(behaviour).split(splits, 1), actions_t, v8_mode=is_v8)

        out = dict(
            actor=[np.concatenate([a[0] for a in actor])] if is_v13 else [v.numpy() for v in collate(actor)],
            critic=[np.concatenate([c[0] for c in critic])] if is_v13 else [v.numpy() for v in collate(critic)],
            action=actions_t.numpy(),
            prev_action=torch.cat(prev_actions).numpy(),
            old=old.numpy(),
            hidden=torch.cat(hidden).numpy(),
            done=dones,
            active=decisions,
            alive=alives,
            threat=threats,
            reward=rewards,
            aggression=aggressions,
            metrics=m,
            episodes=episodes,
            pids=sorted(pids),
            opponents=sorted(opponents),
            hold_hist=hold_hist,
        )
        if self.hoist_critic_anchor:
            out["hidden_next"] = torch.cat(hidden_next).numpy()
            out["bootstrap_h_T"] = bootstrap_h_T
            out["bootstrap_critic"] = bootstrap_critic
            out["reset_anchor_start"] = reset_anchor_start
            out["anchor_actor"] = [v.numpy() for v in collate(anchor_actor)] if anchor_actor is not None else None
        else:
            out["prior"] = torch.cat(prior).numpy()
            out["value"] = values
            out["bootstrap"] = bootstrap
        if self.hoist_critic_anchor and plan.get("worker_anchor") and anchor_actor is None:
            # the KL anchor's prior over this rollout, batched here on the actor's core (it would otherwise wait for
            # the learner) instead of in the learner's hoist; the anchor's hidden state persists in this worker
            from .ppo import anchor_prior
            wa = getattr(self, "_wa", None)
            if wa is None or wa[0] != plan["worker_anchor"]:
                anet, aw_, ack = load_policy(plan["worker_anchor"])
                anet.requires_grad_(False)
                wa = self._wa = (plan["worker_anchor"], anet, aw_, checkpoint_infer_elo(ack))
                self._wa_h = None
            if reset_anchor_start or self._wa_h is None:
                self._wa_h = torch.zeros(1, wa[1].gru.hidden_size)
            prior_w, self._wa_h = anchor_prior(wa[1], wa[2], [out], self._wa_h, wa[3], net.has_hold)
            out["prior_worker"] = prior_w[0].numpy()
        if plan.get("script_com"):
            self._count_script_errors()
            out["script_com"] = dict(zip(("matches", "fallbacks", "errors"), self._script_counts))
        if is_v13:
            out["v13_k_hist"], out["v13_lag_hist"] = d8_hist
        if opp_ticks is not None:
            # int8 [steps] each; label -1 = masked (see opp_pred_labels: also the last `horizon` ticks).
            out["opp_pred_label"], out["opp_pred_cur"] = opp_pred_labels(opp_ticks, int(opp_horizon))
        return out


# A single-process executor per slot preserves the native socket, delayed history,
# Macro queue, recurrent states and BO3 across arbitrary rollout boundaries.
# Use thread-local storage so single-process ThreadPoolExecutor tests with workers>1 stay isolated too.
_local = threading.local()


def _get_sampler():
    return _local.sampler


def _die_with_parent(poll=5.0):
    """Linux: this rollout worker exits when its trainer dies (an OOM-killed learner otherwise leaves workers that keep
    their game trees locked): a daemon thread watches the parent pid (a parent-death signal would be tied to the
    thread that spawned the worker, not to the trainer process)."""
    import os
    if not sys.platform.startswith("linux"):
        return
    parent = os.getppid()

    def watch():
        while True:
            time.sleep(poll)
            if os.getppid() != parent:
                os._exit(1)
    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def initialize(worker, anchor, seed, hoist_critic_anchor=False, standby_worker=None, anchor_fv=None,
               anchor_layout=None):
    _die_with_parent()
    _local.sampler = Sampler(
        worker,
        anchor,
        seed,
        hoist_critic_anchor=hoist_critic_anchor,
        standby_worker=standby_worker,
        anchor_fv=anchor_fv,
        anchor_layout=anchor_layout,
    )


def _game_failure(exc):
    """A game that died under a rollout (annotated by env with worker= / pid=, or a killed game seen at close:
    "unclean game exit: -9" / "game exited"): the worker collects a fresh rollout instead of failing the block."""
    if not isinstance(exc, Exception):
        return False
    if any("worker=" in str(n) for n in getattr(exc, "__notes__", ())):
        return True
    return isinstance(exc, RuntimeError) and str(exc).startswith(("unclean game exit", "game exited"))


def collect(*args):
    s = _get_sampler()
    for attempt in range(4):
        try:
            out = s.collect(*args)
            if attempt and isinstance(out, dict):
                out["game_failures"] = attempt          # partial rollouts dropped (metrics: game_failures)
            return out
        except BaseException as exc:
            s.close()
            if attempt < 3 and _game_failure(exc):
                print(f"[WARN] game failed mid-rollout ({type(exc).__name__}: {exc}; "
                      f"{' '.join(map(str, getattr(exc, '__notes__', ())))}): collecting a fresh rollout",
                      file=sys.stderr, flush=True)
                continue
            raise


def pause_standby():
    return _get_sampler().pause_standby()


def resume_standby():
    _get_sampler().resume_standby()


def close_slot():
    _get_sampler().close(abandon=True)
