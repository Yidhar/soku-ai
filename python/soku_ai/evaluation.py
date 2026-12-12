"""Fixed roster, one complete BO3 per job. Game RNG is not seedable.

Phase 9 (v8) anti-optimism upgrades:
- Hard ban on 0-PPO BC sandbags in neural evaluation pools (`allow_bc_eval=False` by default for fv>=8).
- Production-parity opponent inference via `InferenceSpec.from_checkpoint(ock)` (v4 PPO uses T=0.7,
  btn_floor=0.02, guard_gate=0.35, Youmu far_a_floor=0.25; v8 uses native v8 contract).
- Full v8 support (FrameTracker, actor_step/actor_heads, EGO-conditioned hold head, v8_mode act,
  expose_opp_cards, interruptible hold_durations=(1,2,3,4), P0 #3 true_round_start resets, hold_hist).
- Unified 1-wave `evaluate_suite()` running mixed neural + Lunatic COM gauntlets in ONE parallel
  ProcessPoolExecutor wave across caller-specified `worker_ids` (supporting standby dirs W..2W-1),
  reporting `neural`, `com_lunatic`, `combined`, and optional <1s Tier C `probes` separately.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
import importlib.util
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter, sleep

import torch
from .env import HeadlessBattleEnv, side_ext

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
)
from .policy import (
    InferenceSpec,
    act,
    checkpoint_character,
    checkpoint_delay,
    checkpoint_input_delay,
    load_policy,
    opponent_temperature,
    positive_aggression,
)
from .telemetry import Metrics

ROSTER = (0, 1, 2, 4, 5, 6, 15, 17)
LUNATIC_COM_GAUNTLET_6 = (15, 6, 1, 4, 18, 2)        # Sanae, Remilia, Marisa, Patchouli, Utsuho, Sakuya
LUNATIC_COM_GAUNTLET_8 = (15, 6, 1, 4, 18, 2, 5, 0)  # + Youmu, Reimu
ALL_ROSTER_20 = tuple(range(20))

HARD_NEURAL_8_IDS = (0, 1, 2, 4, 6, 8, 13, 18)  # Reimu, Marisa, Sakuya, Patchouli, Remilia, Yukari, Iku, Utsuho
HARD_NEURAL_POOL_6 = (
    "data/roster_models_v4_backup/char_0.pt",   # Reimu
    "data/roster_models_v4_backup/char_1.pt",   # Marisa
    "data/roster_models_v4_backup/char_4.pt",   # Patchouli
    "data/roster_models_v4_backup/char_6.pt",   # Remilia
    "data/roster_models_v4_backup/char_8.pt",   # Yukari
    "data/roster_models_v4_backup/char_18.pt",  # Utsuho
)
HARD_NEURAL_POOL_8 = tuple(f"data/roster_models_v4_backup/char_{cid}.pt" for cid in HARD_NEURAL_8_IDS)

_AUDIT_MOD = None


def run_offline_probes(
    checkpoint,
    probe_bundle,
    *,
    p1_char=None,
    is_ppo=True,
    include_perturbations=False,
    allow_legacy_overlap=False,
    threads=None,
):
    """Run Tier C offline frozen situation probes via scripts/audit_bc.py (<1s cached)."""
    global _AUDIT_MOD
    if _AUDIT_MOD is None:
        script = Path(__file__).resolve().parents[2] / "scripts" / "audit_bc.py"
        spec = importlib.util.spec_from_file_location("_soku_audit_bc", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _AUDIT_MOD = mod
    return _AUDIT_MOD.evaluate_probes(
        checkpoint,
        probe_bundle,
        char_id=p1_char,
        is_ppo=is_ppo,
        include_perturbations=include_perturbations,
        allow_legacy_overlap=allow_legacy_overlap,
        threads=threads,
    )


def _peek_checkpoint_fv(path) -> int:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint_feature_version(ck)


def validate_neural_opponents(paths, *, allow_bc_eval=False):
    """Refuse 0-PPO BC checkpoints in neural eval pools unless explicitly permitted."""
    if allow_bc_eval or not paths:
        return
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if "training" not in ck:
            raise ValueError(
                f"0-PPO BC checkpoint banned from neural evaluation (anti-optimism gate; "
                f"use PPO-trained opponents or pass allow_bc_eval=True): {p}"
            )


def _script_com_report(data):
    """Result keys of a validation whose COM matches were given to the scripted AI."""
    scripted = [item for item in data if item[0]["kind"] == "com_script"]
    return dict(
        com_script=_summarize_group(scripted),
        script_com=dict(
            matches=len(scripted),
            fallbacks=sum("script_fallback" in item[0] for item in data),
            errors=sum(item[0].get("script_errors", 0) for item in scripted),
        ),
    )


def _summarize_group(data):
    """Aggregate a list of (row_dict, Metrics, hold_hist) tuples into an exact summary dict."""
    if not data:
        return None
    total = Metrics()
    hold_hist = [0, 0, 0, 0]
    rows = []
    for row, m, hh in data:
        total.merge(m)
        rows.append(row)
        if hh:
            for k in range(4):
                hold_hist[k] += hh[k]
    wins = sum(r["score"][0] == 2 for r in rows)
    n_matches = len(rows)
    report = total.report(extended=True)
    return dict(
        total=n_matches,
        bo3_wins=wins,
        bo3_win_rate=wins / n_matches,
        frames=total.frames,
        rounds=total.rounds,
        round_wins=total.wins,
        avg_distance=report["distance"],
        graze_counter_rate=report["graze_counter"],
        avg_combo_damage=report["combo_damage"],
        hold_hist=hold_hist if sum(hold_hist) > 0 else None,
        **report,
        matches=rows,
    )


class GameCancelled(Exception):
    """One withdrawn resident game, not a failed BO3 or a partial result."""


@torch.inference_mode()
def eval_worker_jobs(
    checkpoint,
    worker,
    jobs,
    difficulty,
    macro,
    greedy,
    seed,
    temperature=1.,
    btn_temperature=1.,
    p1_char=0,
    target_char=None,
    aggression=1.,
    prod_opponent_parity=None,
    infer_elo=None,
    btn_floor=0.,
    guard_gate=0.,
    far_a_floor=0.,
    stagger_rank=0,
    launch_retries=LAUNCH_RETRIES,
    script_com=False,
    script_ext=False,
    v13_infer="eager",
    decider=None,
    nets=None,
    *,
    cancel_requested=None,
):
    """Run an arbitrary mixed list of (index, kind, character, rival) BO3 jobs on one worker.

    script_com: "com" jobs are played by the th123_ai script of that character (soku_ai.script_ai) instead of
    the built-in COM and come back as kind "com_script"; a character whose script cannot be used here is played
    by the COM as before and its row carries `script_fallback` (the reason).
    script_ext (with script_com): those games also send the bridge's extension packets and the script reads the
    game's real values from them instead of estimating (HeadlessBattleEnv(ext=True)). Off by default.
    v13_infer: "eager" (encode_actor + actor_step + act per side and frame, as before), "fused" / "hub": every v13
    decision is one traced + frozen graph (soku_ai.eval_fast; same sampling distribution, uniforms from a per-game,
    per-side generator seeded by seed + index); `decider` (eval_fast.FusedDecider / HubDecider) batches the decisions
    of several game threads. greedy play always uses the eager path. nets: a cached loader path -> (net, weights, ck)
    (resident evaluators, soku_ai.eval_service); default load_policy.
    Per-job options (5th item) also take script_com (bool), difficulty and tag (copied into the row).
    cancel_requested: resident single-game workers only. A withdrawn fast v13 game raises GameCancelled
    between frames; queued Hub requests and in-progress socket calls are never interrupted."""
    torch.set_num_threads(1)
    load = nets or load_policy
    fast = v13_infer in ("fused", "hub") and not greedy
    if fast and decider is None:
        from .eval_fast import FusedDecider
        decider = FusedDecider()
    net, weights, ck = load(checkpoint)
    p1_fv = net.feature_version
    p1_v8 = (p1_fv >= 8)
    p1_has_hold = net.has_hold
    delay, delay_min = checkpoint_delay(ck)
    p1_input_delay = checkpoint_input_delay(ck)
    p1_holds = checkpoint_hold_durations(ck)
    p1_v13 = p1_fv >= 13
    p1_v12 = checkpoint_v12(ck) if not p1_v13 else {}       # v13: no hold lock, its own ext handling below
    p1_elo = float(infer_elo) if infer_elo is not None else checkpoint_infer_elo(ck)
    eff_parity = p1_v8 if prod_opponent_parity is None else bool(prod_opponent_parity)
    use_p1_gates = (btn_floor > 0.0 or guard_gate > 0.0 or far_a_floor > 0.0)
    is_real_env = (HeadlessBattleEnv is _REAL_HEADLESS_ENV)

    cached = {}
    elo_p1 = torch.tensor([p1_elo], dtype=torch.float32)
    style = torch.tensor([0], dtype=torch.long)
    results = []

    if is_real_env and stagger_rank > 0:
        sleep(min(int(stagger_rank), 15) * LAUNCH_STAGGER_SECONDS)

    base_p1_char, base_target_char, base_p1_input_delay = p1_char, target_char, p1_input_delay
    for job in jobs:
        # A job may carry a 5th item, per-job options (the league evaluator): p1_char / target_char override the
        # call's; p1_k / p2_k set a v13 player's own-input delay K for this match (ignored for older models).
        index, kind, character, rival = job[:4]
        opts = job[4] if len(job) > 4 and job[4] else {}
        job_script = bool(opts.get("script_com", script_com))
        job_difficulty = int(opts.get("difficulty", difficulty))
        p1_char = int(opts.get("p1_char", base_p1_char))
        target_char = opts.get("target_char", base_target_char)
        p1_input_delay = base_p1_input_delay
        if p1_v13 and opts.get("p1_k") is not None:
            p1_input_delay = int(opts["p1_k"])
        p2_delay = p2_delay_min = None
        p2_input_delay = 0
        p2_expose = False
        p2_holds = (1, 2, 3, 6)
        p2_v8 = False
        p2_v12 = {}
        p2_v13 = False
        opp_spec = None
        opp_elo_t = torch.tensor([2200.0], dtype=torch.float32)
        opponent = ow = ock = None
        script = script_state = script_reason = None
        if job_script and not rival:
            from . import script_ai
            script, script_reason = script_ai.script_com_predictor(character, seed=seed + index)
        if rival:
            if rival not in cached:
                cached[rival] = load(rival)
            opponent, ow, ock = cached[rival]
            fixed = checkpoint_character(ock, default=None)
            character = (
                target_char
                if target_char is not None
                else (fixed if fixed is not None else (0 if character is None else character))
            )
            p2_delay, p2_delay_min = checkpoint_delay(ock)
            p2_input_delay = checkpoint_input_delay(ock)
            opp_fv = opponent.feature_version
            p2_v13 = opp_fv >= 13
            p2_v8 = (opp_fv >= 8)
            p2_expose = p2_v8
            p2_holds = checkpoint_hold_durations(ock)
            p2_v12 = checkpoint_v12(ock)
            if eff_parity or p2_v8:
                opp_spec = InferenceSpec.from_checkpoint(ock)
                opp_elo_t = torch.tensor([opp_spec.elo], dtype=torch.float32)
            else:
                opp_elo_t = torch.tensor([checkpoint_infer_elo(ock)], dtype=torch.float32)
            o_temp = opp_spec.temperature if opp_spec else opponent_temperature(ock)   # v13: direction / hold

        torch.manual_seed(seed + index)
        if fast:
            from .eval_fast import Request, side_generator
            from .policy import direction_world
            gen1, gen2 = side_generator(seed, index, 0), side_generator(seed, index, 1)
        m, h, oh = Metrics(), None, None
        hist, ohist = ActionHistory(), ActionHistory()
        tracker, otracker = FrameTracker(v12=bool(p1_v12)), FrameTracker(v12=bool(p2_v12))
        hold_hist = [0, 0, 0, 0]
        prev_score = (0, 0)
        round_result = 0
        missed_rounds = missed_wins = 0

        env = None
        max_attempts = max(1, int(launch_retries) + 1)
        script_kw = {}
        if script is not None:
            # Player 2 is the script: true frame, one frame of raw input per tick, its author's deck.
            p2_delay = p2_delay_min = 0
            p2_expose, p2_holds, p2_v8 = True, (1,), True
            deck = script_ai.SCRIPT_DECKS.get(character)
            if deck is not None:
                script_kw["p2_deck"] = deck
            if script_ext:
                script_kw["ext"] = True
        for k, v12 in (("p1", p1_v12), ("p2", p2_v12)):
            # v12: hold lock (decide every frame in combos / at close range) and extension packets
            if v12 and v12.get("hold_lock", True):
                script_kw.update({f"{k}_combo_frame_control": True, f"{k}_hold_lock_px": v12["hold_lock_px"]})
            if v12:
                if v12.get("ext"):
                    script_kw["ext"] = True
        if p1_v13 or p2_v13:
            script_kw["ext"] = True
        p1_in_delay = int(p1_v12.get("input_delay", 0)) if p1_v12 else (int(getattr(net, "input_delay", 0)) if p1_v13 else 0)
        p2_in_delay = int(p2_v12.get("input_delay", 0)) if p2_v12 else 0
        if p1_v13:
            p1_in_delay = p1_input_delay          # the env's K (per-job override or the checkpoint's)
        if p2_v13 and opts.get("p2_k") is not None:
            p2_input_delay = int(opts["p2_k"])    # V13Side reads the env's K itself
        # delay-8: v13 sides observe with their checkpoint's lag process; opts p1_kproc / p2_kproc = True gives a side
        # trained for it the per-frame K process (otherwise its K is fixed: the checkpoint's or p1_k / p2_k)
        from .policy import checkpoint_air_frame_control, checkpoint_delay8, checkpoint_delay_process
        for k, ck_side, is13 in (("p1", ck, p1_v13), ("p2", ock, p2_v13)):
            if not is13 or ck_side is None:
                continue
            if checkpoint_delay_process(ck_side):
                script_kw[f"{k}_delay_process"] = checkpoint_delay_process(ck_side)
            if checkpoint_air_frame_control(ck_side):
                # a side trained with air-combo frame control (env.air_combo_lock) decides every frame in air combos
                # here too, exactly as in its training (rollout.py); Gen 0 / v3 checkpoints do not carry the flag
                script_kw[f"{k}_air_frame_control"] = True
            if opts.get(f"{k}_kproc") and checkpoint_delay8(ck_side):
                script_kw[f"{k}_input_delay_process"] = True
        two = bool(rival) or script is not None
        # Only resident v13 fast-path games use independent per-side uniform streams. Leave
        # other opponents and callers (including the old multi-game API) entirely alone.
        can_cancel = (cancel_requested is not None and fast and p1_v13 and (not rival or p2_v13)
                      and len(jobs) == 1)
        for attempt in range(1, max_attempts + 1):
            if can_cancel and cancel_requested():
                raise GameCancelled
            cand = HeadlessBattleEnv(
                "selfplay" if two else "vscom",
                worker=worker,
                delay=delay,
                delay_min=delay_min,
                p2_delay=p2_delay,
                p2_delay_min=p2_delay_min,
                p1_char=p1_char,
                p2_char=character,
                difficulty=job_difficulty,
                p1_expose_opp_cards=p1_v8,
                p2_expose_opp_cards=p2_expose,
                p1_hold_durations=p1_holds,
                p2_hold_durations=p2_holds,
                p1_interruptible=p1_v8,
                p2_interruptible=p2_v8 and script is None,
                p1_v8_macro=p1_v8,
                p2_v8_macro=p2_v8,
                p1_input_delay=p1_input_delay,
                p2_input_delay=p2_input_delay,
                **script_kw,
            )
            try:
                with (decider.blocked() if fast else nullcontext()):   # a booting game does not hold a batch back
                    view, info = cand.reset()
                env = cand
                break
            except BaseException as exc:
                try:
                    cand.close()
                except Exception:
                    pass
                if attempt < max_attempts and _is_transient_launch_error(exc):
                    print(
                        f"[eval] worker={worker} match={index} transient launch error "
                        f"(attempt {attempt}/{max_attempts}): {exc}; retrying...",
                        file=sys.stderr,
                        flush=True,
                    )
                    if is_real_env:
                        sleep(1.0 * attempt)
                    continue
                raise

        with ExitStack() as cleanup, env:
            proc = env.proc
            lv13, lv_seq = None, None
            if p2_v13:
                from .ppo_v13 import V13Side
                o13 = V13Side(opponent, 1)
            pre_reply = None
            while True:
                if can_cancel and cancel_requested():
                    # No outstanding request at this point. Keep this thread out of the Hub
                    # while env.__exit__ closes only its own socket, game and worker lock.
                    # After close, restore the registration for the worker's finally clause.
                    cleanup.enter_context(decider.blocked())
                    raise GameCancelled
                me = view[0] if two else view
                face0 = me.players[0].face
                if p1_v13:
                    # v13 applies the observation delay itself on the true frames (as in rollout.py)
                    from .live_v13 import LiveV13
                    from .ppo_v13 import current_input_delay, eff_lag, gru_extra, pack
                    buf = env.buffers[0]
                    true_f = info["critic"]
                    if lv13 is None:
                        lv13 = LiveV13(getattr(net, "knowledge", None))
                    if true_f.seq != lv_seq:
                        if len(buf.history) == 1:
                            lv13.new_segment()
                        lv13.push(true_f, info.get("ext_now"))
                        lv_seq = true_f.seq
                    k_now = current_input_delay(env, 0, p1_in_delay)   # may change within a round
                    pend13 = tuple(env.pending_keys(0))[:k_now] if k_now else ()
                    xa = lv13.features(0, buf.lag, k_now, pend13)
                    fa = pack(xa, gru_extra(true_f, 0, xa["ext_ok"][0], k_now, eff_lag(buf)))
                    if fast:
                        # one frozen graph per decision; a v13 opponent's decision of this frame goes in the same
                        # call, so a HubDecider batches both sides of every game thread at once
                        reqs = [Request(net, fa, h, temperature, gen1)]
                        if p2_v13:
                            reqs.append(Request(opponent, o13.features(env, info), oh, o_temp, gen2))
                        outs = decider.decide(reqs)
                        h, ego = outs[0]
                        command = (direction_world(ego[0], face0), ego[1], ego[2], ego[3])
                        if p2_v13:
                            oh, oego = outs[1]
                            f1 = view[1].players[1].face
                            pre_reply = (direction_world(oego[0], f1), oego[1], oego[2], oego[3])
                    else:
                        enc_me = net.encode_actor([torch.from_numpy(fa)])
                        h, feat_me = net.actor_step(enc_me, h=h)
                        ego, command, _ = net.act(feat_me, face0, temperature=temperature, greedy=greedy)
                elif p1_v8:
                    tracker.update(me, 0)
                    enc_me = net.encode_actor(features(
                        me, 0, "cpu", p1_fv, tracker=tracker, ext=info.get("ext") if p1_v12 else None,
                        pending=env.pending_keys(0) if p1_in_delay and hasattr(env, "pending_keys") else None,
                        input_delay=p1_in_delay, knowledge_version=getattr(net, "knowledge", None),
                    ))
                    h, feat_me = net.actor_step(enc_me, elo_p1, style, h, aggression)
                    # v12 act() samples from the autoregressive heads itself; the v8 heads only below v12.
                    heads_me = net.actor_heads(feat_me) if p1_fv < 12 else None
                    ego, command = act(
                        heads_me,
                        weights,
                        face0,
                        macro=macro,
                        greedy=greedy,
                        temperature=temperature,
                        btn_temperature=btn_temperature,
                        btn_floor=btn_floor,
                        guard_gate=guard_gate,
                        far_a_floor=far_a_floor,
                        frame=me,
                        side=0,
                        net=net,
                        policy_feat=feat_me,
                        v8_mode=True,
                    )
                else:
                    enc_me = net.actor(features(me, 0, "cpu", p1_fv))
                    heads_me, h = (
                        net.policy_encoded(enc_me, elo_p1, style, h, aggression, hist.vector())
                        if net.uses_prev_action
                        else net.policy_encoded(enc_me, elo_p1, style, h, aggression)
                    )
                    if use_p1_gates:
                        ego, command = act(
                            heads_me,
                            weights,
                            face0,
                            macro=macro,
                            greedy=greedy,
                            temperature=temperature,
                            btn_temperature=btn_temperature,
                            btn_floor=btn_floor,
                            guard_gate=guard_gate,
                            far_a_floor=far_a_floor,
                            frame=me,
                            side=0,
                        )
                    else:
                        ego, command = act(
                            heads_me,
                            weights,
                            face0,
                            macro=macro,
                            greedy=greedy,
                            temperature=temperature,
                            btn_temperature=btn_temperature,
                        )

                face1 = None
                if rival:
                    them = view[1]
                    face1 = them.players[1].face
                    if p2_v13 and pre_reply is not None:
                        reply, pre_reply = pre_reply, None          # decided with player 1 above (fast path)
                    elif p2_v13 and fast:
                        oh, oego = decider.decide([Request(opponent, o13.features(env, info), oh, o_temp, gen2)])[0]
                        reply = (direction_world(oego[0], face1), oego[1], oego[2], oego[3])
                    elif p2_v13:
                        # v13 opponent: its own live features on the true frames (V13Side), like player 1 above
                        oh, o_feat = o13.step(env, info, oh)
                        oego, reply, _ = opponent.act(
                            o_feat, face1, greedy=greedy,
                            temperature=opp_spec.temperature if opp_spec else opponent_temperature(ock))
                    elif p2_v8:
                        otracker.update(them, 1)
                        enc_opp = opponent.encode_actor(features(
                            them, 1, "cpu", opp_fv, tracker=otracker,
                            ext=side_ext(info, 1) if p2_v12 else None,
                            pending=env.pending_keys(1) if p2_in_delay and hasattr(env, "pending_keys") else None,
                            input_delay=p2_in_delay, knowledge_version=getattr(opponent, "knowledge", None),
                        ))
                        oh, o_feat = opponent.actor_step(enc_opp, opp_elo_t, style, oh, 1.0)
                        heads_opp = opponent.actor_heads(o_feat) if opp_fv < 12 else None
                        oego, reply = act(
                            heads_opp,
                            ow,
                            face1,
                            macro=opp_spec.use_macro if opp_spec else macro,
                            greedy=greedy,
                            temperature=opp_spec.temperature if opp_spec else opponent_temperature(ock),
                            btn_temperature=opp_spec.btn_temperature if opp_spec else 1.0,
                            btn_floor=opp_spec.btn_floor if opp_spec else 0.0,
                            guard_gate=opp_spec.guard_gate if opp_spec else 0.0,
                            far_a_floor=opp_spec.far_a_floor if opp_spec else 0.0,
                            frame=them,
                            side=1,
                            net=opponent,
                            policy_feat=o_feat,
                            v8_mode=True,
                        )
                    else:
                        enc_opp = opponent.actor(features(them, 1, "cpu", opponent.feature_version))
                        heads_opp, oh = (
                            opponent.policy_encoded(enc_opp, opp_elo_t, style, oh, prev_action=ohist.vector())
                            if opponent.uses_prev_action
                            else opponent.policy_encoded(enc_opp, opp_elo_t, style, oh)
                        )
                        if opp_spec is not None:
                            oego, reply = act(
                                heads_opp,
                                ow,
                                face1,
                                macro=opp_spec.use_macro,
                                greedy=greedy,
                                temperature=opp_spec.temperature,
                                btn_temperature=opp_spec.btn_temperature,
                                btn_floor=opp_spec.btn_floor,
                                guard_gate=opp_spec.guard_gate,
                                far_a_floor=opp_spec.far_a_floor,
                                frame=them,
                                side=1,
                            )
                        else:
                            oego, reply = act(
                                heads_opp,
                                ow,
                                face1,
                                macro=macro,
                                greedy=greedy,
                                temperature=opponent_temperature(ock),
                            )
                    command = (command, reply)
                elif script is not None:
                    # Only when asked for (script_ext): a v12 candidate's game sends packets too, and the scripted AI
                    # must get true values in no match where it would not get them for a v10 candidate.
                    ext_packet = info.get("ext_now") if script_ext else None
                    if ext_packet is None:
                        reply, script_state = script(info["critic"], 1, script_state)
                    else:
                        reply, script_state = script(info["critic"], 1, script_state, ext_packet)
                    command = (command, reply)

                view, _, term, trunc, info = env.step(command)
                sent_keys = info.get("sent")
                if sent_keys:
                    hist.update_world(sent_keys[0], face0)
                    if rival and len(sent_keys) > 1:
                        ohist.update_world(sent_keys[1], face1)
                else:
                    hist.update(ego[0], ego[1])
                    if rival:
                        ohist.update(oego[0], oego[1])

                e = info["events"][0]
                m.add(e)
                if p1_has_hold and e.active_decision and getattr(e, "active_match", True) and ego[2] == 0:
                    hold_hist[ego[3]] += 1
                if e.result:
                    round_result = e.result
                cur_score = (info["critic"].p1_wins, info["critic"].p2_wins)
                if cur_score[0] > prev_score[0] and cur_score[1] > prev_score[1]:
                    # Double KO increments both win counters in one round.
                    missed_rounds += 2 - int(round_result != 0)
                    missed_wins += 1 - int(round_result > 0)
                prev_score = cur_score
                round_start = bool(info.get("true_round_start", info.get("round_change", False)))
                if round_start or e.result:
                    h = oh = None
                    hist.reset()
                    ohist.reset()
                    tracker.reset()
                    otracker.reset()
                if round_start:
                    round_result = 0
                if trunc:
                    raise RuntimeError(f"incomplete BO3: worker {worker}, match {index}")
                if term:
                    f = info["critic"]
                    score = (f.p1_wins, f.p2_wins)
                    if m.rounds + missed_rounds != sum(score) or m.wins + missed_wins != score[0]:
                        raise RuntimeError(f"round event/score disagreement: {m.rounds}, {m.wins}, {score}")
                    break

        if script is not None:
            kind = "com_script"
        row = dict(
            index=index,
            kind=kind,
            opponent=character,
            target=str(rival) if rival else None,
            p1_char=p1_char,
            p1_k=p1_input_delay if p1_v13 else None,
            p2_k=p2_input_delay if p2_v13 else None,
            score=score,
            frames=m.frames,
            pid=proc.pid,
            exit_code=proc.poll(),
            **m.report(extended=True),
        )
        if p1_has_hold:
            row["hold_hist"] = hold_hist
        if opts.get("tag") is not None:
            row["tag"] = opts["tag"]
        if p1_v13 or p2_v13:
            row["infer"] = "eager" if not fast else v13_infer
        if script is not None:
            row["script_errors"] = len(script.errors)
        elif script_reason is not None:
            row["script_fallback"] = script_reason
        results.append((row, m, hold_hist if p1_has_hold else None))
    return results


@torch.inference_mode()
def eval_worker(
    checkpoint,
    worker,
    jobs,
    difficulty,
    macro,
    greedy,
    seed,
    target=None,
    temperature=1.,
    btn_temperature=1.,
    p1_char=0,
    target_char=None,
    aggression=1.,
    eval_pool=None,
    *,
    prod_opponent_parity=None,
    infer_elo=None,
    btn_floor=0.,
    guard_gate=0.,
    far_a_floor=0.,
):
    """Legacy-compatible worker entrypoint delegating to `eval_worker_jobs`."""
    typed_jobs = []
    for index, character in jobs:
        rival = eval_pool[index % len(eval_pool)] if eval_pool else target
        typed_jobs.append((index, "neural" if rival else "com", character, rival))
    res = eval_worker_jobs(
        checkpoint,
        worker,
        typed_jobs,
        difficulty,
        macro,
        greedy,
        seed,
        temperature=temperature,
        btn_temperature=btn_temperature,
        p1_char=p1_char,
        target_char=target_char,
        aggression=aggression,
        prod_opponent_parity=prod_opponent_parity,
        infer_elo=infer_elo,
        btn_floor=btn_floor,
        guard_gate=guard_gate,
        far_a_floor=far_a_floor,
    )
    return [(row, m) for row, m, _ in res]


def evaluate(
    checkpoint,
    matches=8,
    workers=2,
    difficulty=3,
    opponents=ROSTER,
    use_macro=False,
    deterministic=False,
    seed=7,
    target=None,
    temperature=1.,
    btn_temperature=1.,
    p1_char=0,
    target_char=None,
    aggression=1.,
    eval_pool=None,
    *,
    worker_ids=None,
    prod_opponent_parity=None,
    prod_parity=None,
    allow_bc_eval=None,
    infer_elo=None,
    btn_floor=0.,
    guard_gate=0.,
    far_a_floor=0.,
    script_com=False,
    script_ext=False,
):
    """script_com: COM matches are played by the scripted AI (see eval_worker_jobs); the result then carries
    `script_com` = dict(matches, fallbacks, errors). script_ext: those scripts read the game's real values from
    the bridge's extension packets (see eval_worker_jobs)."""
    if prod_opponent_parity is None and prod_parity is not None:
        prod_opponent_parity = prod_parity
    aggression = positive_aggression(aggression)
    if eval_pool is not None and (not eval_pool or not all(eval_pool) or target):
        raise ValueError("specify a non-empty eval_pool or a single target")
    if not all(isfinite(t) and t > 0 for t in (temperature, btn_temperature)):
        raise ValueError("positive finite sampling temperatures required")
    if matches < 1 or not 1 <= workers <= 64 or not (opponents or target or eval_pool):
        raise ValueError("positive matches, workers (1..64) and roster required")

    p1_fv = _peek_checkpoint_fv(checkpoint)
    eff_allow_bc = (p1_fv < 8) if allow_bc_eval is None else bool(allow_bc_eval)
    neural_targets = list(eval_pool) if eval_pool else ([target] if target else [])
    validate_neural_opponents(neural_targets, allow_bc_eval=eff_allow_bc)

    start = perf_counter()
    if worker_ids is not None:
        wids = list(worker_ids)
        if not wids or any(not 0 <= int(w) < 128 for w in wids):
            raise ValueError("worker_ids must be non-empty ints in 0..127")
        n = min(len(wids), matches)
        wids = wids[:n]
    else:
        n = min(workers, matches)
        wids = list(range(n))

    typed_jobs = [
        (
            j,
            "neural" if (eval_pool or target) else "com",
            opponents[j % len(opponents)] if opponents else 0,
            eval_pool[j % len(eval_pool)] if eval_pool else target,
        )
        for j in range(matches)
    ]
    with ProcessPoolExecutor(n) as pool:
        futures = [
            pool.submit(
                eval_worker_jobs,
                str(checkpoint),
                wids[k],
                typed_jobs[k::n],
                difficulty,
                use_macro,
                deterministic,
                seed,
                temperature,
                btn_temperature,
                p1_char,
                target_char,
                aggression,
                prod_opponent_parity,
                infer_elo,
                btn_floor,
                guard_gate,
                far_a_floor,
                k,
                **(dict(script_com=True) if script_com else {}),
                **(dict(script_ext=True) if script_ext else {}),
            )
            for k in range(n)
        ]
        data = sorted((item for fut in futures for item in fut.result()), key=lambda p: p[0]["index"])

    total = Metrics()
    hold_hist = [0, 0, 0, 0]
    has_hh = False
    for _, m, hh in data:
        total.merge(m)
        if hh is not None:
            has_hh = True
            for k in range(4):
                hold_hist[k] += hh[k]
    rows = [row for row, _, _ in data]
    wins = sum(r["score"][0] == 2 for r in rows)
    sec = perf_counter() - start
    report = total.report(extended=True)
    out = dict(
        checkpoint=str(checkpoint),
        target=str(target) if target else None,
        p1_char=p1_char,
        target_char=rows[0]["opponent"] if target else None,
        difficulty=None if target or eval_pool else difficulty,
        use_macro=use_macro,
        eval_pool=list(map(str, eval_pool)) if eval_pool else None,
        aggression=aggression,
        deterministic=deterministic,
        temperature=temperature,
        btn_temperature=btn_temperature,
        policy_seed=seed,
        workers=n,
        total=matches,
        bo3_wins=wins,
        bo3_win_rate=wins / matches,
        frames=total.frames,
        seconds=sec,
        fps=total.frames / sec,
        rounds=total.rounds,
        round_wins=total.wins,
        avg_distance=report["distance"],
        graze_counter_rate=report["graze_counter"],
        avg_combo_damage=report["combo_damage"],
        **report,
        matches=rows,
    )
    if has_hh:
        out["hold_hist"] = hold_hist
    if script_com:
        out["script_com"] = _script_com_report(data)["script_com"]
    return out


def evaluate_jobs(
    checkpoint,
    jobs,
    workers=2,
    *,
    worker_ids=None,
    difficulty=3,
    seed=7,
    temperature=1.,
    prod_opponent_parity=None,
    infer_elo=None,
    script_com=False,
    script_ext=False,
    v13_infer="eager",
):
    """Play an explicit list of BO3 jobs (index, kind, opponent character, rival path or None, options) with
    `checkpoint` as player 1 and return their rows sorted by index (the league evaluator, scripts/run_v13_league.py).
    options: p1_char / target_char / p1_k / p2_k / script_com / difficulty / tag per job (eval_worker_jobs). No
    opponent vetting: the caller picks its opponents (BC anchors included) on purpose. Rival-less jobs play the COM,
    or the scripted AI with script_com. v13_infer: see eval_worker_jobs ("fused": one frozen graph per decision)."""
    jobs = [tuple(j) for j in jobs]
    if not jobs:
        return []
    if worker_ids is not None:
        wids = [int(w) for w in worker_ids]
        if not wids or any(not 0 <= w < 128 for w in wids):
            raise ValueError("worker_ids must be non-empty ints in 0..127")
    else:
        if not 1 <= workers <= 64:
            raise ValueError("workers must be in 1..64")
        wids = list(range(workers))
    n = min(len(wids), len(jobs))
    with ProcessPoolExecutor(n) as pool:
        futures = [
            pool.submit(
                eval_worker_jobs, str(checkpoint), wids[k], jobs[k::n], difficulty, False, False, seed,
                temperature, 1., 0, None, 1., prod_opponent_parity, infer_elo, 0., 0., 0., k,
                **(dict(script_com=True) if script_com else {}),
                **(dict(script_ext=True) if script_ext else {}),
                **(dict(v13_infer=v13_infer) if v13_infer != "eager" else {}),
            )
            for k in range(n)
        ]
        data = sorted((item for fut in futures for item in fut.result()), key=lambda p: p[0]["index"])
    return [row for row, _, _ in data]


def evaluate_suite(
    checkpoint,
    *,
    neural_pool=None,
    neural_matches=None,
    com_opponents=None,
    com_matches=None,
    workers=12,
    worker_ids=None,
    difficulty=3,
    p1_char=0,
    use_macro=True,
    deterministic=False,
    seed=7,
    temperature=1.,
    btn_temperature=1.,
    aggression=1.,
    prod_opponent_parity=None,
    prod_parity=None,
    allow_bc_eval=None,
    infer_elo=None,
    btn_floor=0.,
    guard_gate=0.,
    far_a_floor=0.,
    probe_bundle=None,
    probe_threads=None,
    allow_legacy_probe_overlap=False,
    script_com=False,
    script_ext=False,
):
    """Unified 1-wave evaluation: runs ALL neural + Lunatic COM BO3s in ONE parallel wave,
    plus optional <1s Tier C offline probes. Keeps `neural`, `com_lunatic`, `combined`, and
    `probes` strictly separate so COM and neural results can never mask each other.
    """
    if prod_opponent_parity is None and prod_parity is not None:
        prod_opponent_parity = prod_parity
    aggression = positive_aggression(aggression)
    if not all(isfinite(t) and t > 0 for t in (temperature, btn_temperature)):
        raise ValueError("positive finite sampling temperatures required")
    if not (neural_pool or com_opponents):
        raise ValueError("evaluate_suite requires at least one of neural_pool or com_opponents")
    if not 1 <= workers <= 64:
        raise ValueError("workers must be in 1..64")

    p1_fv = _peek_checkpoint_fv(checkpoint)
    eff_allow_bc = (p1_fv < 8) if allow_bc_eval is None else bool(allow_bc_eval)
    if neural_pool:
        validate_neural_opponents(list(neural_pool), allow_bc_eval=eff_allow_bc)

    typed_jobs = []
    idx = 0
    if neural_pool:
        n_neu = max(len(neural_pool), int(neural_matches)) if neural_matches is not None else len(neural_pool)
        for j in range(n_neu):
            typed_jobs.append((idx, "neural", 0, str(neural_pool[j % len(neural_pool)])))
            idx += 1
    if com_opponents:
        n_com = int(com_matches) if com_matches is not None else len(com_opponents)
        for j in range(n_com):
            typed_jobs.append((idx, "com", int(com_opponents[j % len(com_opponents)]), None))
            idx += 1

    total_matches = len(typed_jobs)
    if worker_ids is not None:
        wids = [int(w) for w in worker_ids]
        if not wids or any(not 0 <= w < 128 for w in wids):
            raise ValueError("worker_ids must be non-empty ints in 0..127")
        n = min(len(wids), total_matches)
        wids = wids[:n]
    else:
        n = min(workers, total_matches)
        wids = list(range(n))

    start = perf_counter()
    with ProcessPoolExecutor(n) as pool:
        futures = [
            pool.submit(
                eval_worker_jobs,
                str(checkpoint),
                wids[k],
                typed_jobs[k::n],
                difficulty,
                use_macro,
                deterministic,
                seed,
                temperature,
                btn_temperature,
                p1_char,
                None,
                aggression,
                prod_opponent_parity,
                infer_elo,
                btn_floor,
                guard_gate,
                far_a_floor,
                k,
                **(dict(script_com=True) if script_com else {}),
                **(dict(script_ext=True) if script_ext else {}),
            )
            for k in range(n)
        ]
        data = sorted((item for fut in futures for item in fut.result()), key=lambda p: p[0]["index"])

    neural_data = [item for item in data if item[0]["kind"] == "neural"]
    com_data = [item for item in data if item[0]["kind"] == "com"]
    neural_rep = _summarize_group(neural_data)
    com_rep = _summarize_group(com_data)
    combined_rep = _summarize_group(data)
    script_extra = {}
    if script_com:
        # The COM gauntlet was played by the scripted AI: its own key, so that validations against the two
        # kinds of opponent can be told apart. `com_lunatic` then only holds matches that fell back to the
        # built-in COM (None when every character's script could be used).
        script_extra = _script_com_report(data)

    probe_rep = None
    if probe_bundle is not None and Path(probe_bundle).is_file():
        probe_rep = run_offline_probes(
            str(checkpoint),
            probe_bundle,
            p1_char=p1_char,
            is_ppo=True,
            include_perturbations=False,
            allow_legacy_overlap=allow_legacy_probe_overlap,
            threads=probe_threads,
        )

    sec = perf_counter() - start
    return dict(
        checkpoint=str(checkpoint),
        p1_char=p1_char,
        difficulty=difficulty,
        use_macro=use_macro,
        eval_pool=list(map(str, neural_pool)) if neural_pool else None,
        com_opponents=list(com_opponents) if com_opponents else None,
        aggression=aggression,
        deterministic=deterministic,
        temperature=temperature,
        btn_temperature=btn_temperature,
        policy_seed=seed,
        workers=n,
        worker_ids=wids,
        seconds=sec,
        fps=combined_rep["frames"] / max(sec, 1e-6),
        neural=neural_rep,
        com_lunatic=com_rep,
        **script_extra,
        combined=combined_rep,
        probes=probe_rep,
        # Top-level summary aliases (exact combined metrics)
        total=combined_rep["total"],
        bo3_wins=combined_rep["bo3_wins"],
        bo3_win_rate=combined_rep["bo3_win_rate"],
        avg_hp_diff=combined_rep["avg_hp_diff"],
        frames=combined_rep["frames"],
        rounds=combined_rep["rounds"],
        round_wins=combined_rep["round_wins"],
        hold_hist=combined_rep["hold_hist"],
        matches=combined_rep["matches"],
    )
