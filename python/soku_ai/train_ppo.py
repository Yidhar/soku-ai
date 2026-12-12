"""Synchronous recurrent KL-PPO over independently progressing native BO3 workers.

Phase 9 (v8) upgrades:
- Pre-flight BC hard gate check (`*.bc_gate.json` `passed: true` + SHA-256 match for v8 BC init,
  unless `--allow-failed-bc-gate`).
- Allows `--eval-pool` with `--com-fraction > 0` (defaults to 0.25 COM mix on v8 league runs).
- Learner-hoisted batched critic V(s_t) + exact V(h_T, s_T) bootstrap + persistent `anchor_h[W, d]`
  (`--hoist-critic-anchor`, on by default for v8).
- Optional Phase B lazy standby double-buffer (`--standby-workers`) enabling <5ms BO3 swaps and
  zero-restart validation on guaranteed-free worker dirs via `pause_standby()`/`resume_standby()`.
- Defensive-only `kl_threat_scale` (default 2.0 for v8, never applied to `opp_is_crushed`).
- Anti-optimism 1-wave validation (`evaluate_suite`: hard-bans 0-PPO BC opponents, production-parity
  v4/v8 inference, separate neural + Lunatic COM + <1s Tier C probes), strict multi-metric `best.pt`
  hard gate (`[BEST_BLOCKED]`), rolling `[ALARM]`/`[WARN]`, and calibrated `--auto-stop` (`early_stop.json`,
  CLI exit code 2).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import torch
from .evaluation import (
    LUNATIC_COM_GAUNTLET_6,
    LUNATIC_COM_GAUNTLET_8,
    ROSTER,
    evaluate,
    evaluate_suite,
    validate_neural_opponents,
)
from .model import (
    SokuActorCritic,
    checkpoint_feature_version,
    checkpoint_infer_elo,
    checkpoint_opp_pred,
    net_from_checkpoint,
    upgrade_v4_to_v5,
    upgrade_v4_to_v6,
)
from .opp_pred import HORIZON, N_CLASSES
from .policy import load_policy, positive_aggression
from .ppo import compute_hoisted_critic_and_anchor, parameter_groups, update
from .rewards import RLReward
from .rollout import (
    close_slot, collect, feature_layout, initialize, p1_char_weights, pause_standby, pfsp_weights, resume_standby,
)
from .telemetry import (
    Metrics,
    check_rollout_alarms,
    check_val_alarms,
    compute_composite_score,
    evaluate_ppo_best_gate,
    should_early_stop,
)


DEFAULT_PROBE_BUNDLE = Path("data/probes/raw_val_probes.npz")

DEFAULTS = dict(
    schedule="vscom",
    p1_char=0,
    difficulties=(1, 2, 3),
    opponents=ROSTER,
    kl_anchor="data/reimu_bc_v3.pt",
    target=None,
    com_fraction=.5,
    promote_rate=.75,
    promote_streak=2,
    workers=4,
    rollout_steps=1024,
    chunk=32,
    batch_chunks=8,
    epochs=2,
    train_threads=8,
    lr=3e-5,
    entropy_coef=.001,
    kl_coef=.08,
    kl_final=.025,
    anneal_steps=3000000,
    snapshot_every=50,
    eval_every=50,
    eval_matches=16,
    eval_com_matches=0,
    allow_eval_overlap=False,
    async_sampling=False,
    seed=7,
    critic_lr=5e-4,
    vf_coef=10.,
    gamma=.995,
    gae_lambda=.95,
    netplay_input_delay=None,
    clip=.2,
    critic_warmup=0,
    kl_btn_scale=1.,
    kl_dir_scale=1.,
    kl_threat_scale=None,
    kl_card_bits_scale=3.,
    kl_skill_scale=2.,
    kl_up_scale=2.,
    reverse_kl=.125,
    entropy_btn_scale=1.,
    prioritize_com=False,
    reward_profile="default",
    aggression=1.,
    aggression_range=None,
    eval_pool=None,
    eval_com_opponents=None,
    eval_com_difficulty=3,
    probe_bundle=None,
    hoist_critic_anchor=None,
    standby_workers=False,
    prod_opponent_parity=None,
    random_decks=False,
    random_skill_decks=0.,
    deck_pool=None,
    pool_p1=0.,
    pool_p2=0.,
    allow_bc_eval=None,
    strict_best_gate=None,
    auto_stop=None,
    infer_elo=None,
    opp_pred_coef=0.,
    opp_pred_lr=1e-3,
    script_com=False,
    # league (v13): all-character learner, PFSP per (opponent, character), the BC anchor's fixed share, and the
    # early-stop rules a long self-play league keeps (see parser())
    p1_chars=None,
    p1_char_pfsp=False,
    pfsp_hard_frac=1.,
    bc_anchor_frac=None,
    auto_stop_mode=None,
)

# PFSP records of the scripted stand-ins live in state["com_pool"] next to those of the built-in COM, under this
# "difficulty" (the COM has 0..3), so the two kinds of opponent never share a record.
SCRIPT_COM_KEY = -1


def atomic_save(path, payload):
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_bc_gate(init_from, ck, *, bc_gate_json=None, allow_failed_bc_gate=False):
    """Enforce pre-PPO BC hard gate (`passed: true` + matching checkpoint SHA-256)."""
    if allow_failed_bc_gate:
        return None
    fv = checkpoint_feature_version(ck)
    if fv >= 13 and not bc_gate_json:
        return None          # v13 BC is accepted by its own diag / eval (tools/diag_v13.py), not the v8 audit gate
    is_bc = "training" not in ck
    gate_path = None
    if bc_gate_json:
        gate_path = Path(bc_gate_json)
        if not gate_path.is_file():
            raise FileNotFoundError(f"--bc-gate-json not found: {gate_path}")
    elif fv >= 8 and is_bc:
        p_init = Path(init_from)
        for cand in (p_init.with_suffix(".bc_gate.json"), p_init.with_name("bc_gate.json")):
            if cand.is_file():
                gate_path = cand
                break
        if gate_path is None:
            raise ValueError(
                f"v8 BC checkpoint requires passing .bc_gate.json before PPO "
                f"(run scripts/audit_bc.py --gate or pass --allow-failed-bc-gate): {init_from}"
            )
    else:
        return None

    data = json.loads(gate_path.read_text(encoding="utf8"))
    if data.get("passed") is not True:
        raise ValueError(
            f"BC gate FAILED ({gate_path}): {data.get('reasons', [])}; "
            f"pass --allow-failed-bc-gate to override"
        )
    expected_sha = data.get("checkpoint_sha256")
    if expected_sha:
        actual_sha = _file_sha256(Path(init_from))
        if actual_sha != expected_sha:
            raise ValueError(
                f"BC gate SHA-256 mismatch for {init_from} vs {gate_path}; "
                f"re-run scripts/audit_bc.py --gate"
            )
    return data


def build_optimizer(net, a, ck, groups, lrs, fresh, adam_kw):
    """Adam over `groups` (lr per group in `lrs`) with the checkpoint's state restored (training_state).
    v13 threat skip trained (user decision 2026-12-12): skip_in / skip_gate / skip_proj get their own LAST group at
    v13_skip_lr_scale x the actor lr. A saved state from before the split (skip inside the actor group) loads into
    that old layout and the skip parameters (with any Adam moments) move to the new group afterwards; a saved state
    that already has the group loads into the split layout. -> (opt, training state, lrs)."""
    skip_params = [prm for name, prm in net.named_parameters()
                   if name.startswith(("skip_in.", "skip_gate.", "skip_proj."))] if getattr(net, "threat_skip", False) else []
    saved_groups = len((ck.get("optimizer") or {}).get("param_groups", [])) if ("training" in ck and not fresh) else 0
    split = bool(skip_params) and (getattr(a, "v13_skip_train", "freeze") == "train" or saved_groups == len(groups) + 1)
    sk = {id(prm) for prm in skip_params}
    groups, lrs = list(groups), list(lrs)
    if split and saved_groups == len(groups) + 1:
        groups[0] = {"params": [prm for prm in groups[0]["params"] if id(prm) not in sk]}
        groups.append({"params": skip_params})
    opt = torch.optim.Adam(groups, lr=a.lr, eps=1e-5, **adam_kw)
    state = training_state(ck, opt, fresh)
    for group in opt.param_groups:
        for prm in group["params"]:
            st = opt.state.get(prm)
            if st and "exp_avg" in st and st["exp_avg"].shape != prm.shape:
                opt.state.pop(prm, None)          # a layer widened on load (new input columns): fresh moments
    if split and len(opt.param_groups) == len(lrs):
        opt.param_groups[0]["params"] = [prm for prm in opt.param_groups[0]["params"] if id(prm) not in sk]
        opt.add_param_group({"params": skip_params})            # Adam moments stay keyed by parameter
    if split:
        lrs.append(a.lr * getattr(a, "v13_skip_lr_scale", 0.5))
    return opt, state, lrs


def training_state(ck, opt, fresh=False):
    if "training" in ck and not fresh:
        saved = ck["optimizer"]
        # Phase 3B used one Adam group. Keep counters/curriculum/RNG, but do
        # not attach old moments to differently ordered parameters.
        if len(saved["param_groups"]) == len(opt.param_groups):
            opt.load_state_dict(saved)
        torch.set_rng_state(ck["rng"])
        return ck["training"]
    return dict(global_steps=0, updates=0, stage=0, streak=0, best=None, pool={})


def initialize_critic(net, ck, reinit=False):
    if "training" in ck and not reinit:
        return False
    if getattr(net, "feature_version", 0) >= 13:
        # v13: the light critic reads the actor's (detached) stems, there is no critic encoder to copy; a BC
        # checkpoint's critic MLP was never trained, so it starts fresh (workers load these weights).
        for layer in net.critic.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.reset_parameters()
        return True
    net.critic.load_state_dict(net.actor.state_dict())
    if reinit:
        for layer in net.value:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
    return True


def com_weights(state, difficulty, opponents):
    pool = state.get("com_pool", {})
    return pfsp_weights([pool.get((difficulty, c), (0, 0)) for c in opponents], floor=.15)


def record_episodes(state, episodes, prioritize_com, per_char=False):
    """PFSP bookkeeping. per_char (v13 league): also per (opponent, opponent character) in state["pool_chars"]
    and per own character in state["p1_char_pool"]."""
    for ep in episodes:
        if not ep["complete"]:
            continue
        if ep["mode"] == "vscom" and prioritize_com:
            key = (SCRIPT_COM_KEY if ep.get("script") else ep["difficulty"], ep["opponent_char"])
            record = state.setdefault("com_pool", {}).setdefault(key, [0, 0])
        else:
            record = state["pool"].get(ep["opponent"])
            if per_char and record is not None and ep.get("opponent_char") is not None:
                # PFSP per (opponent, opponent character) and per own character (all-character learner)
                per = state.setdefault("pool_chars", {}).setdefault(ep["opponent"], {})
                rc = per.setdefault(str(int(ep["opponent_char"])), [0, 0])
                rc[0] += ep["win"]
                rc[1] += 1
            if per_char and record is not None and ep.get("p1_char") is not None:
                rp = state.setdefault("p1_char_pool", {}).setdefault(str(int(ep["p1_char"])), [0, 0])
                rp[0] += ep["win"]
                rp[1] += 1
        if record is not None:
            record[0] += ep["win"]
            record[1] += 1


def _nice_init(nice, init, *args):
    """Worker initializer: lower this process's priority, then the usual rollout.initialize."""
    import os
    try:
        if hasattr(os, "nice"):
            os.nice(int(nice))
        else:
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:          # noqa: BLE001 - a priority change is best effort
        pass
    return init(*args)


def _NicePool(nice, n, initializer=None, initargs=()):
    return ProcessPoolExecutor(n, initializer=_nice_init, initargs=(nice, initializer, *initargs))


def physical_core_split(n_learner_cores):
    """Linux: (learner vCPUs, actor vCPUs) giving the learner n whole physical cores (both hyperthreads) and the
    actors / games everything else, so learner threads never share a core with an actor. None when it cannot."""
    import os
    if not hasattr(os, "sched_getaffinity") or n_learner_cores <= 0:
        return None
    allowed = sorted(os.sched_getaffinity(0))
    cores = {}
    for c in allowed:
        try:
            sib = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip()
        except OSError:
            sib = str(c)
        cores.setdefault(sib, []).append(c)
    groups = sorted(cores.values(), key=lambda g: min(g))
    if len(groups) <= n_learner_cores:
        return None
    learner = sorted(c for g in groups[:n_learner_cores] for c in g)
    actors = sorted(c for g in groups[n_learner_cores:] for c in g)
    return learner, actors


def _pin_init(cpus, nice, init, *args):
    """Worker initializer: run on the actor vCPUs (games inherit it), lower priority, then rollout.initialize."""
    import os
    try:
        os.sched_setaffinity(0, cpus)
    except (AttributeError, OSError):
        pass
    return _nice_init(nice, init, *args) if nice else init(*args)


def _PinPool(cpus, nice, n, initializer=None, initargs=()):
    return ProcessPoolExecutor(n, initializer=_pin_init, initargs=(cpus, nice, initializer, *initargs))


def memory_capped_workers(workers, per_worker_gb, learner_gb, frac=0.85, meminfo="/proc/meminfo"):
    """Workers that fit: workers x per_worker_gb + learner_gb <= frac x MemTotal (Linux; elsewhere unchanged).
    -> (workers, MemTotal GiB or None)."""
    try:
        total = next(int(l.split()[1]) for l in open(meminfo) if l.startswith("MemTotal:")) / 2 ** 20
    except (OSError, StopIteration, ValueError):
        return workers, None
    fit = int((frac * total - learner_gb) // max(per_worker_gb, 1e-6))
    return max(1, min(workers, fit)), total


def _finite(v):
    """JSON-safe copy of a metrics row: non-finite floats become None (json.dumps(allow_nan=False) raised on an inf
    metric and ended a run)."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    return v


def active_training_pool(history, paths, *, is_v13, schedule, role):
    """The league owns membership; its checkpoint owns the long-lived PFSP counters.

    A fresh dict retains references to the counters (record_episodes updates them
    in place) and folds identical content-addressed files into a single entry.
    Standalone self-play still grows its own pool; MX draws from --target instead.
    """
    if is_v13 and schedule == "league" and role in ("main", "league_exploiter"):
        return {path: history[path] for path in paths}
    return history


def check_v13_training_pool(anchor, paths):
    """User decision (2026-12-11): a v13 learner trains only against the BC anchor, its own snapshots and
    exploiters - all v13, and the anchor is the only human-BC model among them. Older neural models (p10f etc.)
    are fixed external yardsticks (--eval-pool), never training opponents."""
    bad = []
    for path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        fv = checkpoint_feature_version(ck)
        if fv < 13:
            bad.append(f"{path} (feature version {fv}: evaluation-only)")
        elif "training" not in ck and Path(path).resolve() != Path(anchor).resolve():
            bad.append(f"{path} (a BC model other than the KL anchor)")
    if bad:
        raise ValueError("v13 training pool = BC anchor + Main snapshots + exploiters only; refusing: " + "; ".join(bad))


def freeze_input(path, out):
    """Content-address imported policies so a concurrent run replacing latest.pt
    cannot silently change the anchor, fixed target or the meaning of a PFSP row.
    """
    dest = out / "frozen"
    dest.mkdir(exist_ok=True)
    tmp = dest / "import.tmp"
    try:
        shutil.copyfile(path, tmp)
        with tmp.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        result = dest / (digest + ".pt")
        if not result.exists():
            tmp.replace(result)
        return str(result)
    finally:
        tmp.unlink(missing_ok=True)


def csv_int(s):
    return tuple(map(int, s.split(",")))


def csv_int_or_none(s):
    if s is None or s.strip().lower() in ("", "none", "off"):
        return ()
    return tuple(map(int, s.split(",")))


def aggression_range(s):
    lo, hi = map(positive_aggression, s.split(","))
    if lo > hi:
        raise ValueError("aggression range must be ordered")
    return lo, hi


def record_validation(state, score, schedule, stages, threshold, required, *, promote_value=None, eligible=True):
    """Compare on the same validation task. Promotion needs consecutive suites, not training KOs.

    `promote_value` is the raw win rate compared against `threshold` (defaults to score[1] for the
    legacy single-suite path). An ineligible validation (failed strict gate) cannot become best and
    breaks the promotion streak.
    """
    best = bool(eligible) and (state["best"] is None or score > state["best"])
    if best:
        state["best"] = score
    if schedule == "vscom" and state["stage"] + 1 < stages:
        pv = score[1] if promote_value is None else promote_value
        state["streak"] = state["streak"] + 1 if (eligible and pv is not None and pv >= threshold) else 0
        if state["streak"] >= required:
            state["stage"] += 1
            state["streak"] = 0
    return best


def freeze_vert_columns(net):
    """Vertical-aim columns (assemble_v13.VERT_COLS) not trained until --vert-train: while their weights are all zero
    the gradient into them is masked (PPO's Adam has no weight decay), so they stay exactly zero and the policy
    computes what it did before the columns existed. -> True when the mask was installed."""
    from .assemble_v13 import REL_DIM_OLD
    if not hasattr(net, "s_rel"):
        return False
    w = net.s_rel[0].lin.weight
    if bool(w[:, REL_DIM_OLD:].any()):
        return False
    w.register_hook(lambda g: torch.cat((g[:, :REL_DIM_OLD], torch.zeros_like(g[:, REL_DIM_OLD:])), 1))
    return True


def apply_v13_skip_policy(net, mode):
    """'freeze': the v13 threat-skip parameters get requires_grad False; 'train': True. Returns their count."""
    n = 0
    for name, prm in net.named_parameters():
        if name.startswith(("skip_in.", "skip_gate.", "skip_proj.")):
            prm.requires_grad_(mode == "train")
            n += prm.numel()
    return n


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-from", default="data/reimu_bc_v3.pt")
    p.add_argument("--kl-anchor")
    p.add_argument("--p1-char", type=int, choices=range(20), help="learner character (default 0; inherited on resume)")
    p.add_argument("--p1-chars", type=csv_int,
                   help="all-character learner (v13): comma-separated character ids, one drawn per match; its "
                        "snapshots are character-agnostic (config character None). Overrides --p1-char")
    p.add_argument("--p1-char-pfsp", action=argparse.BooleanOptionalAction,
                   help="with --p1-chars: draw the learner's own character by its loss rate (weight 0.25 + "
                        "(1 - win rate)^2) instead of uniformly")
    p.add_argument("--pfsp-hard-frac", type=float,
                   help="PFSP mix: this share hard-opponent weighting (1 - p)^2, the rest even weighting p(1 - p) "
                        "(default 1 = hard only, as before; the v13 league uses 0.7)")
    p.add_argument("--bc-anchor-frac", type=float,
                   help="league: share of self-play matches against the KL anchor (the human BC model) whatever "
                        "its PFSP weight (default 0.15 for a v13 league, else 0)")
    p.add_argument("--auto-stop-mode", choices=("full", "collapse_only"),
                   help="--auto-stop rules: full (collapse, stagnation, overcook) or collapse_only (sustained "
                        "collapse alarms only; a league scheduler judges progress). Default collapse_only for a "
                        "v13 league, else full")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--schedule", choices=("vscom", "league", "exploiter"))
    p.add_argument("--target", nargs="+", help="immutable main snapshot(s) for exploiter selfplay; several: each match "
                                               "draws one of them uniformly (population league: the Utsuho and the "
                                               "Youmu Main)")
    p.add_argument("--alpha-exploiter", action="store_true",
                   help="v13 population only: enforce light KL; MX uses only latest and same-line history opponents")
    p.add_argument("--mx-history", nargs="+", default=[], help="approved specialist ladder paths, separate from --target")
    p.add_argument("--exploiter-bonus", action=argparse.BooleanOptionalAction, default=True,
                   help="exploiter schedule: pay the extra per-hit bonus (default, as before); --no-exploiter-bonus "
                        "leaves the exploiter with the plain reward profile")
    p.add_argument("--opponent-pool", nargs="+", default=[], help="frozen checkpoint paths")
    p.add_argument("--eval-pool", nargs="+", help="validate against these frozen neural policies")
    p.add_argument("--eval-com-opponents", type=csv_int_or_none,
                   help="Lunatic COM gauntlet char IDs for 1-wave validation (or 'none' to disable)")
    p.add_argument("--eval-com-difficulty", type=int, choices=range(4),
                   help="COM difficulty for 1-wave validation gauntlet (default 3=Lunatic)")
    p.add_argument("--probe-bundle", help="path to raw_val_probes.npz for <1s Tier C probes (or 'none')")
    p.add_argument("--bc-gate-json", help="explicit BC gate JSON to verify before PPO launch")
    p.add_argument("--allow-failed-bc-gate", action="store_true",
                   help="bypass pre-PPO BC gate check (debug/ablation only)")
    p.add_argument("--aggression", type=positive_aggression)
    p.add_argument("--aggression-range", type=aggression_range, metavar="LO,HI")
    p.add_argument("--com-fraction", type=float,
                   help="league: share of workers playing the COM (default 0.5, inherited on resume; v13: 0 - the "
                        "COM and the scripted AIs are evaluation-only)")
    p.add_argument("--difficulties", type=csv_int)
    p.add_argument("--opponents", type=csv_int)
    p.add_argument("--promote-rate", type=float, default=.75)
    p.add_argument("--promote-streak", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=1024)
    p.add_argument("--updates", type=int, default=1000, help="additional rollout/update cycles")
    p.add_argument("--chunk", type=int, default=None, help="BPTT chunk (default 32; 64 for v12 models)")
    p.add_argument("--batch-chunks", type=int, default=8)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--train-threads", type=int, default=8,
                   help="learner intra-op threads (0: the physical cores of the affinity mask; see fast_gru.configure_cpu_threads)")
    p.add_argument("--bf16", choices=("auto", "on", "off"), default="auto",
                   help="CPU bfloat16 autocast for the PPO update forward/backward (fp32 loss math and AdamW); "
                        "auto = on only with AMX tiles (Sapphire Rapids+, e.g. GCP C3/C4)")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--critic-lr", type=float, help="critic encoder and value head Adam LR (default 5e-4)")
    p.add_argument("--vf-coef", type=float)
    p.add_argument("--gamma", type=float)
    p.add_argument("--netplay-input-delay", type=int, metavar="N",
                   help="train for netplay: the learner sees the current frame (no observation delay) and its inputs "
                        "take effect N frames after it decides them; stored in the checkpoint, so validation, "
                        "pool play and the live agent use the same condition")
    p.add_argument("--gae-lambda", type=float)
    p.add_argument("--clip", type=float)
    p.add_argument("--reward-profile", choices=tuple(RLReward.PROFILES))
    p.add_argument("--critic-warmup", type=int, help="critic-only updates at start or explicit reinit")
    p.add_argument("--critic-rewarm", type=int, default=0,
                   help="critic-only updates (actor frozen) when the value targets changed on a resumed run (reward / "
                        "gamma switch): once per new --critic-rewarm-tag")
    p.add_argument("--critic-rewarm-tag", default=None, help="identifies one re-warm-up (see --critic-rewarm)")
    p.add_argument("--reinit-critic-from-actor", action="store_true",
                   help="copy actor encoder to critic and reset value head and critic moments")
    p.add_argument("--kl-btn-scale", type=float)
    p.add_argument("--kl-dir-scale", type=float)
    p.add_argument("--kl-threat-scale", type=float,
                   help="defensive-only KL multiplier on threat frames (default 2.0 for v8, 1.0 legacy)")
    p.add_argument("--entropy-btn-scale", type=float)
    p.add_argument("--opp-pred-coef", type=float,
                   help="weight of the auxiliary loss that makes the actor features predict the opponent's action "
                        "class 15 frames ahead (default 0 = off: no head, no labels; inherited on resume)")
    p.add_argument("--v13-delay-process", choices=("auto", "on", "off"), default="auto",
                   help="v13 delay-8: every v13 side trained for it (config delay_process) gets the per-frame own input "
                        "delay process K 0..8 with rare +-1 steps (delay_v13.KProcess, giuroll semantics) in rollouts; "
                        "auto = on for a delay-8 learner. The observation lag process always follows each checkpoint")
    p.add_argument("--v13-k-step-prob", type=float, default=None,
                   help="per-frame probability of a +-1 K step of --v13-delay-process (default delay_v13.P_KSTEP_FRAME, "
                        "1/3600)")
    p.add_argument("--v13-fused-actor", action=argparse.BooleanOptionalAction, default=True,
                   help="v13 rollouts: encoder + GRU + sampling of a decision in one traced call (default on; same "
                        "distribution and behaviour logits as encode_actor + actor_step + act)")
    p.add_argument("--v13-lean-critic", action=argparse.BooleanOptionalAction, default=True,
                   help="v13 rollouts: the critic's feature column skips the object token pools (the critic reads "
                        "only the base stems; identical values)")
    p.add_argument("--worker-base", type=int, default=0,
                   help="first game worker id (ids worker_base .. + workers, standby after them; < 128): several "
                        "learners on one machine use disjoint ranges")
    p.add_argument("--mirror-keep", type=float, default=1.0,
                   help="single-character learner: keep only this share of drawn opponents fixed to its own character "
                        "(its lineage's snapshots) - the population league's Mains use 0.25 (1 = off)")
    p.add_argument("--actor-group", type=int, default=1,
                   help="v13: sampler slots per actor process with batched forwards (batched_actor_v13; 1 = one "
                        "process per game, as before; 2 was best on the c3 box)")
    p.add_argument("--actor-max-wait", type=float, default=0.05, help="--actor-group: flush a partial batch after S s")
    p.add_argument("--worker-anchor", action=argparse.BooleanOptionalAction, default=False,
                   help="v13 with --hoist-critic-anchor: the workers compute the KL anchor's prior over their own rollout "
                        "(batched, on the actor cores, persistent anchor state per worker) instead of the learner's "
                        "hoist; the learner keeps the cheap critic part")
    p.add_argument("--collapse-exempt", type=lambda v: tuple(x for x in v.split(",") if x), default=(),
                   metavar="ALARM,...",
                   help="collapse alarm classes that do not stop the run (--auto-stop), e.g. TURTLE_COLLAPSE for the "
                        "population league's main exploiters; every other collapse check stays")
    p.add_argument("--collapse-role", choices=("main", "main_exploiter", "league_exploiter"), default=None,
                   help="role-aware collapse rules (population league): main / league_exploiter = TURTLE at guard rate "
                        "> 0.30, passive > 0.45 or pooled guard crushes per round > 0.80; main_exploiter = stop only for "
                        "passive > 0.50, KL_EXPLOSION, SPAM_COLLAPSE or HOLD_COLLAPSE (default: the v8-v12 rules)")
    p.add_argument("--learner-cores", type=int, default=0,
                   help="Linux: pin the learner to this many whole physical cores (both hyperthreads) and the actor "
                        "workers + their games to the rest (0 = no pinning); e.g. 16 on a c3-highcpu-88 with "
                        "--train-threads 32")
    p.add_argument("--actor-nice", type=int, default=0,
                   help="lower the actor processes' priority (posix os.nice(N); Windows below-normal) so the learner "
                        "threads are not starved (10 gave +20%% end-to-end on c3)")
    p.add_argument("--v13-skip-train", choices=("freeze", "train"), default="freeze",
                   help="v13 threat-skip layers (skip_in / skip_gate / skip_proj): frozen (default) or trained")
    p.add_argument("--kl-card-bits-scale", type=float,
                   help="anchor KL weight of button bits 4 / 5 (card select / use) on direct frames (1 = plain KL)")
    p.add_argument("--kl-skill-scale", type=float,
                   help="weight of an extra binary anchor KL on P(intent in skill intents) (0 = off)")
    p.add_argument("--kl-up-scale", type=float,
                   help="weight of an extra binary anchor KL on P(direction in up directions) on direct frames (0 = off)")
    p.add_argument("--worker-rss-gb", type=float, default=2.4,
                   help="memory guard: resident GiB per rollout worker (workers are capped to fit 85 %% of MemTotal)")
    p.add_argument("--learner-rss-gb", type=float, default=8.0, help="memory guard: resident GiB of the learner")
    p.add_argument("--probe-pack", default="auto",
                   help="collapse monitor pack (soku_ai.probe_v13; auto = data/probes/combo_probe_v1.npz; '' = off)")
    p.add_argument("--reverse-kl", type=float,
                   help="weight (x kl_coef) of an extra reverse KL(anchor || policy) on intent and buttons (0 = off); "
                        "--reverse-kl-btn / --reverse-kl-intent override it per head")
    p.add_argument("--v13-air-frame-control", action="store_true",
                   help="v13: decide every frame (hold 1) in air combos (env.air_combo_lock); recorded in the checkpoint "
                        "config (v13.air_frame_control) so evaluation / live do the same")
    p.add_argument("--vert-train", action="store_true",
                   help="train the vertical-aim input columns (default: frozen at zero and saved in the old layout "
                        "while they are zero; on for a run from a checkpoint that already uses them, e.g. v4b)")
    p.add_argument("--reverse-kl-btn", type=float, default=None, help="reverse KL weight of the buttons (default --reverse-kl)")
    p.add_argument("--reverse-kl-intent", type=float, default=None,
                   help="reverse KL weight of the intent head (default: the buttons' weight)")
    p.add_argument("--v13-skip-lr-scale", type=float, default=0.5,
                   help="--v13-skip-train train: the skip layers' own Adam group runs at this x the actor lr")
    p.add_argument("--opp-pred-lr", type=float,
                   help="learning rate of the prediction head itself (default 1e-3; the backbone keeps --lr)")
    p.add_argument("--infer-elo", type=float,
                   help="inference ELO conditioning (default 2000 for v8, 2200 legacy)")
    p.add_argument("--hoist-critic-anchor", action=argparse.BooleanOptionalAction,
                   help="hoist critic & anchor forward to batched learner pass (default True for v8)")
    p.add_argument("--standby-workers", action=argparse.BooleanOptionalAction,
                   help="enable Phase B lazy standby double-buffer on workers W..2W-1")
    p.add_argument("--prod-opponent-parity", action=argparse.BooleanOptionalAction,
                   help="run neural opponents with production InferenceSpec (v4 T=0.7+guard_gate; default True for v8)")
    p.add_argument("--script-com", action=argparse.BooleanOptionalAction,
                   help="play the COM share of training (--com-fraction, vscom) and the COM gauntlet of the "
                        "validation against the th123_ai script of the opponent character instead of the "
                        "built-in COM (default off; inherited on resume; the validation then reports com_script)")
    p.add_argument("--random-decks", action=argparse.BooleanOptionalAction,
                   help="training matches: each side plays a random one of its four tournament decks "
                        "(validation keeps deck 1)")
    p.add_argument("--deck-pool", help="per-character pool of real players' decks (scripts/build_deck_pool.py)")
    p.add_argument("--pool-p2", type=float, metavar="P", help="probability that the opponent plays a deck from --deck-pool")
    p.add_argument("--pool-p1", type=float, metavar="P", help="probability that the learner plays a deck from --deck-pool")
    p.add_argument("--random-skill-decks", type=float, metavar="P",
                   help="probability that a model opponent brings a random set of skill cards (one variant per "
                        "skill slot) instead of a tournament deck; default 0")
    p.add_argument("--allow-bc-eval", action=argparse.BooleanOptionalAction,
                   help="allow 0-PPO BC checkpoints in --eval-pool (default False for v8)")
    p.add_argument("--strict-best-gate", action=argparse.BooleanOptionalAction,
                   help="enforce multi-metric hard gate before promoting best.pt (default True for v8)")
    p.add_argument("--auto-stop", action=argparse.BooleanOptionalAction,
                   help="auto-early-stop on sustained collapse / stagnation / overcook (default True for v8)")
    p.add_argument("--upgrade-v5", action="store_true",
                   help="zero-shock warm-start a v4 checkpoint into v5 (17-dim prev_action GRU)")
    p.add_argument("--upgrade-v6", action="store_true",
                   help="warm-start a v4 checkpoint into v6 (hold duration head)")
    p.add_argument("--prioritize-com", action=argparse.BooleanOptionalAction,
                   help="sample COM opponents by smoothed BO3 loss rate")
    p.add_argument("--entropy-coef", type=float, default=.001)
    p.add_argument("--kl-coef", type=float, default=.08)
    p.add_argument("--kl-final", type=float, default=.025)
    p.add_argument("--anneal-steps", type=int, default=3000000)
    p.add_argument("--snapshot-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=50, help="0 disables held-out native games/best")
    p.add_argument("--eval-matches", type=int, default=16,
                   help="neural BO3s per validation (cycled over --eval-pool; at least one per entry)")
    p.add_argument("--eval-com-matches", type=int,
                   help="Lunatic COM BO3s per validation (cycled over the gauntlet; 0 = one per entry)")
    p.add_argument("--async-sampling", action=argparse.BooleanOptionalAction,
                   help="overlap rollout collection with the PPO update (one-version policy lag, ~1.6-1.9x fps)")
    p.add_argument("--allow-eval-overlap", action=argparse.BooleanOptionalAction,
                   help="permit --eval-pool entries that are also training opponents (biased validation)")
    p.add_argument("--fresh", action="store_true", help="initialize weights only, e.g. a new exploiter")
    p.add_argument("--seed", type=int, default=7)
    # Distinguish "not specified" from an intentional CLI override on resume.
    p.set_defaults(**dict.fromkeys(DEFAULTS))
    return p


def _compact_rollout_row(row):
    return dict(
        update=row["update"],
        self_guard_eps=row.get("self_guard_eps", 0),
        self_clean_hit_eps=row.get("self_clean_hit_eps", 0),
        guard_rate=row.get("guard_rate", 0.0),
        self_crushes_per_round=row.get("self_crushes_per_round", 0.0),
        self_true_crushes=row.get("self_true_crushes", 0),           # the role-aware TURTLE rule pools these
        rounds_played=row.get("rounds_played", 0),
        passive_rate=row.get("passive_rate", 0.0),
        entropy=row.get("entropy", 3.0),
        top3=row.get("top3", 0.0),
        entropy_dir=row.get("entropy_dir", 1.0),
        far_whiff_a_per_min=row.get("far_whiff_a_per_min", 0.0),
        a_hold_gt10f_rate=row.get("a_hold_gt10f_rate", 0.0),
        hold_hist=row.get("hold_hist"),
        entropy_hold=row.get("entropy_hold", 1.0),
        kl=row.get("kl", 0.0),
        kl_dir=row.get("kl_dir", 0.0),
        kl_btn=row.get("kl_btn", 0.0),
        kl_hold=row.get("kl_hold", 0.0),
        explained_variance=row.get("explained_variance", 0.0),
    )


def train(a):
    from .worker import worker_lock
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with worker_lock(out):
        return _train(a)


def apply_overrides(a):
    """<out-dir>/overrides.json (machine-local, e.g. written by hand on one VM of a league): {"train_threads": 16,
    "actor_group": 1, ...} replaces those arguments of this invocation (and of every resume while the file is
    there), so throughput knobs can be tuned per machine without touching the league's shared config."""
    ov = {}
    # the learner's directory (all its generations / restarts), then this run's out dir
    for p in (Path(a.out_dir).parent / "overrides.json", Path(a.out_dir) / "overrides.json"):
        if p.is_file():
            ov.update(json.loads(p.read_text(encoding="utf8")))
    if not ov:
        return {}
    protected = {"alpha_exploiter", "mx_history"}
    if getattr(a, "alpha_exploiter", False):
        # CLI selects a new recipe. Do not let an old collapse hardening override it;
        # do not overwrite any user override file either. KL anchor is not a sampled opponent.
        protected.update(("kl_coef", "kl_final", "kl_anchor", "collapse_role", "target", "schedule", "init_from", "fresh"))
        if a.collapse_role == "main_exploiter":
            protected.add("bc_anchor_frac")
    valid = {k: v for k, v in ov.items()
             if k.replace("-", "_") not in protected and hasattr(a, k.replace("-", "_"))}
    # population league: an override KL is a base value - the learner's rollback hardening (state.json kl_scale)
    # multiplies it like the league's own KL arguments, so a guard / hand override cannot silently undo it
    scale = 1.0
    try:
        scale = float(json.loads((Path(a.out_dir).parent / "state.json").read_text(encoding="utf8")).get("kl_scale", 1.0))
    except (OSError, ValueError, TypeError):
        pass
    for k, v in valid.items():
        if k.replace("-", "_") in ("kl_coef", "kl_final") and v is not None:
            v = float(v) * scale
        setattr(a, k.replace("-", "_"), v)
    print(json.dumps(dict(overrides=valid, ignored=sorted(set(ov) - set(valid)), kl_scale=scale)), flush=True)
    return valid


def _train(a):
    apply_overrides(a)
    net, weights, ck = load_policy(a.init_from)          # (a v12 rev 1 file comes back converted to the current rev)
    upgraded = False
    had_training = "training" in ck
    if ck["config"].get("feature_version") == 12:
        from .model_v12 import V12_REV
        raw = torch.load(a.init_from, map_location="cpu", weights_only=True)["config"]
        if int((raw.get("v12") or {}).get("rev", 1)) != V12_REV:
            # Converted on load (model_v12.ensure_v12_rev): the saved Adam moments belong to the old parameter
            # shapes, and the workers must load the converted weights (written to initial.pt): a new run.
            upgraded = True
    if getattr(a, "upgrade_v6", False) and ck["config"].get("feature_version") == 4:
        ck = upgrade_v4_to_v6(ck)
        net = SokuActorCritic(ck["config"]["d"], 6, checkpoint_opp_pred(ck)).eval()
        net.load_state_dict(ck["model_state_dict"])
        upgraded = True
    elif getattr(a, "upgrade_v5", False) and ck["config"].get("feature_version") == 4:
        ck = upgrade_v4_to_v5(ck)
        net = SokuActorCritic(ck["config"]["d"], 5, checkpoint_opp_pred(ck)).eval()
        net.load_state_dict(ck["model_state_dict"])
        upgraded = True
    if ck["config"].get("upgraded_to_v12") and "optimizer" not in ck:
        # model_v12.upgrade_to_v12 output: a new run (fresh optimizer and curriculum), the critic is kept.
        upgraded = True

    is_v8 = (net.feature_version >= 8)
    resumed = {} if (a.fresh or upgraded) else ck.get("training", {}).get("settings", {})
    if a.chunk is None and net.feature_version >= 12 and "chunk" not in resumed:
        a.chunk = 64          # v12 default: 64-step BPTT chunks (rollout-steps must be a multiple)

    # Pre-flight BC hard gate check (v8 BC init or explicit --bc-gate-json)
    verify_bc_gate(
        a.init_from,
        ck,
        bc_gate_json=getattr(a, "bc_gate_json", None),
        allow_failed_bc_gate=bool(getattr(a, "allow_failed_bc_gate", False)),
    )

    settings = {} if (a.fresh or upgraded) else ck.get("training", {}).get("settings", {})
    if not a.fresh and not upgraded and "training" in ck:
        # Older PPO runs always used Reimu, regardless of their BC initializer.
        settings = {"p1_char": 0, **settings}

    is_v13 = net.feature_version >= 13
    if is_v13 and a.com_fraction is None:
        # a v13 learner never trains against the COM or the scripted AIs (evaluation-only)
        a.com_fraction = settings.get("com_fraction", 0.0)

    # A pool-only invocation must not silently fall back to the vscom curriculum.
    if a.eval_pool and not settings:
        if a.schedule is None:
            a.schedule = "league"
        if a.com_fraction is None:
            a.com_fraction = 0.25 if is_v8 else 0.0

    for key, default in DEFAULTS.items():
        if getattr(a, key) is None:
            setattr(a, key, settings.get(key, default))
    # memory guard (after --workers is resolved: a resume without --workers takes the saved value)
    cap, mem = memory_capped_workers(a.workers, a.worker_rss_gb or 2.4, a.learner_rss_gb or 8.0)
    if cap < a.workers:
        # 64 x ~2.4 GB rollout workers + the learner on a 173 GB VM were OOM-killed (2026-12-12): cap instead
        print(json.dumps(dict(memory_guard=dict(workers=a.workers, capped_to=cap, mem_gib=round(mem, 1),
                                                per_worker_gb=a.worker_rss_gb, learner_gb=a.learner_rss_gb))), flush=True)
        a.workers = cap
    if a.p1_chars is not None:
        a.p1_chars = tuple(sorted(set(int(c) for c in a.p1_chars)))
        if len(a.p1_chars) == 1:
            a.p1_char, a.p1_chars = a.p1_chars[0], None
        else:
            a.p1_char = a.p1_chars[0]     # validation / bookkeeping default; matches draw from p1_chars
    if a.bc_anchor_frac is None:
        a.bc_anchor_frac = 0.15 if (is_v13 and a.schedule == "league") else 0.0
    mx_alpha = a.alpha_exploiter and a.collapse_role == "main_exploiter"
    if a.alpha_exploiter:
        if not is_v13 or (a.collapse_role, a.schedule) not in (
            ("main_exploiter", "exploiter"), ("league_exploiter", "league")):
            raise ValueError("--alpha-exploiter requires a v13 MX or LX in the correct schedule")
        if mx_alpha:
            a.bc_anchor_frac = 0.
    if a.mx_history and not mx_alpha:
        raise ValueError("--mx-history requires a v13 --alpha-exploiter MX")
    if a.auto_stop_mode is None:
        a.auto_stop_mode = "collapse_only" if (is_v13 and a.schedule == "league") else "full"
    if is_v13:
        # User decision (2026-12-11): all rule/scripted AIs (built-in COM, th123_ai scripts) and all older or
        # polluted models are evaluation-only for v13 - the training pool is the BC anchor, Main snapshots and
        # exploiters (checked below once the pool is known).
        if a.schedule == "vscom" or a.com_fraction > 0 or a.script_com or a.prioritize_com:
            raise ValueError("v13: the COM and the scripted AIs are evaluation-only - use --schedule league or "
                             "exploiter with --com-fraction 0 and without --script-com / --prioritize-com")
    elif a.p1_chars:
        raise ValueError("--p1-chars needs a character-agnostic (v13) learner")

    # Version-aware smart defaults (preserve 100% legacy fv<=7 behavior while enabling Phase 9 defaults on v8)
    if a.kl_threat_scale is None:
        a.kl_threat_scale = 2.0 if is_v8 else 1.0
    if a.hoist_critic_anchor is None:
        a.hoist_critic_anchor = bool(is_v8)
    if a.prod_opponent_parity is None:
        a.prod_opponent_parity = bool(is_v8)
    if a.allow_bc_eval is None:
        a.allow_bc_eval = not is_v8
    if a.strict_best_gate is None:
        a.strict_best_gate = bool(is_v8)
    if a.auto_stop is None:
        a.auto_stop = bool(is_v8)
    if a.infer_elo is None:
        a.infer_elo = float(checkpoint_infer_elo(ck))
    if a.eval_com_opponents is None:
        if is_v8 and a.schedule in ("league", "exploiter"):
            a.eval_com_opponents = LUNATIC_COM_GAUNTLET_8 if a.workers >= 16 else LUNATIC_COM_GAUNTLET_6
        else:
            a.eval_com_opponents = ()
    else:
        a.eval_com_opponents = tuple(int(c) for c in a.eval_com_opponents)
    # v12 probes also read the bundle's extension-packet sidecar (<bundle>_ext.npz, scripts/build_probes.py
    # --attach-ext): by default they run only when it is there; an explicit --probe-bundle without it is an error.
    def _probe_ext(bundle):
        b = Path(bundle)
        return b.with_name(b.stem + "_ext.npz")
    if net.feature_version >= 13:
        # the Tier C probe bundle and scripts/audit_bc.evaluate_probes are v8..v12 features; v13 has its own probes
        # (tools/diag_v13.py), so the old ones are always off for it
        if a.probe_bundle not in (None, "", "none", "off"):
            print(json.dumps(dict(note="v13: old Tier C probes skipped", probe_bundle=a.probe_bundle)), flush=True)
        a.probe_bundle = None
    elif a.probe_bundle is None:
        if (is_v8 and DEFAULT_PROBE_BUNDLE.is_file()
                and (net.feature_version < 12 or _probe_ext(DEFAULT_PROBE_BUNDLE).is_file())):
            a.probe_bundle = str(DEFAULT_PROBE_BUNDLE.resolve())
        else:
            a.probe_bundle = None
    elif isinstance(a.probe_bundle, str) and a.probe_bundle.strip().lower() in ("", "none", "off"):
        a.probe_bundle = None
    else:
        a.probe_bundle = str(Path(a.probe_bundle).resolve())
        if net.feature_version >= 12 and not _probe_ext(a.probe_bundle).is_file():
            raise ValueError(f"v12 probes need {_probe_ext(a.probe_bundle)} (scripts/build_probes.py --attach-ext "
                             f"--out {a.probe_bundle}), or pass --probe-bundle none")

    # `opponents` (which characters the COM and character-agnostic pool models play) may widen on resume: it only
    # changes who the learner meets from here on, validation has its own --eval-com-opponents, and the per-character
    # COM records simply gain entries.
    def _same_task(k):
        if not settings:
            return True
        if k == "p1_chars":       # saved as a tuple, maybe read back as a list; None / missing = one character
            return tuple(sorted(settings.get(k) or ())) == tuple(a.p1_chars or ())
        return k not in settings or settings[k] == getattr(a, k)
    if not all(_same_task(k) for k in ("schedule", "difficulties", "p1_char", "p1_chars")):
        raise ValueError("changed curriculum/validation task: initialize a new --out-dir with --fresh")
    if (
        min(
            a.updates, a.rollout_steps, a.chunk, a.epochs, a.batch_chunks, a.train_threads or 1,
            a.anneal_steps, a.snapshot_every, a.eval_matches, a.promote_streak,
        ) < 1
        or not 1 <= a.workers <= 64
        or (a.standby_workers and a.workers * 2 > 128)
        or a.worker_base < 0 or a.worker_base + a.workers * (2 if a.standby_workers else 1) > 128
        or a.rollout_steps % a.chunk
        or a.eval_every < 0
        or a.eval_com_matches < 0
        or not 0 <= a.com_fraction <= 1
        or not 0 <= a.pfsp_hard_frac <= 1
        or not 0 <= a.bc_anchor_frac < 1
        or any(i not in range(20) for i in (a.p1_chars or ()))
        or not 0 <= a.promote_rate <= 1
        or min(a.kl_coef, a.kl_final, a.entropy_coef, a.opp_pred_coef) < 0
        or a.lr <= 0
        or not all(
            math.isfinite(x)
            for x in (
                a.lr, a.critic_lr, a.vf_coef, a.kl_btn_scale, a.kl_dir_scale,
                a.kl_threat_scale, a.entropy_btn_scale, a.clip, a.infer_elo, a.opp_pred_coef,
            )
        )
        or a.critic_lr <= 0
        or a.vf_coef <= 0
        or min(a.kl_btn_scale, a.kl_dir_scale, a.kl_threat_scale, a.entropy_btn_scale) < 0
        or not 0 <= a.gamma <= 1
        or not 0 <= a.gae_lambda <= 1
        or not 0 < a.clip < 1
        or a.critic_warmup < 0
        or not a.difficulties
        or any(i not in range(4) for i in a.difficulties)
        or not a.opponents
        or any(i not in range(20) for i in a.opponents)
        or any(i not in range(20) for i in a.eval_com_opponents)
        or a.eval_com_difficulty not in range(4)
    ):
        raise ValueError("invalid schedule, rollout, or optimizer arguments")
    if a.schedule == "exploiter" and not a.target:
        raise ValueError("--target required")

    from .fast_gru import configure_cpu_threads, cpu_bf16_support, resolve_bf16
    pin = physical_core_split(a.learner_cores) if getattr(a, "learner_cores", 0) else None
    if pin is not None:
        import os
        os.sched_setaffinity(0, pin[0])          # this (learner) process and its torch threads; workers re-pin
        print(json.dumps(dict(learner_cpus=len(pin[0]), actor_cpus=len(pin[1]))), flush=True)
    learner_threads, thread_notes = configure_cpu_threads(a.train_threads or None)
    use_bf16 = resolve_bf16(getattr(a, "bf16", "auto"), feature_version=net.feature_version)
    print(json.dumps({"learner_threads": learner_threads, "cpu_bf16": cpu_bf16_support(), "bf16_autocast": use_bf16,
                      **({"thread_notes": thread_notes} if thread_notes else {})}), flush=True)
    torch.manual_seed(a.seed)
    input_layers_changed = False
    if net.feature_version == 12 and a.netplay_input_delay is not None:
        # v12 observes its pending inputs: the input layers grow by 15 zero columns per delayed frame.
        from .model_v12 import set_v12_input_delay
        widened = set_v12_input_delay(ck, int(a.netplay_input_delay))
        if widened is not ck:
            # The workers must load these weights (written to initial.pt below), not the narrower checkpoint.
            input_layers_changed = True
        ck = widened
        net = net_from_checkpoint(ck).eval()
        net.load_state_dict(ck["model_state_dict"])
    # an all-character learner (--p1-chars) leaves character-agnostic snapshots: opponents draw their character
    cfg = {**ck["config"], "character": None if a.p1_chars else a.p1_char,
           "characters": list(a.p1_chars) if a.p1_chars else None}
    if net.feature_version >= 13 and a.v13_air_frame_control:
        cfg["v13"] = {**(cfg.get("v13") or {}), "air_frame_control": True}       # evaluation / live follow it
    from .policy import checkpoint_delay8
    v13_k_process = net.feature_version >= 13 and (
        a.v13_delay_process == "on" or (a.v13_delay_process == "auto" and checkpoint_delay8(ck)))
    if v13_k_process and a.netplay_input_delay is not None:
        raise ValueError("--v13-delay-process draws K per frame: drop --netplay-input-delay")
    if a.netplay_input_delay is not None:
        if not 0 <= a.netplay_input_delay <= 10:
            raise ValueError("--netplay-input-delay must be in 0..10")
        if net.feature_version >= 13:
            # v13 reads K = 0..3 pending inputs natively (no widening) and was trained with an observation delay of
            # 4 (min 2) - the delay the live agent keeps for it online too (run_agent.py); only K changes
            if not 0 <= a.netplay_input_delay <= 8:
                raise ValueError("v13: --netplay-input-delay must be in 0..8")
            cfg.update(input_delay=int(a.netplay_input_delay))
            net.input_delay = int(a.netplay_input_delay)
        else:
            cfg.update(delay=0, delay_min=0, input_delay=int(a.netplay_input_delay))
    if is_v8:
        cfg["infer_elo"] = float(a.infer_elo)
    # Auxiliary opponent-prediction head: a checkpoint that has one keeps it (load_policy built it from the
    # config); --opp-pred-coef > 0 on a checkpoint without one attaches a freshly initialised head.
    if net.feature_version >= 13 and a.opp_pred_coef > 0:
        raise ValueError("v13 trains its opponent-prediction heads in BC; run PPO with --opp-pred-coef 0")
    new_opp_head = a.opp_pred_coef > 0 and net.opp_pred is None
    if new_opp_head:
        net.add_opp_pred(N_CLASSES)
        cfg["opp_pred"] = {"horizon": HORIZON, "classes": N_CLASSES}
    opp_head = list(net.opp_pred.parameters()) if net.opp_pred is not None else []
    if getattr(net, "threat_skip", False):
        # v13 threat skip (skip_in / skip_gate / skip_proj): its BC solution is extreme (skip vector rms ~33, gates
        # saturated, two button channels at -248 / +204) and carries half of the button head's input; PPO steps on
        # it move the buttons a lot. Default: frozen (requires_grad off; the optimizer groups stay the same, so a
        # saved optimizer state still loads). --v13-skip-train train lets it learn with the rest.
        n_skip = apply_v13_skip_policy(net, getattr(a, "v13_skip_train", "freeze"))
        print(json.dumps(dict(v13_threat_skip=getattr(a, "v13_skip_train", "freeze"), params=n_skip)), flush=True)
    if is_v13 and not a.vert_train:
        freeze_vert_columns(net)
    actor, critic = parameter_groups(net)
    cont = [net.action_continuity.weight] if net.feature_version == 5 else []
    cont_ids = {id(p) for p in cont}
    opp_ids = {id(p) for p in opp_head}
    actor_main = [p for p in actor if id(p) not in cont_ids and id(p) not in opp_ids]
    groups = [{"params": actor_main}, {"params": critic}]
    lrs = [a.lr, a.critic_lr]
    if cont:
        groups.append({"params": cont})
        lrs.append(min(1e-3, a.lr * 10))
    if opp_head:
        lrs.append(a.opp_pred_lr)
        if not new_opp_head:
            groups.append({"params": opp_head})
    # AMX learners (bf16 autocast on): the fused CPU Adam kernel; fp32 runs keep the default implementation.
    opt, state, lrs = build_optimizer(net, a, ck, groups, lrs, a.fresh or upgraded,
                                      dict(fused=True) if use_bf16 else {})
    if new_opp_head:
        # Its own last group, added after the saved optimizer state (which has no such group) is restored,
        # so switching the feature on in a running experiment keeps the Adam moments of everything else.
        opt.add_param_group({"params": opp_head})
    if a.prioritize_com:
        state.setdefault("com_pool", {})
    # Preserve an already-trained v4 PPO critic across --upgrade-v5 unless explicitly reinitialized.
    changed = initialize_critic(
        net,
        {"training": True} if (upgraded and had_training) else ck,
        a.reinit_critic_from_actor,
    )
    if upgraded:
        changed = True
        state["warmup_start"] = state["updates"]
    elif changed:
        for p in critic:
            opt.state.pop(p, None)
        state["warmup_start"] = state["updates"]
    if a.critic_rewarm and a.critic_rewarm_tag and state.get("critic_rewarm_tag") != a.critic_rewarm_tag:
        # the value targets moved (reward / gamma switch on a resumed run): critic-only updates from here on
        state["warmup_start"] = state["updates"]
        state["critic_rewarm_tag"] = a.critic_rewarm_tag
        state["critic_rewarm_n"] = int(a.critic_rewarm)
        print(json.dumps(dict(critic_rewarm=a.critic_rewarm, tag=a.critic_rewarm_tag, at_update=state["updates"])),
              flush=True)
    if input_layers_changed:
        # New input columns: the saved Adam moments of the widened query layers no longer fit them.
        for p in net.parameters():
            st = opt.state.get(p)
            if st and "exp_avg" in st and st["exp_avg"].shape != p.shape:
                opt.state.pop(p, None)
        changed = True
    for group, lr in zip(opt.param_groups, lrs):
        group["lr"] = lr

    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    if latest.exists() and (latest != Path(a.init_from).resolve() or a.fresh):
        raise FileExistsError("use a new --out-dir or resume its latest.pt")

    if isinstance(a.target, str):               # inherited from saved settings (a frozen path, or several)
        a.target = [a.target]
    targets = [freeze_input(t, out) for t in a.target] if a.target else []
    target = targets[0] if targets else None
    eval_pool = [freeze_input(p, out) for p in a.eval_pool] if a.eval_pool else None
    # Fail fast if a 0-PPO BC sandbag was put in --eval-pool under anti-optimism gate
    if eval_pool:
        validate_neural_opponents(eval_pool, allow_bc_eval=a.allow_bc_eval)
    if state["best"] is not None and (
        eval_pool != settings.get("eval_pool") or a.aggression != settings.get("aggression", 1.)
        # The COM gauntlet is part of the validation score: scripted and built-in opponents do not compare.
        or bool(a.script_com) != bool(settings.get("script_com", False))
    ):
        raise ValueError("changed validation task: use --fresh for a new run")

    paths = [freeze_input(p, out) for p in [a.kl_anchor, *a.opponent_pool]]
    mx_lines = None
    mx_history = []
    if mx_alpha:
        from . import mx_curriculum
        mx_history = [freeze_input(p, out) for p in a.mx_history]
        mx_lines = mx_curriculum.make_lines(zip(a.target, targets), zip(a.mx_history, mx_history), paths[0])
        mx_book = mx_curriculum.init_book(state, mx_lines, out / "metrics.jsonl")
        print(json.dumps(dict(mx_ladder=mx_lines, kl=[a.kl_coef, a.kl_final],
                              anchor=paths[0], bc_anchor_frac=a.bc_anchor_frac)), flush=True)
    # the exploiter target(s) may change between invocations (the population league points its main exploiters at
    # the newest Main snapshots); the KL anchor may not
    if settings.get("kl_anchor") and Path(settings["kl_anchor"]).name != Path(paths[0]).name:
        raise ValueError("changed kl_anchor: use --fresh for a new run")

    # Serialize settings with primitive types only (no Path objects -> weights_only=True safe!)
    saved_settings = {}
    for key in DEFAULTS:
        val = getattr(a, key)
        if isinstance(val, Path):
            val = str(val)
        saved_settings[key] = val
    saved_settings.update(kl_anchor=paths[0], target=targets if len(targets) > 1 else target, eval_pool=eval_pool)
    saved_settings.update(v13_skip_train=a.v13_skip_train, v13_skip_lr_scale=a.v13_skip_lr_scale)
    if a.collapse_role is not None or "collapse_role" in settings:
        # the collapse rules changed (role-aware rules, population league): alarms recorded under the old rules do
        # not count towards a sustained collapse under the new ones
        if settings.get("collapse_role") != a.collapse_role:
            state["rollout_alarm_history"] = []
            state["val_history"] = [dict(v, alarms=[]) for v in state.get("val_history", [])]
        saved_settings["collapse_role"] = a.collapse_role
    if not a.opp_pred_coef:
        del saved_settings["opp_pred_coef"]  # off: the checkpoint is exactly what it was before the flag existed
        saved_settings.pop("opp_pred_lr", None)
    if not a.script_com:
        del saved_settings["script_com"]  # likewise
    state["settings"] = saved_settings

    old_anchor = settings.get("kl_anchor")
    if old_anchor != paths[0] and old_anchor in state["pool"]:
        state["pool"][paths[0]] = state["pool"].pop(old_anchor)
    for path in paths:
        state["pool"].setdefault(path, [0, 0])
    active_pool = active_training_pool(state["pool"], paths, is_v13=is_v13,
                                       schedule=a.schedule, role=a.collapse_role)
    if active_pool is not state["pool"]:
        print(json.dumps(dict(active_pool=dict(history=len(state["pool"]), active=len(active_pool),
                                              files=[Path(p).name for p in active_pool]))), flush=True)
    if eval_pool:
        # Keep the historical overlap check: retiring a policy does not make it unseen.
        train_names = {Path(p).name for p in [*state["pool"], *targets, *mx_history]}
        train_names.update(state.get("mx_payoff_v1", {}))
        overlap = sorted(Path(p).name for p in eval_pool if Path(p).name in train_names)
        if overlap:
            msg = f"--eval-pool overlaps training opponents/anchor: {overlap}"
            if not a.allow_eval_overlap:
                raise ValueError(msg + " (validation would be biased; pass --allow-eval-overlap to accept)")
            print(f"[WARN] {msg}", file=sys.stderr, flush=True)
    for path in [*active_pool, *targets, *mx_history]:
        if not Path(path).is_file() or Path(path) in (latest, out / "best.pt"):
            raise ValueError(f"missing or mutable opponent/anchor: {path}; use a frozen snapshot")
    if is_v13:
        check_v13_training_pool(paths[0], [*active_pool, *targets, *mx_history])
    if state["stage"] >= len(a.difficulties):
        raise ValueError("resume with the original difficulty list, or use --fresh")

    # Learner-side hoisted anchor setup (when enabled)
    anchor_net = anchor_w = anchor_h = None
    anchor_fv = None
    anchor_layout = None
    anchor_elo = 2200.0
    if a.hoist_critic_anchor:
        anchor_net, anchor_w, anchor_ck = load_policy(paths[0])
        if "training" in anchor_ck:
            raise ValueError("--kl-anchor must be a human BC checkpoint, not a learned PPO policy")
        anchor_net.requires_grad_(False)
        anchor_fv = anchor_net.feature_version
        if (anchor_fv >= 12) != (net.feature_version >= 12):
            raise ValueError("a v12 learner needs a v12 --kl-anchor (e.g. an upgraded imitation model) and vice versa")
        anchor_elo = checkpoint_infer_elo(anchor_ck)
        anchor_h = torch.zeros((a.workers, anchor_net.gru.hidden_size), dtype=torch.float32)
        anchor_layout = feature_layout(anchor_ck)
        learner_delay = int(getattr(net, "input_delay", 0) or 0)
        if anchor_fv >= 12 and anchor_layout[1] and anchor_layout[1] != learner_delay:
            raise ValueError(f"the KL anchor observes {anchor_layout[1]} pending inputs, the learner {learner_delay}: "
                             "use an anchor without input delay or with the learner's")

    use_suite = bool(is_v8 or a.eval_com_opponents or a.strict_best_gate or a.probe_bundle)

    def payload():
        sd = net.state_dict()
        if is_v13 and not a.vert_train:
            # the vertical columns are frozen at zero: saved in the pre-vertical layout, loadable by older code
            from .model_v13 import narrow_vert
            sd = narrow_vert(sd)
        return dict(
            config=cfg,
            model_state_dict=sd,
            optimizer=opt.state_dict(),
            training=state,
            rng=torch.get_rng_state(),
        )

    current = str(Path(a.init_from).resolve())
    start = time.perf_counter()
    start_steps = state["global_steps"]
    early_stop_info = None

    with ExitStack() as stack:
        if changed:
            # Worker values/bootstraps (including rollout zero) must come from
            # the exact initialized critic, not the unmodified input checkpoint.
            init_dir = Path(stack.enter_context(TemporaryDirectory(dir=out)))
            initial = init_dir / "initial.pt"
            atomic_save(initial, payload())
            current = str(initial)

        pools = []
        pool_factory = ProcessPoolExecutor

        if is_v13 and a.actor_group > 1:
            # batched v13 actors: a.actor_group sampler slots per process, their forwards batched per net
            # (batched_actor_v13: one actor-group process per a.actor_group workers, spawn start)
            from .batched_actor_v13 import GroupFactory
            pool_factory = GroupFactory(a.workers, a.actor_group, dict(max_wait=a.actor_max_wait, nice=a.actor_nice))
        elif pin is not None:
            pool_factory = partial(_PinPool, pin[1], a.actor_nice)
        elif a.actor_nice:
            pool_factory = partial(_NicePool, a.actor_nice)
        for i in range(a.workers):
            # game worker ids: worker_base + i (+ workers for the standby games); two learners on one machine
            # take disjoint ranges (population league)
            wb = a.worker_base
            standby_i = (wb + a.workers + i) if a.standby_workers else None
            if a.hoist_critic_anchor or a.standby_workers or wb:
                init_args = (wb + i, paths[0], a.seed + start_steps, a.hoist_critic_anchor, standby_i, anchor_fv,
                             anchor_layout)
            else:
                init_args = (i, paths[0], a.seed + start_steps)
            pools.append(stack.enter_context(pool_factory(1, initializer=initialize, initargs=init_args)))

        def close_games():
            nonlocal anchor_h
            # A dead sampler must not prevent healthy slots later in the list
            # from receiving CLOSE. A dead process also releases its native job.
            futures = []
            errors = []
            for pool in pools:
                try:
                    futures.append(pool.submit(close_slot))
                except Exception as exc:
                    errors.append(exc)
            for fut in futures:
                try:
                    fut.result()
                except Exception as exc:
                    errors.append(exc)
            if anchor_h is not None:
                anchor_h = torch.zeros_like(anchor_h)
            if errors:
                raise ExceptionGroup("sampler cleanup", errors)

        # Runs before shutting down executors, including exceptions and Ctrl-C.
        stack.callback(close_games)

        def submit_collect(path):
            stage = state["stage"]
            mx_draw = mx_curriculum.probabilities(mx_lines, mx_book)[0] if mx_lines else None
            pool_chars = state.get("pool_chars", {})
            if active_pool is not state["pool"]:
                pool_chars = {p: pool_chars[p] for p in active_pool if p in pool_chars}
            difficulty = a.difficulties[stage] if a.schedule == "vscom" else 3
            com = round(a.workers * a.com_fraction)
            if a.workers > 1 and 0 < a.com_fraction < 1:
                com = min(a.workers - 1, max(1, com))
            futures = []
            for i, pool in enumerate(pools):
                dual = a.schedule == "exploiter" or (a.schedule == "league" and i >= com)
                plan = dict(
                    dual=dual,
                    p1_char=a.p1_char,
                    opponents=a.opponents,
                    difficulty=difficulty,
                    pool=({t: [0, 0] for t in targets} | ({paths[0]: [0, 0]} if a.bc_anchor_frac > 0 else {}))
                    if a.schedule == "exploiter" else active_pool,
                    aggressive=a.schedule == "exploiter" and a.exploiter_bonus,
                    reward_profile=a.reward_profile,
                    aggression=a.aggression,
                    aggression_range=a.aggression_range,
                    prod_opponent_parity=a.prod_opponent_parity,
                    random_decks=a.random_decks,
                    random_skill_decks=a.random_skill_decks,
                    deck_pool=a.deck_pool,
                    pool_p1=a.pool_p1,
                    pool_p2=a.pool_p2,
                    infer_elo=a.infer_elo,
                )
                # league options (each only when on, so an older run's plans are exactly what they were)
                if a.p1_chars:
                    plan["p1_chars"] = list(a.p1_chars)
                    if a.p1_char_pfsp:
                        plan["p1_char_weights"] = p1_char_weights(a.p1_chars, state.get("p1_char_pool", {}))
                if is_v13:
                    plan["pool_chars"] = pool_chars
                if mx_draw:
                    plan["mx_draw"] = mx_draw
                if a.pfsp_hard_frac < 1:
                    plan["pfsp_hard_frac"] = a.pfsp_hard_frac
                if a.mirror_keep < 1 and not a.p1_chars:
                    plan["mirror_keep"] = a.mirror_keep
                if is_v13 and a.worker_anchor and a.hoist_critic_anchor:
                    plan["worker_anchor"] = paths[0]     # the KL anchor's prior is computed by the workers
                if is_v13:
                    if a.v13_fused_actor and a.actor_group <= 1:
                        plan["v13_fused"] = True      # one traced call per decision (ppo_v13.fused_act)
                    if a.v13_lean_critic:
                        plan["v13_lean_critic"] = True   # critic column without object pools (stems are exact)
                if v13_k_process:
                    plan["v13_k_process"] = (dict(p_step=a.v13_k_step_prob) if a.v13_k_step_prob is not None
                                             else True)
                if a.v13_air_frame_control:
                    plan["v13_air_fc"] = True       # env.air_combo_lock: decide every frame in air combos
                if a.schedule == "league" and a.bc_anchor_frac > 0:
                    plan.update(anchor_path=paths[0], bc_anchor_frac=a.bc_anchor_frac)
                elif a.schedule == "exploiter" and a.bc_anchor_frac > 0:
                    # an exploiter's anchor quota: this share of its matches against the BC anchor, the rest against
                    # its target(s) (the anchor takes no part in the target draw)
                    plan.update(anchor_path=paths[0], bc_anchor_frac=a.bc_anchor_frac, anchor_quota_only=True)
                if a.opp_pred_coef > 0:
                    plan["opp_pred"] = cfg["opp_pred"]["horizon"]  # workers attach the labels to their rollouts
                if a.script_com:
                    plan["script_com"] = True  # COM matches are played by the scripted AI of that character
                if a.prioritize_com and not dual:
                    plan["com_weights"] = com_weights(
                        state, SCRIPT_COM_KEY if a.script_com else difficulty, a.opponents
                    )
                futures.append(pool.submit(collect, path, a.rollout_steps, plan))
            return futures, stage, difficulty

        # --async-sampling: workers collect rollout k+1 with the pre-update weights while the learner
        # trains on rollout k (one policy version of lag; PPO's ratio is taken against the stored
        # behaviour log-probs, so the clipped objective stays correct). Off by default.
        pending = None
        for it in range(a.updates):
            cycle = time.perf_counter()
            if pending is None:
                pending = submit_collect(current)
            futures, stage, difficulty = pending
            pending = None
            rolls = [f.result() for f in futures]
            sampled = time.perf_counter()
            if a.async_sampling and it + 1 < a.updates:
                pending = submit_collect(current)

            # Phase A learner-hoisted batched critic V(s_t), exact V(h_T, s_T) bootstrap & persistent anchor_h
            if a.hoist_critic_anchor and rolls and "hidden_next" in rolls[0]:
                anchor_h = compute_hoisted_critic_and_anchor(
                    net,
                    anchor_net,
                    anchor_w,
                    rolls,
                    anchor_h=anchor_h,
                    infer_elo=a.infer_elo,
                    anchor_elo=anchor_elo,
                )
            hoisted = time.perf_counter()

            coef = a.kl_coef + (a.kl_final - a.kl_coef) * min(1, state["global_steps"] / a.anneal_steps)
            is_critic_only = (state["updates"] - state.get("warmup_start", 0)) < max(
                a.critic_warmup, state.get("critic_rewarm_n", 0) if state.get("critic_rewarm_tag") else 0)
            update_kw = dict(
                chunk=a.chunk,
                batch_chunks=a.batch_chunks,
                epochs=a.epochs,
                kl_coef=coef,
                entropy_coef=a.entropy_coef,
                gamma=a.gamma,
                gae_lambda=a.gae_lambda,
                clip=a.clip,
                vf_coef=a.vf_coef,
                kl_btn_scale=a.kl_btn_scale,
                kl_dir_scale=a.kl_dir_scale,
                entropy_btn_scale=a.entropy_btn_scale,
                critic_only=is_critic_only,
            )
            if a.kl_threat_scale != 1.0 or is_v8:
                update_kw["kl_threat_scale"] = a.kl_threat_scale
            rk_btn = a.reverse_kl if a.reverse_kl_btn is None else a.reverse_kl_btn
            rk_int = rk_btn if a.reverse_kl_intent is None else a.reverse_kl_intent
            if is_v8 and (rk_btn or rk_int):
                # light Jeffreys: KL(anchor || policy) per head - intent (each skill motion held up individually from
                # update 0) and buttons, each x kl_coef
                update_kw["reverse_kl"] = rk_btn
                update_kw["reverse_kl_intent"] = rk_int
            if is_v8 and (a.kl_card_bits_scale != 1.0 or a.kl_skill_scale or a.kl_up_scale):
                # rare-action anchor KL (user directive 2026-12-12): card bits 4/5, P(skill intent), P(up direction)
                update_kw["rare_kl"] = dict(card_bits_scale=a.kl_card_bits_scale, skill_scale=a.kl_skill_scale,
                                            up_scale=a.kl_up_scale)
            if is_v8 or a.infer_elo != 2200.0:
                update_kw["infer_elo"] = a.infer_elo
            if a.opp_pred_coef > 0:
                update_kw["opp_pred_coef"] = a.opp_pred_coef
            if use_bf16:
                update_kw["bf16"] = True
            losses = update(net, weights, opt, rolls, **update_kw)
            learned = time.perf_counter()

            m = Metrics()
            episodes = []
            for r in rolls:
                m.merge(r["metrics"])
                episodes.extend(r["episodes"])
            completed = [e for e in episodes if e["complete"]]
            record_episodes(state, episodes, a.prioritize_com, per_char=is_v13)
            if mx_lines:
                mx_scores = mx_curriculum.record(mx_lines, mx_book, episodes)
            state["global_steps"] += m.frames
            state["updates"] += 1
            step = state["global_steps"]
            u = state["updates"]

            snap = out / f"snapshot_{step:012}.pt"
            if u % a.snapshot_every == 0:
                state["pool"].setdefault(str(snap), [0, 0])
                atomic_save(snap, payload())
            atomic_save(latest, payload())
            if a.async_sampling:
                # Workers may still be opening the previous behaviour file while we write; rotate
                # three private copies instead of replacing latest.pt under a reader (Windows).
                behaviour = out / f"_behaviour_{u % 3}.pt"
                atomic_save(behaviour, payload())
                current = str(behaviour)
            else:
                current = str(latest)

            row = dict(
                global_steps=step,
                update=u,
                difficulty=difficulty,
                stage=stage,
                schedule=a.schedule,
                kl_coef=coef,
                sample_seconds=sampled - cycle,
                hoist_seconds=hoisted - sampled,
                update_seconds=learned - hoisted,
                completed_bo3=len(completed),
                episodes=episodes,
                orb_breaks=dict(self=m.self_breaks, opponent=m.opp_breaks),
                win_rate=sum(e["win"] for e in completed) / len(completed) if completed else None,
                mean_ep_reward=sum(e["reward"] for e in completed) / len(completed) if completed else None,
                worker_pids=[r["pids"] for r in rolls],
                worker_opponents=[r["opponents"] for r in rolls],
                **losses,
                **m.report(extended=True),
            )
            if mx_lines:
                row["mx_bo3"] = mx_scores
                row["mx_gate_next"] = mx_curriculum.probabilities(mx_lines, mx_book)[1]
            if any("v13_k_hist" in r for r in rolls):
                row["v13_k_hist"] = [sum(r["v13_k_hist"][i] for r in rolls if "v13_k_hist" in r) for i in range(9)]
                row["v13_lag_hist"] = [sum(r["v13_lag_hist"][i] for r in rolls if "v13_lag_hist" in r) for i in range(10)]
            row["game_failures"] = sum(int(r.get("game_failures", 0)) for r in rolls if isinstance(r, dict))
            if a.script_com:
                # Matches started in this update: played by a script / fallen back to the built-in COM because
                # the character's script could not be used; Lua errors (each restarts the script).
                for k in ("matches", "fallbacks", "errors"):
                    row[f"script_com_{k}"] = sum(r.get("script_com", {}).get(k, 0) for r in rolls)
            if net.has_hold:
                hh = [sum(r.get("hold_hist", [0, 0, 0, 0])[k] for r in rolls) for k in range(4)]
                row["hold_hist"] = hh

            # Rolling training alarm monitoring
            alarm_win = state.setdefault("rollout_alarm_window", [])
            alarm_win.append(_compact_rollout_row(row))
            if len(alarm_win) > 20:
                del alarm_win[:-20]
            roll_chk = check_rollout_alarms(alarm_win, post_warmup=not is_critic_only, role=a.collapse_role)
            row["alarms"] = roll_chk["alarms"]
            row["warnings"] = roll_chk["warnings"]
            roll_hist = state.setdefault("rollout_alarm_history", [])
            roll_hist.append(dict(update=u, alarms=roll_chk["alarms"]))
            if len(roll_hist) > 30:
                del roll_hist[:-30]
            if roll_chk["alarms"]:
                print(f"[ALARM] u={u} step={step} alarms={roll_chk['alarms']}", file=sys.stderr, flush=True)
            if roll_chk["warnings"]:
                print(f"[WARN] u={u} step={step} warnings={roll_chk['warnings']}", file=sys.stderr, flush=True)

            if a.eval_every and u % a.eval_every == 0:
                # an all-character learner is validated with one of its characters per validation, in turn
                val_char = a.p1_chars[(u // a.eval_every) % len(a.p1_chars)] if a.p1_chars else a.p1_char
                if a.standby_workers:
                    eval_wids = [pool.submit(pause_standby).result() for pool in pools]
                else:
                    # Free these exact slots first. In-flight games were bootstrapped at rollout end;
                    # they are never entered as validation wins/losses or PFSP observations.
                    close_games()
                    eval_wids = list(range(a.worker_base, a.worker_base + a.workers))

                try:
                    if not use_suite:
                        val = evaluate(
                            latest,
                            max(a.eval_matches, len(eval_pool or [])),
                            a.workers,
                            difficulty,
                            a.opponents,
                            True,
                            False,
                            a.seed,
                            target if a.schedule == "exploiter" and not eval_pool else None,
                            p1_char=val_char,
                            aggression=a.aggression,
                            eval_pool=eval_pool,
                            worker_ids=eval_wids,
                            prod_opponent_parity=a.prod_opponent_parity,
                            allow_bc_eval=a.allow_bc_eval,
                            infer_elo=a.infer_elo,
                            **(dict(script_com=True) if a.script_com else {}),
                        )
                        (out / f"validation_{step}.json").write_text(json.dumps(val, indent=2), encoding="utf8")
                        score = [difficulty, val["bo3_win_rate"], val["avg_hp_diff"]]
                        best = record_validation(
                            state, score, a.schedule, len(a.difficulties), a.promote_rate, a.promote_streak
                        )
                        row.update(validation_win_rate=score[1], next_stage=state["stage"], best_promoted=best)
                    else:
                        suite_neu = (
                            eval_pool
                            if eval_pool
                            else ([target] if a.schedule == "exploiter" and target else None)
                        )
                        suite_com = (
                            a.eval_com_opponents
                            if a.eval_com_opponents
                            else (a.opponents if a.schedule == "vscom" else None)
                        )
                        n_neu = max(a.eval_matches, len(suite_neu)) if suite_neu else None
                        n_com = (
                            max(a.eval_com_matches or (0 if suite_neu else a.eval_matches), len(suite_com))
                            if suite_com else None
                        )
                        val_diff = difficulty if a.schedule == "vscom" else a.eval_com_difficulty
                        val = evaluate_suite(
                            latest,
                            neural_pool=suite_neu,
                            neural_matches=n_neu,
                            com_opponents=suite_com,
                            com_matches=n_com,
                            workers=a.workers,
                            worker_ids=eval_wids,
                            difficulty=val_diff,
                            p1_char=val_char,
                            use_macro=True,
                            deterministic=False,
                            seed=a.seed,
                            aggression=a.aggression,
                            prod_opponent_parity=a.prod_opponent_parity,
                            allow_bc_eval=a.allow_bc_eval,
                            infer_elo=a.infer_elo,
                            probe_bundle=a.probe_bundle,
                            probe_threads=learner_threads,
                            **(dict(script_com=True) if a.script_com else {}),
                        )
                        gate = evaluate_ppo_best_gate(
                            val.get("neural"),
                            val.get("com_lunatic"),
                            val.get("probes"),
                            p1_char=val_char,
                            hold_hist=val.get("hold_hist"),
                            entropy_hold=row.get("entropy_hold") if net.has_hold else None,
                            combined_rep=val.get("combined"),
                        )
                        if val.get("com_script"):
                            # --script-com: the COM term of the score is the scripted gauntlet (win-rate lower
                            # bound and HP margin of com_script). The behaviour checks of the gate still run on
                            # all validation matches; its "Lunatic COM collapse" rule (< 25% wins) is calibrated
                            # for the built-in COM and is applied only to matches that fell back to it.
                            gate["score"] = compute_composite_score(val.get("neural"), val["com_script"])
                            gate["score_com"] = "com_script"
                        val_alarms = check_val_alarms(
                            val.get("neural"),
                            val.get("com_lunatic"),
                            val.get("probes"),
                            hold_hist=val.get("hold_hist"),
                            entropy_hold=row.get("entropy_hold") if net.has_hold else None,
                            combined_rep=val.get("combined"),
                        )
                        val["best_gate"] = gate
                        val["alarms"] = val_alarms
                        (out / f"validation_{step}.json").write_text(json.dumps(val, indent=2), encoding="utf8")

                        neu_wr = val["neural"]["bo3_win_rate"] if val.get("neural") else None
                        com_wr = val["com_lunatic"]["bo3_win_rate"] if val.get("com_lunatic") else None
                        if val.get("com_script"):
                            com_wr = val["com_script"]["bo3_win_rate"]
                        state.setdefault("val_history", []).append(dict(
                            update=u,
                            global_steps=step,
                            passed=gate["passed"],
                            score=gate["score"],
                            alarms=val_alarms,
                            com_win_rate=com_wr,
                            neural_win_rate=neu_wr,
                            combined_hp_diff=val.get("avg_hp_diff"),
                        ))

                        score = [val_diff, gate["score"], float(val.get("avg_hp_diff") or 0.0)]
                        eligible = not (a.strict_best_gate and not gate["passed"])
                        if not eligible:
                            print(
                                f"[BEST_BLOCKED] u={u} step={step} score={gate['score']:.3f} "
                                f"reasons={gate['reasons']}",
                                file=sys.stderr,
                                flush=True,
                            )
                        # Curriculum promotion compares the raw COM win rate (vscom), never the LCB composite.
                        promote_wr = com_wr if com_wr is not None else val.get("bo3_win_rate")
                        best = record_validation(
                            state, score, a.schedule, len(a.difficulties), a.promote_rate, a.promote_streak,
                            promote_value=promote_wr, eligible=eligible,
                        )
                        if val_alarms:
                            print(f"[ALARM] val u={u} step={step} alarms={val_alarms}", file=sys.stderr, flush=True)
                        row.update(
                            validation_p1_char=val_char,
                            validation_win_rate=val["bo3_win_rate"],
                            validation_neural_win_rate=neu_wr,
                            validation_com_win_rate=com_wr,
                            validation_score=gate["score"],
                            validation_gate_passed=gate["passed"],
                            validation_gate_reasons=gate["reasons"],
                            validation_advisories=gate.get("advisories", []),
                            validation_alarms=val_alarms,
                            next_stage=state["stage"],
                            best_promoted=best,
                        )
                finally:
                    if a.standby_workers:
                        for pool in pools:
                            pool.submit(resume_standby).result()

                if best:
                    atomic_save(out / "best.pt", payload())
                atomic_save(latest, payload())
                if u % a.snapshot_every == 0:
                    atomic_save(snap, payload())

            # Calibrated auto-early-stop check
            if a.auto_stop:
                best_obj = state.get("best")
                best_sc = (
                    float(best_obj[1])
                    if isinstance(best_obj, (list, tuple)) and len(best_obj) >= 2
                    else (float(best_obj) if isinstance(best_obj, (int, float)) else None)
                )
                stop_now, stop_reason = should_early_stop(
                    state.get("val_history", []),
                    state.get("rollout_alarm_history", []),
                    has_best=(best_obj is not None),
                    best_score=best_sc,
                    mode=a.auto_stop_mode,
                    exempt=a.collapse_exempt,
                    role=a.collapse_role,
                )
                if stop_now:
                    early_stop_info = dict(
                        stopped=True,
                        reason=stop_reason,
                        update=u,
                        global_steps=step,
                        has_best=(best_obj is not None),
                        best_score=best_sc,
                        val_history=state.get("val_history", [])[-5:],
                        last_rollout_alarms=roll_chk["alarms"],
                    )
                    (out / "early_stop.json").write_text(json.dumps(early_stop_info, indent=2), encoding="utf8")
                    row["early_stop"] = early_stop_info
                    print(f"[EARLY_STOP] u={u} step={step} reason={stop_reason}", file=sys.stderr, flush=True)

            row["fps"] = m.frames / max(time.perf_counter() - cycle, 1e-6)
            row["run_fps"] = (step - start_steps) / max(time.perf_counter() - start, 1e-6)
            line = json.dumps(_finite(row), allow_nan=False)    # an inf / nan metric is logged as null
            with (out / "metrics.jsonl").open("a", encoding="utf8") as f:
                print(line, file=f)
            print(line, flush=True)

            if early_stop_info is not None:
                break

    seconds = time.perf_counter() - start
    summary = dict(
        frames=state["global_steps"] - start_steps,
        wall_seconds=seconds,
        end_to_end_fps=(state["global_steps"] - start_steps) / max(seconds, 1e-6),
        closed_workers=a.workers,
        early_stopped=early_stop_info is not None,
        early_stop_reason=early_stop_info["reason"] if early_stop_info else None,
    )
    print(json.dumps(summary), flush=True)
    if is_v13:
        probe_block(a, out, paths[0], state["updates"])
    return summary


def probe_block(a, out, anchor, update):
    """Collapse monitor (soku_ai.probe_v13): latest.pt vs the anchor on the human combo probe pack, for this run's
    characters -> out/probe.json + a {"probe": ...} line in metrics.jsonl; alarms are printed (never stop the run)."""
    pack = a.probe_pack
    if pack == "auto":
        pack = Path(__file__).resolve().parents[2] / "data" / "probes" / "combo_probe_v1.npz"
    if not pack or not Path(pack).is_file() or not (out / "latest.pt").is_file():
        return None
    try:
        from .probe_v13 import run as probe_run
        chars = sorted({int(c) for c in (a.p1_chars or ())} | ({int(a.p1_char)} if a.p1_char is not None else set()))
        res = probe_run(out / "latest.pt", anchor, pack, chars or None, anchor_cache=out / "probe_anchor.json")
        res = dict(res, update=int(update), t=time.time())
        (out / "probe.json").write_text(json.dumps(res), encoding="utf8")
        with open(out / "metrics.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(_finite(dict(update=int(update), probe=dict(ratio=res["ratio"], alarms=res["alarms"],
                                                                        policy=res["policy"].get("all"))))) + "\n")
        print(json.dumps(dict(probe=res["policy"].get("all"), anchor=res["anchor"].get("all"), alarms=res["alarms"])),
              flush=True)
        return res
    except Exception as exc:                     # noqa: BLE001 - a monitor must never fail the block
        print(json.dumps(dict(probe_error=repr(exc))), flush=True)
        return None


if __name__ == "__main__":
    res = train(parser().parse_args())
    if res and res.get("early_stopped"):
        sys.exit(2)
