"""V14 Behavior Cloning Pretraining Pipeline (`bc_v14.py`).

Implements every V14 BC upgrade from `v14_architecture_spec.md` (Module 5 / Section 4):
  1. Winner / Elo sample weighting (`compute_sample_weights`) with per-PID volume capping.
  2. Strict player `PID`-disjoint train/val splitting (`split_matches_by_pid`), asserting ZERO
     player-ID overlap across both `p1_pid` and `p2_pid`.
  3. Per-character cancellable-window calibration (`calibrate_per_char_v14`), adjusting `intent=5`
     (`UseCard`) and `chord`/`dir` biases strictly on legal cancellable windows.
  4. Bounded annealed `onset_weight`: applied ONLY to `dir` change frames (`dir_onset_mask`),
     strictly capped at `<= 1.50`, linearly annealed to `1.0` over the last 20% of training steps,
     paired with a post-calibration sampled DIRECT gate in [0.15, 0.23] (at least 256 decisions).
  5. Training-only auxiliary supervision for `h_bullet`, `aux_*` (`opp8`, `opp15`, `risk20`, `hp60`),
     AND `aux_card_legality` (`[T, B, 10, 3]` affordability / legal-now / cast target so `card_emb`
     and `CardSlotMLP` learn true semantics instead of freezing at random init).
  6. Persistent `h_slow` + `OpponentProfileV14` carry-over across consecutive chunks and rounds
     within each match (`MatchStreamBatcher`, NEVER cold-starting `h_slow = 0` on every 128f window!).
  7. Works cleanly on both synthetic mini-matches (fast unit tests) and real `blocks_v13` shards.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import bc_v13 as BC13
from . import model_v14 as M14
from . import opponent_profile_v14 as OP14
from . import ppo_v14 as P14
from . import v14_action as A14

# --------------------------------------------------------------------------- Constants

CHUNK_BC_V14 = 128
MAX_ONSET_WEIGHT = 1.50
ONSET_ANNEAL_TAIL_FRAC = 0.20
# P0-9: Recalibrated to empirical human ground truth (0.17–0.20) with healthy headroom
DIR_CHANGE_RATE_LO = 0.15
DIR_CHANGE_RATE_HI = 0.23
POST_GATE_SEED = 140014
POST_GATE_MIN_DIRECT = 256
POST_GATE_SCHEMA = "v14_postcal_direct_v1"

# P0-2: Proven V13 + V14 rare-event oversampling & anti-copycat regularizers
# High-impact mechanic weathers: Cloudy(2), SpringHaze(5), SunShower(8), MountainVapor(11),
# Typhoon(13), DiamondDust(15), ScorchingSun(17), Aurora(19).
WEATHER_HI_IDS_V14 = (2, 5, 8, 11, 13, 15, 17, 19)
WEATHER_HI = 3.0
WEATHER_OTHER = 1.75
BULLET_OVERSAMPLE = 2.5
BE_SEQ_OVERSAMPLE = 3.0
OVERSAMPLE_CAP = 4.0
COPYCAT_COVER = BC13.COPYCAT_COVER   # 0.275
COPYCAT_SPAN = BC13.COPYCAT_SPAN     # 12.0
EXT_DROP_PROB = 0.05

AUX_WEIGHTS_V14: dict[str, float] = dict(
    opp8=0.03,
    opp15=0.03,
    risk20=0.03,
    hp60=0.01,
    bullet=0.10,
    card_legality=0.08,
    combo_continue=0.03,
    combo_finish=0.03,
    combo_return=0.02,
    oki_value=0.02,
    cancel_branch=0.03,
)

HOLD_DURATIONS_V14 = A14.HOLD_DURATIONS_V14
SKILL_INTENTS_V14 = A14.SKILL_INTENTS


def weather_weight_v14(
    applied_weather,
    displayed_weather=None,
    *,
    hi: float = WEATHER_HI,
    other: float = WEATHER_OTHER,
) -> np.ndarray:
    """Per-frame weather oversampling weight for V14 BC (3.0x on high-impact weathers, 1.75x on other active)."""
    w = np.asarray(applied_weather, dtype=np.int64)
    active = (w >= 0) & (w < 21)
    is_hi = np.isin(w, WEATHER_HI_IDS_V14)
    if displayed_weather is not None:
        disp = np.asarray(displayed_weather, dtype=np.int64)
        is_hi = is_hi | (active & (disp == 19))  # Aurora active
    return np.where(is_hi, float(hi), np.where(active, float(other), 1.0)).astype(np.float32)


def build_gru_extra_v14(
    kx,
    ky,
    btns,
    face,
    ext_ok,
    K,
    lag,
    *,
    prev_face=None,
    act=None,
) -> np.ndarray:
    """Build exact 32-dim GRU `extra` [L, 32] matching `predict_v14.py` & `assemble_v14.py` (with P0-3 + A4.2 BE)."""
    try:
        from . import assemble_v14 as AS14
        fn = getattr(AS14, "gru_extra_v14_batch", None)
        if fn is not None:
            return np.asarray(
                fn(kx, ky, btns, face, ext_ok, K, lag, prev_face=prev_face, act=act), dtype=np.float32
            )
    except Exception:
        pass

    kx_a = np.asarray(kx, dtype=np.int64).reshape(-1)
    L = len(kx_a)
    ky_a = np.asarray(ky, dtype=np.int64).reshape(L)
    btns_a = np.asarray(btns, dtype=np.int64).reshape(L) & 0x3F
    face_a = np.asarray(face, dtype=np.int64).reshape(L)
    eok_a = np.asarray(ext_ok, dtype=np.float32).reshape(L)
    K_a = np.broadcast_to(np.asarray(K, dtype=np.int64), (L,)).clip(0, M14.K_MAX)
    lag_a = np.broadcast_to(np.asarray(lag, dtype=np.float32), (L,))

    ex = np.zeros((L, M14.EXTRA), dtype=np.float32)
    if L == 0:
        return ex

    ar = np.arange(L)
    dprev = A14._ego_dir_batch(kx_a, ky_a, face_a)
    ex[ar, np.clip(dprev, 0, M14.N_DIR - 1)] = 1.0
    for j in range(6):
        ex[:, 9 + j] = ((btns_a >> j) & 1).astype(np.float32)

    # P0-3 Crossup guardrail: zero previous executed key cue on facing-flip frames!
    if prev_face is not None:
        pf = np.asarray(prev_face, dtype=np.int64).reshape(L)
        flipped = (pf != 0) & (face_a != 0) & (face_a != pf)
        if flipped.any():
            ex[flipped, :15] = 0.0

    ex[:, 15] = eok_a
    ex[ar, M14.EXTRA_K0 + K_a] = 1.0
    lag_s, lag_hi = M14.extra_lag(lag_a)
    ex[:, M14.EXTRA_LAG] = lag_s
    ex[:, M14.EXTRA_LAG_HI] = lag_hi
    return ex


# --------------------------------------------------------------------------- 1. Winner / Elo Sample Weighting

def compute_sample_weights(
    samples: list[dict[str, Any]],
    *,
    elo_ref: float = 1800.0,
    elo_scale: float = 350.0,
    winner_boost: float = 1.25,
    loser_weight: float = 0.80,
    player_cap: int = 300,
    min_weight: float = 0.10,
    max_weight: float = 3.00,
    normalize: bool = True,
) -> np.ndarray:
    """Compute bounded Winner / Elo + per-PID volume-capped sample weights.

    Each element of `samples` is a dict describing one `(match, side)` perspective with optional keys:
      - `elo` (or `p1_elo`/`p2_elo` with `side` in {0, 1})
      - `won` (bool) OR (`winner` in {0, 1} with `side`) OR (`p1_wins`, `p2_wins`, `side`)
      - `pid` (int) OR (`p1_pid`, `p2_pid`, `side`)
    Returns float64 array `[len(samples)]` (normalized to mean 1.0 when `normalize=True`).
    """
    n = len(samples)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    def _side(s):
        return int(s.get("side", 0))

    def _pid(s):
        if "pid" in s and s["pid"] is not None:
            return int(s["pid"])
        sd = _side(s)
        return int(s.get(f"p{sd + 1}_pid", 0) or 0)

    def _elo(s):
        sd = _side(s)
        e = s.get(f"p{sd + 1}_elo", s.get("elo"))
        return float(e) if e is not None and math.isfinite(float(e)) else float(elo_ref)

    def _won(s):
        if "won" in s and s["won"] is not None:
            return bool(s["won"])
        sd = _side(s)
        if "winner" in s and s["winner"] is not None:
            return int(s["winner"]) == sd
        w1, w2 = s.get("p1_wins"), s.get("p2_wins")
        if w1 is not None and w2 is not None and int(w1) != int(w2):
            return (int(w1) > int(w2)) if sd == 0 else (int(w2) > int(w1))
        return None

    pid_counts: dict[int, int] = {}
    for s in samples:
        p = _pid(s)
        if p > 0:
            pid_counts[p] = pid_counts.get(p, 0) + 1

    weights = np.empty(n, dtype=np.float64)
    for i, s in enumerate(samples):
        # Smooth monotonic Elo factor in (0.5, 1.5) centered at elo_ref
        elo_z = (_elo(s) - float(elo_ref)) / max(float(elo_scale), 1.0)
        elo_w = 0.5 + 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, elo_z))))

        won = _won(s)
        win_w = float(winner_boost) if won is True else (float(loser_weight) if won is False else 1.0)

        p = _pid(s)
        cap_w = 1.0 if p <= 0 else min(1.0, float(player_cap) / float(pid_counts[p]))

        w = elo_w * win_w * cap_w
        weights[i] = min(max(w, float(min_weight)), float(max_weight))

    if normalize and weights.sum() > 0.0:
        weights = weights * (n / weights.sum())
    return weights


# --------------------------------------------------------------------------- 2. Strict PID-Disjoint Splitting

def _match_pids(m: dict[str, Any]) -> set[int]:
    pids: set[int] = set()
    for key in ("p1_pid", "p2_pid"):
        v = m.get(key)
        if v is not None and int(v) > 0:
            pids.add(int(v))
    for v in m.get("pids") or ():
        if v is not None and int(v) > 0:
            pids.add(int(v))
    return pids


def split_matches_by_pid(
    matches: list[dict[str, Any]],
    *,
    val_frac: float = 0.05,
    seed: int = 14,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Strictly player-PID-disjoint train/val match split (ZERO PID overlap across p1_pid & p2_pid).

    Partitions non-zero player PIDs into disjoint `train_pids` and `val_pids`.
      - Validation matches: ALL of their non-zero PIDs belong to `val_pids`.
      - Training matches:   NONE of their non-zero PIDs belong to `val_pids`.
      - Cross-boundary matches (one PID in `val_pids` and one in `train_pids`) are dropped
        from both splits so ZERO player ever appears in both train and val!

    Uses deterministic match-seeded cluster growth so `val_matches` hits the target `val_frac`
    cleanly even on dense player graphs without ever leaking a PID across the split.
    """
    if not matches:
        return [], [], dict(train_pids=set(), val_pids=set(), dropped_cross=0)
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")

    rng = np.random.default_rng(int(seed))
    match_pids = [_match_pids(m) for m in matches]
    all_pids = sorted(set().union(*match_pids)) if match_pids else []

    if not all_pids:
        # Anonymous matches (all pid == 0): deterministic hash split by stem/index
        order = rng.permutation(len(matches)).tolist()
        n_val = max(1, min(len(matches) - 1, int(round(len(matches) * val_frac)))) if len(matches) > 1 else 0
        val_idx = set(order[:n_val])
        val_m = [matches[i] for i in range(len(matches)) if i in val_idx]
        tr_m = [matches[i] for i in range(len(matches)) if i not in val_idx]
        return tr_m, val_m, dict(train_pids=set(), val_pids=set(), dropped_cross=0)

    # Build PID -> match incidence to grow a compact val PID set with minimal dropped cross-edges
    pid_to_matches: dict[int, list[int]] = {p: [] for p in all_pids}
    for i, ps in enumerate(match_pids):
        for p in ps:
            pid_to_matches[p].append(i)

    target_val = max(1, int(round(len(matches) * float(val_frac))))
    order_m = rng.permutation(len(matches)).tolist()
    val_pids: set[int] = set()

    pos = {idx: r for r, idx in enumerate(order_m)}
    sorted_seeds = sorted(
        order_m,
        key=lambda i: (sum(len(pid_to_matches[p]) for p in match_pids[i]), pos[i]),
    )
    need = [len(ps) for ps in match_pids]
    in_vp = [0] * len(matches)
    tr_cnt = len(matches)
    va_cnt = 0
    for seed_i in sorted_seeds:
        new_ps = match_pids[seed_i] - val_pids
        if not new_ps:
            continue
        delta_cnt: dict[int, int] = {}
        for p in new_ps:
            for mi in pid_to_matches[p]:
                delta_cnt[mi] = delta_cnt.get(mi, 0) + 1
        d_tr = 0
        d_va = 0
        for mi, inc in delta_cnt.items():
            old_v = in_vp[mi]
            new_v = old_v + inc
            if old_v == 0 and need[mi] > 0:
                d_tr -= 1
            if old_v < need[mi] and new_v >= need[mi]:
                d_va += 1
        if tr_cnt + d_tr <= 0:
            continue  # Never starve training set completely
        val_pids |= new_ps
        for mi, inc in delta_cnt.items():
            in_vp[mi] += inc
        tr_cnt += d_tr
        va_cnt += d_va
        if va_cnt >= target_val:
            break

    tr_idx, va_idx, drop_idx = [], [], []
    for i, ps in enumerate(match_pids):
        if not ps:
            tr_idx.append(i)
        elif ps <= val_pids:
            va_idx.append(i)
        elif ps.isdisjoint(val_pids):
            tr_idx.append(i)
        else:
            drop_idx.append(i)
    train_matches = [matches[i] for i in tr_idx]
    val_matches = [matches[i] for i in va_idx]

    train_pids_actual = set().union(*(match_pids[i] for i in tr_idx)) if tr_idx else set()
    val_pids_actual = set().union(*(match_pids[i] for i in va_idx)) if va_idx else set()
    if not train_pids_actual.isdisjoint(val_pids_actual):
        raise AssertionError(
            f"PID leakage detected between train and val: {train_pids_actual & val_pids_actual}"
        )

    info = dict(
        train_pids=train_pids_actual,
        val_pids=val_pids_actual,
        dropped_cross=len(drop_idx),
        n_train=len(train_matches),
        n_val=len(val_matches),
    )
    return train_matches, val_matches, info


# --------------------------------------------------------------------------- 3. Bounded Annealed Onset Weight & Gate

def annealed_onset_weight(
    step: int,
    total_steps: int,
    base_onset_weight: float = MAX_ONSET_WEIGHT,
    *,
    anneal_tail_frac: float = ONSET_ANNEAL_TAIL_FRAC,
) -> float:
    """Bounded direction-change onset weight: capped at <= 1.50, linearly annealed to 1.0 over last 20%.

    Applied ONLY to `dir` change frames (`dir_onset_mask`) in the direction loss.
    """
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    w0 = min(max(float(base_onset_weight), 1.0), MAX_ONSET_WEIGHT)
    if w0 <= 1.0 or anneal_tail_frac <= 0.0:
        return 1.0
    tail_start = (1.0 - float(anneal_tail_frac)) * float(total_steps)
    s = float(step)
    if s <= tail_start:
        return w0
    if s >= float(total_steps - 1):
        return 1.0
    span = max(float(total_steps - 1) - tail_start, 1e-9)
    progress = min(max((s - tail_start) / span, 0.0), 1.0)
    return float(w0 + progress * (1.0 - w0))


def validate_dir_change_rate_gate(
    pred_dir,
    prev_dir,
    *,
    active_mask=None,
    lo: float = DIR_CHANGE_RATE_LO,
    hi: float = DIR_CHANGE_RATE_HI,
    mode: str = "argmax",
    temperature: float = 1.0,
    seed: int = 14,
) -> dict[str, Any]:
    """Validate that predicted direction change rate lies within the human band `[0.15, 0.23]`.

    Accepts either:
      - 1D integer direction predictions `[N]` (argmax / pre-sampled decisions), OR
      - 2D direction logits `[N, N_DIR]` with `mode` in `("argmax", "sample", "both")`,
        supporting stochastic temperature-scaled evaluation alongside greedy argmax (P0-9).
    """
    if mode not in ("argmax", "sample", "both"):
        raise ValueError(f"validate_dir_change_rate_gate mode must be 'argmax', 'sample', or 'both', got {mode!r}")

    raw = pred_dir.detach().cpu().numpy() if torch.is_tensor(pred_dir) else np.asarray(pred_dir)
    pv = np.asarray(prev_dir.detach().cpu() if torch.is_tensor(prev_dir) else prev_dir, dtype=np.int64).reshape(-1)
    is_logits = (raw.ndim >= 2) and (raw.shape[-1] == M14.N_DIR) and np.issubdtype(raw.dtype, np.floating)

    if is_logits:
        lg = raw.reshape(-1, M14.N_DIR).astype(np.float64)
        if active_mask is not None:
            m = np.asarray(
                active_mask.detach().cpu() if torch.is_tensor(active_mask) else active_mask, dtype=bool
            ).reshape(-1)
            lg, pv = lg[m], pv[m]
        n = int(len(pv))
        if n == 0:
            return dict(dir_change_rate=None, passed=False, lo=float(lo), hi=float(hi), n=0, mode=mode)
        pred_argmax = np.argmax(lg, axis=-1)
        argmax_rate = float((pred_argmax != pv).mean())
        argmax_passed = bool(float(lo) <= argmax_rate <= float(hi))

        inv_t = 1.0 / max(float(temperature), 1e-4)
        scaled = lg * inv_t
        scaled = scaled - scaled.max(axis=-1, keepdims=True)
        probs = np.exp(scaled)
        probs /= np.clip(probs.sum(axis=-1, keepdims=True), 1e-12, None)
        pv_c = np.clip(pv, 0, M14.N_DIR - 1)
        expected_sample_rate = float(1.0 - probs[np.arange(n), pv_c].mean())

        rng = np.random.default_rng(int(seed))
        cdf = np.cumsum(probs, axis=-1)
        cdf[:, -1] = 1.0
        u = rng.random((n, 1))
        pred_sample = (u > cdf).sum(axis=-1).astype(np.int64)
        sample_rate = float((pred_sample != pv).mean())
        sample_passed = bool(float(lo) <= sample_rate <= float(hi))

        # Argmax is descriptive only when reporting both. It must never
        # overturn a failing stochastic policy.
        if mode in ("sample", "both"):
            rate, passed = sample_rate, sample_passed
        else:
            rate, passed = argmax_rate, argmax_passed

        return dict(
            dir_change_rate=rate,
            passed=passed,
            lo=float(lo),
            hi=float(hi),
            n=n,
            mode=mode,
            argmax_rate=argmax_rate,
            argmax_passed=argmax_passed,
            sample_rate=sample_rate,
            sample_passed=sample_passed,
            expected_sample_rate=expected_sample_rate,
        )

    pd = np.asarray(raw, dtype=np.int64).reshape(-1)
    if active_mask is not None:
        m = np.asarray(
            active_mask.detach().cpu() if torch.is_tensor(active_mask) else active_mask, dtype=bool
        ).reshape(-1)
        pd, pv = pd[m], pv[m]
    n = int(len(pd))
    if n == 0:
        return dict(dir_change_rate=None, passed=False, lo=float(lo), hi=float(hi), n=0, mode=mode)
    rate = float((pd != pv).mean())
    return dict(
        dir_change_rate=rate,
        passed=bool(float(lo) <= rate <= float(hi)),
        lo=float(lo),
        hi=float(hi),
        n=n,
        mode=mode,
    )


# --------------------------------------------------------------------------- 4. BC v14 Loss (with Aux + Card Legality)

def hold_nll_v14(hl: torch.Tensor, hy: torch.Tensor, cmin: torch.Tensor) -> torch.Tensor:
    """Right-censored hold survival NLL for V14 HOLD_DURATIONS_V14 = (1, 2, 3, 4)."""
    log_p = F.log_softmax(hl.float(), dim=-1)
    hy_c = hy.long().clamp(0, len(HOLD_DURATIONS_V14) - 1)
    nll = -log_p.gather(-1, hy_c.unsqueeze(-1)).squeeze(-1)
    for c_val in (2, 3):
        ge = [j for j, d in enumerate(HOLD_DURATIONS_V14) if d >= c_val]
        nll = torch.where(cmin == c_val, -torch.logsumexp(log_p[..., ge], dim=-1), nll)
    return nll


def _masked_mean(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (v * w).sum() / w.sum().clamp_min(1e-6)


def compute_bc_v14_loss(
    net: M14.PolicyV14,
    x: dict[str, torch.Tensor],
    tg: dict[str, torch.Tensor],
    *,
    h_fast0: torch.Tensor | None = None,
    h_slow0: torch.Tensor | None = None,
    h_drop: torch.Tensor | None = None,
    onset_weight: float = 1.0,
    sample_weights: torch.Tensor | None = None,
    aux_weights: dict[str, float] | None = None,
    cuts=None,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor, torch.Tensor]:
    """Compute BC v14 training/eval loss over `[T, B, ...]` chunk with persistent `(h_fast0, h_slow0)`.

    Enforces:
      - Unambiguous 9-intent action heads (`intent`, `dir`, `chord`, `use_d`, `skill_bc`, `hold`).
      - Bounded `onset_weight` (`<= 1.50`) applied ONLY to `dir_onset_mask` in `dir` loss.
      - Optional per-sample Winner/Elo weights `[B]` or `[T, B]`.
      - Training-only supervision for `h_bullet`, `aux_*` (`opp8`, `opp15`, `risk20`, `hp60`),
        and `aux_card_legality` (`[T, B, 10, 3]` so `card_emb` learns true semantics).
      - Returns `(total_loss, parts_dict, h_fast_T.detach(), h_slow_T.detach())` for chunk carry-over!
    """
    eff_onset = min(max(float(onset_weight), 1.0), MAX_ONSET_WEIGHT)
    aw = dict(AUX_WEIGHTS_V14)
    if aux_weights:
        aw.update({k: float(v) for k, v in aux_weights.items()})

    Tn, B = tg["sup"].shape
    dev = x["self"].device
    feat, h_fast_T, h_slow_T, _, st = net.forward_chunk(
        x,
        h_fast0=h_fast0,
        h_slow0=h_slow0,
        round_resets=tg.get("round_reset"),
        match_resets=tg.get("match_reset"),
        h_drop=h_drop,
        cuts=cuts,
    )

    N = Tn * B
    f = feat.reshape(N, -1)
    t = {k: v.reshape(N, *v.shape[2:]) for k, v in tg.items() if torch.is_tensor(v) and v.ndim >= 2}

    if sample_weights is not None:
        sw_t = torch.as_tensor(sample_weights, dtype=torch.float32, device=dev)
        if sw_t.ndim == 1:
            sw_t = sw_t.unsqueeze(0).expand(Tn, B)
        sw = sw_t.reshape(N)
    else:
        sw = torch.ones(N, dtype=torch.float32, device=dev)

    sup = t["sup"].bool()
    iy = t["intent"].long().clamp(0, M14.N_INTENT - 1)
    d_tgt = t["dir"].long().clamp(0, M14.N_DIR - 1)
    c_tgt = t["chord"].long().clamp(0, M14.N_CHORD - 1)
    ud_tgt = t["use_d"].long().clamp(0, M14.N_USE_D - 1)
    sk_tgt = t["skill_bc"].long().clamp(0, M14.N_SKILL_BC - 1)
    h_tgt = t["hold"].long().clamp(0, M14.N_HOLD - 1)
    cmin = t["cmin"].long() if "cmin" in t else torch.zeros(N, dtype=torch.long, device=dev)

    out: dict[str, torch.Tensor] = {}
    char_idx = x["ids"].reshape(N, -1)[:, 2].long()

    # 1. Intent (all 9 unambiguous classes, including intent=5 UseCard)
    w_sup = sup.float() * sw
    il = net.intent_logits(f, char_idx=char_idx).float()
    out["intent"] = _masked_mean(F.cross_entropy(il, iy, reduction="none"), w_sup)

    # 2. Direction (intent == 0 Direct OR intent == 5 UseCard), with bounded onset_weight ONLY on dir_onset_mask!
    is_direct = sup & (iy == M14.DIRECT_INTENT)
    is_card = sup & (iy == M14.USE_CARD_INTENT)
    needs_dir = is_direct | is_card
    w_dir = needs_dir.float() * sw
    if "dir_onset_mask" in t and eff_onset > 1.0:
        onset_mult = 1.0 + (eff_onset - 1.0) * t["dir_onset_mask"].float()
        w_dir = w_dir * onset_mult
    dl = net.dir_logits(f, iy, char_idx=char_idx).float()
    out["dir"] = _masked_mean(F.cross_entropy(dl, d_tgt, reduction="none"), w_dir)

    # 3. 12-way Sp-free Chord (Direct only)
    w_direct = is_direct.float() * sw
    cl = net.chord_logits(f, d_tgt, char_idx=char_idx).float()
    out["chord"] = _masked_mean(F.cross_entropy(cl, c_tgt, reduction="none"), w_direct)

    # 4. 2-way {Sp, D+Sp} (UseCard intent=5 only)
    w_card = is_card.float() * sw
    ul = net.use_d_logits(f, d_tgt).float()
    out["use_d"] = _masked_mean(F.cross_entropy(ul, ud_tgt, reduction="none"), w_card)

    # 5. 2-way {B, C} trigger (Skill intents 1,2,3,4,8 only)
    is_skill = sup & ((iy == 1) | (iy == 2) | (iy == 3) | (iy == 4) | (iy == 8))
    w_skill = is_skill.float() * sw
    sl = net.skill_bc_logits(f, iy).float()
    out["skill_bc"] = _masked_mean(F.cross_entropy(sl, sk_tgt, reduction="none"), w_skill)

    # 6. Right-censored Hold (Direct only, where h_sup is True)
    h_sup = t["h_sup"].bool() if "h_sup" in t else is_direct
    w_hold = (h_sup & is_direct).float() * sw
    hl = net.hold_logits(f, d_tgt, c_tgt).float()
    out["hold"] = _masked_mean(hold_nll_v14(hl, h_tgt, cmin), w_hold)

    # 7. Training-only Auxiliary Heads (aux_*, h_bullet, aux_card_legality)
    slot_h = st.get("card_slots_h")
    slot_h_f = slot_h.reshape(N, M14.N_HAND_SLOTS, M14.D_CARD_SLOT_H) if slot_h is not None else None
    aux = net.aux_logits(f, slot_h=slot_h_f) if getattr(net, "aux", None) is not None else {}

    if aux:
        for k in ("opp8", "opp15"):
            if k in t and k in aux:
                m = (t[k] >= 0).float() * sw
                out[k] = _masked_mean(
                    F.cross_entropy(aux[k].float(), t[k].long(), ignore_index=-1, reduction="none"), m
                )
        if "risk" in t and "risk20" in aux:
            r_ok = (t["risk_ok"].float() if "risk_ok" in t else torch.ones(N, device=dev)) * sw
            bce_r = F.binary_cross_entropy_with_logits(aux["risk20"].float(), t["risk"].float(), reduction="none").mean(-1)
            out["risk20"] = _masked_mean(bce_r, r_ok)
        if "hp60" in t and "hp60" in aux:
            hp_ok = (t["hp60_ok"].float() if "hp60_ok" in t else torch.ones(N, device=dev)) * sw
            out["hp60"] = _masked_mean(
                F.smooth_l1_loss(aux["hp60"][:, 0].float() * 0.25, t["hp60"].float(), reduction="none"), hp_ok
            )
        cmask = t["combo_mask"].float() if "combo_mask" in t else None
        for ckey in ("combo_continue", "combo_finish", "cancel_branch"):
            if ckey in t and ckey in aux:
                cm = (t[ckey] >= 0).float() * sw
                out[ckey] = _masked_mean(
                    F.cross_entropy(aux[ckey].float(), t[ckey].long(), ignore_index=-1, reduction="none"), cm
                )
        if "combo_return" in t and "combo_return" in aux and cmask is not None:
            out["combo_return"] = _masked_mean(
                F.smooth_l1_loss(aux["combo_return"][:, 0].float(), t["combo_return"].float(), reduction="none"),
                cmask * sw,
            )
        if "oki_value" in t and "oki_value" in aux:
            ok_oki = (t["oki_ok"].float() if "oki_ok" in t else torch.ones(N, device=dev)) * sw
            out["oki_value"] = _masked_mean(
                F.smooth_l1_loss(aux["oki_value"].float(), t["oki_value"].float(), reduction="none").mean(-1),
                ok_oki,
            )
        if "card_legality" in aux and "card_legality" in t:
            # Per-slot [N, 10, 3]: non-trivial (depart_30f, cast_on_legal, depart_60f) for ALL 10 slots
            cl_logits = aux["card_legality"].float()
            cl_tgt = t["card_legality"].float()
            cl_bce_raw = F.binary_cross_entropy_with_logits(cl_logits, cl_tgt, reduction="none")  # [N, 10, 3]
            if "card_legality_mask" in t:
                sm3 = t["card_legality_mask"].float() * sw[:, None, None]
                out["card_legality"] = _masked_mean(cl_bce_raw, sm3)
            else:
                cl_bce = cl_bce_raw.mean(-1)  # [N, 10]
                if "card_slot_valid" in t:
                    sm = t["card_slot_valid"].float() * sw[:, None]
                else:
                    sm = sw[:, None].expand(N, M14.N_HAND_SLOTS)
                out["card_legality"] = _masked_mean(cl_bce, sm)

    if getattr(net, "h_bullet", None) is not None and "bullet" in t and "enemy" in st:
        en_f = st["enemy"].reshape(N, -1)
        bm = (t["bullet"] >= 0).float() * sw
        out["bullet"] = _masked_mean(
            F.cross_entropy(net.bullet_logits(en_f).float(), t["bullet"].long(), ignore_index=-1, reduction="none"),
            bm,
        )

    policy_keys = ("intent", "dir", "chord", "use_d", "skill_bc", "hold")
    total = sum(out[k] for k in policy_keys if k in out)
    for k, w_aux in aw.items():
        if k in out and w_aux > 0.0:
            total = total + w_aux * out[k]

    metrics = {k: float(v.detach()) for k, v in out.items()}
    metrics["total"] = float(total.detach())
    metrics["onset_weight"] = eff_onset
    return total, metrics, h_fast_T.detach(), h_slow_T.detach()


# --------------------------------------------------------------------------- 5. Per-Char Cancellable-Window Calibration

@torch.no_grad()
def calibrate_per_char_v14(
    net: M14.PolicyV14,
    batches,
    *,
    device: str | torch.device = "cpu",
    min_samples_per_char: int = 16,
    apply_global_bias: bool = True,
    apply_per_char_bias: bool | None = None,
) -> dict[str, Any]:
    """Per-character calibration strictly on legal cancellable windows (`cancellable_window_mask & sup`).

    Adjusts:
      - `intent=5` (`UseCard`) bias on legal ready cancellable windows (`cancellable & sup & card_ready`)
      - `chord` (12-way) & `dir` (9-way) logit bias shifts on legal cancellable Direct windows
    Computes exact fixed-point shifts per character `c in 0..19` (falling back to global shift when
    a character has fewer than `min_samples_per_char` legal cancellable frames or
    only one observed class). A card zero in a small replay set is not a ban.

    P1-6 Persistence & Off-by-1 Fix:
      - Fallback character index uses `x["ids"][:, 2] - 1` (`0..19`, fixing off-by-1!).
      - Persists per-character shifts directly into `PolicyV14.char_bias_intent` / `char_bias_dir` /
        `char_bias_chord` (indexed by `ids[:, 2] = char + 1`, with pad row 0 strictly zero). When both
        `apply_global_bias` and `apply_per_char_bias` are True, head biases receive the global shift and
        `char_bias_*[cid + 1]` receives ONLY the residual `(per_char - global)` so total shift is exact!
    """
    was_training = net.training
    net.eval()
    dev = torch.device(device)
    if apply_per_char_bias is None:
        apply_per_char_bias = bool(apply_global_bias)

    per_char: dict[int, dict[str, list[torch.Tensor]]] = {}
    all_int_l, all_int_y = [], []
    all_card_z, all_card_y = [], []
    all_ch_l, all_ch_y = [], []
    all_dir_l, all_dir_y = [], []

    for item in batches:
        if len(item) == 4:
            x_in, tg_in, hf0, hs0 = item
        else:
            x_in, tg_in = item
            hf0 = hs0 = None
        x = {k: torch.as_tensor(v, device=dev) for k, v in x_in.items()}
        tg = {k: torch.as_tensor(v, device=dev) for k, v in tg_in.items() if torch.is_tensor(v) or isinstance(v, np.ndarray)}

        Tn, B = tg["sup"].shape
        feat, _, _, _, _ = net.forward_chunk(
            x,
            h_fast0=hf0.to(dev) if hf0 is not None else None,
            h_slow0=hs0.to(dev) if hs0 is not None else None,
            round_resets=tg.get("round_reset"),
            match_resets=tg.get("match_reset"),
        )
        N = Tn * B
        f = feat.reshape(N, -1)
        sup = tg["sup"].reshape(N).bool()
        cancel = tg["cancellable_window_mask"].reshape(N).bool() if "cancellable_window_mask" in tg else sup
        card_ready = tg["card_ready"].reshape(N).bool() if "card_ready" in tg else torch.ones(N, dtype=torch.bool, device=dev)
        iy = tg["intent"].reshape(N).long()
        d_y = tg["dir"].reshape(N).long()
        ch_y = tg["chord"].reshape(N).long()

        # P1-6: x["ids"][..., 2] is `me_char + 1` (0 = pad, 1..20 = chars 0..19)
        ids_char = x["ids"].reshape(N, -1)[:, 2].long()
        if "char" in tg:
            chars = tg["char"].reshape(N).long()
            eval_char_idx = (chars + 1).clamp(0, 20)
        else:
            chars = ids_char - 1
            eval_char_idx = ids_char.clamp(0, 20)

        m_cancel_sup = sup & cancel
        m_card_cal = m_cancel_sup & card_ready
        m_direct_cal = m_cancel_sup & (iy == M14.DIRECT_INTENT)

        il_all = net.intent_logits(f, char_idx=eval_char_idx).float().cpu()
        dl_all = net.dir_logits(f, iy, char_idx=eval_char_idx).float().cpu()
        cl_all = net.chord_logits(f, d_y.clamp(0, M14.N_DIR - 1), char_idx=eval_char_idx).float().cpu()

        iy_c, d_c, ch_c = iy.cpu(), d_y.cpu(), ch_y.cpu()
        mc_c, mcard_c, md_c = m_cancel_sup.cpu(), m_card_cal.cpu(), m_direct_cal.cpu()
        chars_c = chars.cpu()

        if mcard_c.any():
            all_int_l.append(il_all[mcard_c])
            all_int_y.append(iy_c[mcard_c])
            # Binary log-odds of intent==5 vs others for exact UseCard bisection
            lse_other = torch.logsumexp(
                il_all[mcard_c][:, [j for j in range(M14.N_INTENT) if j != M14.USE_CARD_INTENT]], dim=-1
            )
            all_card_z.append(il_all[mcard_c, M14.USE_CARD_INTENT] - lse_other)
            all_card_y.append((iy_c[mcard_c] == M14.USE_CARD_INTENT).float())
        if md_c.any():
            all_ch_l.append(cl_all[md_c])
            all_ch_y.append(ch_c[md_c])
            all_dir_l.append(dl_all[md_c])
            all_dir_y.append(d_c[md_c])

        for cid in torch.unique(chars_c[mc_c]).tolist():
            cid = int(cid)
            if not (0 <= cid < 20):
                continue
            bucket = per_char.setdefault(
                cid,
                dict(card_z=[], card_y=[], int_l=[], int_y=[], ch_l=[], ch_y=[], dir_l=[], dir_y=[]),
            )
            cm = chars_c == cid
            mc_i = mcard_c & cm
            md_i = md_c & cm
            if mc_i.any():
                lse_o = torch.logsumexp(
                    il_all[mc_i][:, [j for j in range(M14.N_INTENT) if j != M14.USE_CARD_INTENT]], dim=-1
                )
                bucket["card_z"].append(il_all[mc_i, M14.USE_CARD_INTENT] - lse_o)
                bucket["card_y"].append((iy_c[mc_i] == M14.USE_CARD_INTENT).float())
                bucket["int_l"].append(il_all[mc_i])
                bucket["int_y"].append(iy_c[mc_i])
            if md_i.any():
                bucket["ch_l"].append(cl_all[md_i])
                bucket["ch_y"].append(ch_c[md_i])
                bucket["dir_l"].append(dl_all[md_i])
                bucket["dir_y"].append(d_c[md_i])

    def _solve_cat(logits_list, y_list, n_cls):
        if not logits_list:
            return torch.zeros(n_cls, dtype=torch.float32), 0
        lg = torch.cat(logits_list, dim=0)
        yy = torch.cat(y_list, dim=0)
        cnt = torch.bincount(yy.clamp(0, n_cls - 1), minlength=n_cls).float()
        valid = cnt > 0
        if not valid.any():
            return torch.zeros(n_cls, dtype=torch.float32), int(len(yy))
        freq = torch.where(valid, cnt / cnt[valid].sum(), torch.zeros_like(cnt))
        return BC13.solve_intent_shift(lg, freq, valid=valid), int(len(yy))

    def _solve_card_bias(z_list, y_list):
        if not z_list:
            return 0.0, None, None, None, 0
        z = torch.cat(z_list, dim=0)
        y = torch.cat(y_list, dim=0)
        hm = float(y.mean().item())
        pm_before = float(torch.sigmoid(z.double()).mean().item())
        if not 0.0 < hm < 1.0:
            # The unconstrained logistic MLE is infinite. Never turn an
            # all-negative (or all-positive) held-out sample into a hard prior.
            return 0.0, hm, pm_before, pm_before, int(len(z))
        target = min(max(hm, 1e-6), 1.0 - 1e-6)
        delta = float(BC13.solve_bias(z, target))
        pm_after = float(torch.sigmoid(z.double() + delta).mean().item())
        return delta, hm, pm_before, pm_after, int(len(z))

    g_card_d, g_card_h, g_card_before, g_card_after, g_card_n = _solve_card_bias(all_card_z, all_card_y)
    g_ch_shift, g_ch_n = _solve_cat(all_ch_l, all_ch_y, M14.N_CHORD)
    g_dir_shift, g_dir_n = _solve_cat(all_dir_l, all_dir_y, M14.N_DIR)

    if apply_global_bias:
        if g_card_n > 0:
            net.h_intent.lin.bias[M14.USE_CARD_INTENT] += float(g_card_d)
        if g_ch_n > 0:
            net.h_chord[-1].lin.bias[:M14.N_CHORD] += g_ch_shift.to(
                net.h_chord[-1].lin.bias.device, net.h_chord[-1].lin.bias.dtype
            )
        if g_dir_n > 0:
            net.h_dir.lin.bias[:M14.N_DIR] += g_dir_shift.to(
                net.h_dir.lin.bias.device, net.h_dir.lin.bias.dtype
            )

    per_char_out: dict[int, dict[str, Any]] = {}
    for cid, bk in sorted(per_char.items()):
        c_d, c_h, c_before, c_after, c_n = _solve_card_bias(bk["card_z"], bk["card_y"])
        ch_s, ch_n = _solve_cat(bk["ch_l"], bk["ch_y"], M14.N_CHORD)
        dir_s, dir_n = _solve_cat(bk["dir_l"], bk["dir_y"], M14.N_DIR)
        use_char_card = c_n >= min_samples_per_char and c_h is not None and 0.0 < c_h < 1.0
        use_char_direct = ch_n >= min_samples_per_char
        eff_card_d = float(c_d if use_char_card else g_card_d)
        if c_n and not use_char_card:
            c_after = float(torch.sigmoid(torch.cat(bk["card_z"]).double() + eff_card_d).mean())
        eff_ch_s = ch_s if use_char_direct else g_ch_shift
        eff_dir_s = dir_s if use_char_direct else g_dir_shift

        if apply_per_char_bias and hasattr(net, "char_bias_intent"):
            row = cid + 1  # ids[:, 2] indexing: 0 = pad, 1..20 = chars 0..19
            res_card = eff_card_d - (float(g_card_d) if (apply_global_bias and g_card_n > 0) else 0.0)
            res_ch = eff_ch_s - (g_ch_shift if (apply_global_bias and g_ch_n > 0) else torch.zeros_like(eff_ch_s))
            res_dir = eff_dir_s - (g_dir_shift if (apply_global_bias and g_dir_n > 0) else torch.zeros_like(eff_dir_s))
            if c_n > 0 or g_card_n > 0:
                net.char_bias_intent[row, M14.USE_CARD_INTENT] += float(res_card)
            if ch_n > 0 or g_ch_n > 0:
                net.char_bias_chord[row] += res_ch.to(net.char_bias_chord.device, net.char_bias_chord.dtype)
            if dir_n > 0 or g_dir_n > 0:
                net.char_bias_dir[row] += res_dir.to(net.char_bias_dir.device, net.char_bias_dir.dtype)

        per_char_out[cid] = dict(
            n_card_cancellable=c_n,
            n_direct_cancellable=ch_n,
            use_card_bias_delta=eff_card_d,
            human_use_card_rate=c_h,
            model_use_card_before=c_before,
            model_use_card_after=c_after,
            card_positives=round(c_h*c_n) if c_n else 0,
            card_source=("per_char" if use_char_card else
                         "global" if g_card_h is not None and 0.0 < g_card_h < 1.0 else "unchanged"),
            chord_shift=eff_ch_s.tolist(),
            dir_shift=eff_dir_s.tolist(),
            used_char_specific=bool(use_char_card or use_char_direct),
        )

    if apply_per_char_bias and hasattr(net, "char_bias_intent"):
        # Pad row 0 is strictly 0.0 at all times
        net.char_bias_intent[0].zero_()
        net.char_bias_dir[0].zero_()
        net.char_bias_chord[0].zero_()

    net.train(was_training)
    return dict(
        global_shifts=dict(
            use_card_bias_delta=float(g_card_d),
            human_use_card_rate=g_card_h,
            model_use_card_before=g_card_before,
            model_use_card_after=g_card_after,
            n_card_cancellable=g_card_n,
            chord_shift=g_ch_shift.tolist(),
            dir_shift=g_dir_shift.tolist(),
            n_direct_cancellable=g_ch_n,
        ),
        per_char=per_char_out,
    )


# --------------------------------------------------------------------------- 6. Persistent Match Stream (h_slow + OppProfile)

@dataclass
class MatchEpisodeV14:
    """In-memory or block-backed multi-round match stream for BC v14 persistent `h_slow` carry-over."""
    match_id: str
    char: int
    side: int
    p1_pid: int
    p2_pid: int
    elo: float
    won: bool | None
    x_seq: dict[str, np.ndarray]    # each value [L, ...] (with causal match-persistent opp_profile!)
    tg_seq: dict[str, np.ndarray]   # each value [L, ...], incl. round_reset [L] bool


def model_state_sha256_v14(state):
    """Hash named model tensors, including persistent per-character calibration.

    Independent of storage pointers, file packaging, device and dict insertion order.
    """
    if not isinstance(state, dict) or not state:
        raise ValueError("missing V14 model state")
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if not isinstance(name, str) or not torch.is_tensor(tensor):
            raise ValueError("invalid V14 model state")
        header = json.dumps((name, str(tensor.dtype), list(tensor.shape)), separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(raw)
    return digest.hexdigest()


def _gate_match_key(ep):
    # Stream episode names end in :s0 or :s1. Both sides of a replay must be
    # on the same side of this split, regardless of round or actor window.
    key = ep.match_id
    if not isinstance(key, str) or not key:
        raise ValueError("a replay identifier is required for the BC gate")
    key = key[:-3] if key.endswith((":s0", ":s1")) else key
    if not key:
        raise ValueError("empty BC replay identity")
    return key


def split_postgate_episodes(episodes):
    """Reserve a deterministic match-disjoint subset before *any* validation.

    A lone match can calibrate, but cannot produce a passing release gate.
    """
    groups = {}
    for ep in episodes:
        groups.setdefault(_gate_match_key(ep), {}).setdefault(ep.side, ep)
    keys = sorted(groups, key=lambda k: hashlib.sha256(("v14-postgate:" + k).encode()).digest())
    cut = (len(keys) + 1) // 2

    def items(ids):
        return [groups[k][s] for k in ids for s in sorted(groups[k])]

    return items(keys[:cut]), items(keys[cut:])


@torch.no_grad()
def post_calibration_gate_v14(net, calibration_episodes, holdout_episodes, *, chunk=CHUNK_BC_V14):
    """Evaluate the actual calibrated action sampler, never a teacher-forced direction.

    Count each eligible (match, side, observation) once, carrying both memories
    from episode start. No repeated draws, padded frames, training augmentation,
    teacher intent filter or artificial inflation of the DIRECT denominator.
    """
    if type(chunk) is not int or chunk < 1:
        raise ValueError("invalid BC gate chunk")
    cal_ids = {_gate_match_key(ep) for ep in calibration_episodes}
    episodes = {}
    for ep in holdout_episodes:
        key = _gate_match_key(ep)
        if key in cal_ids:
            raise ValueError("BC holdout overlaps validation/calibration replay")
        episodes.setdefault((key, ep.side), ep)
    device = next(net.parameters()).device
    # A private CPU stream makes the actual uniform draws independent of
    # training, validation, device and any other use of the global RNG.
    rng = torch.Generator(device="cpu").manual_seed(POST_GATE_SEED)
    n = changed = eligible = 0
    was_training = net.training
    net.eval()
    try:
        for _, ep in sorted(episodes.items()):
            hf = hs = None
            tg = ep.tg_seq
            length = len(tg["sup"])
            if "prev_dir" not in tg or len(tg["prev_dir"]) != length:
                raise ValueError("BC gate needs real prev_dir observations")
            for start in range(0, length, chunk):
                span = slice(start, start + chunk)
                x = {k: torch.as_tensor(v[span], device=device).unsqueeze(1) for k, v in ep.x_seq.items()}
                resets = {k + "s": torch.as_tensor(tg[k][span], device=device).bool().reshape(-1, 1)
                          for k in ("round_reset", "match_reset") if k in tg}
                feat, hf, hs, _, _ = net.forward_chunk(x, h_fast0=hf, h_slow0=hs, **resets)
                prev = torch.as_tensor(tg["prev_dir"][span], device=device).reshape(-1)
                valid = torch.as_tensor(tg["sup"][span], device=device).reshape(-1).bool()
                valid = valid & (prev >= 0) & (prev < M14.N_DIR)
                features = feat[:, 0][valid]
                count = features.size(0)
                if not count:
                    continue
                draws = torch.rand(count, M14.U_DIM_V14, generator=rng, device="cpu").to(device)
                intent, direction, *_ = net.sample(
                    features, temperature=1., greedy=False, rng_u=draws,
                    char_idx=x["ids"][:, 0, 2][valid],
                    allow_use_card=M14.allow_use_card(x)[:, 0][valid],
                )
                direct = intent == M14.DIRECT_INTENT
                eligible += count
                n += int(direct.sum())
                changed += int((direct & (direction != prev[valid])).sum())
    finally:
        net.train(was_training)
    rate = changed / n if n else None
    passed = bool(cal_ids and n >= POST_GATE_MIN_DIRECT and DIR_CHANGE_RATE_LO <= rate <= DIR_CHANGE_RATE_HI)
    return dict(schema=POST_GATE_SCHEMA, stage="post_calibration", split="match_disjoint",
                mode="sample", temperature=1., seed=POST_GATE_SEED, n=n, changed=changed, eligible=eligible,
                sample_rate=rate, dir_change_rate=rate, lo=DIR_CHANGE_RATE_LO, hi=DIR_CHANGE_RATE_HI,
                sample_passed=passed, passed=passed, calibration_matches=len(cal_ids),
                holdout_matches=len({k for k, _ in episodes}), model_sha256=model_state_sha256_v14(net.state_dict()))


def require_post_calibration_gate(ck):
    """Fail closed for old, pre-calibration, undersized, stale or inconsistent BC gates."""
    gate = ck.get("dir_change_gate")
    cal = ck.get("calibration")
    if (not isinstance(gate, dict) or not isinstance(cal, dict)
            or not all(isinstance(cal.get(k), dict) for k in ("global_shifts", "per_char"))):
        raise ValueError("missing post-calibration BC gate")
    expected = dict(schema=POST_GATE_SCHEMA, stage="post_calibration", split="match_disjoint", mode="sample",
                    temperature=1., seed=POST_GATE_SEED, lo=DIR_CHANGE_RATE_LO, hi=DIR_CHANGE_RATE_HI)
    if any(type(gate.get(k)) is not type(v) or gate[k] != v for k, v in expected.items()):
        raise ValueError("wrong post-calibration BC gate protocol")
    n, changed = gate.get("n"), gate.get("changed")
    if (any(type(gate.get(k)) is not int for k in ("n", "changed", "holdout_matches", "calibration_matches"))
            or min(gate["holdout_matches"], gate["calibration_matches"]) < 1
            or n < POST_GATE_MIN_DIRECT or not 0 <= changed <= n
            or type(gate.get("eligible", n)) is not int or gate.get("eligible", n) < n):
        raise ValueError("insufficient or invalid post-calibration BC counts")
    rate = changed / n
    if (not DIR_CHANGE_RATE_LO <= rate <= DIR_CHANGE_RATE_HI
            or gate.get("sample_rate") != rate or gate.get("dir_change_rate") != rate
            or gate.get("sample_passed") is not True or gate.get("passed") is not True):
        raise ValueError("post-calibration BC sample rate failed")
    if gate.get("model_sha256") != model_state_sha256_v14(ck.get("model")):
        raise ValueError("post-calibration gate does not match the BC model state")
    return gate


def make_synthetic_match_episode(
    net: M14.PolicyV14,
    *,
    match_id: str = "syn_0",
    n_rounds: int = 2,
    round_len: int = 160,
    char: int = 5,
    opp_char: int = 18,
    p1_pid: int = 101,
    p2_pid: int = 202,
    elo: float = 2000.0,
    won: bool = True,
    seed: int = 0,
    K: int = 2,
    lag: int = 3,
    weather_id: int = 21,
    bullet_threat_rate: float = 0.0,
) -> MatchEpisodeV14:
    """Create a realistic synthetic multi-round match episode with real 32d `extra`, causal OpponentProfile,
    slow events, and all 6 non-trivial auxiliary targets."""
    rng = np.random.default_rng(int(seed))
    L = int(n_rounds) * int(round_len)
    cfg = net.cfg
    g = cfg["groups"]

    # Generate realistic synthetic OpponentProfileV14 across all rounds (persisting across R1 -> R2!)
    ms = np.full(L, 2, dtype=np.int64)
    cr = np.repeat(np.arange(1, n_rounds + 1, dtype=np.int64), round_len)
    w1 = np.zeros(L, dtype=np.int64)
    w2 = np.zeros(L, dtype=np.int64)
    if n_rounds >= 2:
        w1[round_len:] = 1
    acts = np.zeros((L, 2), dtype=np.int64)
    # Periodic opponent back-rolls (198) & attacks so OpponentProfile evolves continuously across rounds
    acts[::20, 1] = OP14.ACT_GKD_BACK
    acts[5::25, 1] = 301
    acts[10::30, 0] = 152  # self blockstun
    xs = np.tile(np.array([400.0, 620.0], dtype=np.float32), (L, 1))
    ys = np.zeros((L, 2), dtype=np.float32)
    ch = np.tile(np.array([char, opp_char], dtype=np.int64), (L, 1))
    fc = np.tile(np.array([1, -1], dtype=np.int64), (L, 1))
    opp_prof_both = OP14.profile_sequence_v14(ms, cr, w1, w2, acts, xs, ys, ch, fc)
    opp_prof = opp_prof_both[:, 0, :]  # [L, 48]

    ids = np.zeros((L, 4), dtype=np.int64)
    ids[:, 0] = acts[:, 0]
    ids[:, 1] = acts[:, 1]
    # Matches assemble_v14 & PolicyV14.char_emb: 0 = pad, 1..20 = chars 0..19
    ids[:, 2] = int(char) + 1
    ids[:, 3] = int(opp_char) + 1

    # Sparse game-state event triggers for branchless slow GRU (1-3 Hz, plus round boundaries)
    slow_evt = np.zeros((L, 1), dtype=bool)
    slow_evt[::16, 0] = True

    intent = np.zeros(L, dtype=np.int64)
    intent[::25] = M14.USE_CARD_INTENT
    intent[7::20] = 1
    intent[13::30] = 6
    d_seq = rng.integers(0, M14.N_DIR, size=L, dtype=np.int64)
    prev_d = np.concatenate(([0], d_seq[:-1]))
    dir_onset = d_seq != prev_d

    # Build realistic non-zero 32-dim GRU extra matching predict_v14/assemble_v14
    kx_prev = rng.integers(-1, 2, size=L, dtype=np.int64)
    ky_prev = rng.integers(-1, 2, size=L, dtype=np.int64)
    btns_prev = rng.integers(0, 64, size=L, dtype=np.int64)
    face_seq = np.ones(L, dtype=np.int64)
    extra_seq = build_gru_extra_v14(
        kx_prev, ky_prev, btns_prev, face_seq,
        np.ones(L, dtype=np.float32), int(K), float(lag), prev_face=face_seq,
    )

    w_id = int(weather_id)
    w_emb_id = (w_id + 1) if (0 <= w_id < 21) else M14.WEATHER_NONE_ID
    weather_ids = np.full((L, 2), w_emb_id, dtype=np.int64)

    x_seq = dict(
        self=rng.standard_normal((L, g["self"])).astype(np.float32) * 0.2,
        opp=rng.standard_normal((L, g["opp"])).astype(np.float32) * 0.2,
        rel=rng.standard_normal((L, g["rel"])).astype(np.float32) * 0.2,
        card_slots=rng.standard_normal((L, M14.N_HAND_SLOTS, cfg["card_slot_dim"])).astype(np.float32) * 0.2,
        card_global=rng.standard_normal((L, cfg["card_global_dim"])).astype(np.float32) * 0.2,
        pend=rng.standard_normal((L, g["pend"])).astype(np.float32) * 0.2,
        weather=np.zeros((L, g["weather"]), dtype=np.float32),
        opp_profile=opp_prof.astype(np.float32),
        ids=ids,
        card_idx=rng.integers(1, min(cfg["n_card"], 64), size=(L, M14.N_HAND_SLOTS), dtype=np.int64),
        weather_ids=weather_ids,
        obj_e=rng.standard_normal((L, cfg["e_enemy"], cfg["obj_dim"])).astype(np.float32) * 0.1,
        obj_e_act=rng.integers(0, min(cfg["n_obj_act"], 16), size=(L, cfg["e_enemy"]), dtype=np.int64),
        obj_e_mask=(rng.random((L, cfg["e_enemy"])) < 0.2),
        obj_b=rng.standard_normal((L, cfg["e_back"], cfg["obj_dim"])).astype(np.float32) * 0.1,
        obj_b_act=rng.integers(0, min(cfg["n_obj_act"], 16), size=(L, cfg["e_back"]), dtype=np.int64),
        obj_b_mask=(rng.random((L, cfg["e_back"])) < 0.2),
        extra=extra_seq,
        slow_evt=slow_evt,
    )

    round_reset = np.zeros(L, dtype=bool)
    for r_i in range(1, n_rounds):
        round_reset[r_i * round_len] = True
    card_ready = np.ones(L, dtype=bool)
    card_ready[::5] = False
    cancel_mask = np.ones(L, dtype=bool)
    cancel_mask[::4] = False

    # Non-trivial card_legality targets [L, 10, 3]: (depart_30f, cast_on_legal, depart_60f) for ALL 10 slots
    dep30 = (rng.random((L, M14.N_HAND_SLOTS)) < 0.15).astype(np.float32)
    cast_legal = np.zeros((L, M14.N_HAND_SLOTS), dtype=np.float32)
    cast_legal[:, 0] = ((intent == M14.USE_CARD_INTENT) & card_ready).astype(np.float32)
    cast_legal[:, 5:] = (rng.random((L, 5)) < 0.05).astype(np.float32)
    dep60 = np.maximum(dep30, (rng.random((L, M14.N_HAND_SLOTS)) < 0.25).astype(np.float32))
    card_leg = np.stack((dep30, cast_legal, dep60), axis=-1)
    card_leg_mask = np.ones((L, M14.N_HAND_SLOTS, M14.N_CARD_LEG), dtype=bool)

    if bullet_threat_rate > 0.0:
        b_threat = rng.random(L) < float(bullet_threat_rate)
        bullet_cls = np.where(b_threat, rng.integers(0, 2, size=L, dtype=np.int64), 3)
    else:
        bullet_cls = rng.integers(0, M14.N_BULLET, size=L, dtype=np.int64)
        b_threat = (bullet_cls >= 0) & (bullet_cls <= 1)

    tg_seq = dict(
        sup=np.ones(L, dtype=bool),
        h_sup=np.ones(L, dtype=bool),
        intent=intent,
        dir=d_seq,
        prev_dir=prev_d,
        chord=rng.integers(0, M14.N_CHORD, size=L, dtype=np.int64),
        use_d=rng.integers(0, M14.N_USE_D, size=L, dtype=np.int64),
        skill_bc=rng.integers(0, M14.N_SKILL_BC, size=L, dtype=np.int64),
        hold=rng.integers(0, M14.N_HOLD, size=L, dtype=np.int64),
        cmin=np.zeros(L, dtype=np.int64),
        dir_onset_mask=dir_onset,
        cancellable_window_mask=cancel_mask,
        card_ready=card_ready,
        round_reset=round_reset,
        match_reset=np.zeros(L, dtype=bool),
        char=np.full(L, int(char), dtype=np.int64),
        applied_weather=np.full(L, w_id, dtype=np.int64),
        opp8=rng.integers(0, 12, size=L, dtype=np.int64),
        opp15=rng.integers(0, 12, size=L, dtype=np.int64),
        risk=(rng.random((L, 3)) < 0.2).astype(np.float32),
        risk_ok=np.ones(L, dtype=bool),
        hp60=(rng.standard_normal(L) * 0.1).astype(np.float32),
        hp60_ok=np.ones(L, dtype=bool),
        bullet=bullet_cls,
        bullet_threat=b_threat,
        card_legality=card_leg,
        card_legality_mask=card_leg_mask,
        card_slot_valid=np.ones((L, M14.N_HAND_SLOTS), dtype=bool),
    )
    tg_seq["match_reset"][0] = True
    return MatchEpisodeV14(
        match_id=match_id,
        char=int(char),
        side=0,
        p1_pid=int(p1_pid),
        p2_pid=int(p2_pid),
        elo=float(elo),
        won=won,
        x_seq=x_seq,
        tg_seq=tg_seq,
    )


class MatchStreamBatcher:
    """Stateful sequential chunk streamer that carries `(h_fast, h_slow)` across chunks & rounds within a match.

    CRITICAL V14 INVARIANTS (P0-2 repaired):
      - Within the same match across consecutive chunks (`chunk = 128`): `h_slow` is carried over
        unchanged (NEVER zeroed at chunk boundaries or round boundaries!).
      - Across a round boundary inside a match: `round_reset[t] = True` zeroes `h_fast` only while
        `h_slow` and cumulative `opp_profile` persist across R1 -> R2 -> R3!
      - ZERO `w^2` double-weighting:
          * `weighting_mode="sample"` (default, lower variance): episodes are drawn with `p = ep_probs`
            and episode loss weight is strictly `1.0` (exact 1.0x effective weight ratio!).
          * `weighting_mode="loss"`: episodes are drawn uniformly (`1/N`) and episode loss weight is
            `ep_weights[ep_i]` (exact 1.0x effective weight ratio!).
      - Staggered initial `pos` across batch slots `0..B-1` so slots are never synchronized at `pos=0`
        (empty hands), while keeping >= 2 chunks remaining on match 0 and starting every subsequent match
        cleanly at `pos=0` with full `h_slow` + `opp_profile` continuity.
      - Proven V13+V14 training regularizers (disabled when `training=False` for clean val/calibration):
          * `WEATHER_HI = 3.0x` (Cloudy, SpringHaze, SunShower, MV, Typhoon, DiamondDust, ScorchingSun, Aurora),
            `WEATHER_OTHER = 1.75x`, `BULLET_OVERSAMPLE = 2.5x`, capped at `OVERSAMPLE_CAP = 4.0x` in `sw [T, B]`.
          * `copycat_spans`: random contiguous span dropout on `extra[:15]` (and pending key slots at `K > 0`).
          * `ext_drop = 0.05`: drops ext objects and sets `extra[..., 15] = 0.0`.
    """

    def __init__(
        self,
        episodes: list[MatchEpisodeV14],
        *,
        batch_size: int,
        chunk: int = CHUNK_BC_V14,
        d_fast: int = M14.D,
        d_slow: int = M14.D_SLOW,
        sample_weights: np.ndarray | None = None,
        seed: int = 14,
        weighting_mode: str = "sample",
        stagger_init: bool | None = None,
        training: bool = True,
        weather_w: tuple[float, float] | None = (WEATHER_HI, WEATHER_OTHER),
        bullet_w: float | None = BULLET_OVERSAMPLE,
        oversample_cap: float = OVERSAMPLE_CAP,
        copycat: tuple[float, float] | None = (COPYCAT_COVER, COPYCAT_SPAN),
        ext_drop: float = EXT_DROP_PROB,
    ):
        if not episodes:
            raise ValueError("MatchStreamBatcher requires at least one MatchEpisodeV14")
        if weighting_mode not in ("sample", "loss"):
            raise ValueError(f"weighting_mode must be 'sample' or 'loss', got {weighting_mode!r}")
        self.episodes = list(episodes)
        self.B = int(batch_size)
        self.chunk = int(chunk)
        self.d_fast = int(d_fast)
        self.d_slow = int(d_slow)
        self.rng = np.random.default_rng(int(seed))
        self.training = bool(training)
        self.weighting_mode = str(weighting_mode)
        self.stagger_init = bool(self.training if stagger_init is None else stagger_init)
        self.weather_w = tuple(weather_w) if (self.training and weather_w is not None) else None
        self.bullet_w = float(bullet_w) if (self.training and bullet_w is not None and float(bullet_w) != 1.0) else None
        self.oversample_cap = float(oversample_cap)
        self.copycat = tuple(copycat) if (self.training and copycat is not None) else None
        self.ext_drop = float(ext_drop) if self.training else 0.0

        if sample_weights is None:
            meta = [
                dict(side=e.side, p1_pid=e.p1_pid, p2_pid=e.p2_pid, elo=e.elo, won=e.won)
                for e in self.episodes
            ]
            self.ep_weights = compute_sample_weights(meta, normalize=True)
        else:
            self.ep_weights = np.asarray(sample_weights, dtype=np.float64)

        n_ep = len(self.episodes)
        if self.training and self.weighting_mode == "sample":
            self.ep_probs = self.ep_weights / max(self.ep_weights.sum(), 1e-12)
        else:
            # Uniform draw when weighting_mode == "loss" or training == False (NEVER apply ep_weights twice!)
            self.ep_probs = np.full(n_ep, 1.0 / n_ep, dtype=np.float64)

        self.slots: list[dict[str, Any]] = [self._draw_slot(i, initial=True) for i in range(self.B)]
        self.h_fast = torch.zeros(self.B, self.d_fast, dtype=torch.float32)
        self.h_slow = torch.zeros(self.B, self.d_slow, dtype=torch.float32)

        # Resolve PEND_SLOT_MASK lazily once for copycat pending-key dropout
        self._pend_slot_mask: np.ndarray | None = None
        try:
            from .assemble_v13 import PEND_SLOT_MASK
            self._pend_slot_mask = np.asarray(PEND_SLOT_MASK, dtype=bool)
        except Exception:
            self._pend_slot_mask = None

    def _draw_slot(self, slot_idx: int, *, initial: bool = False) -> dict[str, Any]:
        if not self.training and initial:
            ep_i = int(slot_idx % len(self.episodes))
        else:
            ep_i = int(self.rng.choice(len(self.episodes), p=self.ep_probs))
        pos = 0
        if initial and self.stagger_init and self.B > 1 and slot_idx > 0:
            L = int(self.episodes[ep_i].x_seq["self"].shape[0])
            # Keep >= 2 full chunks remaining on match 0 when possible so initial chunk transitions carry h_slow cleanly
            max_pos = max(0, L - 2 * self.chunk)
            if max_pos > 0:
                pos = min(max_pos, max(1, (slot_idx * max_pos) // self.B))
            elif L > self.chunk:
                pos = min(L - self.chunk, max(1, (slot_idx * (L - self.chunk)) // self.B))
        return dict(ep_i=ep_i, pos=pos, is_new_match=True)

    def _frame_event_weights(self, ep: MatchEpisodeV14, pos: int, end: int) -> np.ndarray:
        n_copy = end - pos
        w = np.ones(n_copy, dtype=np.float32)
        if not self.training:
            return w
        if self.weather_w is not None:
            if "applied_weather" in ep.tg_seq:
                wa = ep.tg_seq["applied_weather"][pos:end]
            elif "weather_ids" in ep.x_seq:
                wa = np.asarray(ep.x_seq["weather_ids"][pos:end, 0], dtype=np.int64) - 1
            else:
                wa = np.full(n_copy, 21, dtype=np.int64)
            wd = (
                np.asarray(ep.x_seq["weather_ids"][pos:end, 1], dtype=np.int64) - 1
                if "weather_ids" in ep.x_seq
                else None
            )
            w *= weather_weight_v14(wa, wd, hi=self.weather_w[0], other=self.weather_w[1])
        if self.bullet_w is not None:
            if "bullet_threat" in ep.tg_seq:
                bt = np.asarray(ep.tg_seq["bullet_threat"][pos:end], dtype=bool)
            elif "bullet" in ep.tg_seq:
                bc = np.asarray(ep.tg_seq["bullet"][pos:end], dtype=np.int64)
                bt = (bc >= 0) & (bc <= 1)
            else:
                bt = np.zeros(n_copy, dtype=bool)
            w *= np.where(bt, self.bullet_w, 1.0).astype(np.float32)
        if "be_pre" in ep.tg_seq:
            bp = np.asarray(ep.tg_seq["be_pre"][pos:end], dtype=bool)
            if bp.any():
                w *= np.where(bp, BE_SEQ_OVERSAMPLE, 1.0).astype(np.float32)
        return np.minimum(w, self.oversample_cap)

    def next_batch(
        self, device: str | torch.device = "cpu"
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(x [T,B,...], tg [T,B,...], h_fast0 [B,d], h_slow0 [B,d_slow], sample_w [T,B])`."""
        dev = torch.device(device)
        Tn, B = self.chunk, self.B
        ref_ep = self.episodes[0]

        x_out = {
            k: np.zeros((Tn, B, *v.shape[1:]), dtype=v.dtype)
            for k, v in ref_ep.x_seq.items()
        }
        tg_out = {
            k: np.zeros((Tn, B, *v.shape[1:]), dtype=v.dtype)
            for k, v in ref_ep.tg_seq.items()
        }
        sw = np.ones((Tn, B), dtype=np.float32)
        h_fast0 = self.h_fast.clone()
        h_slow0 = self.h_slow.clone()

        for b in range(B):
            slot = self.slots[b]
            ep = self.episodes[slot["ep_i"]]
            L = int(ep.x_seq["self"].shape[0])
            pos = int(slot["pos"])
            if pos >= L:
                slot = self._draw_slot(b, initial=False)
                self.slots[b] = slot
                ep = self.episodes[slot["ep_i"]]
                L = int(ep.x_seq["self"].shape[0])
                pos = 0

            if slot["is_new_match"]:
                h_fast0[b].zero_()
                h_slow0[b].zero_()

            # P0-2: ZERO w^2 double-weighting!
            # weighting_mode="sample" already drew ep_i with p = ep_probs -> ep_loss_w = 1.0.
            # weighting_mode="loss" drew ep_i uniformly -> ep_loss_w = ep_weights[ep_i].
            if self.training and self.weighting_mode == "loss":
                ep_loss_w = float(self.ep_weights[slot["ep_i"]])
            else:
                ep_loss_w = 1.0

            end = min(pos + Tn, L)
            n_copy = end - pos
            for k, arr in ep.x_seq.items():
                x_out[k][:n_copy, b] = arr[pos:end]
            for k, arr in ep.tg_seq.items():
                tg_out[k][:n_copy, b] = arr[pos:end]

            ev_w = self._frame_event_weights(ep, pos, end)
            sw[:n_copy, b] = ep_loss_w * ev_w

            if slot["is_new_match"]:
                tg_out["match_reset"][0, b] = True
            else:
                tg_out["match_reset"][0, b] = False

            # P0-2: Training-only copycat_spans (extra[:15] + pending key slots at K > 0)
            if self.copycat is not None and "extra" in x_out:
                cseed = int(self.rng.integers(0, 1 << 31))
                cm = BC13.copycat_spans(Tn, self.copycat, cseed)
                if cm.any():
                    x_out["extra"][cm, b, :15] = 0.0
                    if "pend" in x_out and self._pend_slot_mask is not None:
                        # Zero pending key slots where K > 0 (K=0 one-hot is at EXTRA_K0); keep K one-hot intact!
                        mk = cm & (x_out["extra"][:, b, M14.EXTRA_K0] < 0.5)
                        if mk.any() and x_out["pend"].shape[-1] == len(self._pend_slot_mask):
                            x_out["pend"][np.ix_(mk, [b], self._pend_slot_mask)] = 0.0

            # P0-2: Training-only ext_drop (5%) with matching extra[..., 15] = 0.0
            if self.ext_drop > 0.0 and self.rng.random() < self.ext_drop:
                if "extra" in x_out and x_out["extra"].shape[-1] > 15:
                    x_out["extra"][:, b, 15] = 0.0
                for ok_key in ("obj_e", "obj_b"):
                    if ok_key in x_out:
                        x_out[ok_key][:, b] = 0.0
                for ok_key in ("obj_e_act", "obj_b_act"):
                    if ok_key in x_out:
                        x_out[ok_key][:, b] = 0
                for ok_key in ("obj_e_mask", "obj_b_mask"):
                    if ok_key in x_out:
                        x_out[ok_key][:, b] = False

            if n_copy < Tn:
                # Pad tail of finished match with sup=False, then next call starts a fresh match
                sw[n_copy:, b] = 0.0
                tg_out["sup"][n_copy:, b] = False
                if "h_sup" in tg_out:
                    tg_out["h_sup"][n_copy:, b] = False
                if "risk_ok" in tg_out:
                    tg_out["risk_ok"][n_copy:, b] = False
                if "hp60_ok" in tg_out:
                    tg_out["hp60_ok"][n_copy:, b] = False
                if "bullet" in tg_out:
                    tg_out["bullet"][n_copy:, b] = -1
                if "opp8" in tg_out:
                    tg_out["opp8"][n_copy:, b] = -1
                if "opp15" in tg_out:
                    tg_out["opp15"][n_copy:, b] = -1
                if "combo_mask" in tg_out:
                    tg_out["combo_mask"][n_copy:, b] = False
                if "oki_ok" in tg_out:
                    tg_out["oki_ok"][n_copy:, b] = False
                for ck in ("combo_continue", "combo_finish", "cancel_branch"):
                    if ck in tg_out:
                        tg_out[ck][n_copy:, b] = -1
                if "card_slot_valid" in tg_out:
                    tg_out["card_slot_valid"][n_copy:, b] = False
                if "card_legality_mask" in tg_out:
                    tg_out["card_legality_mask"][n_copy:, b] = False

            slot["pos"] = end
            slot["is_new_match"] = end >= L

        x_t = {k: torch.from_numpy(v).to(dev) for k, v in x_out.items()}
        tg_t = {k: torch.from_numpy(v).to(dev) for k, v in tg_out.items()}
        return x_t, tg_t, h_fast0.to(dev), h_slow0.to(dev), torch.from_numpy(sw).to(dev)

    def commit_hidden(self, h_fast_T: torch.Tensor, h_slow_T: torch.Tensor):
        """Carry detached `(h_fast_T, h_slow_T)` into the next consecutive chunk of each active match."""
        self.h_fast = h_fast_T.detach().cpu().clone()
        self.h_slow = h_slow_T.detach().cpu().clone()


# --------------------------------------------------------------------------- 7. Real `blocks_v13` Shard Loader

def _card_departure_horizons(
    cards_seg: np.ndarray,
    ref_idx: np.ndarray,
    no_card: int,
    horizons: tuple[int, ...] = (10, 30, 60),
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute future card consumption/departure indicators over `cards_seg [L_raw, 5]` at `ref_idx [L]`.

    A card `c` in slot `s` at `ref_idx[i]` is marked departed within `H` frames iff its multiplicity in hand
    strictly drops (`cnt(ref_idx + dt, c) < cnt(ref_idx, c)`) for some `1 <= dt <= H` inside the segment.
    """
    L_raw = int(cards_seg.shape[0])
    L = int(len(ref_idx))
    max_h = max(horizons)
    if L == 0 or L_raw == 0:
        empty = {h: np.zeros((L, 5), dtype=bool) for h in horizons}
        return empty, empty

    cur = cards_seg[ref_idx]  # [L, 5]
    valid = cur < int(no_card)
    cnt0 = ((cur[:, :, None] == cur[:, None, :]) & valid[:, None, :]).sum(axis=-1)
    dep = np.zeros((L, 5), dtype=bool)
    dep_by_h: dict[int, np.ndarray] = {}
    known_by_h: dict[int, np.ndarray] = {}
    h_set = set(horizons)

    for dt in range(1, max_h + 1):
        j = ref_idx + dt
        in_seg = j < L_raw
        jc = np.minimum(j, L_raw - 1)
        fut = cards_seg[jc]
        cnt_fut = ((cur[:, :, None] == fut[:, None, :]) & (fut[:, None, :] < int(no_card))).sum(axis=-1)
        dep |= in_seg[:, None] & valid & (cnt_fut < cnt0)
        if dt in h_set:
            dep_by_h[dt] = dep.copy()
            known_by_h[dt] = valid & ((ref_idx[:, None] + dt < L_raw) | dep)

    return dep_by_h, known_by_h


def compute_be_pre_mask(act_m: np.ndarray, L_obs: int | None = None) -> np.ndarray:
    """bool [L_obs]: blockstun frames 1..12 before Border Escape (220..226) onset for 3.0x BC weighting."""
    a = np.asarray(act_m, dtype=np.int64)
    L_raw = len(a)
    L = L_raw if L_obs is None else int(L_obs)
    if L == 0:
        return np.zeros(0, dtype=bool)
    is_be = (a >= 220) & (a <= 226)
    be_onset = is_be & (~np.r_[False, is_be[:-1]])
    in_blk = (a[:L] >= 150) & (a[:L] <= 166)
    out = np.zeros(L, dtype=bool)
    if be_onset.any():
        idx = np.arange(L, dtype=np.int64)
        for k in range(1, 13):
            jk = np.minimum(idx + k, L_raw - 1)
            out |= ((idx + k) < L_raw) & be_onset[jk]
    return out & in_blk


def _cancel_branch_class(act: int) -> int:
    if (300 <= act <= 306) or (310 <= act <= 319):
        return 1
    if (307 <= act <= 309) or (320 <= act <= 399):
        return 2
    if 400 <= act <= 499:
        return 3
    if 500 <= act <= 599:
        return 4
    if (6 <= act <= 8) or (208 <= act <= 213):
        return 5
    if (200 <= act <= 207) or (214 <= act <= 219):
        return 6
    if 600 <= act <= 699:
        return 7
    return 8


def compute_combo_aux_targets(
    act_m: np.ndarray,
    hits_m: np.ndarray,
    hp_m: np.ndarray,
    act_o: np.ndarray,
    hp_o: np.ndarray,
    limit_o: np.ndarray | None = None,
    L_obs: int | None = None,
    oki_end: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute training-only combo execution aux targets over `L_raw` (with optional KO tail) sliced to `L_obs`."""
    am = np.asarray(act_m, dtype=np.int64)
    hm = np.asarray(hits_m, dtype=np.int64)
    hpm = np.asarray(hp_m, dtype=np.int64)
    ao = np.asarray(act_o, dtype=np.int64)
    hpo = np.asarray(hp_o, dtype=np.int64)
    lo_a = np.asarray(limit_o, dtype=np.int64) if limit_o is not None else None
    L_raw = len(am)
    L = L_raw if L_obs is None else int(L_obs)
    L_oki = L_raw if oki_end is None else int(oki_end)

    opp_stun = (((ao >= 50) & (ao <= 96)) & (hm >= 1)) | (ao == 143) | (ao == 145)
    self_dis = ((am >= 50) & (am <= 114)) | ((am >= 143) & (am <= 166)) | ((am >= 180) & (am <= 199))
    cmask = opp_stun & (~self_dis)

    c_cont = np.full(L_raw, -1, dtype=np.int64)
    c_fin = np.full(L_raw, -1, dtype=np.int64)
    c_ret = np.zeros(L_raw, dtype=np.float32)
    c_br = np.full(L_raw, -1, dtype=np.int64)
    diff = (hpm - hpo).astype(np.float32)
    oki_val = np.zeros((L, 2), dtype=np.float32)
    oki_ok = np.zeros(L, dtype=bool)

    padded = np.r_[False, opp_stun, False].astype(np.int8)
    d = np.diff(padded)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    for s, e in zip(starts.tolist(), ends.tolist()):
        end_idx = min(e, L_raw - 1)
        hp_end = int(hpo[end_idx])
        act_after = int(ao[e]) if e < L_raw else int(ao[e - 1])
        max_hits = int(hm[s:e].max())
        max_lim = int(lo_a[s : min(e + 2, L_raw)].max()) if lo_a is not None else 0
        if hp_end <= 0:
            fin_cls = 0
        elif (max_lim >= 100) if (lo_a is not None) else (act_after in (180, 181) and max_hits >= 4):
            fin_cls = 1
        elif act_after in (88, 89, 97, 98, 99, 197, 198, 199):
            fin_cls = 2
        elif act_after in (180, 181):
            fin_cls = 3
        else:
            fin_cls = 4
        # Strict post-combo oki value: net HP diff after combo end `end_idx` (+60f / +120f), excluding combo damage itself
        has_oki = (hp_end > 0) and ((end_idx + 120) < L_oki)
        if has_oki:
            o60_e = float(np.clip((diff[end_idx + 60] - diff[end_idx]) / 5000.0, -2.0, 2.0))
            o120_e = float(np.clip((diff[end_idx + 120] - diff[end_idx]) / 5000.0, -2.0, 2.0))
        else:
            o60_e = o120_e = 0.0
        for t in range(s, min(e, L)):
            if not cmask[t]:
                continue
            c_fin[t] = fin_cls
            c_ret[t] = float(np.clip((int(hpo[t]) - hp_end) / 5000.0, 0.0, 2.0))
            if has_oki:
                oki_ok[t] = True
                oki_val[t, 0] = o60_e
                oki_val[t, 1] = o120_e
            hi_end = min(e + (1 if hp_end <= 0 else 0), L_raw, t + 31)
            if hi_end > t + 1 and (int(hm[t + 1 : hi_end].max()) > int(hm[t]) or int(hpo[t + 1 : hi_end].min()) < int(hpo[t])):
                c_cont[t] = 1
            else:
                c_cont[t] = 0
            b_end = min(e, t + 21)
            br = 0
            cur_a = int(am[t])
            for u in range(t + 1, b_end):
                na = int(am[u])
                if na != cur_a:
                    br = _cancel_branch_class(na)
                    break
            c_br[t] = br

    return dict(
        combo_mask=cmask[:L],
        combo_continue=c_cont[:L],
        combo_finish=c_fin[:L],
        combo_return=c_ret[:L],
        oki_value=oki_val,
        oki_ok=oki_ok,
        cancel_branch=c_br[:L],
    )


def combo_aux_targets_from_block(
    block,
    g0: int,
    g1: int,
    side: int,
    L_obs: int,
    *,
    f1: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute combo aux targets for `[g0, g1)`, peeking at contiguous round-end KO frames `(g1..g1+1)`."""
    c = block.cache
    opp = 1 - int(side)
    g0_i, g1_i = int(g0), int(g1)
    if f1 is None:
        if hasattr(block, "match_of") and hasattr(block, "match_end"):
            m_idx = int(block.match_of(np.array([g0_i], dtype=np.int64))[0])
            f_end = int(block.match_end[m_idx])
        else:
            f_end = g1_i
    else:
        f_end = int(f1)

    g1_ext = g1_i
    if g1_i > g0_i and g1_i < f_end and hasattr(c, "frame_seq") and hasattr(c, "frame_meta"):
        prev_seq = int(c.frame_seq[g1_i - 1])
        r_prev = c.frame_meta[g1_i - 1, 6:9]
        for k in range(g1_i, min(g1_i + 2, f_end)):
            seq_k = int(c.frame_seq[k])
            if seq_k != prev_seq + 1:
                break
            hp_k = c.p_i16[k, :, 0]
            is_ko = int(hp_k[0]) <= 0 or int(hp_k[1]) <= 0
            r_k = c.frame_meta[k, 6:9]
            same_round = (int(r_k[0]) == int(r_prev[0])) and (int(r_k[1]) == int(r_prev[1])) and (int(r_k[2]) == int(r_prev[2]))
            if not (same_round or is_ko):
                break
            g1_ext = k + 1
            prev_seq = seq_k
            if is_ko:
                break

    act_m = np.asarray(c.p_u16[g0_i:g1_ext, side, 0], dtype=np.int64)
    act_o = np.asarray(c.p_u16[g0_i:g1_ext, opp, 0], dtype=np.int64)
    hp = np.asarray(c.p_i16[g0_i:g1_ext, :, 0], dtype=np.int64)
    hits_m = (
        np.asarray(c.p_u16[g0_i:g1_ext, side, 8], dtype=np.int64)
        if c.p_u16.shape[2] > 8
        else np.zeros(g1_ext - g0_i, dtype=np.int64)
    )
    limit_o = (
        np.asarray(c.p_u16[g0_i:g1_ext, opp, 6], dtype=np.int64)
        if c.p_u16.shape[2] > 6
        else None
    )
    return compute_combo_aux_targets(
        act_m, hits_m, hp[:, side], act_o, hp[:, opp],
        limit_o=limit_o, L_obs=int(L_obs), oki_end=int(g1_i - g0_i),
    )


def align_my_cast_legality_for_k(
    block,
    g_me: np.ndarray,
    side: int,
    K_seg: int,
    cs_t: np.ndarray,
    me_cards_seg: np.ndarray,
    t_obs: np.ndarray,
    shifted_intent: np.ndarray,
    card_ready: np.ndarray,
    s_off: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(my_ch1 [L,5], m1_my [L,5])` mapping execution-time `u = t + K` card cast/payment to `t` slots.

    Uses the single source of truth `assemble_v14.front_card_cost_at_v14` for BOTH `K_seg == 0` and
    `K_seg > 0` so weather (e.g. Cloudy == 2), Mountain Vapor, card 12, and Aurora masking always agree.
    When `K_seg > 0` and CycleCard rotates the hand between `t` and `t + K`, cleanly remaps the paid
    slots back to the visible decision-time slots at `t`. If cards are consumed/drawn or MV activates
    in the pending queue, masks `m1_my` to False instead of teaching wrong slots.
    """
    from . import assemble_v14 as AS14
    from . import tables_v14 as T14

    L = len(t_obs)
    my_cast_legal = (np.asarray(shifted_intent, dtype=np.int64) == M14.USE_CARD_INTENT) & np.asarray(card_ready, dtype=bool)
    my_ch1 = np.zeros((L, 5), dtype=bool)

    g_me_arr = np.asarray(g_me, dtype=np.int64)
    k_int = max(0, int(K_seg))
    g_u = g_me_arr + k_int
    cost_u, mv_u = AS14.front_card_cost_at_v14(block, g_u, side)

    if k_int <= 0:
        my_ch1[:, 0] = my_cast_legal
        for sq in range(1, 5):
            my_ch1[:, sq] = my_cast_legal & (sq < cost_u)
        return my_ch1, np.ones((L, 5), dtype=bool)

    no_card = int(T14.NO_CARD)
    mv_t = np.asarray(block.cache.frame_meta[g_me_arr, 0], dtype=np.int64) == AS14.MOUNTAIN_VAPOR
    mv_became_active = mv_u & (~mv_t)
    h_t = np.asarray(me_cards_seg[t_obs], dtype=np.int64)
    h_u = np.asarray(me_cards_seg[t_obs + k_int], dtype=np.int64)
    same = np.all(h_t == h_u, axis=1) & (~mv_became_active)

    m1_my = np.zeros((L, 5), dtype=bool)
    if same.any():
        m1_my[same, :] = True
        my_ch1[same, 0] = my_cast_legal[same]
        for sq in range(1, 5):
            my_ch1[same, sq] = my_cast_legal[same] & (sq < cost_u[same])

    diff_idx = np.flatnonzero((~same) & (~mv_became_active))
    for i in diff_idx.tolist():
        ht_occ = [int(v) for v in h_t[i] if int(v) < no_card]
        hu_occ = [int(v) for v in h_u[i] if int(v) < no_card]
        n_h = len(ht_occ)
        if n_h == 0 or n_h != len(hu_occ):
            continue
        # Only left-packed hands map cleanly without slot ambiguity
        if any(int(v) >= no_card for v in h_t[i, :n_h]) or any(int(v) >= no_card for v in h_u[i, :n_h]):
            continue
        if n_h == 1:
            rot_shifts = [0] if ht_occ == hu_occ else []
        else:
            rot_shifts = [
                r for r in range(1, n_h)
                if all(hu_occ[j] == ht_occ[(j + r) % n_h] for j in range(n_h))
            ]
        if len(rot_shifts) == 1:
            r = rot_shifts[0]
            m1_my[i, :] = True
            if my_cast_legal[i]:
                k_pay = min(int(cost_u[i]), n_h)
                for j in range(k_pay):
                    my_ch1[i, (j + r) % n_h] = True
    return my_ch1, m1_my


def _compute_segment_aux_targets(
    block,
    g0: int,
    g1: int,
    side: int,
    L_obs: int,
    AS14,
    K_shift: int = 0,
) -> dict[str, np.ndarray]:
    """Compute true-frame segment-bounded aux targets (`opp8`, `opp15`, `risk`, `hp60`, `bullet`, `bullet_threat`)."""
    from .opp_pred import ACTION_CLASS_V14_LUT

    c = block.cache
    opp = 1 - int(side)
    L_raw = int(g1 - g0)
    act_o = np.asarray(c.p_u16[g0:g1, opp, 0], dtype=np.int64)
    act_m = np.asarray(c.p_u16[g0:g1, side, 0], dtype=np.int64)
    hp = np.asarray(c.p_i16[g0:g1, :, 0], dtype=np.int64)

    lut = ACTION_CLASS_V14_LUT
    i = np.arange(L_obs, dtype=np.int64)

    def _at(off: int):
        j = i + off
        ok = j < L_raw
        return np.minimum(j, L_raw - 1), ok

    j8, ok8 = _at(8)
    j15, ok15 = _at(15)
    opp8 = np.where(ok8, lut[np.clip(act_o[j8], 0, 1023)], -1).astype(np.int64)
    opp15 = np.where(ok15, lut[np.clip(act_o[j15], 0, 1023)], -1).astype(np.int64)

    risk = np.zeros((L_obs, 3), dtype=np.float32)
    for k in range(1, 21):
        jk, okk = _at(k)
        risk[:, 0] = np.maximum(risk[:, 0], ((hp[jk, side] < hp[i, side]) & okk).astype(np.float32))
        risk[:, 1] = np.maximum(risk[:, 1], (np.isin(act_m[jk], (143, 145)) & okk).astype(np.float32))
        risk[:, 2] = np.maximum(risk[:, 2], ((hp[jk, opp] < hp[i, opp]) & okk).astype(np.float32))
    risk_ok = _at(20)[1]

    j60, ok60 = _at(60)
    diff = hp[:, side] - hp[:, opp]
    hp60 = np.where(ok60, (diff[j60] - diff[i]) / 10000.0, 0.0).astype(np.float32)
    hp60_ok = ok60

    g_all = np.arange(g0, g1, dtype=np.int64)
    contact = AS14.enemy_object_contact(block, g_all, side)
    ext_ok_raw = np.asarray(block.x.ok[g0:g1], dtype=bool)
    bullet_raw = BC13.bullet_classes(contact, ext_ok_raw)
    bullet = bullet_raw[:L_obs]
    bullet_threat = (bullet >= 0) & (bullet <= 1) & ~((act_o[:L_obs] >= 300) & (act_o[:L_obs] < 700))
    combo_tg = combo_aux_targets_from_block(block, g0, g1, side, L_obs)
    k_s = max(0, int(K_shift))
    be_pre = compute_be_pre_mask(act_m, L_obs=L_raw)[k_s : k_s + int(L_obs)]

    return dict(
        opp8=opp8,
        opp15=opp15,
        risk=risk,
        risk_ok=risk_ok,
        hp60=hp60,
        hp60_ok=hp60_ok,
        bullet=bullet,
        bullet_threat=bullet_threat,
        be_pre=be_pre,
        **combo_tg,
    )


def _shift_labels_once_for_k(lab0: dict[str, np.ndarray], K: int, L_obs: int) -> dict[str, np.ndarray]:
    """Single clean `u = t + K` shift from K=0 execution labels (delegates to `v14_action.shift_labels_v14_for_K`)."""
    t = np.arange(L_obs, dtype=np.int64)
    u = t + int(K)
    face_all = np.asarray(lab0["face"], dtype=np.int64)
    face_obs = face_all[:L_obs]
    kx = np.asarray(lab0["kx"], dtype=np.int64)
    ky = np.asarray(lab0["ky"], dtype=np.int64)
    # Red-Team Guardrail #134: prev_dir MUST use face[t] (NEVER face[t-1]!)
    prev_dir = A14._ego_dir_batch(kx[u], ky[u], face_obs)

    shift_fn = getattr(A14, "shift_labels_v14_for_K", None)
    if shift_fn is not None:
        sh = shift_fn(lab0, face_all, int(K))
        sup = np.asarray(sh["sup"][:L_obs], dtype=bool)
        return dict(
            sup=sup,
            h_sup=np.asarray(sh["h_sup"][:L_obs], dtype=bool) & sup,
            intent=np.asarray(sh["intent"][:L_obs], dtype=np.int64),
            dir=np.asarray(sh["dir"][:L_obs], dtype=np.int64),
            prev_dir=prev_dir,
            chord=np.asarray(sh["chord"][:L_obs], dtype=np.int64),
            use_d=np.asarray(sh["use_d"][:L_obs], dtype=np.int64),
            skill_bc=np.asarray(sh["skill_bc"][:L_obs], dtype=np.int64),
            hold=np.asarray(sh["hold"][:L_obs], dtype=np.int64),
            cmin=np.asarray(sh["cmin"][:L_obs], dtype=np.int64),
            dir_onset_mask=np.asarray(sh["dir_onset_mask"][:L_obs], dtype=bool),
            cancellable_window_mask=np.asarray(sh["cancellable_window_mask"][:L_obs], dtype=bool),
        )

    tgt_dir = A14._ego_dir_batch(kx[u + 1], ky[u + 1], face_obs)
    sup = np.asarray(lab0["sup"][u], dtype=bool)
    return dict(
        sup=sup,
        h_sup=np.asarray(lab0["h_sup"][u], dtype=bool) & sup,
        intent=np.asarray(lab0["intent"][u], dtype=np.int64),
        dir=tgt_dir,
        prev_dir=prev_dir,
        chord=np.asarray(lab0["chord"][u], dtype=np.int64),
        use_d=np.asarray(lab0["use_d"][u], dtype=np.int64),
        skill_bc=np.asarray(lab0["skill_bc"][u], dtype=np.int64),
        hold=np.asarray(lab0["hold"][u], dtype=np.int64),
        cmin=np.asarray(lab0["cmin"][u], dtype=np.int64),
        dir_onset_mask=(tgt_dir != prev_dir),
        cancellable_window_mask=np.asarray(lab0["cancellable_window_mask"][u], dtype=bool),
    )


def load_blocks_v14_episodes(
    blocks_root: str | Path,
    *,
    max_matches: int | None = None,
    seed: int = 14,
    val_frac: float = 0.05,
    sample_k: bool = True,
    sample_net_lag: bool = True,
    p_net_lag: float = 0.5,
    fixed_k: int | None = None,
) -> tuple[list[MatchEpisodeV14], list[MatchEpisodeV14], dict[str, Any]]:
    """Build PID-disjoint train & val `MatchEpisodeV14` lists from real `blocks_v13` shards (P0-2 repaired).

    Repairs every P0-2 pretraining pipeline gap:
      - Samples `K in 0..8` (`delay_v13.K_WEIGHTS`) and netplay `lag in 2..9` (`delay_v13.net_lags`) per episode/segment
        and builds real `pend` slots + single `u = t + K` shifted labels (zero double-shift!).
      - Builds real 32-dim GRU `extra` per frame (matching `predict_v14.py` & `assemble_v14.py`, with P0-3 face-flip zeroing!).
      - Computes ALL 6 real auxiliary targets (`opp8`, `opp15`, `risk`/`risk_ok`, `hp60`/`hp60_ok`, `bullet`/`bullet_threat`,
        and non-trivial 10-slot `card_legality` `(depart_30f, cast_on_legal, depart_60f)` + `card_legality_mask`).
    """
    from . import delay_v13
    from . import tables_v14 as T14
    from .blocks_v13 import BlockSet, find_blocks
    from .wire_cache import playable_segments_from_cache

    roots = find_blocks(blocks_root)
    if not roots:
        raise FileNotFoundError(f"no blocks_v13 shards found under {blocks_root}")
    bs = BlockSet(roots)
    raw_matches = []
    for bk_idx, m in bs.matches():
        raw_matches.append(dict(m, _bk_idx=bk_idx))
        if max_matches is not None and len(raw_matches) >= int(max_matches):
            break

    train_m, val_m, split_info = split_matches_by_pid(raw_matches, val_frac=val_frac, seed=seed)

    try:
        from . import assemble_v14 as AS14  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading real blocks_v13 shards into V14 features requires soku_ai.assemble_v14"
        ) from exc

    k_probs = delay_v13.K_WEIGHTS / delay_v13.K_WEIGHTS.sum()
    no_card = int(T14.NO_CARD)
    s_off = int(AS14.CARD_STATIC_DIM)

    def _build_split(ms: list[dict[str, Any]], split_tag: int) -> list[MatchEpisodeV14]:
        eps: list[MatchEpisodeV14] = []
        rng = np.random.default_rng([int(seed), int(split_tag), 0x14BC])
        for m in ms:
            block = bs.blocks[m["_bk_idx"]]
            f0, f1 = int(m["frame_start"]), int(m["frame_end"])
            segs = playable_segments_from_cache(block.cache, f0, f1)
            if not segs:
                continue
            for side in (0, 1):
                char = int(m[f"p{side + 1}_char"])
                opp = 1 - side
                if fixed_k is not None:
                    ep_k = int(np.clip(int(fixed_k), 0, M14.K_MAX))
                elif sample_k:
                    ep_k = int(rng.choice(M14.K_MAX + 1, p=k_probs))
                else:
                    ep_k = 0

                chunks_x, chunks_tg = [], []
                for s_idx, (ss, se) in enumerate(segs):
                    L_raw = int(se - ss)
                    if L_raw < 4:
                        continue
                    K_seg = min(ep_k, max(0, L_raw - 4))
                    L = L_raw - K_seg
                    g0, g1 = f0 + ss, f0 + se

                    # Always build base K=0 execution labels first, then apply ONE clean u = t + K shift
                    lab0 = A14.build_labels_v14(block, f0, f1, side, ss, se, K=0, seed=seed)

                    # Sample realistic lag in 2..9 (netplay bursts + walk mix)
                    t_obs = np.arange(L, dtype=np.int64)
                    g_me = (g0 + t_obs).astype(np.int64)
                    if sample_net_lag and rng.random() < float(p_net_lag):
                        lag_seq = delay_v13.net_lags(rng, 1, L)[0]
                        eff_lag = np.minimum(lag_seq, t_obs)
                        g_opp = (g_me - eff_lag).astype(np.int64)
                        rd = (t_obs >= lag_seq)
                    else:
                        g_opp = np.asarray(lab0["g_opp"][:L], dtype=np.int64)
                        rd = np.asarray(lab0["ready"][:L], dtype=bool)
                    opp_prev_ok = (g_opp - 1) >= g0
                    back = (g_me - g_opp).astype(np.int64)

                    # Build real pending world-key queue [L, K_MAX, 3] for q in 0..K_seg-1
                    kx_all = np.asarray(lab0["kx"], dtype=np.int64)
                    ky_all = np.asarray(lab0["ky"], dtype=np.int64)
                    btns_all = np.asarray(lab0["btns"], dtype=np.int64)
                    face_all = np.asarray(lab0["face"], dtype=np.int64)
                    face_obs = face_all[:L]
                    prev_face = np.concatenate((face_obs[:1], face_obs[:-1]))

                    pend_keys = np.zeros((L, M14.K_MAX, 3), dtype=np.int64)
                    if K_seg > 0:
                        for q in range(K_seg):
                            fq = t_obs + 1 + q
                            pend_keys[:, q, 0] = kx_all[fq]
                            pend_keys[:, q, 1] = ky_all[fq]
                            pend_keys[:, q, 2] = btns_all[fq]

                    # assemble_v14 natively zeroes pre-flip pend slots per slot (dec_face != face, P0-3)
                    xb = AS14.assemble_v14(
                        block, g_me, np.full(L, side, np.int64), g_opp, rd,
                        K=np.full(L, K_seg, dtype=np.int64),
                        pend=pend_keys,
                        opp_prev_ok=opp_prev_ok,
                    )
                    ext_ok_obs = np.asarray(xb.pop("ext_ok"), dtype=np.float32)

                    xb["slow_evt"] = xb.get("slow_evt", np.zeros((L, 1), dtype=bool))
                    # P0-2 + P0-3 + A4.2: REAL 32-dim GRU extra via shared assemble_v14.gru_extra_v14_batch!
                    act_me_obs = np.asarray(block.cache.p_u16[g_me, side, 0], dtype=np.int64)
                    xb["extra"] = build_gru_extra_v14(
                        kx_all[:L], ky_all[:L], btns_all[:L], face_obs,
                        ext_ok_obs, K_seg, back, prev_face=prev_face, act=act_me_obs,
                    )

                    # Single u = t + K label shift (zero double-shift!)
                    shifted = _shift_labels_once_for_k(lab0, K_seg, L)

                    # All aux targets (be_pre shifted by K_seg to align with execution u=t+K_seg) + 10-slot card_legality!
                    aux_tg = _compute_segment_aux_targets(block, g0, g1, side, L, AS14, K_shift=K_seg)

                    cs = xb["card_slots"]  # [L, 10, CARD_SLOT_DIM]
                    slot_raw_valid = cs[:, :, s_off + 0] > 0.5
                    slot_mv_masked = cs[:, :, s_off + 12] > 0.5
                    slot_vis_valid = slot_raw_valid & (~slot_mv_masked)
                    usable_now = cs[:, :, s_off + 13] > 0.5
                    if K_seg > 0:
                        card_ready = AS14.usable_front_at_v14(block, g_me + K_seg, side)
                    else:
                        card_ready = usable_now[:, 0]

                    me_cards_seg = np.asarray(block.cache.p_cards[g0:g1, side], dtype=np.int64)
                    op_cards_seg = np.asarray(block.cache.p_cards[g0:g1, opp], dtype=np.int64)
                    op_ref_idx = np.clip(g_opp - g0, 0, L_raw - 1)
                    my_dep, my_kn = _card_departure_horizons(me_cards_seg, t_obs, no_card, (10, 30, 60))
                    op_dep, op_kn = _card_departure_horizons(op_cards_seg, op_ref_idx, no_card, (10, 30, 60))

                    # Non-trivial 3-channel card_legality [L, 10, 3]:
                    #   ch0: future card consumption/cast within 30f (my slots 0..4 + opp slots 5..9)
                    #   ch1: card cast on legal window using shifted["intent"] (u = t + K, zero pend leak at K >= 1!)
                    #        for my slot0 + payment slots, and opp 10f legal cast for opp slots 5..9
                    #   ch2: future card consumption/cast within 60f (my slots 0..4 + opp slots 5..9)
                    ch0 = np.concatenate((my_dep[30], op_dep[30]), axis=1)
                    my_ch1, m1_my = align_my_cast_legality_for_k(
                        block, g_me, side, K_seg, cs, me_cards_seg, t_obs,
                        shifted["intent"], card_ready, s_off,
                    )
                    op_ch1 = op_dep[10] & usable_now[:, 5:10]
                    ch1 = np.concatenate((my_ch1, op_ch1), axis=1)
                    ch2 = np.concatenate((my_dep[60], op_dep[60]), axis=1)
                    card_leg = np.stack((ch0, ch1, ch2), axis=-1).astype(np.float32)

                    m0 = slot_vis_valid & np.concatenate((my_kn[30], op_kn[30]), axis=1)
                    m1 = slot_vis_valid & np.concatenate((m1_my, op_kn[10]), axis=1)
                    m2 = slot_vis_valid & np.concatenate((my_kn[60], op_kn[60]), axis=1)
                    card_leg_mask = np.stack((m0, m1, m2), axis=-1)

                    r_reset = np.zeros(L, dtype=bool)
                    r_reset[0] = (s_idx > 0)
                    m_reset = np.zeros(L, dtype=bool)
                    m_reset[0] = (s_idx == 0)
                    applied_w = np.asarray(block.cache.frame_meta[g_me, 0], dtype=np.int64)

                    tg_seg = dict(
                        sup=shifted["sup"],
                        h_sup=shifted["h_sup"],
                        intent=shifted["intent"],
                        dir=shifted["dir"],
                        prev_dir=shifted["prev_dir"],
                        chord=shifted["chord"],
                        use_d=shifted["use_d"],
                        skill_bc=shifted["skill_bc"],
                        hold=shifted["hold"],
                        cmin=shifted["cmin"],
                        dir_onset_mask=shifted["dir_onset_mask"],
                        cancellable_window_mask=shifted["cancellable_window_mask"],
                        card_ready=card_ready,
                        card_legality=card_leg,
                        card_legality_mask=card_leg_mask,
                        card_slot_valid=slot_vis_valid,
                        round_reset=r_reset,
                        match_reset=m_reset,
                        char=np.full(L, char, dtype=np.int64),
                        applied_weather=applied_w,
                        **aux_tg,
                    )
                    chunks_x.append(xb)
                    chunks_tg.append(tg_seg)
                if not chunks_x:
                    continue
                x_cat = {k: np.concatenate([c[k] for c in chunks_x], axis=0) for k in chunks_x[0]}
                tg_cat = {k: np.concatenate([c[k] for c in chunks_tg], axis=0) for k in chunks_tg[0]}
                won_side: bool | None = None
                if f1 > f0:
                    p1w_end = int(block.cache.frame_meta[f1 - 1, 7])
                    p2w_end = int(block.cache.frame_meta[f1 - 1, 8])
                    if p1w_end != p2w_end:
                        won_side = (p1w_end > p2w_end) if side == 0 else (p2w_end > p1w_end)
                eps.append(
                    MatchEpisodeV14(
                        match_id=f"{m['stem']}:s{side}",
                        char=char,
                        side=side,
                        p1_pid=int(m.get("p1_pid", 0) or 0),
                        p2_pid=int(m.get("p2_pid", 0) or 0),
                        elo=float(m.get("elo") or 1800.0),
                        won=won_side,
                        x_seq=x_cat,
                        tg_seq=tg_cat,
                    )
                )
        return eps

    return _build_split(train_m, 0), _build_split(val_m, 1), split_info


# --------------------------------------------------------------------------- 8. BC v14 Training Loop

@dataclass
class BCV14Config:
    steps: int = 100
    batch_size: int = 16
    chunk: int = CHUNK_BC_V14
    lr: float = 6e-4
    lr_final: float = 3e-5
    warmup_steps: int = 20
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    h_dropout: float = 0.25
    base_onset_weight: float = MAX_ONSET_WEIGHT
    onset_anneal_tail_frac: float = ONSET_ANNEAL_TAIL_FRAC
    aux_weights: dict[str, float] = field(default_factory=lambda: dict(AUX_WEIGHTS_V14))
    seed: int = 14
    device: str = "cpu"

    def __post_init__(self):
        if self.base_onset_weight > MAX_ONSET_WEIGHT + 1e-9:
            raise ValueError(
                f"V14 BC onset_weight must be <= {MAX_ONSET_WEIGHT} (got {self.base_onset_weight})"
            )


def train_bc_v14_step(
    net: M14.PolicyV14,
    opt: torch.optim.Optimizer,
    batcher: MatchStreamBatcher,
    step: int,
    cfg: BCV14Config,
) -> dict[str, float]:
    """Run one BC v14 optimizer step with annealed onset_weight and persistent `h_slow` carry-over."""
    dev = torch.device(cfg.device)
    x, tg, h_fast0, h_slow0, sw = batcher.next_batch(device=dev)
    B = x["self"].shape[1]

    ow = annealed_onset_weight(
        step, cfg.steps, cfg.base_onset_weight, anneal_tail_frac=cfg.onset_anneal_tail_frac
    )
    lr = BC13.lr_at(step, cfg.steps, base=cfg.lr, final=cfg.lr_final, warm=min(cfg.warmup_steps, max(1, cfg.steps)))
    for gp in opt.param_groups:
        gp["lr"] = lr

    h_drop = None
    if cfg.h_dropout > 0.0:
        g = torch.Generator().manual_seed(int(cfg.seed) * 1000003 + int(step))
        h_drop = (torch.rand(B, generator=g) < cfg.h_dropout).to(dev)

    loss, metrics, h_fast_T, h_slow_T = compute_bc_v14_loss(
        net,
        x,
        tg,
        h_fast0=h_fast0,
        h_slow0=h_slow0,
        h_drop=h_drop,
        onset_weight=ow,
        sample_weights=sw,
        aux_weights=cfg.aux_weights,
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip))
    opt.step()

    # Carry detached recurrent states (h_fast within round, h_slow across rounds) into next chunk!
    batcher.commit_hidden(h_fast_T, h_slow_T)

    metrics["grad_norm"] = gn
    metrics["lr"] = float(lr)
    metrics["step"] = float(step)
    metrics["h_slow_norm"] = float(h_slow_T.norm().item())
    return metrics


def train_bc_v14(
    net: M14.PolicyV14,
    train_episodes: list[MatchEpisodeV14],
    cfg: BCV14Config,
    *,
    val_episodes: list[MatchEpisodeV14] | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run end-to-end BC v14 training (works on synthetic episodes or real `blocks_v13` episodes)."""
    torch.manual_seed(int(cfg.seed))
    dev = torch.device(cfg.device)
    net.to(dev).train()

    decay_p, no_decay_p = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and "emb" not in name:
            decay_p.append(p)
        else:
            no_decay_p.append(p)
    opt = torch.optim.AdamW(
        [
            dict(params=decay_p, weight_decay=cfg.weight_decay),
            dict(params=no_decay_p, weight_decay=0.0),
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
    )

    batcher = MatchStreamBatcher(
        train_episodes,
        batch_size=cfg.batch_size,
        chunk=cfg.chunk,
        d_fast=net.d,
        d_slow=net.d_slow,
        seed=cfg.seed,
    )
    history: list[dict[str, float]] = []
    for step in range(cfg.steps):
        history.append(train_bc_v14_step(net, opt, batcher, step, cfg))

    result: dict[str, Any] = dict(history=history, final_loss=history[-1]["total"] if history else None)

    if val_episodes:
        val_batcher = MatchStreamBatcher(
            val_episodes,
            batch_size=min(cfg.batch_size, len(val_episodes)),
            chunk=cfg.chunk,
            d_fast=net.d,
            d_slow=net.d_slow,
            seed=cfg.seed + 999,
            training=False,
        )
        vx, vtg, vhf, vhs, _ = val_batcher.next_batch(device=dev)
        net.eval()
        with torch.no_grad():
            _, val_metrics, _, _ = compute_bc_v14_loss(
                net, vx, vtg, h_fast0=vhf, h_slow0=vhs, onset_weight=1.0
            )
            # Evaluate dir_change_rate validation gate (both argmax and stochastic sample mode, P0-9)
            feat, _, _, _, _ = net.forward_chunk(
                vx, h_fast0=vhf, h_slow0=vhs,
                round_resets=vtg.get("round_reset"), match_resets=vtg.get("match_reset"),
            )
            dir_l = net.dir_logits(
                feat.reshape(-1, feat.shape[-1]),
                vtg["intent"].reshape(-1),
                char_idx=vx["ids"].reshape(-1, 4)[:, 2],
            )
            prev_d = vtg["prev_dir"].reshape(-1) if "prev_dir" in vtg else torch.zeros(dir_l.shape[0], dtype=torch.long)
            d_mask = vtg["sup"].reshape(-1).bool() & (vtg["intent"].reshape(-1) == M14.DIRECT_INTENT)
            gate = validate_dir_change_rate_gate(dir_l, prev_d, active_mask=d_mask, mode="both", seed=cfg.seed + 999)
        net.train()
        result["val_metrics"] = val_metrics
        result["dir_change_gate"] = gate

    if out_path is not None:
        P14.save_v14_checkpoint(out_path, net, extra=dict(bc_v14_steps=cfg.steps))
        result["checkpoint"] = str(out_path)

    return result


def main(argv=None) -> int:
    """CLI entrypoint for streaming V14 Config C BC pretraining (`python -m soku_ai.bc_v14`)."""
    import argparse
    import json
    from .bc_v14_stream import train_bc_v14_stream

    p = argparse.ArgumentParser(description="Train V14 Config C BC actor with RollingBlockRing streaming.")
    p.add_argument("--blocks", required=True, nargs="+", help="block directory or parent of blocks (raw or .npy.zst)")
    p.add_argument("--val-blocks", nargs="+", default=None, help="optional dedicated static validation block dirs")
    p.add_argument("--split-manifest", type=Path, default=None, help="global zero-overlap split_manifest_v14.json")
    p.add_argument("--out", required=True, type=Path, help="checkpoint and metrics output directory")
    p.add_argument("--ring-dir", type=Path, default=None, help="local directory for unpacked rolling ring")
    p.add_argument("--ring-blocks", type=int, default=12)
    p.add_argument("--rotate-every", type=int, default=500)
    p.add_argument("--steps", type=int, default=130_000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--chunk", type=int, default=CHUNK_BC_V14)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--h-dropout", type=float, default=0.25)
    p.add_argument("--onset-weight", type=float, default=MAX_ONSET_WEIGHT)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--save-minutes", type=float, default=15.0)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-batches", type=int, default=40)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--calibrate-final", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--d", type=int, default=None)
    p.add_argument("--ff", type=int, default=None)
    p.add_argument("--d-fuse", type=int, default=None)
    p.add_argument("--d-slow", type=int, default=None)
    p.add_argument("--d-skip", type=int, default=None)
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)

    summary = train_bc_v14_stream(
        blocks_dir=a.blocks if len(a.blocks) > 1 else a.blocks[0],
        out_dir=a.out,
        val_blocks_dir=(a.val_blocks if len(a.val_blocks) > 1 else a.val_blocks[0]) if a.val_blocks else None,
        split_manifest=a.split_manifest,
        ring_dir=a.ring_dir,
        ring_blocks=a.ring_blocks,
        rotate_every=a.rotate_every,
        steps=a.steps,
        batch_size=a.batch,
        chunk=a.chunk,
        num_workers=a.workers,
        lr=a.lr,
        warmup=a.warmup,
        min_lr=a.min_lr,
        weight_decay=a.weight_decay,
        grad_clip=a.grad_clip,
        h_dropout=a.h_dropout,
        base_onset_weight=a.onset_weight,
        bf16=a.bf16,
        compile_model=a.compile,
        resume=a.resume,
        save_every=a.save_every,
        save_minutes=a.save_minutes,
        val_every=a.val_every,
        val_batches=a.val_batches,
        val_frac=a.val_frac,
        seed=a.seed,
        calibrate_final=a.calibrate_final,
        d=a.d,
        ff=a.ff,
        d_fuse=a.d_fuse,
        d_slow=a.d_slow,
        d_skip=a.d_skip,
        device=a.device,
    )
    print(json.dumps(summary, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

