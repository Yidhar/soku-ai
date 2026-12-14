"""V14 Behavior Cloning Pretraining Pipeline (`bc_v14.py`).

Implements every V14 BC upgrade from `v14_architecture_spec.md` (Module 5 / Section 4):
  1. Winner / Elo sample weighting (`compute_sample_weights`) with per-PID volume capping.
  2. Strict player `PID`-disjoint train/val splitting (`split_matches_by_pid`), asserting ZERO
     player-ID overlap across both `p1_pid` and `p2_pid`.
  3. Per-character cancellable-window calibration (`calibrate_per_char_v14`), adjusting `intent=5`
     (`UseCard`) and `chord`/`dir` biases strictly on legal cancellable windows.
  4. Bounded annealed `onset_weight`: applied ONLY to `dir` change frames (`dir_onset_mask`),
     strictly capped at `<= 1.50`, linearly annealed to `1.0` over the last 20% of training steps,
     paired with `validate_dir_change_rate_gate` enforcing `dir_change_rate in [0.20, 0.24]`.
  5. Training-only auxiliary supervision for `h_bullet`, `aux_*` (`opp8`, `opp15`, `risk20`, `hp60`),
     AND `aux_card_legality` (`[T, B, 10, 3]` affordability / legal-now / cast target so `card_emb`
     and `CardSlotMLP` learn true semantics instead of freezing at random init).
  6. Persistent `h_slow` + `OpponentProfileV14` carry-over across consecutive chunks and rounds
     within each match (`MatchStreamBatcher`, NEVER cold-starting `h_slow = 0` on every 128f window!).
  7. Works cleanly on both synthetic mini-matches (fast unit tests) and real `blocks_v13` shards.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
DIR_CHANGE_RATE_LO = 0.20
DIR_CHANGE_RATE_HI = 0.24

AUX_WEIGHTS_V14: dict[str, float] = dict(
    opp8=0.03,
    opp15=0.03,
    risk20=0.03,
    hp60=0.01,
    bullet=0.10,
    card_legality=0.08,
)

HOLD_DURATIONS_V14 = A14.HOLD_DURATIONS_V14
SKILL_INTENTS_V14 = A14.SKILL_INTENTS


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

    def _eval_partition(vp: set[int]):
        tr_idx, va_idx, drop_idx = [], [], []
        for i, ps in enumerate(match_pids):
            if not ps:
                tr_idx.append(i)
            elif ps <= vp:
                va_idx.append(i)
            elif ps.isdisjoint(vp):
                tr_idx.append(i)
            else:
                drop_idx.append(i)
        return tr_idx, va_idx, drop_idx

    # Seed from deterministic matches, preferring lower-degree PIDs to keep train intact
    sorted_seeds = sorted(
        order_m,
        key=lambda i: (sum(len(pid_to_matches[p]) for p in match_pids[i]), order_m.index(i)),
    )
    for seed_i in sorted_seeds:
        ps = match_pids[seed_i]
        if not ps:
            continue
        cand_vp = val_pids | ps
        tr_idx, va_idx, _ = _eval_partition(cand_vp)
        if not tr_idx:
            continue  # Never starve training set completely
        val_pids = cand_vp
        if len(va_idx) >= target_val:
            break

    tr_idx, va_idx, drop_idx = _eval_partition(val_pids)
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
) -> dict[str, Any]:
    """Validate that predicted direction change rate lies within the human band `[0.20, 0.24]`."""
    pd = np.asarray(pred_dir.detach().cpu() if torch.is_tensor(pred_dir) else pred_dir, dtype=np.int64).reshape(-1)
    pv = np.asarray(prev_dir.detach().cpu() if torch.is_tensor(prev_dir) else prev_dir, dtype=np.int64).reshape(-1)
    if active_mask is not None:
        m = np.asarray(
            active_mask.detach().cpu() if torch.is_tensor(active_mask) else active_mask, dtype=bool
        ).reshape(-1)
        pd, pv = pd[m], pv[m]
    n = int(len(pd))
    if n == 0:
        return dict(dir_change_rate=None, passed=False, lo=float(lo), hi=float(hi), n=0)
    rate = float((pd != pv).mean())
    return dict(
        dir_change_rate=rate,
        passed=bool(float(lo) <= rate <= float(hi)),
        lo=float(lo),
        hi=float(hi),
        n=n,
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

    # 1. Intent (all 9 unambiguous classes, including intent=5 UseCard)
    w_sup = sup.float() * sw
    il = net.intent_logits(f).float()
    out["intent"] = _masked_mean(F.cross_entropy(il, iy, reduction="none"), w_sup)

    # 2. Direction (intent == 0 Direct OR intent == 5 UseCard), with bounded onset_weight ONLY on dir_onset_mask!
    is_direct = sup & (iy == M14.DIRECT_INTENT)
    is_card = sup & (iy == M14.USE_CARD_INTENT)
    needs_dir = is_direct | is_card
    w_dir = needs_dir.float() * sw
    if "dir_onset_mask" in t and eff_onset > 1.0:
        onset_mult = 1.0 + (eff_onset - 1.0) * t["dir_onset_mask"].float()
        w_dir = w_dir * onset_mult
    dl = net.dir_logits(f, iy).float()
    out["dir"] = _masked_mean(F.cross_entropy(dl, d_tgt, reduction="none"), w_dir)

    # 3. 12-way Sp-free Chord (Direct only)
    w_direct = is_direct.float() * sw
    cl = net.chord_logits(f, d_tgt).float()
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
        if "card_legality" in aux and "card_legality" in t:
            # Per-slot [N, 10, 3]: (affordable, legal_now, used_target)
            cl_logits = aux["card_legality"].float()
            cl_tgt = t["card_legality"].float()
            cl_bce = F.binary_cross_entropy_with_logits(cl_logits, cl_tgt, reduction="none").mean(-1)  # [N, 10]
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
) -> dict[str, Any]:
    """Per-character calibration strictly on legal cancellable windows (`cancellable_window_mask & sup`).

    Adjusts:
      - `intent=5` (`UseCard`) bias on legal ready cancellable windows (`cancellable & sup & card_ready`)
      - `chord` (12-way) & `dir` (9-way) logit bias shifts on legal cancellable Direct windows
    Computes exact fixed-point shifts per character `c in 0..19` (falling back to global shift when
    a character has fewer than `min_samples_per_char` legal cancellable frames) and optionally
    applies the global pooled shift directly to `net.h_intent` / `net.h_chord` / `net.h_dir`.
    """
    net.eval()
    dev = torch.device(device)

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

        # Character IDs from x["ids"][..., 2] (self char) or tg["char"]
        if "char" in tg:
            chars = tg["char"].reshape(N).long()
        else:
            chars = x["ids"].reshape(N, -1)[:, 2].long()

        m_cancel_sup = sup & cancel
        m_card_cal = m_cancel_sup & card_ready
        m_direct_cal = m_cancel_sup & (iy == M14.DIRECT_INTENT)

        il_all = net.intent_logits(f).float().cpu()
        dl_all = net.dir_logits(f, iy).float().cpu()
        cl_all = net.chord_logits(f, d_y.clamp(0, M14.N_DIR - 1)).float().cpu()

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
        use_char_card = c_n >= min_samples_per_char
        use_char_direct = ch_n >= min_samples_per_char
        per_char_out[cid] = dict(
            n_card_cancellable=c_n,
            n_direct_cancellable=ch_n,
            use_card_bias_delta=float(c_d if use_char_card else g_card_d),
            human_use_card_rate=c_h,
            model_use_card_before=c_before,
            model_use_card_after=c_after,
            chord_shift=(ch_s if use_char_direct else g_ch_shift).tolist(),
            dir_shift=(dir_s if use_char_direct else g_dir_shift).tolist(),
            used_char_specific=bool(use_char_card or use_char_direct),
        )

    net.train()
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
) -> MatchEpisodeV14:
    """Create a realistic synthetic multi-round match episode with causal OpponentProfile & slow events."""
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
    ids[:, 2] = int(char)
    ids[:, 3] = int(opp_char)

    # Sparse game-state event triggers for branchless slow GRU (1-3 Hz, plus round boundaries)
    slow_evt = np.zeros((L, 1), dtype=bool)
    slow_evt[::16, 0] = True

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
        card_idx=rng.integers(0, min(cfg["n_card"], 64), size=(L, M14.N_HAND_SLOTS), dtype=np.int64),
        weather_ids=np.full((L, 2), M14.WEATHER_NONE_ID, dtype=np.int64),
        obj_e=rng.standard_normal((L, cfg["e_enemy"], cfg["obj_dim"])).astype(np.float32) * 0.1,
        obj_e_act=rng.integers(0, min(cfg["n_obj_act"], 16), size=(L, cfg["e_enemy"]), dtype=np.int64),
        obj_e_mask=(rng.random((L, cfg["e_enemy"])) < 0.2),
        obj_b=rng.standard_normal((L, cfg["e_back"], cfg["obj_dim"])).astype(np.float32) * 0.1,
        obj_b_act=rng.integers(0, min(cfg["n_obj_act"], 16), size=(L, cfg["e_back"]), dtype=np.int64),
        obj_b_mask=(rng.random((L, cfg["e_back"])) < 0.2),
        extra=np.zeros((L, cfg["extra"]), dtype=np.float32),
        slow_evt=slow_evt,
    )

    intent = np.zeros(L, dtype=np.int64)
    intent[::25] = M14.USE_CARD_INTENT
    intent[7::20] = 1
    intent[13::30] = 6
    d_seq = rng.integers(0, M14.N_DIR, size=L, dtype=np.int64)
    prev_d = np.concatenate(([0], d_seq[:-1]))
    dir_onset = d_seq != prev_d
    round_reset = np.zeros(L, dtype=bool)
    for r_i in range(1, n_rounds):
        round_reset[r_i * round_len] = True
    card_ready = np.ones(L, dtype=bool)
    card_ready[::5] = False
    cancel_mask = np.ones(L, dtype=bool)
    cancel_mask[::4] = False

    card_leg = np.zeros((L, M14.N_HAND_SLOTS, M14.N_CARD_LEG), dtype=np.float32)
    card_leg[:, :5, 0] = card_ready[:, None].astype(np.float32)
    card_leg[:, :5, 1] = (card_ready & cancel_mask)[:, None].astype(np.float32)
    card_leg[:, 0, 2] = (intent == M14.USE_CARD_INTENT).astype(np.float32)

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
        opp8=rng.integers(0, 12, size=L, dtype=np.int64),
        opp15=rng.integers(0, 12, size=L, dtype=np.int64),
        risk=(rng.random((L, 3)) < 0.2).astype(np.float32),
        risk_ok=np.ones(L, dtype=bool),
        hp60=(rng.standard_normal(L) * 0.1).astype(np.float32),
        hp60_ok=np.ones(L, dtype=bool),
        bullet=rng.integers(0, M14.N_BULLET, size=L, dtype=np.int64),
        card_legality=card_leg,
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

    CRITICAL V14 INVARIANT:
      - Within the same match across consecutive chunks (`chunk = 128`): `h_slow` is carried over
        unchanged (NEVER zeroed at chunk boundaries or round boundaries!).
      - Across a round boundary inside a match: `round_reset[t] = True` zeroes `h_fast` only while
        `h_slow` and cumulative `opp_profile` persist across R1 -> R2 -> R3!
      - Only when a stream finishes a match and draws a new match are `h_fast` and `h_slow` reset
        (`match_reset[0] = True`).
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
    ):
        if not episodes:
            raise ValueError("MatchStreamBatcher requires at least one MatchEpisodeV14")
        self.episodes = list(episodes)
        self.B = int(batch_size)
        self.chunk = int(chunk)
        self.d_fast = int(d_fast)
        self.d_slow = int(d_slow)
        self.rng = np.random.default_rng(int(seed))
        if sample_weights is None:
            meta = [
                dict(side=e.side, p1_pid=e.p1_pid, p2_pid=e.p2_pid, elo=e.elo, won=e.won)
                for e in self.episodes
            ]
            self.ep_weights = compute_sample_weights(meta, normalize=True)
        else:
            self.ep_weights = np.asarray(sample_weights, dtype=np.float64)
        self.ep_probs = self.ep_weights / max(self.ep_weights.sum(), 1e-12)

        self.slots: list[dict[str, Any]] = [self._draw_slot(i) for i in range(self.B)]
        self.h_fast = torch.zeros(self.B, self.d_fast, dtype=torch.float32)
        self.h_slow = torch.zeros(self.B, self.d_slow, dtype=torch.float32)

    def _draw_slot(self, slot_idx: int) -> dict[str, Any]:
        ep_i = int(self.rng.choice(len(self.episodes), p=self.ep_probs))
        return dict(ep_i=ep_i, pos=0, is_new_match=True)

    def next_batch(
        self, device: str | torch.device = "cpu"
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(x [T,B,...], tg [T,B,...], h_fast0 [B,d], h_slow0 [B,d_slow], sample_w [B])`."""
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
        sw = np.ones(B, dtype=np.float32)
        h_fast0 = self.h_fast.clone()
        h_slow0 = self.h_slow.clone()

        for b in range(B):
            slot = self.slots[b]
            ep = self.episodes[slot["ep_i"]]
            L = int(ep.x_seq["self"].shape[0])
            pos = int(slot["pos"])
            if pos >= L:
                slot = self._draw_slot(b)
                self.slots[b] = slot
                ep = self.episodes[slot["ep_i"]]
                L = int(ep.x_seq["self"].shape[0])
                pos = 0

            if slot["is_new_match"]:
                h_fast0[b].zero_()
                h_slow0[b].zero_()

            sw[b] = float(self.ep_weights[slot["ep_i"]])
            end = min(pos + Tn, L)
            n_copy = end - pos
            for k, arr in ep.x_seq.items():
                x_out[k][:n_copy, b] = arr[pos:end]
            for k, arr in ep.tg_seq.items():
                tg_out[k][:n_copy, b] = arr[pos:end]
            if slot["is_new_match"]:
                tg_out["match_reset"][0, b] = True
            else:
                tg_out["match_reset"][0, b] = False
            if n_copy < Tn:
                # Pad tail of finished match with sup=False, then next call starts a fresh match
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
                if "card_slot_valid" in tg_out:
                    tg_out["card_slot_valid"][n_copy:, b] = False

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

def load_blocks_v14_episodes(
    blocks_root: str | Path,
    *,
    max_matches: int | None = None,
    seed: int = 14,
    val_frac: float = 0.05,
) -> tuple[list[MatchEpisodeV14], list[MatchEpisodeV14], dict[str, Any]]:
    """Build PID-disjoint train & val `MatchEpisodeV14` lists from real `blocks_v13` shards.

    Uses `opponent_profile_v14.profile_match_v14`, `v14_action.build_labels_v14`, and `assemble_v14`
    (when available) so real replay shards feed straight into `MatchStreamBatcher` with match-persistent
    `OpponentProfile` and `h_slow` carry-over across rounds!
    """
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

    # Dynamic import of assemble_v14 (landed by v14-obs-action)
    try:
        from . import assemble_v14 as AS14  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading real blocks_v13 shards into V14 features requires soku_ai.assemble_v14"
        ) from exc

    def _build_split(ms: list[dict[str, Any]]) -> list[MatchEpisodeV14]:
        eps: list[MatchEpisodeV14] = []
        s_off = int(AS14.CARD_STATIC_DIM)
        for m in ms:
            block = bs.blocks[m["_bk_idx"]]
            f0, f1 = int(m["frame_start"]), int(m["frame_end"])
            segs = playable_segments_from_cache(block.cache, f0, f1)
            if not segs:
                continue
            for side in (0, 1):
                char = int(m[f"p{side + 1}_char"])
                chunks_x, chunks_tg = [], []
                for s_idx, (ss, se) in enumerate(segs):
                    if se - ss < 4:
                        continue
                    lab = A14.build_labels_v14(block, f0, f1, side, ss, se, K=0, seed=seed)
                    L = len(lab["intent"])
                    g_me = lab["g_me"]
                    g_opp = lab["g_opp"]
                    rd = lab["ready"]
                    xb = AS14.assemble_v14(
                        block, g_me, np.full(L, side, np.int64), g_opp, rd,
                    )
                    xb.pop("ext_ok", None)
                    xb["slow_evt"] = xb.get("slow_evt", np.zeros((L, 1), dtype=bool))
                    xb["extra"] = xb.get("extra", np.zeros((L, M14.EXTRA), dtype=np.float32))
                    cs = xb["card_slots"]  # [L, 10, 54]: 40 static + 14 dynamic
                    slot_valid = cs[:, :, s_off + 0] > 0.5
                    affordable = (cs[:, :, s_off + 2] > 0.5).astype(np.float32)
                    usable_now = (cs[:, :, s_off + 13] > 0.5).astype(np.float32)
                    used_target = np.zeros((L, M14.N_HAND_SLOTS), dtype=np.float32)
                    used_target[:, 0] = (lab["intent"] == M14.USE_CARD_INTENT).astype(np.float32)
                    card_leg = np.stack((affordable, usable_now, used_target), axis=-1)
                    card_ready = usable_now[:, 0] > 0.5
                    prev_dir = A14._ego_dir_batch(lab["kx"][:L], lab["ky"][:L], lab["face"][:L])
                    r_reset = np.zeros(L, dtype=bool)
                    r_reset[0] = (s_idx > 0)
                    m_reset = np.zeros(L, dtype=bool)
                    m_reset[0] = (s_idx == 0)
                    tg_seg = dict(
                        sup=lab["sup"],
                        h_sup=lab["h_sup"],
                        intent=lab["intent"],
                        dir=lab["dir"],
                        prev_dir=prev_dir,
                        chord=lab["chord"],
                        use_d=lab["use_d"],
                        skill_bc=lab["skill_bc"],
                        hold=lab["hold"],
                        cmin=lab["cmin"],
                        dir_onset_mask=lab["dir_onset_mask"],
                        cancellable_window_mask=lab["cancellable_window_mask"],
                        card_ready=card_ready,
                        card_legality=card_leg,
                        card_slot_valid=slot_valid,
                        round_reset=r_reset,
                        match_reset=m_reset,
                        char=np.full(L, char, dtype=np.int64),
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

    return _build_split(train_m), _build_split(val_m), split_info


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
        )
        vx, vtg, vhf, vhs, _ = val_batcher.next_batch(device=dev)
        net.eval()
        with torch.no_grad():
            _, val_metrics, _, _ = compute_bc_v14_loss(
                net, vx, vtg, h_fast0=vhf, h_slow0=vhs, onset_weight=1.0
            )
            # Evaluate dir_change_rate validation gate on val batch
            feat, _, _, _, _ = net.forward_chunk(
                vx, h_fast0=vhf, h_slow0=vhs,
                round_resets=vtg.get("round_reset"), match_resets=vtg.get("match_reset"),
            )
            pred_d = net.dir_logits(feat.reshape(-1, feat.shape[-1]), vtg["intent"].reshape(-1)).argmax(-1)
            prev_d = vtg["prev_dir"].reshape(-1) if "prev_dir" in vtg else torch.zeros_like(pred_d)
            d_mask = vtg["sup"].reshape(-1).bool() & (vtg["intent"].reshape(-1) == M14.DIRECT_INTENT)
            gate = validate_dir_change_rate_gate(pred_d, prev_d, active_mask=d_mask)
        net.train()
        result["val_metrics"] = val_metrics
        result["dir_change_gate"] = gate

    if out_path is not None:
        P14.save_v14_checkpoint(out_path, net, extra=dict(bc_v14_steps=cfg.steps))
        result["checkpoint"] = str(out_path)

    return result
