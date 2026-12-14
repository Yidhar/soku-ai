"""V14 Camping-Proof SMDP Dual-Horizon PPO, Zero-Agency Freeze Pause & Context-Gated Reverse KL.

Wired directly to `model_v14.PolicyV14` / `V14Heads`, `ppo_v14.PPOAdapterV14` / `CriticV14` / `PopArtHead`,
and `v14_action` (CHORDS_V14, INTENT_USE_CARD=5).

Key architectural invariants (v14_architecture_spec.md Module 5):
1. Zero-Agency Freeze Pause (`dt = 0`):
   Discount pauses ONLY when `me` has zero agency (`me.hitstop > 0`, global `spellStopCounter > 0`,
   or frozen by opponent's Sakuya Stopwatch `frozen_by_opp_time_stop`). NEVER pauses when `me` is
   freely acting inside Sakuya's own Stopwatch (`me.time_stop > 0` while `opp` is frozen).
2. Wall-Clock Invariant SMDP Dual-Horizon GAE (`smdp_dual_gae_v14`):
   - Over decision step `t` spanning `k_t >= 0` non-frozen physical frames, discount is strictly
     wall-clock `gamma ** k_t` (so `4 x hold1 == 1 x hold4` identically), while `lam_dec` multiplies
     ONCE per decision (not per held frame).
   - Tactical horizon (`V_tac`): `gamma_tac=0.9985`, `lam_tac=0.96`, `gamma_round_tac=0.0` (hard-stopped
     at round KO).
   - Match horizon (`V_mat`): `gamma_mat=0.9992`, `lam_mat=0.97`, cross-round 1-step TD handoff
     `gamma_round_mat=0.95`, `lam_round_mat=0.0` at `round_done & ~match_done`, hard-stopped at `match_done`.
   - Combined normalized advantage: `A = 0.70 * norm(A_tac) + 0.30 * norm(A_mat)`.
   - Default BPTT chunk `128`, pure zero-sum reward profile `minimal_v1 (taken_weight=1.0)`.
3. Context-Gated Reverse KL (`v14_kl_loss`):
   - Strictly ZERO reverse KL on unready card frames (hand has no affordable/legal card).
   - Cleanly decoupled per-context reverse KL (zero cross-head slot or defensive-threat coupling):
     * 4 legal `UseCard` (`intent=5`) windows: `neutral_card`, `guard_cancel_card`,
       `wakeup_reversal_card`, `hitstop_cancel_card` + `use_d` (`{Sp, D+Sp}`)
     * Blockstun `D` (Border Escape BE) in `150..166`
     * Air/ground dashes `intent in (6, 7)` (each protected independently so `44` never collapses)
     * Skills `intent in (1, 2, 3, 4, 8)` + `skill_bc` trigger
4. Dual Value Loss (`dual_value_loss_v14`):
   - PopArt + Huber / clipped VF loss on `(V_tac, V_mat)`, natively compatible with `ppo_v14.PopArtHead`
     and standalone `PopArtNormalizer`, replacing raw `vf_coef=10` unclipped MSE.
5. Non-Leaky Execution Schedule (`ExecutionPulseSchedule`):
   - Supports `"none"`, `"pulse"` (periodic relax + anchor consolidation), or `"head_isolated"`
     (isolated execution head/adapter parameters); explicitly rejects leaky shared permanent
     `combo_execution_v1`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model_v14 as M14
from . import ppo_v14 as P14
from . import v14_action as A14
from .policy import _bin_kl_logspace, _cat_kl_ent, _cat_rkl, _keep, _marginal_logs

# --------------------------------------------------------------------------- Constants

CHUNK_V14 = 128
REWARD_PROFILE_V14 = "minimal_v1"
TAKEN_WEIGHT_V14 = 1.0

GAMMA_TAC = 0.9985
LAM_TAC = 0.96
GAMMA_ROUND_TAC = 0.0

GAMMA_MAT = 0.9992
LAM_MAT = 0.97
GAMMA_ROUND_MAT = 0.95
LAM_ROUND_MAT = 0.0

ADV_W_TAC = 0.70
ADV_W_MAT = 0.30

N_INTENT_V14 = A14.N_INTENT
N_DIR_V14 = A14.N_DIR
N_CHORD_V14 = A14.N_CHORD
N_USE_D_V14 = A14.N_USE_D
N_SKILL_BC_V14 = A14.N_SKILL_BC
N_HOLD_V14 = A14.N_HOLD

INTENT_DIRECT = A14.INTENT_DIRECT
SKILL_INTENTS_V14 = A14.SKILL_INTENTS
INTENT_USE_CARD = A14.INTENT_USE_CARD
DASH_INTENTS_V14 = A14.DASH_INTENTS
CHORDS_V14 = A14.CHORDS_V14
BTN_D_BIT = A14.BIT_D
D_CHORD_INDICES_V14 = tuple(i for i, mask in enumerate(CHORDS_V14) if (int(mask) & BTN_D_BIT) != 0)


def d_chord_indices(chords: tuple[int, ...] | None = None) -> tuple[int, ...]:
    """Chord class indices in CHORDS_V14 whose bitmask includes D (bit 3, 0x08)."""
    table = CHORDS_V14 if chords is None else chords
    return tuple(i for i, mask in enumerate(table) if (int(mask) & BTN_D_BIT) != 0)


# --------------------------------------------------------------------------- 1. Zero-Agency Freeze Pause

def is_frozen_no_agency(
    me_hitstop,
    spell_stop_counter,
    frozen_by_opp_time_stop,
    *,
    me_time_stop=None,
):
    """True (meaning `dt = 0`, discount paused) ONLY when `me` has ZERO agency.

    Freeze pause triggers iff ANY of:
      1. `me_hitstop > 0` (self hitstop / blockstop freeze frames)
      2. `spell_stop_counter > 0` (global 45-60f spell flash dark freeze)
      3. `frozen_by_opp_time_stop` (True / > 0: opponent's Sakuya Stopwatch froze `me`)

    CRITICAL GUARDRAIL:
      NEVER sets `dt = 0` when `me` is freely acting inside Sakuya's own Stopwatch
      (`me_time_stop > 0` while `opp` is frozen). Passing `me_time_stop` never triggers pause.
    """
    _ = me_time_stop  # Explicitly ignored: own Stopwatch grants agency -> wall-clock dt stays 1.
    if (
        isinstance(me_hitstop, torch.Tensor)
        or isinstance(spell_stop_counter, torch.Tensor)
        or isinstance(frozen_by_opp_time_stop, torch.Tensor)
    ):
        ref = next(
            t for t in (me_hitstop, spell_stop_counter, frozen_by_opp_time_stop)
            if isinstance(t, torch.Tensor)
        )
        mh = torch.as_tensor(me_hitstop, device=ref.device)
        ss = torch.as_tensor(spell_stop_counter, device=ref.device)
        ot = torch.as_tensor(frozen_by_opp_time_stop, device=ref.device)
        return (mh > 0) | (ss > 0) | (ot.bool() if ot.dtype == torch.bool else (ot > 0))
    if (
        isinstance(me_hitstop, np.ndarray)
        or isinstance(spell_stop_counter, np.ndarray)
        or isinstance(frozen_by_opp_time_stop, np.ndarray)
    ):
        mh = np.asarray(me_hitstop)
        ss = np.asarray(spell_stop_counter)
        ot = np.asarray(frozen_by_opp_time_stop)
        return (mh > 0) | (ss > 0) | (ot.astype(bool) if ot.dtype == np.bool_ else (ot > 0))
    return bool((me_hitstop > 0) or (spell_stop_counter > 0) or bool(frozen_by_opp_time_stop))


def frame_dt(
    me_hitstop,
    spell_stop_counter,
    frozen_by_opp_time_stop,
    *,
    me_time_stop=None,
):
    """Per-frame wall-clock elapsed time `dt in {0, 1}`: 0 iff zero-agency frozen, else 1."""
    frozen = is_frozen_no_agency(
        me_hitstop, spell_stop_counter, frozen_by_opp_time_stop, me_time_stop=me_time_stop
    )
    if isinstance(frozen, torch.Tensor):
        return (~frozen).to(torch.long)
    if isinstance(frozen, np.ndarray):
        return (~frozen).astype(np.int64)
    return 0 if frozen else 1


def frame_dt_from_ext(ext, side: int) -> int:
    """Compute scalar wall-clock `dt in {0, 1}` directly from a `protocol.Ext` packet (`EXT_V14` aware).

    Uses:
      - `me_hitstop = ext.players[side].hitstop`
      - `global_spell_stop = max(ext.v14[0].spell_stop_counter, ext.v14[1].spell_stop_counter)` when `ext.v14` present
      - `frozen_by_opp_time_stop = ext.players[1 - side].time_stop > 0` (NEVER pauses on own `time_stop`!)
    """
    if ext is None:
        return 1
    opp = 1 - int(side)
    me_hs = int(getattr(ext.players[side], "hitstop", 0))
    me_ts = int(getattr(ext.players[side], "time_stop", 0))
    opp_ts = int(getattr(ext.players[opp], "time_stop", 0))
    v14 = getattr(ext, "v14", None)
    if v14 is not None and len(v14) == 2:
        global_ss = max(
            int(getattr(v14[0], "spell_stop_counter", 0)),
            int(getattr(v14[1], "spell_stop_counter", 0)),
        )
    else:
        global_ss = 0
    return int(frame_dt(me_hs, global_ss, opp_ts > 0, me_time_stop=me_ts))


def compress_frames_to_decisions(
    rewards,
    active,
    is_frozen,
    round_done,
    match_done,
    v_tac,
    v_mat,
    *,
    gamma_tac: float = GAMMA_TAC,
    gamma_mat: float = GAMMA_MAT,
) -> dict[str, torch.Tensor]:
    """Collapse a 1D per-frame rollout `[T_frames]` into SMDP decision steps `[T_dec]`.

    For each decision `i` starting at frame `t_i` and spanning `[t_i, t_{i+1})` (ending at the next
    active decision, or immediately after a round/match boundary):
      - `dt[i]` = count of non-frozen physical frames in the span (`>= 0`)
      - `reward_tac[i]` = sum_{tau in span} gamma_tac^(elapsed_unfrozen(tau)) * rewards[tau]
      - `reward_mat[i]` = sum_{tau in span} gamma_mat^(elapsed_unfrozen(tau)) * rewards[tau]
      - `round_done[i]` = any(round_done[span])
      - `match_done[i]` = any(match_done[span])
      - `v_tac[i] = v_tac[t_i]`, `v_mat[i] = v_mat[t_i]`

    Guarantees exact wall-clock invariance (`4 x hold1 == 1 x hold4`) for arbitrary frame rewards.
    """
    r_t = torch.as_tensor(rewards, dtype=torch.float64).flatten()
    act_t = torch.as_tensor(active, dtype=torch.bool).flatten()
    frz_t = torch.as_tensor(is_frozen, dtype=torch.bool).flatten()
    rd_t = torch.as_tensor(round_done, dtype=torch.bool).flatten()
    md_t = torch.as_tensor(match_done, dtype=torch.bool).flatten()
    vt_t = torch.as_tensor(v_tac, dtype=torch.float64).flatten()
    vm_t = torch.as_tensor(v_mat, dtype=torch.float64).flatten()

    T = int(r_t.numel())
    dec_starts = torch.nonzero(act_t, as_tuple=False).flatten().tolist()
    dtype = v_tac.dtype if isinstance(v_tac, torch.Tensor) and v_tac.is_floating_point() else torch.float32
    if not dec_starts:
        empty_f = torch.zeros(0, dtype=dtype)
        empty_b = torch.zeros(0, dtype=torch.bool)
        empty_i = torch.zeros(0, dtype=torch.long)
        return dict(
            indices=empty_i,
            dt=empty_f,
            reward_tac=empty_f,
            reward_mat=empty_f,
            round_done=empty_b,
            match_done=empty_b,
            v_tac=empty_f,
            v_mat=empty_f,
        )

    out_idx, out_dt, out_rt, out_rm, out_rd, out_md, out_vt, out_vm = [], [], [], [], [], [], [], []
    for k, s in enumerate(dec_starts):
        e = dec_starts[k + 1] if (k + 1 < len(dec_starts)) else T
        elapsed = 0
        acc_tac = 0.0
        acc_mat = 0.0
        r_done = False
        m_done = False
        for tau in range(s, e):
            rv = float(r_t[tau].item())
            if rv != 0.0:
                acc_tac += (gamma_tac ** elapsed) * rv
                acc_mat += (gamma_mat ** elapsed) * rv
            if not bool(frz_t[tau].item()):
                elapsed += 1
            if bool(md_t[tau].item()):
                m_done = True
                r_done = True
                break
            if bool(rd_t[tau].item()):
                r_done = True
                break
        out_idx.append(s)
        out_dt.append(float(elapsed))
        out_rt.append(acc_tac)
        out_rm.append(acc_mat)
        out_rd.append(r_done)
        out_md.append(m_done)
        out_vt.append(float(vt_t[s].item()))
        out_vm.append(float(vm_t[s].item()))

    return dict(
        indices=torch.tensor(out_idx, dtype=torch.long),
        dt=torch.tensor(out_dt, dtype=dtype),
        reward_tac=torch.tensor(out_rt, dtype=dtype),
        reward_mat=torch.tensor(out_rm, dtype=dtype),
        round_done=torch.tensor(out_rd, dtype=torch.bool),
        match_done=torch.tensor(out_md, dtype=torch.bool),
        v_tac=torch.tensor(out_vt, dtype=dtype),
        v_mat=torch.tensor(out_vm, dtype=dtype),
    )


# --------------------------------------------------------------------------- 2. SMDP Dual-Horizon GAE

@dataclass
class DualGAEResult:
    adv: torch.Tensor
    adv_tac: torch.Tensor
    adv_mat: torch.Tensor
    adv_tac_norm: torch.Tensor
    adv_mat_norm: torch.Tensor
    ret_tac: torch.Tensor
    ret_mat: torch.Tensor


def _normalize_masked(x: torch.Tensor, mask: torch.Tensor | None, eps: float = 1e-8) -> torch.Tensor:
    flat = x.reshape(-1) if mask is None else x[mask]
    if flat.numel() == 0:
        return torch.zeros_like(x)
    return (x - flat.mean()) / (flat.std(unbiased=False) + eps)


def smdp_dual_gae_v14(
    reward: torch.Tensor,
    v_tac: torch.Tensor,
    v_mat: torch.Tensor,
    dt: torch.Tensor,
    round_done: torch.Tensor,
    match_done: torch.Tensor,
    boot_tac: torch.Tensor | float,
    boot_mat: torch.Tensor | float,
    *,
    reward_mat: torch.Tensor | None = None,
    gamma_tac: float = GAMMA_TAC,
    lam_tac: float = LAM_TAC,
    gamma_round_tac: float = GAMMA_ROUND_TAC,
    gamma_mat: float = GAMMA_MAT,
    lam_mat: float = LAM_MAT,
    gamma_round_mat: float = GAMMA_ROUND_MAT,
    lam_round_mat: float = LAM_ROUND_MAT,
    w_tac: float = ADV_W_TAC,
    w_mat: float = ADV_W_MAT,
    active_mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> DualGAEResult:
    """Wall-clock invariant SMDP Dual-Horizon GAE over `[W, T]` (or `[T]`) decision steps.

    Invariants:
      - Step discount is strictly wall-clock `gamma ** k_t` (`dt[w, t] = k_t >= 0` non-frozen frames),
        while `lam` multiplies ONCE per decision step (not per held frame).
      - `V_tac`: hard-stopped at round KO (`gamma_round_tac = 0.0`) and match end.
      - `V_mat`: cross-round 1-step TD handoff at `round_done & ~match_done`
        (`d_mat = (gamma_mat ** k_t) * gamma_round_mat`, `l_mat = lam_round_mat = 0.0`),
        hard-stopped at `match_done`.
      - Combined advantage: `A = w_tac * norm(A_tac) + w_mat * norm(A_mat)` (default 0.70 / 0.30).
    """
    squeeze = v_tac.ndim == 1
    dtype = v_tac.dtype if v_tac.is_floating_point() else torch.float32
    dev = v_tac.device

    def _to2d(t, dt_=dtype):
        x = torch.as_tensor(t, dtype=dt_, device=dev)
        return x.unsqueeze(0) if squeeze and x.ndim == 1 else x

    r_tac = _to2d(reward, dtype)
    r_mat = r_tac if reward_mat is None else _to2d(reward_mat, dtype)
    vt = _to2d(v_tac, dtype)
    vm = _to2d(v_mat, dtype)
    dt_t = _to2d(dt, dtype).clamp_min(0.0)
    rd = _to2d(round_done, torch.bool)
    md = _to2d(match_done, torch.bool)
    W, T = vt.shape

    bt = torch.as_tensor(boot_tac, dtype=dtype, device=dev).reshape(-1)
    bm = torch.as_tensor(boot_mat, dtype=dtype, device=dev).reshape(-1)
    if bt.numel() == 1 and W > 1:
        bt = bt.expand(W)
    if bm.numel() == 1 and W > 1:
        bm = bm.expand(W)

    adv_tac = torch.empty_like(vt)
    adv_mat = torch.empty_like(vm)
    fut_tac = bt.clone()
    fut_mat = bm.clone()
    tr_tac = torch.zeros(W, dtype=dtype, device=dev)
    tr_mat = torch.zeros(W, dtype=dtype, device=dev)
    zero = torch.zeros(W, dtype=dtype, device=dev)

    g_tac_t = torch.tensor(float(gamma_tac), dtype=dtype, device=dev)
    l_tac_t = torch.tensor(float(lam_tac), dtype=dtype, device=dev)
    gr_tac_t = torch.tensor(float(gamma_round_tac), dtype=dtype, device=dev)
    g_mat_t = torch.tensor(float(gamma_mat), dtype=dtype, device=dev)
    l_mat_t = torch.tensor(float(lam_mat), dtype=dtype, device=dev)
    gr_mat_t = torch.tensor(float(gamma_round_mat), dtype=dtype, device=dev)
    lr_mat_t = torch.tensor(float(lam_round_mat), dtype=dtype, device=dev)

    for t in reversed(range(T)):
        m_end = md[:, t]
        r_end = rd[:, t] & (~m_end)
        in_round = (~rd[:, t]) & (~m_end)
        k_t = dt_t[:, t]

        gt_step = torch.pow(g_tac_t, k_t)
        gm_step = torch.pow(g_mat_t, k_t)

        d_tac = torch.where(in_round, gt_step, torch.where(r_end, gt_step * gr_tac_t, zero))
        l_tac = torch.where(in_round, l_tac_t, zero)
        delta_tac = r_tac[:, t] + d_tac * fut_tac - vt[:, t]
        tr_tac = delta_tac + d_tac * l_tac * tr_tac
        adv_tac[:, t] = tr_tac
        fut_tac = vt[:, t]

        d_mat = torch.where(in_round, gm_step, torch.where(r_end, gm_step * gr_mat_t, zero))
        l_mat = torch.where(in_round, l_mat_t, torch.where(r_end, lr_mat_t, zero))
        delta_mat = r_mat[:, t] + d_mat * fut_mat - vm[:, t]
        tr_mat = delta_mat + d_mat * l_mat * tr_mat
        adv_mat[:, t] = tr_mat
        fut_mat = vm[:, t]

    ret_tac = adv_tac + vt
    ret_mat = adv_mat + vm

    am = _to2d(active_mask, torch.bool) if active_mask is not None else None
    adv_tac_n = _normalize_masked(adv_tac, am, eps=eps)
    adv_mat_n = _normalize_masked(adv_mat, am, eps=eps)
    adv = float(w_tac) * adv_tac_n + float(w_mat) * adv_mat_n

    if squeeze:
        return DualGAEResult(
            adv=adv.squeeze(0),
            adv_tac=adv_tac.squeeze(0),
            adv_mat=adv_mat.squeeze(0),
            adv_tac_norm=adv_tac_n.squeeze(0),
            adv_mat_norm=adv_mat_n.squeeze(0),
            ret_tac=ret_tac.squeeze(0),
            ret_mat=ret_mat.squeeze(0),
        )
    return DualGAEResult(
        adv=adv,
        adv_tac=adv_tac,
        adv_mat=adv_mat,
        adv_tac_norm=adv_tac_n,
        adv_mat_norm=adv_mat_n,
        ret_tac=ret_tac,
        ret_mat=ret_mat,
    )


# --------------------------------------------------------------------------- 3. V14 Action Log-Prob & Context-Gated KL

def _as_v14_heads(heads) -> M14.V14Heads:
    """Normalize V14Heads (6-field NamedTuple/tuple/dict) cleanly."""
    if isinstance(heads, M14.V14Heads):
        return heads
    if isinstance(heads, dict):
        return M14.V14Heads(
            intent=heads["intent"],
            dir=heads["dir"],
            chord=heads["chord"],
            use_d=heads["use_d"],
            skill_bc=heads["skill_bc"],
            hold=heads["hold"],
        )
    if len(heads) == 6:
        return M14.V14Heads(*heads)
    raise ValueError(f"Expected V14Heads (6 fields: intent, dir, chord, use_d, skill_bc, hold), got len={len(heads)}")


def _as_v14_action6(actions) -> torch.Tensor:
    """Accept `[..., 6]` `(intent, dir, chord, use_d, skill_bc, hold)` tensor or dict -> `[..., 6]` long tensor."""
    if isinstance(actions, dict):
        return torch.stack(
            (
                actions["intent"].long(),
                actions["dir"].long(),
                actions["chord"].long(),
                actions["use_d"].long(),
                actions["skill_bc"].long(),
                actions["hold"].long(),
            ),
            dim=-1,
        )
    t = torch.as_tensor(actions, dtype=torch.long)
    if t.shape[-1] == 6:
        return t
    raise ValueError(f"Expected V14 6-column actions (intent, dir, chord, use_d, skill_bc, hold), got shape {tuple(t.shape)}")


def v14_log_prob(heads, actions) -> torch.Tensor:
    """Exact log P(action | V14Heads) delegating to `ppo_v14.log_prob_v14`."""
    return P14.log_prob_v14(_as_v14_heads(heads), _as_v14_action6(actions))


@dataclass
class V14KLConfig:
    """Decoupled forward + context-gated reverse KL coefficients for V14 PPO."""
    kl_coef: float = 0.05
    # Forward KL per-head weights: ordered as HEAD_NAMES_V14 = (intent, dir, chord, use_d, skill_bc, hold)
    kl_intent_scale: float = 1.0
    kl_dir_scale: float = 1.0
    kl_chord_scale: float = 1.0
    kl_use_d_scale: float = 1.0
    kl_skill_bc_scale: float = 1.0
    kl_hold_scale: float = 1.0
    kl_threat_scale: float = 2.0  # Applies ONLY to base forward KL, NEVER to context reverse KL!
    # 4 legal UseCard (intent=5) reverse-KL windows (strictly 0 on unready frames)
    rev_neutral_card: float = 0.50
    rev_guard_cancel_card: float = 1.50
    rev_wakeup_reversal_card: float = 1.50
    rev_hitstop_cancel_card: float = 1.00
    rev_use_card_d: float = 0.25  # 2-way {Sp, D+Sp} reverse KL on legal intent=5 frames
    # Blockstun D (Border Escape BE) in 150..166
    rev_blockstun_be: float = 1.00
    # Air/ground dashes intent in (6, 7) (each protected independently so 44 never dies!)
    rev_dash: float = 0.50
    # Skills intent in (1, 2, 3, 4, 8) + B/C trigger
    rev_skill: float = 0.50


def build_v14_kl_context_masks(
    me_action: torch.Tensor,
    me_hitstop: torch.Tensor,
    card_ready: torch.Tensor,
    *,
    sys_usable_in_guard: torch.Tensor | None = None,
    has_invul_card: torch.Tensor | None = None,
    in_combo_cancel: torch.Tensor | None = None,
    me_frame_flags: torch.Tensor | None = None,
    has_air_card: torch.Tensor | None = None,
    has_ground_card: torch.Tensor | None = None,
    is_airborne: torch.Tensor | None = None,
    front_card_idx: torch.Tensor | None = None,
    mv_active: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Build mutually clear context masks for V14 context-gated reverse KL.

    Every `*_card` mask is strictly intersected with `card_ready` so unready / illegal card frames
    NEVER receive any card reverse-KL gradient.

    Aligned 100% with `assemble_v14.usable_now`, `live_v14`, and `v14_action.cancellable_window_mask_batch`:
      - **P0-8 + Wave 2 (`#157` M1 / `#158` M9)**: Shot / bullet (`400..499`) AND projectile-skill (`500..599`)
        attacks incur hitstop on the spawned projectile (`me.hitstop == 0`), yet are legally cancellable into
        skill/spell/system cards (`hitstop_cancel_card`).
      - **Addendum A/B + Wave 2 (`#158` M2/M6/M7)**:
        * `has_air_card` / `has_ground_card` (or `front_card_idx` table lookup) apply uniformly to ALL 3 card
          kinds (system `kind == 0`, skill `kind == 1` — 130/243 skills are strictly ground-only in `th123.exe`! —
          AND spell `kind == 2`).
        * Guard-only cards (`guard_ok & ~ground_ok & ~air_ok`, i.e., `12` Yoi-goshi & `13` Feather Robe)
          are strictly legal ONLY in right-block (`150..157` for `13`; `150..157` or `(158 & ~airborne)` for `12`;
          strictly `False` on wrong-block `159..166`, airborne `158`, wakeup even though `13` has `invincible=1`,
          neutral, jump-startup, and hitstop/shot cancel windows!).
        * Mountain Vapor (`mv_active=True`, `w == 11`): `card_idx == 0` is identity-masked (Actor-fair) while
          `usable_now[:, 0] == 1.0` (`card_ready=True`); blind-cast legality is preserved across all actionable,
          cancel, jump-startup, blockstun (`150..166`), and wakeup contexts without peeking at card identity.
        * Jump startup (`6..8`) requires `air_ok`.
        * Final actionable guard-recovery (`in_blockstun & (me_frame_flags & 0x20 != 0)`) admits normal
          ground/air-legal cards into `neutral_card` (strictly excluding guard-only cards `12`/`13`).
      - **Wave 2 (`#157` M3 + `#163`)**: `neutral_base` strictly excludes non-neutral states (`100..114`
        grabbed, `143/145` guard crush, `180/181` air-tech, `220..226` Border Escape, `600..699` mid-spell);
        when `me_frame_flags` is provided, `can_act | in_jump_startup` decides dash/movement frames `200..219`
        (preserving actionable `204` ground-dash recovery & late `201`/`215` frames); in the no-ext fallback,
        uses `(0..49) | (200..214 excl. 201/205) | 218` (excluding `201/205/215/219` while keeping `204/218`).
    """
    act = torch.as_tensor(me_action, dtype=torch.long)
    dev = act.device
    hs = torch.as_tensor(me_hitstop, dtype=torch.long, device=dev)
    ready = torch.as_tensor(card_ready, dtype=torch.bool, device=dev)

    in_blockstun = (act >= A14.BLOCKSTUN_LO) & (act <= A14.BLOCKSTUN_HI)
    in_right_gnd_block = (act >= 150) & (act <= 157)
    in_air_block = act == 158
    in_hitstun = (act >= 50) & (act <= 96)
    in_wakeup = (
        (act == 97) | (act == 98) | (act == 99)
        | (act == 197) | (act == 198) | (act == 199)
    )
    in_grabbed = (act >= A14.GRABBED_LO) & (act <= A14.GRABBED_HI)
    in_crush = (act == 143) | (act == 145)
    in_airtech = (act == 180) | (act == 181)
    in_be = (act >= 220) & (act <= 226)
    in_spell = (act >= 600) & (act <= 699)
    in_jump_startup = (act >= A14.JUMP_START_LO) & (act <= A14.JUMP_START_HI)
    in_attack = (act >= A14.ATTACK_LO) & (act <= A14.ATTACK_HI)
    in_shot_cancel = (act >= A14.PROJ_CANCEL_LO) & (act <= A14.PROJ_CANCEL_HI)
    if in_combo_cancel is not None:
        hitstop_win = in_attack & torch.as_tensor(in_combo_cancel, dtype=torch.bool, device=dev)
    else:
        hitstop_win = (in_attack & (hs > 0)) | in_shot_cancel

    is_c12 = torch.zeros_like(ready)
    if front_card_idx is not None:
        from . import tables_v14 as T14
        cidx = torch.as_tensor(front_card_idx, dtype=torch.long, device=dev).clamp(0, T14.N_CARD - 1)
        cidx_np = cidx.detach().cpu().numpy()
        has_c = cidx > 0
        is_c12 = cidx == int(T14.card_row(0, 12))
        t_guard = has_c & torch.as_tensor(T14.CARD_USABLE_IN_GUARD_V14[cidx_np] != 0, dtype=torch.bool, device=dev)
        t_invul = has_c & torch.as_tensor(
            (T14.CARD_INVINCIBLE_V14[cidx_np] != 0) | (T14.CARD_IS_REVERSAL_V14[cidx_np] != 0),
            dtype=torch.bool, device=dev,
        )
        t_air = has_c & torch.as_tensor(T14.CARD_HAS_AIR_ACT_V14[cidx_np] != 0, dtype=torch.bool, device=dev)
        t_ground = has_c & torch.as_tensor(T14.CARD_HAS_GROUND_ACT_V14[cidx_np] != 0, dtype=torch.bool, device=dev)
    else:
        t_guard = t_invul = t_air = t_ground = torch.ones_like(ready)

    mv_a = torch.zeros_like(ready) if mv_active is None else torch.as_tensor(mv_active, dtype=torch.bool, device=dev)
    guard_ok = (t_guard if sys_usable_in_guard is None else torch.as_tensor(sys_usable_in_guard, dtype=torch.bool, device=dev)) | mv_a
    invul_ok = (t_invul if has_invul_card is None else torch.as_tensor(has_invul_card, dtype=torch.bool, device=dev)) | mv_a
    air_ok = (t_air if has_air_card is None else torch.as_tensor(has_air_card, dtype=torch.bool, device=dev)) | mv_a
    ground_ok = (t_ground if has_ground_card is None else torch.as_tensor(has_ground_card, dtype=torch.bool, device=dev)) | mv_a

    guard_only = guard_ok & (~ground_ok) & (~air_ok) & (~mv_a)
    if is_airborne is not None:
        airborne = torch.as_tensor(is_airborne, dtype=torch.bool, device=dev)
        normal_ok = torch.where(airborne, air_ok, ground_ok)
    else:
        airborne = torch.zeros_like(ready)
        normal_ok = ground_ok

    # Wave 2 (#158 M6/M7): 13 Feather Robe strictly 150..157; 12 Yoi-goshi strictly 150..157 or (158 & ~airborne);
    # neither is legal on wrong-block 159..166 or airborne 158; under Mountain Vapor (mv_a), blind casts span 150..166.
    guard_block_win = torch.where(mv_a, in_blockstun, in_right_gnd_block | (is_c12 & in_air_block & (~airborne)))
    guard_cancel_card = ready & guard_block_win & guard_ok
    wakeup_reversal_card = ready & in_wakeup & invul_ok & (~guard_only) & ground_ok
    hitstop_cancel_card = ready & hitstop_win & (~guard_only) & normal_ok

    # Wave 2 (#157 M3 + #163): Neutral card window excludes non-neutral states; when me_frame_flags is provided,
    # can_act decides dash/movement frames (incl. 204 ground-dash recovery); jump startup (6..8) requires air_ok;
    # final actionable guard-recovery (in_blockstun & ff & 0x20) allows normal non-guard-only cards.
    in_non_neutral = (
        in_blockstun | in_wakeup | in_attack | in_hitstun
        | in_grabbed | in_crush | in_airtech | in_be | in_spell
    )
    if me_frame_flags is not None:
        can_act = (torch.as_tensor(me_frame_flags, dtype=torch.long, device=dev) & 0x20) != 0
        neutral_base = ready & (~in_non_neutral) & (can_act | in_jump_startup)
        neutral_main = neutral_base & (~guard_only) & torch.where(in_jump_startup, air_ok, normal_ok)
        block_rec_normal = ready & in_blockstun & can_act & (~guard_ok) & (~guard_only) & normal_ok
        neutral_card = neutral_main | block_rec_normal
    else:
        in_unact_dash_fallback = (act == 201) | (act == 205) | (act == 215) | (act == 219)
        fallback_neutral = (
            ((act >= 0) & (act < 50))
            | ((act >= 200) & (act <= 214) & (~in_unact_dash_fallback))
            | (act == 218)
        )
        neutral_base = ready & (~in_non_neutral) & fallback_neutral
        neutral_card = neutral_base & (~guard_only) & torch.where(in_jump_startup, air_ok, normal_ok)

    eff_ready = ready & (neutral_card | guard_cancel_card | wakeup_reversal_card | hitstop_cancel_card)

    return dict(
        card_ready=eff_ready,
        neutral_card=neutral_card,
        guard_cancel_card=guard_cancel_card,
        wakeup_reversal_card=wakeup_reversal_card,
        hitstop_cancel_card=hitstop_cancel_card,
        blockstun_be=in_blockstun,
    )


def v14_kl_loss(
    policy_heads,
    anchor_heads,
    actions,
    context_masks: dict[str, torch.Tensor] | None = None,
    *,
    kl_cfg: V14KLConfig | None = None,
    threat: torch.Tensor | None = None,
    active: torch.Tensor | None = None,
    execution_mask: torch.Tensor | None = None,
    execution_kl_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute decoupled forward KL + context-gated reverse KL for V14 `V14Heads`.

    Guarantees:
      1. Unready card frames (`card_ready == False`) contribute STRICTLY ZERO reverse KL
         (and zero reverse-KL gradient) on all 4 card windows and `use_d`.
      2. Forward KL defensive `kl_threat_scale` NEVER multiplies any context reverse-KL term.
      3. Each context reverse-KL term acts directly on its own target logits without cross-head
         slot coupling.
    """
    cfg = kl_cfg or V14KLConfig()
    pol = _as_v14_heads(policy_heads)
    anc = _as_v14_heads(anchor_heads)
    acts = _as_v14_action6(actions)

    # Flatten leading batch/time dimensions cleanly
    N = int(pol.intent.numel() // pol.intent.shape[-1])
    dev = pol.intent.device
    pol_f = M14.V14Heads(*(t.reshape(N, t.shape[-1]) for t in pol))
    anc_f = M14.V14Heads(*(t.reshape(N, t.shape[-1]) for t in anc))
    acts_f = acts.reshape(N, 6)

    if active is None:
        act_m = torch.ones(N, dtype=torch.bool, device=dev)
    else:
        act_m = torch.as_tensor(active, dtype=torch.bool, device=dev).reshape(N)

    if not act_m.any():
        zero = pol_f.intent.sum() * 0.0
        return zero, dict(
            kl_fwd=0.0,
            kl_fwd_intent=0.0,
            kl_fwd_dir=0.0,
            kl_fwd_chord=0.0,
            kl_fwd_use_d=0.0,
            kl_fwd_skill_bc=0.0,
            kl_fwd_hold=0.0,
            kl_rev_total=0.0,
            rev_neutral_card=0.0,
            rev_guard_cancel_card=0.0,
            rev_wakeup_reversal_card=0.0,
            rev_hitstop_cancel_card=0.0,
            rev_use_card_d=0.0,
            rev_blockstun_be=0.0,
            rev_dash_66=0.0,
            rev_dash_44=0.0,
            rev_skill=0.0,
            entropy_intent=0.0,
            entropy_dir=0.0,
            entropy_chord=0.0,
            entropy_use_d=0.0,
            entropy_skill_bc=0.0,
            entropy_hold=0.0,
            ent_vec=torch.zeros(6, device=dev),
        )

    pol_a = M14.V14Heads(*(t[act_m] for t in pol_f))
    anc_a = M14.V14Heads(*(t[act_m] for t in anc_f))
    acts_a = acts_f[act_m]
    intent_a = acts_a[:, 0]
    hold_a = acts_a[:, 5]

    # 1. Base forward KL & entropy via ppo_v14.policy_stats_v14 (ordered: intent, dir, chord, use_d, skill_bc, hold)
    kl_fwd_vec, ent_vec = P14.policy_stats_v14(pol_a, anc_a, intent=intent_a, hold=hold_a)
    fw = torch.ones(kl_fwd_vec.shape[0], dtype=kl_fwd_vec.dtype, device=dev)
    if threat is not None and cfg.kl_threat_scale != 1.0:
        th_a = torch.as_tensor(threat, dtype=torch.bool, device=dev).reshape(N)[act_m]
        fw = torch.where(th_a, fw.new_tensor(float(cfg.kl_threat_scale)), fw)
    if execution_mask is not None and execution_kl_scale != 1.0:
        em_a = torch.as_tensor(execution_mask, dtype=torch.bool, device=dev).reshape(N)[act_m]
        fw = torch.where(em_a, fw * float(execution_kl_scale), fw)

    kl_fwd_w = (kl_fwd_vec * fw.unsqueeze(-1)).mean(0)
    kl_fwd_m = kl_fwd_vec.mean(0)
    ent_m = ent_vec.mean(0)

    fwd_scales = kl_fwd_w.new_tensor([
        cfg.kl_intent_scale,
        cfg.kl_dir_scale,
        cfg.kl_chord_scale,
        cfg.kl_use_d_scale,
        cfg.kl_skill_bc_scale,
        cfg.kl_hold_scale,
    ])
    fwd_total = (kl_fwd_w * fwd_scales).sum()

    # 2. Context-gated reverse KL (strictly decoupled from forward scales and kl_threat_scale)
    ctx = context_masks or {}

    def _ctx(key: str, default: bool = False) -> torch.Tensor:
        if key not in ctx or ctx[key] is None:
            return torch.full((intent_a.shape[0],), default, dtype=torch.bool, device=dev)
        return torch.as_tensor(ctx[key], dtype=torch.bool, device=dev).reshape(N)[act_m]

    if "card_ready" in ctx and ctx["card_ready"] is not None:
        card_ready_a = _ctx("card_ready")
    else:
        card_ready_a = (
            _ctx("neutral_card")
            | _ctx("guard_cancel_card")
            | _ctx("wakeup_reversal_card")
            | _ctx("hitstop_cancel_card")
        )

    m_neutral_card = _ctx("neutral_card") & card_ready_a
    m_guard_card = _ctx("guard_cancel_card") & card_ready_a
    m_wakeup_card = _ctx("wakeup_reversal_card") & card_ready_a
    m_hitstop_card = _ctx("hitstop_cancel_card") & card_ready_a
    m_blockstun_be = _ctx("blockstun_be") & (intent_a == INTENT_DIRECT)

    # Binary marginal reverse KL on P(intent == 5) (UseCard)
    lp_c, lnp_c = _marginal_logs(pol_a.intent.float(), (INTENT_USE_CARD,))
    lq_c, lnq_c = _marginal_logs(anc_a.intent.float(), (INTENT_USE_CARD,))
    rkl_card_intent = _bin_kl_logspace(lq_c, lnq_c, lp_c, lnp_c)

    rev_neutral_card = _keep(m_neutral_card, rkl_card_intent).mean()
    rev_guard_card = _keep(m_guard_card, rkl_card_intent).mean()
    rev_wakeup_card = _keep(m_wakeup_card, rkl_card_intent).mean()
    rev_hitstop_card = _keep(m_hitstop_card, rkl_card_intent).mean()

    # 2-way {Sp, D+Sp} reverse KL strictly on legal ready UseCard frames
    has_win_keys = any(
        k in ctx and ctx[k] is not None
        for k in ("neutral_card", "guard_cancel_card", "wakeup_reversal_card", "hitstop_cancel_card")
    )
    m_any_legal_card = (
        (m_neutral_card | m_guard_card | m_wakeup_card | m_hitstop_card) if has_win_keys else card_ready_a
    )
    m_use_card_legal = m_any_legal_card & (intent_a == INTENT_USE_CARD)
    rev_use_card_d = _keep(m_use_card_legal, _cat_rkl(pol_a.use_d.float(), anc_a.use_d.float())).mean()

    # Blockstun D (Border Escape BE) reverse KL on 12-way chords
    lp_d, lnp_d = _marginal_logs(pol_a.chord.float(), D_CHORD_INDICES_V14)
    lq_d, lnq_d = _marginal_logs(anc_a.chord.float(), D_CHORD_INDICES_V14)
    rev_blockstun_be = _keep(m_blockstun_be, _bin_kl_logspace(lq_d, lnq_d, lp_d, lnp_d)).mean()

    # Air/ground dashes intent=6 (66) and intent=7 (44) protected independently so 44 never collapses
    lp_66, lnp_66 = _marginal_logs(pol_a.intent.float(), (6,))
    lq_66, lnq_66 = _marginal_logs(anc_a.intent.float(), (6,))
    rev_dash_66 = _bin_kl_logspace(lq_66, lnq_66, lp_66, lnp_66).mean()

    lp_44, lnp_44 = _marginal_logs(pol_a.intent.float(), (7,))
    lq_44, lnq_44 = _marginal_logs(anc_a.intent.float(), (7,))
    rev_dash_44 = _bin_kl_logspace(lq_44, lnq_44, lp_44, lnp_44).mean()

    # Skills intent in (1, 2, 3, 4, 8) + B/C trigger
    lp_sk, lnp_sk = _marginal_logs(pol_a.intent.float(), SKILL_INTENTS_V14)
    lq_sk, lnq_sk = _marginal_logs(anc_a.intent.float(), SKILL_INTENTS_V14)
    is_skill = (intent_a == 1) | (intent_a == 2) | (intent_a == 3) | (intent_a == 4) | (intent_a == 8)
    rev_skill = (
        _bin_kl_logspace(lq_sk, lnq_sk, lp_sk, lnp_sk)
        + _keep(is_skill, _cat_rkl(pol_a.skill_bc.float(), anc_a.skill_bc.float()))
    ).mean()

    rev_total = (
        cfg.rev_neutral_card * rev_neutral_card
        + cfg.rev_guard_cancel_card * rev_guard_card
        + cfg.rev_wakeup_reversal_card * rev_wakeup_card
        + cfg.rev_hitstop_cancel_card * rev_hitstop_card
        + cfg.rev_use_card_d * rev_use_card_d
        + cfg.rev_blockstun_be * rev_blockstun_be
        + cfg.rev_dash * (rev_dash_66 + rev_dash_44)
        + cfg.rev_skill * rev_skill
    )

    total_kl = fwd_total + rev_total
    info = dict(
        kl_fwd=float(kl_fwd_m.sum().detach()),
        kl_fwd_intent=float(kl_fwd_m[0].detach()),
        kl_fwd_dir=float(kl_fwd_m[1].detach()),
        kl_fwd_chord=float(kl_fwd_m[2].detach()),
        kl_fwd_use_d=float(kl_fwd_m[3].detach()),
        kl_fwd_skill_bc=float(kl_fwd_m[4].detach()),
        kl_fwd_hold=float(kl_fwd_m[5].detach()),
        kl_rev_total=float(rev_total.detach()),
        rev_neutral_card=float(rev_neutral_card.detach()),
        rev_guard_cancel_card=float(rev_guard_card.detach()),
        rev_wakeup_reversal_card=float(rev_wakeup_card.detach()),
        rev_hitstop_cancel_card=float(rev_hitstop_card.detach()),
        rev_use_card_d=float(rev_use_card_d.detach()),
        rev_blockstun_be=float(rev_blockstun_be.detach()),
        rev_dash_66=float(rev_dash_66.detach()),
        rev_dash_44=float(rev_dash_44.detach()),
        rev_skill=float(rev_skill.detach()),
        entropy_intent=float(ent_m[0].detach()),
        entropy_dir=float(ent_m[1].detach()),
        entropy_chord=float(ent_m[2].detach()),
        entropy_use_d=float(ent_m[3].detach()),
        entropy_skill_bc=float(ent_m[4].detach()),
        entropy_hold=float(ent_m[5].detach()),
        ent_vec=ent_m,
    )
    return total_kl, info


# --------------------------------------------------------------------------- 4. PopArt + Huber Dual Value Loss

class PopArtNormalizer(nn.Module):
    """Standalone scalar PopArt normalizer (alternative to CriticV14's 2-head `ppo_v14.PopArtHead`)."""

    def __init__(self, beta: float = 1e-2, eps: float = 1e-4, min_std: float = 1e-3):
        super().__init__()
        self.beta = float(beta)
        self.eps = float(eps)
        self.min_std = float(min_std)
        self.register_buffer("mu", torch.zeros(1))
        self.register_buffer("nu", torch.ones(1))
        self.register_buffer("sigma", torch.ones(1))
        self.register_buffer("count", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def update(self, targets: torch.Tensor, linear_head: nn.Linear | None = None, head_row: int | None = None):
        y = targets.detach().float().reshape(-1)
        if y.numel() == 0:
            return
        old_mu = self.mu.clone()
        old_sigma = self.sigma.clone()
        step = int(self.count.item()) + 1
        eff_beta = max(self.beta, 1.0 / step)
        if step == 1:
            self.mu.fill_(y.mean())
            self.nu.fill_((y * y).mean())
        else:
            self.mu.mul_(1.0 - eff_beta).add_(eff_beta * y.mean())
            self.nu.mul_(1.0 - eff_beta).add_(eff_beta * (y * y).mean())
        var = (self.nu - self.mu * self.mu).clamp_min(self.min_std * self.min_std)
        self.sigma.copy_(torch.sqrt(var))
        self.count.fill_(step)
        if linear_head is not None:
            ratio = (old_sigma / self.sigma.clamp_min(self.eps)).to(linear_head.weight.dtype)
            shift = ((old_mu - self.mu) / self.sigma.clamp_min(self.eps)).to(linear_head.bias.dtype)
            if head_row is None:
                linear_head.weight.mul_(ratio)
                linear_head.bias.mul_(ratio).add_(shift)
            else:
                linear_head.weight[head_row].mul_(ratio.squeeze())
                linear_head.bias[head_row].mul_(ratio.squeeze()).add_(shift.squeeze())

    def normalize(self, y: torch.Tensor) -> torch.Tensor:
        return (y.float() - self.mu.to(y.device)) / self.sigma.to(y.device).clamp_min(self.eps)

    def denormalize(self, v_norm: torch.Tensor) -> torch.Tensor:
        return v_norm.float() * self.sigma.to(v_norm.device) + self.mu.to(v_norm.device)


def _huber_clipped_vf(
    pred: torch.Tensor,
    target: torch.Tensor,
    old_pred: torch.Tensor | None,
    mask: torch.Tensor,
    *,
    clip_vf: float | None = 0.2,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    if not mask.any():
        return pred.sum() * 0.0
    p = pred[mask].float()
    y = target[mask].float()
    loss_unclipped = F.huber_loss(p, y, reduction="none", delta=float(huber_delta))
    if old_pred is not None and clip_vf is not None and clip_vf > 0.0:
        old_p = old_pred[mask].float().detach()
        p_clipped = old_p + (p - old_p).clamp(-float(clip_vf), float(clip_vf))
        loss_clipped = F.huber_loss(p_clipped, y, reduction="none", delta=float(huber_delta))
        return torch.maximum(loss_unclipped, loss_clipped).mean()
    return loss_unclipped.mean()


def dual_value_loss_v14(
    v_tac_pred: torch.Tensor,
    v_mat_pred: torch.Tensor,
    ret_tac: torch.Tensor,
    ret_mat: torch.Tensor,
    *,
    old_v_tac: torch.Tensor | None = None,
    old_v_mat: torch.Tensor | None = None,
    alive_mask: torch.Tensor | None = None,
    popart_head: P14.PopArtHead | None = None,
    popart_tac=None,
    popart_mat=None,
    predictions_normalized: bool = False,
    clip_vf: float | None = 0.2,
    huber_delta: float = 1.0,
    tac_weight: float = 0.70,
    mat_weight: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """PopArt + Huber / clipped dual value loss (`v_tac_loss + v_mat_loss`).

    Accepts EITHER CriticV14's 2-head `ppo_v14.PopArtHead` (`popart_head=...`) OR separate
    `(popart_tac, popart_mat)` normalizers (or None for raw Huber/clipped VF loss).
    """
    vt = v_tac_pred.reshape(-1).float()
    vm = v_mat_pred.reshape(-1).float()
    rt = ret_tac.reshape(-1).float()
    rm = ret_mat.reshape(-1).float()
    ovt = old_v_tac.reshape(-1).float() if old_v_tac is not None else None
    ovm = old_v_mat.reshape(-1).float() if old_v_mat is not None else None

    m = (
        torch.ones(vt.shape[0], dtype=torch.bool, device=vt.device)
        if alive_mask is None
        else torch.as_tensor(alive_mask, dtype=torch.bool, device=vt.device).reshape(-1)
    )

    if popart_head is not None:
        v_pair = torch.stack((vt, vm), dim=-1)
        r_pair = torch.stack((rt, rm), dim=-1)
        v_norm = v_pair if predictions_normalized else popart_head.normalize(v_pair)
        old_norm = None
        if ovt is not None and ovm is not None:
            old_pair = torch.stack((ovt, ovm), dim=-1)
            old_norm = old_pair if predictions_normalized else popart_head.normalize(old_pair)
        total, loss_tac, loss_mat = P14.popart_vf_loss(
            v_norm,
            r_pair,
            popart_head,
            v_old_norm=old_norm,
            mask=m,
            clip_eps=clip_vf,
            huber_delta=huber_delta,
            w_tac=tac_weight,
            w_mat=mat_weight,
        )
        with torch.no_grad():
            v_eval = popart_head.denormalize(v_pair) if predictions_normalized else v_pair
            if m.any():
                ev_tac = float(1.0 - (rt[m] - v_eval[m, 0]).var(unbiased=False) / rt[m].var(unbiased=False).clamp_min(1e-8))
                ev_mat = float(1.0 - (rm[m] - v_eval[m, 1]).var(unbiased=False) / rm[m].var(unbiased=False).clamp_min(1e-8))
            else:
                ev_tac = ev_mat = 0.0
    else:
        if popart_tac is not None:
            rt_n = popart_tac.normalize(rt)
            vt_n = vt if predictions_normalized else popart_tac.normalize(vt)
            ovt_n = (ovt if predictions_normalized else popart_tac.normalize(ovt)) if ovt is not None else None
        else:
            rt_n, vt_n, ovt_n = rt, vt, ovt

        if popart_mat is not None:
            rm_n = popart_mat.normalize(rm)
            vm_n = vm if predictions_normalized else popart_mat.normalize(vm)
            ovm_n = (ovm if predictions_normalized else popart_mat.normalize(ovm)) if ovm is not None else None
        else:
            rm_n, vm_n, ovm_n = rm, vm, ovm

        loss_tac = _huber_clipped_vf(vt_n, rt_n, ovt_n, m, clip_vf=clip_vf, huber_delta=huber_delta)
        loss_mat = _huber_clipped_vf(vm_n, rm_n, ovm_n, m, clip_vf=clip_vf, huber_delta=huber_delta)
        total = float(tac_weight) * loss_tac + float(mat_weight) * loss_mat

        with torch.no_grad():
            if m.any():
                vt_eval = popart_tac.denormalize(vt[m]) if (popart_tac is not None and predictions_normalized) else vt[m]
                vm_eval = popart_mat.denormalize(vm[m]) if (popart_mat is not None and predictions_normalized) else vm[m]
                ev_tac = float(1.0 - (rt[m] - vt_eval).var(unbiased=False) / rt[m].var(unbiased=False).clamp_min(1e-8))
                ev_mat = float(1.0 - (rm[m] - vm_eval).var(unbiased=False) / rm[m].var(unbiased=False).clamp_min(1e-8))
            else:
                ev_tac = ev_mat = 0.0

    stats = dict(
        vf_loss=float(total.detach()),
        vf_tac_loss=float(loss_tac.detach()),
        vf_mat_loss=float(loss_mat.detach()),
        ev_tac=ev_tac,
        ev_mat=ev_mat,
    )
    return total, loss_tac, loss_mat, stats


# --------------------------------------------------------------------------- 5. Non-Leaky Execution Schedule

@dataclass
class ExecutionPulseSchedule:
    """Anti-leak execution training schedule (replaces leaky permanent shared `combo_execution_v1`).

    Modes:
      - `"none"`: standard uniform anchor KL every update.
      - `"pulse"`: periodically relaxes execution-window KL to `pulse_kl_scale` for `pulse_steps`
        updates, then consolidates at full `1.0` anchor KL for `consolidate_steps` updates so
        neutral footsies never drift.
      - `"head_isolated"`: during execution-pulse updates, isolates gradients to execution head/adapter
        parameters only (freezing shared neutral backbone parameters so zero gradient leaks into neutral).
    """
    mode: str = "none"
    pulse_steps: int = 10
    consolidate_steps: int = 30
    pulse_kl_scale: float = 0.35
    exec_param_prefixes: tuple[str, ...] = ("h_chord.", "h_use_d.", "h_skill_bc.", "h_hold.", "exec_adapter.")

    def __post_init__(self):
        if self.mode == "combo_execution_v1":
            raise ValueError(
                "Permanent shared 'combo_execution_v1' is forbidden in V14 (proven neutral KL leak); "
                "use mode='pulse' or mode='head_isolated'."
            )
        if self.mode not in ("none", "pulse", "head_isolated"):
            raise ValueError(f"Unsupported ExecutionPulseSchedule mode: {self.mode!r}")
        if self.pulse_steps < 1 or self.consolidate_steps < 1:
            raise ValueError("pulse_steps and consolidate_steps must be >= 1")
        if not 0.0 < self.pulse_kl_scale <= 1.0:
            raise ValueError("pulse_kl_scale must be in (0, 1]")

    def is_pulse(self, update_idx: int) -> bool:
        if self.mode == "none":
            return False
        period = self.pulse_steps + self.consolidate_steps
        return (int(update_idx) % period) < self.pulse_steps

    def execution_kl_scale(self, update_idx: int) -> float:
        return self.pulse_kl_scale if self.is_pulse(update_idx) else 1.0

    def isolate_actor_grads(self, actor: nn.Module, update_idx: int) -> list[tuple[nn.Parameter, bool]]:
        saved: list[tuple[nn.Parameter, bool]] = []
        if self.mode != "head_isolated" or not self.is_pulse(update_idx):
            return saved
        for name, param in actor.named_parameters():
            if not name.startswith(self.exec_param_prefixes):
                saved.append((param, param.requires_grad))
                param.requires_grad_(False)
        return saved

    @staticmethod
    def restore_actor_grads(saved: list[tuple[nn.Parameter, bool]]):
        for param, req in saved:
            param.requires_grad_(req)


# --------------------------------------------------------------------------- 6. V14 PPO Training Steps

@dataclass
class PPOV14Config:
    chunk: int = CHUNK_V14
    reward_profile: str = REWARD_PROFILE_V14
    taken_weight: float = TAKEN_WEIGHT_V14
    clip: float = 0.2
    vf_coef: float = 1.0
    vf_clip: float | None = 0.2
    vf_huber_delta: float = 1.0
    entropy_coef: float = 0.0005
    entropy_chord_scale: float = 1.0
    max_grad_norm: float = 0.5
    kl: V14KLConfig = field(default_factory=V14KLConfig)
    pulse: ExecutionPulseSchedule = field(default_factory=ExecutionPulseSchedule)

    def __post_init__(self):
        if self.reward_profile == "minimal_v1" and abs(self.taken_weight - 1.0) > 1e-9:
            raise ValueError("V14 minimal_v1 requires pure zero-sum taken_weight == 1.0")


def ppo_v14_step(
    policy_heads,
    anchor_heads,
    v_tac_pred: torch.Tensor,
    v_mat_pred: torch.Tensor,
    batch: dict[str, Any],
    *,
    cfg: PPOV14Config | None = None,
    actor_params=None,
    critic_params=None,
    optimizer: torch.optim.Optimizer | None = None,
    popart_head: P14.PopArtHead | None = None,
    popart_tac=None,
    popart_mat=None,
    predictions_normalized: bool = False,
    critic_only: bool = False,
    update_idx: int = 0,
    actor_module: nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable V14 PPO loss + optional optimizer step over precomputed `V14Heads` & dual values.

    Required keys in `batch`:
      - `actions`: `[..., 6]` int64 `(intent, dir, chord, use_d, skill_bc, hold)`
      - `old_logp`: `[...]` float32
      - `adv`: `[...]` float32 (normalized combined `0.70 * norm(A_tac) + 0.30 * norm(A_mat)`)
      - `ret_tac`: `[...]` float32
      - `ret_mat`: `[...]` float32
    Optional keys in `batch`:
      - `active`: `[...]` bool (decision frames)
      - `alive`: `[...]` bool (gameplay frames for VF loss)
      - `threat`: `[...]` bool (defensive threat flag for forward KL ONLY)
      - `context_masks`: dict of `[...]` bool masks from `build_v14_kl_context_masks(...)`
      - `old_v_tac`, `old_v_mat`: `[...]` float32 for clipped VF loss
      - `execution_mask`: `[...]` bool for periodic-pulse / head-isolated execution schedule
    """
    cfg = cfg or PPOV14Config()
    acts = _as_v14_action6(batch["actions"])
    N = int(acts.numel() // 6)
    acts_f = acts.reshape(N, 6)
    dev = acts_f.device

    old_logp = batch["old_logp"].reshape(N).float()
    adv = batch["adv"].reshape(N).float()
    ret_tac = batch["ret_tac"].reshape(N).float()
    ret_mat = batch["ret_mat"].reshape(N).float()

    active = batch.get("active")
    act_m = torch.ones(N, dtype=torch.bool, device=dev) if active is None else active.reshape(N).bool()
    alive = batch.get("alive")
    alive_m = torch.ones(N, dtype=torch.bool, device=dev) if alive is None else alive.reshape(N).bool()

    vf_loss, _, _, vf_stats = dual_value_loss_v14(
        v_tac_pred,
        v_mat_pred,
        ret_tac,
        ret_mat,
        old_v_tac=batch.get("old_v_tac"),
        old_v_mat=batch.get("old_v_mat"),
        alive_mask=alive_m,
        popart_head=popart_head,
        popart_tac=popart_tac,
        popart_mat=popart_mat,
        predictions_normalized=predictions_normalized,
        clip_vf=cfg.vf_clip,
        huber_delta=cfg.vf_huber_delta,
    )

    total_loss = cfg.vf_coef * vf_loss
    metrics: dict[str, float] = dict(vf_stats)

    train_policy = (not critic_only) and bool(act_m.any())
    if train_policy:
        pol_h = _as_v14_heads(policy_heads)
        pol_f = M14.V14Heads(*(t.reshape(N, t.shape[-1]) for t in pol_h))
        new_logp = v14_log_prob(pol_f, acts_f)
        log_ratio = new_logp[act_m] - old_logp[act_m]
        ratio = log_ratio.exp()
        a_act = adv[act_m]
        pg_loss = -torch.minimum(
            ratio * a_act, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * a_act
        ).mean()

        exec_scale = cfg.pulse.execution_kl_scale(update_idx)
        kl_loss, kl_info = v14_kl_loss(
            pol_f,
            anchor_heads,
            acts_f,
            batch.get("context_masks"),
            kl_cfg=cfg.kl,
            threat=batch.get("threat"),
            active=act_m,
            execution_mask=batch.get("execution_mask"),
            execution_kl_scale=exec_scale,
        )
        ent_vec = kl_info.pop("ent_vec")
        # Order: (intent, dir, chord, use_d, skill_bc, hold)
        ent_term = (
            ent_vec[0]
            + ent_vec[1]
            + cfg.entropy_chord_scale * ent_vec[2]
            + ent_vec[3]
            + ent_vec[4]
            + ent_vec[5]
        )

        total_loss = total_loss + pg_loss + cfg.kl.kl_coef * kl_loss - cfg.entropy_coef * ent_term
        metrics.update(kl_info)
        metrics["policy_loss"] = float(pg_loss.detach())
        metrics["kl_total"] = float(kl_loss.detach())
        metrics["clip_frac"] = float(((ratio - 1.0).abs() > cfg.clip).float().mean().detach())
        metrics["approx_kl"] = float((log_ratio.expm1() - log_ratio).mean().detach())
        metrics["pulse_active"] = float(cfg.pulse.is_pulse(update_idx))
    else:
        metrics["policy_loss"] = 0.0
        metrics["kl_total"] = 0.0
        metrics["clip_frac"] = 0.0
        metrics["approx_kl"] = 0.0
        metrics["pulse_active"] = 0.0

    metrics["total_loss"] = float(total_loss.detach())

    if optimizer is not None:
        saved_grads = (
            cfg.pulse.isolate_actor_grads(actor_module, update_idx)
            if (actor_module is not None and train_policy)
            else []
        )
        try:
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if actor_params is not None:
                live_actor = [p for p in actor_params if p.requires_grad and p.grad is not None]
                metrics["actor_grad_norm"] = (
                    float(torch.nn.utils.clip_grad_norm_(live_actor, cfg.max_grad_norm, error_if_nonfinite=True))
                    if live_actor
                    else 0.0
                )
            if critic_params is not None:
                live_critic = [p for p in critic_params if p.requires_grad and p.grad is not None]
                metrics["critic_grad_norm"] = (
                    float(torch.nn.utils.clip_grad_norm_(live_critic, cfg.max_grad_norm, error_if_nonfinite=True))
                    if live_critic
                    else 0.0
                )
            optimizer.step()
        finally:
            if saved_grads:
                cfg.pulse.restore_actor_grads(saved_grads)

    return total_loss, metrics


def ppo_v14_adapter_step(
    adapter: P14.PPOAdapterV14,
    anchor_actor: M14.PolicyV14,
    rollout_batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    *,
    cfg: PPOV14Config | None = None,
    update_idx: int = 0,
    update_popart: bool = True,
    critic_only: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """End-to-end V14 SMDP PPO update step over `[B, T]` chunked rollouts with `PPOAdapterV14` + `CriticV14`.

    Expects `rollout_batch` keys (all `[B, T, ...]` batch-first):
      - `actor_seq`:   flat `[B, T, ACTOR_FLAT_DIM]` or actor dict `[B, T, ...]` (strictly fair, zero `'priv'`)
      - `critic_seq`:  flat `[B, T, CRITIC_FLAT_DIM]` or critic dict `[B, T, ...]` (lag=0 CTDE with `'priv'`)
      - `actions`:     `[B, T, 6]` `(intent, dir, chord, use_d, skill_bc, hold)`
      - `old_logp`:    `[B, T]`
      - `rewards`:     `[B, T]` (or precomputed `adv`, `ret_tac`, `ret_mat`)
      - `dt`:          `[B, T]` non-frozen wall-clock frame spans (optional if `adv`/`ret_*` precomputed)
      - `round_done`:  `[B, T]` bool
      - `match_done`:  `[B, T]` bool
      - Optional: `h_fast0`, `h_slow0`, `h_c0`, `anchor_h_fast0`, `anchor_h_slow0`, `boot_tac`, `boot_mat`,
        `active`, `alive`, `threat`, `context_masks`, `execution_mask`, `old_v_norm`
    """
    cfg = cfg or PPOV14Config()
    acts = _as_v14_action6(rollout_batch["actions"])
    B, Tn = acts.shape[:2]
    dev = acts.device

    round_done = rollout_batch.get("round_done")
    match_done = rollout_batch.get("match_done")
    rd = torch.zeros(B, Tn, dtype=torch.bool, device=dev) if round_done is None else round_done.bool()
    md = torch.zeros(B, Tn, dtype=torch.bool, device=dev) if match_done is None else match_done.bool()

    # 1. Compute dual-horizon GAE if not pre-supplied (save v_denorm0 for P1-1 PopArt frame alignment!)
    v_denorm0 = None
    if "adv" in rollout_batch and "ret_tac" in rollout_batch and "ret_mat" in rollout_batch:
        adv = rollout_batch["adv"]
        ret_tac = rollout_batch["ret_tac"]
        ret_mat = rollout_batch["ret_mat"]
        old_v_norm = rollout_batch.get("old_v_norm")
        old_v_denorm = rollout_batch.get("old_v_denorm")
        if old_v_denorm is not None:
            v_denorm0 = old_v_denorm.detach()
        elif old_v_norm is not None:
            with torch.no_grad():
                v_denorm0 = adapter.critic.popart.denormalize(old_v_norm)
    else:
        with torch.no_grad():
            v_denorm0, old_v_norm, _, _ = adapter.forward_critic_chunk(
                rollout_batch["critic_seq"],
                h_c0=rollout_batch.get("h_c0"),
                match_done=md,
                round_done=rd,
                batch_first=True,
            )
            dt = rollout_batch.get("dt", torch.ones(B, Tn, dtype=torch.float32, device=dev))
            boot_tac = rollout_batch.get("boot_tac", torch.zeros(B, dtype=torch.float32, device=dev))
            boot_mat = rollout_batch.get("boot_mat", torch.zeros(B, dtype=torch.float32, device=dev))
            gae = smdp_dual_gae_v14(
                rollout_batch["rewards"],
                v_denorm0[..., 0],
                v_denorm0[..., 1],
                dt,
                rd,
                md,
                boot_tac,
                boot_mat,
                reward_mat=rollout_batch.get("rewards_mat"),
                active_mask=rollout_batch.get("active"),
            )
            adv, ret_tac, ret_mat = gae.adv, gae.ret_tac, gae.ret_mat

    # 2. Output-preserving PopArt stat update BEFORE gradient step (on alive frames), then
    #    re-project v_denorm0 into the NEW (mu, sigma) coordinate frame so clipped VF loss is exact (P1-1)!
    alive_m = rollout_batch.get("alive")
    if update_popart:
        ret_pair = torch.stack((ret_tac.reshape(-1), ret_mat.reshape(-1)), dim=-1)
        adapter.critic.popart.update_stats(ret_pair, mask=alive_m)
        if v_denorm0 is not None:
            with torch.no_grad():
                old_v_norm = adapter.critic.popart.normalize(v_denorm0)
    elif old_v_norm is None and v_denorm0 is not None:
        with torch.no_grad():
            old_v_norm = adapter.critic.popart.normalize(v_denorm0)

    # 3. Differentiable Actor chunk forward + Anchor prior forward (no_grad)
    actor_in = (
        rollout_batch["actor_seq"]
        if isinstance(rollout_batch["actor_seq"], dict)
        else adapter.unpack_actor(torch.as_tensor(rollout_batch["actor_seq"]))
    )
    char_idx_bt = actor_in["ids"][..., 2]

    feat, _, _, _, _ = adapter.forward_actor_chunk(
        actor_in,
        h_fast0=rollout_batch.get("h_fast0"),
        h_slow0=rollout_batch.get("h_slow0"),
        round_done=rd,
        match_done=md,
        batch_first=True,
    )
    pol_heads = adapter.ar_heads(feat, acts[..., 0], acts[..., 1], acts[..., 2], char_idx=char_idx_bt)

    with torch.no_grad():
        x_tb = {k: v.transpose(0, 1).contiguous() for k, v in actor_in.items()}
        r_res = torch.zeros(Tn, B, dtype=torch.bool, device=dev)
        m_res = torch.zeros(Tn, B, dtype=torch.bool, device=dev)
        if Tn > 1:
            r_res[1:] = rd[:, :-1].transpose(0, 1)
            m_res[1:] = md[:, :-1].transpose(0, 1)
        a_feat_tb, _, _, _, _ = anchor_actor.forward_chunk(
            x_tb,
            h_fast0=rollout_batch.get("anchor_h_fast0", rollout_batch.get("h_fast0")),
            h_slow0=rollout_batch.get("anchor_h_slow0", rollout_batch.get("h_slow0")),
            round_resets=r_res,
            match_resets=m_res,
        )
        a_feat = a_feat_tb.transpose(0, 1)
        anc_heads = anchor_actor.ar_heads(a_feat, acts[..., 0], acts[..., 1], acts[..., 2], char_idx=char_idx_bt)

    # 4. Differentiable Independent Lag=0 CTDE Critic chunk forward
    _, v_norm, _, _ = adapter.forward_critic_chunk(
        rollout_batch["critic_seq"],
        h_c0=rollout_batch.get("h_c0"),
        match_done=md,
        round_done=rd,
        batch_first=True,
    )

    step_batch = dict(
        actions=acts,
        old_logp=rollout_batch["old_logp"],
        adv=adv,
        ret_tac=ret_tac,
        ret_mat=ret_mat,
        active=rollout_batch.get("active"),
        alive=alive_m,
        threat=rollout_batch.get("threat"),
        context_masks=rollout_batch.get("context_masks"),
        execution_mask=rollout_batch.get("execution_mask"),
    )
    if old_v_norm is not None:
        step_batch["old_v_tac"] = old_v_norm[..., 0]
        step_batch["old_v_mat"] = old_v_norm[..., 1]

    actor_params, critic_params = adapter.parameter_groups()
    return ppo_v14_step(
        pol_heads,
        anc_heads,
        v_norm[..., 0],
        v_norm[..., 1],
        step_batch,
        cfg=cfg,
        actor_params=actor_params,
        critic_params=critic_params,
        optimizer=optimizer,
        popart_head=adapter.critic.popart,
        predictions_normalized=True,
        critic_only=critic_only,
        update_idx=update_idx,
        actor_module=adapter.actor,
    )
