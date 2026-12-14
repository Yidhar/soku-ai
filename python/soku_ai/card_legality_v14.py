"""Single Source of Truth for V14 card legality across Actor, BC, PPO, and Live paths.

Eliminates divergence between `assemble_v14`, `live_v14`, `v14_action`, and `smdp_ppo_v14`:
  - `usable_now == (neutral_card | guard_cancel_card | wakeup_reversal_card | hitstop_cancel_card)`
    is an exact mathematical identity across NumPy, PyTorch, and plain-Python scalar implementations.
  - Actionable normal attacks (`300..599` with `(frame_flags & 0x20) != 0` and `hitstop == 0`,
    such as Youmu `321`/`305` during cancellable/actionable recovery) are consistently routed into
    `hitstop_cancel_card` so Actor `usable_now` never disagrees with PPO reverse-KL protection.
  - Excludes non-neutral states (`hitstun 50..96`, `grabbed 100..114`, `guard crush 143/145`,
    `air-tech 180/181`, `Border Escape 220..226`, `mid-spell 600..699`) from `neutral_card`.
"""
from __future__ import annotations

import numpy as np
import torch

from . import tables_v14 as T

BLOCKSTUN_LO = 150
BLOCKSTUN_HI = 166
RIGHT_GND_BLOCK_HI = 157
AIR_BLOCK_ACT = 158
WAKEUP_ACTS = (97, 98, 99, 197, 198, 199)
_WAKEUP_SET = frozenset(WAKEUP_ACTS)
HITSTUN_LO = 50
HITSTUN_HI = 96
GRABBED_LO = 100
GRABBED_HI = 114
CRUSH_ACTS = (143, 145)
_CRUSH_SET = frozenset(CRUSH_ACTS)
AIRTECH_ACTS = (180, 181)
_AIRTECH_SET = frozenset(AIRTECH_ACTS)
BE_LO = 220
BE_HI = 226
SPELL_LO = 600
SPELL_HI = 699
ATTACK_LO = 300
ATTACK_HI = 599
PROJ_CANCEL_LO = 400
PROJ_CANCEL_HI = 599
JUMP_START_LO = 6
JUMP_START_HI = 8

_GUARD_ARR = T.CARD_USABLE_IN_GUARD_V14 != 0
_INVUL_ARR = (T.CARD_INVINCIBLE_V14 != 0) | (T.CARD_IS_REVERSAL_V14 != 0)
_AIR_ARR = T.CARD_HAS_AIR_ACT_V14 != 0
_GND_ARR = T.CARD_HAS_GROUND_ACT_V14 != 0
_C12_ROW = int(T.card_row(0, 12))

_GUARD_PY = _GUARD_ARR.tolist()
_INVUL_PY = _INVUL_ARR.tolist()
_AIR_PY = _AIR_ARR.tolist()
_GND_PY = _GND_ARR.tolist()


def card_legality_np(
    act,
    y,
    ff,
    hitstop,
    ext_ok,
    cards,
    cidx,
    affordable,
    mv_active=None,
    *,
    mv_front_only: bool = True,
) -> dict[str, np.ndarray]:
    """Vectorized NumPy card legality over `[N]` or `[N, 5]` card slots.

    Returns mutually disjoint boolean arrays:
      - `guard_cancel_card`
      - `wakeup_reversal_card`
      - `hitstop_cancel_card`
      - `neutral_card`
      - `usable_now` (= OR of the 4 windows above)
    """
    act_a = np.asarray(act, dtype=np.int64)
    y_a = np.zeros(act_a.shape, dtype=np.float64) if y is None else np.asarray(y, dtype=np.float64)
    hs_a = np.zeros(act_a.shape, dtype=np.int64) if hitstop is None else np.asarray(hitstop, dtype=np.int64)
    eok_a = np.zeros(act_a.shape, dtype=bool) if ext_ok is None else np.asarray(ext_ok, dtype=bool)
    ff_a = np.zeros(act_a.shape, dtype=np.int64) if ff is None else np.asarray(ff, dtype=np.int64)

    cid_a = np.asarray(cards, dtype=np.int64)
    cidx_a = np.clip(np.asarray(cidx, dtype=np.int64), 0, T.N_CARD - 1)
    aff_a = np.asarray(affordable, dtype=bool)
    mv_a = np.zeros(act_a.shape, dtype=bool) if mv_active is None else np.asarray(mv_active, dtype=bool)

    if cid_a.ndim == 2 and act_a.ndim == 1:
        act_s = act_a[:, None]
        y_s = y_a[:, None]
        hs_s = hs_a[:, None]
        eok_s = eok_a[:, None]
        ff_s = ff_a[:, None]
        mv_s = mv_a[:, None]
    else:
        act_s, y_s, hs_s, eok_s, ff_s, mv_s = act_a, y_a, hs_a, eok_a, ff_a, mv_a

    in_block = (act_s >= BLOCKSTUN_LO) & (act_s <= BLOCKSTUN_HI)
    in_right_gnd_block = (act_s >= BLOCKSTUN_LO) & (act_s <= RIGHT_GND_BLOCK_HI)
    in_air_block = act_s == AIR_BLOCK_ACT
    in_wu = np.isin(act_s, WAKEUP_ACTS)
    in_hitstun = (act_s >= HITSTUN_LO) & (act_s <= HITSTUN_HI)
    in_grabbed = (act_s >= GRABBED_LO) & (act_s <= GRABBED_HI)
    in_crush = np.isin(act_s, CRUSH_ACTS)
    in_airtech = np.isin(act_s, AIRTECH_ACTS)
    in_be = (act_s >= BE_LO) & (act_s <= BE_HI)
    in_spell = (act_s >= SPELL_LO) & (act_s <= SPELL_HI)
    in_jmp = (act_s >= JUMP_START_LO) & (act_s <= JUMP_START_HI)
    in_atk = (act_s >= ATTACK_LO) & (act_s <= ATTACK_HI)
    in_shot = (act_s >= PROJ_CANCEL_LO) & (act_s <= PROJ_CANCEL_HI)

    fallback_can = (
        ((act_s >= 0) & (act_s < 50))
        | ((act_s >= 200) & (act_s <= 214) & (act_s != 201) & (act_s != 205))
        | (act_s == 218)
    )
    can_act = np.where(eok_s, (ff_s & 0x20) != 0, fallback_can)
    in_hs_atk = eok_s & in_atk & (hs_s > 0)
    in_atk_cancel = in_hs_atk | in_shot | (in_atk & can_act)
    in_non_neutral = (
        in_block | in_wu | in_atk | in_hitstun | in_grabbed | in_crush | in_airtech | in_be | in_spell
    )

    raw_valid = (cid_a >= 0) & (cid_a < T.NO_CARD)
    has_vis = raw_valid & (~mv_s) & (cidx_a > 0)
    if cid_a.ndim == 2 and mv_front_only:
        is_front = np.zeros_like(cid_a, dtype=bool)
        is_front[:, 0] = True
        eligible = (has_vis & aff_a) | (mv_s & raw_valid & is_front)
    else:
        eligible = (has_vis & aff_a) | (mv_s & raw_valid)

    guard_ok = (_GUARD_ARR[cidx_a] & has_vis) | mv_s
    invul_ok = (_INVUL_ARR[cidx_a] & has_vis) | mv_s
    air_ok = (_AIR_ARR[cidx_a] & has_vis) | mv_s
    ground_ok = (_GND_ARR[cidx_a] & has_vis) | mv_s
    guard_only = guard_ok & (~ground_ok) & (~air_ok) & (~mv_s)

    airborne = y_s > 0.0
    normal_ok = np.where(airborne, air_ok, ground_ok)

    guard_block_win = np.where(mv_s, in_block, in_right_gnd_block | (in_air_block & (~airborne) & (cid_a == 12)))
    guard_cancel_card = eligible & guard_block_win & guard_ok
    wakeup_reversal_card = eligible & in_wu & invul_ok & (~guard_only) & ground_ok
    hitstop_cancel_card = eligible & (~in_block) & (~in_wu) & in_atk_cancel & (~guard_only) & normal_ok

    neutral_main = (
        eligible
        & (~in_non_neutral)
        & (can_act | in_jmp)
        & (~guard_only)
        & np.where(in_jmp, air_ok, normal_ok)
    )
    block_rec_normal = eligible & in_block & can_act & (~guard_cancel_card) & (~guard_only) & normal_ok
    neutral_card = neutral_main | block_rec_normal
    usable_now = guard_cancel_card | wakeup_reversal_card | hitstop_cancel_card | neutral_card

    return dict(
        guard_cancel_card=guard_cancel_card,
        wakeup_reversal_card=wakeup_reversal_card,
        hitstop_cancel_card=hitstop_cancel_card,
        neutral_card=neutral_card,
        usable_now=usable_now,
    )


def card_legality_one(
    act: int,
    y: float,
    ff: int,
    hitstop: int,
    ext_ok: bool,
    cid: int,
    ci: int,
    affordable: bool,
    mv_active: bool,
    *,
    is_front_slot: bool = True,
) -> tuple[bool, int]:
    """Pure-Python scalar twin of `card_legality_np` returning `(usable_now, window_code)`.

    `window_code`: 0=illegal, 1=neutral, 2=guard_cancel, 3=wakeup_reversal, 4=hitstop_cancel.
    Zero numpy allocations so LiveV14 stays below the 0.65 ms p50 CPU budget.
    """
    if cid < 0 or cid >= T.NO_CARD:
        return False, 0
    if mv_active:
        if not is_front_slot:
            return False, 0
        guard_ok = invul_ok = air_ok = ground_ok = True
        guard_only = False
    else:
        if ci <= 0 or (not affordable):
            return False, 0
        guard_ok = bool(_GUARD_PY[ci])
        invul_ok = bool(_INVUL_PY[ci])
        air_ok = bool(_AIR_PY[ci])
        ground_ok = bool(_GND_PY[ci])
        guard_only = guard_ok and (not ground_ok) and (not air_ok)

    in_block = BLOCKSTUN_LO <= act <= BLOCKSTUN_HI
    in_wu = act in _WAKEUP_SET
    if ext_ok:
        can_act = (ff & 0x20) != 0
        in_hs_atk = (ATTACK_LO <= act <= ATTACK_HI) and (hitstop > 0)
    else:
        can_act = (act < 50) or (200 <= act <= 214 and act != 201 and act != 205) or (act == 218)
        in_hs_atk = False

    airborne = y > 0.0
    normal_ok = air_ok if airborne else ground_ok

    if in_block:
        if guard_ok and (mv_active or (BLOCKSTUN_LO <= act <= RIGHT_GND_BLOCK_HI) or (act == AIR_BLOCK_ACT and (not airborne) and cid == 12)):
            return True, 2
        if can_act and (not guard_only) and normal_ok:
            return True, 1
        return False, 0
    if in_wu:
        if invul_ok and (not guard_only) and ground_ok:
            return True, 3
        return False, 0
    if ATTACK_LO <= act <= ATTACK_HI:
        if (in_hs_atk or (PROJ_CANCEL_LO <= act <= PROJ_CANCEL_HI) or can_act) and (not guard_only) and normal_ok:
            return True, 4
        return False, 0
    if (
        (HITSTUN_LO <= act <= HITSTUN_HI)
        or (GRABBED_LO <= act <= GRABBED_HI)
        or (act in _CRUSH_SET)
        or (act in _AIRTECH_SET)
        or (BE_LO <= act <= BE_HI)
        or (SPELL_LO <= act <= SPELL_HI)
    ):
        return False, 0
    if JUMP_START_LO <= act <= JUMP_START_HI:
        return (True, 1) if (air_ok and not guard_only) else (False, 0)
    if can_act and (not guard_only) and normal_ok:
        return True, 1
    return False, 0


def card_legality_hand_one(
    act: int,
    y: float,
    ff: int,
    hitstop: int,
    ext_ok: bool,
    cards,
    cidx,
    aff_list: list[bool],
    mv_active: bool,
) -> list[bool]:
    """Pure-Python 5-slot batch helper computing `[usable_0..4]` in ONE call (saves 5x per-slot overhead in LiveV14)."""
    if mv_active:
        c0 = int(cards[0])
        u0 = card_legality_one(act, y, ff, hitstop, ext_ok, c0, 0, True, True, is_front_slot=True)[0] if c0 < T.NO_CARD else False
        return [u0, False, False, False, False]

    in_block = BLOCKSTUN_LO <= act <= BLOCKSTUN_HI
    in_wu = act in _WAKEUP_SET
    if ext_ok:
        can_act = (ff & 0x20) != 0
        in_hs_atk = (ATTACK_LO <= act <= ATTACK_HI) and (hitstop > 0)
    else:
        can_act = (act < 50) or (200 <= act <= 214 and act != 201 and act != 205) or (act == 218)
        in_hs_atk = False

    airborne = y > 0.0
    in_atk = ATTACK_LO <= act <= ATTACK_HI
    in_jmp = JUMP_START_LO <= act <= JUMP_START_HI
    non_neut = (
        in_block or in_wu or in_atk
        or (HITSTUN_LO <= act <= HITSTUN_HI)
        or (GRABBED_LO <= act <= GRABBED_HI)
        or (act in _CRUSH_SET)
        or (act in _AIRTECH_SET)
        or (BE_LO <= act <= BE_HI)
        or (SPELL_LO <= act <= SPELL_HI)
    )
    blk_right = BLOCKSTUN_LO <= act <= RIGHT_GND_BLOCK_HI
    blk_158_gnd = (act == AIR_BLOCK_ACT) and (not airborne)
    atk_cancel_ctx = in_atk and (in_hs_atk or (PROJ_CANCEL_LO <= act <= PROJ_CANCEL_HI) or can_act)
    guard_l = _GUARD_PY
    invul_l = _INVUL_PY
    air_l = _AIR_PY
    gnd_l = _GND_PY
    out = [False, False, False, False, False]
    for k in range(5):
        if not aff_list[k]:
            continue
        ci = cidx[k]
        if ci <= 0:
            continue
        guard_ok = guard_l[ci]
        air_ok = air_l[ci]
        ground_ok = gnd_l[ci]
        guard_only = guard_ok and (not ground_ok) and (not air_ok)
        normal_ok = air_ok if airborne else ground_ok
        if in_block:
            if (guard_ok and (blk_right or (blk_158_gnd and int(cards[k]) == 12))) or (can_act and (not guard_only) and normal_ok):
                out[k] = True
        elif in_wu:
            if invul_l[ci] and (not guard_only) and ground_ok:
                out[k] = True
        elif in_atk:
            if atk_cancel_ctx and (not guard_only) and normal_ok:
                out[k] = True
        elif not non_neut:
            if in_jmp:
                if air_ok and (not guard_only):
                    out[k] = True
            elif can_act and (not guard_only) and normal_ok:
                out[k] = True
    return out


def card_legality_torch(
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
    """PyTorch twin of `card_legality_np` for PPO context-gated reverse KL (`smdp_ppo_v14`)."""
    act = torch.as_tensor(me_action, dtype=torch.long)
    dev = act.device
    hs = torch.as_tensor(me_hitstop, dtype=torch.long, device=dev)
    ready = torch.as_tensor(card_ready, dtype=torch.bool, device=dev)

    in_blockstun = (act >= BLOCKSTUN_LO) & (act <= BLOCKSTUN_HI)
    in_right_gnd_block = (act >= BLOCKSTUN_LO) & (act <= RIGHT_GND_BLOCK_HI)
    in_air_block = act == AIR_BLOCK_ACT
    in_hitstun = (act >= HITSTUN_LO) & (act <= HITSTUN_HI)
    in_wakeup = (
        (act == 97) | (act == 98) | (act == 99)
        | (act == 197) | (act == 198) | (act == 199)
    )
    in_grabbed = (act >= GRABBED_LO) & (act <= GRABBED_HI)
    in_crush = (act == 143) | (act == 145)
    in_airtech = (act == 180) | (act == 181)
    in_be = (act >= BE_LO) & (act <= BE_HI)
    in_spell = (act >= SPELL_LO) & (act <= SPELL_HI)
    in_jump_startup = (act >= JUMP_START_LO) & (act <= JUMP_START_HI)
    in_attack = (act >= ATTACK_LO) & (act <= ATTACK_HI)
    in_shot_cancel = (act >= PROJ_CANCEL_LO) & (act <= PROJ_CANCEL_HI)

    if me_frame_flags is not None:
        can_act = (torch.as_tensor(me_frame_flags, dtype=torch.long, device=dev) & 0x20) != 0
    else:
        in_unact_dash_fallback = (act == 201) | (act == 205) | (act == 215) | (act == 219)
        can_act = (
            ((act >= 0) & (act < 50))
            | ((act >= 200) & (act <= 214) & (~in_unact_dash_fallback))
            | (act == 218)
        )

    if in_combo_cancel is not None:
        hitstop_win = in_attack & (torch.as_tensor(in_combo_cancel, dtype=torch.bool, device=dev) | can_act)
    else:
        hitstop_win = (in_attack & (hs > 0)) | in_shot_cancel | (in_attack & can_act)

    is_c12 = torch.zeros_like(ready)
    if front_card_idx is not None:
        cidx = torch.as_tensor(front_card_idx, dtype=torch.long, device=dev).clamp(0, T.N_CARD - 1)
        cidx_np = cidx.detach().cpu().numpy()
        has_c = cidx > 0
        is_c12 = cidx == _C12_ROW
        t_guard = has_c & torch.as_tensor(_GUARD_ARR[cidx_np], dtype=torch.bool, device=dev)
        t_invul = has_c & torch.as_tensor(_INVUL_ARR[cidx_np], dtype=torch.bool, device=dev)
        t_air = has_c & torch.as_tensor(_AIR_ARR[cidx_np], dtype=torch.bool, device=dev)
        t_ground = has_c & torch.as_tensor(_GND_ARR[cidx_np], dtype=torch.bool, device=dev)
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

    guard_block_win = torch.where(mv_a, in_blockstun, in_right_gnd_block | (is_c12 & in_air_block & (~airborne)))
    guard_cancel_card = ready & guard_block_win & guard_ok
    wakeup_reversal_card = ready & in_wakeup & invul_ok & (~guard_only) & ground_ok
    hitstop_cancel_card = ready & (~in_blockstun) & (~in_wakeup) & hitstop_win & (~guard_only) & normal_ok

    in_non_neutral = (
        in_blockstun | in_wakeup | in_attack | in_hitstun
        | in_grabbed | in_crush | in_airtech | in_be | in_spell
    )
    neutral_main = (
        ready
        & (~in_non_neutral)
        & (can_act | in_jump_startup)
        & (~guard_only)
        & torch.where(in_jump_startup, air_ok, normal_ok)
    )
    block_rec_normal = ready & in_blockstun & can_act & (~guard_cancel_card) & (~guard_only) & normal_ok
    neutral_card = neutral_main | block_rec_normal
    eff_ready = ready & (neutral_card | guard_cancel_card | wakeup_reversal_card | hitstop_cancel_card)

    return dict(
        card_ready=eff_ready,
        neutral_card=neutral_card,
        guard_cancel_card=guard_cancel_card,
        wakeup_reversal_card=wakeup_reversal_card,
        hitstop_cancel_card=hitstop_cancel_card,
    )
