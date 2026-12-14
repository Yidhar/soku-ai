"""V14 unambiguous action space, fair actor-local single-edge interrupts, and BC v14 label builder.

Key V14 contracts:
  - N_INTENT = 9:
      0: Direct    -> dir(9) + 12-way Sp-free chord (CHORDS_V14, bit5 NEVER present) + hold(4) in {1,2,3,4}
      1..4, 8: Skill motions (236, 623, 214, 22, 421) -> skill_bc(2) in {B (0x02), C (0x04)}
      5: UseCard   -> EXCLUSIVE owner of bit5 (0x20): dir(9) + use_d(2) in {Sp (0x20), D+Sp (0x28)} + fixed hold=1
      6 / 7: 66 / 44 dashes (retained & broadened matcher {3,6,9}-0-6 / {1,4,7}-0-4 for ground + air dashes)
  - 60Hz air_combo_lock is DELETED in V14.
  - Interrupt union shared identically across BC / PPO / Eval / Live (`env.py` `Macro.maybe_interrupt`):
      `env.should_interrupt(prev_view, cur_view, side) OR should_interrupt_v14(me_prev, me_cur, ext_prev, ext_cur, K, kn)`
    where `should_interrupt_v14` adds 5 strictly actor-local (self lag=0, zero opponent fields, zero future peek)
    single-edge interrupts:
      1. self_can_act_edge: ((ext_prev.frame_flags & 0x20) == 0) and ((ext_cur.frame_flags & 0x20) != 0)
      2. self_hitstop_end:  in blockstun (150..166) OR attack (300..599), ext_prev.hitstop > K+1 and
                            ext_cur.hitstop <= K+1 (also hitstop > 0 -> 0 when K == 0)
      3. self_wakeup_buffer_edge: final non-looping sequence of actual ground wakeup tech (197, 198, 199) ONLY
                            via `kn.wakeup_final_seq_remaining`, firing at most ONCE per wakeup at rem == K+2
      4. landing_act_10_enter: me_prev.action != 10 and me_cur.action == 10
      5. hitstun_entry_50_96:  not (50 <= me_prev.action <= 96) and (50 <= me_cur.action <= 96)
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .env import DIR, MOTIONS

# ---- Action-space constants -------------------------------------------------------------------------------

N_INTENT = 9
INTENT_DIRECT = 0
DIRECT_INTENT = INTENT_DIRECT
INTENT_236 = 1
INTENT_623 = 2
INTENT_214 = 3
INTENT_22 = 4
INTENT_USE_CARD = 5
USE_CARD_INTENT = INTENT_USE_CARD
INTENT_66 = 6
INTENT_44 = 7
INTENT_421 = 8

SKILL_INTENTS = (INTENT_236, INTENT_623, INTENT_214, INTENT_22, INTENT_421)
DASH_INTENTS = (INTENT_66, INTENT_44)
MOTION_INTENTS = (INTENT_236, INTENT_623, INTENT_214, INTENT_22, INTENT_66, INTENT_44, INTENT_421)

N_DIR = 9
N_HOLD = 4
HOLD_DURATIONS_V14 = (1, 2, 3, 4)

BIT_A = 0x01
BIT_B = 0x02
BIT_C = 0x04
BIT_D = 0x08
BIT_CHG = 0x10
BIT_SP = 0x20

# 12-way Sp-free chord table for intent=0 (Direct). bit5 (0x20) NEVER appears here.
CHORDS_V14 = (
    0x00,  # 0:  NONE
    0x01,  # 1:  A
    0x02,  # 2:  B
    0x04,  # 3:  C
    0x08,  # 4:  D
    0x10,  # 5:  Chg
    0x09,  # 6:  D+A
    0x0A,  # 7:  D+B
    0x0C,  # 8:  D+C
    0x18,  # 9:  D+Chg
    0x05,  # 10: A+C
    0x0D,  # 11: D+A+C
)
CHORD_NAMES = ("NONE", "A", "B", "C", "D", "Chg", "D+A", "D+B", "D+C", "D+Chg", "A+C", "D+A+C")
N_CHORD = len(CHORDS_V14)
assert N_CHORD == 12 and all((c & BIT_SP) == 0 for c in CHORDS_V14)

USE_D_BITS = (BIT_SP, BIT_D | BIT_SP)  # 0 -> Sp (0x20), 1 -> D+Sp (0x28)
N_USE_D = 2

SKILL_BC_BITS = (BIT_B, BIT_C)  # 0 -> B (0x02), 1 -> C (0x04)
N_SKILL_BC = 2

AIR_COMBO_LOCK_ENABLED = False

# Action-state ranges for interrupts and cancellable windows
BLOCKSTUN_LO, BLOCKSTUN_HI = 150, 166
ATTACK_LO, ATTACK_HI = 300, 599
SHOT_LO, SHOT_HI = 400, 499
PROJ_CANCEL_LO, PROJ_CANCEL_HI = 400, 599
JUMP_START_LO, JUMP_START_HI = 6, 8
HITSTUN_LO, HITSTUN_HI = 50, 96
LANDING_ACTION = 10
WAKEUP_BUFFER_ACTIONS = frozenset((197, 198, 199))
KD_WAKEUP_ACTIONS = frozenset((97, 98, 99, 197, 198, 199))
SOFT_KD_ACTIONS = frozenset((97, 98))
HARD_KD_ACTIONS = frozenset((88, 89))
GRABBED_LO, GRABBED_HI = 100, 114
GRABBED_ACTIONS = frozenset(range(100, 115))

# Broadened 66/44 matcher in env.DIR indices:
#   env.DIR = ((0,0), (-1,1), (0,1), (1,1), (-1,0), (1,0), (-1,-1), (0,-1), (1,-1))
#   numpad:     5       1       2      3       4       6       7        8       9
#   {3, 6, 9} -> DIR indices {3, 5, 8} (all have ego_x == +1)
#   {1, 4, 7} -> DIR indices {1, 4, 6} (all have ego_x == -1)
_DASH_66_FIRST_DIRS = frozenset((3, 5, 8))
_DASH_44_FIRST_DIRS = frozenset((1, 4, 6))
_DASH_ACTIONS = {INTENT_66: (200, 202, 206), INTENT_44: (201, 203, 207)}
_SKILL_PATTERNS = {
    INTENT_236: ((2, 3, 5),),
    INTENT_623: ((5, 2, 3), (5, 3, 2, 3), (5, 0, 2, 3)),
    INTENT_214: ((2, 1, 4),),
    INTENT_22: ((2, 0, 2),),
    INTENT_421: ((4, 2, 1),),
}
MACRO_MAX_SPAN = 20
MACRO_MAX_TRIGGER_GAP = 12


# ---- Chord mapping tables ---------------------------------------------------------------------------------

_EXACT_BITS_TO_CHORD = {bits: idx for idx, bits in enumerate(CHORDS_V14)}


def _build_raw5_to_chord():
    lut = [0] * 32
    for b in range(32):
        if b in _EXACT_BITS_TO_CHORD:
            lut[b] = _EXACT_BITS_TO_CHORD[b]
            continue
        has_d = bool(b & BIT_D)
        if b & BIT_CHG:
            lut[b] = 9 if has_d else 5
        elif (b & BIT_A) and (b & BIT_C):
            lut[b] = 11 if has_d else 10
        elif b & BIT_C:
            lut[b] = 8 if has_d else 3
        elif b & BIT_B:
            lut[b] = 7 if has_d else 2
        elif b & BIT_A:
            lut[b] = 6 if has_d else 1
        else:
            lut[b] = 4 if has_d else 0
    return tuple(lut)


_RAW5_TO_CHORD = _build_raw5_to_chord()
_RAW5_TO_CHORD_NP = np.asarray(_RAW5_TO_CHORD, dtype=np.int64)
_CHORDS_V14_NP = np.asarray(CHORDS_V14, dtype=np.int64)
_DIR_TO_IDX = {d: i for i, d in enumerate(DIR)}
_DIR_WORLD_LEFT = tuple(_DIR_TO_IDX[(-x, y)] for x, y in DIR)


def bits_to_chord(bits: int) -> int:
    """Map raw button bitmask (bit5 stripped) to its 12-way V14 chord index in 0..11."""
    return _RAW5_TO_CHORD[int(bits) & 0x1F]


def bits_to_chord_np(bits) -> np.ndarray:
    """Vectorized bits_to_chord over any numpy integer array."""
    return _RAW5_TO_CHORD_NP[np.asarray(bits, dtype=np.int64) & 0x1F]


def chord_to_bits(chord_idx: int) -> int:
    """Return the Sp-free button bitmask for a 12-way V14 chord index."""
    return CHORDS_V14[int(chord_idx)]


def direction_world_v14(ego_dir: int, face: int) -> int:
    """Convert an ego-relative DIR index (0..8) to a screen-space DIR index given fighter facing."""
    d = int(ego_dir)
    return d if int(face) >= 0 else _DIR_WORLD_LEFT[d]


def decode_v14_action(
    intent: int,
    ego_dir: int,
    chord: int,
    use_d: int,
    skill_bc: int,
    hold: int,
    face: int,
) -> tuple[int, int, int, int]:
    """Decode unambiguous V14 head outputs into a Macro.tick 4-tuple (world_dir, buttons, intent, hold_idx).

    Guarantees:
      - intent == 0 (Direct): buttons in CHORDS_V14 (bit5 strictly 0), hold_idx in 0..3.
      - intent == 5 (UseCard): buttons in {0x20 (Sp), 0x28 (D+Sp)}, fixed hold_idx == 0 (1 frame).
      - intent in SKILL_INTENTS: buttons in {0x02 (B), 0x04 (C)}, world_dir == 0, hold_idx == 0.
      - intent in DASH_INTENTS: buttons == 0, world_dir == 0, hold_idx == 0.
    """
    it = int(intent)
    if it == INTENT_DIRECT:
        return (direction_world_v14(ego_dir, face), CHORDS_V14[int(chord)], INTENT_DIRECT, int(hold))
    if it == INTENT_USE_CARD:
        return (direction_world_v14(ego_dir, face), USE_D_BITS[int(use_d) & 1], INTENT_USE_CARD, 0)
    if it in SKILL_INTENTS:
        return (0, SKILL_BC_BITS[int(skill_bc) & 1], it, 0)
    if it in DASH_INTENTS:
        return (0, 0, it, 0)
    raise ValueError(f"invalid V14 intent: {it}")


# ---- Fair actor-local single-edge interrupts --------------------------------------------------------------

class InterruptReasonsV14(NamedTuple):
    can_act_edge: bool
    hitstop_end: bool
    wakeup_buffer_edge: bool
    landing_enter: bool
    hitstun_entry: bool


def wakeup_remaining_frames_one(kn, char: int, action: int, seq: int, pose: int, sub: int, ext_frame=None):
    """Static .pat remaining frames in the FINAL non-looping sequence of actual ground wakeup tech
    (197, 198, 199 ONLY — excludes 97/98/99 and non-final sequences), or None."""
    act = int(action)
    if kn is None or act not in WAKEUP_BUFFER_ACTIONS:
        return None
    if hasattr(kn, "wakeup_final_seq_remaining"):
        rem = kn.wakeup_final_seq_remaining(int(char), act, int(seq), int(pose), int(sub))
        return None if rem is None or rem < 0 else int(rem)
    from .game_knowledge import P_DUR, P_LOOP, P_NSEQ, P_OFF, P_TOTAL
    key = (int(char) << 48) | (act << 32) | (int(seq) << 16) | int(pose)
    r = kn._row_of_key.get(key)
    if r is None or r[P_LOOP] != 0 or int(seq) != int(r[P_NSEQ]) - 1:
        return None
    off, dur, total = int(r[P_OFF]), int(r[P_DUR]), int(r[P_TOTAL])
    t = off + min(max(int(sub), 0), max(dur - 1, 0))
    if ext_frame is not None:
        ef = int(ext_frame)
        if off <= ef < off + dur:
            t = ef
    return max(total - t, 0)


def wakeup_remaining_frames_batch(kn, char, action, seq, pose, sub, ext_frame=None, ext_ok=None) -> np.ndarray:
    """int64 [N]: static .pat remaining frames for FINAL non-looping sequence of actual ground wakeup tech
    (197, 198, 199 ONLY), or -1 if unknown / non-final / not wakeup."""
    act = np.asarray(action, dtype=np.int64)
    N = len(act)
    if kn is None or N == 0:
        return np.full(N, -1, dtype=np.int64)
    if hasattr(kn, "wakeup_final_seq_remaining_batch"):
        return np.asarray(
            kn.wakeup_final_seq_remaining_batch(char, act, seq, pose, sub),
            dtype=np.int64,
        )
    out = np.full(N, -1, dtype=np.int64)
    is_wu = np.isin(act, (197, 198, 199))
    if not is_wu.any():
        return out
    from .game_knowledge import P_DUR, P_LOOP, P_NSEQ, P_OFF, P_TOTAL
    sel = np.flatnonzero(is_wu)
    c = np.asarray(char, dtype=np.int64)[sel]
    a = act[sel]
    sq = np.asarray(seq, dtype=np.int64)[sel]
    ps = np.asarray(pose, dtype=np.int64)[sel]
    sb = np.asarray(sub, dtype=np.int64)[sel]
    key = (c << 48) | (a << 32) | (sq << 16) | ps
    idx = np.minimum(np.searchsorted(kn.keys, key), len(kn.keys) - 1)
    hit = kn.keys[idx] == key
    r = kn.rows[idx]
    loop = r[:, P_LOOP] != 0
    is_final = sq == (r[:, P_NSEQ] - 1)
    ok = hit & (~loop) & is_final
    off = r[:, P_OFF]
    dur = r[:, P_DUR]
    total = r[:, P_TOTAL]
    t = off + np.minimum(np.maximum(sb, 0), np.maximum(dur - 1, 0))
    if ext_frame is not None:
        ef = np.asarray(ext_frame, dtype=np.int64)[sel]
        eok = np.ones(len(sel), dtype=bool) if ext_ok is None else np.asarray(ext_ok, dtype=bool)[sel]
        use_ef = eok & (ef >= off) & (ef < off + dur)
        t = np.where(use_ef, ef, t)
    rem = np.maximum(total - t, 0)
    out[sel[ok]] = rem[ok]
    return out


def interrupt_v14_reasons(me_prev, me_cur, ext_prev, ext_cur, K: int, kn) -> InterruptReasonsV14:
    """Evaluate the 5 strictly actor-local V14 single-edge interrupts individually:
    (self_can_act_edge, self_hitstop_end, self_wakeup_buffer_edge, landing_act_10_enter, hitstun_entry_50_96).
    Zero opponent fields, zero future peek, zero 60Hz air_combo_lock."""
    if me_prev is None or me_cur is None:
        return InterruptReasonsV14(False, False, False, False, False)
    k = max(int(K), 0)
    act_prev = int(me_prev.action)
    act_cur = int(me_cur.action)

    # 1. self_can_act_edge: frame_flags bit5 (0x20) rising edge 0 -> 1
    can_act_edge = False
    if ext_prev is not None and ext_cur is not None:
        can_act_edge = ((int(ext_prev.frame_flags) & 0x20) == 0) and ((int(ext_cur.frame_flags) & 0x20) != 0)

    # 2. self_hitstop_end: in blockstun (150..166) or attack (300..599), hitstop crosses <= K+1 (or >0 -> 0 at K==0)
    hitstop_end = False
    if ext_prev is not None and ext_cur is not None:
        if (BLOCKSTUN_LO <= act_cur <= BLOCKSTUN_HI) or (ATTACK_LO <= act_cur <= ATTACK_HI):
            hs0 = int(ext_prev.hitstop)
            hs1 = int(ext_cur.hitstop)
            if (hs0 > k + 1 and hs1 <= k + 1) or (k == 0 and hs0 > 0 and hs1 == 0):
                hitstop_end = True

    # 3. self_wakeup_buffer_edge: final non-looping seq of ground wakeup tech (197, 198, 199) reaches K+2
    wakeup_edge = False
    if act_cur in WAKEUP_BUFFER_ACTIONS and kn is not None:
        ef_cur = ext_cur.frame if ext_cur is not None else None
        rem_cur = wakeup_remaining_frames_one(kn, me_cur.character, act_cur, me_cur.sequence, me_cur.pose, me_cur.sub, ef_cur)
        if rem_cur is not None:
            target = k + 2
            if act_prev == act_cur and int(me_prev.sequence) == int(me_cur.sequence):
                ef_prev = ext_prev.frame if ext_prev is not None else None
                rem_prev = wakeup_remaining_frames_one(
                    kn, me_prev.character, act_prev, int(me_prev.sequence),
                    int(me_prev.pose), int(me_prev.sub), ef_prev,
                )
            else:
                rem_prev = None
            if rem_prev is None:
                wakeup_edge = (rem_cur == target)
            else:
                wakeup_edge = (rem_prev > target and rem_cur <= target)

    # 4. landing_act_10_enter: actor enters landing recovery action 10
    landing_enter = (act_prev != LANDING_ACTION) and (act_cur == LANDING_ACTION)

    # 5. hitstun_entry_50_96: actor enters hitstun (50..96)
    hitstun_entry = (not (HITSTUN_LO <= act_prev <= HITSTUN_HI)) and (HITSTUN_LO <= act_cur <= HITSTUN_HI)

    return InterruptReasonsV14(can_act_edge, hitstop_end, wakeup_edge, landing_enter, hitstun_entry)


def should_interrupt_v14(me_prev, me_cur, ext_prev, ext_cur, K: int, kn) -> bool:
    """5 strictly actor-local (self lag=0, zero future peek) single-edge V14 interrupts.
    Combined via OR with `env.should_interrupt` across BC / PPO / Eval / Live."""
    r = interrupt_v14_reasons(me_prev, me_cur, ext_prev, ext_cur, K, kn)
    return r[0] or r[1] or r[2] or r[3] or r[4]


def should_interrupt_v14_batch(
    char,
    action,
    seq,
    pose,
    sub,
    frame_flags,
    hitstop,
    ext_frame,
    ext_ok,
    K,
    kn,
) -> np.ndarray:
    """Vectorized twin of should_interrupt_v14 over a contiguous segment of length L.
    Returns bool [L] (index 0 is always False). `K` can be a scalar int or int64 [L]."""
    act = np.asarray(action, dtype=np.int64)
    L = len(act)
    out = np.zeros(L, dtype=bool)
    if L <= 1:
        return out
    k = np.maximum(np.broadcast_to(np.asarray(K, dtype=np.int64), (L,)), 0)
    eok = np.asarray(ext_ok, dtype=bool)
    both_ext = eok[1:] & eok[:-1]

    # 1. self_can_act_edge
    ff = np.asarray(frame_flags, dtype=np.int64)
    can_act = both_ext & ((ff[:-1] & 0x20) == 0) & ((ff[1:] & 0x20) != 0)

    # 2. self_hitstop_end
    hs = np.asarray(hitstop, dtype=np.int64)
    in_hs = ((act[1:] >= BLOCKSTUN_LO) & (act[1:] <= BLOCKSTUN_HI)) | ((act[1:] >= ATTACK_LO) & (act[1:] <= ATTACK_HI))
    k1 = k[1:]
    hs_cross = (hs[:-1] > k1 + 1) & (hs[1:] <= k1 + 1)
    hs_k0 = (k1 == 0) & (hs[:-1] > 0) & (hs[1:] == 0)
    hs_end = both_ext & in_hs & (hs_cross | hs_k0)

    # 3. self_wakeup_buffer_edge (197, 198, 199 final non-looping seq ONLY)
    wu_edge = np.zeros(L - 1, dtype=bool)
    if kn is not None:
        sq = np.asarray(seq, dtype=np.int64)
        rem = wakeup_remaining_frames_batch(kn, char, act, sq, pose, sub, ext_frame, eok)
        target = k1 + 2
        has_cur = rem[1:] >= 0
        same_anim = (act[1:] == act[:-1]) & (sq[1:] == sq[:-1]) & (rem[:-1] >= 0)
        wu_edge = has_cur & np.where(same_anim, (rem[:-1] > target) & (rem[1:] <= target), rem[1:] == target)

    # 4. landing_act_10_enter
    landing_enter = (act[:-1] != LANDING_ACTION) & (act[1:] == LANDING_ACTION)

    # 5. hitstun_entry_50_96
    in_hs50_prev = (act[:-1] >= HITSTUN_LO) & (act[:-1] <= HITSTUN_HI)
    in_hs50_cur = (act[1:] >= HITSTUN_LO) & (act[1:] <= HITSTUN_HI)
    hitstun_entry = (~in_hs50_prev) & in_hs50_cur

    out[1:] = can_act | hs_end | wu_edge | landing_enter | hitstun_entry
    return out


# ---- Broadened V14 intent & BC label extraction -----------------------------------------------------------

def _match_dash_broadened(d0: int, d1: int, d2: int) -> int:
    """Match broadened V14 dash stick patterns: {3,6,9}-0-6 (66) and {1,4,7}-0-4 (44) in env.DIR indices."""
    if d1 != 0:
        return 0
    if d2 == 5 and d0 in _DASH_66_FIRST_DIRS:
        return INTENT_66
    if d2 == 4 and d0 in _DASH_44_FIRST_DIRS:
        return INTENT_44
    return 0


def label_intents_v14(act, kx, ky, face, btns, char: int, ok, *, with_421: bool = True):
    """V14 unambiguous engine-outcome intent labels over a match slice of length T.

    Returns an IntentLabels list of `(intent, payload)` of length T:
      - intent == 0: Direct (`payload = 0`)
      - intent in {1,2,3,4,8}: Skill motion (`payload = 2 (B)` or `4 (C)`)
      - intent == 5: UseCard (`payload = 0x20 (Sp)` or `0x28 (D+Sp)`) on EVERY bit5 rising edge
      - intent in {6,7}: 66 / 44 dash (`payload = 0`), broadened matcher {3,6,9}-0-6 / {1,4,7}-0-4 matching len(seq)
    """
    from .skill_table import skill_intent
    from .wire_cache import IntentLabels

    T = len(act)
    res = IntentLabels([(0, 0)] * T)
    if T <= 1:
        return res

    edges = []  # (frame, ego_dir)
    dash_cand = {}
    seg_lo = 0
    last_end = 0

    def place(intent: int, payload: int, p: int, ms, onset: int) -> bool:
        nonlocal last_end
        lo = max(seg_lo, last_end)
        lead = len(MOTIONS[intent]) if intent in MOTIONS else 1
        t_lab = max(p - lead, lo)
        if t_lab >= onset or res[t_lab][0] != 0:
            return False
        res[t_lab] = (intent, payload)
        res.macro_end[t_lab] = onset
        if ms is not None:
            ms = max(ms, lo)
            if ms < t_lab:
                res.pre_skip[ms] = t_lab
        last_end = onset
        return True

    for i in range(1, T):
        if not ok[i - 1]:
            edges.clear()
            dash_cand.clear()
            seg_lo = i
            continue

        # 1. Exclusive UseCard (intent=5) on every rising edge of bit5 (0x20)
        b_prev = int(btns[i - 1]) & 0xFF
        b_cur = int(btns[i]) & 0xFF
        if (b_cur & BIT_SP) and not (b_prev & BIT_SP):
            if i - 1 >= max(seg_lo, last_end) and res[i - 1][0] == 0:
                res[i - 1] = (INTENT_USE_CARD, (BIT_D | BIT_SP) if (b_cur & BIT_D) else BIT_SP)
                res.macro_end[i - 1] = i
                edges.clear()
                dash_cand.clear()
                last_end = i
                continue

        # 2. Stick direction edges & broadened 66/44 dash matcher
        if face[i] != face[i - 1]:
            edges.clear()
            dash_cand.clear()
        elif kx[i] != kx[i - 1] or ky[i] != ky[i - 1]:
            ego_x = int(kx[i]) * (1 if int(face[i - 1]) >= 0 else -1)
            d_idx = _DIR_TO_IDX.get((ego_x, int(ky[i])), 0)
            edges.append((i, d_idx))
            if len(edges) >= 3:
                d_intent = _match_dash_broadened(edges[-3][1], edges[-2][1], edges[-1][1])
                if d_intent and (i - edges[-3][0] <= MACRO_MAX_SPAN):
                    dash_cand[d_intent] = (edges[-3][0] - 1, i)

        a = int(act[i])
        prev_a = int(act[i - 1])
        if a == prev_a:
            continue

        # 3. Engine-verified skill action onset
        if 500 <= a < 600 and not (500 <= prev_a < 600 and (a - 500) // 20 == (prev_a - 500) // 20):
            intent = skill_intent(char, a, with_421)
            if intent is None:
                continue
            w_lo = max(seg_lo + 1, i - MACRO_MAX_TRIGGER_GAP)
            p = None
            trig = 0
            for t in range(i, w_lo - 1, -1):
                rising = (int(btns[t]) & ~(int(btns[t - 1]))) & (BIT_B | BIT_C)
                if rising:
                    p = t
                    trig = rising if rising in (BIT_B, BIT_C) else (BIT_C if (a - 500) % 5 in (1, 3) else BIT_B)
                    break
            if p is None:
                continue
            if any((int(btns[t]) & ~(int(btns[t - 1]))) & BIT_SP for t in range(p, i + 1)):
                continue
            ms = None
            for pat in _SKILL_PATTERNS[intent]:
                n = len(pat)
                for q in range(len(edges) - 1, n - 2, -1):
                    if edges[q][0] > p:
                        continue
                    if p - edges[q][0] > MACRO_MAX_TRIGGER_GAP:
                        break
                    if (
                        tuple(e[1] for e in edges[q - n + 1 : q + 1]) == pat
                        and edges[q][0] - edges[q - n + 1][0] <= MACRO_MAX_SPAN
                    ):
                        cand = edges[q - n + 1][0] - 1
                        ms = cand if ms is None else max(ms, cand)
                        break
            if place(intent, trig, p, ms, i):
                edges.clear()
                dash_cand.clear()
            continue

        # 4. Broadened 66/44 dash onset (ground + air dashes 200/201/202/203/206/207)
        for d_intent in DASH_INTENTS:
            if d_intent in dash_cand and a in _DASH_ACTIONS[d_intent]:
                start, end = dash_cand[d_intent]
                if i - end <= MACRO_MAX_TRIGGER_GAP and place(d_intent, 0, end, start, i):
                    edges.clear()
                    dash_cand.clear()
                break

    return res


def cancellable_window_mask_batch(
    action,
    frame_flags=None,
    hitstop=None,
    ext_ok=None,
    *,
    char=None,
    card_id=None,
    y=None,
    mv_active=None,
) -> np.ndarray:
    """bool [L]: True on legal cancellable / actionable frames for BC v14 & PPO KL windows:
      - can_act (frame_flags & 0x20 != 0; fallback action < 50, 200..215 excl. 201/205, or 218 without ext)
      - blockstun (150..166: BE D / guard-cancel card; final actionable guard-recovery also allows normal cards)
      - KD/tech wakeup buffer (97, 98, 99, 197, 198, 199)
      - attack hitstop cancel window (300..599 with hitstop > 0)
      - bullet/projectile-skill cancel window (400..599: legal shot/skill-to-card cancels even with hitstop==0)
      - jump-startup cancel window (6..8: legal air-card cancels)

    When `card_id` is supplied (card-aware mode), applies the exact `assemble_v14.usable_now` legality rules:
      - Guard-only cards (`guard_ok & ~ground_ok & ~air_ok`, i.e., `12` Yoi-goshi & `13` Feather Robe) are legal
        ONLY on right-block `150..157` (plus grounded `158` for `12` Yoi-goshi; strictly False on wrong-block
        `159..166`, air-guard `158` for `13`, `in_wu` even though `13` has `invincible=1`, `can_act`, `hs_cancel`,
        `in_shot`, and `in_jmp`).
      - `CARD_HAS_GROUND_ACT_V14` and `CARD_HAS_AIR_ACT_V14` gate ALL 3 card kinds (system, skill, spell).
      - Final actionable guard-recovery frames (`in_block & can_act`) permit both `guard_ctx_ok` and `normal_ok`.
      - Under Mountain Vapor (`mv_active=True`), blind casts are legal on any occupied card in actionable /
        cancel / guard / wakeup contexts without peeking at card identity.
    """
    act = np.asarray(action, dtype=np.int64)
    in_block = (act >= BLOCKSTUN_LO) & (act <= BLOCKSTUN_HI)
    in_right_gnd_block = (act >= BLOCKSTUN_LO) & (act <= 157)
    in_wu = np.isin(act, (97, 98, 99, 197, 198, 199))
    in_atk = (act >= ATTACK_LO) & (act <= ATTACK_HI)
    in_shot = (act >= PROJ_CANCEL_LO) & (act <= PROJ_CANCEL_HI)
    in_jmp = (act >= JUMP_START_LO) & (act <= JUMP_START_HI)
    fallback_act = (act < 50) | ((act >= 200) & (act <= 215) & (act != 201) & (act != 205)) | (act == 218)
    if frame_flags is not None and ext_ok is not None:
        eok = np.asarray(ext_ok, dtype=bool)
        can_act = np.where(eok, (np.asarray(frame_flags, dtype=np.int64) & 0x20) != 0, fallback_act)
    else:
        can_act = fallback_act
    if hitstop is not None and ext_ok is not None:
        eok = np.asarray(ext_ok, dtype=bool)
        hs_cancel = eok & in_atk & (np.asarray(hitstop, dtype=np.int64) > 0)
    else:
        hs_cancel = np.zeros_like(in_block)
    base_win = can_act | in_block | in_wu | hs_cancel | in_shot | in_jmp
    if card_id is None:
        return base_win

    from . import tables_v14 as T

    cid_a = np.broadcast_to(np.asarray(card_id, dtype=np.int64), act.shape)
    ch_a = np.zeros_like(act) if char is None else np.broadcast_to(np.asarray(char, dtype=np.int64), act.shape)
    cidx = T.card_index(ch_a, cid_a)
    has_card = (cid_a >= 0) & (cid_a < T.NO_CARD)
    valid_card = has_card & (cidx > 0)
    guard_ok = T.CARD_USABLE_IN_GUARD_V14[cidx] != 0
    invul_or_rev = (T.CARD_INVINCIBLE_V14[cidx] != 0) | (T.CARD_IS_REVERSAL_V14[cidx] != 0)
    air_ok = T.CARD_HAS_AIR_ACT_V14[cidx] != 0
    ground_ok = T.CARD_HAS_GROUND_ACT_V14[cidx] != 0
    guard_only = guard_ok & (~ground_ok) & (~air_ok)
    wu_ok = invul_or_rev & (~guard_only) & ground_ok
    airborne = np.zeros_like(in_block) if y is None else (np.broadcast_to(np.asarray(y, dtype=np.float64), act.shape) > 0.0)
    normal_ok = np.where(airborne, air_ok, ground_ok)
    guard_ctx_ok = guard_ok & (in_right_gnd_block | ((act == 158) & (~airborne) & (cid_a == 12)))
    ctx_ok = np.where(
        in_block,
        guard_ctx_ok | (can_act & normal_ok),
        np.where(
            in_wu,
            wu_ok,
            np.where(
                can_act | hs_cancel | in_shot,
                normal_ok,
                np.where(in_jmp, air_ok, False),
            ),
        ),
    )
    res = valid_card & ctx_ok
    if mv_active is not None:
        mv_a = np.broadcast_to(np.asarray(mv_active, dtype=bool), act.shape)
        res = np.where(mv_a, has_card & base_win, res)
    return res


def _ego_dir_batch(kx, ky, face) -> np.ndarray:
    ego = np.where(np.asarray(face, dtype=np.int64) < 0, -1, 1)
    ex = np.clip(np.asarray(kx, dtype=np.int64) * ego, -1, 1) + 1
    ey = np.clip(np.asarray(ky, dtype=np.int64), -1, 1) + 1
    lut = np.zeros((3, 3), dtype=np.int64)
    for i, (dx, dy) in enumerate(DIR):
        lut[dx + 1, dy + 1] = i
    return lut[ex, ey]


_DIR_WORLD_LEFT_NP = np.asarray(_DIR_WORLD_LEFT, dtype=np.int64)


class _LabelsDictV14(dict):
    """Dict of pure np.ndarray BC v14 labels carrying a lightweight `k_shifted` guard against double-shifting."""

    __slots__ = ("k_shifted",)

    def __init__(self, *args, k_shifted: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.k_shifted = bool(k_shifted)


def _self_base_interrupts_batch(act: np.ndarray, face: np.ndarray) -> np.ndarray:
    """Actor-local subset of env.should_interrupt (face flip, blockstun enter/switch/exit, recoverable exit)."""
    L = len(act)
    out = np.zeros(L, dtype=bool)
    if L <= 1:
        return out
    t6 = face[1:] != face[:-1]
    blk = (act >= BLOCKSTUN_LO) & (act <= BLOCKSTUN_HI)
    rec = ((act >= 50) & (act <= 114)) | np.isin(act, (143, 145, 180, 181, 197, 198, 199))
    t5 = (blk[1:] & (act[1:] != act[:-1])) | (blk[:-1] & ~blk[1:]) | (rec[:-1] & ~rec[1:])
    out[1:] = t6 | t5
    return out


def shift_labels_v14_for_K(labels: dict[str, np.ndarray], face, K) -> dict[str, np.ndarray]:
    """Consistently shift K=0 execution-time BC v14 labels to decision time for own input delay K (scalar or [L]).

    For decision frame t with input delay K[t], the decided action executes at u = t + K[t]:
      - ALL execution-time labels (`intent`, `chord`, `use_d`, `skill_bc`, `hold`, `sup`, `h_sup`, `cmin`,
        `dir_onset_mask`, `cancellable_window_mask`, `intr`, `intr_v14_self`) shift identically to u = t + K[t].
      - `dir[t]` is projected into decision-time `face[t]` ego coordinates so `decode_v14_action(..., face[t])`
        emits the exact world direction executed at u + 1.
      - Tail frames with t + K[t] >= L are cleanly masked (`sup = h_sup = False`).
      - Raises ValueError if called on an already K-shifted label dict (prevents accidental double-shifting!).
    """
    if getattr(labels, "k_shifted", False):
        raise ValueError("shift_labels_v14_for_K: labels were already shifted for K; pass K=0 execution labels")

    L = len(labels["intent"])
    if L == 0:
        return _LabelsDictV14({k: np.asarray(v).copy() for k, v in labels.items()}, k_shifted=True)

    K_arr = np.clip(np.broadcast_to(np.asarray(K, dtype=np.int64), (L,)), 0, 8)
    t_idx = np.arange(L, dtype=np.int64)
    u_raw = t_idx + K_arr
    in_b = u_raw < L
    u = np.minimum(u_raw, L - 1)

    face_all = np.asarray(face, dtype=np.int64)
    face_t = face_all[:L]

    if "kx" in labels and "ky" in labels and len(labels["kx"]) >= L + 1:
        kx_a = np.asarray(labels["kx"], dtype=np.int64)
        ky_a = np.asarray(labels["ky"], dtype=np.int64)
        tgt_dir = np.where(in_b, _ego_dir_batch(kx_a[u + 1], ky_a[u + 1], face_t), 0)
    else:
        # Fallback if raw kx/ky not attached: flip horizontal dir whenever face[t] != face[u]
        d_u = np.asarray(labels["dir"], dtype=np.int64)[u]
        f_u = face_all[u]
        flipped = (face_t < 0) != (f_u < 0)
        tgt_dir = np.where(in_b, np.where(flipped, _DIR_WORLD_LEFT_NP[d_u], d_u), 0)

    out = _LabelsDictV14(k_shifted=bool(np.any(K_arr != 0)))
    for k, v in labels.items():
        out[k] = v
    out["intent"] = np.where(in_b, labels["intent"][u], 0)
    out["dir"] = tgt_dir
    out["chord"] = np.where(in_b, labels["chord"][u], 0)
    out["use_d"] = np.where(in_b, labels["use_d"][u], 0)
    out["skill_bc"] = np.where(in_b, labels["skill_bc"][u], 0)
    out["hold"] = np.where(in_b, labels["hold"][u], 0)
    out["sup"] = np.asarray(labels["sup"], dtype=bool)[u] & in_b
    out["h_sup"] = np.asarray(labels["h_sup"], dtype=bool)[u] & in_b
    out["cmin"] = np.where(in_b, labels["cmin"][u], 0)
    out["dir_onset_mask"] = np.asarray(labels["dir_onset_mask"], dtype=bool)[u] & in_b
    out["cancellable_window_mask"] = np.asarray(labels["cancellable_window_mask"], dtype=bool)[u] & in_b
    out["intr"] = np.asarray(labels["intr"], dtype=bool)[u] & in_b
    out["intr_v14_self"] = np.asarray(labels["intr_v14_self"], dtype=bool)[u] & in_b
    return out


def build_labels_v14_arrays(
    act,
    seq,
    pose,
    sub,
    kx,
    ky,
    btns,
    face,
    char: int,
    *,
    frame_flags=None,
    hitstop=None,
    ext_frame=None,
    ext_ok=None,
    base_intr=None,
    K=0,
    kn=None,
    ok=None,
) -> dict[str, np.ndarray]:
    """Build unambiguous V14 BC labels directly from segment arrays of length L + 1 (decisions t in [0, L)).

    Always builds execution-time (K=0) labels & interrupts first (consistent with `env.py`'s union of
    `env.should_interrupt` OR `should_interrupt_v14`), and if `K != 0` cleanly shifts BOTH execution labels
    and interrupts via `shift_labels_v14_for_K` so there is ZERO hybrid desync.
    """
    from .train_bc import split_hold_runs_v8

    act_a = np.asarray(act, dtype=np.int64)
    kx_a = np.asarray(kx, dtype=np.int64)
    ky_a = np.asarray(ky, dtype=np.int64)
    btns_a = np.asarray(btns, dtype=np.int64) & 0xFF
    face_a = np.asarray(face, dtype=np.int64)
    L = len(act_a) - 1
    if L <= 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_b = np.zeros(0, dtype=bool)
        return _LabelsDictV14(
            intent=empty_i, dir=empty_i, chord=empty_i, use_d=empty_i, skill_bc=empty_i, hold=empty_i,
            sup=empty_b, h_sup=empty_b, cmin=empty_i, dir_onset_mask=empty_b,
            cancellable_window_mask=empty_b, intr=empty_b, intr_v14_self=empty_b,
            kx=kx_a, ky=ky_a, btns=btns_a, face=face_a,
        )

    ok_list = [True] * L if ok is None else np.asarray(ok, dtype=bool).tolist()[:L]
    lbl = label_intents_v14(
        act_a.tolist(), kx_a.tolist(), ky_a.tolist(), face_a.tolist(), btns_a.tolist(), int(char), ok_list, with_421=True
    )

    if frame_flags is not None and hitstop is not None and ext_ok is not None:
        ff_a = np.asarray(frame_flags, dtype=np.int64)[:L]
        hs_a = np.asarray(hitstop, dtype=np.int64)[:L]
        ef_a = np.zeros(L, dtype=np.int64) if ext_frame is None else np.asarray(ext_frame, dtype=np.int64)[:L]
        eok_a = np.asarray(ext_ok, dtype=bool)[:L]
    else:
        ff_a = np.zeros(L, dtype=np.int64)
        hs_a = np.zeros(L, dtype=np.int64)
        ef_a = np.zeros(L, dtype=np.int64)
        eok_a = np.zeros(L, dtype=bool)

    # Always compute execution-time (K=0) actor-local V14 interrupts first (zero hybrid desync when K>0!)
    intr_self = should_interrupt_v14_batch(
        np.full(L, int(char), dtype=np.int64),
        act_a[:L],
        np.asarray(seq, dtype=np.int64)[:L],
        np.asarray(pose, dtype=np.int64)[:L],
        np.asarray(sub, dtype=np.int64)[:L],
        ff_a,
        hs_a,
        ef_a,
        eok_a,
        0,
        kn,
    )

    if base_intr is None:
        base_a = _self_base_interrupts_batch(act_a[:L], face_a[:L])
    else:
        base_a = np.asarray(base_intr, dtype=bool)[:L]
    intr = base_a | intr_self

    # Strip bit5 from non-UseCard frames before hold chunking so held Sp after a rising edge is clean Direct
    btns_chunk = btns_a.copy()
    for t in range(L):
        if lbl[t][0] != INTENT_USE_CARD:
            btns_chunk[t + 1] &= 0x1F
    sup, h_sup, hold_y, cmin = split_hold_runs_v8(
        kx_a.tolist(), ky_a.tolist(), btns_chunk.tolist(), face_a.tolist(), lbl, 0, L, intr.tolist(),
        HOLD_DURATIONS_V14, base_off=0,
    )

    intent = np.asarray([lbl[t][0] for t in range(L)], dtype=np.int64)
    payload = np.asarray([lbl[t][1] for t in range(L)], dtype=np.int64)

    # Target ego dir: key executing at t -> t+1, relative to facing at t
    tgt_dir = _ego_dir_batch(kx_a[1 : L + 1], ky_a[1 : L + 1], face_a[:L])
    # Previous executed ego dir: key executed at t, relative to facing at t (GUARDRAIL #134: MUST stay face[t]!)
    prev_dir = _ego_dir_batch(kx_a[:L], ky_a[:L], face_a[:L])
    dir_onset_mask = tgt_dir != prev_dir

    # Unambiguous per-head targets
    chord = bits_to_chord_np(btns_a[1 : L + 1])  # bit5 stripped inside bits_to_chord_np
    use_d = ((payload & BIT_D) != 0).astype(np.int64)
    skill_bc = ((payload & BIT_C) != 0).astype(np.int64)  # 0=B (0x02), 1=C (0x04)
    hold = np.where(intent == INTENT_DIRECT, np.asarray(hold_y, dtype=np.int64), 0)

    has_ext_in = (frame_flags is not None and hitstop is not None and ext_ok is not None)
    cancel_mask = cancellable_window_mask_batch(
        act_a[:L],
        ff_a if has_ext_in else None,
        hs_a if has_ext_in else None,
        eok_a if has_ext_in else None,
    )

    out = _LabelsDictV14(
        intent=intent,
        dir=tgt_dir,
        chord=chord,
        use_d=use_d,
        skill_bc=skill_bc,
        hold=hold,
        sup=np.asarray(sup, dtype=bool),
        h_sup=np.asarray(h_sup, dtype=bool),
        cmin=np.asarray(cmin, dtype=np.int64),
        dir_onset_mask=dir_onset_mask,
        cancellable_window_mask=cancel_mask,
        intr=intr,
        intr_v14_self=intr_self,
        kx=kx_a,
        ky=ky_a,
        btns=btns_a,
        face=face_a,
    )
    if np.any(np.asarray(K, dtype=np.int64) != 0):
        return shift_labels_v14_for_K(out, face_a, K)
    return out


def build_labels_v14(
    block,
    f0: int,
    f1: int,
    side: int,
    ss: int,
    se: int,
    *,
    K=0,
    seed: int = 0,
    delay_max: int = 4,
    delay_min: int = 2,
    kn=None,
) -> dict[str, np.ndarray]:
    """Build unambiguous BC v14 labels for playable segment [ss, se) of match [f0, f1) in a blocks_v13.Block.

    Uses the exact same union (`env.should_interrupt` OR `should_interrupt_v14`, ZERO air_combo_lock).
    When `K=0`, returns execution-time labels ready for `shift_labels_v14_for_K(lab, lab['face'], K)`.
    When `K>0` (scalar or [L]), shifts BOTH execution labels and interrupts consistently with ZERO hybrid desync.
    """
    from .game_knowledge import knowledge
    from .wire_cache import prepare_v8_segment

    c, x = block.cache, block.x
    g0, g1 = int(f0) + int(ss), int(f0) + int(se)
    if kn is None:
        kn = knowledge()

    seg = prepare_v8_segment(c, g0, g1, side, delay_max, delay_min, f"{seed}:{f0}:{side}:{ss}")
    u16 = np.asarray(c.p_u16[g0 : g1 + 1, side], dtype=np.int64)
    p8 = np.asarray(c.p_i8[g0 : g1 + 1, side], dtype=np.int64)
    face = p8[:, 0]
    char = int(p8[0, 1])
    kx = p8[:, 2]
    ky = p8[:, 3]
    btns = p8[:, 4] & 0xFF

    ff = np.asarray(x.p_frame_flags[g0:g1, side], dtype=np.int64)
    hs = np.asarray(x.p_hitstop[g0:g1, side], dtype=np.int64)
    ef = np.asarray(x.p_frame[g0:g1, side], dtype=np.int64)
    eok = np.asarray(x.ok[g0:g1], dtype=bool)

    out = build_labels_v14_arrays(
        u16[:, 0], u16[:, 1], u16[:, 2], u16[:, 3],
        kx, ky, btns, face, char,
        frame_flags=ff, hitstop=hs, ext_frame=ef, ext_ok=eok,
        base_intr=np.asarray(seg["intr"], dtype=bool),
        K=K, kn=kn,
    )
    out["g_me"] = np.asarray(seg["g_me"], dtype=np.int64)
    out["g_opp"] = np.asarray(seg["g_opp"], dtype=np.int64)
    out["ready"] = np.asarray(seg["ready"], dtype=bool)
    return out
