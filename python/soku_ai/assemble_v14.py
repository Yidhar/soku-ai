"""V14 input assembly from training blocks (blocks_v13.Block), vectorized over a batch of samples.

Strict Actor vs CTDE Critic separation:
  - `assemble_v14(...)` builds 100% Actor-fair observations (ZERO CTDE leakage!):
      * Self at lag=0, Opponent (fighter, objects, cards, deck count, ext) at delayed `g_opp`.
      * Fixes all 6 V13 broken/mis-scaled columns: true `flight` (0x7D6), unclipped `air (0..3)`,
        `broken_orb / 4800.0`, `graze_timer / 2.0`, split `untech` (`is_untech_sentinel`, `min(untech, 200)/200`),
        `rel` `osp > 1000 -> 0`, plus self guard-crush danger (`my_spirit_lt250_blocking`, `sunshower_crush_danger`).
      * HUD round stakes (`me_wins/2`, `opp_wins/2`, `is_match_point_me`, `is_match_point_opp`, `round_idx/2`).
      * KD-type (`is_soft_kd`, `is_hard_kd`), static .pat `FIGHTER_FFLAG_BITS_V14` (`KB_PER_FIGHTER_V14 = 35`),
        Actor-fair `ExtPlayerV14` (`has_spotlight`, `confusion_timer`, `magic_potion_timer`, `stopwatch_timer`),
        and `tail4_v14` (16 chars incl. Remilia & Yuyuko).
      * Weather & Fairness: masks BOTH `me_cards` AND `op_cards` under Mountain Vapor (w == 11, preserving
        `slot_valid=1` & `card_count`, zeroing `card_idx`, cost, static/dynamic semantics, setting `mv_masked=1`),
        reads `op_cards` from delayed `g_opp`, uses split V14 weather effects & per-weather max counter,
        and preserves Aurora masking on Actor.
      * Structured `card_slots [N, 10, CARD_SLOT_DIM=76]` (`CARD_STATIC_DIM=62` + 14 dynamic cols) and
        `card_global [N, 16]` (my/op gauge, count, HUD `deck_remaining/20`, publicly observed uses/discards).
      * Objects (`E_ENEMY=24`, `E_BACK=32`, `OBJ_DIM=69`): includes `o("frame")` age + `raw7` + `obj_is_melee_ever`
        + 4-dim causal opponent-relative geometry (`opp_dx_ego`, `opp_dy`, `opp_dist`, `opp_near`) natively,
        `persistent_pe` `v14_all` admission (enemy PE + own-setup PB tier 0), `trigger_rules_v14()`,
        PB decorative-particle downweighting, and 5-dim causal own-setup summary in `rel` (`REL_DIM_V14=78`).
      * 48-dim causal `opp_profile` (`opponent_profile_v14`) and fair sparse event gate `slow_evt [N, 1]`.
  - `assemble_critic_v14(...)` builds lag=0 CTDE Critic-only observations:
      * Lag=0 self/opp/rel/weather/cards/objects, UNMASKED Mountain Vapor & UNMASKED Aurora!
      * `c_priv [N, 26]` carrying all CTDE-only `ExtPlayerV14` timers (NEVER present in Actor dict!).
      * `round_boundary [N, 1]` indicator for cross-round BO3 value propagation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import card_legality_v14 as CL14
from . import object_triggers as OT
from . import persistent_pe as PPE
from . import tables_v14 as T
from . import tail4 as T4
from .env import DIR as _ENV_DIR
from .assemble_v13 import (
    K_MAX,
    K_MAX_OLD,
    PEND_DIM,
    PEND_DIM_OLD,
    PEND_SLOT_MASK,
    RADAR_NAMES,
    STAND_BOX_H,
    VERT_CLIP,
    VERT_COLS,
    VERT_HORIZON,
    VERT_SCALE,
    X_MAX,
    _attack_box_bounds,
    _bits,
    _fighter_boxes,
    _gather,
    _lg,
    _per_match,
    _slot_levels,
    dir_index,
    ego_key,
    guard_requirement,
    object_raw,
    opp_height_pred,
    pend_k_col,
    pend_slot_col,
    scale_radar,
    vert_features,
)
from .features_v13 import flags as FL
from .features_v13 import geometry as GEO
from .features_v13 import threat as TH
from .features_v13 import triggers as TRG
from .game_knowledge import KB_PER_FIGHTER_V14, N_ACTIONS, NA, knowledge
from .opponent_profile_v14 import OPP_PROFILE_DIM, profile_match_v14
from .protocol import EXT_OBJ_V2, EXT_V14
from .skill_table import SKILL_SLOT_MOTION
from .weather_table import (
    AURORA,
    CLEAR,
    CLOUDY,
    MOUNTAIN_VAPOR,
    SUN_SHOWER,
    WEATHER_DIM_V14,
    weather_features_v14,
)

SPRINKLE = 9
DIAMOND_DUST = 15

# ---- Canonical V14 dimensions & exports -----------------------------------------------------------------------

STORES_V14_VERSION = "stores_v14.3"
E_ENEMY = 24
E_BACK = 32
EXTRA = 32
EXTRA_K0 = 16
EXTRA_LAG = 25
EXTRA_LAG_HI = 26
LAG_SCALE = 8.0
AURORA_MASK = True
OPP_SKILLS = "all"

_DIR_TO_IDX_V14 = {d: i for i, d in enumerate(_ENV_DIR)}
_EGO_DIR_LUT = np.zeros((3, 3), dtype=np.int64)
for _di, (_dx, _dy) in enumerate(_ENV_DIR):
    _EGO_DIR_LUT[_dx + 1, _dy + 1] = _di


def gru_extra_v14(frame, side: int, ext_ok, K: int, lag: int = 0, prev_face=None, *, out=None, be_feats=None) -> np.ndarray:
    """Build 32-dim GRU extra input [1, 32] (float32) with P0-3 crossup face-flip zeroing & A4.2 BE D-tap state.

    Whenever `prev_face` is provided and non-zero and `frame.players[side].face != prev_face`,
    `extra[0, :15]` (previous executed direction + buttons) is zeroed so a crossup facing flip
    never feeds an inverted forward/back copycat cue into `gru_fast`.
    Shared identically by `predict_v14.py` and `bc_v14.py`.
    """
    buf = np.zeros((1, EXTRA), dtype=np.float32) if out is None else out
    buf.fill(0.0)
    p = frame.players[int(side)]
    cur_face = int(p.face)
    face_flipped = (prev_face is not None) and (int(prev_face) != 0) and (cur_face != int(prev_face))
    if not face_flipped:
        ego = -1 if cur_face < 0 else 1
        ex = int(p.kx) * ego
        ex = -1 if ex < -1 else (1 if ex > 1 else ex)
        ey = -1 if int(p.ky) < -1 else (1 if int(p.ky) > 1 else int(p.ky))
        buf[0, _DIR_TO_IDX_V14.get((ex, ey), 0)] = 1.0
        b_ex = int(p.buttons) & 0x3F
        if b_ex:
            for j in range(6):
                if (b_ex >> j) & 1:
                    buf[0, 9 + j] = 1.0
    buf[0, 15] = 1.0 if float(ext_ok) > 0.5 else 0.0
    kc = 0 if int(K) < 0 else (K_MAX if int(K) > K_MAX else int(K))
    buf[0, EXTRA_K0 + kc] = 1.0
    lag_i = max(int(lag or 0), 0)
    buf[0, EXTRA_LAG] = float(lag_i) / LAG_SCALE
    buf[0, EXTRA_LAG_HI] = 1.0 if lag_i > 4 else 0.0
    if be_feats is not None:
        buf[0, 27] = be_feats[0]
        buf[0, 28] = be_feats[1]
        buf[0, 29] = be_feats[2]
        buf[0, 30] = be_feats[3]
    return buf


BE_INIT_STATE = (0, 15, 15, 0)


def step_be_state_one(state: tuple[int, int, int, int], buttons: int, action: int) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float]]:
    """Causal per-frame Border Escape double-tap D state -> (next_state, (f27, f28, f29, f30))."""
    prev_d, fs_rise, fs_fall, rises_blk = state
    d_now = 1 if (int(buttons) & 0x08) else 0
    d_rise = (d_now == 1) and (prev_d == 0)
    d_fall = (d_now == 0) and (prev_d == 1)
    n_rise = 0 if d_rise else (15 if fs_rise >= 15 else fs_rise + 1)
    n_fall = 0 if d_fall else (15 if fs_fall >= 15 else fs_fall + 1)
    in_blk = 150 <= int(action) <= 166
    if in_blk:
        n_cnt = rises_blk + (1 if d_rise else 0)
        if n_cnt > 2:
            n_cnt = 2
    else:
        n_cnt = 0
    armed = 1.0 if (in_blk and d_now == 0 and n_rise <= 12) else 0.0
    return (d_now, n_rise, n_fall, n_cnt), ((15 - n_rise) / 15.0, (15 - n_fall) / 15.0, armed, n_cnt / 2.0)


def gru_extra_v14_batch(kx, ky, buttons, face, ext_ok, K, lag=0, prev_face=None, act=None) -> np.ndarray:
    """Vectorized float32 [N, 32] twin of `gru_extra_v14` with P0-3 face-flip zeroing & A4.2 BE D-tap state."""
    kx_a = np.asarray(kx, dtype=np.int64)
    N = len(kx_a)
    out = np.zeros((N, EXTRA), dtype=np.float32)
    if N == 0:
        return out
    ky_a = np.asarray(ky, dtype=np.int64)
    btn_a = np.asarray(buttons, dtype=np.int64) & 0x3F
    fc_a = np.asarray(face, dtype=np.int64)
    eok_a = (np.asarray(ext_ok, dtype=np.float32) > 0.5).astype(np.float32)
    k_a = np.clip(np.broadcast_to(np.asarray(K, dtype=np.int64), (N,)), 0, K_MAX)
    lag_a = np.maximum(np.broadcast_to(np.asarray(lag, dtype=np.int64), (N,)), 0)

    if prev_face is not None:
        pf_a = np.asarray(prev_face, dtype=np.int64)
        flipped = (pf_a != 0) & (fc_a != pf_a)
    else:
        flipped = np.zeros(N, dtype=bool)

    keep = ~flipped
    if keep.any():
        rows = np.flatnonzero(keep)
        ego = np.where(fc_a[rows] < 0, -1, 1)
        ex = np.clip(kx_a[rows] * ego, -1, 1) + 1
        ey = np.clip(ky_a[rows], -1, 1) + 1
        d = _EGO_DIR_LUT[ex, ey]
        out[rows, d] = 1.0
        b_k = btn_a[rows]
        for j in range(6):
            out[rows, 9 + j] = ((b_k >> j) & 1).astype(np.float32)

    ar = np.arange(N)
    out[:, 15] = eok_a
    out[ar, EXTRA_K0 + k_a] = 1.0
    out[:, EXTRA_LAG] = lag_a.astype(np.float32) / np.float32(LAG_SCALE)
    out[:, EXTRA_LAG_HI] = (lag_a > 4).astype(np.float32)
    if act is not None:
        act_a = np.asarray(act, dtype=np.int64)
        st = BE_INIT_STATE
        for i in range(N):
            st, bf = step_be_state_one(st, int(btn_a[i]), int(act_a[i]))
            out[i, 27] = bf[0]
            out[i, 28] = bf[1]
            out[i, 29] = bf[2]
            out[i, 30] = bf[3]
    return out


def guard_requirement_hi_unblk_v14(aflags) -> np.ndarray:
    """Overhead / unblockable danger: 2.0 unblockable (b4), 1.0 overhead (b1 & ~b2), else 0.0."""
    a = np.asarray(aflags, dtype=np.int64)
    unblk = ((a >> 4) & 1) != 0
    overhead = (((a >> 1) & 1) != 0) & (((a >> 2) & 1) == 0)
    return np.where(unblk, 2.0, np.where(overhead, 1.0, 0.0))


def guard_requirement_lo_crush_v14(aflags) -> np.ndarray:
    """Low / guard-crush danger: 1.5 guard-crush (b19), 1.0 low-only (b2 & ~b1), else 0.0."""
    a = np.asarray(aflags, dtype=np.int64)
    crush = ((a >> 19) & 1) != 0
    low = (((a >> 2) & 1) != 0) & (((a >> 1) & 1) == 0)
    return np.where(crush, 1.5, np.where(low, 1.0, 0.0))


def scale_radar_v14(radar):
    """Scale 40-float V14 radar `[..., 8 cells x (edge, eta, hi_unblk, lo_crush, count)]`."""
    r = np.asarray(radar, np.float64).copy()
    r[..., 0::5] = 1.0 - np.clip(r[..., 0::5] / TH.EDGE_EMPTY, 0.0, 1.0)
    r[..., 1::5] = 1.0 - np.clip(r[..., 1::5] / 60.0, 0.0, 1.0)
    r[..., 4::5] = np.minimum(r[..., 4::5] / 4.0, 1.0)
    return r


def _pt_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 0.0:
        return float(np.hypot(px - ax, py - ay))
    t = ((px - ax) * dx + (py - ay) * dy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)))


def pt_to_quad_dist_one(px: float, py: float, l0: float, t0: float, p1x: float, p1y: float, p2x: float, p2y: float) -> float:
    """Exact 2D distance from point `(px, py)` to parallelogram `(l0, t0) + u*p1 + v*p2, (u,v) in [0,1]^2`."""
    det = p1x * p2y - p1y * p2x
    if abs(det) > 1e-9:
        qx, qy = px - l0, py - t0
        u = (qx * p2y - qy * p2x) / det
        v = (p1x * qy - p1y * qx) / det
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            return 0.0
    ax, ay = l0, t0
    bx, by = l0 + p1x, t0 + p1y
    cx, cy = l0 + p2x, t0 + p2y
    dx, dy = bx + p2x, by + p2y
    d0 = _pt_seg_dist(px, py, ax, ay, bx, by)
    d1 = _pt_seg_dist(px, py, ax, ay, cx, cy)
    d2 = _pt_seg_dist(px, py, bx, by, dx, dy)
    d3 = _pt_seg_dist(px, py, cx, cy, dx, dy)
    m = d0 if d0 < d1 else d1
    if d2 < m:
        m = d2
    if d3 < m:
        m = d3
    return m


def oriented_edge_batch(x, orow, samp, me4, raw, geo) -> np.ndarray:
    """float64 [E]: exact min point-to-box/quad distance to body point `(me_x, -(me_y + BODY_DY))`.
    Equals `geo[:, 5]` when `has_rot == 0`; computes exact rotated-quad distance on rotated attack boxes."""
    out = np.where(geo[:, 0] > 0.0, geo[:, 5], 0.0)
    rot_idx = np.flatnonzero((raw[:, 4] != 0) & (raw[:, 6] != 0) & (raw[:, 7] > 0))
    if not len(rot_idx):
        return out
    boxes = x.box
    nb_arr = x.o_box_n
    bs_arr = x.o_box_start
    arot_arr = x.o_attack_rot
    hypot = np.hypot
    body_dy = float(GEO.BODY_DY)
    for e_i in rot_idx.tolist():
        r_i = int(orow[e_i])
        nh, na, nr = int(nb_arr[r_i, 0]), int(nb_arr[r_i, 1]), int(nb_arr[r_i, 2])
        bs = int(bs_arr[r_i])
        arot = int(arot_arr[r_i])
        s_i = int(samp[e_i])
        px = float(me4[s_i, 0])
        py = -(float(me4[s_i, 1]) + body_dy)
        best = 1e30
        k_r = 0
        nc = min(na, 5)
        for bi in range(nc):
            l0, t0, r0, b0 = boxes[bs + nh + bi]
            if ((arot >> bi) & 1) and k_r < nr:
                p1x, p1y, p2x, p2y = boxes[bs + nh + na + k_r]
                k_r += 1
                d = pt_to_quad_dist_one(px, py, float(l0), float(t0), float(p1x), float(p1y), float(p2x), float(p2y))
            else:
                xl, xr = (float(l0), float(r0)) if l0 <= r0 else (float(r0), float(l0))
                yt, yb = (float(t0), float(b0)) if t0 <= b0 else (float(b0), float(t0))
                ex = xl - px if xl > px else (px - xr if px > xr else 0.0)
                ey = yt - py if yt > py else (py - yb if py > yb else 0.0)
                d = float(hypot(ex, ey))
            if d < best:
                best = d
        out[e_i] = best if best < 1e29 else 0.0
    return out


def hurt_extent(hb, n, y):
    """P0-6 normalized world-up hurt extent of fighters: (top, bottom, center, has) from screen-space boxes
    hb [N, 5, 4] (l, t, r, b; world y = -screen y), sorting min/max(t, b) so rotated hurt boxes never invert!"""
    hb = np.asarray(hb, np.float64)
    t_scr = np.minimum(hb[:, :, 1], hb[:, :, 3])
    b_scr = np.maximum(hb[:, :, 1], hb[:, :, 3])
    n = np.minimum(np.asarray(n, np.int64), 5)
    on = np.arange(5)[None, :] < n[:, None]
    has = n > 0
    top = np.where(has, np.where(on, -t_scr, -np.inf).max(1), y + STAND_BOX_H)
    bot = np.where(has, np.where(on, -b_scr, np.inf).min(1), y)
    return top, bot, (top + bot) / 2.0, has


def enemy_object_contact(block, g, side):
    """P0-6 hurt-normalized enemy-object contact detector (mirrors assemble_v13.enemy_object_contact)."""
    x = block.x
    g = np.asarray(g, np.int64)
    N = len(g)
    ok = np.asarray(x.ok[g], bool)
    samp, rows = _gather(block, g, np.full(N, 1 - side), ok)
    out = np.zeros(N, bool)
    if not len(rows):
        return out
    hb = np.asarray(x.p_hurt[g, side], np.float64)
    hl = np.minimum(hb[:, :, 0], hb[:, :, 2])
    hr = np.maximum(hb[:, :, 0], hb[:, :, 2])
    ht = np.minimum(hb[:, :, 1], hb[:, :, 3])
    hbm = np.maximum(hb[:, :, 1], hb[:, :, 3])
    hn = np.minimum(np.asarray(x.p_n_hurt[g, side], np.int64), 5)
    act = np.asarray(x.o_active[rows]) != 0
    Hl, Hr, Ht, Hb = hl[samp], hr[samp], ht[samp], hbm[samp]
    hon = np.arange(5)[None, :] < hn[samp][:, None]
    geo = np.zeros(len(rows), bool)
    for on, l, t, r, b in _attack_box_bounds(x, rows):
        gx = np.maximum(Hl - r[:, None], l[:, None] - Hr)
        gy = np.maximum(Ht - b[:, None], t[:, None] - Hb)
        geo |= on & ((gx <= 0) & (gy <= 0) & hon).any(1)
    out[samp[geo & act]] = True
    v2 = (np.asarray(x.flags[g], np.int64) & EXT_OBJ_V2) != 0
    ct = np.asarray(x.o_collision_type[rows], np.int64)
    cl = np.asarray(x.o_collision_limit[rows], np.int64)
    oid = np.asarray(x.o_id[rows], np.int64)
    o = np.lexsort((samp, oid))
    s_, i_, c_, l_ = samp[o], oid[o], ct[o], cl[o]
    same = np.r_[False, (i_[1:] == i_[:-1]) & (s_[1:] == s_[:-1] + 1)]
    pc, pl = np.r_[0, c_[:-1]], np.r_[0, l_[:-1]]
    ev = np.isin(c_, (1, 2, 6)) & (~same | (pc != c_) | (l_ < pl)) & v2[s_]
    out[s_[ev]] = True
    return out

# Fighter numeric cols (NO keyhold0..7 copycat cue!)
FIGHTER_BASE_COLS_V14 = (
    "x", "y", "vx_ego", "vy", "hp", "spirit", "max_spirit", "regen_delay",
    "broken_orb", "is_untech_sentinel", "untech_norm", "limit", "air", "flight",
    "graze_timer", "graze_frame", "dash_count", "hits", "damage",
)
FIGHTER_EXT_COLS_V14 = (
    "ext_ok", "frame", "hitstop", "n_attack", "n_hurt", "time_stop", "card_count", "card_gauge",
    "combo_rate", "combo_limit", "speed_power", "attack_power", "defense_power", "sor_timer",
    "heal_timer", "grimoires", "fans", "dolls", "rod", "dragon_star", "drops", "drop_timer",
)
FIGHTER_V14_FAIR_COLS = (
    "is_soft_kd", "is_hard_kd", "is_grabbed",
    "has_spotlight", "confusion_timer", "magic_potion_timer", "stopwatch_timer",
    "charged_attack", "red_hp", "flight_speed", "flight_angle",
    "tail4_0", "tail4_1", "tail4_2", "tail4_3",
)
FIGHTER_COLS_V14 = (
    FIGHTER_BASE_COLS_V14
    + FIGHTER_EXT_COLS_V14
    + tuple(f"correction{i}" for i in range(8))
    + tuple(f"skill_lv{i}" for i in range(16))
    + tuple(f"skill_on{i}" for i in range(16))
    + tuple(f"slot_lv{i}" for i in range(5))
    + tuple(f"af_{c}" for c in FL.FLAG_COLS)
    + ("hurt_w", "hurt_h", "hurt_top")
    + FIGHTER_V14_FAIR_COLS
)
FIGHTER_DIM_V14 = len(FIGHTER_COLS_V14)  # 116

SELF_DIM = FIGHTER_DIM_V14 + NA + KB_PER_FIGHTER_V14
OPP_DIM = FIGHTER_DIM_V14 + NA + KB_PER_FIGHTER_V14 + 1        # (+ opp_known; 48d opp_profile has own stem)

# Relative cols
REL_BASE_COLS_V14 = (
    "dx", "dy", "adx", "dist", "rvx", "rvy", "me_facing_opp", "opp_facing_me",
    "me_wall", "opp_wall", "me_back_room", "opp_known",
    "opp_spirit_lt200", "opp_spirit_lt250_blocking", "me_combo_hits", "opp_combo_hits",
    "my_spirit_lt250_blocking", "sunshower_crush_danger",
    "me_wins", "opp_wins", "is_match_point_me", "is_match_point_opp", "round_idx",
)
OWN_SETUP_SUMMARY_COLS = (
    "own_setup_count",
    "own_setup_near_opp_count",
    "nearest_own_setup_opp_dx",
    "nearest_own_setup_opp_dy",
    "nearest_own_setup_opp_near",
)
REL_COLS_V14 = (
    REL_BASE_COLS_V14
    + tuple(f"box_{c}" for c in GEO.FIGHTER_BOX_COLS)
    + TH.RADAR_COLS_V14
    + VERT_COLS
    + OWN_SETUP_SUMMARY_COLS
)
REL_DIM_V14 = len(REL_COLS_V14)  # 23 + 8 + 40 + 10 + 5 = 86
assert REL_DIM_V14 == 86

# Structured Card Slots
CARD_STATIC_DIM = T.CARD_STATIC_DIM  # 62 (lossless from tables_v14: 40 base + 21 sys one-hot + 1 is_counter_spell)
assert CARD_STATIC_DIM == 62
CARD_DYN_COLS = (
    "slot_valid",
    "cost",
    "affordable",
    "is_same_var_upgrade",
    "is_var_replace",
    "cur_slot_lv",
    "at_lv4_cap",
    "motion_236",
    "motion_623",
    "motion_214",
    "motion_22",
    "motion_421",
    "mv_masked",
    "usable_now",
)
CARD_DYN_DIM = len(CARD_DYN_COLS)  # 14
CARD_SLOT_DIM = CARD_STATIC_DIM + CARD_DYN_DIM  # 76 (62 static + 14 dynamic)
assert CARD_SLOT_DIM == 76
CARD_GLOBAL_DIM = 16
CARD_GLOBAL_COLS = (
    "my_gauge", "my_card_count", "my_gauge_rem", "my_hand_full",
    "op_gauge", "op_card_count", "op_gauge_rem", "op_hand_full",
    "my_deck_rem", "op_deck_rem",
    "my_used_total", "op_used_total",
    "op_pub_escape_guard_used", "op_pub_skill_spell_used",
    "my_pub_escape_guard_used", "my_pub_high_spell_used",
)
assert len(CARD_GLOBAL_COLS) == CARD_GLOBAL_DIM

# Object cols (native obj_age + raw7 + obj_is_melee_ever + 4-dim causal opp-relative geometry -> 69)
RAW_OBJ_COLS = ("raw_dx_rel", "raw_dy_rel", "raw_dist", "raw_closing", "raw_eta")
ROT_AXIS_COLS = ("rot_axis_x", "rot_axis_y")
OPP_OBJ_COLS = ("opp_dx_ego", "opp_dy", "opp_dist", "opp_near")
OBJ_COLS_V14 = (
    (
        "enemy", "active", "has_rot", "n_attack", "n_hurt", "hp", "hitstop",
        "graze_counter", "projectile_hits", "live", "edge_inside", "obj_age",
    )
    + tuple(f"geo_{c}" for c in GEO.GEO_COLS)
    + tuple(f"ct_{c}" for c in TH.CONTACT_COLS)
    + tuple(f"af_{c}" for c in FL.FLAG_COLS)
    + (
        "kn_resolved", "kn_until_attack", "kn_attack_ahead", "kn_waiting",
        "act_p_hit", "act_dormant", "act_eta", "trig_armed", "trig_eta",
    )
    + tuple(f"trig_{k}" for k in TRG.KIND_NAMES)
    + RAW_OBJ_COLS
    + ROT_AXIS_COLS
    + ("obj_is_melee_ever",)
    + OPP_OBJ_COLS
    + ("oriented_edge",)
)
OBJ_DIM = len(OBJ_COLS_V14)  # 70
assert OBJ_DIM == 70

# CTDE Critic-only privileged vector (13 per fighter x 2 fighters = 26; ZERO Actor access!)
C_PRIV_PER_FIGHTER_COLS = (
    "melee_invul_timer",
    "grab_invul_timer",
    "projectile_invul_timer",
    "superarmor_damage_taken",
    "skill_cancel_count",
    "skill_cancel_used_0",
    "skill_cancel_used_1",
    "skill_cancel_used_2",
    "skill_cancel_used_3",
    "skill_cancel_used_4",
    "river_mist_counter",
    "river_mist_speed",
    "spell_stop_counter",
)
C_PRIV_COLS = tuple(f"me_{c}" for c in C_PRIV_PER_FIGHTER_COLS) + tuple(f"op_{c}" for c in C_PRIV_PER_FIGHTER_COLS)
C_PRIV_DIM = len(C_PRIV_COLS)  # 26

WEATHER_DIM = WEATHER_DIM_V14  # 47

GROUP_DIMS = dict(
    self=SELF_DIM,
    opp=OPP_DIM,
    rel=REL_DIM_V14,
    card_slots=CARD_SLOT_DIM,
    card_global=CARD_GLOBAL_DIM,
    pend=PEND_DIM,
    weather=WEATHER_DIM_V14,
    opp_profile=OPP_PROFILE_DIM,
    obj=OBJ_DIM,
)

CRITIC_GROUP_DIMS = dict(
    self=SELF_DIM,
    opp=OPP_DIM,
    rel=REL_DIM_V14,
    card_slots=CARD_SLOT_DIM,
    card_global=CARD_GLOBAL_DIM,
    weather=WEATHER_DIM_V14,
    opp_profile=OPP_PROFILE_DIM,
    c_priv=C_PRIV_DIM,
    priv=C_PRIV_DIM,
    obj=OBJ_DIM,
)


# ---- Static skill-slot motion lookup (20 chars x 5 slots -> 5-dim one-hot) ------------------------------------

_MOTION_IDX = {"236": 0, "623": 1, "214": 2, "22": 3, "421": 4}
SKILL_SLOT_MOTION_OH = np.zeros((20, 5, 5), dtype=np.float32)
SKILL_SLOT_MOTION_IDX = np.full((20, 5), -1, dtype=np.int64)
for _c, _slots in SKILL_SLOT_MOTION.items():
    for _sl, _mname in _slots.items():
        if 0 <= _c < 20 and 0 <= _sl < 5 and _mname in _MOTION_IDX:
            _mi = _MOTION_IDX[_mname]
            SKILL_SLOT_MOTION_IDX[_c, _sl] = _mi
            SKILL_SLOT_MOTION_OH[_c, _sl, _mi] = 1.0


# ---- Publicly observed card departure tracker (100% causal HUD, BO3-persistent) -------------------------------

def public_card_usage_sequence(match_state, weather, chars, cards) -> np.ndarray:
    """Compute causal float32 [F, 2, 4] publicly observed card departure counts from visible HUD hands.

    Per player s in (0, 1):
      [0]: total observed hand departures (fallback when EXT_V14.hand_card_used is unavailable)
      [1]: observed escape / guard-cancel card departures (usable_in_guard | invincible | cid in {0, 12, 13})
      [2]: observed skill (100..199) or spell (>=200) card departures
      [3]: observed high-cost spell (cid >= 200 and base cost >= 3) departures

    Strictly causal, gated on `match_state == 2` and `weather != MOUNTAIN_VAPOR` on consecutive frames
    (never reads undrawn deck!), persistent across rounds in a BO3 match.
    """
    ms = np.asarray(match_state, dtype=np.int64)
    wx = np.asarray(weather, dtype=np.int64)
    ch = np.asarray(chars, dtype=np.int64)     # [F, 2]
    cd = np.asarray(cards, dtype=np.int64)     # [F, 2, 5]
    F = len(ms)
    out = np.zeros((F, 2, 4), dtype=np.float32)
    if F == 0:
        return out

    ms_l = ms.tolist()
    wx_l = wx.tolist()
    ch_l = ch.tolist()
    cd_l = cd.tolist()

    guard_arr = T.CARD_USABLE_IN_GUARD_V14
    invul_arr = T.CARD_INVINCIBLE_V14
    cost_arr = T.CARD_COST_V14

    prev_vis = [False, False]
    prev_hand = [None, None]
    totals = [[0, 0, 0, 0], [0, 0, 0, 0]]

    for t in range(F):
        vis = (ms_l[t] == 2) and (wx_l[t] != MOUNTAIN_VAPOR)
        for s in (0, 1):
            cur = [c for c in cd_l[t][s] if 0 <= c < T.NO_CARD]
            if vis and prev_vis[s]:
                # Count cards present in prev_hand[s] that disappeared in cur (multiset difference)
                rem = list(cur)
                for cid in prev_hand[s]:
                    try:
                        rem.remove(cid)
                    except ValueError:
                        totals[s][0] += 1
                        row = T.card_row(ch_l[t][s], cid)
                        if cid in (0, 12, 13) or (row > 0 and (guard_arr[row] or invul_arr[row])):
                            totals[s][1] += 1
                        if cid >= 100:
                            totals[s][2] += 1
                        if cid >= 200 and row > 0 and cost_arr[row] >= 3:
                            totals[s][3] += 1
            prev_vis[s] = vis
            prev_hand[s] = cur if vis else None
            out[t, s, 0] = totals[s][0]
            out[t, s, 1] = totals[s][1]
            out[t, s, 2] = totals[s][2]
            out[t, s, 3] = totals[s][3]
    return out


def public_card_usage_match(block, f0: int, f1: int) -> np.ndarray:
    c = block.cache
    meta = np.asarray(c.frame_meta[f0:f1], dtype=np.int64)
    return public_card_usage_sequence(meta[:, 5], meta[:, 0], c.p_i8[f0:f1, :, 1], c.p_cards[f0:f1])


# ---- Event gate `slow_evt` (fair actor-visible sparse event flag driving h_slow) ------------------------------

_KD_TECH_TUPLE = (97, 98, 99) + tuple(range(100, 115)) + (180, 181, 197, 198, 199)
_KD_TECH_SET = frozenset(_KD_TECH_TUPLE)


def slow_evt_one(
    me_act: int,
    me_hits: int,
    prev_me_act: int,
    prev_me_hits: int,
    op_act: int,
    op_hits: int,
    prev_op_act: int,
    prev_op_hits: int,
    op_known: bool,
    prev_op_known: bool,
    round_changed: bool,
) -> bool:
    """Actor-fair sparse event flag (~1-3 Hz) driving branchless h_slow(64) updates.
    Fires on: KD/tech onset, blockstun exit, combo end, got hit / guard crushed, spell activation, round boundary."""
    if round_changed:
        return True
    if prev_me_act >= 0:
        if me_act in _KD_TECH_SET and prev_me_act not in _KD_TECH_SET:
            return True
        if 150 <= prev_me_act <= 166 and not (150 <= me_act <= 166):
            return True
        if prev_me_hits > 0 and me_hits == 0:
            return True
        if (50 <= me_act <= 96 and not (50 <= prev_me_act <= 96)) or (
            me_act in (143, 145) and prev_me_act not in (143, 145)
        ):
            return True
        if 600 <= me_act < 700 and not (600 <= prev_me_act < 700):
            return True
    if op_known and prev_op_known and prev_op_act >= 0:
        if op_act in _KD_TECH_SET and prev_op_act not in _KD_TECH_SET:
            return True
        if 150 <= prev_op_act <= 166 and not (150 <= op_act <= 166):
            return True
        if prev_op_hits > 0 and op_hits == 0:
            return True
        if op_act in (143, 145) and prev_op_act not in (143, 145):
            return True
        if 600 <= op_act < 700 and not (600 <= prev_op_act < 700):
            return True
    return False


def _slow_evt_batch(block, g_me, g_opp, sides, opp_known, opp_prev_ok=None) -> np.ndarray:
    """bool [N, 1]: exact vectorized twin of `slow_evt_one`."""
    c = block.cache
    N = len(g_me)
    opp = 1 - sides
    km = block.match_of(g_me)
    m_start = block.match_start[km]

    has_prev_me = g_me > m_start
    g_me_p = np.maximum(g_me - 1, 0)
    meta_cur = np.asarray(c.frame_meta[g_me], dtype=np.int64)
    meta_prv = np.asarray(c.frame_meta[g_me_p], dtype=np.int64)
    rnd_chg = (~has_prev_me) | (
        (meta_cur[:, 6] != meta_prv[:, 6])
        | (meta_cur[:, 7] != meta_prv[:, 7])
        | (meta_cur[:, 8] != meta_prv[:, 8])
        | ((meta_prv[:, 5] != 2) & (meta_cur[:, 5] == 2))
    )

    me_a = np.asarray(c.p_u16[g_me, sides, 0], dtype=np.int64)
    me_ap = np.asarray(c.p_u16[g_me_p, sides, 0], dtype=np.int64)
    me_h = np.asarray(c.p_u16[g_me, sides, 8], dtype=np.int64)
    me_hp = np.asarray(c.p_u16[g_me_p, sides, 8], dtype=np.int64)

    me_kd = np.isin(me_a, _KD_TECH_TUPLE) & ~np.isin(me_ap, _KD_TECH_TUPLE)
    me_bsexit = ((me_ap >= 150) & (me_ap <= 166)) & ~((me_a >= 150) & (me_a <= 166))
    me_cend = (me_hp > 0) & (me_h == 0)
    me_hit = ((me_a >= 50) & (me_a <= 96) & ~((me_ap >= 50) & (me_ap <= 96))) | (
        np.isin(me_a, (143, 145)) & ~np.isin(me_ap, (143, 145))
    )
    me_sp = (me_a >= 600) & (me_a < 700) & ~((me_ap >= 600) & (me_ap < 700))
    me_ev = has_prev_me & (me_kd | me_bsexit | me_cend | me_hit | me_sp)

    if opp_prev_ok is None:
        opp_prev_ok = (g_opp - 1) >= block.match_start[block.match_of(g_opp)]
    g_op_p = np.maximum(g_opp - 1, 0)
    op_ok_p = np.asarray(opp_prev_ok, dtype=bool) & opp_known & (np.asarray(c.p_i8[g_op_p, opp, 0]) != 0)
    op_a = np.asarray(c.p_u16[g_opp, opp, 0], dtype=np.int64)
    op_ap = np.asarray(c.p_u16[g_op_p, opp, 0], dtype=np.int64)
    op_h = np.asarray(c.p_u16[g_opp, opp, 8], dtype=np.int64)
    op_hp = np.asarray(c.p_u16[g_op_p, opp, 8], dtype=np.int64)

    op_kd = np.isin(op_a, _KD_TECH_TUPLE) & ~np.isin(op_ap, _KD_TECH_TUPLE)
    op_bsexit = ((op_ap >= 150) & (op_ap <= 166)) & ~((op_a >= 150) & (op_a <= 166))
    op_cend = (op_hp > 0) & (op_h == 0)
    op_cr = np.isin(op_a, (143, 145)) & ~np.isin(op_ap, (143, 145))
    op_sp = (op_a >= 600) & (op_a < 700) & ~((op_ap >= 600) & (op_ap < 700))
    op_ev = op_ok_p & (op_kd | op_bsexit | op_cend | op_cr | op_sp)

    return (rnd_chg | me_ev | op_ev)[:, None]


# ---- Fighters (V14 fixed scaling + KD-type + Actor-fair ExtPlayerV14 + tail4_v14) -----------------------------

def _has_v14(x, g, ext_ok: np.ndarray) -> np.ndarray:
    """bool [N]: True where EXT_V14 player fields are populated (uses block.x.v14_ok when present)."""
    v14_ok = getattr(x, "v14_ok", None)
    if v14_ok is not None:
        return np.asarray(v14_ok[g], dtype=bool) & ext_ok
    return ((np.asarray(x.flags[g], np.int64) & EXT_V14) != 0) & ext_ok


def _x_v14_arr(x, field_name: str):
    """Fetch an EXT_V14 array on block.x supporting both `p_v14_<name>` and `p_<name>` conventions."""
    arr = getattr(x, "p_v14_" + field_name, None)
    if arr is None:
        arr = getattr(x, "p_" + field_name, None)
    return arr


def _x_opt(x, name, g, s, default=0.0):
    arr = _x_v14_arr(x, name[2:] if name.startswith("p_") else name)
    if arr is None:
        return np.full(len(g), default, dtype=np.float64)
    return np.asarray(arr[g, s], dtype=np.float64)


def _effective_skills_batch(x, gw, s, has_v14: np.ndarray, is_sprinkle=None) -> np.ndarray:
    """int64 [N, 16]: effective skill levels merging +0x6C4 `p_skills` with +0x6A4 `skill_levels_raw`
    and Sprinkle (`w_vis == 9`) Lv4 fallback on legacy non-V14 blocks, keeping unequipped slots strictly 0xFF."""
    sk = np.asarray(x.p_skills[gw, s], np.int64)
    eff = np.where(sk != 0xFF, np.minimum(sk, 4), 0xFF)
    raw_arr = _x_v14_arr(x, "skill_levels_raw")
    if raw_arr is not None and has_v14.any():
        sk_raw = np.asarray(raw_arr[gw, s], np.int64)
        raw_clean = np.where((sk_raw >= 0) & (sk_raw < 0x80), np.minimum(sk_raw, 4), 0)
        raw_eff = np.where(has_v14[:, None], raw_clean, 0)
        eff = np.where(eff != 0xFF, np.maximum(eff, raw_eff), 0xFF)
    if is_sprinkle is not None:
        spr = np.asarray(is_sprinkle, dtype=bool)
        if spr.any():
            eff = np.where((eff != 0xFF) & spr[:, None], 4, eff)
    return eff


def _fighter_v14(block, gw, ghp, s, face_ego, ext_ok, skill_mask, is_dd=None, is_sprinkle=None):
    c, x = block.cache, block.x
    N = len(gw)
    f32 = np.asarray(c.p_f32[gw, s], np.float64)
    u16 = np.asarray(c.p_u16[gw, s], np.float64)
    i16 = np.asarray(c.p_i16[gw, s], np.float64)
    i8 = np.asarray(c.p_i8[gw, s], np.float64)
    act_i = np.asarray(c.p_u16[gw, s, 0], np.int64)
    hp = np.asarray(c.p_i16[ghp, s, 0], np.float64)
    sp = np.asarray(c.p_u16[ghp, s, 4], np.float64)
    sp = np.where(sp > 1000, 0.0, sp)
    untech = u16[:, 5]

    # All 6 V13 broken/mis-scaled cols FIXED:
    #   broken_orb / 4800, split untech (sentinel >= 16384 + min(untech,200)/200),
    #   unclipped air (0..3), true flight (0x7D6) / 300, graze_timer / 2.0
    cols = [
        f32[:, 0] / X_MAX,
        f32[:, 1] / 1000.0,
        np.clip(f32[:, 2] * face_ego / 16.0, -4, 4),
        np.clip(f32[:, 3] / 16.0, -4, 4),
        hp / 10000.0,
        sp / 1000.0,
        u16[:, 10] / 1000.0,
        np.clip(u16[:, 11] / 120.0, 0, 2),
        np.clip(u16[:, 12] / 4800.0, 0, 1.5),
        (untech >= 16384.0).astype(np.float64),
        np.minimum(untech, 200.0) / 200.0,
        np.clip(u16[:, 6] / 100.0, 0, 2),
        np.clip(u16[:, 7], 0.0, 3.0),
        np.clip(i16[:, 1] / 300.0, -2.0, 2.0),
        np.clip(i16[:, 2] / 2.0, 0.0, 2.0),
        np.clip(i8[:, 5], 0, 1),
        np.clip(i8[:, 6] / 5.0, 0, 2),
        np.clip(u16[:, 8] / 50.0, 0, 2),
        np.clip(u16[:, 9] / 10000.0, 0, 2),
    ]
    base_arr = np.stack(cols, 1)

    ok = ext_ok.astype(np.float64)
    p = lambda n: np.asarray(getattr(x, "p_" + n)[gw, s], np.float64)
    ext = np.stack([
        np.ones(N),
        np.clip(p("frame") / 120.0, 0, 2),
        np.clip(p("hitstop") / 30.0, 0, 2),
        p("n_attack") / 5.0,
        p("n_hurt") / 5.0,
        np.clip(p("time_stop") / 120.0, 0, 2),
        p("card_count") / 5.0,
        np.clip(p("card_gauge") / 500.0, 0.0, 1.0),
        np.clip(p("combo_rate"), 0, 2),
        np.clip(p("combo_limit") / 100.0, 0, 3),
        np.clip(p("speed_power"), 0, 3),
        np.clip(p("attack_power"), 0, 3),
        np.clip(p("defense_power"), 0, 3),
        np.clip(p("sor_timer") / 600.0, -1, 2),
        np.clip(p("heal_timer") / 600.0, -1, 2),
        _lg(p("grimoires")),
        _lg(p("fans")),
        _lg(p("dolls")),
        _lg(p("rod")),
        _lg(p("dragon_star")),
        _lg(p("drops")),
        _lg(p("drop_timer")),
    ], 1) * ok[:, None]

    corr = _bits(x.p_correction[gw, s], 8) * ok[:, None]
    has_v14 = _has_v14(x, gw, ext_ok)
    sk = _effective_skills_batch(x, gw, s, has_v14, is_sprinkle=is_sprinkle)
    char = np.asarray(c.p_i8[gw, s, 1], np.int64)
    ns = np.where(char == 4, 5, 4)[:, None]
    ids = np.arange(16)[None, :]
    vis = np.take_along_axis(skill_mask, np.clip(ids % ns, 0, 4), 1) & (ids < 3 * ns)
    avail = (sk != 0xFF) & vis
    lv = np.where(avail, np.minimum(sk, 4) / 4.0, 0.0) * ok[:, None]
    av = avail.astype(np.float64) * ok[:, None]
    slots = (_slot_levels(sk, char) / 4.0 * skill_mask) * ok[:, None]

    af = FL.attack_flag_features(np.asarray(x.p_attack_flags[gw, s], np.int64)) * ok[:, None]
    # P0-6: normalize rotated fighter hurt boxes min/max(l,r) and min/max(t,b) so hurt_h >= 0 always!
    hb = np.asarray(x.p_hurt[gw, s], np.float64)
    hb_l = np.minimum(hb[:, :, 0], hb[:, :, 2])
    hb_r = np.maximum(hb[:, :, 0], hb[:, :, 2])
    hb_t = np.minimum(hb[:, :, 1], hb[:, :, 3])
    hb_b = np.maximum(hb[:, :, 1], hb[:, :, 3])
    nh = np.minimum(np.asarray(x.p_n_hurt[gw, s], np.int64), 5)
    on = np.arange(5)[None, :] < nh[:, None]
    big = 1e9
    hl = np.where(on, hb_l, big).min(1)
    hr = np.where(on, hb_r, -big).max(1)
    ht = np.where(on, hb_t, big).min(1)
    hbm = np.where(on, hb_b, -big).max(1)
    has = nh > 0
    hurt = np.stack((
        np.where(has, (hr - hl) / 128.0, 0.0),
        np.where(has, (hbm - ht) / 128.0, 0.0),
        np.where(has, (-ht - f32[:, 1]) / 256.0, 0.0),
    ), 1) * ok[:, None]

    # P0-10 + Wave 2 M2/M5: true KD-type + grabbed separation
    #   - Hard KD: 88/89 OR soft KD (97/98) with untech>=16384 OR Diamond Dust (w_vis==15)
    #   - Grabbed: 100..114 (all 20 chars' grab-victim animations incl. 101 Remilia & 113 Utsuho/Meiling)
    is_soft_kd_b = np.isin(act_i, (97, 98))
    is_soft_kd = is_soft_kd_b.astype(np.float64)
    dd_b = np.zeros(N, dtype=bool) if is_dd is None else np.asarray(is_dd, dtype=bool)
    is_hard_kd = (np.isin(act_i, (88, 89)) | (is_soft_kd_b & ((untech >= 16384.0) | dd_b))).astype(np.float64)
    is_grabbed = ((act_i >= 100) & (act_i <= 114)).astype(np.float64)

    # Actor-fair ExtPlayerV14 fields (ZERO CTDE-only fields!)
    v14f = has_v14.astype(np.float64)
    has_spot = (_x_opt(x, "has_spotlight", gw, s) != 0.0).astype(np.float64) * v14f
    conf_t = np.clip(_x_opt(x, "confusion_timer", gw, s) / 300.0, 0.0, 2.0) * v14f
    mpot_t = np.clip(_x_opt(x, "magic_potion_timer", gw, s) / 600.0, 0.0, 2.0) * v14f
    sw_t = np.clip(_x_opt(x, "stopwatch_timer", gw, s) / 300.0, 0.0, 2.0) * v14f
    chg_atk = (_x_opt(x, "charged_attack", gw, s) != 0.0).astype(np.float64) * v14f
    red_hp = np.clip(_x_opt(x, "red_hp", gw, s) / 10000.0, 0.0, 1.0) * v14f
    flt_spd = np.clip(_x_opt(x, "flight_speed", gw, s) / 20.0, -2.0, 2.0) * v14f
    # flight_angle is verified DEGREES (-180..+180) in th123.exe 0x48a615 -> / 180.0 maps to [-1, +1]
    flt_ang = np.clip(_x_opt(x, "flight_angle", gw, s) / 180.0, -2.0, 2.0) * v14f

    # tail4_v14 (16 chars incl. Remilia 0x890 & Yuyuko 0x8A0)
    t4 = T4.from_block_v14(block, gw, s, ext_ok).astype(np.float64)

    v14_tail = np.concatenate((
        np.stack((is_soft_kd, is_hard_kd, is_grabbed, has_spot, conf_t, mpot_t, sw_t, chg_atk, red_hp, flt_spd, flt_ang), 1),
        t4,
    ), 1)

    res = np.concatenate((base_arr, ext, corr, lv, av, slots, af, hurt, v14_tail), 1)
    assert res.shape[1] == FIGHTER_DIM_V14
    return res


def _knowledge_v14_batch(c, g_me, g_opp, sides, opp_known, ext_op, pframe, version=None):
    """(kn_me [N, NA+35], kn_op [N, NA+35]) using static .pat V14 fflag bits (KB_PER_FIGHTER_V14=35)."""
    kn = knowledge(version)
    N = len(g_me)
    rows = np.arange(N)
    opp = 1 - sides
    me_u = np.asarray(c.p_u16[g_me, sides], dtype=np.int64)
    op_u = np.asarray(c.p_u16[g_opp, opp], dtype=np.int64)
    ch_me = np.asarray(c.p_i8[g_me, sides, 1], dtype=np.int64)
    ch_op = np.asarray(c.p_i8[g_opp, opp, 1], dtype=np.int64)

    a_me = kn.action_rows(ch_me, me_u[:, 0])
    a_op = np.where(opp_known[:, None], kn.action_rows(ch_op, op_u[:, 0]), np.float32(0.0))

    true = np.ones(N, dtype=bool)
    false = np.zeros(N, dtype=bool)
    zero = np.zeros(N, dtype=np.int64)
    b_me = kn.fighter_v14(true, ch_me, me_u[:, 0], me_u[:, 1], me_u[:, 2], me_u[:, 3], true, zero, false)
    b_op = kn.fighter_v14(opp_known, ch_op, op_u[:, 0], op_u[:, 1], op_u[:, 2], zero, false, pframe[rows, opp], ext_op)
    kn_me = np.concatenate((a_me, b_me), 1).astype(np.float64)
    kn_op = (np.concatenate((a_op, b_op), 1) * opp_known[:, None]).astype(np.float64)
    return kn_me, kn_op


# ---- Structured Cards (dual-hand MV masking + delayed op_cards + dynamic skill alignment) --------------------

def _hand_slots_v14(
    cards,
    chars,
    costs,
    skills,
    ext_ok,
    act,
    y,
    ff,
    hitstop,
    mv_active,
    known_mask,
    base_skills=None,
    feature_variant: str = "v14.0",
):
    """Build (slots [N, 5, CARD_SLOT_DIM=76], card_idx [N, 5], card_count [N]).

    Under Mountain Vapor (`mv_active == True`, Actor-fair M6):
      - `slot_valid = 1.0`, `mv_masked = 1.0`, `affordable = 1.0` preserved on occupied slots (engine allows any cast with >=1 card)
      - `usable_now = 1.0` on front slot 0 in actionable/cancel/guard/wakeup contexts (0.0 on slots 1..4)
      - `card_idx` zeroed to 0 (padding); `cost`, ALL 62 static cols, and ALL skill-alignment cols strictly 0.0.
    """
    N = len(cards)
    raw_valid = (cards < T.NO_CARD) & known_mask[:, None]
    mv_mask = mv_active[:, None] & raw_valid
    vis_valid = raw_valid & ~mv_active[:, None]

    # Card indices: 0 when empty, unknown, OR Mountain Vapor masked!
    cidx_raw = T.card_index(chars[:, None], cards)
    cidx = np.where(vis_valid, cidx_raw, 0).astype(np.int64)

    n_cards = raw_valid.sum(1).astype(np.int64)  # preserved under MV!

    # Static semantics [N, 5, 62]: zero when cidx == 0 (empty or MV masked!)
    sem = T.card_sem_for_variant(feature_variant)[cidx].astype(np.float64)  # row 0 is all zeros!

    # Dynamic features [N, 5, 14]
    cs = np.where(vis_valid, np.minimum(np.maximum(costs, 0), 5), 0).astype(np.float64)
    affordable = (vis_valid & (cs <= n_cards[:, None])) | mv_mask

    # Dynamic skill-slot alignment:
    #   - `cur_slot_lv` uses effective skills (`+0x6A4` + Sprinkle Lv4 fallback)
    #   - `is_same_var_upgrade`, `is_var_replace`, `at_lv4_cap` use base `+0x6C4 p_skills` (M8!)
    sk_eff = np.asarray(skills, dtype=np.int64)  # [N, 16]
    sk_base = sk_eff if base_skills is None else np.asarray(base_skills, dtype=np.int64)
    ns = np.where(chars == 4, 5, 4)[:, None]  # [N, 1]
    slot_i = T.CARD_SLOT_V14[cidx]           # [N, 5], -1 for non-skill
    var_i = T.CARD_VARIANT_V14[cidx]         # [N, 5], -1 for non-skill
    kind_i = T.CARD_KIND_V14[cidx]           # [N, 5]: 0=sys, 1=skill, 2=spell
    is_skill = vis_valid & (kind_i == 1) & (slot_i >= 0) & (var_i >= 0)

    sid = np.clip(var_i * ns + np.maximum(slot_i, 0), 0, 15)
    sk_base_at_sid = np.take_along_axis(sk_base, sid, axis=1)  # [N, 5], 0xFF = not equipped
    eok2 = ext_ok[:, None]

    # Current equipped effective level in that slot (best across the 3 variants of that slot)
    slot_lvs = _slot_levels(sk_eff, chars)  # [N, 5]
    cur_slot_lv = np.take_along_axis(slot_lvs, np.clip(slot_i, 0, 4), axis=1).astype(np.float64)
    cur_slot_lv = np.where(is_skill & eok2, cur_slot_lv / 4.0, 0.0)

    same_var_eq = is_skill & eok2 & (sk_base_at_sid != 0xFF)
    is_same_var_upgrade = (same_var_eq & (sk_base_at_sid < 4)).astype(np.float64)
    is_var_replace = (is_skill & eok2 & (sk_base_at_sid == 0xFF)).astype(np.float64)
    at_lv4_cap = (same_var_eq & (sk_base_at_sid >= 4)).astype(np.float64)

    # Skill slot motion one-hot (5d)
    ch_clip = np.clip(chars, 0, 19)[:, None]
    sl_clip = np.clip(slot_i, 0, 4)
    motion_oh = np.where(is_skill[..., None], SKILL_SLOT_MOTION_OH[ch_clip, sl_clip].astype(np.float64), 0.0)

    # Immediate context-aware legality `usable_now` via Single Source of Truth `card_legality_v14`:
    cards_known = np.where(known_mask[:, None], cards, T.NO_CARD)
    usable_now = CL14.card_legality_np(
        act, y, ff, hitstop, ext_ok, cards_known, cidx, affordable, mv_active, mv_front_only=True,
    )["usable_now"].astype(np.float64)

    dyn = np.concatenate((
        np.stack((
            raw_valid.astype(np.float64),
            cs / 5.0,
            affordable.astype(np.float64),
            is_same_var_upgrade,
            is_var_replace,
            cur_slot_lv,
            at_lv4_cap,
        ), 2),
        motion_oh,
        np.stack((
            mv_mask.astype(np.float64),
            usable_now,
        ), 2),
    ), 2)
    assert dyn.shape[2] == CARD_DYN_DIM

    slots = np.concatenate((sem, dyn), 2)
    assert slots.shape == (N, 5, CARD_SLOT_DIM)
    return slots, cidx, n_cards


def _visible_weather_v14(meta: np.ndarray, *, aurora_mask: bool = AURORA_MASK) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(active, w_vis, mv_active)` matching `_assemble_v14_core` across all match states."""
    weather = np.asarray(meta[:, 0], dtype=np.int64)
    disp = np.asarray(meta[:, 1], dtype=np.int64)
    active = (weather >= 0) & (weather < CLEAR)
    aurora = active & (disp == AURORA) & bool(aurora_mask)
    w_vis = np.where(aurora, AURORA, weather)
    mv_active = weather == MOUNTAIN_VAPOR
    return active, w_vis, mv_active


def card_costs_at_v14(
    block,
    g,
    side,
    *,
    ext_ok=None,
    w_for_cloudy=None,
    weather_actual=None,
    aurora_mask: bool = AURORA_MASK,
    mv_mask: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single source of truth for V14 hand card costs: `(costs [N,5], cards [N,5], mv_active [N])`."""
    c, x = block.cache, block.x
    ga = np.asarray(g, dtype=np.int64)
    sa = np.broadcast_to(np.asarray(side, dtype=np.int64), ga.shape)
    cards = np.asarray(c.p_cards[ga, sa], dtype=np.int64)
    chars = np.asarray(c.p_i8[ga, sa, 1], dtype=np.int64)
    eok = np.asarray(x.ok[ga], dtype=bool) if ext_ok is None else np.asarray(ext_ok, dtype=bool)
    meta = np.asarray(c.frame_meta[ga], dtype=np.int64)
    if w_for_cloudy is None:
        _, w_cl, mv_raw = _visible_weather_v14(meta, aurora_mask=aurora_mask)
        if weather_actual is not None:
            mv_raw = np.asarray(weather_actual, dtype=np.int64) == MOUNTAIN_VAPOR
    else:
        w_cl = np.asarray(w_for_cloudy, dtype=np.int64)
        w_act = meta[:, 0] if weather_actual is None else np.asarray(weather_actual, dtype=np.int64)
        mv_raw = w_act == MOUNTAIN_VAPOR
    mv_act = mv_raw if mv_mask else np.zeros(len(ga), dtype=bool)

    ci_raw = T.card_index(chars[:, None], cards)
    t_cost = T.CARD_COST_V14[ci_raw]
    base = np.where(eok[:, None], np.asarray(x.p_card_cost[ga, sa], np.int64), t_cost)
    base = np.where(base >= T.NO_CARD, t_cost, base)
    # Card 12 Yoi-goshi is strictly 0 cost (fix any legacy ext packet reporting 1)
    base = np.where(cards == 12, 0, base)
    cloudy = (w_cl == CLOUDY)[:, None] & (cards >= 200) & (base > 1)
    costs = np.minimum(np.maximum(np.where(cloudy, base - 1, base), 0), 5)
    return costs, cards, mv_act


def front_card_cost_at_v14(
    block,
    g,
    side,
    *,
    aurora_mask: bool = AURORA_MASK,
    mv_mask: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(front_pay_slots [N] in 1..5, mv_active [N])` identical to `_hand_slots_v14` cost col."""
    costs, cards, mv_act = card_costs_at_v14(block, g, side, aurora_mask=aurora_mask, mv_mask=mv_mask)
    vis0 = (cards[:, 0] < T.NO_CARD) & (~mv_act)
    cost0 = np.maximum(np.where(vis0, costs[:, 0], 0), 1)
    return cost0, mv_act


def usable_front_at_v14(block, g, side, *, aurora_mask: bool = AURORA_MASK, mv_mask: bool = True) -> np.ndarray:
    """bool [N]: exact `usable_now[:, 0]` at execution frames `g` for `(block, side)` (BC K-shift alignment)."""
    c, x = block.cache, block.x
    ga = np.asarray(g, dtype=np.int64)
    sa = np.broadcast_to(np.asarray(side, dtype=np.int64), ga.shape)
    chars = np.asarray(c.p_i8[ga, sa, 1], dtype=np.int64)
    ext_ok = np.asarray(x.ok[ga], dtype=bool)
    costs, cards, mv_active = card_costs_at_v14(
        block, ga, sa, ext_ok=ext_ok, aurora_mask=aurora_mask, mv_mask=mv_mask,
    )
    cidx_raw = T.card_index(chars[:, None], cards)
    raw_valid = cards < T.NO_CARD
    vis_valid = raw_valid & (~mv_active[:, None])
    n_cards = raw_valid.sum(1).astype(np.int64)
    cidx = np.where(vis_valid, cidx_raw, 0).astype(np.int64)
    cs = np.where(vis_valid, costs, 0).astype(np.int64)
    affordable = (vis_valid & (cs <= n_cards[:, None])) | (mv_active[:, None] & raw_valid)
    act = np.asarray(c.p_u16[ga, sa, 0], dtype=np.int64)
    y = np.asarray(c.p_f32[ga, sa, 1], dtype=np.float64)
    ff = np.asarray(x.p_frame_flags[ga, sa], dtype=np.int64)
    hs = np.asarray(x.p_hitstop[ga, sa], dtype=np.int64)
    return CL14.card_legality_np(
        act, y, ff, hs, ext_ok, cards, cidx, affordable, mv_active, mv_front_only=True,
    )["usable_now"][:, 0]


# ---- Object raw7, rotation axis, v14_all persistent PE, and PB particle downweighting -------------------------

def object_rotation_edges_batch(x, rows) -> np.ndarray:
    """int64 [E, 2]: longest (p1/p2) edge vector among compact rotated attack boxes of ext object rows."""
    E = len(rows)
    if E == 0:
        return np.zeros((0, 2), dtype=np.int64)
    nb = np.asarray(x.o_box_n[rows], dtype=np.int64)
    nh, na, nr = nb[:, 0], nb[:, 1], nb[:, 2]
    bs = np.asarray(x.o_box_start[rows], dtype=np.int64)
    rot = np.asarray(x.o_attack_rot[rows], dtype=np.int64)
    best_l2 = np.zeros(E, dtype=np.int64)
    edge = np.zeros((E, 2), dtype=np.int64)
    k = np.zeros(E, dtype=np.int64)
    for i in range(5):
        on = i < na
        if not on.any():
            break
        isr = on & (((rot >> i) & 1) == 1) & (k < nr)
        if isr.any():
            rb = np.asarray(x.box[np.where(isr, bs + nh + na + k, 0)], dtype=np.int64)
            for ex, ey in ((rb[:, 0], rb[:, 1]), (rb[:, 2], rb[:, 3])):
                l2 = ex * ex + ey * ey
                better = isr & (l2 > best_l2)
                best_l2 = np.where(better, l2, best_l2)
                edge[:, 0] = np.where(better, ex, edge[:, 0])
                edge[:, 1] = np.where(better, ey, edge[:, 1])
            k += isr
    return edge


def rotation_axis(edges, face) -> np.ndarray:
    """float64 [E, 2]: unit line in viewer frame (x front, y up); canonical x > 0 or vertical y >= 0."""
    e = np.asarray(edges, dtype=np.float64).reshape(-1, 2)
    if len(e) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    x = e[:, 0] * np.asarray(face, dtype=np.float64)
    y = -e[:, 1]
    length = np.hypot(x, y)
    flip = (x < 0.0) | ((x == 0.0) & (y < 0.0))
    div = np.where(length > 0.0, np.where(flip, -length, length), 1.0)
    return np.stack((x / div, y / div), 1)


def raw_object_features(raw, oxyv, me4, face) -> np.ndarray:
    """float64 [E, 5]: RAW_OBJ_COLS at actual object origin (works with or without attack boxes)."""
    E = len(raw)
    if E == 0:
        return np.zeros((0, 5), dtype=np.float64)
    obj = np.asarray(oxyv, dtype=np.float64)
    me = np.asarray(me4, dtype=np.float64)
    ego = np.asarray(face, dtype=np.float64)
    dx = (obj[:, 0] - me[:, 0]) * ego
    dy = obj[:, 1] - me[:, 1]
    body_dy = dy - GEO.BODY_DY
    dist = np.hypot(dx, body_dy)
    direction = np.sign(raw[:, 5]).astype(np.float64)
    dvx = obj[:, 2] * direction * ego - me[:, 2]
    dvy = obj[:, 3] - me[:, 3]
    closing = np.divide(-(dx * dvx + body_dy * dvy), dist, out=np.zeros_like(dist), where=(dist > 0.0) & (direction != 0.0))
    frames = np.divide(dist, closing, out=np.full_like(dist, 60.0), where=closing > 0.0)
    eta = 1.0 - np.clip(frames / 60.0, 0.0, 1.0)
    feat = np.stack((dx / X_MAX, dy / 1000.0, dist / X_MAX, closing / 32.0, eta), 1)
    np.clip(feat, -3.0, 8.0, out=feat)
    feat[np.isnan(feat)] = 0.0
    return np.where(raw[:, 6:7] != 0, feat, 0.0)


# Secondary ordering ONLY inside an overflowing own_setup tier. Neither this
# list nor these priorities define setup membership or the five own_sum fields.
_PB_WAIT_IMAGES = {
    (16, 805): (161, 162, 165),
    (18, 802): (210, 211),
    (18, 853): (291,),
    (18, 862): (274, 307),
    (4, 830): (424, 426, 717),
}


def pb_own_priority(char, action, image, na, nh, hp, coll, limit, af, warm, waiting):
    """Scalar and ndarray twin for *active own setups* only. Lower wins.

    The normal 'live' feature is enemy-only. Mirror its collision logic
    here without modifying it, the radar, candidate labels or opponent lag.
    """
    repeat = ((af & 0x20000) != 0) & (
        (coll == 1) | (coll == 2) | (coll == 7) | ((coll == 6) & ((af & 0x10000) == 0)))
    live = (na > 0) & (af != 0) & ((coll < 0) | (limit > 0) | (coll == 0) | repeat)
    # Cirno's delayed ice can still acquire a hitbox even with limit == 0.
    warm = (na == 0) & (warm | ((char == 16) & (action == 806) & (image == 162)))
    weak = waiting & (na == 0) & (nh == 0) & (hp <= 0) & (limit == 0)
    if not isinstance(na, np.ndarray):
        if live:
            return 0
        if warm:
            return 1
        return 3 if weak and image in _PB_WAIT_IMAGES.get((char, action), ()) else 2
    low = np.zeros_like(weak, dtype=bool)
    for (c, a), images in _PB_WAIT_IMAGES.items():
        low |= weak & (char == c) & (action == a) & np.isin(image, images)
    return np.where(live, 0, np.where(warm, 1, np.where(low, 3, 2)))


def _pad_v14(samp, key, tok, act, N, cap):
    out = np.zeros((N, cap, OBJ_DIM), dtype=np.float32)
    oa = np.zeros((N, cap), dtype=np.int64)
    om = np.zeros((N, cap), dtype=bool)
    if len(samp):
        o = np.lexsort((key, samp))
        s = samp[o]
        pos = np.arange(len(s)) - np.searchsorted(s, s, side="left")
        k = pos < cap
        out[s[k], pos[k]] = tok[o][k]
        oa[s[k], pos[k]] = act[o][k]
        om[s[k], pos[k]] = True
    return out, oa, om


def _empty_pools_v14(N):
    return (
        np.zeros((N, E_ENEMY, OBJ_DIM), dtype=np.float32),
        np.zeros((N, E_ENEMY), dtype=np.int64),
        np.zeros((N, E_ENEMY), dtype=bool),
        np.zeros((N, E_BACK, OBJ_DIM), dtype=np.float32),
        np.zeros((N, E_BACK), dtype=np.int64),
        np.zeros((N, E_BACK), dtype=bool),
    )


def _object_knowledge_v14(
    of, raw, ochar, samp, oside, F, Fxy, oxyv, kn=None, tr=None, *,
    pre_kn4=None, pre_act3=None, own=None, o_seq=None, o_pose=None, return_managed=False,
):
    """(kn [E, 4], act3 [E, 3], trig [E, 2+6]) using V14 trigger_rules_v14() (fixed Reisen 10|847)."""
    from .object_activation import OBJ_RAW_COLS, object_activation
    from .object_triggers import FC_DIM, trigger_rules_v14

    E = len(samp)
    if E == 0:
        return np.zeros((0, 4)), np.zeros((0, 3)), np.zeros((0, 2 + len(TRG.KIND_NAMES)))
    if kn is None:
        kn = knowledge()
    if tr is None:
        tr = trigger_rules_v14()
    o = lambda n: of[n]
    m = np.ones(E, dtype=bool)
    act_a = o("action")
    img_a = o("image") & 0xFFFF
    fr_a = o("frame")
    na_a = raw[:, 7]
    ff_a = o("frame_flags")
    af_a = o("attack_flags")

    act3 = (
        object_activation(m, ochar, act_a, fr_a, na_a).astype(np.float64)
        if pre_act3 is None
        else np.asarray(pre_act3, dtype=np.float64)
    )
    kn4 = (
        kn.objects(m, ochar, act_a, img_a, fr_a, ff_a, af_a).astype(np.float64)
        if pre_kn4 is None
        else np.asarray(pre_kn4, dtype=np.float64)
    )

    raw_objects = np.stack((
        np.ones(E, np.int64), ochar, act_a, img_a, fr_a, na_a,
        o("n_hurt"), ff_a, af_a, raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3],
        raw[:, 4], raw[:, 5], raw[:, 8], raw[:, 9],
    ), 1)
    assert raw_objects.shape[1] == len(OBJ_RAW_COLS)
    N = F.shape[0]
    F_flat = F.reshape(2 * N, FC_DIM)
    Fxy_flat = Fxy.reshape(2 * N, 2)
    io = 2 * samp + oside
    iop = 2 * samp + (1 - oside)
    t3, seq_hit = tr.evaluate_ctx(
        raw_objects, (F_flat, Fxy_flat, io, iop, oxyv[:, :2]),
        o_seq=o_seq, o_pose=o_pose, return_seq_resolved=True,
    )
    kind = TRG.trigger_kind_onehot(t3[:, 2], np.ones(E, dtype=bool))
    trig = np.concatenate((t3[:, :2].astype(np.float64), kind), 1)
    own_a = np.zeros(E, dtype=bool) if own is None else np.asarray(own, dtype=bool)
    managed = OT.refine_proxy_triggers(
        trig, raw, own_a, ochar, act_a, img_a, fr_a, ff_a, af_a, F_flat[io],
        xp=np, seq_resolved=seq_hit,
    )
    if return_managed:
        return kn4, act3, trig, managed
    return kn4, act3, trig


OBJ_FIELDS = (
    "action", "image", "frame", "n_hurt", "frame_flags", "attack_flags",
    "active", "hp", "hitstop", "graze_counter", "projectile_hits",
)


def object_section_v14(
    of,
    raw,
    rot_edges,
    ochar,
    oxyv,
    samp,
    own,
    oside,
    F,
    Fxy,
    me4,
    face,
    N,
    drop_enemy_px=None,
    radar_only=False,
    persistent_pe="v14_all",
    kn=None,
    tr=None,
    opp_xy=None,
    opp_known=None,
    pre_kn4=None,
    pre_act3=None,
    o_seq=None,
    o_pose=None,
    o_oriented_edge=None,
):
    """V14 object tokens [OBJ_DIM=70], PE(24)/PB(32) pools, scaled 40d threat radar, and 5-dim causal own-setup summary."""
    mx, my = me4[:, 0], me4[:, 1]
    geo = GEO.object_geometry(raw, oxyv, me4[samp], face[samp])
    if drop_enemy_px is not None and len(samp):
        near = ~own & (np.where(geo[:, 0] > 0, geo[:, 5], np.hypot(oxyv[:, 0] - mx[samp], oxyv[:, 1] - my[samp])) < drop_enemy_px)
        keep = ~near
        samp, own, oside, raw, rot_edges, ochar, oxyv, geo = (
            a[keep] for a in (samp, own, oside, raw, rot_edges, ochar, oxyv, geo)
        )
        of = {k: v[keep] for k, v in of.items()}
        if pre_kn4 is not None:
            pre_kn4 = pre_kn4[keep]
        if pre_act3 is not None:
            pre_act3 = pre_act3[keep]
        if o_seq is not None:
            o_seq = o_seq[keep]
        if o_pose is not None:
            o_pose = o_pose[keep]
        if o_oriented_edge is not None:
            o_oriented_edge = o_oriented_edge[keep]

    o = lambda n: of[n]
    af_o = o("attack_flags") & 0xFFFFFFFF
    graze = (af_o >> 22) & 1
    active_o = raw[:, 6]
    na_o = raw[:, 7]
    coll_o = raw[:, 8]
    lim_o = raw[:, 9]
    # P0-4: exact Soku engine multi-hit live_threat rule (clears dead af==0 sprites, keeps Alice 3|849 & multi-hit beams)
    multi_hit = (
        (((af_o & 0x30000) == 0x20000) & np.isin(coll_o, (1, 2, 6, 7)))
        | (((af_o & 0x20000) != 0) & np.isin(coll_o, (1, 2, 7)))
    )
    live = (~own) & (active_o != 0) & (na_o > 0) & (af_o != 0) & ((coll_o < 0) | (lim_o > 0) | (coll_o == 0) | multi_hit)

    # P2-1 + Wave A7.6: smooth V14 geo_eta & radar using exact rotated-quad `eff_edge` (AABB unchanged for unrotated)
    boxed_g = geo[:, 0] > 0.0
    edge_g = np.where(boxed_g, o_oriented_edge, geo[:, 5]) if o_oriented_edge is not None else geo[:, 5]
    clos_g = geo[:, 8]
    geo[:, 9] = np.where(
        ~boxed_g,
        GEO.ETA_NONE,
        np.where(
            edge_g <= 0.0,
            0.0,
            np.where(
                live & (edge_g < 240.0) & (clos_g <= 1.0),
                edge_g / 12.0,
                np.where(clos_g > 0.0, edge_g / np.where(clos_g > 0.0, clos_g, 1.0), GEO.ETA_NONE),
            ),
        ),
    )

    radar = TH.threat_radar_v14(
        live, graze, geo[:, 1], geo[:, 2], edge_g, geo[:, 9],
        guard_requirement_hi_unblk_v14(af_o), guard_requirement_lo_crush_v14(af_o),
        samp, N, **TH.SPEC_RADAR_V14,
    )
    radar_s = scale_radar_v14(radar)
    own_sum = np.zeros((N, 5), dtype=np.float64)
    if radar_only or len(samp) == 0:
        return radar_s, _empty_pools_v14(N), own_sum

    ct = TH.contact_inputs(raw)
    kn_obj = knowledge() if kn is None else kn
    kn4, act3, trig, managed = _object_knowledge_v14(
        of, raw, ochar, samp, oside, F, Fxy, oxyv, kn=kn_obj, tr=tr,
        pre_kn4=pre_kn4, pre_act3=pre_act3, own=own, o_seq=o_seq, o_pose=o_pose, return_managed=True,
    )

    gs = geo.copy()
    gs[:, 1] /= X_MAX
    gs[:, 2] /= 1000.0
    gs[:, 3] /= 128.0
    gs[:, 4] /= 128.0
    gs[:, 5] /= X_MAX
    gs[:, 6] /= 32.0
    gs[:, 7] /= 32.0
    gs[:, 8] /= 32.0
    gs[:, 9] = 1.0 - np.clip(geo[:, 9] / 60.0, 0.0, 1.0)
    gs = np.clip(gs, -3.0, 8.0)
    ct[:, 1] /= 8.0

    raw5 = raw_object_features(raw, oxyv, me4[samp], face[samp])
    axis2 = rotation_axis(rot_edges, face[samp])
    obj_age = np.clip(o("frame").astype(np.float64) / 360.0, 0.0, 2.0)
    if hasattr(kn_obj, "obj_is_melee_ever_batch"):
        melee_ever = np.asarray(kn_obj.obj_is_melee_ever_batch(ochar, o("action")), dtype=np.float64)[:, None]
    else:
        melee_ever = np.zeros((len(samp), 1), dtype=np.float64)

    # Addendum B: 4-dim causal opponent-relative geometry (delayed g_opp in Actor, lag=0 in Critic; zeroed when ~opp_known or active==0)
    opp_xy_a = np.zeros((N, 2), dtype=np.float64) if opp_xy is None else np.asarray(opp_xy, dtype=np.float64)
    opp_kn_a = np.zeros(N, dtype=bool) if opp_known is None else np.asarray(opp_known, dtype=bool)
    opp_ok_e = opp_kn_a[samp] & (active_o != 0)
    odx_raw = oxyv[:, 0] - opp_xy_a[samp, 0]
    ody_raw = oxyv[:, 1] - (opp_xy_a[samp, 1] + GEO.BODY_DY)
    odist = np.hypot(odx_raw, ody_raw)
    opp_dx_e = np.clip(odx_raw * face[samp] / X_MAX, -2.0, 2.0)
    opp_dy_e = np.clip(ody_raw / 1000.0, -2.0, 2.0)
    opp_dist_e = np.clip(odist / X_MAX, 0.0, 2.0)
    opp_near_e = np.clip(1.0 - odist / 250.0, 0.0, 1.0)
    opp_geo = np.stack((opp_dx_e, opp_dy_e, opp_dist_e, opp_near_e), 1)
    opp_geo[~np.isfinite(opp_geo)] = 0.0
    opp_geo = np.where(opp_ok_e[:, None], opp_geo, 0.0)

    if o_oriented_edge is None:
        oedge_raw = np.where((geo[:, 0] > 0) & (active_o != 0), geo[:, 5], 0.0)
    else:
        oedge_raw = np.where((geo[:, 0] > 0) & (active_o != 0), o_oriented_edge, 0.0)
    oedge_s = np.clip(oedge_raw / X_MAX, -3.0, 8.0)[:, None]
    oedge_s[~np.isfinite(oedge_s)] = 0.0

    tok = np.concatenate((
        np.stack((
            ~own,
            active_o != 0,
            raw[:, 4],
            raw[:, 7] / 5.0,
            o("n_hurt") / 5.0,
            _lg(o("hp")),
            np.clip(o("hitstop") / 30.0, 0.0, 2.0),
            np.clip(o("graze_counter") / 8.0, 0.0, 2.0),
            np.clip(o("projectile_hits") / 8.0, 0.0, 2.0),
            live,
            (geo[:, 0] > 0) & (edge_g <= 0),
            obj_age,
        ), 1),
        gs,
        ct,
        FL.attack_flag_features(o("attack_flags")),
        kn4,
        act3,
        trig,
        raw5,
        axis2,
        melee_ever,
        opp_geo,
        oedge_s,
    ), 1).astype(np.float32)
    assert tok.shape[1] == OBJ_DIM

    oact = T.obj_act_index(ochar, o("action"))
    edge = np.where(geo[:, 0] > 0, edge_g, np.hypot(oxyv[:, 0] - mx[samp], oxyv[:, 1] - my[samp]))
    odist_sort = np.where(np.isfinite(odist), np.minimum(odist, 9999.0), 9999.0)
    edge_sort = np.where(np.isfinite(edge), np.minimum(edge, 9999.0), 9999.0)

    # PE admission: 3-tier priority (live=0 > armed_proxy=1 > forecast/extra=2), companion FX excluded to PB
    trig_hot = (trig[:, 0] > 0.5) | ((trig[:, 1] > 0.0) & (active_o != 0) & ~managed)
    old_threat = OT.proxy_admission(own, live, act3, kn4, trig, managed=managed, active=active_o)
    extra = PPE.extra_mask(
        own, raw, ochar, o("action"), o("image"), old_threat, persistent_pe,
        frame=o("frame"), ff=o("frame_flags"), af=o("attack_flags"), hurt=o("n_hurt"), managed=managed,
    )
    tier = np.where(live, 0, np.where(trig[:, 0] > 0.5, 1, 2))
    threat, pe_rank = PPE.admit(samp, edge, old_threat, extra, N, E_ENEMY, xp=np, tier=tier)
    pe = _pad_v14(samp[threat], pe_rank[threat], tok[threat], oact[threat], N, E_ENEMY)

    # Addendum B + Wave 2 M1: own-setup identification (gate kn4[:,3] `waiting` on pat_has_atk==1 so permanent
    # zero-attack cosmetics like 15|996, 18|990, 19|990, *|998, 16|815 im=164 NEVER pollute PB Tier-0 or rel[73..77]!)
    oact_raw = o("action")
    ch_pat = np.clip(ochar, 0, 19)
    valid_pat = (oact_raw >= 0) & (oact_raw < N_ACTIONS)
    pat_has_atk = np.where(
        valid_pat,
        kn_obj.action_matrix[ch_pat * N_ACTIONS + np.clip(oact_raw, 0, N_ACTIONS - 1), 4] > 0.5,
        False,
    )
    is_setup = (
        (raw[:, 7] > 0)
        | (o("n_hurt") > 0)
        | (o("hp") > 0)
        | (kn4[:, 2] > 0.5)
        | ((kn4[:, 3] > 0.5) & pat_has_atk)
        | (act3[:, 1] > 0.5)
        | trig_hot
    )
    own_carrier = PPE.own_setup_mask(
        own, raw, ochar, o("action"), o("image"), persistent_pe,
        frame=o("frame"), ff=o("frame_flags"), af=o("attack_flags"), hurt=o("n_hurt"),
    )
    is_own_setup = own & (active_o != 0) & (is_setup | own_carrier)

    # 5-dim causal Own-Setup Summary for `rel`:
    #   [0] own_setup_count = min(count, 8) / 8.0 (always available even when ~opp_known)
    #   [1] own_setup_near_opp_count = min(count_within_250px, 4) / 4.0 (0 when ~opp_known)
    #   [2..4] nearest_own_setup_opp_dx, opp_dy, opp_near (from min dist_to_opp own setup; 0 when none or ~opp_known)
    cnt = None
    if is_own_setup.any():
        os_idx = np.flatnonzero(is_own_setup)
        os_samp = samp[os_idx]
        cnt = np.bincount(os_samp, minlength=N)
        own_sum[:, 0] = np.minimum(cnt, 8) / 8.0

        os_opp_ok = opp_kn_a[os_samp]
        if os_opp_ok.any():
            os_ok_idx = os_idx[os_opp_ok]
            os_ok_samp = os_samp[os_opp_ok]
            os_odist = odist[os_ok_idx]
            near_m = np.isfinite(os_odist) & (os_odist < 250.0)
            if near_m.any():
                ncnt = np.bincount(os_ok_samp[near_m], minlength=N)
                own_sum[:, 1] = np.minimum(ncnt, 4) / 4.0
            order = np.lexsort((odist_sort[os_ok_idx], os_ok_samp))
            s_ord = os_ok_samp[order]
            first_m = np.empty(len(s_ord), dtype=bool)
            first_m[0] = True
            first_m[1:] = s_ord[1:] != s_ord[:-1]
            best_s = s_ord[first_m]
            best_e = os_ok_idx[order[first_m]]
            own_sum[best_s, 2] = opp_geo[best_e, 0]
            own_sum[best_s, 3] = opp_geo[best_e, 1]
            own_sum[best_s, 4] = opp_geo[best_e, 3]

    # PB admission: own setups (tier 0) sorted by dist_to_opp when opp_known (else edge), then non-decor (tier 1), then decor (tier 2)
    bg = ~threat & (active_o != 0)
    if bg.any():
        is_non_decor = is_setup | (own & ((o("attack_flags") != 0) | (o("frame_flags") != 0)))
        tier_off = np.where(is_own_setup, 0.0, np.where(is_non_decor, 10000.0, 20000.0))
        own_key = np.where(opp_kn_a[samp], odist_sort, edge_sort)
        pb_key = np.where(is_own_setup, own_key, tier_off + edge_sort)
        if cnt is not None and np.any(cnt > E_BACK):
            # Rerank only the overfull samples. Filter out the losers, then
            # let _pad_v14 use the ORIGINAL distance/order keys for survivors.
            ids = os_idx[cnt[os_samp] > E_BACK]
            warm = (own_carrier[ids] | (kn4[ids, 2] > .5) | (act3[ids, 1] > .5) | trig_hot[ids])
            priority = pb_own_priority(
                ochar[ids], oact_raw[ids], o("image")[ids] & 0xFFFF,
                na_o[ids], o("n_hurt")[ids], o("hp")[ids], coll_o[ids], lim_o[ids],
                af_o[ids], warm, (kn4[ids, 3] > .5) & pat_has_atk[ids])
            ranked = ids[np.lexsort((pb_key[ids], priority, samp[ids]))]
            groups = samp[ranked]
            rejected = np.arange(len(ranked)) - np.searchsorted(groups, groups) >= E_BACK
            bg[ranked[rejected]] = False
        pb = _pad_v14(samp[bg], pb_key[bg], tok[bg], oact[bg], N, E_BACK)
    else:
        pb = _empty_pools_v14(N)[3:]

    return radar_s, pe + pb, own_sum


def _fctx_batch_v14(block, g_me, g_opp, sides, opp_known, me_eff_sk=None, op_eff_sk=None):
    from .object_triggers import FC_ACT, FC_DIM, FC_FRAME, FC_LV0, FC_TS, FC_VIS, TS_MAX
    c, x = block.cache, block.x
    N = len(g_me)
    rows = np.arange(N)
    F = np.zeros((N, 2, FC_DIM), dtype=np.int64)
    Fxy = np.zeros((N, 2, 2), dtype=np.float64)
    for gsel, sd, vis, eff_sk in (
        (g_me, sides, np.ones(N, bool), me_eff_sk),
        (g_opp, 1 - sides, opp_known, op_eff_sk),
    ):
        F[rows, sd, FC_VIS] = vis & (np.asarray(c.p_i8[gsel, sd, 0]) != 0)
        F[rows, sd, FC_ACT : FC_ACT + 3] = np.asarray(c.p_u16[gsel, sd, :3])
        F[rows, sd, FC_FRAME] = x.p_frame[gsel, sd]
        F[rows, sd, FC_TS] = np.clip(np.asarray(x.p_time_stop[gsel, sd], np.int64), 0, TS_MAX)
        sk_use = x.p_skills[gsel, sd] if eff_sk is None else eff_sk
        F[rows, sd, FC_LV0:] = _slot_levels(sk_use, c.p_i8[gsel, sd, 1])
        Fxy[rows, sd] = c.p_f32[gsel, sd, :2]
    return F, Fxy


# ---- Shared core assembly (actor-fair vs CTDE critic) ---------------------------------------------------------

def _stores_v14(block):
    """Lazily open precomputed `<block.root>/stores_v14` mmap arrays when completed, else None."""
    cached = getattr(block, "_stores_v14", None)
    if cached is not None:
        return cached or None
    root = getattr(block, "root", None)
    if root is None:
        try:
            block._stores_v14 = False
        except Exception:
            pass
        return None
    sdir = Path(root) / "stores_v14"
    meta_p = sdir / "stores_v14.json"
    if not meta_p.exists():
        try:
            block._stores_v14 = False
        except Exception:
            pass
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if not meta.get("complete") or meta.get("version") != STORES_V14_VERSION:
            block._stores_v14 = False
            return None
    except Exception:
        try:
            block._stores_v14 = False
        except Exception:
            pass
        return None
    stores = {}
    for key, fname in (
        ("opp_prof", "opp_prof_v14.npy"),
        ("pub_cards", "pub_cards_v14.npy"),
        ("obj_kn4", "obj_kn4.npy"),
        ("obj_act3", "obj_act3.npy"),
    ):
        p = sdir / fname
        if p.exists():
            stores[key] = np.load(p, mmap_mode="r")
    try:
        block._stores_v14 = stores or False
    except Exception:
        pass
    return stores or None


def _lookup_per_match_profile(block, g, sides):
    st = _stores_v14(block)
    if st is not None and "opp_prof" in st:
        return np.asarray(st["opp_prof"][g, sides], dtype=np.float32)
    N = len(g)
    out = np.zeros((N, OPP_PROFILE_DIM), dtype=np.float32)
    km = block.match_of(g)
    for k in np.unique(km):
        sel = km == k
        prof = _per_match(block, "opp_prof_v14", int(k), lambda f0, f1: profile_match_v14(block, f0, f1))
        loc = g[sel] - block.match_start[k]
        out[sel] = prof[loc, sides[sel]]
    return out


def _lookup_per_match_pub_cards(block, g, sides):
    st = _stores_v14(block)
    if st is not None and "pub_cards" in st:
        return np.asarray(st["pub_cards"][g, sides], dtype=np.float32)
    N = len(g)
    out = np.zeros((N, 4), dtype=np.float32)
    km = block.match_of(g)
    for k in np.unique(km):
        sel = km == k
        pub = _per_match(block, "pub_cards_v14", int(k), lambda f0, f1: public_card_usage_match(block, f0, f1))
        loc = g[sel] - block.match_start[k]
        out[sel] = pub[loc, sides[sel]]
    return out


def _assemble_core(
    block,
    g_me,
    sides,
    g_opp,
    ready,
    K,
    pend,
    ext_drop,
    knowledge_version,
    weather_override,
    drop_enemy_px,
    opp_prev_ok,
    *,
    mv_mask: bool,
    aurora_mask: bool,
    include_pend: bool,
    include_slow_evt: bool,
    feature_variant: str = "v14.0",
):
    c, x = block.cache, block.x
    g_me = np.asarray(g_me, dtype=np.int64)
    N = len(g_me)
    rows = np.arange(N)
    sides = np.asarray(sides, dtype=np.int64)
    opp = 1 - sides
    g_opp = g_me if g_opp is None else np.asarray(g_opp, dtype=np.int64)
    ready = np.ones(N, dtype=bool) if ready is None else np.asarray(ready, dtype=bool)
    K = np.zeros(N, dtype=np.int64) if K is None else np.asarray(K, dtype=np.int64)
    drop = np.zeros(N, dtype=bool) if ext_drop is None else np.asarray(ext_drop, dtype=bool)

    ext_me = np.asarray(x.ok[g_me], dtype=bool) & ~drop
    opp_known = ready & (np.asarray(c.p_i8[g_opp, opp, 0]) != 0)
    ext_op = np.asarray(x.ok[g_opp], dtype=bool) & opp_known & ~drop

    face = np.where(np.asarray(c.p_i8[g_me, sides, 0]) < 0, -1.0, 1.0)
    ofc_ = np.where(np.asarray(c.p_i8[g_opp, opp, 0]) < 0, -1.0, 1.0)
    allslots = np.ones((N, 5), dtype=bool)

    # Weather (computed BEFORE fighters & triggers so Diamond Dust w==15 & Sprinkle w==9 feed both identically!)
    meta = np.asarray(c.frame_meta[g_me], dtype=np.int64)
    weather = meta[:, 0].copy()
    disp = meta[:, 1].copy()
    counter = meta[:, 2].astype(np.float64)
    if weather_override is not None:
        weather, disp, counter = (
            np.broadcast_to(np.asarray(v), (N,)).astype(dt)
            for v, dt in zip(weather_override, (np.int64, np.int64, np.float64))
        )
        op_weather_delayed = weather
        op_disp_delayed = disp
    else:
        meta_op = np.asarray(c.frame_meta[g_opp], dtype=np.int64)
        op_weather_delayed = meta_op[:, 0]
        op_disp_delayed = meta_op[:, 1]
    active = (weather >= 0) & (weather < CLEAR)
    aurora = active & (disp == AURORA) & bool(aurora_mask)
    w_vis = np.where(aurora, AURORA, weather)
    op_active = (op_weather_delayed >= 0) & (op_weather_delayed < CLEAR)
    op_aurora = op_active & (op_disp_delayed == AURORA) & bool(aurora_mask)
    op_w_vis = np.where(op_aurora, AURORA, op_weather_delayed)
    wx = weather_features_v14(weather, disp, counter, aurora_mask=aurora_mask)

    me_is_dd = (w_vis == DIAMOND_DUST)
    op_is_dd = (op_w_vis == DIAMOND_DUST)
    me_is_sprinkle = (w_vis == SPRINKLE)
    op_is_sprinkle = (op_w_vis == SPRINKLE)

    has_v14_me = _has_v14(x, g_me, ext_me)
    has_v14_op = _has_v14(x, g_opp, ext_op)
    me_eff_sk = _effective_skills_batch(x, g_me, sides, has_v14_me, is_sprinkle=me_is_sprinkle)
    op_eff_sk = _effective_skills_batch(x, g_opp, opp, has_v14_op, is_sprinkle=op_is_sprinkle)

    me = _fighter_v14(
        block, g_me, g_me, sides, np.ones(N), ext_me, allslots,
        is_dd=me_is_dd, is_sprinkle=me_is_sprinkle,
    )
    # P1-7: strict causal opponent HUD (hp/spirit/hits from delayed g_opp, zero speculative/future leak!)
    op = _fighter_v14(
        block, g_opp, g_opp, opp, ofc_ * face, ext_op, allslots & opp_known[:, None],
        is_dd=op_is_dd, is_sprinkle=op_is_sprinkle,
    ) * opp_known[:, None]

    pframe = np.zeros((N, 2), dtype=np.int64)
    pframe[rows, sides] = x.p_frame[g_me, sides]
    pframe[rows, opp] = x.p_frame[g_opp, opp]
    kn_me, kn_op = _knowledge_v14_batch(c, g_me, g_opp, sides, opp_known, ext_op, pframe, version=knowledge_version)

    self_num = np.concatenate((me, kn_me), 1)
    opp_num = np.concatenate((op, kn_op, opp_known[:, None].astype(np.float64)), 1)

    # 48-dim causal opponent profile at delayed g_opp
    opp_prof = _lookup_per_match_profile(block, g_opp, sides) * opp_known[:, None]

    # Relative + Self Guard-Crush Danger + HUD Round Stakes
    mx, my, mvx, mvy = (np.asarray(c.p_f32[g_me, sides, k], np.float64) for k in range(4))
    ox, oy, ovx, ovy = (np.asarray(c.p_f32[g_opp, opp, k], np.float64) for k in range(4))
    dx, dy = (ox - mx) * face, oy - my
    kk = opp_known.astype(np.float64)

    # Fix rel negative-spirit wraparound (osp > 1000 -> 0) and my_spirit wraparound; P1-7 causal g_opp for osp!
    msp = np.asarray(c.p_u16[g_me, sides, 4], np.float64)
    msp = np.where(msp > 1000, 0.0, msp)
    osp = np.asarray(c.p_u16[g_opp, opp, 4], np.float64)
    osp = np.where(osp > 1000, 0.0, osp)

    me_act = np.asarray(c.p_u16[g_me, sides, 0], np.int64)
    opp_act = np.asarray(c.p_u16[g_opp, opp, 0], np.int64)
    me_blocking = (me_act >= 150) & (me_act <= 166)
    opp_blocking = (opp_act >= 150) & (opp_act <= 166)

    my_crush_danger = ((msp < 250.0) & me_blocking).astype(np.float64)
    sunshower_danger = (
        active & (w_vis == SUN_SHOWER) & (
            me_blocking | (opp_known & (opp_act >= 300) & (opp_act < 400) & (np.abs(dx) < 320.0))
        )
    ).astype(np.float64)

    p1w = meta[:, 7].astype(np.float64)
    p2w = meta[:, 8].astype(np.float64)
    me_w = np.where(sides == 0, p1w, p2w)
    op_w = np.where(sides == 0, p2w, p1w)
    round_idx = np.clip(meta[:, 6].astype(np.float64), 0.0, 2.0) / 2.0

    geo_rel = np.stack((
        dx / X_MAX,
        dy / 1000.0,
        np.abs(dx) / X_MAX,
        np.hypot(dx, dy) / X_MAX,
        np.clip((ovx * ofc_ * face - mvx) / 16.0, -4, 4),
        np.clip((ovy - mvy) / 16.0, -4, 4),
        (np.sign(ox - mx) == face).astype(np.float64),
        (np.sign(mx - ox) == ofc_).astype(np.float64),
        np.zeros(N),
        (np.where(face > 0, X_MAX - ox, ox) / X_MAX if feature_variant == "v14.1"
         else np.minimum(ox, X_MAX - ox) / 640.0),
        np.zeros(N),
        np.ones(N),
        (osp < 200.0).astype(np.float64),
        ((osp < 250.0) & opp_blocking).astype(np.float64),
        np.clip(np.asarray(c.p_u16[g_me, sides, 8], np.float64) / 30.0, 0, 2),
        np.clip(np.asarray(c.p_u16[g_opp, opp, 8], np.float64) / 30.0, 0, 2),
        np.zeros(N),
        np.zeros(N),
        np.zeros(N),
        np.zeros(N),
        np.zeros(N),
        np.zeros(N),
        np.zeros(N),
    ), 1) * kk[:, None]
    # Self-visible & HUD-visible cols MUST NOT be zeroed when opp_known is False
    geo_rel[:, 8] = np.minimum(mx, X_MAX - mx) / 640.0
    geo_rel[:, 10] = np.where(face > 0, mx, X_MAX - mx) / X_MAX
    geo_rel[:, 11] = kk
    geo_rel[:, 16] = my_crush_danger
    geo_rel[:, 17] = sunshower_danger
    geo_rel[:, 18] = np.clip(me_w / 2.0, 0.0, 1.0)
    geo_rel[:, 19] = np.clip(op_w / 2.0, 0.0, 1.0)
    geo_rel[:, 20] = (me_w >= 1.0).astype(np.float64)
    geo_rel[:, 21] = (op_w >= 1.0).astype(np.float64)
    geo_rel[:, 22] = round_idx

    both = ext_me & ext_op
    fb = GEO.fighter_box_features(_fighter_boxes(block, g_me, sides), _fighter_boxes(block, g_opp, opp))
    fb = np.where(np.isin(np.arange(fb.shape[1]), [0, 1]), fb, np.clip(fb / 320.0, -1.0, 3.0)) * both[:, None]

    # Objects (own from g_me, enemy from g_opp)
    s_own, r_own = _gather(block, g_me, sides, ext_me)
    s_en, r_en = _gather(block, g_opp, opp, ext_op)
    samp = np.concatenate((s_own, s_en))
    orow = np.concatenate((r_own, r_en))
    own = np.concatenate((np.ones(len(s_own), dtype=bool), np.zeros(len(s_en), dtype=bool)))
    gsrc = np.concatenate((g_me[s_own], g_opp[s_en]))
    oside = np.where(own, sides[samp], opp[samp])
    v2 = (np.asarray(x.flags[gsrc], np.int64) & EXT_OBJ_V2) != 0
    raw = object_raw(block, orow, v2)
    rot_edges = object_rotation_edges_batch(x, orow)
    ochar = np.asarray(c.p_i8[gsrc, oside, 1], dtype=np.int64)
    oxyv = np.stack([np.asarray(getattr(x, "o_" + n)[orow], np.float64) for n in ("x", "y", "vx", "vy")], 1)
    of = {n: np.asarray(getattr(x, "o_" + n)[orow], np.int64) for n in OBJ_FIELDS}
    o_seq = np.asarray(x.o_sequence[orow], np.int64) if hasattr(x, "o_sequence") else None
    o_pose = np.asarray(x.o_pose[orow], np.int64) if hasattr(x, "o_pose") else None
    F_ctx, Fxy = _fctx_batch_v14(block, g_me, g_opp, sides, opp_known, me_eff_sk=me_eff_sk, op_eff_sk=op_eff_sk)
    me4 = np.stack((mx, my, mvx, mvy), 1)
    opp_xy = np.stack((ox, oy), 1)
    geo_full = GEO.object_geometry(raw, oxyv, me4[samp], face[samp]) if len(samp) else np.zeros((0, 10), np.float64)
    oedge_full = oriented_edge_batch(x, orow, samp, me4, raw, geo_full) if len(samp) else np.zeros(0, np.float64)
    st_v14 = _stores_v14(block)
    pre_kn4 = st_v14["obj_kn4"][orow] if (st_v14 is not None and "obj_kn4" in st_v14 and len(orow)) else None
    pre_act3 = st_v14["obj_act3"][orow] if (st_v14 is not None and "obj_act3" in st_v14 and len(orow)) else None
    radar_s, pools, own_sum = object_section_v14(
        of, raw, rot_edges, ochar, oxyv, samp, own, oside, F_ctx, Fxy, me4, face, N,
        drop_enemy_px=drop_enemy_px, persistent_pe="v14_all",
        opp_xy=opp_xy, opp_known=opp_known,
        pre_kn4=pre_kn4, pre_act3=pre_act3, o_seq=o_seq, o_pose=o_pose, o_oriented_edge=oedge_full,
    )

    if opp_prev_ok is None:
        opp_prev_ok = (g_opp - 1) >= block.match_start[block.match_of(g_opp)]
    opp_prev_ok = np.asarray(opp_prev_ok, dtype=bool)
    ovy_prev = np.asarray(c.p_f32[np.maximum(g_opp - 1, 0), opp, 3], np.float64)
    vert = vert_features(
        my, oy, ovy, ovy_prev, opp_prev_ok, g_me - g_opp,
        hurt_extent(x.p_hurt[g_me, sides], np.where(ext_me, x.p_n_hurt[g_me, sides], 0), my),
        hurt_extent(x.p_hurt[g_opp, opp], np.where(ext_op, x.p_n_hurt[g_opp, opp], 0), oy),
        both, kk,
    )
    rel = np.concatenate((geo_rel, fb, radar_s, vert, own_sum), 1)
    assert rel.shape[1] == REL_DIM_V14
    obj_e, obj_e_act, obj_e_mask, obj_b, obj_b_act, obj_b_mask = pools

    # Structured Cards:
    #   - Actor-fair: BOTH me_cards AND op_cards masked under Mountain Vapor (w == 11)
    #   - Actor-fair: op_cards read from DELAYED g_opp (NEVER g_me!)
    me_char = np.asarray(c.p_i8[g_me, sides, 1], np.int64)
    op_char = np.asarray(c.p_i8[g_opp, opp, 1], np.int64)
    me_costs, me_cards, mv_on_me = card_costs_at_v14(
        block, g_me, sides, ext_ok=ext_me, w_for_cloudy=w_vis, weather_actual=weather,
        aurora_mask=aurora_mask, mv_mask=mv_mask,
    )
    op_costs, op_cards, _ = card_costs_at_v14(
        block, g_opp, opp, ext_ok=ext_op, w_for_cloudy=w_vis, weather_actual=op_weather_delayed,
        aurora_mask=aurora_mask, mv_mask=mv_mask,
    )
    mv_on_op = ((weather == MOUNTAIN_VAPOR) | (op_weather_delayed == MOUNTAIN_VAPOR)) if mv_mask else np.zeros(N, dtype=bool)

    me_slots, ci_me, _ = _hand_slots_v14(
        me_cards, me_char, me_costs, me_eff_sk, ext_me,
        me_act, my, np.asarray(x.p_frame_flags[g_me, sides], np.int64),
        np.asarray(x.p_hitstop[g_me, sides], np.int64), mv_on_me, np.ones(N, dtype=bool),
        base_skills=x.p_skills[g_me, sides], feature_variant=feature_variant,
    )
    op_slots, ci_op, _ = _hand_slots_v14(
        op_cards, op_char, op_costs, op_eff_sk, ext_op,
        opp_act, oy, np.asarray(x.p_frame_flags[g_opp, opp], np.int64),
        np.asarray(x.p_hitstop[g_opp, opp], np.int64), mv_on_op, opp_known,
        base_skills=x.p_skills[g_opp, opp], feature_variant=feature_variant,
    )
    card_slots = np.concatenate((me_slots, op_slots), 1)   # [N, 10, 76]
    card_idx = np.concatenate((ci_me, ci_op), 1)           # [N, 10]

    # Card global [N, 16]: my/op gauge+count (clipped [0,1] per P0-10; op from g_opp!), HUD deck_rem/20, pub cards
    my_cg = np.clip(np.asarray(x.p_card_gauge[g_me, sides], np.float64) / 500.0, 0.0, 1.0) * ext_me
    my_cc = np.asarray(x.p_card_count[g_me, sides], np.float64)
    op_cg = np.clip(np.asarray(x.p_card_gauge[g_opp, opp], np.float64) / 500.0, 0.0, 1.0) * ext_op
    op_cc = np.asarray(x.p_card_count[g_opp, opp], np.float64)

    pub_me = _lookup_per_match_pub_cards(block, g_me, sides)
    pub_op = _lookup_per_match_pub_cards(block, g_opp, opp) * opp_known[:, None]

    has_deck_col = _x_v14_arr(x, "deck_remaining") is not None
    v14_me = has_v14_me & has_deck_col
    v14_op = has_v14_op & has_deck_col
    my_deck_rem = np.clip(_x_opt(x, "deck_remaining", g_me, sides) / 20.0, 0.0, 1.0) * v14_me
    op_deck_rem = np.clip(_x_opt(x, "deck_remaining", g_opp, opp) / 20.0, 0.0, 1.0) * v14_op

    has_used_col = _x_v14_arr(x, "hand_card_used") is not None
    v14_used_me = has_v14_me & has_used_col
    v14_used_op = has_v14_op & has_used_col
    my_used = np.where(v14_used_me, _x_opt(x, "hand_card_used", g_me, sides), pub_me[:, 0])
    op_used = np.where(v14_used_op, _x_opt(x, "hand_card_used", g_opp, opp), pub_op[:, 0]) * opp_known

    card_global = np.stack((
        my_cg,
        my_cc / 5.0 * ext_me,
        (1.0 - my_cg) * ext_me,
        (my_cc >= 5).astype(np.float64) * ext_me,
        op_cg,
        op_cc / 5.0 * ext_op,
        (1.0 - op_cg) * ext_op,
        (op_cc >= 5).astype(np.float64) * ext_op,
        my_deck_rem,
        op_deck_rem,
        np.clip(my_used / 20.0, 0.0, 2.0),
        np.clip(op_used / 20.0, 0.0, 2.0),
        np.clip(pub_op[:, 1] / 4.0, 0.0, 2.0),
        np.clip(pub_op[:, 2] / 8.0, 0.0, 2.0),
        np.clip(pub_me[:, 1] / 4.0, 0.0, 2.0),
        np.clip(pub_me[:, 3] / 4.0, 0.0, 2.0),
    ), 1)
    assert card_global.shape[1] == CARD_GLOBAL_DIM

    ids = np.stack((
        T.act_index(me_char, me_act),
        np.where(opp_known, T.act_index(op_char, opp_act), 0),
        me_char + 1,
        np.where(opp_known, op_char + 1, 0),
    ), 1).astype(np.int64)
    weather_ids = np.stack((
        np.where(active, np.clip(w_vis, 0, 21), 21) + 1,
        np.clip(disp, 0, 21) + 1,
    ), 1).astype(np.int64)

    f32_clean = lambda a: np.nan_to_num(np.asarray(a, np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    out = dict(
        self=f32_clean(self_num),
        opp=f32_clean(opp_num),
        rel=f32_clean(rel),
        card_slots=f32_clean(card_slots),
        card_global=f32_clean(card_global),
        weather=f32_clean(wx),
        opp_profile=f32_clean(opp_prof),
        ids=ids,
        card_idx=card_idx,
        weather_ids=weather_ids,
        obj_e=obj_e,
        obj_e_act=obj_e_act,
        obj_e_mask=obj_e_mask,
        obj_b=obj_b,
        obj_b_act=obj_b_act,
        obj_b_mask=obj_b_mask,
        ext_ok=ext_me.astype(np.float32),
    )

    if include_pend:
        pd = np.zeros((N, PEND_DIM), dtype=np.float32)
        pd[rows, pend_k_col(np.clip(K, 0, K_MAX))] = 1.0
        if pend is not None:
            pend = np.asarray(pend, dtype=np.int64)
            m_start = block.match_start[block.match_of(g_me)]
            cur_ms2 = (meta[:, 5] == 2)
            cur_r6, cur_r7, cur_r8 = meta[:, 6], meta[:, 7], meta[:, 8]
            for j in range(min(K_MAX, pend.shape[1])):
                on = K > j
                # P0-3: zero pre-flip pending slots (decided at g_me - (K - j) under opposite facing in same round)
                age = np.maximum(K - j, 1)
                g_dec = np.maximum(g_me - age, m_start)
                m_dec = np.asarray(c.frame_meta[g_dec], dtype=np.int64)
                same_seg = (
                    (g_me - age >= m_start)
                    & ((m_dec[:, 5] == 2) == cur_ms2)
                    & (m_dec[:, 6] == cur_r6)
                    & (m_dec[:, 7] == cur_r7)
                    & (m_dec[:, 8] == cur_r8)
                )
                dec_face = np.where(np.asarray(c.p_i8[g_dec, sides, 0]) < 0, -1.0, 1.0)
                pre_flip = same_seg & (dec_face != face)
                keep = on & ~pre_flip
                if keep.any():
                    d, b = ego_key(pend[:, j, 0], pend[:, j, 1], pend[:, j, 2], face)
                    col = pend_slot_col(j)
                    pd[keep, col + d[keep]] = 1.0
                    pd[keep, col + 9 : col + 15] = b[keep]
        out["pend"] = pd

    if include_slow_evt:
        out["slow_evt"] = _slow_evt_batch(block, g_me, g_opp, sides, opp_known, opp_prev_ok=opp_prev_ok)

    return out


# ---- Public Entry Points: Actor-Fair vs CTDE Critic -----------------------------------------------------------

def assemble_v14(
    block,
    g_me,
    sides,
    g_opp=None,
    ready=None,
    K=None,
    pend=None,
    ext_drop=None,
    knowledge_version=None,
    weather_override=None,
    drop_enemy_px=None,
    opp_prev_ok=None,
    feature_variant: str = "v14.0",
):
    """Assemble strictly Actor-fair V14 observation dict (ZERO CTDE leakage, dual-hand MV mask, delayed op_cards)."""
    return _assemble_core(
        block, g_me, sides, g_opp, ready, K, pend, ext_drop,
        knowledge_version, weather_override, drop_enemy_px, opp_prev_ok,
        mv_mask=True,
        aurora_mask=AURORA_MASK,
        include_pend=True,
        include_slow_evt=True, feature_variant=feature_variant,
    )


def _ctde_priv_for_side(x, g, s, ok) -> np.ndarray:
    """float64 [N, 13]: CTDE-only ExtPlayerV14 timers for one fighter (ZERO Actor access!)."""
    N = len(g)
    okf = ok.astype(np.float64)
    scu = _x_v14_arr(x, "skill_cancels_used")
    if scu is not None:
        scu_arr = (np.asarray(scu[g, s], dtype=np.float64) != 0.0).astype(np.float64) * okf[:, None]
    else:
        scu_arr = np.zeros((N, 5), dtype=np.float64)
    return np.concatenate((
        np.stack((
            np.clip(_x_opt(x, "melee_invul_timer", g, s) / 60.0, 0.0, 3.0) * okf,
            np.clip(_x_opt(x, "grab_invul_timer", g, s) / 60.0, 0.0, 3.0) * okf,
            np.clip(_x_opt(x, "projectile_invul_timer", g, s) / 60.0, 0.0, 3.0) * okf,
            np.clip(_x_opt(x, "superarmor_damage_taken", g, s) / 2000.0, 0.0, 3.0) * okf,
            np.clip(_x_opt(x, "skill_cancel_count", g, s) / 5.0, 0.0, 2.0) * okf,
        ), 1),
        scu_arr,
        np.stack((
            np.clip(_x_opt(x, "river_mist_counter", g, s) / 300.0, -2.0, 2.0) * okf,
            np.clip(_x_opt(x, "river_mist_speed", g, s) / 16.0, -2.0, 2.0) * okf,
            np.clip(_x_opt(x, "spell_stop_counter", g, s) / 60.0, 0.0, 3.0) * okf,
        ), 1),
    ), 1)


def assemble_critic_v14(
    block,
    g_me,
    sides,
    ext_drop=None,
    knowledge_version=None,
    weather_override=None,
    feature_variant: str = "v14.0",
):
    """Assemble lag=0 CTDE Critic-only observation dict (UNMASKED MV/Aurora + lag=0 objects + `c_priv [N, 26]`).
    NEVER merge into the Actor dict!"""
    g_me = np.asarray(g_me, dtype=np.int64)
    N = len(g_me)
    sides = np.asarray(sides, dtype=np.int64)
    opp = 1 - sides
    drop = np.zeros(N, dtype=bool) if ext_drop is None else np.asarray(ext_drop, dtype=bool)
    ext_ok = _has_v14(block.x, g_me, np.asarray(block.x.ok[g_me], dtype=bool) & ~drop)

    out = _assemble_core(
        block, g_me, sides, g_opp=g_me, ready=np.ones(N, dtype=bool),
        K=np.zeros(N, dtype=np.int64), pend=None, ext_drop=drop,
        knowledge_version=knowledge_version, weather_override=weather_override,
        drop_enemy_px=None, opp_prev_ok=None,
        mv_mask=False,
        aurora_mask=False,
        include_pend=False,
        include_slow_evt=False, feature_variant=feature_variant,
    )
    c_priv = np.concatenate((
        _ctde_priv_for_side(block.x, g_me, sides, ext_ok),
        _ctde_priv_for_side(block.x, g_me, opp, ext_ok),
    ), 1).astype(np.float32)
    assert c_priv.shape == (N, C_PRIV_DIM)
    out["c_priv"] = c_priv

    # Round boundary indicator [N, 1] for cross-round Critic GRU(256)
    c = block.cache
    m_start = block.match_start[block.match_of(g_me)]
    has_prev = g_me > m_start
    g_p = np.maximum(g_me - 1, 0)
    m_cur = np.asarray(c.frame_meta[g_me], dtype=np.int64)
    m_prv = np.asarray(c.frame_meta[g_p], dtype=np.int64)
    rb = (~has_prev) | (
        (m_cur[:, 6] != m_prv[:, 6])
        | (m_cur[:, 7] != m_prv[:, 7])
        | (m_cur[:, 8] != m_prv[:, 8])
        | ((m_prv[:, 5] != 2) & (m_cur[:, 5] == 2))
    )
    out["round_boundary"] = rb.astype(np.float32)[:, None]
    return out
