"""Single-frame (live) V14 input assembly: exact numerical parity with `assemble_v14` at <= 0.85 ms p50 CPU.

Pure-Python hot path optimizations:
  - Uses `kn.fighter_rows_v14()`, `kn.action_matrix` flat row slices, and O(1) dict/table lookup for
    object knowledge, object activation, object action IDs, card rows/semantics, and trigger rule pre-filtering.
  - Uses `GEO.fighter_box_features_one()` and pure-Python scalar vertical aim (zero tiny numpy allocations).
  - Single-pass object_section writing directly into preallocated/compact buffers with zero `nan_to_num` overhead.
  - Strict Actor vs CTDE Critic separation:
      * `lv.features(side, lag, K, pending, ...)` -> Actor-fair dict ONLY (dual-hand MV mask, delayed op_cards,
        Aurora mask, 48-dim causal `OpponentProfileV14`, `slow_evt`, ZERO CTDE fields).
      * `lv.critic_features(side, ...)` -> lag=0 CTDE Critic dict (UNMASKED MV/Aurora, lag=0 objects,
        `c_priv [1, 26]`, `round_boundary [1, 1]`).
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np

from . import assemble_v14 as A
from . import card_legality_v14 as CL14
from . import object_triggers as OT
from . import persistent_pe as PPE
from . import tables_v14 as T
from . import tail4 as T4
from .env import DIR
from .features_v13 import flags as FL
from .features_v13 import geometry as GEO
from .features_v13 import threat as TH
from .features_v13 import triggers as TRG
from .game_knowledge import KB_PER_FIGHTER_V14, N_ACTIONS, NA, knowledge
from .object_triggers import FC_ACT, FC_DIM, FC_FRAME, FC_LV0, FC_TS, FC_VIS, TS_MAX
from .opponent_profile_v14 import OPP_PROFILE_DIM, LiveOpponentProfileV14
from .protocol import EXT_OBJ_V2
from .weather_table import (
    AURORA,
    CLEAR,
    CLOUDY,
    MOUNTAIN_VAPOR,
    SUN_SHOWER,
    weather_features_v14_one,
)

_X = A.X_MAX
_BODY_DY = GEO.BODY_DY
_ETA_NONE = GEO.ETA_NONE
_EDGE_EMPTY = TH.EDGE_EMPTY
_SPEC_NEAR = TH.SPEC_RADAR_V14["near_px"]
_SPEC_ABOVE = TH.SPEC_RADAR_V14["above_px"]
_SPEC_ABOVE_DX = TH.SPEC_RADAR_V14["above_dx"]
_CT_INDEX = TH._CT_INDEX
_FLAG_BITS = FL.FLAG_BITS
_ZERO_FIGHTER_V14 = [0.0] * A.FIGHTER_DIM_V14
_ZERO_KN_V14 = [0.0] * (NA + KB_PER_FIGHTER_V14)
_ZERO_PROF = (0.0,) * OPP_PROFILE_DIM
_ZERO_CARD_SEM = (0.0,) * A.CARD_STATIC_DIM
_ZERO_CARD_SLOT = [0.0] * A.CARD_SLOT_DIM
_ZERO_FIGHTER_BOX = [0.0] * len(GEO.FIGHTER_BOX_COLS)
_DIR_TO_IDX = {d: i for i, d in enumerate(DIR)}
_PEND_K_COL = tuple(int(A.pend_k_col(k)) for k in range(A.K_MAX + 1))
_PEND_SLOT_COL = tuple(int(A.pend_slot_col(j)) for j in range(A.K_MAX))

# Precomputed O(1) Python lookup tables for single-pass object hot path
_ACT_MAP = None
_ACT_GLOBAL_P = 0.0
_KN_OBJ_MAPS = {}
_TR_V14_CACHE = None
_MOTION_OH_PY = tuple(
    tuple(tuple(float(v) for v in A.SKILL_SLOT_MOTION_OH[c, sl].tolist()) for sl in range(5))
    for c in range(20)
)
_ZERO_MOTION5 = (0.0, 0.0, 0.0, 0.0, 0.0)
_CARD_SLOT_PY = T.CARD_SLOT_V14.tolist()
_CARD_VAR_PY = T.CARD_VARIANT_V14.tolist()
_CARD_COST_PY = T.CARD_COST_V14.tolist()
_CARD_KIND_PY = T.CARD_KIND_V14.tolist()
_CARD_GUARD_PY = T.CARD_USABLE_IN_GUARD_V14.tolist()
_CARD_INVUL_PY = T.CARD_INVINCIBLE_V14.tolist()
_CARD_AIR_PY = T.CARD_HAS_AIR_ACT_V14.tolist()
_CARD_GND_PY = T.CARD_HAS_GROUND_ACT_V14.tolist()
_CARD_REV_PY = T.CARD_IS_REVERSAL_V14.tolist()
_WU_SET = frozenset((97, 98, 99, 197, 198, 199))
_SOFT_KD_SET = frozenset((97, 98))
_HARD_KD_SET = frozenset((88, 89))
_GRABBED_SET = frozenset(range(100, 115))
_SPRINKLE = A.SPRINKLE
_DIAMOND_DUST = A.DIAMOND_DUST


def _ensure_obj_tables(kn):
    global _ACT_MAP, _ACT_GLOBAL_P, _TR_V14_CACHE
    if _ACT_MAP is None:
        from .object_activation import activation_table
        T._obj_act_dict()
        tab = activation_table()
        _ACT_GLOBAL_P = float(min(max(tab.global_p_hit, 0.0), 1.0))
        _ACT_MAP = {
            int(k): (
                float(min(max(ph, 0.0), 1.0)),
                float(p50),
                float(p90),
                bool(cd),
            )
            for k, ph, p50, p90, cd in zip(
                tab.keys.tolist(), tab.p_hit.tolist(), tab.p50.tolist(), tab.p90.tolist(), tab.countdown.tolist()
            )
        }
    if _TR_V14_CACHE is None:
        from .object_triggers import trigger_rules_v14
        tr = trigger_rules_v14()
        _TR_V14_CACHE = (tr, frozenset(tr.rule_keys.tolist()))
    kn_id = id(kn)
    kn_fast = _KN_OBJ_MAPS.get(kn_id)
    if kn_fast is None:
        gkeys = kn._gkeys.tolist()
        ginfo = kn._g_info.tolist()
        gcode = kn._g_code.tolist()
        melee_set = getattr(kn, "_obj_melee_ever_set", None)
        pat_has_atk = (kn.action_matrix[:, 4] > 0.5).tolist()
        kn_fast = (dict(zip(gkeys, (tuple(row) for row in ginfo))), gcode, melee_set, pat_has_atk)
        _KN_OBJ_MAPS[kn_id] = kn_fast
    return _ACT_MAP, _ACT_GLOBAL_P, kn_fast, _TR_V14_CACHE


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _fin(v: float) -> float:
    return v if math.isfinite(v) else 0.0


def _lg(v: float) -> float:
    return math.log1p(v if v > 0.0 else 0.0) / 4.0


def _i8(v: int) -> int:
    return ((int(v) + 128) & 0xFF) - 128


def _u16(v: int) -> int:
    return int(v) & 0xFFFF


def _i16(v: int) -> int:
    return ((int(v) + 32768) & 0xFFFF) - 32768


def slot_levels_one(sk, char: int) -> list[int]:
    ns = 5 if char == 4 else 4
    out = []
    for slot in range(5):
        best = 0
        for var in range(3):
            sid = var * ns + slot
            if slot < ns and sid < 16:
                v = sk[sid]
                if v != 0xFF and v > best:
                    best = v
        out.append(4 if best > 4 else best)
    return out


def _effective_skills_one(sk, v14_p, is_sprinkle: bool = False):
    """Merge +0x6C4 `skills` with +0x6A4 `skill_levels_raw` and Sprinkle (`w_vis==9`) Lv4 fallback, keeping 0xFF."""
    raw = getattr(v14_p, "skill_levels_raw", None) if v14_p is not None else None
    if raw is None and not is_sprinkle:
        return sk
    out = [0xFF] * 16
    for i in range(16):
        v = sk[i]
        if v != 0xFF:
            if is_sprinkle:
                out[i] = 4
            else:
                b = 4 if v > 4 else v
                rv = raw[i]
                r = (4 if rv > 4 else rv) if (0 <= rv < 0x80) else 0
                out[i] = b if b >= r else r
    return out


# ---- Incremental public card usage tracker (matches assemble_v14.public_card_usage_sequence identically) ------

class _PublicCardTracker:
    __slots__ = ("prev_vis", "prev_hand", "totals", "_snap")

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev_vis = [False, False]
        self.prev_hand = [None, None]
        self.totals = [[0, 0, 0, 0], [0, 0, 0, 0]]
        self._snap = None

    def push(self, frame) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
        self._snap = (
            list(self.prev_vis),
            [list(h) if h is not None else None for h in self.prev_hand],
            [list(t) for t in self.totals],
        )
        vis = (int(frame.match_state) == 2) and (int(frame.weather) != MOUNTAIN_VAPOR)
        for s in (0, 1):
            p = frame.players[s]
            cur = [int(c) for c in p.cards if 0 <= int(c) < T.NO_CARD]
            if vis and self.prev_vis[s]:
                rem = list(cur)
                ch = int(p.character)
                tot = self.totals[s]
                for cid in self.prev_hand[s]:
                    try:
                        rem.remove(cid)
                    except ValueError:
                        tot[0] += 1
                        row = T.card_row(ch, cid)
                        if cid in (0, 12, 13) or (row > 0 and (_CARD_GUARD_PY[row] or _CARD_INVUL_PY[row])):
                            tot[1] += 1
                        if cid >= 100:
                            tot[2] += 1
                        if cid >= 200 and row > 0 and _CARD_COST_PY[row] >= 3:
                            tot[3] += 1
            self.prev_vis[s] = vis
            self.prev_hand[s] = cur if vis else None
        return (tuple(self.totals[0]), tuple(self.totals[1]))

    def clone_state(self):
        return (
            list(self.prev_vis),
            [list(h) if h is not None else None for h in self.prev_hand],
            [list(t) for t in self.totals],
        )

    def restore_state(self, snap):
        pv, ph, tot = snap
        self.prev_vis = list(pv)
        self.prev_hand = [list(h) if h is not None else None for h in ph]
        self.totals = [list(t) for t in tot]
        self._snap = None

    def replace_last(self, frame):
        if self._snap is not None:
            self.restore_state(self._snap)
        return self.push(frame)


# ---- Pure-Python fighter, card, vert, and single-pass object builders -----------------------------------------

def fighter_row_v14(
    p, hp: int, sp_raw: int, face_ego: float, e, ok: bool, v14_p, objs=(),
    *, is_dd: bool = False, is_sprinkle: bool = False,
) -> list[float]:
    """Exact pure-Python twin of `assemble_v14._fighter_v14` (116 floats, ZERO CTDE fields)."""
    sp_u = _u16(sp_raw)
    sp = 0.0 if sp_u > 1000 else float(sp_u)
    untech = float(_u16(p.untech))
    act = _u16(p.action)

    out = [
        _fin(p.x / _X),
        _fin(p.y / 1000.0),
        _clip(_fin(p.vx) * face_ego / 16.0, -4.0, 4.0),
        _clip(_fin(p.vy) / 16.0, -4.0, 4.0),
        _i16(hp) / 10000.0,
        sp / 1000.0,
        _u16(p.max_spirit) / 1000.0,
        _clip(_u16(p.spirit_regen_delay) / 120.0, 0.0, 2.0),
        _clip(_u16(p.time_with_broken_orb) / 4800.0, 0.0, 1.5),
        1.0 if untech >= 16384.0 else 0.0,
        (200.0 if untech > 200.0 else untech) / 200.0,
        _clip(_u16(p.limit) / 100.0, 0.0, 2.0),
        _clip(float(_u16(p.air)), 0.0, 3.0),
        _clip(_i16(p.flight) / 300.0, -2.0, 2.0),
        _clip(_i16(p.graze_timer) / 2.0, 0.0, 2.0),
        _clip(float(_i8(p.graze_frame)), 0.0, 1.0),
        _clip(_i8(p.ground_dash_count) / 5.0, 0.0, 2.0),
        _clip(_u16(p.hits) / 50.0, 0.0, 2.0),
        _clip(_u16(p.damage) / 10000.0, 0.0, 2.0),
    ]

    is_soft_kd_b = act in _SOFT_KD_SET
    is_soft_kd = 1.0 if is_soft_kd_b else 0.0
    is_hard_kd = 1.0 if ((act in _HARD_KD_SET) or (is_soft_kd_b and (untech >= 16384.0 or is_dd))) else 0.0
    is_grabbed = 1.0 if (100 <= act <= 114) else 0.0

    if not ok or e is None:
        # 22 ext + 8 corr + 16 lv + 16 av + 5 slots + 12 af + 3 hurt = 82 zeros
        out.extend([0.0] * 82)
        out.append(is_soft_kd)
        out.append(is_hard_kd)
        out.append(is_grabbed)
        out.extend([0.0] * 12)  # 8 fair ExtPlayerV14 + 4 tail4_v14
        return out

    out.extend((
        1.0,
        _clip(e.frame / 120.0, 0.0, 2.0),
        _clip(e.hitstop / 30.0, 0.0, 2.0),
        e.n_attack / 5.0,
        e.n_hurt / 5.0,
        _clip(e.time_stop / 120.0, 0.0, 2.0),
        e.card_count / 5.0,
        _clip(e.card_gauge / 500.0, 0.0, 1.0),
        _clip(_fin(float(e.combo_rate)), 0.0, 2.0),
        _clip(e.combo_limit / 100.0, 0.0, 3.0),
        _clip(_fin(float(e.speed_power)), 0.0, 3.0),
        _clip(_fin(float(e.attack_power)), 0.0, 3.0),
        _clip(_fin(float(e.defense_power)), 0.0, 3.0),
        _clip(e.sor_timer / 600.0, -1.0, 2.0),
        _clip(e.heal_timer / 600.0, -1.0, 2.0),
        _lg(float(e.grimoires)),
        _lg(float(e.fans)),
        _lg(_fin(float(e.dolls))),
        _lg(_fin(float(e.rod))),
        _lg(float(e.dragon_star)),
        _lg(float(e.drops)),
        _lg(float(e.drop_timer)),
    ))
    corr = int(e.correction)
    out.extend(float((corr >> i) & 1) for i in range(8))

    sk = _effective_skills_one(e.skills, v14_p, is_sprinkle=is_sprinkle)
    ch = int(p.character)
    ns = 5 if ch == 4 else 4
    lim3 = 3 * ns
    lv = [0.0] * 16
    av = [0.0] * 16
    for i in range(16):
        if i < lim3:
            v = sk[i]
            if v != 0xFF:
                av[i] = 1.0
                lv[i] = (4 if v > 4 else v) / 4.0
    out.extend(lv)
    out.extend(av)
    slvs = slot_levels_one(sk, ch)
    out.extend(v / 4.0 for v in slvs)

    out.extend(FL.attack_flag_features_one(e.attack_flags))

    nh = e.n_hurt if e.n_hurt < 5 else 5
    if nh > 0:
        # P0-6: normalize rotated hurt box min/max(l, r) and min/max(t, b) so hurt_h >= 0 always!
        hb = e.hurt
        b0 = hb[0]
        l0, t0, r0, bm0 = float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3])
        hl, hr = (l0, r0) if l0 <= r0 else (r0, l0)
        ht, hbm = (t0, bm0) if t0 <= bm0 else (bm0, t0)
        for i in range(1, nh):
            bi = hb[i]
            li, ti, ri, bmi = float(bi[0]), float(bi[1]), float(bi[2]), float(bi[3])
            if li > ri:
                li, ri = ri, li
            if ti > bmi:
                ti, bmi = bmi, ti
            if li < hl: hl = li
            if ti < ht: ht = ti
            if ri > hr: hr = ri
            if bmi > hbm: hbm = bmi
        out.extend(((hr - hl) / 128.0, (hbm - ht) / 128.0, (-ht - float(p.y)) / 256.0))
    else:
        out.extend((0.0, 0.0, 0.0))

    # KD-type + grabbed (P0-10)
    out.append(is_soft_kd)
    out.append(is_hard_kd)
    out.append(is_grabbed)

    # Actor-fair ExtPlayerV14 fields (ZERO CTDE-only fields!)
    if v14_p is not None:
        out.extend((
            1.0 if v14_p.has_spotlight else 0.0,
            _clip(float(v14_p.confusion_timer) / 300.0, 0.0, 2.0),
            _clip(_fin(float(v14_p.magic_potion_timer)) / 600.0, 0.0, 2.0),
            _clip(float(v14_p.stopwatch_timer) / 300.0, 0.0, 2.0),
            1.0 if getattr(v14_p, "charged_attack", 0) else 0.0,
            _clip(float(getattr(v14_p, "red_hp", 0)) / 10000.0, 0.0, 1.0),
            _clip(_fin(float(getattr(v14_p, "flight_speed", 0.0))) / 20.0, -2.0, 2.0),
            _clip(_fin(float(getattr(v14_p, "flight_angle", 0.0))) / 180.0, -2.0, 2.0),
        ))
    else:
        out.extend((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    # tail4_v14
    out.extend(T4.live_v14(ch, e, objs))
    return out


def _hand_slots_one(
    cards,
    char: int,
    e,
    ext_ok: bool,
    act: int,
    y: float,
    w_vis: int,
    mv_active: bool,
    known: bool,
    v14_p=None,
    is_sprinkle: bool = False,
    feature_variant: str = "v14.0",
):
    """Build (5 rows of length CARD_SLOT_DIM=76, 5 card_idx ints) for one fighter in pure Python."""
    if not known:
        return ([_ZERO_CARD_SLOT] * 5, [0, 0, 0, 0, 0])

    raw_valid = [int(c) < T.NO_CARD for c in cards]
    n_cards = sum(raw_valid)
    sk_base = e.skills if (ext_ok and e is not None) else None
    sk_eff = _effective_skills_one(sk_base, v14_p, is_sprinkle=is_sprinkle) if sk_base is not None else None
    slvs = slot_levels_one(sk_eff, char) if sk_eff is not None else (0, 0, 0, 0, 0)
    ns = 5 if char == 4 else 4
    ch_clip = 0 if char < 0 else (19 if char > 19 else char)
    motion_ch = _MOTION_OH_PY[ch_clip]

    ff_i = int(e.frame_flags) if (ext_ok and e is not None) else 0
    hs_i = int(e.hitstop) if (ext_ok and e is not None) else 0
    is_cloudy = (w_vis == CLOUDY)
    card_costs_ext = e.card_cost if (ext_ok and e is not None) else None

    if mv_active:
        u0 = CL14.card_legality_hand_one(act, y, ff_i, hs_i, ext_ok, cards, (0, 0, 0, 0, 0), raw_valid, True)[0] if raw_valid[0] else False
        rows = []
        for k in range(5):
            if not raw_valid[k]:
                rows.append(_ZERO_CARD_SLOT)
            else:
                row = [0.0] * A.CARD_SLOT_DIM
                row[A.CARD_STATIC_DIM] = 1.0
                row[A.CARD_STATIC_DIM + 2] = 1.0
                row[A.CARD_STATIC_DIM + 12] = 1.0
                if k == 0 and u0:
                    row[A.CARD_STATIC_DIM + 13] = 1.0
                rows.append(row)
        return rows, [0, 0, 0, 0, 0]

    rows = []
    cidx_out = [0, 0, 0, 0, 0]
    aff_list = [False, False, False, False, False]
    for k in range(5):
        if not raw_valid[k]:
            rows.append(_ZERO_CARD_SLOT)
            continue
        cid = int(cards[k])
        ci = T.card_row(char, cid)
        cidx_out[k] = ci
        sem = T.card_sem_tuple_for_variant(ci, feature_variant)

        t_cost = _CARD_COST_PY[ci]
        base = int(card_costs_ext[k]) if card_costs_ext is not None else t_cost
        if base >= T.NO_CARD:
            base = t_cost
        if cid == 12:
            base = 0
        if is_cloudy and cid >= 200 and base > 1:
            base -= 1
        cs = 0 if base < 0 else (5 if base > 5 else base)
        aff = cs <= n_cards
        aff_list[k] = aff

        slot_i = _CARD_SLOT_PY[ci]
        var_i = _CARD_VAR_PY[ci]
        kind_i = _CARD_KIND_PY[ci]
        is_skill = (kind_i == 1) and (slot_i >= 0) and (var_i >= 0)

        same_up = 0.0
        var_rep = 0.0
        cur_slv = 0.0
        lv4_cap = 0.0
        if is_skill and sk_base is not None:
            sid = var_i * ns + slot_i
            if sid < 0: sid = 0
            elif sid > 15: sid = 15
            sk_val = sk_base[sid]
            cur_slv = slvs[slot_i if slot_i < 5 else 4] / 4.0
            if sk_val != 0xFF:
                if sk_val < 4:
                    same_up = 1.0
                else:
                    lv4_cap = 1.0
            else:
                var_rep = 1.0

        m_oh = motion_ch[slot_i if slot_i < 5 else 4] if is_skill else _ZERO_MOTION5
        rows.append([
            *sem,
            1.0,
            cs / 5.0,
            1.0 if aff else 0.0,
            same_up,
            var_rep,
            cur_slv,
            lv4_cap,
            *m_oh,
            0.0,
            0.0,
        ])
    usable_vec = CL14.card_legality_hand_one(act, y, ff_i, hs_i, ext_ok, cards, cidx_out, aff_list, False)
    u_col = A.CARD_STATIC_DIM + 13
    for k in range(5):
        if usable_vec[k]:
            rows[k][u_col] = 1.0
    return rows, cidx_out


def _hurt_extent_one(e, ok: bool, y: float):
    if ok and e is not None and e.n_hurt > 0:
        nh = e.n_hurt if e.n_hurt < 5 else 5
        hb = e.hurt
        t0, b0 = float(hb[0][1]), float(hb[0][3])
        if t0 > b0:
            t0, b0 = b0, t0
        top = -t0
        bot = -b0
        for i in range(1, nh):
            ti, bi = float(hb[i][1]), float(hb[i][3])
            if ti > bi:
                ti, bi = bi, ti
            wt = -ti
            wb = -bi
            if wt > top: top = wt
            if wb < bot: bot = wb
        return top, bot, 0.5 * (top + bot), True
    top = y + A.STAND_BOX_H
    return top, y, 0.5 * (top + y), False


def _vert_features_one(my: float, oy: float, ovy: float, ovy_prev: float, prev_ok: bool, lag: int,
                       mh, oh, ext_both: bool, kk: float) -> list[float]:
    inv_s = 1.0 / A.VERT_SCALE
    clip_v = A.VERT_CLIP
    mt, mb, mc, mhas = mh
    ot, ob, oc, ohas = oh
    ok = ext_both and mhas and ohas
    g = _clip(ovy - ovy_prev, -1.0, 0.0) if prev_ok else 0.0
    t1 = float(lag)
    t2 = float(lag + A.VERT_HORIZON)
    p1 = oy + t1 * ovy + g * t1 * (t1 + 1.0) * 0.5
    if p1 < 0.0: p1 = 0.0
    p2 = oy + t2 * ovy + g * t2 * (t2 + 1.0) * 0.5
    if p2 < 0.0: p2 = 0.0
    dy = oy - my
    if kk == 0.0:
        return [0.0, 0.0, 1.0 if my > 0.0 else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return [
        _clip(dy * inv_s, -clip_v, clip_v),
        min(abs(dy) * inv_s, clip_v),
        1.0 if my > 0.0 else 0.0,
        1.0 if oy > 0.0 else 0.0,
        _clip((oc - mc) * inv_s, -clip_v, clip_v),
        _clip((ot - my) * inv_s, -clip_v, clip_v),
        _clip((ob - my) * inv_s, -clip_v, clip_v),
        1.0 if ok else 0.0,
        _clip((p1 - my) * inv_s, -clip_v, clip_v),
        _clip((p2 - my) * inv_s, -clip_v, clip_v),
    ]


def _object_section_one(
    own_objs,
    own_v2: bool,
    own_char: int,
    en_objs,
    en_v2: bool,
    en_char: int,
    side: int,
    me_x: float,
    me_y: float,
    me_vx: float,
    me_vy: float,
    face: float,
    opp_x: float,
    opp_y: float,
    f_now,
    f_old,
    e_now,
    e_old,
    opp_known: bool,
    kn,
    *,
    radar_only: bool = False,
    me_is_sprinkle: bool = False,
    op_is_sprinkle: bool = False,
    object_stats=None,
):
    """Ultra-fast single-pass pure-Python object encoder matching `assemble_v14.object_section_v14` bit-for-bit."""
    # Diagnostics only. Neither feature schema nor output tuple changes.
    if object_stats is not None:
        object_stats.update(e_candidates=0, e_clipped=0, e_to_b_candidates=0, e_to_b=0,
                            b_candidates=0, b_clipped=0)
    act_map, act_gp, (kn_gmap, kn_codes, kn_melee_set, kn_pat_has_atk), (tr, tr_rkeys) = _ensure_obj_tables(kn)
    obj_act_get = T._obj_act_dict().get
    frog_id = T.OBJ_ACT_FROZEN_FROG
    catfish_id = T.OBJ_ACT_CATFISH
    n_actions = N_ACTIONS
    opp = 1 - side
    py_body = me_y + _BODY_DY
    opp_y_body = opp_y + _BODY_DY
    inv_x = 1.0 / _X

    # Radar accumulator (40 floats = 8 cells x (edge, eta, hi_unblk, lo_crush, count))
    radar = [
        _EDGE_EMPTY, _ETA_NONE, 0.0, 0.0, 0.0,
        _EDGE_EMPTY, _ETA_NONE, 0.0, 0.0, 0.0,
        _EDGE_EMPTY, _ETA_NONE, 0.0, 0.0, 0.0,
        _EDGE_EMPTY, _ETA_NONE, 0.0, 0.0, 0.0,
        _EDGE_EMPTY, _ETA_NONE, 0.0, 0.0, 0.0,
        _EDGE_EMPTY, _ETA_NONE, 0.0, 0.0, 0.0,
        _EDGE_EMPTY, _ETA_NONE, 0.0, 0.0, 0.0,
        _EDGE_EMPTY, _ETA_NONE, 0.0, 0.0, 0.0,
    ]

    if not own_objs and not en_objs:
        # Scale empty radar (edge -> 0, eta -> 0, hi_unblk -> 0, lo_crush -> 0, count -> 0)
        return (
            [0.0] * 40,
            [0.0, 0.0, 0.0, 0.0, 0.0],
            np.zeros((1, A.E_ENEMY, A.OBJ_DIM), dtype=np.float32),
            np.zeros((1, A.E_ENEMY), dtype=np.int64),
            np.zeros((1, A.E_ENEMY), dtype=bool),
            np.zeros((1, A.E_BACK, A.OBJ_DIM), dtype=np.float32),
            np.zeros((1, A.E_BACK), dtype=np.int64),
            np.zeros((1, A.E_BACK), dtype=bool),
        )

    # Single pass across (own_objs, en_objs)
    toks = []
    meta_rows = []  # (idx, own_bool, active_int, na, nh, hp, ff, af, ochar, oact, oimg, ofr, ct, lim, live, kn2, kn3, act_dorm, edge, oact_id, odist, odist_sort)
    trig_cands = []  # (idx, oside, raw_object_tuple, ox, oy)
    hypot = math.hypot
    log1p = math.log1p
    isfinite = math.isfinite
    kn_gmap_get = kn_gmap.get
    act_map_get = act_map.get
    ct_idx_get = _CT_INDEX.get
    body_dy = _BODY_DY
    eta_none = _ETA_NONE
    spec_near = _SPEC_NEAR
    spec_above = _SPEC_ABOVE
    spec_above_dx = _SPEC_ABOVE_DX
    pt_quad_dist = A.pt_to_quad_dist_one
    my_scr_y = -py_body
    inv_128 = 1.0 / 128.0
    inv_250 = 1.0 / 250.0
    inv_32 = 1.0 / 32.0
    inv_60 = 1.0 / 60.0
    inv_30 = 1.0 / 30.0
    inv_360 = 1.0 / 360.0
    inv_1000 = 0.001
    inv_8 = 0.125
    inv_5 = 0.2
    toks_append = toks.append
    meta_append = meta_rows.append
    trig_append = trig_cands.append

    groups = []
    if own_objs:
        groups.append((own_objs, True, own_v2, own_char, side))
    if en_objs:
        groups.append((en_objs, False, en_v2, en_char, opp))

    for objs, is_own, is_v2, ochar, oside in groups:
        for eo in objs:
            na = int(eo.n_attack)
            if na < 0: na = 0
            na_c = na if na < 5 else 5
            active_i = 1 if eo.active else 0
            coll = int(eo.collision_type) if is_v2 else -1
            lim = int(eo.collision_limit) if is_v2 else -1
            odir = int(eo.direction)
            sgn = 1.0 if odir > 0 else (-1.0 if odir < 0 else 0.0)

            # Combined box_union + longest rotation edge + exact oriented_edge in ONE loop!
            has_rot = 0
            bl = bt = br = bb = 0
            rot_ex = rot_ey = 0
            oedge_min = 1e30
            if na_c > 0:
                boxes = eo.attack
                rb = eo.attack_rot_box
                arot = int(eo.attack_rot)
                nb_a = len(boxes)
                if na_c > nb_a: na_c = nb_a
                if na_c > 0:
                    k_r = 0
                    best_l2 = 0
                    first_pt = True
                    n_rb = len(rb)
                    has_any_rot = (arot != 0) and (n_rb > 0)
                    for i in range(na_c):
                        b_i = boxes[i]
                        l0, t0, r0, b0 = b_i[0], b_i[1], b_i[2], b_i[3]
                        if ((arot >> i) & 1) and k_r < n_rb:
                            p1x, p1y, p2x, p2y = rb[k_r]
                            k_r += 1
                            has_rot = 1
                            l2_1 = p1x * p1x + p1y * p1y
                            if l2_1 > best_l2:
                                best_l2 = l2_1; rot_ex = p1x; rot_ey = p1y
                            l2_2 = p2x * p2x + p2y * p2y
                            if l2_2 > best_l2:
                                best_l2 = l2_2; rot_ex = p2x; rot_ey = p2y
                            x1, x2, x3 = l0 + p1x, l0 + p1x + p2x, l0 + p2x
                            y1, y2, y3 = t0 + p1y, t0 + p1y + p2y, t0 + p2y
                            xl = l0 if l0 < x1 else x1
                            if x2 < xl: xl = x2
                            if x3 < xl: xl = x3
                            xr = l0 if l0 > x1 else x1
                            if x2 > xr: xr = x2
                            if x3 > xr: xr = x3
                            yt = t0 if t0 < y1 else y1
                            if y2 < yt: yt = y2
                            if y3 < yt: yt = y3
                            yb = t0 if t0 > y1 else y1
                            if y2 > yb: yb = y2
                            if y3 > yb: yb = y3
                            d_box = pt_quad_dist(me_x, my_scr_y, float(l0), float(t0), float(p1x), float(p1y), float(p2x), float(p2y))
                            if d_box < oedge_min:
                                oedge_min = d_box
                        else:
                            xl, xr = (l0, r0) if l0 <= r0 else (r0, l0)
                            yt, yb = (t0, b0) if t0 <= b0 else (b0, t0)
                            if has_any_rot:
                                ex_b = xl - me_x if xl > me_x else (me_x - xr if me_x > xr else 0.0)
                                ey_b = yt - my_scr_y if yt > my_scr_y else (my_scr_y - yb if my_scr_y > yb else 0.0)
                                d_box = hypot(ex_b, ey_b)
                                if d_box < oedge_min:
                                    oedge_min = d_box
                        if first_pt:
                            bl, bt, br, bb = xl, yt, xr, yb
                            first_pt = False
                        else:
                            if xl < bl: bl = xl
                            if yt < bt: bt = yt
                            if xr > br: br = xr
                            if yb > bb: bb = yb

            # Object geometry
            ox = float(eo.x); oy = float(eo.y); ovx = float(eo.vx); ovy = float(eo.vy)
            vx_ego = ovx * sgn * face
            boxed = na > 0
            if boxed:
                fbl, fbt, fbr, fbb = float(bl), float(bt), float(br), float(bb)
                cx = 0.5 * (fbl + fbr)
                cy = -0.5 * (fbt + fbb)
                g_dx = (cx - me_x) * face
                g_dy = cy - me_y
                ex = fbl - me_x
                tmp = me_x - fbr
                if tmp > ex: ex = tmp
                if ex < 0.0: ex = 0.0
                ey = -fbb - py_body
                tmp = py_body + fbt
                if tmp > ey: ey = tmp
                if ey < 0.0: ey = 0.0
                g_edge = hypot(ex, ey)
                ddy = cy - py_body
                dist_g = hypot(g_dx, ddy)
                if dist_g < 1.0: dist_g = 1.0
                g_clos = -(g_dx * (vx_ego - me_vx) + ddy * (ovy - me_vy)) / dist_g if sgn != 0.0 else 0.0
                g_w = abs(fbr - fbl)
                g_h = abs(fbb - fbt)
            else:
                g_dx = g_dy = g_w = g_h = g_edge = g_clos = 0.0

            # P0-4: exact Soku engine multi-hit live_threat rule
            oaf = eo.attack_flags & 0xFFFFFFFF
            if (not is_own) and (active_i != 0) and boxed and (oaf != 0):
                if coll < 0 or lim > 0 or coll == 0:
                    live = True
                elif (oaf & 0x20000) != 0:
                    if coll == 1 or coll == 2 or coll == 7:
                        live = True
                    elif coll == 6 and (oaf & 0x10000) == 0:
                        live = True
                    else:
                        live = False
                else:
                    live = False
            else:
                live = False

            # P2-1 + Wave A7.6: smooth V14 geo_eta & radar using exact rotated-quad `eff_edge`
            eff_edge = oedge_min if (boxed and has_rot and oedge_min < 1e29) else g_edge
            if boxed:
                if eff_edge <= 0.0:
                    g_eta = 0.0
                elif live and eff_edge < 240.0 and g_clos <= 1.0:
                    g_eta = eff_edge / 12.0
                elif g_clos > 0.0:
                    g_eta = eff_edge / g_clos
                else:
                    g_eta = eta_none
            else:
                g_eta = eta_none

            if live:
                if eff_edge < spec_near:
                    sec = 0
                elif g_dy > spec_above and (g_dx if g_dx >= 0.0 else -g_dx) < spec_above_dx:
                    sec = 1
                else:
                    sec = 2 if g_dx >= 0.0 else 3
                cell = 2 * sec + (0 if ((oaf >> 22) & 1) else 1)
                ro = cell * 5
                hu = 2.0 if ((oaf >> 4) & 1) else (1.0 if (((oaf >> 1) & 1) and not ((oaf >> 2) & 1)) else 0.0)
                lc = 1.5 if ((oaf >> 19) & 1) else (1.0 if (((oaf >> 2) & 1) and not ((oaf >> 1) & 1)) else 0.0)
                if radar[ro + 4] == 0.0 or eff_edge < radar[ro]:
                    radar[ro] = eff_edge
                if g_eta < radar[ro + 1]:
                    radar[ro + 1] = g_eta
                if hu > radar[ro + 2]:
                    radar[ro + 2] = hu
                if lc > radar[ro + 3]:
                    radar[ro + 3] = lc
                radar[ro + 4] += 1.0

            if radar_only:
                continue

            oact = eo.action
            oimg = eo.image & 0xFFFF
            ofr = eo.frame
            off = eo.frame_flags & 0xFFFFFFFF
            nh = eo.n_hurt
            ohp = eo.hp

            # Scaled geometry (10d) - inlined bounds checks
            t = g_eta * inv_60
            g_eta_s = 1.0 - (0.0 if t < 0.0 else (1.0 if t > 1.0 else t))
            gs0 = 1.0 if boxed else 0.0
            v = g_dx * inv_x; gs1 = -3.0 if v < -3.0 else (8.0 if v > 8.0 else v)
            v = g_dy * inv_1000; gs2 = -3.0 if v < -3.0 else (8.0 if v > 8.0 else v)
            v = g_w * inv_128; gs3 = -3.0 if v < -3.0 else (8.0 if v > 8.0 else v)
            v = g_h * inv_128; gs4 = -3.0 if v < -3.0 else (8.0 if v > 8.0 else v)
            v = g_edge * inv_x; gs5 = -3.0 if v < -3.0 else (8.0 if v > 8.0 else v)
            v = vx_ego * inv_32; gs6 = -3.0 if v < -3.0 else (8.0 if v > 8.0 else v)
            v = ovy * inv_32; gs7 = -3.0 if v < -3.0 else (8.0 if v > 8.0 else v)
            v = g_clos * inv_32; gs8 = -3.0 if v < -3.0 else (8.0 if v > 8.0 else v)
            gs9 = -3.0 if g_eta_s < -3.0 else (8.0 if g_eta_s > 8.0 else g_eta_s)

            # Contact inputs (8d)
            if coll < 0:
                ct0 = ct1 = ct2 = ct3 = ct4 = ct5 = ct6 = ct7 = 0.0
            else:
                ct0 = 1.0
                ct1 = (0 if lim < 0 else (8 if lim > 8 else lim)) * inv_8
                cti = ct_idx_get(coll, 5)
                ct2 = 1.0 if cti == 0 else 0.0
                ct3 = 1.0 if cti == 1 else 0.0
                ct4 = 1.0 if cti == 2 else 0.0
                ct5 = 1.0 if cti == 3 else 0.0
                ct6 = 1.0 if cti == 4 else 0.0
                ct7 = 1.0 if cti == 5 else 0.0

            # Attack flags (12d)
            af_hi = (oaf >> 1) & 1
            af_lo = (oaf >> 2) & 1

            # Object knowledge (4d) via O(1) frame-table lookup
            kinfo = kn_gmap_get((ochar << 40) | (oact << 20) | oimg)
            if kinfo is None:
                kn0 = kn1 = kn2 = kn3 = 0.0
            else:
                st0, F0, L0 = kinfo
                if L0 > 0:
                    fi = ofr if ofr < F0 else (F0 + (ofr - F0) % L0)
                    rc = kn_codes[st0 + fi]
                    if rc >= 0:
                        kn0 = 1.0
                        kn1 = (rc >> 2) * inv_60
                        kn2 = float((rc >> 1) & 1)
                        kn3 = float(rc & 1)
                    elif rc == -1:
                        kn0 = kn1 = kn2 = kn3 = 0.0
                    else:
                        kn0, kn1, kn2, kn3 = kn.object(ochar, oact, oimg, ofr, off, oaf)
                else:
                    kn0, kn1, kn2, kn3 = kn.object(ochar, oact, oimg, ofr, off, oaf)

            # Object activation (3d) via O(1) dict lookup
            arec = act_map_get((ochar << 16) | oact)
            if arec is None:
                ap_hit = act_gp
                a_dorm = 0.0
                a_eta = 0.0
            else:
                ap_hit, ap50, ap90, acd = arec
                if na == 0 and ap_hit >= 0.5 and ofr < ap90:
                    a_dorm = 1.0
                    if acd:
                        v = (ap50 - ofr) * inv_60
                        a_eta = 0.0 if v < 0.0 else (2.0 if v > 2.0 else v)
                    else:
                        a_eta = 0.0
                else:
                    a_dorm = 0.0
                    a_eta = 0.0

            # Raw5 features at actual origin (5d)
            if active_i:
                rdx = (ox - me_x) * face
                rdy = oy - me_y
                rbdy = rdy - body_dy
                rdist = hypot(rdx, rbdy)
                if rdist > 0.0 and sgn != 0.0:
                    rclos = -(rdx * (vx_ego - me_vx) + rbdy * (ovy - me_vy)) / rdist
                else:
                    rclos = 0.0
                rfr = (rdist / rclos) if rclos > 0.0 else 60.0
                t = rfr * inv_60
                reta = 1.0 - (0.0 if t < 0.0 else (1.0 if t > 1.0 else t))
                v = rdx * inv_x
                r0 = 0.0 if v != v else (-3.0 if v < -3.0 else (8.0 if v > 8.0 else v))
                v = rdy * inv_1000
                r1 = 0.0 if v != v else (-3.0 if v < -3.0 else (8.0 if v > 8.0 else v))
                v = rdist * inv_x
                r2 = 0.0 if v != v else (-3.0 if v < -3.0 else (8.0 if v > 8.0 else v))
                v = rclos * inv_32
                r3 = 0.0 if v != v else (-3.0 if v < -3.0 else (8.0 if v > 8.0 else v))
                r4 = 0.0 if reta != reta else (-3.0 if reta < -3.0 else (8.0 if reta > 8.0 else reta))
            else:
                r0 = r1 = r2 = r3 = r4 = 0.0

            # Rotation axis (2d)
            if rot_ex != 0 or rot_ey != 0:
                ax_x = float(rot_ex) * face
                ax_y = -float(rot_ey)
                ax_l = hypot(ax_x, ax_y)
                if ax_x < 0.0 or (ax_x == 0.0 and ax_y < 0.0):
                    ax_l = -ax_l
                ax0 = ax_x / ax_l
                ax1 = ax_y / ax_l
            else:
                ax0 = ax1 = 0.0

            v = ofr * inv_360
            obj_age = 0.0 if v < 0.0 else (2.0 if v > 2.0 else v)
            hp_lg = log1p(ohp) * 0.25 if ohp > 0 else 0.0
            v = eo.hitstop * inv_30
            hs_s = 0.0 if v < 0.0 else (2.0 if v > 2.0 else v)
            v = eo.graze_counter * inv_8
            gc_s = 0.0 if v < 0.0 else (2.0 if v > 2.0 else v)
            v = eo.projectile_hits * inv_8
            ph_s = 0.0 if v < 0.0 else (2.0 if v > 2.0 else v)

            melee_ever = 1.0 if (kn_melee_set is not None and (ochar, oact) in kn_melee_set) else 0.0

            # Addendum B: 4-dim causal opponent-relative geometry (zeroed when ~opp_known or active==0)
            if opp_known and active_i:
                odx_raw = ox - opp_x
                ody_raw = oy - opp_y_body
                odist = hypot(odx_raw, ody_raw)
                v = odx_raw * face * inv_x
                og0 = 0.0 if v != v else (-2.0 if v < -2.0 else (2.0 if v > 2.0 else v))
                v = ody_raw * inv_1000
                og1 = 0.0 if v != v else (-2.0 if v < -2.0 else (2.0 if v > 2.0 else v))
                v = odist * inv_x
                og2 = 0.0 if v != v else (0.0 if v < 0.0 else (2.0 if v > 2.0 else v))
                v = 1.0 - odist * inv_250
                og3 = 0.0 if v != v else (0.0 if v < 0.0 else (1.0 if v > 1.0 else v))
                odist_sort = odist if (isfinite(odist) and odist < 9999.0) else 9999.0
            else:
                odist = 0.0
                odist_sort = 9999.0
                og0 = og1 = og2 = og3 = 0.0

            if boxed and active_i:
                oe_raw = oedge_min if (has_rot and oedge_min < 1e29) else g_edge
                v_oe = oe_raw * inv_x
                oe_s = 0.0 if v_oe != v_oe else (-3.0 if v_oe < -3.0 else (8.0 if v_oe > 8.0 else v_oe))
            else:
                oe_s = 0.0

            tok = (
                0.0 if is_own else 1.0,
                float(active_i),
                float(has_rot),
                na * inv_5,
                nh * inv_5,
                hp_lg,
                hs_s,
                gc_s,
                ph_s,
                1.0 if live else 0.0,
                1.0 if (boxed and eff_edge <= 0.0) else 0.0,
                obj_age,
                gs0, gs1, gs2, gs3, gs4, gs5, gs6, gs7, gs8, gs9,
                ct0, ct1, ct2, ct3, ct4, ct5, ct6, ct7,
                float((oaf >> 22) & 1),
                float(af_hi),
                float(af_lo),
                float((oaf >> 3) & 1),
                float((oaf >> 4) & 1),
                float((oaf >> 7) & 1),
                float((oaf >> 10) & 1),
                float((oaf >> 19) & 1),
                float((oaf >> 20) & 1),
                float((oaf >> 21) & 1),
                1.0 if (af_hi and not af_lo) else 0.0,
                1.0 if (af_lo and not af_hi) else 0.0,
                kn0, kn1, kn2, kn3,
                ap_hit, a_dorm, a_eta,
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # trig (8d): default kind='none' (col 51 = 1.0)
                r0, r1, r2, r3, r4,
                ax0, ax1,
                melee_ever,
                og0, og1, og2, og3,
                oe_s,
            )

            idx = len(toks)
            toks_append(tok)
            edge_dist = eff_edge if boxed else hypot(ox - me_x, oy - me_y)
            if oact == 1016:
                oact_id = frog_id
            elif oact == 1020:
                oact_id = catfish_id
            elif 0 <= ochar < 20:
                oact_id = obj_act_get((ochar << 16) | (oact & 0xFFFF), 0)
            else:
                oact_id = 0
            ch_pat = 0 if ochar < 0 else (19 if ochar > 19 else ochar)
            pat_atk = kn_pat_has_atk[ch_pat * n_actions + oact] if (0 <= oact < n_actions) else False
            kn3_setup = 1.0 if (kn3 > 0.5 and pat_atk) else 0.0
            meta_append((
                idx, is_own, active_i, na, nh, ohp, off, oaf,
                ochar, oact, oimg, ofr, coll, lim,
                live, kn2, kn3_setup, a_dorm, edge_dist, oact_id,
                odist, odist_sort,
            ))

            okey = (ochar << 16) | oact
            if okey in tr_rkeys or (not is_own and okey in ((3 << 16) | 849, (4 << 16) | 848, (19 << 16) | 989)):
                trig_append((
                    idx, oside,
                    (1, ochar, oact, oimg, ofr, na, nh, off, oaf, bl, bt, br, bb, has_rot, odir, coll, lim),
                    ox, oy, is_own, int(getattr(eo, "sequence", -1)),
                    (bl, bt, br, bb, has_rot, odir, active_i, na, coll, lim),
                    int(getattr(eo, "pose", -1)),
                ))

    # Scale radar (40 floats)
    for c in range(0, 40, 5):
        radar[c] = 1.0 - _clip(radar[c] / _EDGE_EMPTY, 0.0, 1.0)
        radar[c + 1] = 1.0 - _clip(radar[c + 1] / 60.0, 0.0, 1.0)
        v4 = radar[c + 4] / 4.0
        radar[c + 4] = 1.0 if v4 > 1.0 else v4

    if radar_only:
        return (
            radar,
            [0.0, 0.0, 0.0, 0.0, 0.0],
            np.zeros((1, A.E_ENEMY, A.OBJ_DIM), dtype=np.float32),
            np.zeros((1, A.E_ENEMY), dtype=np.int64),
            np.zeros((1, A.E_ENEMY), dtype=bool),
            np.zeros((1, A.E_BACK, A.OBJ_DIM), dtype=np.float32),
            np.zeros((1, A.E_BACK), dtype=np.int64),
            np.zeros((1, A.E_BACK), dtype=bool),
        )

    # Evaluate trigger_rules_v14 + proxy_windups on candidates whose (char, action) has a rule or proxy windup
    trig_armed_set = set()
    trig_eta_set = set()
    trig_managed_set = set()
    if trig_cands:
        F = np.zeros((2, FC_DIM), dtype=np.int64)
        Fxy = np.zeros((2, 2), dtype=np.float64)
        for fr, ex, sd, vis, is_spr in (
            (f_now, e_now, side, True, me_is_sprinkle),
            (f_old, e_old, opp, opp_known, op_is_sprinkle),
        ):
            p = fr.players[sd]
            F[sd, FC_VIS] = 1 if (vis and p.face != 0) else 0
            F[sd, FC_ACT] = p.action
            F[sd, FC_ACT + 1] = p.sequence
            F[sd, FC_ACT + 2] = p.pose
            if ex is not None:
                pe = ex.players[sd]
                v14_sd = ex.v14[sd] if ex.v14 is not None else None
                F[sd, FC_FRAME] = pe.frame
                F[sd, FC_TS] = min(max(pe.time_stop, 0), TS_MAX)
                F[sd, FC_LV0:] = slot_levels_one(_effective_skills_one(pe.skills, v14_sd, is_sprinkle=is_spr), p.character)
            Fxy[sd, 0] = p.x
            Fxy[sd, 1] = p.y
        raw_sub = np.array([c[2] for c in trig_cands], dtype=np.int64)
        io = np.array([c[1] for c in trig_cands], dtype=np.int64)
        oxy = np.array([(c[3], c[4]) for c in trig_cands], dtype=np.float64)
        if any(
            (not c[5]) and (c[2][7] == 0 if False else (c[7][7] == 0 and c[7][8] >= 0 and c[2][1] in (3, 4, 19)))
            for c in trig_cands
        ):
            oseq_sub = np.array([c[6] for c in trig_cands], dtype=np.int64)
            opose_sub = np.array([c[8] for c in trig_cands], dtype=np.int64)
            t3, seq_hit = tr.evaluate_ctx(
                raw_sub, (F, Fxy, io, 1 - io, oxy),
                o_seq=oseq_sub, o_pose=opose_sub, return_seq_resolved=True,
            )
            kind_oh = TRG.trigger_kind_onehot(t3[:, 2], np.ones(len(t3), dtype=bool))
            trig_full = np.concatenate((t3[:, :2].astype(np.float64), kind_oh), 1)
            own_sub = np.array([c[5] for c in trig_cands], dtype=bool)
            geo_sub = np.array([c[7] for c in trig_cands], dtype=np.int64)
            managed_sub = OT.refine_proxy_triggers(
                trig_full, geo_sub, own_sub, raw_sub[:, 1], raw_sub[:, 2],
                raw_sub[:, 3], raw_sub[:, 4], raw_sub[:, 7], raw_sub[:, 8], F[io],
                xp=np, seq_resolved=seq_hit,
            )
            for k_c, cand in enumerate(trig_cands):
                idx = cand[0]
                tr_row = trig_full[k_c]
                armed = float(tr_row[0])
                t_eta = float(tr_row[1])
                tk = toks[idx]
                toks[idx] = (
                    tk[:49]
                    + (armed, t_eta, float(tr_row[2]), float(tr_row[3]), float(tr_row[4]), float(tr_row[5]), float(tr_row[6]), float(tr_row[7]))
                    + tk[57:]
                )
                if armed > 0.5:
                    trig_armed_set.add(idx)
                if t_eta > 0.0:
                    trig_eta_set.add(idx)
                if bool(managed_sub[k_c]):
                    trig_managed_set.add(idx)
        else:
            has_any_sp = any((c[6] >= 0 or c[8] >= 0) for c in trig_cands)
            oseq_sub = np.array([c[6] for c in trig_cands], dtype=np.int64) if has_any_sp else None
            opose_sub = np.array([c[8] for c in trig_cands], dtype=np.int64) if has_any_sp else None
            t3 = tr.evaluate_ctx(raw_sub, (F, Fxy, io, 1 - io, oxy), o_seq=oseq_sub, o_pose=opose_sub)
            for k_c, cand in enumerate(trig_cands):
                idx = cand[0]
                armed = float(t3[k_c, 0])
                t_eta = float(t3[k_c, 1])
                kind_idx = int(round(float(t3[k_c, 2]) * 5.0))
                if kind_idx < 0:
                    kind_idx = 0
                elif kind_idx > 5:
                    kind_idx = 5
                tk = toks[idx]
                toks[idx] = (
                    tk[:49]
                    + (
                        armed, t_eta,
                        1.0 if kind_idx == 0 else 0.0,
                        1.0 if kind_idx == 1 else 0.0,
                        1.0 if kind_idx == 2 else 0.0,
                        1.0 if kind_idx == 3 else 0.0,
                        1.0 if kind_idx == 4 else 0.0,
                        1.0 if kind_idx == 5 else 0.0,
                    )
                    + tk[57:]
                )
                if armed > 0.5:
                    trig_armed_set.add(idx)
                if t_eta > 0.0:
                    trig_eta_set.add(idx)

    # Partition into PE (legacy threats + trig_eta>0 + v14_all persistent carriers) and PB (own-setup tier 0 + non-decor + decor)
    pe_legacy = []
    pe_extra = []
    pb_cands = []
    own_setup_one = PPE.own_setup_one
    own_setup_cnt = 0
    own_setup_near_cnt = 0
    best_os_dist = 1e30
    best_os_dx = 0.0
    best_os_dy = 0.0
    best_os_near = 0.0

    for row in meta_rows:
        (
            idx, is_own, active_i, na, nh, ohp, off, oaf,
            ochar, oact, oimg, ofr, coll, lim,
            live, kn2, kn3, a_dorm, edge_dist, oact_id,
            odist, odist_sort,
        ) = row
        is_managed = idx in trig_managed_set
        t_hot = (idx in trig_armed_set) or ((idx in trig_eta_set) and (active_i != 0) and (not is_managed))
        forecast = ((a_dorm > 0.5) or (kn2 > 0.5)) and (not is_managed)
        old_thr = (not is_own) and (live or forecast or t_hot)
        if old_thr:
            tier_i = 0 if live else (1 if (idx in trig_armed_set) else 2)
            pe_legacy.append((tier_i, edge_dist, idx, oact_id))
            continue
        is_ext = PPE.extra_one(
            is_own, active_i, na, coll, lim, ochar, oact, oimg, False, "v14_all",
            frame=ofr, ff=off, af=oaf, hurt=nh, managed=is_managed,
        )
        if is_ext:
            pe_extra.append((2, edge_dist, idx, oact_id))
            continue
        if active_i:
            is_setup = (na > 0) or (nh > 0) or (ohp > 0) or (kn2 > 0.5) or (kn3 > 0.5) or (a_dorm > 0.5) or t_hot
            is_own_setup = is_own and (
                is_setup
                or own_setup_one(
                    True, active_i, na, coll, lim, ochar, oact, oimg, "v14_all",
                    frame=ofr, ff=off, af=oaf, hurt=nh,
                )
            )
            edge_sort = edge_dist if (isfinite(edge_dist) and edge_dist < 9999.0) else 9999.0
            if is_own_setup:
                own_setup_cnt += 1
                if opp_known:
                    if isfinite(odist) and odist < 250.0:
                        own_setup_near_cnt += 1
                    if odist_sort < best_os_dist:
                        best_os_dist = odist_sort
                        tk_best = toks[idx]
                        best_os_dx = tk_best[65]
                        best_os_dy = tk_best[66]
                        best_os_near = tk_best[68]
                pb_cands.append((odist_sort if opp_known else edge_sort, idx, oact_id))
            elif is_setup or (is_own and (oaf != 0 or off != 0)):
                pb_cands.append((10000.0 + edge_sort, idx, oact_id))
            else:
                pb_cands.append((20000.0 + edge_sort, idx, oact_id))

    own_sum = [
        (8 if own_setup_cnt > 8 else own_setup_cnt) * 0.125,
        ((4 if own_setup_near_cnt > 4 else own_setup_near_cnt) * 0.25) if opp_known else 0.0,
        best_os_dx if (opp_known and own_setup_cnt > 0) else 0.0,
        best_os_dy if (opp_known and own_setup_cnt > 0) else 0.0,
        best_os_near if (opp_known and own_setup_cnt > 0) else 0.0,
    ]

    # PE: 3-tier priority (live=0 > armed_proxy=1 > forecast/extra=2), sorted by edge within legacy then extra, up to E_ENEMY=24;
    # P1-2: ONLY unselected EXTRA carriers fall back to PB (overflowed legacy threats stay excluded, matching assemble_v14!)
    pe_legacy.sort(key=lambda x: (x[0], x[1], x[2]))
    pe_extra.sort(key=lambda x: (x[1], x[2]))
    pe_all = pe_legacy + pe_extra
    pe_sel = pe_all[: A.E_ENEMY]
    pb_before_fallback = len(pb_cands)
    if len(pe_all) > A.E_ENEMY:
        extra_start = A.E_ENEMY - len(pe_legacy)
        if extra_start < 0:
            extra_start = 0
        for _, edge_dist, idx, oact_id in pe_extra[extra_start:]:
            r = meta_rows[idx]
            if r[2]:  # active_i
                is_managed = idx in trig_managed_set
                t_hot = (idx in trig_armed_set) or ((idx in trig_eta_set) and (not is_managed))
                is_setup = (r[3] > 0) or (r[4] > 0) or (r[5] > 0) or (r[15] > 0.5) or (r[16] > 0.5) or (r[17] > 0.5) or t_hot
                edge_sort = edge_dist if (isfinite(edge_dist) and edge_dist < 9999.0) else 9999.0
                tier = 10000.0 if is_setup else 20000.0
                pb_cands.append((tier + edge_sort, idx, oact_id))

    pb_cands.sort(key=lambda x: (x[0], x[1]))
    if own_setup_cnt > A.E_BACK:
        # Stable secondary selection only. Do not mutate pb_cands: diagnostics
        # still count the original candidates. own_sum is already final.
        def priority(pos):
            idx = pb_cands[pos][1]
            r = meta_rows[idx]
            na, nh, hp, ff, af, char, act, im, frame, ct, limit = r[3:14]
            warm = (r[15] > .5 or r[17] > .5 or idx in trig_armed_set
                    or (idx in trig_eta_set and idx not in trig_managed_set)
                    or own_setup_one(True, 1, na, ct, limit, char, act, im, "v14_all",
                                     frame=frame, ff=ff, af=af, hurt=nh))
            return A.pb_own_priority(char, act, im, na, nh, hp, ct, limit, af, warm, r[16] > .5)

        selected = sorted(range(own_setup_cnt), key=priority)[:A.E_BACK]
        pb_sel = [pb_cands[i] for i in sorted(selected)]
    else:
        pb_sel = pb_cands[: A.E_BACK]
    if object_stats is not None:
        # An EXTRA excluded by PE may still be visible in PB. Distinguish PB
        # eligibility from actual admission: a full background pool can cut it twice.
        pe_cut = {row[2] for row in pe_all[A.E_ENEMY:]}
        object_stats.update(e_candidates=len(pe_all), e_clipped=len(pe_all) - len(pe_sel),
                            e_to_b_candidates=len(pb_cands) - pb_before_fallback,
                            e_to_b=sum(idx in pe_cut for _, idx, _ in pb_sel),
                            b_candidates=len(pb_cands), b_clipped=len(pb_cands) - len(pb_sel))

    obj_e = np.zeros((1, A.E_ENEMY, A.OBJ_DIM), dtype=np.float32)
    obj_e_act = np.zeros((1, A.E_ENEMY), dtype=np.int64)
    obj_e_mask = np.zeros((1, A.E_ENEMY), dtype=bool)
    n_e = len(pe_sel)
    if n_e:
        obj_e[0, :n_e] = [toks[idx] for _, _, idx, _ in pe_sel]
        obj_e_act[0, :n_e] = [oact_id for _, _, _, oact_id in pe_sel]
        obj_e_mask[0, :n_e] = True

    obj_b = np.zeros((1, A.E_BACK, A.OBJ_DIM), dtype=np.float32)
    obj_b_act = np.zeros((1, A.E_BACK), dtype=np.int64)
    obj_b_mask = np.zeros((1, A.E_BACK), dtype=bool)
    n_b = len(pb_sel)
    if n_b:
        obj_b[0, :n_b] = [toks[idx] for _, idx, _ in pb_sel]
        obj_b_act[0, :n_b] = [oact_id for _, _, oact_id in pb_sel]
        obj_b_mask[0, :n_b] = True

    return radar, own_sum, obj_e, obj_e_act, obj_e_mask, obj_b, obj_b_act, obj_b_mask


def _ctde_priv_one(v14_p) -> list[float]:
    if v14_p is None:
        return [0.0] * 13
    scu = v14_p.skill_cancels_used
    return [
        _clip(float(v14_p.melee_invul_timer) / 60.0, 0.0, 3.0),
        _clip(float(v14_p.grab_invul_timer) / 60.0, 0.0, 3.0),
        _clip(float(v14_p.projectile_invul_timer) / 60.0, 0.0, 3.0),
        _clip(float(v14_p.superarmor_damage_taken) / 2000.0, 0.0, 3.0),
        _clip(float(v14_p.skill_cancel_count) / 5.0, 0.0, 2.0),
        1.0 if scu[0] else 0.0,
        1.0 if scu[1] else 0.0,
        1.0 if scu[2] else 0.0,
        1.0 if scu[3] else 0.0,
        1.0 if scu[4] else 0.0,
        _clip(float(v14_p.river_mist_counter) / 300.0, -2.0, 2.0),
        _clip(_fin(float(v14_p.river_mist_speed)) / 16.0, -2.0, 2.0),
        _clip(float(v14_p.spell_stop_counter) / 60.0, 0.0, 3.0),
    ]


# ---- Main LiveV14 Class ---------------------------------------------------------------------------------------

class LiveV14:
    """Fast single-frame V14 observation builder with BO3-persistent OpponentProfileV14 & public card tracker.

    Usage:
      lv = LiveV14()
      lv.new_segment()                             # at every round start (preserves OpponentProfileV14!)
      lv.push(frame, ext)                          # every true frame
      x_actor  = lv.features(side, lag, K, pend)   # strictly Actor-fair (<= 0.85 ms p50 CPU!)
      x_critic = lv.critic_features(side)          # lag=0 CTDE Critic-only (training only!)
      lv.reset()                                   # ONLY on a new BO3 match!
    """

    def __init__(self, knowledge_version=None, max_lag: int = 9, *, feature_variant: str = "v14.0"):
        T.card_sem_for_variant(feature_variant)
        self.feature_variant = feature_variant
        self.kv = knowledge_version
        self.max_lag = int(max_lag)
        self._kn = knowledge(knowledge_version)
        self._amat = self._kn.action_matrix
        _ensure_obj_tables(self._kn)
        self.profile = LiveOpponentProfileV14()
        self.pub_cards = _PublicCardTracker()
        # P1-4: Confirmed-only BO3-persistent trackers fed strictly by Kind-7 snapshots (`push_confirmed`)
        self._conf_profile = LiveOpponentProfileV14()
        self._conf_pub_cards = _PublicCardTracker()
        self.reset()

    def reset(self):
        """New BO3 match: clears history, OpponentProfileV14, and public card tracker."""
        self.t = -1
        self._prev_match_frame = None
        self.profile.reset()
        self.pub_cards.reset()
        self._conf_profile.reset()
        self._conf_pub_cards.reset()
        self._confirmed_mode = False
        self._last_confirmed_frame = -1
        self._conf_by_frame = {}
        self._conf_order = deque()
        self.new_segment()

    def new_segment(self):
        """New round within a BO3 match: clears lag deque ONLY (OpponentProfileV14 & public card tracker persist!)."""
        self.seg = deque(maxlen=max(self.max_lag, A.K_MAX) + 2)
        self.seg_first = None
        self._last_confirmed_frame = -1
        self._conf_by_frame = {}
        self._conf_order = deque()

    def push_confirmed(self, frame_no: int, frame):
        """P1-4: Monotonically feed a confirmed Kind-7 snapshot into confirmed-only profile & pub-card trackers.
        Never rolled back and never double-counted on speculative giuroll frames."""
        fno = int(frame_no)
        if fno <= self._last_confirmed_frame:
            return
        self._last_confirmed_frame = fno
        self._confirmed_mode = True
        prof_pair = self._conf_profile.push(frame)
        pub_pair = self._conf_pub_cards.push(frame)
        self._conf_by_frame[fno] = (prof_pair, pub_pair)
        self._conf_order.append(fno)
        while len(self._conf_order) > 64:
            old_k = self._conf_order.popleft()
            self._conf_by_frame.pop(old_k, None)

    def push(self, frame, ext):
        self.t += 1
        pre_prof = (self.profile._sides[0].clone_state(), self.profile._sides[1].clone_state())
        pre_pub = self.pub_cards.clone_state()
        prof_pair = self.profile.push(frame)
        pub_pair = self.pub_cards.push(frame)
        ft = int(ext.time) if ext is not None else int(frame.seq)
        item = (frame, ext, prof_pair, pub_pair, self._prev_match_frame, ft, pre_prof, pre_pub)
        self._prev_match_frame = frame
        if self.seg_first is None:
            self.seg_first = item
        self.seg.append(item)

    def rewind_to(self, frame_time: int):
        """P1-4: Pop speculative entries with `entry_time >= frame_time` and restore pre-frame profile/pub state."""
        ft = int(frame_time)
        popped = None
        while self.seg and self.seg[-1][5] >= ft:
            popped = self.seg.pop()
            if self.seg_first is popped:
                self.seg_first = self.seg[0] if self.seg else None
        if popped is not None:
            self._prev_match_frame = popped[4]
            self.profile._sides[0].restore_state(popped[6][0])
            self.profile._sides[1].restore_state(popped[6][1])
            self.profile._prev_snapshot = None
            self.pub_cards.restore_state(popped[7])

    def replace_last(self, frame, ext):
        """Rollback-safe replace of the newest frame (restores pre-last profile/card state and re-applies `frame`)."""
        if not self.seg:
            return self.push(frame, ext)
        old_item = self.seg[-1]
        prev_f = old_item[4]
        pre_prof = old_item[6]
        pre_pub = old_item[7]
        self.profile._sides[0].restore_state(pre_prof[0])
        self.profile._sides[1].restore_state(pre_prof[1])
        self.pub_cards.restore_state(pre_pub)
        prof_pair = self.profile.push(frame)
        pub_pair = self.pub_cards.push(frame)
        ft = int(ext.time) if ext is not None else int(frame.seq)
        new_item = (frame, ext, prof_pair, pub_pair, prev_f, ft, pre_prof, pre_pub)
        self._prev_match_frame = frame
        self.seg[-1] = new_item
        if self.seg_first is old_item:
            self.seg_first = new_item

    def _assemble_one(
        self,
        side: int,
        now,
        old,
        ready: bool,
        lag_eff: int,
        prev_op_f,
        K: int,
        pending,
        ext_drop: bool,
        weather_override,
        *,
        mv_mask: bool,
        aurora_mask: bool,
        include_pend: bool,
        include_slow_evt: bool,
        stems_only: bool = False,
        object_stats=None,
    ):
        f, fo = now[0], old[0]
        opp = 1 - side
        me_p, op_p_now, op_p = f.players[side], f.players[opp], fo.players[opp]
        e_now = None if ext_drop else now[1]
        e_old = None if ext_drop else old[1]
        ext_me = e_now is not None
        opp_known = ready and (op_p.face != 0)
        ext_op = (e_old is not None) and opp_known

        face = -1.0 if me_p.face < 0 else 1.0
        ofc = -1.0 if op_p.face < 0 else 1.0

        # Weather (computed BEFORE fighters & triggers so Diamond Dust w==15 & Sprinkle w==9 feed both identically!)
        if weather_override is None:
            weather, disp, counter = int(f.weather), int(f.displayed_weather), float(f.weather_counter)
            fo_weather, fo_disp = int(fo.weather), int(fo.displayed_weather)
        else:
            weather, disp, counter = int(weather_override[0]), int(weather_override[1]), float(weather_override[2])
            fo_weather, fo_disp = weather, disp
        active = 0 <= weather < CLEAR
        w_vis = AURORA if (aurora_mask and active and disp == AURORA) else weather
        fo_active = 0 <= fo_weather < CLEAR
        op_w_vis = AURORA if (aurora_mask and fo_active and fo_disp == AURORA) else fo_weather
        wx_tup = weather_features_v14_one(weather, disp, counter, aurora_mask=aurora_mask)
        me_is_dd = (w_vis == _DIAMOND_DUST)
        op_is_dd = (op_w_vis == _DIAMOND_DUST)
        me_is_sprinkle = (w_vis == _SPRINKLE)
        op_is_sprinkle = (op_w_vis == _SPRINKLE)

        v14_me = (e_now.v14[side] if (ext_me and e_now.v14 is not None) else None)
        v14_op = (e_old.v14[opp] if (ext_op and e_old.v14 is not None) else None)
        me_objs = e_now.objects[side] if ext_me else ()
        op_objs = e_old.objects[opp] if ext_op else ()

        me_row = fighter_row_v14(
            me_p, me_p.hp, me_p.spirit, 1.0,
            e_now.players[side] if ext_me else None, ext_me, v14_me, me_objs,
            is_dd=me_is_dd, is_sprinkle=me_is_sprinkle,
        )
        if opp_known:
            # P1-7: strict causal opponent HUD (hp/spirit/hits from delayed op_p, matching assemble_v14!)
            op_row = fighter_row_v14(
                op_p, op_p.hp, op_p.spirit, ofc * face,
                e_old.players[opp] if ext_op else None, ext_op, v14_op, op_objs,
                is_dd=op_is_dd, is_sprinkle=op_is_sprinkle,
            )
        else:
            op_row = _ZERO_FIGHTER_V14

        # Game knowledge: direct action_matrix slice + kn.fighter_rows_v14 (2 rows in plain Python!)
        me_char = int(me_p.character)
        op_char = int(op_p.character)
        me_act = _u16(me_p.action)
        op_act = _u16(op_p.action)
        cm_c = 0 if me_char < 0 else (19 if me_char > 19 else me_char)
        am_c = 0 if me_act < 0 else (N_ACTIONS - 1 if me_act >= N_ACTIONS else me_act)
        a_me = self._amat[cm_c * N_ACTIONS + am_c]
        if opp_known:
            co_c = 0 if op_char < 0 else (19 if op_char > 19 else op_char)
            ao_c = 0 if op_act < 0 else (N_ACTIONS - 1 if op_act >= N_ACTIONS else op_act)
            a_op = self._amat[co_c * N_ACTIONS + ao_c]
        else:
            a_op = None

        op_ef = e_old.players[opp].frame if ext_op else 0
        b_rows = self._kn.fighter_rows_v14((
            (True, me_char, me_act, _u16(me_p.sequence), _u16(me_p.pose), _u16(me_p.sub), True, 0, False),
            (opp_known, op_char, op_act, _u16(op_p.sequence), _u16(op_p.pose), 0, False, op_ef, ext_op),
        ))

        self_arr = np.empty((1, A.SELF_DIM), dtype=np.float32)
        self_arr[0, : A.FIGHTER_DIM_V14] = me_row
        self_arr[0, A.FIGHTER_DIM_V14 : A.FIGHTER_DIM_V14 + NA] = a_me
        self_arr[0, A.FIGHTER_DIM_V14 + NA :] = b_rows[0]

        opp_arr = np.zeros((1, A.OPP_DIM), dtype=np.float32)
        if opp_known:
            opp_arr[0, : A.FIGHTER_DIM_V14] = op_row
            opp_arr[0, A.FIGHTER_DIM_V14 : A.FIGHTER_DIM_V14 + NA] = a_op
            opp_arr[0, A.FIGHTER_DIM_V14 + NA : A.FIGHTER_DIM_V14 + NA + KB_PER_FIGHTER_V14] = b_rows[1]
            opp_arr[0, -1] = 1.0

        # 48-dim causal opponent profile at delayed frame `old`
        opp_prof_arr = np.zeros((1, OPP_PROFILE_DIM), dtype=np.float32)
        if opp_known:
            opp_prof_arr[0] = old[2][side]

        # Relative geometry + self guard-crush danger + HUD round stakes
        mx, my, mvx, mvy = float(me_p.x), float(me_p.y), float(me_p.vx), float(me_p.vy)
        ox, oy, ovx, ovy = float(op_p.x), float(op_p.y), float(op_p.vx), float(op_p.vy)
        dx, dy = (ox - mx) * face, oy - my
        kk = 1.0 if opp_known else 0.0

        msp_u = _u16(me_p.spirit)
        msp = 0.0 if msp_u > 1000 else float(msp_u)
        osp_u = _u16(op_p.spirit)
        osp = 0.0 if osp_u > 1000 else float(osp_u)
        me_blocking = 150 <= me_act <= 166
        opp_blocking = 150 <= op_act <= 166
        my_crush = 1.0 if (msp < 250.0 and me_blocking) else 0.0
        sun_danger = 1.0 if (
            active and w_vis == SUN_SHOWER and (
                me_blocking or (opp_known and 300 <= op_act < 400 and abs(dx) < 320.0)
            )
        ) else 0.0

        p1w = float(f.p1_wins)
        p2w = float(f.p2_wins)
        me_w = p1w if side == 0 else p2w
        op_w = p2w if side == 0 else p1w
        rnd_i = _clip(float(f.current_round), 0.0, 2.0) / 2.0

        if opp_known:
            sgn_om = 1.0 if ox > mx else (-1.0 if ox < mx else 0.0)
            sgn_mo = 1.0 if mx > ox else (-1.0 if mx < ox else 0.0)
            rel_base = [
                dx / _X,
                dy / 1000.0,
                abs(dx) / _X,
                math.hypot(dx, dy) / _X,
                _clip((ovx * ofc * face - mvx) / 16.0, -4.0, 4.0),
                _clip((ovy - mvy) / 16.0, -4.0, 4.0),
                1.0 if sgn_om == face else 0.0,
                1.0 if sgn_mo == ofc else 0.0,
                min(mx, _X - mx) / 640.0,
                ((_X - ox if face > 0.0 else ox) / _X if self.feature_variant == "v14.1"
                 else min(ox, _X - ox) / 640.0),
                (mx if face > 0.0 else _X - mx) / _X,
                1.0,
                1.0 if osp < 200.0 else 0.0,
                1.0 if (osp < 250.0 and opp_blocking) else 0.0,
                _clip(_u16(me_p.hits) / 30.0, 0.0, 2.0),
                _clip(_u16(op_p.hits) / 30.0, 0.0, 2.0),
                my_crush,
                sun_danger,
                _clip(me_w / 2.0, 0.0, 1.0),
                _clip(op_w / 2.0, 0.0, 1.0),
                1.0 if me_w >= 1.0 else 0.0,
                1.0 if op_w >= 1.0 else 0.0,
                rnd_i,
            ]
        else:
            rel_base = [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                min(mx, _X - mx) / 640.0,
                0.0,
                (mx if face > 0.0 else _X - mx) / _X,
                0.0, 0.0, 0.0, 0.0, 0.0,
                my_crush,
                sun_danger,
                _clip(me_w / 2.0, 0.0, 1.0),
                _clip(op_w / 2.0, 0.0, 1.0),
                1.0 if me_w >= 1.0 else 0.0,
                1.0 if op_w >= 1.0 else 0.0,
                rnd_i,
            ]

        both = ext_me and ext_op
        if both:
            fb_raw = GEO.fighter_box_features_one(e_now.players[side], e_old.players[opp])
            fb_s = [
                fb_raw[0], fb_raw[1],
                _clip(fb_raw[2] / 320.0, -1.0, 3.0),
                _clip(fb_raw[3] / 320.0, -1.0, 3.0),
                _clip(fb_raw[4] / 320.0, -1.0, 3.0),
                _clip(fb_raw[5] / 320.0, -1.0, 3.0),
                _clip(fb_raw[6] / 320.0, -1.0, 3.0),
                _clip(fb_raw[7] / 320.0, -1.0, 3.0),
            ]
        else:
            fb_s = _ZERO_FIGHTER_BOX

        # Single-pass Objects + Threat Radar + 5-dim Causal Own-Setup Summary
        own_v2 = bool(e_now.flags & EXT_OBJ_V2) if ext_me else False
        en_v2 = bool(e_old.flags & EXT_OBJ_V2) if ext_op else False
        radar_s, own_sum, obj_e, obj_e_act, obj_e_mask, obj_b, obj_b_act, obj_b_mask = _object_section_one(
            me_objs, own_v2, me_char,
            op_objs, en_v2, op_char,
            side, mx, my, mvx, mvy, face, ox, oy,
            f, fo, e_now, e_old, opp_known, self._kn,
            radar_only=stems_only,
            me_is_sprinkle=me_is_sprinkle,
            op_is_sprinkle=op_is_sprinkle,
            object_stats=object_stats,
        )

        # Pure-Python vertical aim
        ovy_prev = float(prev_op_f.players[opp].vy) if prev_op_f is not None else 0.0
        mh = _hurt_extent_one(e_now.players[side] if ext_me else None, ext_me, my)
        oh = _hurt_extent_one(e_old.players[opp] if ext_op else None, ext_op, oy)
        vert = _vert_features_one(my, oy, ovy, ovy_prev, prev_op_f is not None, lag_eff, mh, oh, both, kk)

        rel_arr = np.array([rel_base + fb_s + radar_s + vert + own_sum], dtype=np.float32)

        # Structured Cards (dual-hand MV masking + delayed op_cards!)
        mv_on_me = (weather == MOUNTAIN_VAPOR) if mv_mask else False
        mv_on_op = ((weather == MOUNTAIN_VAPOR) or (fo_weather == MOUNTAIN_VAPOR)) if mv_mask else False

        me_slots, ci_me = _hand_slots_one(
            me_p.cards, me_char, e_now.players[side] if ext_me else None, ext_me,
            me_act, my, w_vis, mv_on_me, True, v14_p=v14_me, is_sprinkle=me_is_sprinkle,
            feature_variant=self.feature_variant,
        )
        op_slots, ci_op = _hand_slots_one(
            op_p.cards, op_char, e_old.players[opp] if ext_op else None, ext_op,
            op_act, oy, w_vis, mv_on_op, opp_known, v14_p=v14_op, is_sprinkle=op_is_sprinkle,
            feature_variant=self.feature_variant,
        )
        card_slots_arr = np.array([me_slots + op_slots], dtype=np.float32)
        card_idx_arr = np.array([ci_me + ci_op], dtype=np.int64)

        # Card global [1, 16] (P0-10: clip card_gauge / 500.0 to [0.0, 1.0])
        if ext_me:
            ep_me = e_now.players[side]
            my_cg = _clip(ep_me.card_gauge / 500.0, 0.0, 1.0)
            my_cc = float(ep_me.card_count)
            my_cg_rem = 1.0 - my_cg
            my_full = 1.0 if my_cc >= 5.0 else 0.0
        else:
            my_cg = my_cc = my_cg_rem = my_full = 0.0
        if ext_op:
            ep_op = e_old.players[opp]
            op_cg = _clip(ep_op.card_gauge / 500.0, 0.0, 1.0)
            op_cc = float(ep_op.card_count)
            op_cg_rem = 1.0 - op_cg
            op_full = 1.0 if op_cc >= 5.0 else 0.0
        else:
            op_cg = op_cc = op_cg_rem = op_full = 0.0

        pub_me = now[3][side]
        pub_op = old[3][opp] if opp_known else (0, 0, 0, 0)
        my_deck_rem = _clip(v14_me.deck_remaining / 20.0, 0.0, 1.0) if v14_me is not None else 0.0
        op_deck_rem = _clip(v14_op.deck_remaining / 20.0, 0.0, 1.0) if v14_op is not None else 0.0
        my_used = float(v14_me.hand_card_used) if v14_me is not None else float(pub_me[0])
        op_used = (float(v14_op.hand_card_used) if v14_op is not None else float(pub_op[0])) if opp_known else 0.0

        card_global_arr = np.array([[
            my_cg, my_cc / 5.0, my_cg_rem, my_full,
            op_cg, op_cc / 5.0, op_cg_rem, op_full,
            my_deck_rem, op_deck_rem,
            _clip(my_used / 20.0, 0.0, 2.0),
            _clip(op_used / 20.0, 0.0, 2.0),
            _clip(pub_op[1] / 4.0, 0.0, 2.0),
            _clip(pub_op[2] / 8.0, 0.0, 2.0),
            _clip(pub_me[1] / 4.0, 0.0, 2.0),
            _clip(pub_me[3] / 4.0, 0.0, 2.0),
        ]], dtype=np.float32)

        ids_arr = np.array([[
            T.act_row(me_char, me_act),
            T.act_row(op_char, op_act) if opp_known else 0,
            me_char + 1,
            op_char + 1 if opp_known else 0,
        ]], dtype=np.int64)
        w_id0 = (min(max(w_vis, 0), 21) if active else 21) + 1
        w_id1 = min(max(disp, 0), 21) + 1
        weather_ids_arr = np.array([[w_id0, w_id1]], dtype=np.int64)
        weather_arr = np.array([wx_tup], dtype=np.float32)

        out = dict(
            self=self_arr,
            opp=opp_arr,
            rel=rel_arr,
            card_slots=card_slots_arr,
            card_global=card_global_arr,
            weather=weather_arr,
            opp_profile=opp_prof_arr,
            ids=ids_arr,
            card_idx=card_idx_arr,
            weather_ids=weather_ids_arr,
            obj_e=obj_e,
            obj_e_act=obj_e_act,
            obj_e_mask=obj_e_mask,
            obj_b=obj_b,
            obj_b_act=obj_b_act,
            obj_b_mask=obj_b_mask,
            ext_ok=np.array([1.0 if ext_me else 0.0], dtype=np.float32),
        )

        if include_pend:
            pd = np.zeros((1, A.PEND_DIM), dtype=np.float32)
            kc = 0 if K < 0 else (A.K_MAX if K > A.K_MAX else int(K))
            pd[0, _PEND_K_COL[kc]] = 1.0
            if kc > 0 and pending:
                ego_i = -1 if face < 0.0 else 1
                lim_p = kc if kc < len(pending) else len(pending)
                seg_len = len(self.seg)
                cur_ms2 = (int(f.match_state) == 2)
                cur_rk = (int(f.current_round), int(f.p1_wins), int(f.p2_wins))
                for j in range(lim_p):
                    # P0-3: zero pre-flip pending slots (decided kc - j frames ago under opposite facing in same round)
                    age = kc - j
                    if age < seg_len:
                        dec_f = self.seg[-1 - age][0]
                        same_seg = (
                            (int(dec_f.match_state) == 2) == cur_ms2
                            and int(dec_f.current_round) == cur_rk[0]
                            and int(dec_f.p1_wins) == cur_rk[1]
                            and int(dec_f.p2_wins) == cur_rk[2]
                        )
                        if same_seg:
                            dec_ego = -1 if dec_f.players[side].face < 0 else 1
                            if dec_ego != ego_i:
                                continue
                    kx, ky, b = pending[j]
                    ex = int(kx) * ego_i
                    ex = -1 if ex < -1 else (1 if ex > 1 else ex)
                    ey = -1 if int(ky) < -1 else (1 if int(ky) > 1 else int(ky))
                    d = _DIR_TO_IDX.get((ex, ey), 0)
                    col = _PEND_SLOT_COL[j]
                    pd[0, col + d] = 1.0
                    bb = int(b) & 0x3F
                    if bb:
                        for bit in range(6):
                            if (bb >> bit) & 1:
                                pd[0, col + 9 + bit] = 1.0
            out["pend"] = pd

        if include_slow_evt:
            prev_me_f = now[4]
            if prev_me_f is None:
                rnd_chg = True
                pma, pmh = -1, 0
            else:
                rnd_chg = (
                    int(f.current_round) != int(prev_me_f.current_round)
                    or int(f.p1_wins) != int(prev_me_f.p1_wins)
                    or int(f.p2_wins) != int(prev_me_f.p2_wins)
                    or (int(prev_me_f.match_state) != 2 and int(f.match_state) == 2)
                )
                pm = prev_me_f.players[side]
                pma, pmh = _u16(pm.action), _u16(pm.hits)
            if prev_op_f is not None:
                po = prev_op_f.players[opp]
                po_known = po.face != 0
                poa, poh = _u16(po.action), _u16(po.hits)
            else:
                po_known = False
                poa, poh = -1, 0
            ev = A.slow_evt_one(
                me_act, _u16(me_p.hits), pma, pmh,
                op_act, _u16(op_p.hits), poa, poh,
                opp_known, po_known, rnd_chg,
            )
            out["slow_evt"] = np.array([[ev]], dtype=bool)

        return out

    def features(
        self,
        side: int,
        lag: int = 0,
        K: int = 0,
        pending=(),
        ext_drop: bool = False,
        weather_override=None,
        opp=None,
        stems_only: bool = False,
        opp_prev=None,
        opp_frame=None,
        *,
        object_stats=None,
    ):
        """Actor-fair single-frame V14 features (ZERO CTDE leakage, dual-hand MV mask, delayed op_cards)."""
        now = self.seg[-1]
        confirmed = opp is not None
        ready = len(self.seg) > lag
        old = self.seg[-1 - lag] if ready else self.seg_first
        if confirmed:
            ready = True
            ref = self.seg[-1 - min(lag, len(self.seg) - 1)]
            if self._confirmed_mode:
                # P1-4: Use confirmed-only Kind-7 profile & public card counters (zero speculative double-counting!)
                of_key = (
                    int(opp_frame)
                    if opp_frame is not None
                    else (int(opp[1].time) if opp[1] is not None else int(opp[0].seq))
                )
                c_pair = self._conf_by_frame.get(of_key)
                if c_pair is not None:
                    c_prof, c_pub = c_pair
                else:
                    c_prof = (self._conf_profile.as_tuple(0), self._conf_profile.as_tuple(1))
                    c_pub = (tuple(self._conf_pub_cards.totals[0]), tuple(self._conf_pub_cards.totals[1]))
                old = (opp[0], opp[1], c_prof, c_pub, opp_prev)
            else:
                old = (opp[0], opp[1], ref[2], ref[3], opp_prev)
            prev_op_f = opp_prev
            lag_eff = lag
        else:
            lag_eff = lag if ready else (len(self.seg) - 1)
            prev_op_f = self.seg[-2 - lag_eff][0] if len(self.seg) > lag_eff + 1 else None
        return self._assemble_one(
            side, now, old, ready, lag_eff, prev_op_f, K, pending, ext_drop, weather_override,
            mv_mask=True,
            aurora_mask=A.AURORA_MASK,
            include_pend=True,
            include_slow_evt=True,
            stems_only=stems_only,
            object_stats=object_stats,
        )

    def critic_features(self, side: int, ext_drop: bool = False, weather_override=None):
        """Lag=0 CTDE Critic-only observation dict (UNMASKED MV/Aurora + lag=0 objects + `c_priv [1, 26]`).
        NEVER merge into Actor dict!"""
        now = self.seg[-1]
        f = now[0]
        e_now = None if ext_drop else now[1]
        prev_f = now[4]
        out = self._assemble_one(
            side, now, now, True, 0, prev_f, 0, (), ext_drop, weather_override,
            mv_mask=False,
            aurora_mask=False,
            include_pend=False,
            include_slow_evt=False,
            stems_only=False,
        )
        v14_me = e_now.v14[side] if (e_now is not None and e_now.v14 is not None) else None
        v14_op = e_now.v14[1 - side] if (e_now is not None and e_now.v14 is not None) else None
        out["c_priv"] = np.array([_ctde_priv_one(v14_me) + _ctde_priv_one(v14_op)], dtype=np.float32)
        if prev_f is None:
            rb = 1.0
        else:
            rb = 1.0 if (
                int(f.current_round) != int(prev_f.current_round)
                or int(f.p1_wins) != int(prev_f.p1_wins)
                or int(f.p2_wins) != int(prev_f.p2_wins)
                or (int(prev_f.match_state) != 2 and int(f.match_state) == 2)
            ) else 0.0
        out["round_boundary"] = np.array([[rb]], dtype=np.float32)
        return out
