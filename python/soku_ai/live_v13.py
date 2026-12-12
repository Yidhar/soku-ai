"""Single-frame (live) v13 input assembly: the same numbers as assemble_v13.assemble for one sample, from protocol
Frames / Ext packets as they arrive, at a cost a 60 Hz agent can pay (tests/test_v13_live.py proves equality on real
matches with observation delay 2..4 and K = 0 / 2).

  lv = LiveV13(knowledge_version)
  lv.push(frame, ext)            every true frame, in order (ext None: no packet); lv.new_segment() at a round start
  x = lv.features(side, lag, K, pending)   pending: the K world keys decided but not executed, oldest first

Batch conventions mirrored here: the opponent of the view comes from the frame `lag` frames back inside the current
playable segment (before that frame exists: the segment's first frame, not observed - env.Delay's warm-up); hp,
spirit, hand, card gauges and the weather come from the newest frame; the opponent's habit rates are its cumulative
counts at the observed frame. Fighter, card, weather and pending blocks are plain Python (mirroring the numpy
formulas operation by operation); the game-knowledge block and the objects run the batched code on 1-2 rows.
"""
import math
from collections import deque

import numpy as np

from . import assemble_v13 as A
from . import tables_v13 as T
from .features_v13 import flags as FL
from .features_v13 import geometry as GEO
from .game_knowledge import NA
from .protocol import EXT_OBJ_V2
from .weather_table import AURORA, CLEAR, CLOUDY, EFFECT_TABLE, N_WEATHERS

_X = A.X_MAX
_ACT_CLASS = None


def _action_class_lut():
    global _ACT_CLASS
    if _ACT_CLASS is None:
        from .opp_pred import action_class
        _ACT_CLASS = [action_class(a) for a in range(1024)]
    return _ACT_CLASS


def _clip(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _lg(v):
    return math.log1p(v if v > 0.0 else 0.0) / 4.0


def _i8(v):
    return ((int(v) + 128) & 0xFF) - 128


def _u16(v):
    return int(v) & 0xFFFF


def _i16(v):
    return ((int(v) + 32768) & 0xFFFF) - 32768


def slot_levels(sk, char):
    """assemble_v13._slot_levels for one skills byte string (0xFF -> 0, best over the slot's 3 variants, max 4)."""
    ns = 5 if char == 4 else 4
    out = []
    for slot in range(5):
        best = 0
        for var in range(3):
            sid = var * ns + slot
            v = sk[min(sid, 15)]
            v = 0 if v == 0xFF else v
            best = max(best, v if (slot < ns and sid < 16) else 0)
        out.append(min(best, 4))
    return out


def fighter_row(p, hp, sp, face_ego, e, ok, own_keys, skill_mask):
    """assemble_v13._fighter for one fighter (p: protocol.Fighter of the source frame, hp / sp: hp and raw spirit
    from the newest frame, e: its ExtFighter or None, ok: ext present, skill_mask: 5 bools)."""
    # the training cache stores these fields as u16 / i16 / i8 (wire_cache._parse_single_shard): same wrap here
    sp = _u16(sp)
    sp = 0.0 if sp > 1000 else float(sp)
    out = [p.x / _X, p.y / 1000.0, _clip(p.vx * face_ego / 16.0, -4, 4), _clip(p.vy / 16.0, -4, 4),
           _i16(hp) / 10000.0, sp / 1000.0, _u16(p.max_spirit) / 1000.0, _clip(_u16(p.spirit_regen_delay) / 120.0, 0, 2),
           _clip(_u16(p.time_with_broken_orb) / 300.0, 0, 2), _clip(_u16(p.untech) / 100.0, 0, 2),
           _clip(_u16(p.limit) / 100.0, 0, 2), _clip(float(_u16(p.air)), 0, 1), _clip(_i16(p.flight) / 1000.0, -2, 2),
           _clip(_i16(p.graze_timer) / 60.0, 0, 2), _clip(float(_i8(p.graze_frame)), 0, 1),
           _clip(_i8(p.ground_dash_count) / 5.0, 0, 2), _clip(_u16(p.hits) / 50.0, 0, 2),
           _clip(_u16(p.damage) / 10000.0, 0, 2)]
    nz = A.FIGHTER_DIM - len(out)
    if not ok or e is None:
        return out + [0.0] * nz
    out += [1.0, _clip(e.frame / 120.0, 0, 2), _clip(e.hitstop / 30.0, 0, 2), e.n_attack / 5.0, e.n_hurt / 5.0,
            _clip(e.time_stop / 120.0, 0, 2), e.card_count / 5.0, e.card_gauge / 500.0, _clip(float(e.combo_rate), 0, 2),
            _clip(e.combo_limit / 100.0, 0, 3), _clip(float(e.speed_power), 0, 3), _clip(float(e.attack_power), 0, 3),
            _clip(float(e.defense_power), 0, 3), _clip(e.sor_timer / 600.0, -1, 2), _clip(e.heal_timer / 600.0, -1, 2),
            _lg(e.grimoires), _lg(e.fans), _lg(float(e.dolls)), _lg(float(e.rod)), _lg(e.dragon_star), _lg(e.drops),
            _lg(e.drop_timer)]
    out += [float((e.correction >> i) & 1) for i in range(8)]
    fw = -1.0 if p.face < 0 else 1.0
    ks = [float(k) for k in e.keys]
    out += [_clip(ks[0] * fw, -60, 60) / 60.0 * own_keys, _clip(ks[1], -60, 60) / 60.0 * own_keys]
    out += [_clip(k, 0, 60) / 60.0 * own_keys for k in ks[2:]]
    sk = e.skills
    ns = 5 if p.character == 4 else 4
    lv, av = [], []
    for i in range(16):
        vis = skill_mask[i % ns] and i < 3 * ns
        a = sk[i] != 0xFF and vis
        av.append(1.0 if a else 0.0)
        lv.append(min(sk[i], 4) / 4.0 if a else 0.0)
    out += lv + av
    for slot, best in enumerate(slot_levels(sk, p.character)):
        out.append(best / 4.0 * skill_mask[slot])
    out += [float(v) for v in FL.attack_flag_features_one(e.attack_flags)]
    nh = min(e.n_hurt, 5)
    if nh > 0:
        hb = e.hurt[:nh]
        hl = min(float(b[0]) for b in hb); hr = max(float(b[2]) for b in hb)
        ht = min(float(b[1]) for b in hb); hbm = max(float(b[3]) for b in hb)
        out += [(hr - hl) / 128.0, (hbm - ht) / 128.0, (-ht - p.y) / 256.0]
    else:
        out += [0.0, 0.0, 0.0]
    return out


def _fighter_box_arrays(e):
    """assemble_v13._fighter_boxes for one ExtFighter (rotated attack boxes as their bounding box)."""
    hb = np.asarray(e.hurt, np.float64).reshape(1, 5, 4)
    ab = np.asarray(e.attack, np.float64).reshape(1, 5, 4).copy()
    for i in range(5):
        if (e.attack_rot >> i) & 1:
            l, t = ab[0, i, 0], ab[0, i, 1]
            p1x, p1y, p2x, p2y = (float(v) for v in e.attack_rot_box[i])
            xs = (l, l + p1x, l + p1x + p2x, l + p2x)
            ys = (t, t + p1y, t + p1y + p2y, t + p2y)
            ab[0, i] = (min(xs), min(ys), max(xs), max(ys))
    return hb, np.array([min(e.n_hurt, 5)]), ab, np.array([min(e.n_attack, 5)])


class _Cache:
    """The few RawWireCache arrays knowledge_block_from_cache reads, for frames [now, old]."""

    def __init__(self, now, old):
        fr = (now, old)
        self.p_u16 = np.array([[(p.action, p.sequence, p.pose, p.sub) + (0,) * 9 for p in f.players] for f in fr],
                              dtype=np.int64)
        self.p_i8 = np.array([[(p.face, p.character) + (0,) * 5 for p in f.players] for f in fr], dtype=np.int64)


class LiveV13:
    def __init__(self, knowledge_version=None, max_lag=9):
        self.kv = knowledge_version
        self.max_lag = max_lag
        self.reset()

    def reset(self):
        """A new match: clears the history and the per-match counters."""
        self.t = -1
        self.prev_act = [None, None]
        self.onsets = [[0] * 12, [0] * 12]
        self.new_segment()

    def new_segment(self):
        """A new playable segment (round start): the opponent is not observed until `lag` frames exist again."""
        self.seg = deque(maxlen=self.max_lag + 2)        # + 1: the frame before the oldest observable one (vy history)
        self.seg_first = None

    def push(self, frame, ext):
        self.t += 1
        lut = _action_class_lut()
        for s in (0, 1):
            a = frame.players[s].action
            if self.prev_act[s] is not None and a != self.prev_act[s]:
                self.onsets[s][lut[min(max(a, 0), 1023)]] += 1
            self.prev_act[s] = a
        item = (frame, ext, (tuple(self.onsets[0]), tuple(self.onsets[1])), self.t)
        if self.seg_first is None:
            self.seg_first = item
        self.seg.append(item)

    def replace_last(self, frame, ext):
        """The newest frame again with a corrected state (giuroll can repeat a frame number after raising its delay
        during a rollback): replaces the newest entry instead of adding a frame."""
        if not self.seg:
            return self.push(frame, ext)
        item = self.seg[-1]
        self.seg[-1] = (frame, ext, item[2], item[3])
        if self.seg_first is item:
            self.seg_first = self.seg[-1]

    def features(self, side, lag=0, K=0, pending=(), ext_drop=False, weather_override=None, opp=None,
                 stems_only=False, opp_prev=None):
        """opp = (frame, ext) of the opponent's source (live netplay: the confirmed snapshot of frame F - L): the
        opponent block and the enemy objects come from it instead of the entry `lag` frames back (whose habit
        counters are still used). stems_only: the object token pools stay empty (their per-object game knowledge /
        trigger work is skipped); every input the six base stems read (self, opp, rel incl. the object radar, card,
        pend, weather) is exact - the PPO critic's column (ppo_v13.encode_critic reads only those).
        opp_prev: with `opp`, the frame before it (its opponent vy feeds the vertical height extrapolation; without
        it the extrapolation has no gravity term, as at a segment start)."""
        now = self.seg[-1]
        confirmed = opp is not None                      # (`opp` becomes the opponent's side index below)
        ready = len(self.seg) > lag
        old = self.seg[-1 - lag] if ready else self.seg_first
        if opp is not None:
            ready = True
            ref = self.seg[-1 - min(lag, len(self.seg) - 1)]
            old = (opp[0], opp[1], ref[2], ref[3])
        f, fo = now[0], old[0]
        opp = 1 - side
        me_p, op_p_now, op_p = f.players[side], f.players[opp], fo.players[opp]
        e_now = None if ext_drop else now[1]
        e_old = None if ext_drop else old[1]
        ext_me = e_now is not None
        opp_known = ready and op_p.face != 0
        ext_op = e_old is not None and opp_known
        face = -1.0 if me_p.face < 0 else 1.0
        me = fighter_row(me_p, me_p.hp, me_p.spirit, 1.0, e_now.players[side] if ext_me else None, ext_me, 1.0,
                         (True,) * 5)
        if opp_known:
            op = fighter_row(op_p, op_p_now.hp, op_p_now.spirit, (-1.0 if op_p.face < 0 else 1.0) * face,
                             e_old.players[opp] if ext_op else None, ext_op,
                             0.0, (True,) * 5)
        else:
            op = [0.0] * A.FIGHTER_DIM
        # game knowledge (the batched function on a 2-frame cache: row 0 = now, row 1 = the observed opponent frame)
        from .wire_cache_v12 import knowledge_block_from_cache
        pframe = np.zeros((1, 2), np.int64)
        pframe[0, side] = now[1].players[side].frame if (now[1] is not None) else 0
        pframe[0, opp] = old[1].players[opp].frame if (old[1] is not None) else 0
        kb = knowledge_block_from_cache(_Cache(f, fo), np.array([0]), np.array([side]), np.array([opp_known]),
                                        np.array([ext_op]), pframe, version=self.kv, g_opp=np.array([1]))
        h = (kb.shape[1] - 2 * NA) // 2
        kn_me = np.concatenate((kb[0, :NA], kb[0, 2 * NA:2 * NA + h]))
        kn_op = np.concatenate((kb[0, NA:2 * NA], kb[0, 2 * NA + h:])) * float(opp_known)
        cnt, t_old = old[2][opp], old[3]
        mins = max(t_old, 60) / 3600.0
        habit = [min(cnt[k] / mins / 30.0, 2.0) * opp_known for k in range(12)] + [min(t_old / 18000.0, 2.0) * opp_known]
        self_num = me + kn_me.tolist()
        opp_num = op + kn_op.tolist() + habit + [float(opp_known)]

        # relative
        mx, my, mvx, mvy = float(me_p.x), float(me_p.y), float(me_p.vx), float(me_p.vy)
        ox, oy, ovx, ovy = float(op_p.x), float(op_p.y), float(op_p.vx), float(op_p.vy)
        ofc = -1.0 if op_p.face < 0 else 1.0
        dx, dy = (ox - mx) * face, oy - my
        kk = 1.0 if opp_known else 0.0
        osp = float(op_p_now.spirit)
        blocking = 150 <= op_p.action <= 166
        sgn = lambda v: (v > 0) - (v < 0)
        rel = [dx / _X, dy / 1000.0, abs(dx) / _X, math.hypot(dx, dy) / _X, _clip((ovx * ofc * face - mvx) / 16.0, -4, 4),
               _clip((ovy - mvy) / 16.0, -4, 4), float(sgn(ox - mx) == face), float(sgn(mx - ox) == ofc), 0.0,
               min(ox, _X - ox) / 640.0, 0.0, 1.0, float(osp < 200), float(osp < 250 and blocking),
               _clip(me_p.hits / 30.0, 0, 2), _clip(op_p_now.hits / 30.0, 0, 2)]
        rel = [v * kk for v in rel]
        rel[8] = min(mx, _X - mx) / 640.0
        rel[10] = (mx if face > 0 else _X - mx) / _X
        rel[11] = kk
        if ext_me and ext_op:
            fb = GEO.fighter_box_features(_fighter_box_arrays(e_now.players[side]), _fighter_box_arrays(e_old.players[opp]))[0]
            rel += [float(v) if i < 2 else _clip(v / 320.0, -1.0, 3.0) for i, v in enumerate(fb)]
        else:
            rel += [0.0] * len(GEO.FIGHTER_BOX_COLS)

        # objects
        objs = []
        if ext_me:
            objs += [(eo, True, side, f) for eo in e_now.objects[side]]
        if ext_op:
            objs += [(eo, False, opp, fo) for eo in e_old.objects[opp]]
        E = len(objs)
        v2s = [bool(src_ext.flags & EXT_OBJ_V2) for src_ext in
               ([e_now] * (len(e_now.objects[side]) if ext_me else 0) + [e_old] * (len(e_old.objects[opp]) if ext_op else 0))]
        raw = np.array([GEO.object_geo_raw(eo, v2) for (eo, *_), v2 in zip(objs, v2s)], np.int64).reshape(E, len(GEO.GEO_RAW_COLS))
        of = {n: np.array([getattr(eo, n) for eo, *_ in objs], np.int64) for n in A.OBJ_FIELDS}
        oxyv = np.array([(eo.x, eo.y, eo.vx, eo.vy) for eo, *_ in objs], np.float64).reshape(E, 4)
        own = np.array([o[1] for o in objs], bool)
        oside = np.array([o[2] for o in objs], np.int64)
        ochar = np.array([o[3].players[o[2]].character for o in objs], np.int64)
        F, Fxy = self._fctx(f, fo, side, opp_known, now[1], old[1])
        me4 = np.array([[mx, my, mvx, mvy]])
        radar_s, pools = A.object_section(of, raw, ochar, oxyv, np.zeros(E, np.int64), own, oside, F, Fxy, me4,
                                          np.array([face]), 1, radar_only=stems_only)
        rel += radar_s[0].tolist()
        # vertical aim (assemble_v13.vert_features): the observed opponent frame, lag and the frame before it
        if confirmed:
            prev_f = opp_prev
            lag_eff = lag
        else:
            lag_eff = lag if ready else len(self.seg) - 1
            prev_f = self.seg[-2 - lag_eff][0] if len(self.seg) > lag_eff + 1 else None
        ovy_prev = float(prev_f.players[opp].vy) if prev_f is not None else 0.0
        hb = lambda ep: (np.array([list(ep.hurt[:5]) + [(0, 0, 0, 0)] * (5 - len(ep.hurt[:5]))], np.float64),
                         np.array([min(ep.n_hurt, 5)]))
        no_box = (np.zeros((1, 5, 4)), np.zeros(1, np.int64))
        mh = hb(e_now.players[side]) if ext_me else no_box
        oh = hb(e_old.players[opp]) if ext_op else no_box
        vert = A.vert_features(np.array([my]), np.array([oy]), np.array([ovy]), np.array([ovy_prev]),
                               np.array([prev_f is not None]), np.array([lag_eff]),
                               A.hurt_extent(mh[0], mh[1], np.array([my])), A.hurt_extent(oh[0], oh[1], np.array([oy])),
                               np.array([ext_me and ext_op]), np.array([kk]))
        rel += vert[0].tolist()
        obj_e, obj_e_act, obj_e_mask, obj_b, obj_b_act, obj_b_mask = pools

        # cards
        me_char, op_char = me_p.character, op_p_now.character
        me_cards = list(me_p.cards)
        applied = f.weather if weather_override is None else weather_override[0]
        op_cards = [T.NO_CARD] * 5 if applied == A.MOUNTAIN_VAPOR else list(op_p_now.cards)
        ci_me = T.card_index(np.full(5, me_char), np.array(me_cards))
        ci_op = T.card_index(np.full(5, op_char), np.array(op_cards))
        weather, disp, counter = (f.weather, f.displayed_weather, float(f.weather_counter)) if weather_override is None \
            else (int(weather_override[0]), int(weather_override[1]), float(weather_override[2]))
        active = 0 <= weather < CLEAR
        w_vis = AURORA if (active and disp == AURORA and A.AURORA_MASK) else weather

        def hand(cards, ci, costs):
            has = [c < T.NO_CARD for c in cards]
            n = sum(has)
            out = []
            sem = T.CARD_SEM
            for k in range(5):
                if not has[k]:
                    out += [0.0] * len(A.CARD_SLOT)
                    continue
                cs = float(min(costs[k], 5))
                out += [1.0, cs / 5.0, float(cs <= n)] + [float(v) for v in sem[ci[k], :3]] + \
                       [float(v) for v in A._CARD_FUNC[ci[k]]]
            return out, n

        def costs(cards, ci, s_):
            out = []
            for k in range(5):
                base = int(e_now.players[s_].card_cost[k]) if ext_me else int(T.CARD_COST[ci[k]])
                if base >= T.NO_CARD:
                    base = int(T.CARD_COST[ci[k]])
                if w_vis == CLOUDY and cards[k] >= 200 and base > 1:
                    base -= 1
                out.append(base)
            return out
        hm, n_me = hand(me_cards, ci_me, costs(me_cards, ci_me, side))
        ho, n_op = hand(op_cards, ci_op, costs(op_cards, ci_op, opp))
        gauge = []
        for s_ in (side, opp):
            if ext_me:
                cg = e_now.players[s_].card_gauge / 500.0
                cc = float(e_now.players[s_].card_count)
                gauge += [cg, cc / 5.0, 1.0 - cg, float(cc >= 5)]
            else:
                gauge += [0.0, 0.0, 0.0, 0.0]
        card = hm + ho + gauge

        # weather
        fc = (not active) and 0 <= disp < CLEAR
        st = [float(active), counter / 1000.0 if active else 0.0, counter / 1000.0 if fc else 0.0,
              float(fc and counter >= 850), float(active and counter <= 150)]
        eff = EFFECT_TABLE[min(max(w_vis, 0), N_WEATHERS)].tolist() if active else [0.0] * EFFECT_TABLE.shape[1]
        pv = (EFFECT_TABLE[min(max(disp, 0), N_WEATHERS)] * _clip(counter / 999.0, 0, 1)).tolist() if fc \
            else [0.0] * EFFECT_TABLE.shape[1]
        wx = st + eff + pv

        # pending keys
        pd = np.zeros((1, A.PEND_DIM), np.float32)
        pd[0, int(A.pend_k_col(min(max(K, 0), A.K_MAX)))] = 1.0
        ego = -1 if face < 0 else 1
        for j, key in enumerate(list(pending)[:min(K, A.K_MAX)]):
            kx, ky, b = key
            d = int(A.dir_index(int(kx) * ego, int(ky)))
            c = A.pend_slot_col(j)
            pd[0, c + d] = 1.0
            for i in range(6):
                pd[0, c + 9 + i] = (int(b) & 0x3F) >> i & 1
        ids = np.array([[int(T.act_index(me_char, me_p.action)),
                         int(T.act_index(op_p.character, op_p.action)) if opp_known else 0,
                         me_char + 1, op_char + 1 if opp_known else 0]], np.int64)
        f32 = lambda v: np.nan_to_num(np.asarray([v], np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return dict(self=f32(self_num), opp=f32(opp_num), rel=f32(rel), card=f32(card), pend=pd, weather=f32(wx),
                    ids=ids, card_idx=np.concatenate((ci_me, ci_op))[None],
                    weather_ids=np.array([[(min(max(w_vis, 0), 21) if active else 21) + 1, min(max(disp, 0), 21) + 1]],
                                         np.int64),
                    obj_e=obj_e, obj_e_act=obj_e_act, obj_e_mask=obj_e_mask, obj_b=obj_b, obj_b_act=obj_b_act,
                    obj_b_mask=obj_b_mask, ext_ok=np.array([float(ext_me)], np.float32))

    def _fctx(self, f, fo, side, opp_known, e_now, e_old):
        from .object_triggers import FC_ACT, FC_DIM, FC_FRAME, FC_LV0, FC_TS, FC_VIS, TS_MAX
        F = np.zeros((1, 2, FC_DIM), np.int64)
        Fxy = np.zeros((1, 2, 2))
        for fr, ex, sd, vis in ((f, e_now, side, True), (fo, e_old, 1 - side, opp_known)):
            p = fr.players[sd]
            F[0, sd, FC_VIS] = vis and p.face != 0
            F[0, sd, FC_ACT:FC_ACT + 3] = (p.action, p.sequence, p.pose)
            if ex is not None:
                pe = ex.players[sd]
                F[0, sd, FC_FRAME] = pe.frame
                F[0, sd, FC_TS] = min(max(pe.time_stop, 0), TS_MAX)
                F[0, sd, FC_LV0:] = slot_levels(pe.skills, p.character)
            Fxy[0, sd] = (p.x, p.y)
        return F, Fxy
