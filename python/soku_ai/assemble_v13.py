"""v13 input assembly from training blocks (blocks_v13.Block), vectorized over a batch of samples.

A sample is the view of player `side` at frame g_me, the opponent (fighter, objects, packet) observed at frame g_opp
(drifting observation delay; `ready` False = not observed yet: unknown opponent, like env.Delay's warm-up), the
input-delay mode K (0..3) and the K world keys already decided but not executed (oldest first, = env.pending_keys /
run_agent's `decided` queue). hp / spirit / hand of the opponent come from g_me (shown on the HUD).

Output (numpy; widths in GROUP_DIMS):
  self, opp       fighter blocks (FIGHTER_COLS + game knowledge 60 + habit (opp only) + known flag (opp only))
  rel             relative geometry, crush / combo window, fighter box distances (features_v13.geometry), 32-dim
                  enemy threat radar (features_v13.threat.threat_radar)
  card            5 slots x 10 (mine), 5 x 10 (opponent), 8 gauge dims
  pend            input-delay K one-hot + K_MAX = 8 slots x 15 (ego direction 9 + buttons 6), laid out so that the
                  v13.0-v13.2 layout (K 0..3: one-hot 4 + 3 slots) is its first 49 columns:
                  [K=0..3 (4)] [slots 0..2 (45)] [K=4..8 (5)] [slots 3..7 (75)] = 129 (pend_k_col / pend_slot_col)
  weather         5 state dims of the spec + effects of the active weather (weather_table) + effects of the forecast
  ids             int64 [N, 4]: act row (me), act row (opp, 0 unknown), char + 1 (me), char + 1 (opp, 0 unknown)
  card_idx        int64 [N, 10]: card rows, my 5 slots then the opponent's
  weather_ids     int64 [N, 2]: active weather + 1 (1..22; 22 = none) and displayed weather + 1 (fairness: under Aurora
                  the active id is Aurora's and its effects row is Aurora's - the HUD hides the copied weather)
  obj_e / obj_e_act / obj_e_mask   enemy threat pool [N, E_ENEMY, OBJ_DIM] (admission: live threat | dormant |
                  attack ahead | armed), nearest box edge first
  obj_b / obj_b_act / obj_b_mask   background pool [N, E_BACK, OBJ_DIM] (own objects, harmless enemy objects)
  ext_ok          float [N]: my frame has an extension packet (False -> ext parts zero)
Feature conventions follow the verified facts of features_v13 (track E): box y down (world y = -box y), object x
speed in its own facing, live threat = active & n_attack > 0 & (collision_limit > 0 | collision_type == 0) with the
v1-packet fallback, attack-flag bits per features_v13.flags.
"""
import numpy as np

from . import tables_v13 as T
from .features_v13 import flags as FL
from .features_v13 import geometry as GEO
from .features_v13 import threat as TH
from .features_v13 import triggers as TRG
from .game_knowledge import NA
from .protocol import EXT_OBJ_V2
from .weather_table import AURORA, CLEAR, CLOUDY, EFFECT_TABLE, EFFECTS, N_WEATHERS

E_ENEMY = 24
E_BACK = 32
K_MAX = 8                 # own input delay K 0..8 (delay-8; v13.0-v13.2 had 3, see PEND_DIM)
K_MAX_OLD = 3
X_MAX = 1280.0
KN_POSE = 28
OPP_SKILLS = "all"      # skill levels change only through card uses both players see; "revealed": used slots only
AURORA_MASK = True

# ---- helpers --------------------------------------------------------------------------------------------------


def _bits(v, n):
    v = np.asarray(v, dtype=np.int64)
    return ((v[..., None] >> np.arange(n)) & 1).astype(np.float32)


def _lg(v, s=4.0):
    return np.log1p(np.maximum(np.asarray(v, dtype=np.float64), 0.0)) / s


def dir_index(kx, ky):
    """env.DIR index of an (x, y) stick direction in {-1, 0, 1}^2."""
    from .env import DIR
    lut = np.zeros((3, 3), dtype=np.int64)
    for i, (x, y) in enumerate(DIR):
        lut[x + 1, y + 1] = i
    return lut[np.clip(np.asarray(kx, np.int64), -1, 1) + 1, np.clip(np.asarray(ky, np.int64), -1, 1) + 1]


def ego_key(kx, ky, btns, face):
    """(ego direction index, buttons [.., 6]) of world keys for a player facing `face` (env.Macro / pending_block)."""
    ego = np.where(np.asarray(face) < 0, -1, 1)
    return dir_index(np.asarray(kx, np.int64) * ego, ky), _bits(np.asarray(btns, np.int64) & 0x3F, 6)


def _slot_levels(skills, char):
    sk = np.asarray(skills, dtype=np.int64)
    sk = np.where(sk == 0xFF, 0, sk)
    ns = np.where(np.asarray(char) == 4, 5, 4)[..., None]
    out = np.zeros(sk.shape[:-1] + (5,), dtype=np.int64)
    for slot in range(5):
        for var in range(3):
            sid = var * ns + slot
            v = np.take_along_axis(sk, np.clip(sid, 0, 15), -1)[..., 0]
            out[..., slot] = np.maximum(out[..., slot], np.where((slot < ns[..., 0]) & (sid[..., 0] < 16), v, 0))
    return np.minimum(out, 4)


_MATCH_LRU = 16


def _per_match(block, key, k, fn):
    """fn(f0, f1) for match k of the block, cached in a small LRU (memory independent of the block size)."""
    lru = block.__dict__.setdefault("_lru_" + key, {})
    v = lru.get(k)
    if v is None:
        m = block.matches[k]
        v = fn(m["frame_start"], m["frame_end"])
        if len(lru) >= _MATCH_LRU:
            lru.pop(next(iter(lru)))
        lru[k] = v
    return v


_CLASS_LUT = None


def _class_lut():
    global _CLASS_LUT
    if _CLASS_LUT is None:
        from .opp_pred import action_class
        _CLASS_LUT = np.asarray([action_class(a) for a in range(1024)], dtype=np.int64)
    return _CLASS_LUT


HABIT_VERSION = "habit_v13.1"


def habit_counts_match(block, f0, f1):
    """int [F_match, 2, 12]: cumulative onset counts of the 12 opp_pred action classes in match [f0, f1)."""
    act = np.asarray(block.cache.p_u16[f0:f1, :, 0], dtype=np.int64)
    cls = _class_lut()[np.clip(act, 0, 1023)]
    ch = np.zeros(act.shape, bool)
    ch[1:] = act[1:] != act[:-1]
    onset = (ch[..., None] & (cls[..., None] == np.arange(12))).astype(np.int32)
    return np.cumsum(onset, axis=0, dtype=np.int32)


def habit_store(block):
    """Memory-mapped precomputed habit prefix counts (tools/build_labels_v13.py) or None."""
    if "_habit_store" not in block.__dict__:
        from pathlib import Path
        import json
        d = Path(block.root) / "habit_v13"
        st = None
        if (d / "habit.json").is_file():
            info = json.loads((d / "habit.json").read_text(encoding="utf-8"))
            if info.get("version") == HABIT_VERSION and info.get("complete"):
                st = np.load(d / "cum.npy", mmap_mode="r")
        block.__dict__["_habit_store"] = st
    return block.__dict__["_habit_store"]


def habit_rates(block, g, s):
    """[N, 13]: per-minute onset rates of the 12 opp_pred action classes of player s up to frame g in its match
    (rate / 30, capped 2) and elapsed match time / 5 min. Counts come from the precomputed store when the block has
    one (same integers), else from the match slice (small LRU)."""
    g = np.asarray(g, np.int64)
    s = np.broadcast_to(np.asarray(s, np.int64), g.shape)
    st = habit_store(block)
    if st is not None:
        km = block.match_of(g)
        t = (g - block.match_start[km]).astype(np.float64)
        mins = np.maximum(t, 60) / 3600.0
        rate = np.asarray(st[g, s], np.int32) / mins[:, None]
        return np.concatenate((np.minimum(rate / 30.0, 2.0), np.minimum(t / 18000.0, 2.0)[:, None]), 1)
    out = np.zeros((len(g), 13))
    km = block.match_of(g)

    def build(f0, f1):
        act = np.asarray(block.cache.p_u16[f0:f1, :, 0], dtype=np.int64)
        cls = _class_lut()[np.clip(act, 0, 1023)]
        ch = np.zeros(act.shape, bool)
        ch[1:] = act[1:] != act[:-1]
        onset = (ch[..., None] & (cls[..., None] == np.arange(12))).astype(np.int32)
        return np.cumsum(onset, axis=0, dtype=np.int32)
    for k in np.unique(km):
        sel = km == k
        cum = _per_match(block, "habit", int(k), build)
        loc = g[sel] - block.match_start[k]
        t = loc.astype(np.float64)
        mins = np.maximum(t, 60) / 3600.0
        rate = cum[loc, s[sel]] / mins[:, None]
        out[sel] = np.concatenate((np.minimum(rate / 30.0, 2.0), np.minimum(t / 18000.0, 2.0)[:, None]), 1)
    return out


def revealed_slots(block, g, s):
    g = np.asarray(g, np.int64)
    s = np.broadcast_to(np.asarray(s, np.int64), g.shape)
    out = np.zeros((len(g), 5), bool)
    km = block.match_of(g)

    def build(f0, f1):
        act = np.asarray(block.cache.p_u16[f0:f1, :, 0], dtype=np.int64)
        sk = (act >= 500) & (act < 600)
        slot = np.clip((act - 500) // 20, 0, 4)
        used = sk[..., None] & (slot[..., None] == np.arange(5))
        return np.maximum.accumulate(used, axis=0)
    for k in np.unique(km):
        sel = km == k
        out[sel] = _per_match(block, "revealed", int(k), build)[g[sel] - block.match_start[k], s[sel]]
    return out


# ---- fighters -------------------------------------------------------------------------------------------------

FIGHTER_COLS = (
    ("x", "y", "vx_ego", "vy", "hp", "spirit", "max_spirit", "regen_delay", "broken_orb", "untech", "limit", "air",
     "flight", "graze_timer", "graze_frame", "dash_count", "hits", "damage")
    + ("ext_ok", "frame", "hitstop", "n_attack", "n_hurt", "time_stop", "card_count", "card_gauge", "combo_rate",
       "combo_limit", "speed_power", "attack_power", "defense_power", "sor_timer", "heal_timer", "grimoires", "fans",
       "dolls", "rod", "dragon_star", "drops", "drop_timer")
    + tuple(f"correction{i}" for i in range(8)) + tuple(f"keyhold{i}" for i in range(8))
    + tuple(f"skill_lv{i}" for i in range(16)) + tuple(f"skill_on{i}" for i in range(16))
    + tuple(f"slot_lv{i}" for i in range(5)) + tuple(f"af_{c}" for c in FL.FLAG_COLS)
    + ("hurt_w", "hurt_h", "hurt_top"))
FIGHTER_DIM = len(FIGHTER_COLS)


def _fighter(block, gw, ghp, s, face_ego, ext_ok, own_keys, skill_mask):
    c, x = block.cache, block.x
    f32 = np.asarray(c.p_f32[gw, s], np.float64)
    u16 = np.asarray(c.p_u16[gw, s], np.float64)
    i16 = np.asarray(c.p_i16[gw, s], np.float64)
    i8 = np.asarray(c.p_i8[gw, s], np.float64)
    hp = np.asarray(c.p_i16[ghp, s, 0], np.float64)
    sp = np.asarray(c.p_u16[ghp, s, 4], np.float64)
    sp = np.where(sp > 1000, 0.0, sp)
    # Fighter.vx is in the fighter's own facing frame (world vx = vx * face; checked 98% on replays):
    # face_ego = that fighter's facing * the viewer's facing turns it into the viewer's ego frame
    cols = [f32[:, 0] / X_MAX, f32[:, 1] / 1000.0, np.clip(f32[:, 2] * face_ego / 16.0, -4, 4),
            np.clip(f32[:, 3] / 16.0, -4, 4), hp / 10000.0, sp / 1000.0, u16[:, 10] / 1000.0,
            np.clip(u16[:, 11] / 120.0, 0, 2), np.clip(u16[:, 12] / 300.0, 0, 2), np.clip(u16[:, 5] / 100.0, 0, 2),
            np.clip(u16[:, 6] / 100.0, 0, 2), np.clip(u16[:, 7], 0, 1), np.clip(i16[:, 1] / 1000.0, -2, 2),
            np.clip(i16[:, 2] / 60.0, 0, 2), np.clip(i8[:, 5], 0, 1), np.clip(i8[:, 6] / 5.0, 0, 2),
            np.clip(u16[:, 8] / 50.0, 0, 2), np.clip(u16[:, 9] / 10000.0, 0, 2)]
    ok = ext_ok.astype(np.float64)
    p = lambda n: np.asarray(getattr(x, "p_" + n)[gw, s], np.float64)
    ext = [np.ones(len(gw)), np.clip(p("frame") / 120.0, 0, 2), np.clip(p("hitstop") / 30.0, 0, 2),
           p("n_attack") / 5.0, p("n_hurt") / 5.0, np.clip(p("time_stop") / 120.0, 0, 2), p("card_count") / 5.0,
           p("card_gauge") / 500.0, np.clip(p("combo_rate"), 0, 2), np.clip(p("combo_limit") / 100.0, 0, 3),
           np.clip(p("speed_power"), 0, 3), np.clip(p("attack_power"), 0, 3), np.clip(p("defense_power"), 0, 3),
           np.clip(p("sor_timer") / 600.0, -1, 2), np.clip(p("heal_timer") / 600.0, -1, 2), _lg(p("grimoires")),
           _lg(p("fans")), _lg(p("dolls")), _lg(p("rod")), _lg(p("dragon_star")), _lg(p("drops")), _lg(p("drop_timer"))]
    out = np.concatenate((np.stack(cols, 1), np.stack(ext, 1) * ok[:, None]), 1)
    corr = _bits(x.p_correction[gw, s], 8) * ok[:, None]
    kr = np.asarray(x.p_keys[gw, s], np.float64)          # [N, 8]: 0 left/right (world, signed), 1 up/down (signed)
    fw = np.where(np.asarray(c.p_i8[gw, s, 0]) < 0, -1.0, 1.0)
    keys = np.concatenate((np.clip(kr[:, :1] * fw[:, None], -60, 60), np.clip(kr[:, 1:2], -60, 60),
                           np.clip(kr[:, 2:], 0, 60)), 1) / 60.0 * (ok * own_keys)[:, None]
    sk = np.asarray(x.p_skills[gw, s], np.int64)
    char = np.asarray(c.p_i8[gw, s, 1], np.int64)
    ns = np.where(char == 4, 5, 4)[:, None]
    ids = np.arange(16)[None, :]
    vis = np.take_along_axis(skill_mask, np.clip(ids % ns, 0, 4), 1) & (ids < 3 * ns)
    avail = (sk != 0xFF) & vis
    lv = np.where(avail, np.minimum(sk, 4) / 4.0, 0.0)
    slots = _slot_levels(sk, char) / 4.0 * skill_mask
    af = FL.attack_flag_features(np.asarray(x.p_attack_flags[gw, s], np.int64))
    hb = np.asarray(x.p_hurt[gw, s], np.float64)
    nh = np.minimum(np.asarray(x.p_n_hurt[gw, s], np.int64), 5)
    on = np.arange(5)[None, :] < nh[:, None]
    big = 1e9
    hl = np.where(on, hb[:, :, 0], big).min(1); hr = np.where(on, hb[:, :, 2], -big).max(1)
    ht = np.where(on, hb[:, :, 1], big).min(1); hbm = np.where(on, hb[:, :, 3], -big).max(1)
    has = nh > 0
    hurt = np.stack((np.where(has, (hr - hl) / 128.0, 0), np.where(has, (hbm - ht) / 128.0, 0),
                     np.where(has, (-ht - f32[:, 1]) / 256.0, 0)), 1)
    res = np.concatenate((out, corr, keys, lv, avail, slots, af, hurt), 1)
    res[:, len(cols):] *= ok[:, None]          # extension parts are zero without a packet
    assert res.shape[1] == FIGHTER_DIM
    return res


def _fighter_boxes(block, g, s):
    """features_v13.geometry.fighter_box_arrays from block columns (rotated attack box -> its bounding box)."""
    x = block.x
    hb = np.asarray(x.p_hurt[g, s], np.float64)
    ab = np.asarray(x.p_attack[g, s], np.float64).copy()
    rb = np.asarray(x.p_attack_rot_box[g, s], np.float64)
    rot = np.asarray(x.p_attack_rot[g, s], np.int64)
    for i in range(5):
        r = ((rot >> i) & 1).astype(bool)
        if not r.any():
            continue
        l, t = ab[r, i, 0], ab[r, i, 1]
        p1x, p1y, p2x, p2y = rb[r, i, 0], rb[r, i, 1], rb[r, i, 2], rb[r, i, 3]
        xs = np.stack((l, l + p1x, l + p1x + p2x, l + p2x), 1)
        ys = np.stack((t, t + p1y, t + p1y + p2y, t + p2y), 1)
        ab[r, i] = np.stack((xs.min(1), ys.min(1), xs.max(1), ys.max(1)), 1)
    return (hb, np.minimum(np.asarray(x.p_n_hurt[g, s], np.int64), 5), ab,
            np.minimum(np.asarray(x.p_n_attack[g, s], np.int64), 5))


# ---- objects --------------------------------------------------------------------------------------------------

OBJ_COLS = (("enemy", "active", "has_rot", "n_attack", "n_hurt", "hp", "hitstop", "graze_counter", "projectile_hits",
             "live", "edge_inside")
            + tuple(f"geo_{c}" for c in GEO.GEO_COLS) + tuple(f"ct_{c}" for c in TH.CONTACT_COLS)
            + tuple(f"af_{c}" for c in FL.FLAG_COLS) + ("kn_resolved", "kn_until_attack", "kn_attack_ahead",
                                                         "kn_waiting", "act_p_hit", "act_dormant", "act_eta",
                                                         "trig_armed", "trig_eta")
            + tuple(f"trig_{k}" for k in TRG.KIND_NAMES))
OBJ_DIM = len(OBJ_COLS)


def _gather(block, g, s, ok):
    x = block.x
    start = np.asarray(x.obj_start[g, s], np.int64)
    cnt = np.where(ok, np.asarray(x.obj_count[g, s], np.int64), 0)
    samp = np.repeat(np.arange(len(g)), cnt)
    rows = np.repeat(start, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    return samp, rows


def _attack_box_bounds(x, rows):
    """Per attack box i (0..4) of ext object rows: (on [E], l, t, r, b) in box coordinates; a rotated box is the
    bounding box of its parallelogram (rotation entries are compact: one per set bit, in box order)."""
    nb = np.asarray(x.o_box_n[rows], np.int64)
    nh, na, nr = nb[:, 0], nb[:, 1], nb[:, 2]
    bs = np.asarray(x.o_box_start[rows], np.int64)
    rot = np.asarray(x.o_attack_rot[rows], np.int64)
    k = np.zeros(len(rows), np.int64)
    out = []
    for i in range(5):
        on = i < na
        if not on.any():
            break
        box = np.asarray(x.box[np.where(on, bs + nh + i, 0)], np.float64)
        isr = on & (((rot >> i) & 1) == 1) & (k < nr)
        rb = np.asarray(x.box[np.where(isr, bs + nh + na + k, 0)], np.float64)
        L, Tt = box[:, 0], box[:, 1]
        xs = np.where(isr[:, None], np.stack((L, L + rb[:, 0], L + rb[:, 0] + rb[:, 2], L + rb[:, 2]), 1), box[:, [0, 2, 0, 2]])
        ys = np.where(isr[:, None], np.stack((Tt, Tt + rb[:, 1], Tt + rb[:, 1] + rb[:, 3], Tt + rb[:, 3]), 1), box[:, [1, 3, 1, 3]])
        k += isr
        out.append((on, xs.min(1), ys.min(1), xs.max(1), ys.max(1)))
    return out


CONTACT_TYPES_HIT = (1, 2, 6)       # ExtObject.collision_type: hit, blocked, grazed (features_v13.threat)


def enemy_object_contact(block, g, side):
    """bool [N] over consecutive frames g of one match: an attack box of an active ENEMY object (the opponent's
    objects; the opponent's body is not an object) overlaps one of `side`'s hurt boxes on that frame, or an enemy
    object's collision with the fighter is recorded on that frame (collision_type turns hit / blocked / grazed or its
    collision limit drops, tracked by object id; covers contacts the boxes of the packet frame miss). Frames without
    an extension packet are False (callers mask them with block.x.ok)."""
    x = block.x
    g = np.asarray(g, np.int64)
    N = len(g)
    ok = np.asarray(x.ok[g], bool)
    samp, rows = _gather(block, g, np.full(N, 1 - side), ok)
    out = np.zeros(N, bool)
    if not len(rows):
        return out
    hb = np.asarray(x.p_hurt[g, side], np.float64)
    hn = np.minimum(np.asarray(x.p_n_hurt[g, side], np.int64), 5)
    act = np.asarray(x.o_active[rows]) != 0
    H = hb[samp]
    hon = np.arange(5)[None, :] < hn[samp][:, None]
    geo = np.zeros(len(rows), bool)
    for on, l, t, r, b in _attack_box_bounds(x, rows):
        gx = np.maximum(H[:, :, 0] - r[:, None], l[:, None] - H[:, :, 2])
        gy = np.maximum(H[:, :, 1] - b[:, None], t[:, None] - H[:, :, 3])
        geo |= on & ((gx <= 0) & (gy <= 0) & hon).any(1)
    out[samp[geo & act]] = True
    # recorded collisions (EXT_OBJ_V2 packets): a new hit / blocked / grazed type or a lower limit of the same id
    v2 = (np.asarray(x.flags[g], np.int64) & EXT_OBJ_V2) != 0
    ct = np.asarray(x.o_collision_type[rows], np.int64)
    cl = np.asarray(x.o_collision_limit[rows], np.int64)
    oid = np.asarray(x.o_id[rows], np.int64)
    o = np.lexsort((samp, oid))
    s_, i_, c_, l_ = samp[o], oid[o], ct[o], cl[o]
    same = np.r_[False, (i_[1:] == i_[:-1]) & (s_[1:] == s_[:-1] + 1)]
    pc, pl = np.r_[0, c_[:-1]], np.r_[0, l_[:-1]]
    ev = np.isin(c_, CONTACT_TYPES_HIT) & (~same | (pc != c_) | (l_ < pl)) & v2[s_]
    out[s_[ev]] = True
    return out


def object_raw(block, rows, v2):
    """features_v13.geometry GEO_RAW_COLS of ext object rows (union of all attack boxes incl. rotated ones)."""
    x = block.x
    E = len(rows)
    nb = np.asarray(x.o_box_n[rows], np.int64)
    nh, na, nr = nb[:, 0], nb[:, 1], nb[:, 2]
    bs = np.asarray(x.o_box_start[rows], np.int64)
    rot = np.asarray(x.o_attack_rot[rows], np.int64)
    big = 1 << 40
    l = np.full(E, big); t = np.full(E, big); r = np.full(E, -big); b = np.full(E, -big)
    k = np.zeros(E, np.int64)
    has_rot = np.zeros(E, np.int64)
    for i in range(5):
        on = i < na
        if not on.any():
            break
        box = np.asarray(x.box[np.where(on, bs + nh + i, 0)], np.int64)
        isr = on & (((rot >> i) & 1) == 1) & (k < nr)
        rb = np.asarray(x.box[np.where(isr, bs + nh + na + k, 0)], np.int64)
        L, Tt = box[:, 0], box[:, 1]
        xs = np.where(isr[:, None], np.stack((L, L + rb[:, 0], L + rb[:, 0] + rb[:, 2], L + rb[:, 2]), 1),
                      np.stack((box[:, 0], box[:, 2], box[:, 0], box[:, 2]), 1))
        ys = np.where(isr[:, None], np.stack((Tt, Tt + rb[:, 1], Tt + rb[:, 1] + rb[:, 3], Tt + rb[:, 3]), 1),
                      np.stack((box[:, 1], box[:, 3], box[:, 1], box[:, 3]), 1))
        l = np.where(on, np.minimum(l, xs.min(1)), l); r = np.where(on, np.maximum(r, xs.max(1)), r)
        t = np.where(on, np.minimum(t, ys.min(1)), t); b = np.where(on, np.maximum(b, ys.max(1)), b)
        has_rot |= isr
        k += isr
    boxed = na > 0
    z = lambda v: np.where(boxed, v, 0)
    coll = np.where(v2, np.asarray(x.o_collision_type[rows], np.int64), -1)
    lim = np.where(v2, np.asarray(x.o_collision_limit[rows], np.int64), -1)
    return np.stack((z(l), z(t), z(r), z(b), z(has_rot), np.asarray(x.o_direction[rows], np.int64),
                     (np.asarray(x.o_active[rows], np.int64) != 0).astype(np.int64), np.maximum(na, 0), coll, lim), 1)


def _pad(samp, key, tok, act, N, cap):
    out = np.zeros((N, cap, OBJ_DIM), np.float32)
    oa = np.zeros((N, cap), np.int64)
    om = np.zeros((N, cap), bool)
    if len(samp):
        o = np.lexsort((key, samp))
        s = samp[o]
        pos = np.arange(len(s)) - np.searchsorted(s, s, side="left")
        k = pos < cap
        out[s[k], pos[k]] = tok[o][k]
        oa[s[k], pos[k]] = act[o][k]
        om[s[k], pos[k]] = True
    return out, oa, om


def guard_requirement(aflags):
    """1 for an attack that needs one specific guard: overhead (bit 1 only) or low (bit 2 only). Attacks with
    neither bit are mostly flag-less effects (17% of boxed objects have attack_flags 0) and SokuLib's
    "unblockable" bit 4 was never set in the corpus sample, so it is not used."""
    a = np.asarray(aflags, np.int64)
    return (((a >> 1) & 1) ^ ((a >> 2) & 1)).astype(np.float64)


def scale_radar(radar):
    r = np.asarray(radar, np.float64).copy()
    r[..., 0::4] = 1.0 - np.clip(r[..., 0::4] / TH.EDGE_EMPTY, 0, 1)
    r[..., 1::4] = 1.0 - np.clip(r[..., 1::4] / 60.0, 0, 1)
    r[..., 3::4] = np.minimum(r[..., 3::4] / 4.0, 1.0)
    return r


MOUNTAIN_VAPOR = 11     # SokuLib Weather: WEATHER_MOUNTAIN_VAPOR - hands are hidden while it applies

# ---- whole samples --------------------------------------------------------------------------------------------

RADAR_NAMES = tuple(n.replace("_height", "_guard_req") for n in TH.RADAR_COLS)
REL_COLS = (("dx", "dy", "adx", "dist", "rvx", "rvy", "me_facing_opp", "opp_facing_me", "me_wall", "opp_wall",
             "me_back_room", "opp_known", "opp_spirit_lt200", "opp_spirit_lt250_blocking", "me_combo_hits",
             "opp_combo_hits") + tuple(f"box_{c}" for c in GEO.FIGHTER_BOX_COLS) + RADAR_NAMES)
# vertical aim (v13 "vert", 2026-12-12): world-up (ground 0, up positive; screen-space box y = -world y), / VERT_SCALE
VERT_COLS = ("v_dy", "v_ady", "v_me_air", "v_opp_air", "v_hurt_center_d", "v_hurt_top_d", "v_hurt_bot_d", "v_hurt_ok",
             "v_opp_y_now_d", "v_opp_y_h6_d")
VERT_SCALE = 160.0
VERT_CLIP = 3.0
VERT_HORIZON = 6                 # frames after "now" of the second extrapolated opponent height (a typical startup)
STAND_BOX_H = 196.0              # fallback hurt box without boxes: a standing body over the fighter's y
REL_COLS = REL_COLS + VERT_COLS
REL_DIM = len(REL_COLS)
REL_DIM_OLD = REL_DIM - len(VERT_COLS)
CARD_SLOT = ("valid", "cost", "can_cast", "system", "skill", "spell", "f_defense", "f_resource", "f_offense",
             "f_mobility")
CARD_DIM = 2 * 5 * len(CARD_SLOT) + 8
PEND_DIM_OLD = 4 + K_MAX_OLD * 15                       # 49: the v13.0-v13.2 block = the first 49 columns
PEND_DIM = PEND_DIM_OLD + (K_MAX - K_MAX_OLD) * 16       # + K one-hot 4..8 + slots 3..7 = 129


def pend_k_col(K):
    """Column of the K one-hot in the pend block (K 0..3 where v13.2 had them, 4..8 after the old block)."""
    K = np.asarray(K)
    return np.where(K <= K_MAX_OLD, K, PEND_DIM_OLD + K - (K_MAX_OLD + 1))


def pend_slot_col(j):
    """First column of pending slot j (15 wide: ego direction 9 + buttons 6)."""
    return 4 + 15 * j if j < K_MAX_OLD else PEND_DIM_OLD + (K_MAX - K_MAX_OLD) + 15 * (j - K_MAX_OLD)


PEND_SLOT_MASK = np.zeros(PEND_DIM, bool)                # the slot columns (copycat blanking keeps the K one-hot)
for _j in range(K_MAX):
    PEND_SLOT_MASK[pend_slot_col(_j):pend_slot_col(_j) + 15] = True
WEATHER_DIM = 5 + 2 * len(EFFECTS)
_F_DEF = ("defense_escape", "guard_cancel", "guard_pushback", "bullet_shield", "armor")
_F_RES = ("spirit", "defense_buff", "speed_buff", "attack_buff", "heal", "card_draw", "special_stack")
_F_OFF = ("projectile", "crush_attack", "card_destroy", "trap", "earthquake")
_F_MOB = ("mobility", "weather")


def _card_func_table():
    names = T.CARD_SEM_NAMES
    sem = T.CARD_SEM
    col = lambda fs: sem[:, [names.index(f"sys_{f}") for f in fs]].max(1)
    return np.stack((col(_F_DEF), col(_F_RES), col(_F_OFF), col(_F_MOB)), 1)


_CARD_FUNC = _card_func_table()


def hurt_extent(hb, n, y):
    """World-up hurt extent of fighters: (top, bottom, center, has) from screen-space boxes hb [N, 5, 4] (l, t, r, b;
    world y = -screen y) of which the first n are valid; without boxes a STAND_BOX_H body over y."""
    hb = np.asarray(hb, np.float64)
    n = np.minimum(np.asarray(n, np.int64), 5)
    on = np.arange(5)[None, :] < n[:, None]
    has = n > 0
    top = np.where(has, np.where(on, -hb[:, :, 1], -np.inf).max(1), y + STAND_BOX_H)
    bot = np.where(has, np.where(on, -hb[:, :, 3], np.inf).min(1), y)
    return top, bot, (top + bot) / 2.0, has


def opp_height_pred(oy, ovy, ovy_prev, prev_ok, t):
    """Opponent height t frames after its observed frame: y + t vy + g t (t + 1) / 2 (Soku: vy' = vy + g, y' = y + vy'),
    g = vy - vy_prev of the observed frame clamped to [-1, 0] (0 without a previous frame), never below ground."""
    g = np.where(prev_ok, np.clip(ovy - ovy_prev, -1.0, 0.0), 0.0)
    return np.maximum(oy + t * ovy + g * t * (t + 1) / 2.0, 0.0)


def vert_features(my, oy, ovy, ovy_prev, prev_ok, lag, me_hurt, opp_hurt, ext_both, kk):
    """The VERT_COLS block [N, 10] (shared by assemble / live; gpu_pipe_v13.vert_features_t mirrors it). my, oy: world y
    of me (now) and the observed opponent (lag frames old); me_hurt / opp_hurt: hurt_extent tuples; kk: opp known."""
    c = lambda v: np.clip(v / VERT_SCALE, -VERT_CLIP, VERT_CLIP)
    dy = oy - my
    mt, mb, mc, mh = me_hurt
    ot, ob, oc, oh = opp_hurt
    ok = ext_both & mh & oh
    lag = np.asarray(lag, np.float64)
    out = np.stack((c(dy), np.minimum(np.abs(dy) / VERT_SCALE, VERT_CLIP), (my > 0).astype(np.float64),
                    (oy > 0).astype(np.float64), c(oc - mc), c(ot - my), c(ob - my), ok.astype(np.float64),
                    c(opp_height_pred(oy, ovy, ovy_prev, prev_ok, lag) - my),
                    c(opp_height_pred(oy, ovy, ovy_prev, prev_ok, lag + VERT_HORIZON) - my)), 1)
    keep_me = np.zeros(len(VERT_COLS), bool)
    keep_me[VERT_COLS.index("v_me_air")] = True
    return np.where(keep_me[None, :], out, out * np.asarray(kk, np.float64)[:, None])


def _hand(cards, cidx, cost, ok_mask):
    has = cards < T.NO_CARD
    n = has.sum(1)
    cs = np.where(has, np.minimum(cost, 5), 0).astype(np.float64)
    typ = T.CARD_SEM[cidx][:, :, :3]
    out = np.concatenate((has[..., None], cs[..., None] / 5.0, (has & (cs <= n[:, None]))[..., None], typ,
                          _CARD_FUNC[cidx]), 2) * ok_mask[:, None, None]
    return out.reshape(len(cards), -1), n


GROUP_DIMS = dict(self=FIGHTER_DIM + NA + KN_POSE, opp=FIGHTER_DIM + NA + KN_POSE + 13 + 1, rel=REL_DIM,
                  card=CARD_DIM, pend=PEND_DIM, weather=WEATHER_DIM, obj=OBJ_DIM)


def assemble(block, g_me, sides, g_opp=None, ready=None, K=None, pend=None, ext_drop=None, knowledge_version=None,
             weather_override=None, drop_enemy_px=None, opp_prev_ok=None):
    """See the module doc. pend: world keys (kx, ky, btn) int [N, K_MAX, 3] of the decided-but-not-executed queue,
    oldest first (rows >= K ignored). ext_drop: bool [N] -> treat the sample as having no extension packets.
    Counterfactual probes: weather_override = (weather, displayed, counter) arrays [N]; drop_enemy_px: enemy objects
    whose attack box edge (or anchor without boxes) is closer than this are removed from both pools and the radar.
    opp_prev_ok: bool [N] -> the frame before the observed opponent frame belongs to the same segment (its vy enters
    the height extrapolation); default: inside the same match."""
    from .wire_cache_v12 import knowledge_block_from_cache
    c, x = block.cache, block.x
    g_me = np.asarray(g_me, np.int64)
    N = len(g_me)
    rows = np.arange(N)
    sides = np.asarray(sides, np.int64)
    opp = 1 - sides
    g_opp = g_me if g_opp is None else np.asarray(g_opp, np.int64)
    ready = np.ones(N, bool) if ready is None else np.asarray(ready, bool)
    K = np.zeros(N, np.int64) if K is None else np.asarray(K, np.int64)
    drop = np.zeros(N, bool) if ext_drop is None else np.asarray(ext_drop, bool)
    ext_me = np.asarray(x.ok[g_me], bool) & ~drop
    opp_known = ready & (np.asarray(c.p_i8[g_opp, opp, 0]) != 0)
    ext_op = np.asarray(x.ok[g_opp], bool) & opp_known & ~drop
    face = np.where(np.asarray(c.p_i8[g_me, sides, 0]) < 0, -1.0, 1.0)
    allslots = np.ones((N, 5), bool)
    me = _fighter(block, g_me, g_me, sides, np.ones(N), ext_me, np.ones(N), allslots)
    rev = allslots if OPP_SKILLS == "all" else revealed_slots(block, g_opp, opp)
    ofc_ = np.where(np.asarray(c.p_i8[g_opp, opp, 0]) < 0, -1.0, 1.0)
    op = _fighter(block, g_opp, g_me, opp, ofc_ * face, ext_op, np.zeros(N), rev & opp_known[:, None]) * opp_known[:, None]
    pframe = np.zeros((N, 2), np.int64)
    pframe[rows, sides] = x.p_frame[g_me, sides]
    pframe[rows, opp] = x.p_frame[g_opp, opp]
    kb = knowledge_block_from_cache(c, g_me, sides, opp_known, ext_op, pframe, version=knowledge_version, g_opp=g_opp)
    h = (kb.shape[1] - 2 * NA) // 2
    kn_me = np.concatenate((kb[:, :NA], kb[:, 2 * NA:2 * NA + h]), 1)
    kn_op = np.concatenate((kb[:, NA:2 * NA], kb[:, 2 * NA + h:]), 1) * opp_known[:, None]
    habit = habit_rates(block, g_opp, opp) * opp_known[:, None]
    self_num = np.concatenate((me, kn_me), 1)
    opp_num = np.concatenate((op, kn_op, habit, opp_known[:, None]), 1)

    # relative
    mx, my, mvx, mvy = (np.asarray(c.p_f32[g_me, sides, k], np.float64) for k in range(4))
    ox, oy, ovx, ovy = (np.asarray(c.p_f32[g_opp, opp, k], np.float64) for k in range(4))
    ofc = np.where(np.asarray(c.p_i8[g_opp, opp, 0]) < 0, -1.0, 1.0)
    dx, dy = (ox - mx) * face, oy - my
    kk = opp_known.astype(np.float64)
    osp = np.asarray(c.p_u16[g_me, opp, 4], np.float64)
    opp_act = np.asarray(c.p_u16[g_opp, opp, 0], np.int64)
    blocking = (opp_act >= 150) & (opp_act <= 166)
    geo_rel = np.stack((dx / X_MAX, dy / 1000.0, np.abs(dx) / X_MAX, np.hypot(dx, dy) / X_MAX,
                        np.clip((ovx * ofc * face - mvx) / 16.0, -4, 4), np.clip((ovy - mvy) / 16.0, -4, 4),
                        np.sign(ox - mx) == face, np.sign(mx - ox) == ofc, np.zeros(N),
                        np.minimum(ox, X_MAX - ox) / 640.0, np.zeros(N), np.ones(N),
                        osp < 200, (osp < 250) & blocking,
                        np.clip(np.asarray(c.p_u16[g_me, sides, 8], np.float64) / 30.0, 0, 2),
                        np.clip(np.asarray(c.p_u16[g_me, opp, 8], np.float64) / 30.0, 0, 2)), 1) * kk[:, None]
    geo_rel[:, 8] = np.minimum(mx, X_MAX - mx) / 640.0
    geo_rel[:, 10] = np.where(face > 0, mx, X_MAX - mx) / X_MAX
    geo_rel[:, 11] = kk
    both = ext_me & ext_op
    fb = GEO.fighter_box_features(_fighter_boxes(block, g_me, sides), _fighter_boxes(block, g_opp, opp))
    fb = np.where(np.isin(np.arange(fb.shape[1]), [0, 1]), fb, np.clip(fb / 320.0, -1.0, 3.0)) * both[:, None]

    # objects (own from g_me, the opponent's from g_opp)
    s_own, r_own = _gather(block, g_me, sides, ext_me)
    s_en, r_en = _gather(block, g_opp, opp, ext_op)
    samp = np.concatenate((s_own, s_en))
    orow = np.concatenate((r_own, r_en))
    own = np.concatenate((np.ones(len(s_own), bool), np.zeros(len(s_en), bool)))
    gsrc = np.concatenate((g_me[s_own], g_opp[s_en]))
    oside = np.where(own, sides[samp], opp[samp])
    v2 = (np.asarray(x.flags[gsrc], np.int64) & EXT_OBJ_V2) != 0
    raw = object_raw(block, orow, v2)
    ochar = np.asarray(c.p_i8[gsrc, oside, 1], np.int64)
    oxyv = np.stack([np.asarray(getattr(x, "o_" + n)[orow], np.float64) for n in ("x", "y", "vx", "vy")], 1)
    of = {n: np.asarray(getattr(x, "o_" + n)[orow], np.int64) for n in OBJ_FIELDS}
    F, Fxy = _fctx_batch(block, g_me, g_opp, sides, opp_known)
    me4 = np.stack((mx, my, mvx, mvy), 1)
    radar_s, pools = object_section(of, raw, ochar, oxyv, samp, own, oside, F, Fxy, me4, face, N, drop_enemy_px)
    # vertical aim: me now, the opponent from its observed frame, lag = g_me - g_opp
    if opp_prev_ok is None:
        opp_prev_ok = (g_opp - 1) >= block.match_start[block.match_of(g_opp)]
    opp_prev_ok = np.asarray(opp_prev_ok, bool)
    ovy_prev = np.asarray(c.p_f32[np.maximum(g_opp - 1, 0), opp, 3], np.float64)
    vert = vert_features(my, oy, ovy, ovy_prev, opp_prev_ok, g_me - g_opp,
                         hurt_extent(x.p_hurt[g_me, sides], np.where(ext_me, x.p_n_hurt[g_me, sides], 0), my),
                         hurt_extent(x.p_hurt[g_opp, opp], np.where(ext_op, x.p_n_hurt[g_opp, opp], 0), oy), both, kk)
    rel = np.concatenate((geo_rel, fb, radar_s, vert), 1)
    obj_e, obj_e_act, obj_e_mask, obj_b, obj_b_act, obj_b_mask = pools

    # cards (hands are on the HUD: the opponent's from g_me)
    me_char = np.asarray(c.p_i8[g_me, sides, 1], np.int64)
    op_char = np.asarray(c.p_i8[g_me, opp, 1], np.int64)
    me_cards = np.asarray(c.p_cards[g_me, sides], np.int64)
    op_cards = np.asarray(c.p_cards[g_me, opp], np.int64)
    applied = np.asarray(c.frame_meta[g_me, 0], np.int64)
    if weather_override is not None:
        applied = np.broadcast_to(np.asarray(weather_override[0]), (N,)).astype(np.int64)
    op_cards = np.where((applied == MOUNTAIN_VAPOR)[:, None], T.NO_CARD, op_cards)     # hidden hand
    ci_me = T.card_index(me_char[:, None], me_cards)
    ci_op = T.card_index(op_char[:, None], op_cards)
    weather = np.asarray(c.frame_meta[g_me, 0], np.int64)
    disp = np.asarray(c.frame_meta[g_me, 1], np.int64)
    counter = np.asarray(c.frame_meta[g_me, 2], np.float64)
    if weather_override is not None:
        weather, disp, counter = (np.broadcast_to(np.asarray(v), (N,)).astype(dt) for v, dt in
                                  zip(weather_override, (np.int64, np.int64, np.float64)))
    active = (weather >= 0) & (weather < CLEAR)
    aurora = active & (disp == AURORA) & AURORA_MASK
    w_vis = np.where(aurora, AURORA, weather)

    def dyn_cost(cards, ci, side_rows, gsel):
        base = np.where(ext_me[:, None], np.asarray(x.p_card_cost[gsel, side_rows], np.int64), T.CARD_COST[ci])
        base = np.where(base >= T.NO_CARD, T.CARD_COST[ci], base)
        # the game keeps the base cost in memory under Cloudy (250/250 samples): the -1 always applies here
        cloudy = (w_vis == CLOUDY)[:, None] & (cards >= 200) & (base > 1)
        return np.where(cloudy, base - 1, base)
    hand_me, n_me = _hand(me_cards, ci_me, dyn_cost(me_cards, ci_me, sides, g_me), np.ones(N))
    hand_op, n_op = _hand(op_cards, ci_op, dyn_cost(op_cards, ci_op, opp, g_me), np.ones(N))
    gauge = []
    for sd in (sides, opp):
        cg = np.asarray(x.p_card_gauge[g_me, sd], np.float64) / 500.0 * ext_me
        cc = np.asarray(x.p_card_count[g_me, sd], np.float64)
        gauge += [cg, cc / 5.0 * ext_me, (1.0 - cg) * ext_me, (cc >= 5) * ext_me]
    card = np.concatenate((hand_me, hand_op, np.stack(gauge, 1)), 1)

    # weather (state of the spec + effects of the shown active weather + effects previewed by the forecast)
    fc = ~active & (disp >= 0) & (disp < CLEAR)
    st = np.stack((active, np.where(active, counter / 1000.0, 0), np.where(fc, counter / 1000.0, 0),
                   fc & (counter >= 850), active & (counter <= 150)), 1).astype(np.float64)
    eff = np.where(active[:, None], EFFECT_TABLE[np.clip(w_vis, 0, N_WEATHERS)], 0.0)
    prev = np.where(fc[:, None], EFFECT_TABLE[np.clip(disp, 0, N_WEATHERS)], 0.0) * np.clip(counter / 999.0, 0, 1)[:, None]
    wx = np.concatenate((st, eff, prev), 1)

    # pending keys
    pd = np.zeros((N, PEND_DIM), np.float32)
    pd[rows, pend_k_col(np.clip(K, 0, K_MAX))] = 1.0
    if pend is not None:
        pend = np.asarray(pend, np.int64)
        for j in range(min(K_MAX, pend.shape[1])):
            on = K > j
            d, b = ego_key(pend[:, j, 0], pend[:, j, 1], pend[:, j, 2], face)
            col = pend_slot_col(j)
            pd[on, col + d[on]] = 1.0
            pd[on, col + 9:col + 15] = b[on]
    ids = np.stack((T.act_index(me_char, c.p_u16[g_me, sides, 0]),
                    np.where(opp_known, T.act_index(np.asarray(c.p_i8[g_opp, opp, 1], np.int64), opp_act), 0),
                    me_char + 1, np.where(opp_known, op_char + 1, 0)), 1).astype(np.int64)
    f = lambda a: np.nan_to_num(np.asarray(a, np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return dict(self=f(self_num), opp=f(opp_num), rel=f(rel), card=f(card), pend=pd, weather=f(wx), ids=ids,
                card_idx=np.concatenate((ci_me, ci_op), 1),
                weather_ids=np.stack((np.where(active, np.clip(w_vis, 0, 21), 21) + 1, np.clip(disp, 0, 21) + 1), 1),
                obj_e=obj_e, obj_e_act=obj_e_act, obj_e_mask=obj_e_mask, obj_b=obj_b, obj_b_act=obj_b_act,
                obj_b_mask=obj_b_mask, ext_ok=ext_me.astype(np.float32))


OBJ_FIELDS = ("action", "image", "frame", "n_hurt", "frame_flags", "attack_flags", "active", "hp", "hitstop",
              "graze_counter", "projectile_hits")


def _fctx_batch(block, g_me, g_opp, sides, opp_known):
    """object_triggers fighter context (F int64 [N, 2, FC_DIM], Fxy [N, 2, 2]) of each sample's two fighters."""
    from .object_triggers import FC_ACT, FC_DIM, FC_FRAME, FC_LV0, FC_TS, FC_VIS, TS_MAX
    c, x = block.cache, block.x
    N = len(g_me)
    rows = np.arange(N)
    F = np.zeros((N, 2, FC_DIM), np.int64)
    Fxy = np.zeros((N, 2, 2))
    for gsel, sd, vis in ((g_me, sides, np.ones(N, bool)), (g_opp, 1 - sides, opp_known)):
        F[rows, sd, FC_VIS] = vis & (np.asarray(c.p_i8[gsel, sd, 0]) != 0)
        F[rows, sd, FC_ACT:FC_ACT + 3] = np.asarray(c.p_u16[gsel, sd, :3])
        F[rows, sd, FC_FRAME] = x.p_frame[gsel, sd]
        F[rows, sd, FC_TS] = np.clip(np.asarray(x.p_time_stop[gsel, sd], np.int64), 0, TS_MAX)
        F[rows, sd, FC_LV0:] = _slot_levels(x.p_skills[gsel, sd], c.p_i8[gsel, sd, 1])
        Fxy[rows, sd] = c.p_f32[gsel, sd, :2]
    return F, Fxy


def object_section(of, raw, ochar, oxyv, samp, own, oside, F, Fxy, me4, face, N, drop_enemy_px=None, radar_only=False):
    """Object tokens, pools and the scaled radar from per-object arrays (shared by the batched and the live path):
    of = OBJ_FIELDS int arrays [E], raw = geometry.GEO_RAW_COLS rows, ochar / oxyv / samp / own / oside per object,
    F / Fxy the trigger context [N, 2, ...], me4 [N, 4] my (x, y, vx, vy), face [N]."""
    mx, my = me4[:, 0], me4[:, 1]
    geo = GEO.object_geometry(raw, oxyv, me4[samp], face[samp])
    if drop_enemy_px is not None and len(samp):
        near = ~own & (np.where(geo[:, 0] > 0, geo[:, 5], np.hypot(oxyv[:, 0] - mx[samp], oxyv[:, 1] - my[samp])) < drop_enemy_px)
        keep = ~near
        samp, own, oside, raw, ochar, oxyv, geo = (a[keep] for a in (samp, own, oside, raw, ochar, oxyv, geo))
        of = {k: v[keep] for k, v in of.items()}
    live = TH.live_threat(raw, own)
    o = lambda n: of[n]
    graze = (o("attack_flags") >> 22) & 1
    radar = TH.threat_radar(live, graze, geo[:, 1], geo[:, 2], geo[:, 5], geo[:, 9], samp, N,
                            third_values=guard_requirement(o("attack_flags")), **TH.SPEC_RADAR)
    radar_s = scale_radar(radar)
    if radar_only:
        # the radar (part of `rel`) without the token pools: what the PPO critic's stems read
        return radar_s, _empty_pools(N)
    ct = TH.contact_inputs(raw)
    kn, act3, trig = _object_knowledge(of, raw, ochar, samp, oside, F, Fxy, oxyv)
    gs = geo.copy()
    gs[:, 1] /= X_MAX; gs[:, 2] /= 1000.0; gs[:, 3] /= 128.0; gs[:, 4] /= 128.0; gs[:, 5] /= X_MAX
    gs[:, 6] /= 32.0; gs[:, 7] /= 32.0; gs[:, 8] /= 32.0
    gs[:, 9] = 1.0 - np.clip(geo[:, 9] / 60.0, 0, 1)
    gs = np.clip(gs, -3, 8)
    ct[:, 1] /= 8.0
    tok = np.concatenate((np.stack((~own, o("active") != 0, raw[:, 4], raw[:, 7] / 5.0, o("n_hurt") / 5.0,
                                    _lg(o("hp")), np.clip(o("hitstop") / 30.0, 0, 2),
                                    np.clip(o("graze_counter") / 8.0, 0, 2), np.clip(o("projectile_hits") / 8.0, 0, 2),
                                    live, (geo[:, 0] > 0) & (geo[:, 5] <= 0)), 1),
                          gs, ct, FL.attack_flag_features(o("attack_flags")), kn, act3, trig), 1).astype(np.float32)
    oact = T.obj_act_index(ochar, o("action"))
    threat = ~own & (live | (act3[:, 1] > 0.5) | (kn[:, 2] > 0.5) | (trig[:, 0] > 0.5))
    edge = np.where(geo[:, 0] > 0, geo[:, 5], np.hypot(oxyv[:, 0] - mx[samp], oxyv[:, 1] - my[samp]))
    pe = _pad(samp[threat], edge[threat], tok[threat], oact[threat], N, E_ENEMY)
    bg = ~threat & (o("active") != 0)
    pb = _pad(samp[bg], edge[bg], tok[bg], oact[bg], N, E_BACK)
    return radar_s, pe + pb


def _empty_pools(N):
    """All-padding enemy / background pools (radar_only object sections)."""
    return (np.zeros((N, E_ENEMY, OBJ_DIM), np.float32), np.zeros((N, E_ENEMY), np.int64), np.zeros((N, E_ENEMY), bool),
            np.zeros((N, E_BACK, OBJ_DIM), np.float32), np.zeros((N, E_BACK), np.int64), np.zeros((N, E_BACK), bool))


def _object_knowledge(of, raw, ochar, samp, oside, F, Fxy, oxyv):
    """game knowledge (4), activation (3) and trigger (armed, eta, kind one-hot 6) dims of the objects, through
    model_v12.object_token_ext (OBJ_RAW_COLS rows) with the trigger context of each sample's fighters."""
    from .model_v12 import OBJ_RAW_COLS, OBJ_KIND_COL, object_token_ext
    from .object_triggers import FC_DIM
    E = len(samp)
    if E == 0:
        return np.zeros((0, 4)), np.zeros((0, 3)), np.zeros((0, 2 + len(TRG.KIND_NAMES)))
    o = lambda n: of[n]
    rawv12 = np.stack((np.ones(E, np.int64), ochar, o("action"), o("image") & 0xFFFF, o("frame"), raw[:, 7],
                       o("n_hurt"), o("frame_flags"), o("attack_flags"), raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3],
                       raw[:, 4], raw[:, 5], raw[:, 8], raw[:, 9]), 1)
    assert rawv12.shape[1] == len(OBJ_RAW_COLS)
    N = F.shape[0]
    io = 2 * samp + oside
    iop = 2 * samp + (1 - oside)
    t = object_token_ext(rawv12, None, (F.reshape(2 * N, FC_DIM), Fxy.reshape(2 * N, 2), io, iop, oxyv[:, :2]))
    kn = t[:, 27 - 18:31 - 18]
    act3 = t[:, 24 - 18:27 - 18]
    kind = TRG.trigger_kind_onehot(t[:, OBJ_KIND_COL - 18], np.ones(E, bool))
    trig = np.concatenate((t[:, 31 - 18:33 - 18], kind), 1)
    return kn, act3, trig
