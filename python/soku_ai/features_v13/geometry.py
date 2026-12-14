"""True hitbox geometry from the extension packet (protocol.Ext), for v13 features.

Box coordinates (verified on data/ext_corpus_v1, 2026-12-11): every box is stored in absolute screen coordinates,
x to the right, y DOWNWARDS, so world y = -box y (box-0 centre vs -object y: median |error| 0.5 px over 200k
objects; fighter hurt boxes sit 9 px / 91 px from the fighter's feet as expected). A rotated attack box
(ExtObject.attack_rot bit i) is the parallelogram with corners (left, top), (left, top) + pt1, (left, top) + pt1 +
pt2, (left, top) + pt2 where (pt1.x, pt1.y, pt2.x, pt2.y) are the 16 bytes behind its pointer (SokuLib
RotationBox); e.g. a 45 degree laser stored as a 10 px high Box spans 64 px vertically. Fighters never had a
rotated attack box in the corpus; rotated fighter HURT boxes (4% of hurt boxes) carry no rotation data in the
packet and are used as their stored Box. An object's x speed is in its own facing (ExtObject.direction): the sign
of vx * direction matches the object's real x movement on 99.94% of 1.16M moving object frames, vx * owner facing
(what v8 features assume for enemy bullets) on 89.4%.

Per object (raw ints, `object_geo_raw` / batched from the same ints): union box of all attack boxes, whether a
rotated box is part of it, the object's facing, active flag, n_attack, and with EXT_OBJ_V2 packets its
collision_type / collision_limit (-1 when the packet does not carry them).

Features in physical units (callers scale them): `object_geometry` (batched, numpy) and `object_geometry_one`
(one object, plain Python) compute the same numbers (tests/test_features_v13.py)."""
import math

import numpy as np

BODY_DY = 60.0      # the fighter point box distances / closing speeds are measured from: (x, y + BODY_DY)
GEO_RAW_COLS = ("box_l", "box_t", "box_r", "box_b", "has_rot", "direction", "active", "n_attack", "coll", "limit")
NO_GEO_RAW = (0, 0, 0, 0, 0, 0, 0, 0, -1, -1)
GEO_COLS = ("boxed", "cx_rel", "cy_rel", "w", "h", "edge", "vx_ego", "vy", "closing", "eta")
ETA_NONE = 999.0    # eta (frames) of something not approaching


def ext_v2(ext):
    """Does the packet carry the objects' collision state (protocol.EXT_OBJ_V2)?"""
    from ..protocol import EXT_OBJ_V2
    return ext is not None and bool(ext.flags & EXT_OBJ_V2)


def box_union(boxes, rot_bits=0, rot_boxes=(), n=None, compact=True):
    """(left, top, right, bottom, has_rot) of the union of `boxes` (left, top, right, bottom in box coordinates);
    box i with bit i of `rot_bits` is the parallelogram of its next rotation entry (compact: objects keep one entry
    per set bit; else entry i). None when there is no box."""
    n = len(boxes) if n is None else min(int(n), len(boxes))
    xs, ys = [], []
    k = 0
    rot = 0
    for i in range(n):
        left, top, right, bottom = boxes[i]
        j = k if compact else i
        if rot_bits >> i & 1 and j < len(rot_boxes):
            k += 1
            p1x, p1y, p2x, p2y = rot_boxes[j]
            rot = 1
            xs += (left, left + p1x, left + p1x + p2x, left + p2x)
            ys += (top, top + p1y, top + p1y + p2y, top + p2y)
        else:
            xs += (left, right)
            ys += (top, bottom)
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys), rot


def object_geo_raw(eo, v2=False):
    """GEO_RAW_COLS of one protocol.ExtObject (`v2`: the packet is an EXT_OBJ_V2 one)."""
    coll = int(eo.collision_type) if v2 else -1
    lim = int(eo.collision_limit) if v2 else -1
    u = box_union(eo.attack, eo.attack_rot, eo.attack_rot_box, min(int(eo.n_attack), 5))
    if u is None:
        return (0, 0, 0, 0, 0, int(eo.direction), int(bool(eo.active)), max(int(eo.n_attack), 0), coll, lim)
    return (int(u[0]), int(u[1]), int(u[2]), int(u[3]), int(u[4]), int(eo.direction), int(bool(eo.active)),
            max(int(eo.n_attack), 0), coll, lim)


def _edge(bl, bt, br, bb, px, py):
    """Distance of world point (px, py) to the box (box coordinates, y down)."""
    ex = max(bl - px, px - br, 0.0)
    ey = max(-bb - py, py + bt, 0.0)
    return math.hypot(ex, ey)


def object_geometry_one(raw, obj, me, ego):
    """GEO_COLS of one object as a tuple of floats: `raw` its GEO_RAW_COLS, `obj` the frame object's (x, y, vx, vy),
    `me` the viewer's (x, y, vx, vy) (vx in the viewer's facing frame, as protocol.Fighter has it), `ego` the
    viewer's facing (+1 / -1).
      boxed      has an attack box
      cx/cy_rel  union box centre minus the viewer's position; x in the viewer's ego frame, y world (up)
      w, h       union box size
      edge       distance from the viewer's body point (x, y + BODY_DY) to the union box (0 inside)
      vx_ego     the object's x speed in the viewer's ego frame, from its own facing (0 without a facing)
      vy         its y speed
      closing    speed at which the box centre approaches the body point (> 0: approaching)
      eta        frames until the box edge reaches the body point at that speed (0 inside, ETA_NONE otherwise)
    Without an attack box everything but vx_ego / vy is 0 (eta ETA_NONE)."""
    bl, bt, br, bb, _rot, direction, _act, na = raw[:8]
    x, y, vx, vy = (float(v) for v in obj)
    mx, my, mvx, mvy = (float(v) for v in me)
    sgn = (direction > 0) - (direction < 0)
    vx_ego = vx * sgn * ego
    if not na > 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, vx_ego, vy, 0.0, ETA_NONE)
    bl, bt, br, bb = float(bl), float(bt), float(br), float(bb)
    cx = 0.5 * (bl + br)
    cy = -0.5 * (bt + bb)
    dx = (cx - mx) * ego
    dy = cy - my
    edge = _edge(bl, bt, br, bb, mx, my + BODY_DY)
    ddy = cy - (my + BODY_DY)
    dist = max(math.hypot(dx, ddy), 1.0)
    closing = -(dx * (vx_ego - mvx) + ddy * (vy - mvy)) / dist if sgn else 0.0
    eta = 0.0 if edge <= 0.0 else (edge / closing if closing > 1.0 else ETA_NONE)
    return (1.0, dx, dy, abs(br - bl), abs(bb - bt), edge, vx_ego, vy, closing, eta)


def object_geometry(raw, obj, me, ego):
    """float64 [E, len(GEO_COLS)]: `object_geometry_one` of E objects at once (raw int [E, >= 8], obj [E, 4],
    me [E, 4], ego [E])."""
    r = np.asarray(raw, dtype=np.int64).reshape(-1, len(GEO_RAW_COLS))
    E = r.shape[0]
    out = np.zeros((E, len(GEO_COLS)), dtype=np.float64)
    out[:, 9] = ETA_NONE
    if E == 0:
        return out
    o = np.asarray(obj, dtype=np.float64).reshape(E, 4)
    m = np.asarray(me, dtype=np.float64).reshape(E, 4)
    ego = np.asarray(ego, dtype=np.float64).reshape(E)
    bl, bt, br, bb = (r[:, k].astype(np.float64) for k in range(4))
    sgn = np.sign(r[:, 5]).astype(np.float64)
    boxed = r[:, 7] > 0
    vx_ego = o[:, 2] * sgn * ego
    cx = 0.5 * (bl + br)
    cy = -0.5 * (bt + bb)
    dx = (cx - m[:, 0]) * ego
    dy = cy - m[:, 1]
    py = m[:, 1] + BODY_DY
    ex = np.maximum(np.maximum(bl - m[:, 0], m[:, 0] - br), 0.0)
    ey = np.maximum(np.maximum(-bb - py, py + bt), 0.0)
    edge = np.hypot(ex, ey)
    ddy = cy - py
    dist = np.maximum(np.hypot(dx, ddy), 1.0)
    closing = np.where(sgn != 0, -(dx * (vx_ego - m[:, 2]) + ddy * (o[:, 3] - m[:, 3])) / dist, 0.0)
    eta = np.where(edge <= 0.0, 0.0, np.where(closing > 1.0, edge / np.where(closing > 1.0, closing, 1.0), ETA_NONE))
    out[:, 0] = boxed
    out[:, 1] = np.where(boxed, dx, 0.0)
    out[:, 2] = np.where(boxed, dy, 0.0)
    out[:, 3] = np.where(boxed, np.abs(br - bl), 0.0)
    out[:, 4] = np.where(boxed, np.abs(bb - bt), 0.0)
    out[:, 5] = np.where(boxed, edge, 0.0)
    out[:, 6] = vx_ego
    out[:, 7] = o[:, 3]
    out[:, 8] = np.where(boxed, closing, 0.0)
    out[:, 9] = np.where(boxed, eta, ETA_NONE)
    return out


# --- fighter boxes ---------------------------------------------------------------------------------

FIGHTER_BOX_COLS = ("me_has_atk", "opp_has_atk", "hurt_vs_opp_atk", "hurt_vs_opp_atk_gx", "hurt_vs_opp_atk_gy",
                    "atk_vs_opp_hurt", "atk_vs_opp_hurt_gx", "atk_vs_opp_hurt_gy")
FAR = 9999.0


def _boxes_of(p, kind):
    """Boxes (left, top, right, bottom) of an ExtFighter: hurt or attack (rotated attack boxes as their
    parallelogram's bounding box, fighters keep one rotation slot per box)."""
    if kind == "hurt":
        out = []
        for i in range(min(int(p.n_hurt), 5)):
            l, t, r, b = p.hurt[i]
            out.append((l if l <= r else r, t if t <= b else b, r if r >= l else l, b if b >= t else t))
        return out
    out = []
    for i in range(min(int(p.n_attack), 5)):
        u = box_union((p.attack[i],), p.attack_rot >> i & 1, (p.attack_rot_box[i],), compact=True)
        out.append(u[:4])
    return out


def _signed(a, b):
    """(signed distance, x gap, y gap) of two boxes (box coordinates): gaps > 0 apart, distance < 0 overlap depth."""
    gx = max(b[0] - a[2], a[0] - b[2])
    gy = max(b[1] - a[3], a[1] - b[3])
    if gx > 0 or gy > 0:
        return math.hypot(max(gx, 0.0), max(gy, 0.0)), float(gx), float(gy)
    return float(max(gx, gy)), float(gx), float(gy)


def _closest(A, B):
    best = (FAR, FAR, FAR)
    for a in A:
        for b in B:
            d = _signed(a, b)
            if d[0] < best[0]:
                best = d
    return best


def fighter_box_features_one(me, opp):
    """FIGHTER_BOX_COLS (floats) of two protocol.ExtFighters: whether each has an attack box, then the closest
    pair of (my hurt box, opponent attack box) and of (my attack box, opponent hurt box): signed distance (< 0:
    overlap depth), x gap and y gap (> 0 apart); FAR when either side has no box."""
    mh, ma, oh, oa = _boxes_of(me, "hurt"), _boxes_of(me, "atk"), _boxes_of(opp, "hurt"), _boxes_of(opp, "atk")
    return (float(bool(ma)), float(bool(oa))) + _closest(mh, oa) + _closest(ma, oh)


def fighter_box_arrays(fighters):
    """Batch input of `fighter_box_features`: per fighter, hurt / attack boxes as float64 [K, 5, 4] and counts
    [K] (rotated attack boxes as their bounding box)."""
    K = len(fighters)
    hb, ab = np.zeros((K, 5, 4)), np.zeros((K, 5, 4))
    hn, an = np.zeros(K, np.int64), np.zeros(K, np.int64)
    for k, p in enumerate(fighters):
        h, a = _boxes_of(p, "hurt"), _boxes_of(p, "atk")
        hn[k], an[k] = len(h), len(a)
        if h:
            hb[k, :len(h)] = h
        if a:
            ab[k, :len(a)] = a
    return hb, hn, ab, an


def _closest_batch(A, an, B, bn):
    al, ar = np.minimum(A[:, :, 0], A[:, :, 2]), np.maximum(A[:, :, 0], A[:, :, 2])
    at, ab = np.minimum(A[:, :, 1], A[:, :, 3]), np.maximum(A[:, :, 1], A[:, :, 3])
    bl, br = np.minimum(B[:, :, 0], B[:, :, 2]), np.maximum(B[:, :, 0], B[:, :, 2])
    bt, bb = np.minimum(B[:, :, 1], B[:, :, 3]), np.maximum(B[:, :, 1], B[:, :, 3])
    gx = np.maximum(bl[:, None, :] - ar[:, :, None], al[:, :, None] - br[:, None, :])   # [N, 5, 5]
    gy = np.maximum(bt[:, None, :] - ab[:, :, None], at[:, :, None] - bb[:, None, :])
    apart = (gx > 0) | (gy > 0)
    d = np.where(apart, np.hypot(np.maximum(gx, 0.0), np.maximum(gy, 0.0)), np.maximum(gx, gy))
    valid = (np.arange(5)[None, :, None] < an[:, None, None]) & (np.arange(5)[None, None, :] < bn[:, None, None])
    d = np.where(valid, d, np.inf).reshape(len(A), -1)
    k = d.argmin(1)
    best = d[np.arange(len(A)), k]
    ok = np.isfinite(best)
    gxb = gx.reshape(len(A), -1)[np.arange(len(A)), k]
    gyb = gy.reshape(len(A), -1)[np.arange(len(A)), k]
    return np.where(ok, best, FAR), np.where(ok, gxb, FAR), np.where(ok, gyb, FAR)


def fighter_box_features(me_arrays, opp_arrays):
    """float64 [N, len(FIGHTER_BOX_COLS)]: `fighter_box_features_one` for N (me, opponent) pairs given as
    `fighter_box_arrays` outputs."""
    mh, mhn, ma, man = me_arrays
    oh, ohn, oa, oan = opp_arrays
    a = _closest_batch(mh, mhn, oa, oan)
    b = _closest_batch(ma, man, oh, ohn)
    return np.stack(((man > 0).astype(np.float64), (oan > 0).astype(np.float64)) + a + b, 1)
