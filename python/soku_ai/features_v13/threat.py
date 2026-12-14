"""Enemy threat inputs for v13: the live-threat rule, contact inputs and a 4-sector threat radar.

Live threat (one rule for every consumer): an enemy object that is active and has an attack box and, when the
packet carries the collision state (EXT_OBJ_V2), can still make contact: collision_limit > 0 or no contact yet
(collision_type == 0). Packets without it (v1) fall back to "active and has an attack box". v8's rule
(collision == 0) dropped multi-hit bullets after their first contact: 19.5% of the corpus' boxed objects had
collision != 0 while still carrying an attack box (ext_corpus_v1, 25 matches); track D found that every object
whose limit reached 0 still had a box at that moment and that 4 of 5 boxed objects that never showed limit > 0
still made contact, hence "no contact yet" counts as live.

Contact inputs: whether the state is known, contacts left (clipped to 0..8) and the contact type as a one-hot
over CONTACT_TYPES (0 none, 1 hit, 2 blocked, 6 grazed, 4/8 clash, anything else).

Radar: live enemy threats sorted into exclusive sectors relative to the viewer (ego frame): near (box edge within
NEAR_PX of the body point), above (box centre > ABOVE_PX above the feet, within ABOVE_DX horizontally), front,
behind; each split into grazeable / not (attack flag bit 22). Per cell: nearest box-edge distance, minimum ETA,
relative height of the nearest one, count. `threat_radar` (numpy, many rows) and `threat_radar_one` (plain Python,
one row) compute the same numbers."""
import math

import numpy as np

from .geometry import ETA_NONE, GEO_RAW_COLS

CONTACT_TYPES = ("none", "hit", "blocked", "grazed", "clash", "other")
_CT_INDEX = {0: 0, 1: 1, 2: 2, 6: 3, 4: 4, 8: 4}
CONTACT_COLS = ("known", "limit") + tuple(f"ct_{c}" for c in CONTACT_TYPES)
_RC = {c: i for i, c in enumerate(GEO_RAW_COLS)}

NEAR_PX = 100.0
ABOVE_PX = 160.0
ABOVE_DX = 300.0
SECTORS = ("near", "above", "front", "behind")
CELL_COLS = ("edge", "eta", "height", "count")
RADAR_COLS = tuple(f"{s}_{g}_{c}" for s in SECTORS for g in ("graze", "solid") for c in CELL_COLS)
CELL_COLS_V14 = ("edge", "eta", "hi_unblk", "lo_crush", "count")
RADAR_COLS_V14 = tuple(f"{s}_{g}_{c}" for s in SECTORS for g in ("graze", "solid") for c in CELL_COLS_V14)
EDGE_EMPTY = 1280.0     # value of an empty cell's edge distance (px)


def live_threat(raw, own):
    """bool [E]: the live-threat rule on GEO_RAW_COLS rows (int [E, 10]) of objects; `own` [E]: the viewer's own."""
    r = np.asarray(raw, dtype=np.int64).reshape(-1, len(GEO_RAW_COLS))
    own = np.asarray(own, dtype=np.bool_).reshape(-1)
    coll, lim = r[:, _RC["coll"]], r[:, _RC["limit"]]
    known = coll >= 0
    can = ~known | (lim > 0) | (coll == 0)
    return ~own & (r[:, _RC["active"]] != 0) & (r[:, _RC["n_attack"]] > 0) & can


def live_threat_one(raw, own):
    coll, lim = raw[_RC["coll"]], raw[_RC["limit"]]
    can = coll < 0 or lim > 0 or coll == 0
    return (not own) and raw[_RC["active"]] != 0 and raw[_RC["n_attack"]] > 0 and can


def contact_inputs(raw):
    """float64 [E, len(CONTACT_COLS)]: known flag, contacts left (0..8, 0 when unknown), contact type one-hot (all
    zero when unknown)."""
    r = np.asarray(raw, dtype=np.int64).reshape(-1, len(GEO_RAW_COLS))
    coll, lim = r[:, _RC["coll"]], r[:, _RC["limit"]]
    known = coll >= 0
    out = np.zeros((len(r), len(CONTACT_COLS)))
    out[:, 0] = known
    out[:, 1] = np.where(known, np.clip(lim, 0, 8), 0)
    idx = np.full(len(r), len(CONTACT_TYPES) - 1)
    for v, k in _CT_INDEX.items():
        idx[coll == v] = k
    rows = np.nonzero(known)[0]
    out[rows, 2 + idx[rows]] = 1.0
    return out


def contact_inputs_one(raw):
    coll, lim = raw[_RC["coll"]], raw[_RC["limit"]]
    out = [0.0] * len(CONTACT_COLS)
    if coll < 0:
        return tuple(out)
    out[0] = 1.0
    out[1] = float(min(max(lim, 0), 8))
    out[2 + _CT_INDEX.get(coll, len(CONTACT_TYPES) - 1)] = 1.0
    return tuple(out)


def _sector(edge, cx, cy, near_px=NEAR_PX, above_px=ABOVE_PX, above_dx=ABOVE_DX):
    if edge < near_px:
        return 0
    if cy > above_px and (above_dx is None or abs(cx) < above_dx):
        return 1
    return 2 if cx >= 0.0 else 3


# The v13 spec's radar (docs/v13_architecture_spec.md 2.2B): near < 180 px, above dy > 100 (no horizontal limit),
# front / behind by dx, and the third cell = whether any threat of the cell needs a specific guard.
SPEC_RADAR = dict(near_px=180.0, above_px=100.0, above_dx=None, third="max")
SPEC_RADAR_V14 = dict(near_px=180.0, above_px=100.0, above_dx=300.0)


def threat_radar_one(objs, near_px=NEAR_PX, above_px=ABOVE_PX, above_dx=ABOVE_DX, third="height"):
    """RADAR_COLS (floats) of one viewer: `objs` = iterable of (live, grazeable, cx_rel, cy_rel, edge, eta) per
    object (object_geometry values), plus a 7th value per object when third == "max". Empty cells: edge
    EDGE_EMPTY, eta ETA_NONE, third 0, count 0. third "height": relative height of the nearest object of the cell;
    "max": the largest 7th value of the cell's objects. Sector thresholds are parameters (defaults: track E's)."""
    nc = len(CELL_COLS)
    out = []
    for _ in range(2 * len(SECTORS)):
        out += [EDGE_EMPTY, ETA_NONE, 0.0, 0.0]
    for item in objs:
        live, graze, cx, cy, edge, eta = item[:6]
        if not live:
            continue
        cell = 2 * _sector(edge, cx, cy, near_px, above_px, above_dx) + (0 if graze else 1)
        o = cell * nc
        if third == "max":
            out[o + 2] = max(out[o + 2], float(item[6]))
            if out[o + 3] == 0.0 or edge < out[o]:
                out[o] = edge
        elif out[o + 3] == 0.0 or edge < out[o]:
            out[o] = edge
            out[o + 2] = cy
        out[o + 1] = min(out[o + 1], eta)
        out[o + 3] += 1.0
    return tuple(out)


def threat_radar(live, graze, cx, cy, edge, eta, rows, N, near_px=NEAR_PX, above_px=ABOVE_PX, above_dx=ABOVE_DX,
                 third="height", third_values=None):
    """float64 [N, len(RADAR_COLS)]: `threat_radar_one` of N viewers at once; per object arrays (live, grazeable,
    cx_rel, cy_rel, edge, eta) and the viewer row of each object (third == "max": `third_values` per object).
    Ties of the nearest edge keep the first object (object order within a row), as the per-row version does."""
    live = np.asarray(live, dtype=np.bool_).reshape(-1)
    graze = np.asarray(graze, dtype=np.bool_).reshape(-1)
    cx, cy, edge, eta = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (cx, cy, edge, eta))
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    nc = len(CELL_COLS)
    out = np.zeros((N, len(RADAR_COLS)))
    out[:, 0::nc] = EDGE_EMPTY
    out[:, 1::nc] = ETA_NONE
    idx = np.nonzero(live)[0]
    if len(idx) == 0:
        return out
    horiz = np.ones(len(idx), np.bool_) if above_dx is None else np.abs(cx[idx]) < above_dx
    sec = np.where(edge[idx] < near_px, 0, np.where((cy[idx] > above_px) & horiz, 1, np.where(cx[idx] >= 0.0, 2, 3)))
    cell = 2 * sec + np.where(graze[idx], 0, 1)
    r = rows[idx]
    key = r * (2 * len(SECTORS)) + cell
    # nearest per (row, cell): stable sort by (key, edge), first of each key
    order = np.lexsort((np.arange(len(idx)), edge[idx], key))
    k_sorted = key[order]
    first = np.ones(len(order), dtype=np.bool_)
    first[1:] = k_sorted[1:] != k_sorted[:-1]
    sel = order[first]
    out[r[sel], cell[sel] * nc] = edge[idx][sel]
    flat = out.reshape(-1)
    if third == "max":
        tv = np.asarray(third_values, dtype=np.float64).reshape(-1)[idx]
        np.maximum.at(flat, r * len(RADAR_COLS) + cell * nc + 2, tv)
    else:
        out[r[sel], cell[sel] * nc + 2] = cy[idx][sel]
    np.minimum.at(flat, r * len(RADAR_COLS) + cell * nc + 1, eta[idx])
    np.add.at(flat, r * len(RADAR_COLS) + cell * nc + 3, 1.0)
    return out


def threat_radar_v14(
    live, graze, cx, cy, edge, eta, hi_unblk, lo_crush, rows, N,
    near_px=180.0, above_px=100.0, above_dx=300.0,
):
    """float64 [N, 40]: V14 overhead/low split threat radar with `above_dx = 300.0` horizontal cap."""
    live = np.asarray(live, dtype=np.bool_).reshape(-1)
    graze = np.asarray(graze, dtype=np.bool_).reshape(-1)
    cx, cy, edge, eta = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (cx, cy, edge, eta))
    hu = np.asarray(hi_unblk, dtype=np.float64).reshape(-1)
    lc = np.asarray(lo_crush, dtype=np.float64).reshape(-1)
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    nc = len(CELL_COLS_V14)
    out = np.zeros((N, len(RADAR_COLS_V14)), dtype=np.float64)
    out[:, 0::nc] = EDGE_EMPTY
    out[:, 1::nc] = ETA_NONE
    idx = np.nonzero(live)[0]
    if len(idx) == 0:
        return out
    horiz = np.ones(len(idx), np.bool_) if above_dx is None else (np.abs(cx[idx]) < above_dx)
    sec = np.where(edge[idx] < near_px, 0, np.where((cy[idx] > above_px) & horiz, 1, np.where(cx[idx] >= 0.0, 2, 3)))
    cell = 2 * sec + np.where(graze[idx], 0, 1)
    r = rows[idx]
    key = r * (2 * len(SECTORS)) + cell
    order = np.lexsort((np.arange(len(idx)), edge[idx], key))
    k_sorted = key[order]
    first = np.ones(len(order), dtype=np.bool_)
    first[1:] = k_sorted[1:] != k_sorted[:-1]
    sel = order[first]
    out[r[sel], cell[sel] * nc] = edge[idx][sel]
    flat = out.reshape(-1)
    base = r * len(RADAR_COLS_V14) + cell * nc
    np.minimum.at(flat, base + 1, eta[idx])
    np.maximum.at(flat, base + 2, hu[idx])
    np.maximum.at(flat, base + 3, lc[idx])
    np.add.at(flat, base + 4, 1.0)
    return out


def threat_radar_v14_one(objs, near_px=180.0, above_px=100.0, above_dx=300.0):
    """RADAR_COLS_V14 (40 floats) pure-Python scalar twin of `threat_radar_v14`."""
    nc = len(CELL_COLS_V14)
    out = []
    for _ in range(2 * len(SECTORS)):
        out += [EDGE_EMPTY, ETA_NONE, 0.0, 0.0, 0.0]
    for live, graze, cx, cy, edge, eta, hu, lc in objs:
        if not live:
            continue
        cell = 2 * _sector(edge, cx, cy, near_px, above_px, above_dx) + (0 if graze else 1)
        o = cell * nc
        if out[o + 4] == 0.0 or edge < out[o]:
            out[o] = edge
        if eta < out[o + 1]:
            out[o + 1] = eta
        if hu > out[o + 2]:
            out[o + 2] = hu
        if lc > out[o + 3]:
            out[o + 3] = lc
        out[o + 4] += 1.0
    return tuple(out)
