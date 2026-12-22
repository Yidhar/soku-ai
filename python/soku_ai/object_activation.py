"""Shared NumPy object vocabulary, raw-column schema and activation probabilities.

The vocabulary is indexed by original table row, not sorted lookup order.
The two JSON files are package data; this module does not load policy code.
"""
from typing import NamedTuple

import numpy as np

OBJ_ACT_DIM = 3
OBJ_ACT_INDEX_FILE = "obj_action_index_v1.json"


def _load_obj_action_index():
    import json
    from pathlib import Path
    pairs = json.loads((Path(__file__).with_name(OBJ_ACT_INDEX_FILE)).read_text(encoding="utf8"))["pairs"]
    keys = np.array([(int(c) << 16) | int(a) for c, a in pairs], dtype=np.int64)
    order = np.argsort(keys)
    return keys[order], (order + 1).astype(np.int64)


OBJ_ACT_KEYS, OBJ_ACT_IDS = _load_obj_action_index()
OBJ_ACT_VOCAB = len(OBJ_ACT_KEYS) + 1           # 890: row 0 = padding (no ext / unmatched / not in the .pat)


def obj_action_ids(owner_char, action):
    """Dense object-action index (1..889) of (character, action) pairs from the game's .pat files; 0 when the pair
    is not an object action of that character (or the inputs are not matched objects). numpy int64 arrays."""
    key = (np.asarray(owner_char, dtype=np.int64) << 16) | (np.asarray(action, dtype=np.int64) & 0xFFFF)
    i = np.minimum(np.searchsorted(OBJ_ACT_KEYS, key), len(OBJ_ACT_KEYS) - 1)
    return np.where(OBJ_ACT_KEYS[i] == key, OBJ_ACT_IDS[i], 0)


def obj_action_id(owner_char, action):
    return int(obj_action_ids(np.array([owner_char]), np.array([action]))[0])


# Object activation: does this kind of object become dangerous later, and when? The table
# (object_activation_v2.json, package data; built from the human extension corpus) is keyed by the owner's
# character and the object's CURRENT action; a "segment" is one object staying in one action. Per key: p_hit
# (share of segments that get an attack box), countdown_ok (share of activations whose ExtObject.frame rose by 0
# or 1 per frame before the first attack box), frame_at_hit_p10/p50/p90 (ExtObject.frame on that first frame).
ACTIVATION_TABLE_FILE = "object_activation_v2.json"
ACTIVATION_MIN_SEGMENTS = 30          # keys with fewer segments are not shipped (they count as unknown)
ACTIVATION_DORMANT_P = 0.5            # dormant: p_hit at least this ...
ACTIVATION_COUNTDOWN_OK = 0.9         # eta: only for kinds whose frame counter counts up this reliably
ACTIVATION_ETA_FRAMES = 60.0          # eta unit (1 = one second) ...
ACTIVATION_ETA_MAX = 2.0              # ... and clamp


class ActivationTable(NamedTuple):
    keys: np.ndarray        # int64, sorted: owner_char * 65536 + action
    p_hit: np.ndarray       # float64
    p50: np.ndarray         # float64, 0 where the key never hit
    p90: np.ndarray         # float64, -inf where the key never hit (no object of it is ever dormant)
    countdown: np.ndarray   # bool: has p50 and countdown_ok >= ACTIVATION_COUNTDOWN_OK
    global_p_hit: float     # p_hit of an unknown key: hit segments / segments over the whole (unfiltered) table


def _act_key(owner_char, action):
    return np.asarray(owner_char, dtype=np.int64) * 65536 + np.asarray(action, dtype=np.int64)


def load_activation_table(path=None) -> ActivationTable:
    import json
    from pathlib import Path
    p = Path(path) if path is not None else Path(__file__).with_name(ACTIVATION_TABLE_FILE)
    with open(p, encoding="utf-8") as fh:
        raw = json.load(fh)
    tab = raw["table"]
    rows = []
    for k, e in tab.items():
        ch, ac = (int(x) for x in k.split("|"))
        rows.append((int(_act_key(ch, ac)), e))
    rows.sort(key=lambda r: r[0])
    gp = raw.get("global_p_hit")
    if gp is None:
        n = sum(int(e["segments"]) for e in tab.values())
        gp = sum(int(e["hit_segments"]) for e in tab.values()) / max(n, 1)
    keys = np.asarray([r[0] for r in rows], dtype=np.int64)
    p_hit = np.asarray([float(r[1]["p_hit"]) for r in rows], dtype=np.float64)
    p50 = np.asarray([float(r[1].get("frame_at_hit_p50") or 0.0) for r in rows], dtype=np.float64)
    p90 = np.asarray([float(r[1]["frame_at_hit_p90"]) if r[1].get("frame_at_hit_p90") is not None else -np.inf
                      for r in rows], dtype=np.float64)
    cd = np.asarray([r[1].get("frame_at_hit_p50") is not None
                     and float(r[1].get("countdown_ok") or 0.0) >= ACTIVATION_COUNTDOWN_OK for r in rows],
                    dtype=np.bool_)
    return ActivationTable(keys, p_hit, p50, p90, cd, float(gp))


_ACTIVATION_TABLE = None


def activation_table() -> ActivationTable:
    """The shipped table, loaded once per process."""
    global _ACTIVATION_TABLE
    if _ACTIVATION_TABLE is None:
        _ACTIVATION_TABLE = load_activation_table()
    return _ACTIVATION_TABLE


def object_activation(matched, owner_char, action, frame, n_attack, table=None):
    """float32 [E, 3] activation dims of E objects (the one implementation for the live and the cache path):
      p_hit    the key's p_hit; an unknown key -> the table's global hit share; no matched ExtObject -> 0
      dormant  1 if the object has no attack box now, its key has p_hit >= 0.5, and its frame < frame_at_hit_p90
      eta      if dormant and its key counts down (has frame_at_hit_p50, countdown_ok >= 0.9):
               clamp((frame_at_hit_p50 - frame) / 60, 0, 2); else 0
    Inputs are per-object arrays (or lists): matched (bool), owner character, ExtObject.action / frame /
    n_attack (anything for unmatched objects)."""
    t = activation_table() if table is None else table
    m = np.asarray(matched, dtype=np.bool_).reshape(-1)
    E = m.shape[0]
    if E == 0:
        return np.zeros((0, OBJ_ACT_DIM), dtype=np.float32)
    key = _act_key(owner_char, action).reshape(-1)
    fr = np.asarray(frame, dtype=np.int64).reshape(-1).astype(np.float64)
    na = np.asarray(n_attack, dtype=np.int64).reshape(-1)
    if len(t.keys):
        idx = np.minimum(np.searchsorted(t.keys, key), len(t.keys) - 1)
        known = m & (t.keys[idx] == key)
    else:
        idx = np.zeros(E, dtype=np.int64)
        known = np.zeros(E, dtype=np.bool_)
        t = t._replace(p_hit=np.zeros(1), p50=np.zeros(1), p90=np.full(1, -np.inf), countdown=np.zeros(1, np.bool_))
    p_key = t.p_hit[idx]
    p = np.where(known, p_key, np.where(m, t.global_p_hit, 0.0))
    dormant = known & (na == 0) & (p_key >= ACTIVATION_DORMANT_P) & (fr < t.p90[idx])
    eta = np.where(dormant & t.countdown[idx],
                   np.clip((t.p50[idx] - fr) / ACTIVATION_ETA_FRAMES, 0.0, ACTIVATION_ETA_MAX), 0.0)
    return np.stack((np.clip(p, 0.0, 1.0), dormant.astype(np.float64), eta), 1).astype(np.float32)


# Raw per-object values every ext-derived token dim is computed from (`object_token_ext`); the cache sidecar
# stores exactly these (uint32), so the live and the cache path run the same vectorized code on the same ints.
# Rev 3 adds OBJ_GEO_RAW_COLS (signed ints; the sidecar keeps them in `obj_geo`): the union of all attack boxes
# (rotated ones by their four corners) in the game's box coordinates (x right, y DOWN: world y = -box y), whether
# a rotated box is part of it, the object's own facing (ExtObject.direction: its x speed is in that frame) and,
# when the extension packet carries them (protocol.EXT_OBJ_V2 packets), the object's collision state
# (ExtObject.collision_type: 0 none, 1 hit, 2 blocked, 6 grazed, 8 clash, ...) and the contacts it may still make
# (collision_limit) - both -1 for older packets.
OBJ_BASE_RAW_COLS = ("matched", "owner_char", "action", "image", "frame", "n_attack", "n_hurt", "fflags", "aflags")
OBJ_GEO_RAW_COLS = ("box_l", "box_t", "box_r", "box_b", "has_rot", "direction", "coll", "hits")
OBJ_RAW_COLS = OBJ_BASE_RAW_COLS + OBJ_GEO_RAW_COLS
NO_GEO_RAW = (0, 0, 0, 0, 0, 0, -1, -1)
NO_OBJ_RAW = (0,) * len(OBJ_BASE_RAW_COLS) + NO_GEO_RAW
