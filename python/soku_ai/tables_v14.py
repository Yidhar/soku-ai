"""V14 dense, collision-free lookup tables (built by tools/build_tables_v14.py; row 0 = padding/empty).

Exports:
  CARD_STATIC_DIM          62 (exact width of CARD_SEM_V14; zero dropped/aliased columns)
  CARD_SEM_V14             float32 [N_CARD, 62] static card semantics (all 11 restored CARD_SEM cols,
                           7 split system-card buckets, 15 .pat spell features for 218/218 spells,
                           4 spell categories, 21 orthogonal sys_id_0..sys_id_20 one-hots, 1 is_counter_spell)
  CARD_SEM_V14_NAMES       tuple[str, ...] of length 62
  CARD_SEM_COL             dict[str, int] column index lookup
  CARD_META_V14            int16 [N_CARD, 11]: [slot, variant, cost, card_kind, usable_in_guard, invincible,
                           has_air_act, is_permanent, is_reversal, has_ground_act, is_counter]
  CARD_META_V14_NAMES      tuple[str, ...] of length 11
  META_SLOT .. META_IS_COUNTER   int column indices into CARD_META_V14
  CARD_COST_V14            int64 [N_CARD] base costs (Card 12 Yoi-goshi = 0)
  CARD_SLOT_V14, CARD_VARIANT_V14, CARD_KIND_V14, CARD_USABLE_IN_GUARD_V14,
  CARD_INVINCIBLE_V14, CARD_HAS_AIR_ACT_V14, CARD_IS_PERMANENT_V14, CARD_IS_REVERSAL_V14,
  CARD_HAS_GROUND_ACT_V14, CARD_IS_COUNTER_V14
  card_row(char, cid)      O(1) scalar int lookup (0..N_CARD-1) for fast live_v14 hot path
  card_index(char, card)   vectorized numpy int64 lookup (exact same row ids as tables_v13)
  act_row(char, action)    O(1) scalar int lookup (0..N_ACT-1)
  act_index(char, action)  vectorized numpy int64 lookup
  obj_act_index(char, act) vectorized dense object-action lookup (1..891; 890=1016 Frozen Frog, 891=1020 Catfish)
  obj_act_row(char, act)   O(1) scalar int lookup matching obj_act_index (0..N_OBJ_ACT-1)
"""
from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import hashlib
import io

import numpy as np

_VARIANTS = {
    "v14.0": ("tables_v14.npz", "f3676f5b3b68302da3bec8b6b4a901f967de26d3e5e888f1d015d7de28b2ad21"),
    "v14.1": ("tables_v14_1.npz", "563775729e9b606deb705fc6f13417855beb6acc77cc041b58de00ae819d2e86"),
}


def _table_bytes(feature_variant):
    if not isinstance(feature_variant, str) or feature_variant not in _VARIANTS:
        raise ValueError(f"unsupported V14 feature_variant: {feature_variant!r}")
    name, digest = _VARIANTS[feature_variant]
    data = Path(__file__).with_name(name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{feature_variant}: tables_v14_sha256 file mismatch")
    return data


def tables_sha256_for_variant(feature_variant: str = "v14.0") -> str:
    _table_bytes(feature_variant)  # reverify disk at checkpoint boundaries, not every frame
    return _VARIANTS[feature_variant][1]


def checkpoint_variant(config):
    """The absence of version metadata means the original observation semantics only."""
    variant = config.get("feature_variant", "v14.0")
    sha = tables_sha256_for_variant(variant)
    for meta in (config, config.get("v14") or {}, config.get("critic_v14") or {}):
        if meta.get("feature_variant", variant) != variant or meta.get("tables_v14_sha256", sha) != sha:
            raise ValueError(f"{variant}: incompatible feature_variant or tables_v14_sha256")
    return variant


_Z = np.load(io.BytesIO(_table_bytes("v14.0")), allow_pickle=False)
ACT_KEYS = _Z["act_keys"]
CARD_KEYS = _Z["card_keys"]
CARD_SEM_V14 = np.ascontiguousarray(_Z["card_sem_v14"], dtype=np.float32)
CARD_SEM_V14_NAMES = tuple(str(x) for x in _Z["card_sem_v14_names"])
CARD_SEM_COL = {n: i for i, n in enumerate(CARD_SEM_V14_NAMES)}
CARD_STATIC_DIM = int(CARD_SEM_V14.shape[1])

CARD_META_V14 = np.ascontiguousarray(_Z["card_meta_v14"], dtype=np.int16)
CARD_META_V14_NAMES = tuple(str(x) for x in _Z["card_meta_v14_names"])
(
    META_SLOT,
    META_VARIANT,
    META_COST,
    META_KIND,
    META_USABLE_IN_GUARD,
    META_INVINCIBLE,
    META_HAS_AIR_ACT,
    META_IS_PERMANENT,
    META_IS_REVERSAL,
    META_HAS_GROUND_ACT,
    META_IS_COUNTER,
) = range(11)

CARD_SLOT_V14 = CARD_META_V14[:, META_SLOT].astype(np.int64)
CARD_VARIANT_V14 = CARD_META_V14[:, META_VARIANT].astype(np.int64)
CARD_COST_V14 = CARD_META_V14[:, META_COST].astype(np.int64)
CARD_KIND_V14 = CARD_META_V14[:, META_KIND].astype(np.int64)
CARD_USABLE_IN_GUARD_V14 = CARD_META_V14[:, META_USABLE_IN_GUARD].astype(np.int64)
CARD_INVINCIBLE_V14 = CARD_META_V14[:, META_INVINCIBLE].astype(np.int64)
CARD_HAS_AIR_ACT_V14 = CARD_META_V14[:, META_HAS_AIR_ACT].astype(np.int64)
CARD_IS_PERMANENT_V14 = CARD_META_V14[:, META_IS_PERMANENT].astype(np.int64)
CARD_IS_REVERSAL_V14 = CARD_META_V14[:, META_IS_REVERSAL].astype(np.int64)
CARD_HAS_GROUND_ACT_V14 = CARD_META_V14[:, META_HAS_GROUND_ACT].astype(np.int64)
CARD_IS_COUNTER_V14 = CARD_META_V14[:, META_IS_COUNTER].astype(np.int64)

N_ACT = len(ACT_KEYS) + 1
N_CARD = len(CARD_KEYS) + 1
OBJ_ACT_FROZEN_FROG = 890   # System Card 16 Frozen Frog (action == 1016, any character)
OBJ_ACT_CATFISH = 891       # System Card 20 Catfish (action == 1020, any character)
N_OBJ_ACT = 892
NO_CARD = 65535
SYS_KEY = 0xFFFF

# Fast O(1) Python dicts for the live hot path (zero numpy overhead).
_CARD_KEY_TO_ROW = {int(k): i + 1 for i, k in enumerate(CARD_KEYS.tolist())}
_ACT_KEY_TO_ROW = {int(k): i + 1 for i, k in enumerate(ACT_KEYS.tolist())}
_CARD_SEM_PY = [tuple(float(x) for x in row) for row in CARD_SEM_V14.tolist()]
_OBJ_ACT_KEY_TO_ROW: dict[int, int] | None = None


def _obj_act_dict() -> dict[int, int]:
    global _OBJ_ACT_KEY_TO_ROW
    if _OBJ_ACT_KEY_TO_ROW is None:
        from .object_activation import OBJ_ACT_IDS, OBJ_ACT_KEYS
        _OBJ_ACT_KEY_TO_ROW = {int(k): int(v) for k, v in zip(OBJ_ACT_KEYS.tolist(), OBJ_ACT_IDS.tolist())}
    return _OBJ_ACT_KEY_TO_ROW


def _lookup(keys, key):
    i = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
    return np.where(keys[i] == key, i + 1, 0)


def act_index(char, action):
    c = np.asarray(char, dtype=np.int64)
    a = np.asarray(action, dtype=np.int64)
    ok = (c >= 0) & (c < 20) & (a >= 0) & (a < 800)
    return np.where(ok, _lookup(ACT_KEYS, (np.clip(c, 0, 19) << 16) | np.clip(a, 0, 0xFFFF)), 0)


def act_row(char: int, action: int) -> int:
    c = int(char)
    a = int(action)
    if 0 <= c < 20 and 0 <= a < 800:
        return _ACT_KEY_TO_ROW.get((c << 16) | a, 0)
    return 0


def card_index(char, card):
    c = np.asarray(char, dtype=np.int64)
    k = np.asarray(card, dtype=np.int64)
    sys_card = (k >= 0) & (k < 100)
    key = np.where(sys_card, (SYS_KEY << 16) | np.clip(k, 0, 0xFFFF), (np.clip(c, 0, 19) << 16) | np.clip(k, 0, 0xFFFF))
    ok = (k >= 0) & (k < NO_CARD) & (sys_card | ((c >= 0) & (c < 20)))
    return np.where(ok, _lookup(CARD_KEYS, key), 0)


def card_row(char: int, cid: int) -> int:
    k = int(cid)
    if k < 0 or k >= NO_CARD:
        return 0
    if k < 100:
        return _CARD_KEY_TO_ROW.get((SYS_KEY << 16) | k, 0)
    c = int(char)
    if 0 <= c < 20:
        return _CARD_KEY_TO_ROW.get((c << 16) | k, 0)
    return 0


def card_sem_tuple(row: int) -> tuple[float, ...]:
    """O(1) Python tuple of length CARD_STATIC_DIM for live_v14."""
    return _CARD_SEM_PY[row] if 0 <= row < N_CARD else _CARD_SEM_PY[0]


@lru_cache(maxsize=2)
def _variant_tables(feature_variant):
    if feature_variant == "v14.0":
        return CARD_SEM_V14, _CARD_SEM_PY
    with np.load(io.BytesIO(_table_bytes(feature_variant)), allow_pickle=False) as z:
        if set(z.files) != set(_Z.files) or any(
                not np.array_equal(z[k], _Z[k]) for k in z.files if k != "card_sem_v14"):
            raise ValueError("incompatible V14 table layout")
        sem = np.ascontiguousarray(z["card_sem_v14"], dtype=np.float32)
    if sem.shape != CARD_SEM_V14.shape or not np.isfinite(sem).all():
        raise ValueError("invalid V14 card semantics")
    sem.flags.writeable = False
    return sem, tuple(tuple(row) for row in sem.tolist())


def card_sem_for_variant(feature_variant: str = "v14.0"):
    return _variant_tables(feature_variant)[0]


def card_sem_tuple_for_variant(row: int, feature_variant: str = "v14.0"):
    return _variant_tables(feature_variant)[1][row if 0 <= row < N_CARD else 0]


def obj_act_index(char, action):
    from .object_activation import obj_action_ids
    a = np.asarray(action, dtype=np.int64)
    base = obj_action_ids(char, a)
    return np.where(a == 1016, OBJ_ACT_FROZEN_FROG, np.where(a == 1020, OBJ_ACT_CATFISH, base))


def obj_act_row(char: int, action: int) -> int:
    """O(1) scalar int lookup matching `obj_act_index` (0..N_OBJ_ACT-1) for fast live_v14 hot path."""
    a = int(action)
    if a == 1016:
        return OBJ_ACT_FROZEN_FROG
    if a == 1020:
        return OBJ_ACT_CATFISH
    c = int(char)
    if 0 <= c < 20:
        return _obj_act_dict().get((c << 16) | (a & 0xFFFF), 0)
    return 0
