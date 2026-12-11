"""Per-object trigger kind as a one-hot (v13), from object_triggers' ordinal trigger_kind (multiples of 0.2:
none / nothing / timer / owner / opponent / collision, object_triggers.TRIGGER_KIND). Unmatched objects (no
extension object) are all zero; matched ones without a rule are "none"."""
import numpy as np

from ..object_triggers import TRIGGER_KIND

KIND_NAMES = tuple(sorted(TRIGGER_KIND, key=TRIGGER_KIND.get))       # none, nothing, timer, owner, opponent, collision
KIND_VALUES = tuple(TRIGGER_KIND[k] for k in KIND_NAMES)


def trigger_kind_onehot(kind, matched):
    """float32 [E, 6] from the ordinal trigger_kind [E] and the matched flags [E]."""
    k = np.clip(np.rint(np.asarray(kind, dtype=np.float64).reshape(-1) * 5.0).astype(np.int64), 0, len(KIND_NAMES) - 1)
    m = np.asarray(matched, dtype=np.bool_).reshape(-1)
    out = np.zeros((len(k), len(KIND_NAMES)), dtype=np.float32)
    out[np.nonzero(m)[0], k[m]] = 1.0
    return out


def trigger_kind_onehot_one(kind, matched):
    out = [0.0] * len(KIND_NAMES)
    if matched:
        out[min(max(int(round(float(kind) * 5.0)), 0), len(KIND_NAMES) - 1)] = 1.0
    return tuple(out)
