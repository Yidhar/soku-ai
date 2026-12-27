"""What I am holding right now: the stick, for how long, and whether something just happened.

A held key is asked about again when its time is up and also when something visible happens (v15_action.events).
People then act in opposite ways: time up -> another key, something happened -> nearly always the same key. Without
these columns a network cannot tell the two apart, nor which direction "the same" is.

row()   live, from the executor's last 16 keys
rows()  the same numbers from a file of bc_data_v15, which has no column for the stick. Everything needed is in it:
        the answers, my buttons, and columns from which the turns and events follow exactly.

Only my own past keys and public events go in. How much of the planned time is left does NOT: in a recording that
number was made by looking ahead, so it would tell when the player is going to change. Older keys are left
out as well: on held-out matches my last 6 keys added next to nothing to the choice of stick, buttons or length.
"""
from __future__ import annotations

import numpy as np

from . import features_v15 as FV
from . import tables_v14 as T4
from . import v15_action as X
from .perception_v15 import CONFIRM

PAST = 16                                                  # State.history of the executor
NAMES = (*(f"stick{d}" for d in X.STICKS), "stick_age", "key_age", *(f"key_age{i}" for i in range(1, 9)), "event")
SIZE = len(NAMES)                                          # ages /16; a key is stick and buttons together
STICK, AGE, KEY, KEYS, EVENT = slice(0, 9), 9, 10, 11, 19


def row(history, face, event):
    """history: my last world keys (x, y, buttons), oldest first. face: +1 or -1 now."""
    out = np.zeros(SIZE, np.float32)
    out[EVENT] = bool(event)
    past = tuple(history)[-PAST:]
    if not past:
        return out
    last, n = past[-1], len(past)
    age = key = 1
    while age < n and past[-1-age][:2] == last[:2]:
        age += 1
    while key < n and past[-1-key] == last:
        key += 1
    out[X.direction(last, face)-1] = 1.0
    out[AGE], out[KEY] = age/PAST, key/PAST
    if key <= 8:
        out[KEYS+key-1] = 1.0
    return out


# ------------------------------------------------------------------ from a stored file
def _col(block, name):
    return next(c.index for c in FV.REGISTRY[block] if c.name == name)


_C = {n: _col("self", n) for n in ("airborne", "hitstop", "can_cancel", "back_wall", "contact", "told_hit")}
_LAG = _C["contact"]+1                                     # (t - result clock)/16
_DOWN, _SENT = _col("prefix", "down0"), _col("prefix", "sent")
_MOVING, _MIDDLE, _HOLDING = (_col("prefix", f"root_{k}") for k in ("move", "middle", "hold"))
_DX, _SEEN = _col("rel", "dx"), _col("opp", "body_known")
_ACT = np.full(T4.N_ACT, -1)
for _k, _r in T4._ACT_KEY_TO_ROW.items():
    _ACT[_r] = _k & 0xFFFF
_FIRST = np.array([0 if m == X.NONE else X.SKILL[m][0] if m in X.SKILL else X.MOVE[m][0][0] for m in X.MOTIONS])
_SECOND, _LAST = (np.array([X.SKILL[m][i] if m in X.SKILL else 0 for m in X.MOTIONS]) for i in (1, 2))
_STEPS = np.zeros((len(X.MOTIONS), PAST+1), int)
for _i, _m in enumerate(X.MOTIONS):
    for _j, _s in enumerate(X.MOVE.get(_m, ())):
        _STEPS[_i, _j] = _s[0]
_MIRROR = np.array([0, 3, 2, 1, 6, 5, 4, 9, 8, 7])


def events(z):
    """[n] bool: Plan.edges not empty (v15_action.events)."""
    s, acts = z["self"], z["acts"]
    p = np.r_[0, np.arange(len(s)-1)]                      # the row before
    a, air = _ACT[acts[:, 0]], s[:, _C["airborne"]] > 0.5
    was, turned = a[p], a != a[p]
    contact, told = s[:, _C["contact"]] > 0.5, _C["told_hit"]
    out = contact | (s[:, told:told+4] > 0.5).any(1)
    out |= np.r_[np.zeros(CONFIRM, bool), contact[:-CONFIRM]][:len(s)] | (np.rint(s[p, _LAG]*16) == CONFIRM)      # a result comes out
    out |= (s[p, _C["hitstop"]] > 0) & (s[:, _C["hitstop"]] <= 0)
    out |= (s[:, _C["can_cancel"]] > 0.5) & (s[p, _C["can_cancel"]] <= 0.5)
    out |= air[p] & ~air
    out |= turned & ((a == 10) | (a == 215) | ((a >= 50) & (a <= 166)) | (was >= 300) | ((was >= 50) & (was <= 226) & (a < 50)))
    out |= (acts[:, 1] != acts[p, 1]) & (acts[:, 1] > 0)
    out[0] = contact[0]
    return out


def turns(z):
    """[n] +1 / -1: my facing, up to one sign for the whole file (only changes matter)."""
    w, dx = z["self"][:, _C["back_wall"]].astype(np.float64), z["rel"][:, _DX].astype(np.float64)
    seen = z["opp"][:, _SEEN] > 0.5
    both = seen[1:] & seen[:-1]
    stay = np.abs(w[1:]-w[:-1])+both*np.abs(dx[1:]-dx[:-1])
    flip = np.abs(w[1:]-1+w[:-1])+both*np.abs(dx[1:]+dx[:-1])
    return np.r_[1, np.cumprod(np.where(flip < stay, -1, 1))]


def sticks(z):
    """[n] world direction 1..9 (6 is one fixed side) of the key sent on row t; 0 before the first known one.

    A chord the network has no word for leaves no answer in the file: the stick is then taken to stay where it was."""
    root, a, pre = z["root"], z["answer"].astype(np.int64), z["prefix"]
    n = len(root)
    started = (root == 1) & (a[:, 0] > 0)
    at = np.maximum.accumulate(np.where(started, np.arange(n), 0))
    m = np.where(started[at], a[at, 0], 0)                 # the motion under way, if one is
    d = np.zeros(n, np.int64)
    d = np.where(started, _FIRST[m], d)
    d = np.where(pre[:, _MOVING] > 0.5, _STEPS[m, np.minimum(np.rint(pre[:, _SENT]*16).astype(int), PAST)], d)
    d = np.where((pre[:, _MIDDLE] > 0.5) | ((root == 2) & (a[:, 0] == 0)), _SECOND[m], d)
    d = np.where((root == 2) & ((a[:, 0] == 1) | (a[:, 0] == 2)), _LAST[m], d)
    d = np.where(a[:, 1] >= 0, a[:, 1]+1, d)
    d = np.where(turns(z) < 0, _MIRROR[d], d)
    again = (pre[:, _HOLDING] > 0.5) | (d == 0)            # the same world key again
    return d[np.maximum.accumulate(np.where(again, 0, np.arange(n)))]


def rows(z):
    """[n, SIZE] float32, as row() gives them live."""
    n = len(z["root"])
    out = np.zeros((n, SIZE), np.float32)
    out[:, EVENT] = events(z)
    if n < 2:
        return out
    d = sticks(z)[:-1]                                     # of the key that made frame t = 1..
    b = ((z["prefix"][1:, _DOWN:_DOWN+6] > 0.5) << np.arange(6)).sum(1)
    t = np.arange(n-1)
    since = lambda v: np.minimum(t+1-np.maximum.accumulate(np.where(np.r_[True, v[1:] != v[:-1]], t, 0)), PAST)   # noqa: E731
    age, key = since(d), since(d*64+b)
    now, few = np.where(turns(z)[1:] < 0, _MIRROR[d], d), key <= 8
    out[t[now > 0]+1, now[now > 0]-1] = 1.0
    out[1:, AGE], out[1:, KEY] = age/PAST, key/PAST
    out[t[few]+1, KEYS+key[few]-1] = 1.0
    return out
