"""V15 BC data: one recorded match seen from one seat -> one compact file.

Row t is what LiveV15 would have shown on frame t of the recording, the question asked there and the player's
answer (the key of frame t+1). Inputs come from live_v15.offline(), the code that also runs live.

Two kinds of numbers, never mixed:
  inputs   what features_v15 made from the public view
  targets  answers, and labels about the future or the hidden present for the belief and contact heads. They are
           computed from the raw recording and are used in losses only.

The held key (keys_v15) has no column in the file; Seat works it out from the others when it opens one.

Storage: rows that repeat are stored once. kit/profile, cards and installs change seldom; object rows exist only
while the object does. float16 throughout (inputs are normalised to about -10..10).
Formats supported by Seat:
  .npz  legacy zlib-compressed (or uncompressed) numpy archive
  .skz  zstd-level-1 raw-packed binary blob (smaller than zlib, ~10x faster save, ~4x faster load)

  python -m soku_ai.bc_data_v15 OUT --jobs 16 [--chars 5 18 ..] [--matches N]                 local recordings
  python -m soku_ai.bc_data_v15 OUT --jobs 60 --blocks DIR [DIR ..] [--format zst]            expert blocks
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import struct
import threading
import time
from typing import NamedTuple

import numpy as np

from . import features_v15 as FV
from . import keys_v15 as KEYS
from . import model_v15 as M
from . import tables_v15 as TB
from . import v15_action as X

SCHEMA = "v15.bc.1"
SKZ_MAGIC = b"SKZ1"
DENSE = ("self", "prefix", "opp", "rel", "guard", "weather", "install")     # stored on every row
RARE = ("kit", "profile")                                                  # stored when they change
OBJECTS = (("obj_e", "obj_e_id"), ("obj_b", "obj_b_id"))
IDS = ("chars", "acts", "weather_id", "spell_id", "install_id")
WINDOW, EXCHANGE = 32, 20                  # contact labels: look-ahead, calm frames that end an exchange
DELAYS = (10, 11, 12, 13, 14)
ROOTS = {"prefix": (1, X.MOTIONS), "finish": (2, M.FINISH)}
_ZSTD_TLS = threading.local()


def _zstd_comp(level=1):
    ctx = getattr(_ZSTD_TLS, "comp", None)
    if ctx is None or getattr(_ZSTD_TLS, "comp_level", None) != level:
        import zstandard
        ctx = zstandard.ZstdCompressor(level=level)
        _ZSTD_TLS.comp = ctx
        _ZSTD_TLS.comp_level = level
    return ctx


def _zstd_decomp():
    ctx = getattr(_ZSTD_TLS, "decomp", None)
    if ctx is None:
        import zstandard
        ctx = zstandard.ZstdDecompressor()
        _ZSTD_TLS.decomp = ctx
    return ctx


def _save_skz(path, arrays, level=1):
    """Write arrays as a single zstd-compressed raw-packed binary blob (.skz)."""
    meta = []
    parts = []
    off = 0
    for k, v in arrays.items():
        a = np.ascontiguousarray(v)
        b = memoryview(a).tobytes()
        pad = (-off) & 7
        if pad:
            parts.append(b"\x00" * pad)
            off += pad
        meta.append((k, a.dtype.str, list(a.shape), off, len(b)))
        parts.append(b)
        off += len(b)
    hb = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    hpad = (-(8 + len(hb))) & 7
    raw = struct.pack("<4sI", SKZ_MAGIC, len(hb)) + hb + (b"\x00" * hpad) + b"".join(parts)
    blob = _zstd_comp(level).compress(raw)
    Path(path).write_bytes(blob)


def _load_skz(path):
    """Read a .skz blob into read-only zero-copy numpy views backed by one decompressed buffer."""
    blob = Path(path).read_bytes()
    raw = _zstd_decomp().decompress(blob)
    magic, hlen = struct.unpack_from("<4sI", raw, 0)
    if magic != SKZ_MAGIC:
        raise ValueError(f"bad .skz magic in {path}: {magic!r}")
    meta = json.loads(raw[8:8 + hlen])
    base = 8 + hlen + ((-(8 + hlen)) & 7)
    out = {}
    for k, dt, sh, off, nbytes in meta:
        dt_obj = np.dtype(dt)
        cnt = nbytes // dt_obj.itemsize if dt_obj.itemsize else 0
        out[k] = np.frombuffer(raw, dtype=dt_obj, count=cnt, offset=base + off).reshape(sh)
    return out


# ------------------------------------------------------------------ raw recording, both fighters, plain arrays
class Raw(NamedTuple):
    A: np.ndarray            # action [n, 2]
    x: np.ndarray            # [n, 2, 4] x y vx vy
    face: np.ndarray
    graze: np.ndarray
    hp: np.ndarray
    spirit: np.ndarray
    cards: np.ndarray        # [n, 2, 5]
    live: np.ndarray         # match_state == 2
    vapor: np.ndarray
    chars: tuple

    @classmethod
    def of(cls, cache, sh):
        a, b = sh["frame_start"], sh["frame_end"]
        u, i = np.asarray(cache.p_u16[a:b]).astype(np.int64), np.asarray(cache.p_i8[a:b]).astype(np.int64)
        meta = np.asarray(cache.frame_meta[a:b])
        return cls(u[:, :, 0], np.asarray(cache.p_f32[a:b]).astype(np.float64), i[:, :, 0], i[:, :, 5] > 0,
                   np.asarray(cache.p_i16[a:b, :, 0]).astype(np.int64), u[:, :, 4], np.asarray(cache.p_cards[a:b]).astype(np.int64),
                   meta[:, 5] == 2, meta[:, 0] == 11, (sh["p1_char"], sh["p2_char"]))


def _stunned(a):
    return ((a >= 50) & (a <= 96)) | np.isin(a, (100, 143, 145))


def _blocking(a):
    return (a >= 150) & (a <= 166)


_GUARD = {}


def _guard_lut(char):
    """[action] -> bit 0 has to be guarded crouching, bit 1 standing, bit 2 neither; 0 also when unknown."""
    lut = _GUARD.get(char)
    if lut is None:
        lut = np.zeros(1024, np.uint8)
        for a in range(300, 800):
            r = TB.guard(char, a)
            s, c = r["stand"], r["crouch"]
            if s is not None and c is not None:
                lut[a] = {(0, 1): 1, (1, 0): 2, (0, 0): 4}.get((int(s > 0), int(c > 0)), 0)
        _GUARD[char] = lut
    return lut


def tactics(r: Raw, o):
    """[n, TACTICS] what fighter `o` is doing on each frame."""
    a, y, n = r.A[:, o], r.x[:, o, 1], len(r.A)
    lut, act = _guard_lut(r.chars[o]), np.minimum(a, 1023)
    ahead = np.minimum(np.arange(n)+4, n-1)
    side = np.sign(r.x[:, 1-o, 0]-r.x[:, o, 0])
    toward = (r.x[ahead, o, 0]-r.x[:, o, 0])*side
    be = (a >= 220) & (a <= 226)
    # direction of a Border Escape: where it has gone 12 frames after it began
    on = be & np.r_[True, a[1:] != a[:-1]]
    start = np.maximum.accumulate(np.where(on, np.arange(n), 0))
    gone = (r.x[np.minimum(start+12, n-1), o, 0]-r.x[start, o, 0])*side[start]
    free, melee = a < 50, (a >= 300) & (a < 400)
    out = dict(
        ground_free=free & (y <= 0), air_free=free & (y > 0), dash_fwd=a == 200, dash_back=a == 201,
        air_dash=((a >= 202) & (a <= 213)) | np.isin(a, (215, 218, 219)), flight=a == 214,
        guard_stand=((a >= 150) & (a <= 153)) | ((a >= 159) & (a <= 163)),
        guard_crouch=((a >= 154) & (a <= 157)) | ((a >= 164) & (a <= 166)), guard_air=a == 158,
        stunned=_stunned(a), down=(a >= 97) & (a <= 114) & ~_stunned(a), tech=np.isin(a, M_TECH), melee=melee,
        melee_low=melee & ((lut[act] & 1) > 0), melee_high=melee & ((lut[act] & 2) > 0), shot=(a >= 400) & (a < 500),
        skill=(a >= 500) & (a < 600), spell=(a >= 600) & (a < 690), system=(a >= 690) & (a < 700),
        grab_or_unblockable=(lut[act] & 4) > 0, be_in=be & (gone > 0), be_out=be & (gone <= 0),
        grazing=r.graze[:, o], toward_me=toward > 8.0)
    return np.stack([out[k] for k in M.TACTICS], 1)


M_TECH = tuple(int(t) for t in M.TECH[1:])


def _within(event, h):
    """event[t+1 .. t+h] any; and whether that stretch is inside the recording."""
    c = np.r_[0, np.cumsum(event)]
    n = len(event)
    e = np.minimum(np.arange(n)+1+h, n)
    return c[e]-c[np.minimum(np.arange(n)+1, n)] > 0


def _alive(live, h):
    """live on every frame t .. t+h"""
    c = np.r_[0, np.cumsum(~live)]
    n = len(live)
    e = np.arange(n)+h+1
    return (e <= n) & (c[np.minimum(e, n)] == c[np.arange(n)])


def card_plays(r: Raw, o):
    """(robe, attack spell outside a combo, other system or skill card, get-up invulnerability), attack in a combo"""
    q, a, d = r.cards[:, o], r.A[:, o], r.A[:, 1-o]
    count = (q < 65535).sum(1)
    t = np.flatnonzero((count[1:] < count[:-1]) & r.live[1:] & r.live[:-1] & ~r.vapor[1:] & ~r.vapor[:-1])+1
    g = q[t-1, 0]
    out = np.zeros((5, len(a)), bool)
    combo = (d[t] >= 50) & (d[t] < 150)
    up = (g == 0) | (g == 12)
    robe = (g == 13) & _blocking(a[t-1])
    for k, m in enumerate((robe, (g >= 200) & (g < 65535) & ~combo, (g < 200) & ~up & (g != 13), up, (g >= 200) & (g < 65535) & combo)):
        out[k, t[m]] = True
    return out


def contacts(r: Raw, attacker):
    """(hit, block) edges dealt by `attacker`, from the defender's state."""
    d = 1-attacker
    a, hp, sp = r.A[:, d], r.hp[:, d], r.spirit[:, d]
    hit, block = _stunned(a), _blocking(a)
    was = np.r_[False, (hit | block)[:-1]]
    change = np.r_[False, a[1:] != a[:-1]]
    edge = (hit | block) & (~was | change | np.r_[False, hp[1:] < hp[:-1]] | (block & np.r_[False, sp[1:] < sp[:-1]]))
    edge &= r.live
    return edge & hit, edge & block


def targets(r: Raw, side, tau):
    """Labels about the future / hidden present for every row."""
    n, o = len(r.A), 1-side
    t = np.arange(n)
    out = {}
    tac = tactics(r, o)
    out["tactic"] = np.zeros((n, len(M.HORIZONS), len(M.TACTICS)), bool)
    out["offset"] = np.zeros((n, len(M.HORIZONS), 2), np.float32)
    out["future_ok"] = np.zeros((n, len(M.HORIZONS)), bool)
    p = r.x[np.maximum(tau, 0), o]
    pf = r.face[np.maximum(tau, 0), o]
    f = np.where(r.face[:, side] < 0, -1.0, 1.0)
    for k, h in enumerate(M.HORIZONS):
        e = np.minimum(t+h, n-1)
        out["future_ok"][:, k] = _alive(r.live, h) & (tau >= 0)
        out["tactic"][:, k] = tac[e]
        age = np.maximum(0, t-tau)+h                                  # perception_v15._projection carried on to t+h
        x = np.clip(p[:, 0]+p[:, 2]*pf*age, 40.0, 1240.0)
        y = np.maximum(0.0, p[:, 1]+p[:, 3]*age-0.3*age*(age+1))
        out["offset"][:, k, 0], out["offset"][:, k, 1] = (r.x[e, o, 0]-x)*f, r.x[e, o, 1]-y
    a = r.A[:, o]
    on = np.r_[False, a[1:] != a[:-1]] & (a >= 300) & (a < 400)
    lut = _guard_lut(r.chars[o])[np.minimum(a, 1023)]
    robe, attack, other, up, combo = card_plays(r, o)
    soon = [_within(on, 8), _within(on & ((lut & 1) > 0), 8), _within(on & ((lut & 2) > 0), 8),
            _within(robe, 16), _within(attack, 16), _within(other, 16), _within(up, 16)]
    out["soon"] = np.stack(soon, 1)
    ok8, ok16 = _alive(r.live, 8) & (tau >= 0), _alive(r.live, 16) & (tau >= 0)
    clear = ok16 & ~_within(r.vapor, 16) & ~r.vapor
    out["soon_ok"] = np.stack((ok8, ok8, ok8, clear, clear & ~_within(combo, 16), clear, clear), 1)
    out["tech"] = np.zeros(n, np.int8)
    start = np.r_[False, a[1:] != a[:-1]]
    for k, z in reversed(list(enumerate(M_TECH, 1))):
        out["tech"][_within(start & (a == z), 16)] = k
    out["tech_ok"] = ok16
    # the true situation at t, only to choose which rows a check looks at
    out["me"], out["foe"] = r.A[:, side].astype(np.int16), a.astype(np.int16)
    out["gap"] = np.abs(r.x[:, 0, 0]-r.x[:, 1, 0]).astype(np.float32)
    # contacts
    mine, theirs = contacts(r, side), contacts(r, o)
    any_ = mine[0] | mine[1] | theirs[0] | theirs[1]
    nxt = np.full(n+1, n, np.int64)
    for i in range(n-1, -1, -1):
        nxt[i] = i if any_[i] else nxt[i+1]
    c = nxt[np.minimum(t+1, n)]                                       # next contact strictly after t
    found = c-t <= WINDOW
    ci = np.minimum(c, n-1)
    kind = np.select([mine[0][ci], mine[1][ci], theirs[0][ci]], [0, 1, 2], 3)
    out["contact"] = np.where(found, np.minimum((c-t-1)//4, 7)*4+kind, 32).astype(np.int8)
    ok = _alive(r.live, WINDOW)
    out["contact_ok"] = ok | (found & r.live)
    # exchange: from the contact until both have been calm for EXCHANGE frames
    busy = _stunned(r.A).any(1) | _blocking(r.A).any(1) | ((r.A >= 97) & (r.A <= 114)).any(1)
    last = np.full(n, n-1)                                            # first frame of the next EXCHANGE calm ones
    run, stop = 0, n-1
    for i in range(n-1, -1, -1):
        run = 0 if busy[i] else run+1
        if run >= EXCHANGE:
            stop = i
        last[i] = stop
    finish = np.minimum(last[ci]+EXCHANGE-1, n-1)
    hp = np.maximum(r.hp, 0)
    swing = (hp[t, o]-hp[finish, o])-(hp[t, side]-hp[finish, side])
    same = np.cumsum(np.r_[0, np.diff(r.live.astype(int)) == -1])     # round number: HP refills between rounds
    good = found & (same[finish] == same[t]) & r.live
    out["swing"], out["swing_ok"] = np.where(good, swing/1000.0, 0.0).astype(np.float32), good
    follow = nxt_after(mine[0], ci) <= last[ci]
    out["chase"], out["chase_ok"] = follow & (kind == 0), good & (kind == 0)
    return out


def nxt_after(event, at):
    """First frame > at with the event (n when none)."""
    n = len(event)
    nxt = np.full(n+1, n, np.int64)
    for i in range(n-1, -1, -1):
        nxt[i] = i if event[i] else nxt[i+1]
    return nxt[np.minimum(at+1, n)]


# ------------------------------------------------------------------ writing
class _Seldom:
    """Rows of a block; equal neighbours are stored once."""

    def __init__(self):
        self.rows, self.at, self._last = [], [], None

    def add(self, row):
        key = row.tobytes()
        if key != self._last:
            self.rows.append(row.copy())
            self._last = key
        self.at.append(len(self.rows)-1)


def seat(packets, demo, raw, side, delay):
    """All arrays of one seat. packets: indexable (frame, ext)."""
    from .live_v15 import offline
    record = X.label_episode(packets, side, demo, delay=delay)
    n = len(record.labels)
    out = {k: np.zeros((n, *FV.SHAPES[k]), np.float16) for k in DENSE}
    ids = {k: np.zeros((n, len(FV.INT_BLOCKS[k])), np.int16) for k in IDS}
    flags = np.zeros((n, len(FV.FLAGS)), bool)
    rare = {k: _Seldom() for k in RARE}
    cards = [_Seldom() for _ in range(FV.SHAPES["cards"][0])]
    card_id = np.zeros((n, FV.SHAPES["cards"][0]), np.int16)
    objects = {k: ([], [], np.zeros(n+1, np.int64)) for k, _ in OBJECTS}
    root, mask, answer = np.zeros(n, np.int8), np.zeros(n, np.uint16), np.full((n, 4), -1, np.int8)
    tau = np.zeros(n, np.int64)
    for t, (f, v, plan, step) in enumerate(offline(packets, side, record.labels, delay=delay)):
        for k in DENSE:
            out[k][t] = f[k]
        for k in IDS:
            ids[k][t] = f[k]
        flags[t] = f["flags"]
        for k in RARE:
            rare[k].add(f[k])
        for j, c in enumerate(cards):
            c.add(f["cards"][j])
        card_id[t] = f["card_id"]
        for k, i in OBJECTS:
            rows, names, at = objects[k]
            on = np.flatnonzero(f[k][:, 0] > 0.5)
            if len(on) and on[-1] != len(on)-1:
                raise ValueError("object rows with a hole")
            rows.append(f[k][:len(on)].astype(np.float16))
            names.append(f[i][:len(on)].astype(np.int16))
            at[t+1] = at[t]+len(on)
        tau[t] = v["tau"]
        if plan.root is not None:
            r, names = ROOTS[plan.root.name]
            root[t] = r
            mask[t] = sum(1 << names.index(c) for c in plan.root.choices)
            if step.heads:
                answer[t, 0] = names.index(step.heads[0])
                if len(step.heads) == 4:
                    _, d, b, h = step.heads
                    answer[t, 1:] = X.STICKS.index(d), X.CHORDS.index(b), X.HOLDS.index(h)
    for k in RARE:
        out[k], out[k+"_at"] = np.stack(rare[k].rows).astype(np.float16), np.array(rare[k].at, np.int32)
    first = np.cumsum([0]+[len(c.rows) for c in cards])
    out["cards"] = np.concatenate([np.stack(c.rows) for c in cards]).astype(np.float16)
    out["cards_at"] = np.stack([np.array(c.at, np.int64)+q for c, q in zip(cards, first)], 1).astype(np.int32)
    for k, i in OBJECTS:
        rows, names, at = objects[k]
        out[k], out[i], out[k+"_at"] = np.concatenate(rows), np.concatenate(names), at.astype(np.int32)
    out.update(ids, card_id=card_id, flags=flags)
    active = np.array(demo.active, bool)
    out.update(root=root, mask=mask, answer=answer, sup=(root > 0) & (answer[:, 0] >= 0) & active[:n] & active[1:n+1],
               tau=tau.astype(np.int32))
    out.update({"y_"+k: v[:n] for k, v in targets(raw, side, np.r_[tau, tau[-1:]]).items()})
    for k in out:
        if out[k].dtype == np.float32:
            out[k] = out[k].astype(np.float16)
        if out[k].dtype == np.float16 and not np.isfinite(out[k]).all():
            raise ValueError(f"{k} not finite")
    stats = dict(skills=len(record.accepted), rejected=len(record.rejected))
    return out, stats


# ------------------------------------------------------------------ reading
class Seat:
    """One file (.npz or .skz), expandable to network inputs for any row range."""

    def __init__(self, path_or_arrays):
        if isinstance(path_or_arrays, dict):
            self.z = path_or_arrays
        else:
            p = Path(path_or_arrays)
            if p.suffix == ".skz":
                self.z = _load_skz(p)
            else:
                # Single sequential read avoids ~45 random seek/read round-trips per file on NFS/PVC.
                with np.load(io.BytesIO(p.read_bytes()), allow_pickle=False) as z:
                    self.z = {k: z[k] for k in z.files}
        self.n = len(self.z["root"])
        self.keys = KEYS.rows(self.z)
        self._target_keys = ("root", "mask", "answer", "sup") + tuple(k for k in self.z if k.startswith("y_"))

    def inputs(self, a, b):
        z, out = self.z, {}
        for k in DENSE:
            out[k] = z[k][a:b].astype(np.float32)
        out["keys"] = self.keys[a:b].copy()
        for k in RARE:
            out[k] = z[k][z[k+"_at"][a:b]].astype(np.float32)
        out["cards"] = z["cards"][z["cards_at"][a:b]].astype(np.float32)
        for k in (*IDS, "card_id"):
            out[k] = z[k][a:b].astype(np.int64)
        for k, i in OBJECTS:
            at = z[k+"_at"]
            lo, hi = at[a], at[b]
            count = np.diff(at[a:b+1])
            row = np.repeat(np.arange(b-a), count)
            slot = np.arange(lo, hi)-np.repeat(at[a:b], count)
            out[k] = np.zeros((b-a, *FV.SHAPES[k]), np.float32)
            out[i] = np.zeros((b-a, FV.SHAPES[k][0]), np.int64)
            out[k][row, slot], out[i][row, slot] = z[k][lo:hi], z[i][lo:hi]
        out["flags"] = z["flags"][a:b]
        return out

    def compact(self, a, b):
        """The same rows unexpanded: what expand() needs to rebuild them, on any device."""
        z = self.z
        out = {k: z[k][a:b] for k in (*DENSE, *IDS, "card_id", "flags")}
        out["keys"] = self.keys[a:b]
        n_rows = b - a
        for k in RARE:
            at = z[k+"_at"][a:b]
            if n_rows > 0:
                lo, hi = int(at[0]), int(at[-1])
                if hi >= lo and (n_rows == 1 or bool((at[1:] >= at[:-1]).all())):
                    out[k] = z[k][lo:hi+1]
                    out[k+"_at"] = (at - lo).astype(np.int32)
                    continue
            used, where = np.unique(at, return_inverse=True)
            out[k], out[k+"_at"] = z[k][used], where.reshape(at.shape).astype(np.int32)
        # cards: [n_rows, 10], each column is monotonic in disjoint ranges when written by _Seldom
        at = z["cards_at"][a:b]
        if n_rows > 0:
            lo, hi = at[0], at[-1]
            if bool((hi >= lo).all()) and (n_rows == 1 or bool((at[1:] >= at[:-1]).all())):
                nc = at.shape[1]
                arr = z["cards"]
                slices = [arr[int(lo[j]):int(hi[j])+1] for j in range(nc)]
                offs = np.empty(nc, dtype=np.int32)
                acc = 0
                for j, s in enumerate(slices):
                    offs[j] = acc
                    acc += len(s)
                out["cards"] = np.concatenate(slices, axis=0)
                out["cards_at"] = (at - lo + offs).astype(np.int32)
            else:
                used, where = np.unique(at, return_inverse=True)
                out["cards"], out["cards_at"] = z["cards"][used], where.reshape(at.shape).astype(np.int32)
        else:
            used, where = np.unique(at, return_inverse=True)
            out["cards"], out["cards_at"] = z["cards"][used], where.reshape(at.shape).astype(np.int32)
        for k, i in OBJECTS:
            at = z[k+"_at"]
            lo, hi = int(at[a]), int(at[b])
            if lo == hi:
                out[k] = z[k][lo:hi]
                out[i] = z[i][lo:hi]
                out[k+"_row"] = np.empty(0, dtype=np.int32)
                out[k+"_slot"] = np.empty(0, dtype=np.int32)
            else:
                at_slice = at[a:b+1]
                count = np.diff(at_slice)
                row = np.repeat(np.arange(n_rows, dtype=np.int32), count)
                out[k], out[i], out[k+"_row"] = z[k][lo:hi], z[i][lo:hi], row
                out[k+"_slot"] = (np.arange(lo, hi, dtype=np.int32)-np.repeat(at_slice[:-1], count)).astype(np.int32)
        return out

    def targets(self, a, b):
        z = self.z
        return {k: z[k][a:b] for k in self._target_keys}


_DIRECT_KEYS = (*DENSE, "keys", *IDS, "card_id", "flags")
_IND_KEYS = (*RARE, "cards")


def join(columns, t):
    """columns: per batch column the compact() pieces that follow each other, t rows together -> one compact batch."""
    out, b = {}, len(columns)
    all_single = all(len(parts) == 1 for parts in columns)
    if all_single:
        for k in _DIRECT_KEYS:
            out[k] = np.stack([parts[0][k] for parts in columns], axis=1)
        for k in _IND_KEYS:
            p0 = [parts[0][k] for parts in columns]
            bases = np.empty(b, dtype=np.int32)
            acc = 0
            for c, a in enumerate(p0):
                bases[c] = acc
                acc += len(a)
            out[k] = np.concatenate(p0, axis=0)
            out[k+"_at"] = np.stack([parts[0][k+"_at"] + int(bases[c]) for c, parts in enumerate(columns)], axis=1)
        for k, i in OBJECTS:
            for n in (k, i, k+"_slot"):
                out[n] = np.concatenate([parts[0][n] for parts in columns], axis=0)
            out[k+"_row"] = np.concatenate([parts[0][k+"_row"]*b + c for c, parts in enumerate(columns)]).astype(np.int32)
        return out

    for k in _DIRECT_KEYS:
        first = columns[0][0][k]
        whole = out[k] = np.empty((t, b, *first.shape[1:]), first.dtype)
        for c, parts in enumerate(columns):
            if len(parts) == 1:
                whole[:, c] = parts[0][k]
            else:
                at = 0
                for p in parts:
                    v = p[k]
                    whole[at:at+len(v), c] = v
                    at += len(v)
    pieces = []
    for c, parts in enumerate(columns):
        if len(parts) == 1:
            pieces.append((c, 0, parts[0]))
        else:
            off = 0
            for p in parts:
                pieces.append((c, off, p))
                off += len(p["flags"])
    for k in _IND_KEYS:
        shape = pieces[0][2][k+"_at"].shape[1:]
        at, base = np.empty((t, b, *shape), np.int32), 0
        arrs = []
        for c, off, p in pieces:
            q = p[k+"_at"]
            at[off:off+len(q), c] = q+base
            a = p[k]
            arrs.append(a)
            base += len(a)
        out[k], out[k+"_at"] = np.concatenate(arrs), at
    for k, i in OBJECTS:
        for n in (k, i, k+"_slot"):
            out[n] = np.concatenate([p[n] for _, _, p in pieces])
        out[k+"_row"] = np.concatenate([(p[k+"_row"]+off)*b+c for c, off, p in pieces]).astype(np.int32)
    return out


def expand(z, dtype=None):
    """Compact batch of tensors -> network inputs [T, B, ...] on the same device."""
    import torch
    t, b = z["flags"].shape[:2]
    dt = torch.float32 if dtype is None else dtype
    out = {k: z[k].to(dt) for k in (*DENSE, "keys")}
    for k in (*RARE, "cards"):
        out[k] = z[k].to(dt)[z[k+"_at"].long()]
    for k in (*IDS, "card_id"):
        out[k] = z[k].long()
    for k, i in OBJECTS:
        n, w = FV.SHAPES[k]
        at = z[k+"_row"].long()*n+z[k+"_slot"].long()
        out[k] = torch.zeros(t*b*n, w, dtype=dt, device=at.device).index_copy_(0, at, z[k].to(dt)).view(t, b, n, w)
        out[i] = torch.zeros(t*b*n, dtype=torch.long, device=at.device).index_copy_(0, at, z[i].long()).view(t, b, n)
    out["flags"] = z["flags"]
    return out


# ------------------------------------------------------------------ whole corpus
def delay_of(match_id, side):
    return DELAYS[hashlib.sha256(f"{match_id}/{side}".encode()).digest()[0] % len(DELAYS)]


def code_sha():
    h = hashlib.sha256()
    here = Path(__file__).parent
    for n in ("bc_data_v15", "features_v15", "perception_v15", "v15_action", "live_v15", "tables_v15"):
        h.update((here/f"{n}.py").read_bytes())
    h.update(repr((M.HORIZONS, M.TACTICS, M.SOON, M.TECH)).encode())      # of the network only the label lists
    h.update((here/"tables_v15.npz").read_bytes())
    return h.hexdigest()


class _Packets:
    """The whole recording, decoded once: labelling, then assembling."""

    def __init__(self, r):
        self.all = [r.packet(i)[:2] for i in range(r.n)]

    def __getitem__(self, i):
        return self.all[i]

    def __len__(self):
        return len(self.all)

    def __iter__(self):
        return iter(self.all)


_C = {}


def _open(source, k):
    """-> (packets reader with .n .packet(i), cache, shard row, {pids})"""
    import v15_leak_scan as S
    kind, *where = source
    if source not in _C:
        _C.clear()
        if kind == "block":
            from .blocks_v13 import Block
            _C[source] = Block(where[0])
        else:
            _C[source] = S.RawWireCache(where[0])
    if kind == "block":
        from .blocks_v15 import BlockReplay
        r, m = BlockReplay(_C[source], k), _C[source].info["matches"][k]
        return r, _C[source].cache, r.sh, {"pid": (m.get("p1_pid", 0), m.get("p2_pid", 0))}
    sh = _C[source].shards[k]
    return S.Replay(_C[source], Path(where[1]), sh), _C[source], sh, {}


def _job(args):
    if len(args) == 5:
        source, k, name, side, out = args
        fmt = os.environ.get("SOKU_DATA_FORMAT", "npz")
    else:
        source, k, name, side, out, fmt = args
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts"))
    import v15_action_probe as AP
    ext = ".skz" if fmt == "zst" else ".npz"
    path = Path(out)/f"{name}-{side}{ext}"
    began = time.time()
    try:
        r, cache, sh, more = _open(source, k)
        z, stats = seat(_Packets(r), AP.demo(cache, sh, side), Raw.of(cache, sh), side, delay_of(sh["match_id"], side))
    except Exception as e:                                                 # listed, never silently dropped
        return dict(file=path.name, error=repr(e)[:300])
    tmp = path.with_suffix(f".tmp{ext}")
    if fmt == "zst":
        _save_skz(tmp, z, level=int(os.environ.get("SOKU_ZSTD_LEVEL", "1")))
    elif fmt == "raw_npz":
        np.savez(tmp, **z)
    else:
        np.savez_compressed(tmp, **z)
    os.replace(tmp, path)
    if "pid" in more:
        more = {"pid": more["pid"][side], "foe_pid": more["pid"][1-side]}
    return dict(file=path.name, match=sh["match_id"], side=side, char=sh[f"p{side+1}_char"], foe=sh[f"p{2-side}_char"],
                rows=len(z["root"]), sup=int(z["sup"].sum()), bytes=path.stat().st_size,
                raw_bytes=int(sum(v.nbytes for v in z.values())), delay=delay_of(sh["match_id"], side),
                elo=sh.get(f"p{side+1}_elo"), foe_elo=sh.get(f"p{2-side}_elo"), won=str(sh.get("winner")) == str(side),
                source=sh.get("source_rep"), seconds=round(time.time()-began, 1), **more, **stats)


def held_out(match, pids=()):
    """Whether a match is for checking only. With player numbers: any match of one player in 50. Else one match in 20."""
    pids = [p for p in pids if p]
    if pids:
        return any(hashlib.sha256(f"pid{p}".encode()).digest()[0] % 50 == 0 for p in pids)
    return hashlib.sha256(str(match).encode()).digest()[0] % 20 == 0


def _local(cache, ext):
    seen = set()
    for k, s in enumerate(json.loads((Path(cache)/"manifest.json").read_text(encoding="utf-8"))["shards"]):
        rep = s.get("source_rep") or s["match_id"]
        if rep not in seen and (Path(ext)/(s["stem"]+".npz")).exists():    # the same recording can appear twice
            seen.add(rep)
            yield ("cache", str(cache), str(ext)), k, s["stem"], (s["p1_char"], s["p2_char"]), s["match_id"], ()


def _blocks(roots):
    from .blocks_v13 import Block
    for root in roots:
        for m in Block(root).matches:
            if m.get("ext", True) and not m.get("replay_nondeterministic"):
                yield ("block", str(root)), m["stem"], m["stem"], (m["p1_char"], m["p2_char"]), m["stem"], (m["p1_pid"], m["p2_pid"])


def _missing(out, seats, ext=".npz"):
    """The seats not yet written. A file counts only once its line is in seats.jsonl: training reads that list, so a
    file finished just before the job was killed is made again rather than lost."""
    path = Path(out)/"seats.jsonl"
    if not path.exists():
        return seats
    raw = path.read_text(encoding="utf-8")
    if raw and not raw.endswith("\n"):                                     # killed while writing this line
        raw = raw[:raw.rfind("\n")+1]
        path.write_text(raw, encoding="utf-8")
    have = {q["file"] for q in map(json.loads, raw.splitlines()) if "error" not in q}
    return [q for q in seats if f"{q[2]}-{q[3]}{ext}" not in have]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--chars", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--matches", type=int, default=0, help="seats in total, 0 = all")
    ap.add_argument("--blocks", nargs="+", help="extcols block directories instead of the local cache")
    ap.add_argument("--held-out", action="store_true", help="only the matches kept for checking")
    ap.add_argument("--format", choices=("npz", "zst", "raw_npz"), default=os.environ.get("SOKU_DATA_FORMAT", "npz"),
                    help="output format: npz (zlib), zst (.skz, zstd-1 raw-packed, recommended), raw_npz (uncompressed)")
    ap.add_argument("--cache", default="D:/thsoku/soku-ai/data/cache/shards_v3_raw")
    ap.add_argument("--ext", default="D:/thsoku/soku-ai/data/ext_corpus_v2")
    a = ap.parse_args(argv)
    from concurrent.futures import ProcessPoolExecutor
    ext = ".skz" if a.format == "zst" else ".npz"
    found = _blocks(a.blocks) if a.blocks else _local(a.cache, a.ext)
    seats = [(source, k, name, side, str(a.out), a.format) for source, k, name, chars, match, pids in found for side in (0, 1)
             if chars[side] in a.chars and (not a.held_out or held_out(match, pids))]
    if not a.blocks:                                                       # a block is read from one end to the other
        random.Random(15).shuffle(seats)
    if a.matches:
        seats = seats[:a.matches]
    a.out.mkdir(parents=True, exist_ok=True)
    seats = _missing(a.out, seats, ext=ext)
    sha = code_sha()
    head = a.out/"head.json"
    if head.exists() and json.loads(head.read_text())["code"] != sha:
        raise SystemExit("this directory was written by other code; use a new one")
    head.write_text(json.dumps(dict(schema=SCHEMA, features=FV.SCHEMA, code=sha, format=a.format, chars=a.chars, seats=len(seats))))
    began, done, bad, rows = time.time(), 0, 0, 0
    with ProcessPoolExecutor(a.jobs, initializer=_low) as pool, open(a.out/"seats.jsonl", "a", encoding="utf-8") as log:
        for q in pool.map(_job, seats):
            done += 1
            log.write(json.dumps(q)+"\n")
            log.flush()
            bad += "error" in q
            rows += q.get("rows", 0)
            if done % 50 == 0 or done == len(seats):
                print(f"{done}/{len(seats)} seats, {rows/1e6:.2f}M rows, {bad} failed, {rows/(time.time()-began):.0f} rows/s", flush=True)


def _low():
    if os.name == "nt":
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    elif os.environ.get("SOKU_LOW_PRIO") == "1":
        os.nice(10)


if __name__ == "__main__":
    main()
