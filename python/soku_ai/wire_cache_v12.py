"""Cached (imitation) data path of feature version 12, next to wire_cache.py's v8 path.

* `extract_v12_batch`: `wire_cache.extract_v8_batch` (v9 + v10 dims) plus the v12 habit block, the extension
  block and the per-object extension dims, and the character columns of the action tensor; equal to
  `model_v12.features_v12` on the same frames (tests/test_v12.py), also with observation delay (`g_opp` /
  `ready` of prepare_v8_segment; env.Delay + Delay.view_ext, tests/test_v12_delay_ext.py).
* `habit12_segment_from_cache`: the opponent's v12 habit features on each frame of a segment, computed with the
  very functions the live tracker uses (model_v12.habit12_step / habit12_features), from the start of the match;
  `habit12_delayed_segment`: the same on a delayed view.
* `hold_lock_from_cache`: vectorized twin of `model_v12.hold_lock_on` (undelayed or delayed view).
* Extension sidecar: the corpus `data/ext_corpus_v1/<id>.npz` (one kind-6 packet body per frame of
  `data/shards_v3/<id>.npz`: arrays `ext` (bytes) + `offsets`) is turned once into per-shard files aligned with
  the raw cache's frames and objects. Version 2 stores, besides the per-player features, the RAW per-object
  values (model_v12.OBJ_RAW_COLS) and both players' motion frame counters; the object token dims [18, 34) and
  the game-knowledge numeric dims are computed from them at load time by the same vectorized functions the live
  path uses (model_v12.object_token_ext, game_knowledge, object_triggers; the trigger rules also read both
  fighters' action / sequence / pose / position from the raw cache and the objects' owner / position), so table
  changes need no rebuild. Version 1 files
  (features only) cannot feed a v12 model any more; rebuild them (files of another version are rebuilt in
  place, current ones are skipped):

      python -m soku_ai.wire_cache_v12 --ext-dir data/ext_corpus_v1 --out-dir data/cache/ext_v12 --workers 8

  Matches without a corpus file have no sidecar file; their frames get the "missing" flag (as a game without
  extension packets does live).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import threading

import numpy as np

from . import protocol as wire
from .model_v12 import (
    EXT_PLAYER_DIM,
    HABIT12_DIM,
    NO_HABIT12,
    OBJ_BASE_RAW_COLS,
    OBJ_EXT_DIM,
    OBJ_GEO_DIM,
    OBJ_GEO_RAW_COLS,
    OBJ_KIND_DIM,
    OBJ_RAW_COLS,
    OBJ_TOKEN_EXT_DIM,
    ext_player_features,
    ext_v2,
    numeric_tail,
    object_kind_onehot,
    object_token_geo,
    habit12_features,
    habit12_step,
    match_ext_objects,
    object_raw_rows,
    object_token_ext,
)
from .wire_cache import RawWireCache, _derived_memo, extract_v8_batch, load_raw_cache

SIDECAR_VERSION = 3            # 3: + obj_geo (model_v12.OBJ_GEO_RAW_COLS, int32), EXT_OBJ_V2 collision state
# ext_player_features of a default protocol.ExtFighter (the opponent of a delayed view whose packet is not known):
# character independent (no skill levels), and not all zero (combo rate 1, ...).
_DEFAULT_EXT_PLAYER = np.asarray(ext_player_features(wire.ExtFighter(), 0), dtype=np.float32)


# --- extension sidecar ---------------------------------------------------------------------------

def ext_bodies(path):
    """Per-frame kind-6 packet bodies of one corpus file (a 16-byte packet header, if present, is dropped)."""
    with np.load(path, allow_pickle=False) as z:
        buf = np.asarray(z["ext"]).tobytes()
        offs = np.asarray(z["offsets"]).astype(np.int64)
    if offs[0] != 0:
        offs = np.concatenate(([0], offs))
    out = []
    for a, b in zip(offs[:-1], offs[1:]):
        body = buf[a:b]
        if len(body) >= wire.HEADER.size:
            magic, ver, kind, n, seq = wire.HEADER.unpack_from(body)
            if magic == wire.MAGIC and kind == wire.EXT_KIND and n == len(body) - wire.HEADER.size:
                body = body[wire.HEADER.size:]
        out.append(body)
    return out


def _build_one(args):
    cache_dir, ext_path, out_dir, stem = args
    cache = load_raw_cache(cache_dir)
    entry = cache.shard_for(stem)
    f0, T = int(entry["frame_start"]), int(entry["num_frames"])
    bodies = ext_bodies(ext_path)
    if len(bodies) != T:
        return stem, f"frame count {len(bodies)} != shard {T}"
    player = np.zeros((T, 2, EXT_PLAYER_DIM), dtype=np.float32)
    pframe = np.zeros((T, 2), dtype=np.uint32)
    ok = np.zeros(T, dtype=np.bool_)
    n_obj = int(entry["num_objects"])
    nb = len(OBJ_BASE_RAW_COLS)
    obj_raw = np.zeros((n_obj, nb), dtype=np.uint32)
    obj_geo = np.zeros((n_obj, len(OBJ_GEO_RAW_COLS)), dtype=np.int32)
    o_base = int(entry["obj_start"])
    for t, body in enumerate(bodies):
        g = f0 + t
        try:
            e = wire.decode_ext(int(cache.frame_seq[g]), body)
        except ValueError:
            continue
        f = cache.reconstruct_frame(g)
        ok[t] = True
        for s in (0, 1):
            player[t, s] = ext_player_features(e.players[s], f.players[s].character)
            pframe[t, s] = e.players[s].frame
        if f.objects:
            o0 = int(cache.obj_offsets[g]) - o_base
            chars = (f.players[0].character, f.players[1].character)
            rows = np.asarray(object_raw_rows(f.objects, match_ext_objects(f.objects, e), chars, v2=ext_v2(e)),
                              dtype=np.int64).reshape(-1, len(OBJ_RAW_COLS))
            obj_raw[o0:o0 + len(rows)] = rows[:, :nb]
            obj_geo[o0:o0 + len(rows)] = rows[:, nb:]
    # `obj` (the version 1 features) is kept for code that predates version 2
    obj = object_token_ext(np.concatenate((obj_raw.astype(np.int64), obj_geo.astype(np.int64)), 1))[:, :OBJ_EXT_DIM]
    out = Path(out_dir) / f"{stem}.npz"
    tmp = out.with_name(f"{stem}.tmp.npz")
    np.savez_compressed(tmp, player=player, ok=ok, obj=obj, obj_raw=obj_raw, obj_geo=obj_geo, pframe=pframe,
                        version=np.int32(SIDECAR_VERSION))
    tmp.replace(out)
    return stem, dict(frames=T, ext_frames=int(ok.sum()), objects=n_obj, matched=int(obj_raw[:, 0].sum()))


def sidecar_version(path):
    try:
        with np.load(path, allow_pickle=False) as z:
            return int(z["version"]) if "version" in z.files else 1
    except (OSError, ValueError):
        return 0


def build_ext_sidecar(cache_dir, ext_dir, out_dir, *, workers=4, limit=None, only=None):
    cache = load_raw_cache(cache_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for sh in cache.shards:
        p = Path(ext_dir) / f"{sh['stem']}.npz"
        if only is not None and sh["stem"] not in only:
            continue
        q = out_dir / f"{sh['stem']}.npz"
        if p.is_file() and not (q.is_file() and sidecar_version(q) == SIDECAR_VERSION):
            jobs.append((str(cache_dir), str(p), str(out_dir), sh["stem"]))
    jobs = jobs[:limit] if limit else jobs
    report = {}
    if workers <= 1 or len(jobs) <= 1:
        for j in jobs:
            stem, r = _build_one(j)
            report[stem] = r
            print(stem, r, flush=True)
    else:
        with ProcessPoolExecutor(workers) as ex:
            for stem, r in ex.map(_build_one, jobs):
                report[stem] = r
                print(stem, r, flush=True)
    return report


class ExtSidecar:
    """Per-shard extension features aligned with a RawWireCache (LRU of decompressed shards)."""

    def __init__(self, root, cache: RawWireCache, max_shards=256):
        self.root = Path(root)
        self.cache = cache
        self.available = {p.stem for p in self.root.glob("*.npz")} if self.root.is_dir() else set()
        self.starts = np.asarray([int(s["frame_start"]) for s in cache.shards], dtype=np.int64)
        self._lru = OrderedDict()
        self._lock = threading.Lock()
        self.max_shards = int(max_shards)

    def __len__(self):
        return len(self.available)

    def _shard(self, k):
        with self._lock:
            hit = self._lru.get(k)
            if hit is not None:
                self._lru.move_to_end(k)
                return hit
        sh = self.cache.shards[k]
        data = None
        if sh["stem"] in self.available:
            path = self.root / f"{sh['stem']}.npz"
            with np.load(path, allow_pickle=False) as z:
                if "obj_raw" not in z.files or "obj_geo" not in z.files:
                    raise RuntimeError(f"{path}: extension sidecar version < 3 (no object geometry); rebuild it: "
                                       f"python -m soku_ai.wire_cache_v12 --out-dir {self.root}")
                raw = np.concatenate((np.asarray(z["obj_raw"]).astype(np.int64),
                                      np.asarray(z["obj_geo"]).astype(np.int64)), 1)
                data = (np.asarray(z["player"]), np.asarray(z["ok"]), raw, np.asarray(z["pframe"]))
        with self._lock:
            self._lru[k] = data
            while len(self._lru) > self.max_shards:
                self._lru.popitem(last=False)
        return data

    def lookup(self, g, obj_idx=None, obj_rows=None, return_raw=False):
        """-> (player float32 [N, 2, 20], ok bool [N], obj float32 [E, 16] (token dims [18, 34)), pframe int64
        [N, 2] (motion frame counters)) for global frames `g` and the global cache object indices `obj_idx` of
        rows `obj_rows` (indices into g)."""
        player, ok, raw, pframe = self._lookup_raw(g, obj_idx, obj_rows)
        ctx = None
        if len(raw) and raw[:, 0].any():
            from .object_triggers import fighter_ctx_arrays
            c = self.cache
            g = np.asarray(g, dtype=np.int64)
            F, Fxy = fighter_ctx_arrays(np.asarray(c.p_i8[g, :, 0]), np.asarray(c.p_u16[g, :, :3]),
                                        np.asarray(c.p_f32[g, :, :2]), pframe, player)
            oi = np.asarray(obj_idx, dtype=np.int64)
            own = (np.asarray(c.obj_u8[oi, 0]) == 1).astype(np.int64)
            rows = np.asarray(obj_rows, dtype=np.int64)
            ctx = (F, Fxy, 2 * rows + own, 2 * rows + 1 - own, np.asarray(c.obj_f32[oi, :2], dtype=np.float64))
        out = (player, ok, object_token_ext(raw, ctx=ctx), pframe)
        return out + (raw,) if return_raw else out

    def lookup_delayed(self, g_me, g_opp, ready, sides, obj_idx=None, obj_rows=None, return_raw=False):
        """`lookup` for rows of a delayed view (env.Delay + Delay.view_ext): row i is `sides[i]`'s view of frame
        g_me[i] whose opponent comes from frame g_opp[i] (unknown while not `ready[i]`). Own fighter, own objects
        and the 'packet present' flag come from the packet of g_me, the opponent fighter and the enemy objects
        (their rows are those of the frame they were taken from) from the packet of g_opp. No packet at g_me: no
        packet at all (ok False, everything zero). Packet at g_me but none for the opponent (warm-up, or a lost
        packet at g_opp): the opponent is a default protocol.ExtFighter. The trigger context reads the same
        composed fighters (view fighters, composed packet) as the live path."""
        g_me = np.asarray(g_me, dtype=np.int64)
        g_opp = np.asarray(g_opp, dtype=np.int64)
        ready = np.asarray(ready, dtype=np.bool_)
        if np.array_equal(g_me, g_opp) and ready.all():
            return self.lookup(g_me, obj_idx, obj_rows, return_raw)
        N = len(g_me)
        rows = np.arange(N)
        sides = np.broadcast_to(np.asarray(sides, dtype=np.int64), g_me.shape)
        opp = 1 - sides
        p_now, ok, raw, f_now = self._lookup_raw(g_me, obj_idx, obj_rows)
        p_old, ok_old, _, f_old = self._lookup_raw(g_opp)
        old = ready & ok_old & ok
        player = p_now.copy()
        player[rows, opp] = np.where(old[:, None], p_old[rows, opp], _DEFAULT_EXT_PLAYER[None, :])
        pframe = f_now.copy()
        pframe[rows, opp] = np.where(old, f_old[rows, opp], 0)
        player[~ok] = 0.0
        pframe[~ok] = 0
        if len(raw):
            raw[~ok[np.asarray(obj_rows, dtype=np.int64)]] = 0
        ctx = None
        if len(raw) and raw[:, 0].any():
            from .object_triggers import fighter_ctx_arrays
            c = self.cache
            face = np.array(c.p_i8[g_me, :, 0])
            u16 = np.array(c.p_u16[g_me, :, :3])
            xy = np.array(c.p_f32[g_me, :, :2])
            face[rows, opp] = np.where(ready, c.p_i8[g_opp, opp, 0], 0)
            u16[rows, opp] = np.where(ready[:, None], c.p_u16[g_opp, opp, :3], 0)
            xy[rows, opp] = np.where(ready[:, None], c.p_f32[g_opp, opp, :2], 0.0)
            F, Fxy = fighter_ctx_arrays(face, u16, xy, pframe, player)
            oi = np.asarray(obj_idx, dtype=np.int64)
            own = (np.asarray(c.obj_u8[oi, 0]) == 1).astype(np.int64)
            orow = np.asarray(obj_rows, dtype=np.int64)
            ctx = (F, Fxy, 2 * orow + own, 2 * orow + 1 - own, np.asarray(c.obj_f32[oi, :2], dtype=np.float64))
        out = (player, ok, object_token_ext(raw, ctx=ctx), pframe)
        return out + (raw,) if return_raw else out

    def _lookup_raw(self, g, obj_idx=None, obj_rows=None):
        """`lookup` before the object token dims: (player, ok, raw int64 [E, 17] (OBJ_RAW_COLS), pframe)."""
        g = np.asarray(g, dtype=np.int64)
        N = len(g)
        player = np.zeros((N, 2, EXT_PLAYER_DIM), dtype=np.float32)
        ok = np.zeros(N, dtype=np.bool_)
        pframe = np.zeros((N, 2), dtype=np.int64)
        E = 0 if obj_idx is None else len(obj_idx)
        raw = np.zeros((E, len(OBJ_RAW_COLS)), dtype=np.int64)
        if not self.available or N == 0:
            return player, ok, raw, pframe
        sk = np.searchsorted(self.starts, g, side="right") - 1
        for k in np.unique(sk):
            data = self._shard(int(k))
            if data is None:
                continue
            p_arr, ok_arr, r_arr, f_arr = data
            rows = np.nonzero(sk == k)[0]
            local = g[rows] - self.starts[k]
            player[rows] = p_arr[local]
            ok[rows] = ok_arr[local]
            pframe[rows] = f_arr[local]
            if E:
                sel = np.nonzero(sk[obj_rows] == k)[0]
                if len(sel):
                    raw[sel] = r_arr[obj_idx[sel] - int(self.cache.shards[int(k)]["obj_start"])]
        return player, ok, raw, pframe


# --- habits / hold lock ---------------------------------------------------------------------------

_CKPT = 512


def habit12_segment_from_cache(cache: RawWireCache, f_start: int, f_end: int, side: int, g_me) -> np.ndarray:
    """float32 [L, 50]: the OPPONENT's v12 habit features as `side`'s live tracker holds them on each frame
    `g_me` (a contiguous run of global frames of the match [f_start, f_end), delay 0), counted from the start
    of the match with the live functions. States every 512 frames are memoized per match side."""
    opp = 1 - side
    g_me = np.asarray(g_me, dtype=np.int64)
    lo, hi = int(g_me[0]) - f_start, int(g_me[-1]) + 1 - f_start
    if not np.array_equal(g_me, np.arange(lo, hi) + f_start):
        raise ValueError("habit12_segment_from_cache needs a contiguous segment")
    memo = _derived_memo(cache)
    key = ("h12", int(f_start), int(opp))
    ckpts = memo.setdefault(key, {0: NO_HABIT12})
    start = max(k for k in ckpts if k <= lo)
    state = ckpts[start]
    a0 = max(0, start - 1)
    act = np.asarray(cache.p_u16[f_start + a0:f_start + hi, opp, 0]).tolist()
    ys = np.asarray(cache.p_f32[f_start + a0:f_start + hi, opp, 1]).tolist()
    face = np.asarray(cache.p_i8[f_start + a0:f_start + hi, opp, 0]).tolist()
    ms = np.asarray(cache.frame_meta[f_start + a0:f_start + hi, 5]).tolist()
    out = np.empty((hi - lo, HABIT12_DIM), dtype=np.float32)
    for t in range(start, hi):
        j = t - a0
        if t % _CKPT == 0 and t not in ckpts:
            ckpts[t] = state
        known = face[j] != 0
        prev = act[j - 1] if (t > 0 and face[j - 1] != 0) else None
        state = habit12_step(state, prev, act[j], ys[j], ms[j] == 2 and known)
        if t >= lo:
            out[t - lo] = habit12_features(state)
    return out


def _habit12_state_at(cache: RawWireCache, f_start: int, side: int, lo: int):
    """The opponent's v12 habit state of `side`'s undelayed tracker before frame f_start + lo of the match
    (after frames [f_start, f_start + lo)), and that tracker's (previous opponent action or None) there.
    Shares the memoized states of `habit12_segment_from_cache`."""
    opp = 1 - side
    if lo <= 0:
        return NO_HABIT12, None
    memo = _derived_memo(cache)
    ckpts = memo.setdefault(("h12", int(f_start), int(opp)), {0: NO_HABIT12})
    start = max(k for k in ckpts if k <= lo)
    state = ckpts[start]
    a0 = max(0, start - 1)
    act = np.asarray(cache.p_u16[f_start + a0:f_start + lo, opp, 0]).tolist()
    ys = np.asarray(cache.p_f32[f_start + a0:f_start + lo, opp, 1]).tolist()
    face = np.asarray(cache.p_i8[f_start + a0:f_start + lo, opp, 0]).tolist()
    ms = np.asarray(cache.frame_meta[f_start + a0:f_start + lo, 5]).tolist()
    for t in range(start, lo):
        j = t - a0
        if t % _CKPT == 0 and t not in ckpts:
            ckpts[t] = state
        known = face[j] != 0
        prev = act[j - 1] if (t > 0 and face[j - 1] != 0) else None
        state = habit12_step(state, prev, act[j], ys[j], ms[j] == 2 and known)
    return state, None


def habit12_delayed_segment(cache: RawWireCache, f_start: int, side: int, seg) -> np.ndarray:
    """float32 [L, 50]: the opponent's v12 habit features as `side`'s live tracker holds them on each frame of a
    `prepare_v8_segment` segment WITH observation delay. Like the v8 segment fields, the segment is played as a
    fresh env.Delay and a fresh FrameTracker that inherits the match state (FrameTracker.inherit_match): the
    state before the segment is the undelayed one (`habit12_segment_from_cache`'s), then every frame of the
    segment steps it with what the delayed view shows (the opponent at g_opp, unknown while not ready; the
    current frame's match_state), the previous opponent action being the previous view's (none on the first
    frame, as after a reset). Exact for that definition (tests/test_v12_delay_ext.py). With delay 0 it differs
    from habit12_segment_from_cache (one continuous tracker) only in the first frame's previous action."""
    opp = 1 - side
    g_me = np.asarray(seg["g_me"], dtype=np.int64)
    g_opp = np.asarray(seg["g_opp"], dtype=np.int64)
    ready = np.asarray(seg["ready"], dtype=np.bool_)
    state, _ = _habit12_state_at(cache, f_start, side, int(g_me[0]) - f_start)
    face = np.where(ready, np.asarray(cache.p_i8[g_opp, opp, 0]), 0)
    act = np.where(ready, np.asarray(cache.p_u16[g_opp, opp, 0]).astype(np.int64), 0).tolist()
    ys = np.where(ready, np.asarray(cache.p_f32[g_opp, opp, 1]), 0.0).tolist()
    known = (face != 0).tolist()
    ms = np.asarray(cache.frame_meta[g_me, 5]).tolist()
    out = np.empty((len(g_me), HABIT12_DIM), dtype=np.float32)
    for k in range(len(g_me)):
        prev = act[k - 1] if (k > 0 and known[k - 1]) else None
        state = habit12_step(state, prev, act[k], ys[k], ms[k] == 2 and known[k])
        out[k] = habit12_features(state)
    return out


def hold_lock_from_cache(cache: RawWireCache, g_me, side, close_px, g_opp=None, ready=None) -> np.ndarray:
    """bool [N]: `model_v12.hold_lock_on` of `side`'s view on frames g_me; `g_opp` / `ready`: the delayed view's
    opponent source frames and warm-up flags (None: the undelayed view)."""
    g = np.asarray(g_me, dtype=np.int64)
    go = g if g_opp is None else np.asarray(g_opp, dtype=np.int64)
    side = np.broadcast_to(np.asarray(side, dtype=np.int64), g.shape)
    opp = 1 - side
    oa = np.asarray(cache.p_u16[go, opp, 0]).astype(np.int32)
    known = np.asarray(cache.p_i8[go, opp, 0]) != 0
    if ready is not None:
        known &= np.asarray(ready, dtype=np.bool_)
    combo = ((oa >= 50) & (oa < 97)) | (oa == 143) | (oa == 145)
    if close_px is None:
        return known & combo
    me = np.asarray(cache.p_f32[g, side, :2]).astype(np.float64)
    op = np.asarray(cache.p_f32[go, opp, :2]).astype(np.float64)
    dist = np.hypot(op[:, 0] - me[:, 0], op[:, 1] - me[:, 1])
    return known & (combo | (dist < float(close_px)))


# --- batch extraction ---------------------------------------------------------------------------

def knowledge_block_from_cache(cache: RawWireCache, g_me, sides, opp_visible, ext_ok, pframe, version=None,
                               g_opp=None):
    """float32 [N, 120]: `model_v12.knowledge_block` of side `sides` on frames g_me, vectorized. `g_opp`: the
    frames the (delayed) view's opponent comes from (None: g_me, delay 0); `opp_visible` False hides it."""
    from .game_knowledge import NA, knowledge
    kn = knowledge(version)
    rows = np.arange(len(g_me))
    g_opp = g_me if g_opp is None else np.asarray(g_opp, dtype=np.int64)
    u16 = np.asarray(cache.p_u16[g_me]).astype(np.int64)          # [N, 2, 13]: action, sequence, pose, sub, ...
    ch = np.asarray(cache.p_i8[g_me, :, 1]).astype(np.int64)      # [N, 2]
    me = u16[rows, sides]
    op = np.asarray(cache.p_u16[g_opp, 1 - sides]).astype(np.int64)
    ch_me = ch[rows, sides]
    ch_op = np.asarray(cache.p_i8[g_opp, 1 - sides, 1]).astype(np.int64)
    N = len(rows)
    a_me = kn.action_rows(ch_me, me[:, 0])
    a_op = np.where(opp_visible[:, None], kn.action_rows(ch_op, op[:, 0]), np.float32(0.0))
    true, false, zero = np.ones(N, np.bool_), np.zeros(N, np.bool_), np.zeros(N, np.int64)
    b_me = kn.fighter(true, ch_me, me[:, 0], me[:, 1], me[:, 2], me[:, 3], true, zero, false)
    b_op = kn.fighter(opp_visible, ch_op, op[:, 0], op[:, 1], op[:, 2], zero, false, pframe[rows, 1 - sides], ext_ok)
    out = np.concatenate((a_me, a_op.astype(np.float32), b_me, b_op), 1)
    assert out.shape[1] == 2 * NA + b_me.shape[1] * 2
    return out


def extract_v12_batch(cache: RawWireCache, g_me, sides, tracker, skill, habit12, ext: ExtSidecar | None,
                      input_delay=0, knowledge_version=None, g_opp=None, ready=None):
    """v12 twin of `extract_v8_batch`: (numeric [N, 255 + 15K + 120], act [N, 4], cards, weather,
    obj_flat [E, 34], obj_batch_idx, state_w). `habit12` float32 [N, 50] (habit12_segment_from_cache, or
    habit12_delayed_segment for a delayed view). `g_opp` / `ready` (prepare_v8_segment): the delayed view's
    opponent source frames and warm-up flags, exactly as env.Delay + Delay.view_ext (None: delay 0).
    Pending inputs (K = input_delay > 0) are zero: human replays carry no input delay. The last 120 numeric dims
    are the game knowledge (model_v12.knowledge_block), the object dims [18, 34) model_v12.object_token_ext."""
    import torch
    g_me = np.asarray(g_me, dtype=np.int64)
    sides = np.asarray(sides, dtype=np.int64)
    N = len(g_me)
    if g_opp is None:
        g_opp, ready = g_me, np.ones(N, dtype=np.bool_)
    else:
        g_opp = np.asarray(g_opp, dtype=np.int64)
        ready = np.ones(N, dtype=np.bool_) if ready is None else np.asarray(ready, dtype=np.bool_)
    (num, act, cards, weather, obj, obj_b, state_w), obj_idx = extract_v8_batch(
        cache, g_me, g_opp, ready, sides, tracker, v9=True, skill=skill, return_obj_idx=True,
    )
    opp_known = num[:, 0].numpy()
    orow = obj_b.numpy().astype(np.int64)
    if ext is not None:
        player, ok, oext, pframe, raw = ext.lookup_delayed(g_me, g_opp, ready, sides, obj_idx, orow, return_raw=True)
    else:
        player = np.zeros((N, 2, EXT_PLAYER_DIM), dtype=np.float32)
        ok = np.zeros(N, dtype=np.bool_)
        oext = np.zeros((len(obj_idx), OBJ_TOKEN_EXT_DIM), dtype=np.float32)
        pframe = np.zeros((N, 2), dtype=np.int64)
        raw = np.zeros((len(obj_idx), len(OBJ_RAW_COLS)), dtype=np.int64)
    # rev 3 token dims: true box geometry (`object_token_geo`, objects as the view shows them: own ones of g_me,
    # enemy ones of g_opp - obj_idx are those objects) and the trigger-kind one-hot
    oi = np.asarray(obj_idx, dtype=np.int64)
    s_o = sides[orow]
    own = np.asarray(cache.obj_u8[oi, 0]).astype(np.int64) == s_o
    oxyv = np.asarray(cache.obj_f32[oi, :4], dtype=np.float64)
    coll = np.asarray(cache.obj_u8[oi, 3]).astype(np.int64)
    me4 = np.asarray(cache.p_f32[g_me[orow], s_o, :4], dtype=np.float64)
    ego = np.where(np.asarray(cache.p_i8[g_me[orow], s_o, 0]) >= 0, 1.0, -1.0)
    geo = object_token_geo(raw, oxyv, own, coll, me4, ego) if len(oi) else np.zeros((0, OBJ_GEO_DIM), np.float32)
    kind = object_kind_onehot(oext) if len(oi) else np.zeros((0, OBJ_KIND_DIM), np.float32)
    rows = np.arange(N)
    me_p = player[rows, sides]
    op_p = player[rows, 1 - sides] * opp_known[:, None]
    ext_block = np.concatenate(((~ok).astype(np.float32)[:, None], me_p, op_p), 1)
    extra = [np.asarray(habit12, dtype=np.float32), ext_block]
    if input_delay:
        extra.append(np.zeros((N, 15 * int(input_delay)), dtype=np.float32))
    extra.append(knowledge_block_from_cache(cache, g_me, sides, opp_known > 0, ok, pframe, knowledge_version,
                                            g_opp=g_opp))
    num = torch.cat((num, torch.from_numpy(np.concatenate(extra, 1))), 1)
    full = np.concatenate((obj.numpy(), oext, geo, kind), 1)
    tail = numeric_tail(num.numpy(), np.asarray(weather).reshape(N, 2), full, orow, N)
    num = torch.cat((num, torch.from_numpy(tail)), 1)
    chars = np.stack((np.asarray(cache.p_i8[g_me, sides, 1]).astype(np.int64),
                      np.where(opp_known > 0, np.asarray(cache.p_i8[g_opp, 1 - sides, 1]).astype(np.int64), 0)), 1)
    act = torch.cat((act, torch.from_numpy(chars)), 1)
    obj = torch.from_numpy(full)
    return num, act, cards, weather, obj, obj_b, state_w


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", default="data/cache/shards_v3_raw")
    p.add_argument("--ext-dir", default="data/ext_corpus_v1")
    p.add_argument("--out-dir", default="data/cache/ext_v12")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    a = p.parse_args(argv)
    rep = build_ext_sidecar(a.cache_dir, a.ext_dir, a.out_dir, workers=a.workers, limit=a.limit)
    bad = {k: v for k, v in rep.items() if not isinstance(v, dict)}
    print(json.dumps(dict(built=len(rep) - len(bad), skipped=bad)), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
