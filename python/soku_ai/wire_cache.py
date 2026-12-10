"""Lossless raw Wire-v3 structured cache, deterministic match splitting, and vectorized batch gathering.

Stores every Wire-v3 Frame/Fighter/Object field in contiguous uncompressed .npy arrays so
467 shards (~5.46M frames, ~60M objects, ~2.8 GB) load via mmap/RAM in <1s with ZERO
per-epoch .npz re-decompression and ZERO feature-version lock-in.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path, PureWindowsPath
import time
from typing import Sequence

import numpy as np

from . import protocol as wire
from .replay_ingest import load, metadata

CACHE_SCHEMA_VERSION = 1
DEFAULT_CACHE_DIR = Path("data/cache/shards_v3_raw")

# Column maps for raw Wire-v3 arrays (lossless 1-to-1 with protocol.py).
FRAME_META_COLS = (
    "weather", "displayed_weather", "weather_counter",
    "scene_id", "sub_mode", "match_state",
    "current_round", "p1_wins", "p2_wins",
)
P_F32_COLS = ("x", "y", "vx", "vy")
P_U16_COLS = (
    "action", "sequence", "pose", "sub",
    "spirit", "untech", "limit", "air",
    "hits", "damage", "max_spirit", "spirit_regen_delay",
    "time_with_broken_orb",
)
P_I16_COLS = ("hp", "flight", "graze_timer")
P_I8_COLS = ("face", "character", "kx", "ky", "buttons", "graze_frame", "ground_dash_count")
OBJ_F32_COLS = ("x", "y", "vx", "vy", "w", "h")
OBJ_U8_COLS = ("owner", "alive", "graze", "collision")


# Frozen at the original 467-match dataset: the rank split (first 47 by hash) cut between hash fractions
# 0.09489 and 0.09681. Using 0.0958 reproduces it exactly and keeps it stable as replays are added.
_STABLE_VAL_CUTOFFS = {(42, 0.1): 0.0958}


def _hash_frac(match_id: str, seed: int) -> float:
    return int.from_bytes(hashlib.sha256(f"{seed}:{match_id}".encode("utf-8")).digest()[:8], "big") / 2.0 ** 64


def _sort_match_ids(match_ids: Sequence[str], seed: int) -> list[str]:
    return sorted(
        set(str(k) for k in match_ids),
        key=lambda k: hashlib.sha256(f"{seed}:{k}".encode("utf-8")).digest(),
    )


def _scan_shard_meta(shards_dir: Path, cache_dir: Path | None = None) -> list[dict]:
    """Return per-shard metadata dicts using cache manifest if matching, else .npz headers."""
    shards_dir = Path(shards_dir)
    if cache_dir is not None:
        mpath = Path(cache_dir) / "manifest.json"
        if mpath.is_file():
            man = json.loads(mpath.read_text(encoding="utf-8"))
            if man.get("schema_version") == CACHE_SCHEMA_VERSION and man.get("shards"):
                return man["shards"]
    # Also auto-check default cache if scanning data/shards_v3
    if shards_dir.is_dir():
        auto_m = shards_dir.parent / "cache" / f"{shards_dir.name}_raw" / "manifest.json"
        if auto_m.is_file():
            man = json.loads(auto_m.read_text(encoding="utf-8"))
            files = sorted(shards_dir.glob("*.npz"))
            if (man.get("schema_version") == CACHE_SCHEMA_VERSION
                    and len(man.get("shards", [])) == len(files)):
                return man["shards"]
        files = sorted(shards_dir.glob("*.npz"))
    else:
        files = [shards_dir]
    rows = []
    for f in files:
        m = metadata(f)
        if int(m["wire_version"]) != wire.VERSION:
            raise ValueError(f"{f}: wire v{m['wire_version']}, expected v{wire.VERSION}")
        rows.append({
            "path": str(f),
            "stem": f.stem,
            "match_id": str(m["match_id"]),
            "p1_char": int(m["p1_char"]),
            "p2_char": int(m["p2_char"]),
            "p1_elo": float(m["p1_elo"]),
            "p2_elo": float(m["p2_elo"]),
            "wire_version": int(m["wire_version"]),
            "winner": str(m.get("winner", "unknown")),
            "source_rep": str(m.get("source_rep", "")),
        })
    return rows


def split_shard_ids(
    shards_dir: str | Path,
    val_fraction: float = 0.10,
    seed: int = 42,
    *,
    character: int = -1,
    cache_dir: str | Path | None = None,
) -> tuple[list[str], list[str]]:
    """Deterministic match-disjoint (train_ids, val_ids) split shared by train_bc & build_probes.

    Ordering uses sha256(f"{seed}:{match_id}") with val_ids = ordered[:v], train_ids = ordered[v:].
    Guarantees set(train_ids).isdisjoint(val_ids) and identical split whether read from .npz or cache.
    """
    if not 0.0 <= float(val_fraction) < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    entries = _scan_shard_meta(Path(shards_dir), Path(cache_dir) if cache_dir else None)
    if character != -1:
        entries = [e for e in entries if character in (int(e["p1_char"]), int(e["p2_char"]))]
    ids = _sort_match_ids([str(e["match_id"]) for e in entries], int(seed))
    if not ids:
        raise ValueError("no matching shards found")
    if len(ids) == 1 or val_fraction == 0.0:
        return list(ids), []
    # Stable hash-threshold split: a match is val iff its hash fraction < cutoff, so adding replays never
    # moves an existing match across the split (no probe / checkpoint leakage after a dataset expansion).
    cutoff = _STABLE_VAL_CUTOFFS.get((int(seed), round(float(val_fraction), 6)), float(val_fraction))
    val = [k for k in ids if _hash_frac(k, int(seed)) < cutoff]
    if not val:  # tiny synthetic sets: keep at least one held-out match
        val = ids[:1]
    if len(val) >= len(ids):
        val = val[: len(ids) - 1]
    val_set = set(val)
    return [k for k in ids if k not in val_set], val


def _parse_single_shard(path_str: str) -> tuple[dict, dict[str, np.ndarray]]:
    """Worker-process function: decode one .npz shard into exact lossless numpy arrays."""
    p = Path(path_str)
    m = metadata(p)
    if int(m["wire_version"]) != wire.VERSION:
        raise ValueError(f"{p}: wire v{m['wire_version']}, expected v{wire.VERSION}")
    frames, elo, side = load(p)
    T = len(frames)
    O = sum(len(fr.objects) for fr in frames)

    frame_seq = np.empty(T, dtype=np.int32)
    frame_meta = np.empty((T, 9), dtype=np.int32)
    p_f32 = np.empty((T, 2, 4), dtype=np.float32)
    p_u16 = np.empty((T, 2, 13), dtype=np.uint16)
    p_cards = np.empty((T, 2, 5), dtype=np.uint16)
    p_i16 = np.empty((T, 2, 3), dtype=np.int16)
    p_i8 = np.empty((T, 2, 7), dtype=np.int8)
    obj_offsets = np.empty(T + 1, dtype=np.int64)
    obj_f32 = np.empty((O, 6), dtype=np.float32)
    obj_u8 = np.empty((O, 4), dtype=np.uint8)
    obj_i16 = np.empty(O, dtype=np.int16)

    obj_offsets[0] = 0
    ocur = 0
    for t, fr in enumerate(frames):
        frame_seq[t] = fr.seq
        frame_meta[t] = (
            fr.weather, fr.displayed_weather, fr.weather_counter,
            fr.scene_id, fr.sub_mode, fr.match_state,
            fr.current_round, fr.p1_wins, fr.p2_wins,
        )
        for s in (0, 1):
            pl = fr.players[s]
            p_f32[t, s] = (pl.x, pl.y, pl.vx, pl.vy)
            p_u16[t, s] = (
                pl.action, pl.sequence, pl.pose, pl.sub,
                pl.spirit, pl.untech, pl.limit, pl.air,
                pl.hits, pl.damage, pl.max_spirit, pl.spirit_regen_delay,
                pl.time_with_broken_orb,
            )
            p_cards[t, s] = pl.cards
            p_i16[t, s] = (pl.hp, pl.flight, pl.graze_timer)
            p_i8[t, s] = (
                pl.face, pl.character, pl.kx, pl.ky,
                pl.buttons, pl.graze_frame, pl.ground_dash_count,
            )
        for o in fr.objects:
            obj_f32[ocur] = (o.x, o.y, o.vx, o.vy, o.w, o.h)
            obj_u8[ocur] = (o.owner, o.alive, o.graze, o.collision)
            obj_i16[ocur] = o.graze_count
            ocur += 1
        obj_offsets[t + 1] = ocur

    meta = {
        "path": str(p),
        "stem": p.stem,
        "match_id": str(m["match_id"]),
        "p1_char": int(m["p1_char"]),
        "p2_char": int(m["p2_char"]),
        "p1_elo": float(m["p1_elo"]),
        "p2_elo": float(m["p2_elo"]),
        "wire_version": int(m["wire_version"]),
        "winner": str(m.get("winner", "unknown")),
        "source_rep": str(m.get("source_rep", "")),
        "elo": int(elo),
        "side": int(side),
        "num_frames": T,
        "num_objects": O,
    }
    arrs = {
        "frame_seq": frame_seq,
        "frame_meta": frame_meta,
        "p_f32": p_f32,
        "p_u16": p_u16,
        "p_cards": p_cards,
        "p_i16": p_i16,
        "p_i8": p_i8,
        "obj_offsets": obj_offsets,
        "obj_f32": obj_f32,
        "obj_u8": obj_u8,
        "obj_i16": obj_i16,
    }
    return meta, arrs


def build_raw_cache(
    shards_dir: str | Path,
    out_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    workers: int = 16,
    limit: int | None = None,
) -> dict:
    """Build contiguous uncompressed raw Wire-v3 .npy cache from all .npz shards."""
    t0 = time.perf_counter()
    shards_dir = Path(shards_dir)
    out_dir = Path(out_dir)
    files = sorted(shards_dir.glob("*.npz")) if shards_dir.is_dir() else [shards_dir]
    if limit is not None:
        files = files[:limit]
    if not files:
        raise ValueError(f"no .npz shards found in {shards_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(int(workers), len(files)))
    if n_workers == 1 or len(files) <= 2:
        parsed = [_parse_single_shard(str(f)) for f in files]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parsed = list(ex.map(_parse_single_shard, [str(f) for f in files]))

    total_T = sum(m["num_frames"] for m, _ in parsed)
    total_O = sum(m["num_objects"] for m, _ in parsed)

    frame_seq = np.empty(total_T, dtype=np.int32)
    frame_meta = np.empty((total_T, 9), dtype=np.int32)
    p_f32 = np.empty((total_T, 2, 4), dtype=np.float32)
    p_u16 = np.empty((total_T, 2, 13), dtype=np.uint16)
    p_cards = np.empty((total_T, 2, 5), dtype=np.uint16)
    p_i16 = np.empty((total_T, 2, 3), dtype=np.int16)
    p_i8 = np.empty((total_T, 2, 7), dtype=np.int8)
    obj_offsets = np.empty(total_T + 1, dtype=np.int64)
    obj_f32 = np.empty((total_O, 6), dtype=np.float32)
    obj_u8 = np.empty((total_O, 4), dtype=np.uint8)
    obj_i16 = np.empty(total_O, dtype=np.int16)

    obj_offsets[0] = 0
    f_cur = 0
    o_cur = 0
    shard_entries = []
    for idx, (m, a) in enumerate(parsed):
        T = m["num_frames"]
        O = m["num_objects"]
        frame_seq[f_cur:f_cur + T] = a["frame_seq"]
        frame_meta[f_cur:f_cur + T] = a["frame_meta"]
        p_f32[f_cur:f_cur + T] = a["p_f32"]
        p_u16[f_cur:f_cur + T] = a["p_u16"]
        p_cards[f_cur:f_cur + T] = a["p_cards"]
        p_i16[f_cur:f_cur + T] = a["p_i16"]
        p_i8[f_cur:f_cur + T] = a["p_i8"]
        obj_offsets[f_cur + 1:f_cur + T + 1] = a["obj_offsets"][1:] + o_cur
        if O:
            obj_f32[o_cur:o_cur + O] = a["obj_f32"]
            obj_u8[o_cur:o_cur + O] = a["obj_u8"]
            obj_i16[o_cur:o_cur + O] = a["obj_i16"]
        entry = {
            **m,
            "idx": idx,
            "frame_start": f_cur,
            "frame_end": f_cur + T,
            "obj_start": o_cur,
            "obj_end": o_cur + O,
        }
        shard_entries.append(entry)
        f_cur += T
        o_cur += O

    arrays = {
        "frame_seq": frame_seq,
        "frame_meta": frame_meta,
        "p_f32": p_f32,
        "p_u16": p_u16,
        "p_cards": p_cards,
        "p_i16": p_i16,
        "p_i8": p_i8,
        "obj_offsets": obj_offsets,
        "obj_f32": obj_f32,
        "obj_u8": obj_u8,
        "obj_i16": obj_i16,
    }
    total_bytes = 0
    for name, arr in arrays.items():
        tmp = out_dir / f"{name}.npy.tmp"
        dst = out_dir / f"{name}.npy"
        with tmp.open("wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        tmp.replace(dst)
        total_bytes += dst.stat().st_size

    manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "wire_version": wire.VERSION,
        "source_dir": str(shards_dir.resolve()),
        "num_shards": len(shard_entries),
        "total_frames": int(total_T),
        "total_objects": int(total_O),
        "total_bytes": int(total_bytes),
        "build_seconds": round(time.perf_counter() - t0, 2),
        "shards": shard_entries,
    }
    m_tmp = out_dir / "manifest.json.tmp"
    m_dst = out_dir / "manifest.json"
    m_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    m_tmp.replace(m_dst)
    return manifest


class RawWireCache:
    """In-RAM or mmap handle to the lossless raw Wire-v3 structured cache."""

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR, *, mmap: bool = True):
        self.root = Path(cache_dir)
        mpath = self.root / "manifest.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"raw wire cache not found: {mpath}")
        self.manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
            raise ValueError(f"incompatible cache schema: {self.manifest.get('schema_version')}")
        if self.manifest.get("wire_version") != wire.VERSION:
            raise ValueError(f"incompatible wire version: {self.manifest.get('wire_version')}")
        self.shards: list[dict] = self.manifest["shards"]
        self.by_match_id: dict[str, list[dict]] = {}
        self.by_path: dict[str, dict] = {}
        for s in self.shards:
            self.by_match_id.setdefault(str(s["match_id"]), []).append(s)
            self.by_path[str(Path(s["path"]).resolve())] = s
            self.by_path[s["stem"]] = s

        mode = "r" if mmap else None
        self.frame_seq = np.load(self.root / "frame_seq.npy", mmap_mode=mode)
        self.frame_meta = np.load(self.root / "frame_meta.npy", mmap_mode=mode)
        self.p_f32 = np.load(self.root / "p_f32.npy", mmap_mode=mode)
        self.p_u16 = np.load(self.root / "p_u16.npy", mmap_mode=mode)
        self.p_cards = np.load(self.root / "p_cards.npy", mmap_mode=mode)
        self.p_i16 = np.load(self.root / "p_i16.npy", mmap_mode=mode)
        self.p_i8 = np.load(self.root / "p_i8.npy", mmap_mode=mode)
        self.obj_offsets = np.load(self.root / "obj_offsets.npy", mmap_mode=mode)
        self.obj_f32 = np.load(self.root / "obj_f32.npy", mmap_mode=mode)
        self.obj_u8 = np.load(self.root / "obj_u8.npy", mmap_mode=mode)
        self.obj_i16 = np.load(self.root / "obj_i16.npy", mmap_mode=mode)

    @property
    def total_frames(self) -> int:
        return int(self.frame_seq.shape[0])

    @property
    def total_objects(self) -> int:
        return int(self.obj_f32.shape[0])

    def shard_for(self, key: str | Path | int) -> dict:
        if isinstance(key, int):
            return self.shards[key]
        p = Path(key)
        res = self.by_path.get(str(p.resolve())) if p.exists() else None
        if res is not None:
            return res
        res = self.by_path.get(p.stem)
        if res is not None:
            return res
        # A cache built on Windows records Windows paths; on Linux (WSL) their stem needs Windows parsing.
        res = self.by_path.get(PureWindowsPath(str(key)).stem)
        if res is not None:
            return res
        raise KeyError(f"shard not in raw wire cache: {key}")

    def reconstruct_frame(self, g_idx: int) -> wire.Frame:
        """Reconstruct one exact protocol.Frame from global frame index g_idx."""
        seq = int(self.frame_seq[g_idx])
        w_id, dw, wc, sc, sm, ms, rnd, p1w, p2w = (int(v) for v in self.frame_meta[g_idx])
        players = []
        for s in (0, 1):
            x, y, vx, vy = (float(v) for v in self.p_f32[g_idx, s])
            (act, fseq, pose, sub, sp, unt, lim, air,
             hits, dmg, msp, sreg, brob) = (int(v) for v in self.p_u16[g_idx, s])
            cards = tuple(int(v) for v in self.p_cards[g_idx, s])
            hp, flt, gt = (int(v) for v in self.p_i16[g_idx, s])
            face, ch, kx, ky, btns, gf, gdc = (int(v) for v in self.p_i8[g_idx, s])
            players.append(wire.Fighter(
                x=x, y=y, vx=vx, vy=vy,
                face=face, character=ch, action=act, sequence=fseq, pose=pose, sub=sub,
                hp=hp, spirit=sp, untech=unt, limit=lim, air=air, flight=flt,
                cards=cards, hits=hits, damage=dmg, kx=kx, ky=ky, buttons=btns,
                graze_timer=gt, graze_frame=gf, max_spirit=msp,
                spirit_regen_delay=sreg, time_with_broken_orb=brob, ground_dash_count=gdc,
            ))
        os0 = int(self.obj_offsets[g_idx])
        os1 = int(self.obj_offsets[g_idx + 1])
        objs = []
        for k in range(os0, os1):
            ox, oy, ovx, ovy, ow, oh = (float(v) for v in self.obj_f32[k])
            own, alive, grz, col = (int(v) for v in self.obj_u8[k])
            objs.append(wire.Object(
                x=ox, y=oy, vx=ovx, vy=ovy, w=ow, h=oh,
                owner=own, alive=alive, graze=grz, collision=col,
                graze_count=int(self.obj_i16[k]),
            ))
        return wire.Frame(
            seq=seq, weather=w_id, players=tuple(players), objects=tuple(objs),
            displayed_weather=dw, weather_counter=wc, scene_id=sc, sub_mode=sm,
            match_state=ms, current_round=rnd, p1_wins=p1w, p2_wins=p2w,
        )

    def reconstruct_shard(self, key: str | Path | int, start: int = 0, end: int | None = None) -> list[wire.Frame]:
        entry = self.shard_for(key)
        f0 = entry["frame_start"]
        n = entry["num_frames"]
        lo = max(0, int(start))
        hi = n if end is None else min(n, int(end))
        return [self.reconstruct_frame(f0 + t) for t in range(lo, hi)]


def load_raw_cache(cache_dir: str | Path = DEFAULT_CACHE_DIR, *, mmap: bool = True) -> RawWireCache:
    return RawWireCache(cache_dir, mmap=mmap)


def compute_delay_lags(length: int, delay: int, delay_min: int | None, seed) -> np.ndarray:
    """Exact bit-identical Delay(delay, side, delay_min, seed) lag trace for a contiguous segment."""
    import random
    lags = np.empty(length, dtype=np.int32)
    if delay_min in (None, delay):
        lags.fill(int(delay))
        return lags
    rng = random.Random(seed)
    lag = target = rng.randint(delay_min, delay)
    remaining = rng.randint(15, 30)
    for i in range(length):
        if not remaining:
            target = rng.randint(delay_min, delay)
            remaining = rng.randint(15, 30)
        remaining -= 1
        lag += (target > lag) - (target < lag)
        lags[i] = lag
    return lags


def gather_csr_indices(starts: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized CSR gather: return (row_ids[E], flat_obj_indices[E]) for N rows."""
    N = len(starts)
    total = int(lengths.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    rows = np.repeat(np.arange(N, dtype=np.int64), lengths)
    cum = np.cumsum(lengths, dtype=np.int64) - lengths
    flat = np.repeat(starts.astype(np.int64) - cum, lengths) + np.arange(total, dtype=np.int64)
    return rows, flat


# --- Precomputed card lookup tables for vectorized v8 feature extraction ---

def _build_card_luts() -> tuple[np.ndarray, np.ndarray]:
    from .cards import card_cost, char_scoped_card_id
    cost_lut = np.zeros((20, 256), dtype=np.uint8)
    id_lut = np.zeros((20, 256), dtype=np.int32)
    for ch in range(20):
        for cid in range(256):
            cost_lut[ch, cid] = card_cost(ch, cid)
            id_lut[ch, cid] = char_scoped_card_id(ch, cid)
    return cost_lut, id_lut


_CARD_COST_LUT: np.ndarray | None = None
_CHAR_CARD_ID_LUT: np.ndarray | None = None


def _get_card_luts() -> tuple[np.ndarray, np.ndarray]:
    global _CARD_COST_LUT, _CHAR_CARD_ID_LUT
    if _CARD_COST_LUT is None:
        _CARD_COST_LUT, _CHAR_CARD_ID_LUT = _build_card_luts()
    return _CARD_COST_LUT, _CHAR_CARD_ID_LUT


def _vec_hand_card_features(chars: np.ndarray, cards_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact match to `cards.hand_card_features` + `char_scoped_card_id` + `hand_frac`.
    `chars`: [N] int, `cards_u16`: [N, 5] uint16.
    Returns `(hand_frac[N], feats[N, 9] float32, scoped_ids[N, 5] int64)`.
    """
    cost_lut, id_lut = _get_card_luts()
    N = chars.shape[0]
    ch = np.clip(chars.astype(np.int32), 0, 19)
    in_lut = (cards_u16 < 256)
    cid_clip = np.where(in_lut, cards_u16, 0).astype(np.int32)
    valid = (cards_u16 < 65535)
    hand_count = valid.sum(axis=1).astype(np.int32)
    hand_frac = hand_count.astype(np.float32) / 5.0

    # Card costs: 0 if invalid, 1 if <200, LUT if 200..255, 5 if 256..65534
    costs = np.where(
        ~valid, 0,
        np.where(in_lut, cost_lut[ch[:, None], cid_clip], 5),
    ).astype(np.int32)
    # Scoped embedding IDs: 0 if invalid or >=256 or char outside 0..19
    valid_char = (chars >= 0) & (chars < 20)
    scoped = np.where(
        valid & in_lut & ((cards_u16 < 100) | valid_char[:, None]),
        id_lut[ch[:, None], cid_clip],
        0,
    ).astype(np.int64)

    c0 = cards_u16[:, 0]
    c0_valid = valid[:, 0]
    c0_is_sys = (c0 < 100)
    c0_is_sk = (c0 >= 100) & (c0 < 200)
    c0_is_sp = (c0 >= 200) & c0_valid
    c0_cost = costs[:, 0]
    c0_cost_norm = np.where(c0_valid, c0_cost.astype(np.float32) / 5.0, 0.0)
    c0_can_cast = (c0_valid & (hand_count >= c0_cost)).astype(np.float32)

    is_spell = (cards_u16 >= 200) & valid
    spell_castable = is_spell & (hand_count[:, None] >= costs)
    any_spell_castable = spell_castable.any(axis=1).astype(np.float32)
    any_sys = ((cards_u16 < 100) & valid).any(axis=1).astype(np.float32)
    spell_costs_masked = np.where(is_spell, costs, 99)
    min_sp = spell_costs_masked.min(axis=1)
    min_spell_cost_norm = np.where(min_sp < 99, min_sp.astype(np.float32) / 5.0, 0.0)

    feats = np.empty((N, 9), dtype=np.float32)
    feats[:, 0] = c0_valid.astype(np.float32)
    feats[:, 1] = c0_is_sys.astype(np.float32)
    feats[:, 2] = c0_is_sk.astype(np.float32)
    feats[:, 3] = c0_is_sp.astype(np.float32)
    feats[:, 4] = c0_cost_norm
    feats[:, 5] = c0_can_cast
    feats[:, 6] = any_spell_castable
    feats[:, 7] = any_sys
    feats[:, 8] = min_spell_cost_norm
    return hand_frac, feats, scoped


def _vec_run_age(active: np.ndarray, reset: np.ndarray) -> np.ndarray:
    """For 1D bool arrays `active` and `reset` (True on index where age resets to 1 if active),
    return exact 1-based consecutive run length (0 wherever ~active).
    """
    T = len(active)
    if T == 0:
        return np.empty(0, dtype=np.int32)
    idx = np.arange(T, dtype=np.int32)
    start_mark = np.where(reset | (~active), idx, -1)
    last_reset = np.maximum.accumulate(start_mark)
    # If reset[i] is True and active[i] is True -> age = 1 (i - i + 1 = 1).
    # If ~active[k] at k < i and active[k+1..i] with no reset -> last_reset[i] = k -> age = i - k.
    # To unify both cases: mark `reset & active` with `idx - 1` and `~active` with `idx`!
    base = np.where(~active, idx, np.where(reset, idx - 1, -1))
    last_base = np.maximum.accumulate(base)
    return np.where(active, idx - last_base, 0).astype(np.int32)


def _vec_action_predicates(a: np.ndarray, v9: bool = False) -> dict[str, np.ndarray]:
    """Vectorized exact 13 mutually-exclusive SokuLib Action.hpp predicates + combo/exit helpers.
    v9 narrows hitstun to 50..96 and knockdown to 97..99 (matches model.is_hitstun_v9 / is_knockdown_v9)."""
    if v9:
        hitstun = (a >= 50) & (a < 97)
        kd = (a >= 97) & (a <= 99)
    else:
        hitstun = ((a >= 50) & (a < 97)) | (a == 100)
        kd = (a >= 97) & (a <= 105) & (a != 100)
    tech = (a == 180) | (a == 181) | ((a >= 197) & (a <= 199))
    crushed = (a == 143) | (a == 145)
    rblock = (a >= 150) & (a <= 158)
    wblock = (a >= 159) & (a <= 166)
    block = rblock | wblock
    be = (a >= 220) & (a <= 226)
    hardland = (a == 204) | (a == 215)
    dash_fly = (a >= 200) & (a <= 214) & (a != 204)
    melee = (a >= 300) & (a < 400)
    bullet = (a >= 400) & (a < 500)
    skill = (a >= 500) & (a < 600)
    spell = (a >= 600) & (a < 700)
    can_act = (a < 50) | dash_fly
    rec_exit = ((a >= 50) & (a <= 99)) | (a == 100) | crushed | tech
    grabbed = (a >= 100) & (a <= 107)
    air_tech = (a == 180) | (a == 181)
    ground_tech = (a >= 197) & (a <= 199)
    return dict(
        hitstun=hitstun, kd=kd, tech=tech, crushed=crushed, rblock=rblock, wblock=wblock,
        block=block, be=be, hardland=hardland, dash_fly=dash_fly, melee=melee,
        bullet=bullet, skill=skill, spell=spell, can_act=can_act, rec_exit=rec_exit,
        grabbed=grabbed, air_tech=air_tech, ground_tech=ground_tech, air_guard=(a == 158),
        invuln=((a >= 97) & (a <= 99)) | grabbed | ground_tech,
    )


def playable_segments_from_cache(cache: RawWireCache, f_start: int, f_end: int) -> list[tuple[int, int]]:
    """Vectorized exact match to `train_bc._playable_segments` over raw cache slice [f_start, f_end).
    Returns local offsets [(seg_s, seg_e), ...] relative to f_start (covering transitions t -> t+1).
    """
    T = f_end - f_start
    if T <= 1:
        return []
    seq = cache.frame_seq[f_start:f_end]
    meta = cache.frame_meta[f_start:f_end]
    hp = cache.p_i16[f_start:f_end, :, 0]
    sc = meta[:, 3]
    ms = meta[:, 5]
    active_f = ((sc == 0) & (ms == 0)) | (ms == 1) | (ms == 2)
    ok = (
        (seq[1:] == seq[:-1] + 1)
        & (meta[:-1, 6] == meta[1:, 6])
        & (meta[:-1, 7] == meta[1:, 7])
        & (meta[:-1, 8] == meta[1:, 8])
        & (hp[:-1, 0] > 0)
        & (hp[:-1, 1] > 0)
        & active_f[:-1]
        & active_f[1:]
    )
    if not ok.any():
        return []
    padded = np.empty(len(ok) + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = ok
    padded[-1] = False
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _derived_memo(cache) -> dict:
    """Per-cache memo for deterministic per-shard derivations (labels, aggression) reused every epoch."""
    memo = getattr(cache, "_derived_memo", None)
    if memo is None:
        memo = {}
        try:
            cache._derived_memo = memo
        except AttributeError:  # exotic cache objects without __dict__: no memo
            pass
    return memo


def skill_state_from_cache(cache: RawWireCache, f_start: int, f_end: int, side: int) -> np.ndarray:
    """uint8 [T, 5]: skill variant equipped in each slot after frame t of the match (shard) for `side`.
    Vectorized equivalent of `model.FrameTracker` skill tracking over the true (undelayed) action
    stream; index it with the delayed source frame for the opponent. Memoized per cache."""
    memo = _derived_memo(cache)
    key = ("skill", int(f_start), int(f_end), int(side))
    hit = memo.get(key)
    if hit is not None:
        return hit
    from .skill_table import SKILL_SLOT_MOTION
    act = np.asarray(cache.p_u16[f_start:f_end, side, 0]).astype(np.int32)
    T = len(act)
    rel = act - 500
    slot = rel // 20
    var = (rel % 20) // 5
    valid = (act >= 500) & (act < 600) & (slot < 5) & (var <= 2)

    # Skill card leaving the front of the hand between two consecutive frames of one round
    # (model.used_front_card / skill_card_slot_variant): equips even when no skill action follows.
    cards = np.asarray(cache.p_cards[f_start:f_end, side]).astype(np.int32)
    cnt = (cards != 65535).sum(1)
    seq = np.asarray(cache.frame_seq[f_start:f_end])
    meta = np.asarray(cache.frame_meta[f_start:f_end])
    c_slot = np.full(T, -1, dtype=np.int32)
    c_var = np.zeros(T, dtype=np.int32)
    if T > 1:
        wins = meta[:, 7] + meta[:, 8]
        front = cards[:-1, 0]
        n_slots = len(SKILL_SLOT_MOTION.get(int(cache.p_i8[f_start, side, 1]), ())) or 4
        v_c, s_c = np.divmod(front - 100, n_slots)
        use = (
            (seq[1:] == seq[:-1] + 1) & (wins[1:] == wins[:-1]) & (meta[1:, 6] == meta[:-1, 6])
            & (cnt[1:] == cnt[:-1] - 1) & (cards[1:, :4] == cards[:-1, 1:]).all(1)
            & (front >= 100) & (front < 200) & (v_c <= 2)
        )
        c_slot[1:] = np.where(use, s_c, -1)
        c_var[1:] = v_c

    out = np.zeros((T, 5), dtype=np.uint8)
    idx = np.arange(T, dtype=np.int64)
    for j in range(5):
        ev = np.where(c_slot == j, c_var, -1)
        ev = np.where(valid & (slot == j), var, ev)          # a skill action has the final say
        last = np.maximum.accumulate(np.where(ev >= 0, idx, -1))
        seen = last >= 0
        out[seen, j] = ev[last[seen]]
    memo[key] = out
    return out


# --- v11 opponent habit counters (vectorized twins of model.habit_step / model.habit_features) ----

_HABIT_SHIFTS = np.arange(15, dtype=np.uint16)


def habit_events(act, y, fight, prev_ok=None) -> np.ndarray:
    """uint16 [T]: bit k is set when frame t increments habit counter k (`model.HABIT_COUNTERS`
    order; every counter moves by at most one per frame, so the packing is lossless).
    Vectorized twin of `model.habit_step` over one observed stream of a fighter: `fight[t]` says
    frame t is an observed fight frame (match_state == 2 and the fighter visible) and `prev_ok[t]`
    that frame t-1 was observed at all (default: every frame but the first)."""
    from .model import HABIT_AB_WINDOW
    act = np.asarray(act).astype(np.int32)
    T = len(act)
    out = np.zeros(T, dtype=np.uint16)
    if T == 0:
        return out
    fight = np.asarray(fight, dtype=np.bool_)
    prev = np.empty(T, dtype=np.int32)
    prev[0] = -1
    prev[1:] = act[:-1]
    ok = np.zeros(T, dtype=np.bool_)
    ok[1:] = True if prev_ok is None else np.asarray(prev_ok, dtype=np.bool_)[1:]
    chg = fight & ok & (act != prev)                      # an onset of whatever `act` is
    in_block = (act >= 150) & (act <= 166)
    prev_down = (prev == 97) | (prev == 98)
    jump = chg & (act >= 6) & (act <= 8)
    ab_end = chg & (prev >= 150) & (prev <= 166) & ~in_block
    # Jump after blocking: the first jump onset at most HABIT_AB_WINDOW frames after the latest
    # ab_end (the same frame counts), with only observed fight frames in between.
    idx = np.arange(T, dtype=np.int64)
    last = np.maximum.accumulate(np.where(ab_end, idx, -1))
    at = np.maximum(last, 0)
    gaps = np.cumsum(~fight)
    n_jump = np.cumsum(jump)
    ab_jump = (
        jump & (last >= 0) & (idx - last <= HABIT_AB_WINDOW) & (gaps == gaps[at])
        & (n_jump - n_jump[at] + jump[at] == 1)
    )
    bits = (
        fight,                                             # T
        fight & (np.asarray(y) > 0),                       # air
        jump,
        chg & ((act == 202) | (act == 203)),               # airdash
        chg & (act == 200),                                # dash_f
        chg & (act == 201),                                # dash_b
        chg & (act >= 300) & (act < 400),                  # melee
        chg & (act >= 400) & (act < 500),                  # bullet
        chg & (act >= 500) & (act < 600),                  # skill
        chg & in_block & ~((prev >= 50) & (prev <= 107)),  # block (not straight out of a hit state)
        chg & (act >= 50) & (act <= 107),                  # hit
        chg & prev_down & ((act == 197) | (act == 198)),   # wake_roll
        chg & prev_down & (act == 199),                    # wake_stay
        ab_end,
        ab_jump,
    )
    for k, b in enumerate(bits):
        out |= b.astype(np.uint16) << np.uint16(k)
    return out


def habit_totals(events: np.ndarray) -> np.ndarray:
    """int32 [15]: habit counters after all of `events` (see `habit_events`)."""
    ev = np.asarray(events, dtype=np.uint16)
    return ((ev[:, None] >> _HABIT_SHIFTS) & 1).sum(axis=0, dtype=np.int32)


def habit_counts(events: np.ndarray, base=None) -> np.ndarray:
    """int32 [T, 15]: running habit counters after each frame of `events`, on top of `base`."""
    ev = np.asarray(events, dtype=np.uint16)
    out = np.cumsum((ev[:, None] >> _HABIT_SHIFTS) & 1, axis=0, dtype=np.int32)
    if base is not None:
        out += np.asarray(base, dtype=np.int32)
    return out


def habit_nominal_lag(delay: int, delay_min: int | None = None) -> int:
    """The single lag that stands in for a (possibly randomized) Delay when earlier rounds are
    summarized: the delay itself when it is fixed, else the middle of [delay_min, delay]."""
    return int(delay) if delay_min in (None, delay) else (int(delay) + int(delay_min) + 1) // 2


def habit_events_from_cache(cache: RawWireCache, f_start: int, f_end: int, side: int, lag: int = 0) -> np.ndarray:
    """uint16 [T]: per-frame habit events (`habit_events`) of fighter `side` over a whole match
    (shard), as a `model.FrameTracker` counts them when it is shown this fighter `lag` frames late:
    frame t of the fighter is a fight frame when match_state == 2 on frame t + lag, the frame it is
    displayed on (`Delay` lags the opponent, not the frame header). lag=0 is the true stream.
    Memoized per cache (2 bytes per frame)."""
    memo = _derived_memo(cache)
    key = ("habit", int(f_start), int(f_end), int(side), int(lag))
    hit = memo.get(key)
    if hit is not None:
        return hit
    known = np.asarray(cache.p_i8[f_start:f_end, side, 0]) != 0
    prev_ok = np.zeros(len(known), dtype=np.bool_)
    prev_ok[1:] = known[:-1]
    shown_in_fight = np.zeros(len(known), dtype=np.bool_)
    n = len(known) - int(lag)
    if n > 0:
        shown_in_fight[:n] = np.asarray(cache.frame_meta[f_start + int(lag):f_end, 5]) == 2
    out = habit_events(
        cache.p_u16[f_start:f_end, side, 0],
        cache.p_f32[f_start:f_end, side, 1],
        known & shown_in_fight,
        prev_ok,
    )
    memo[key] = out
    return out


def habit_state_from_cache(
    cache: RawWireCache, f_start: int, f_end: int, side: int, lag: int = 0, lo: int = 0, hi: int | None = None,
) -> np.ndarray:
    """int32 [hi - lo, 15]: habit counters of fighter `side` (`model.HABIT_COUNTERS`) after each of
    its frames lo..hi-1 of the match (shard) [f_start, f_end), accumulated since the start of the
    match. With lag=0 this is exactly `model.FrameTracker.habit` of the other side fed the true,
    undelayed frames; with a fixed `lag` it is that tracker behind `Delay(lag)`, read `lag` frames
    later. Training batches use `habit_segment_from_cache`, which follows the real lag trace."""
    ev = habit_events_from_cache(cache, f_start, f_end, side, lag)
    hi = len(ev) if hi is None else int(hi)
    return habit_counts(ev[lo:hi], habit_totals(ev[:lo]) if lo else None)


def habit_segment_from_cache(
    cache: RawWireCache, f_start: int, f_end: int, side: int, seg: dict, lag: int = 0,
) -> np.ndarray:
    """int32 [L, 15]: the OPPONENT's habit counters as `side`'s live `model.FrameTracker` holds
    them on each frame of a `prepare_v8_segment` segment of the match (shard) [f_start, f_end).

    Inside the segment this replays the tracker on the delayed view exactly, the way
    `prepare_v8_segment` does for the timing fields: the opponent is read at its lagged source
    frame `g_opp` and counted when the current frame's match_state is 2 and the delay is warmed up.

    What happened before the segment (earlier rounds; the head of the round for a clip that starts
    mid-round) comes from the whole match like the v10 skill state, counted as a tracker behind a
    fixed `lag` would have (`habit_events_from_cache`; pass `habit_nominal_lag(delay, delay_min)`).
    For a fixed delay that is exact. For a randomized delay it cannot be: the live Delay restarts on
    every round start with its own random lag trace. T still matches, but while the lag drifts the
    live view repeats or skips single opponent frames (`air` of an earlier round wanders by a few
    frames, a one-frame action can be missed), and the lag at the first and last fight frame of a
    round decides which onsets right at those two edges were shown while match_state was 2 (an
    onset counter is off by one now and then). Measured on 24 matches with delay 4 / delay_min 1:
    onset counters within 1, `air` within 15 frames, features within 0.081 (mean 0.001); the bound
    is asserted in tests/test_v11_habits.py."""
    opp = 1 - side
    g_me, g_opp = seg["g_me"], seg["g_opp"]
    known = np.asarray(seg["ready"]) & (cache.p_i8[g_opp, opp, 0] != 0)
    prev_ok = np.zeros(len(known), dtype=np.bool_)
    prev_ok[1:] = known[:-1]
    ev = habit_events(
        cache.p_u16[g_opp, opp, 0],
        cache.p_f32[g_opp, opp, 1],
        known & (cache.frame_meta[g_me, 5] == 2),
        prev_ok,
    )
    before = habit_events_from_cache(cache, f_start, f_end, opp, lag)[: int(g_me[0]) - int(f_start)]
    return habit_counts(ev, habit_totals(before))


def habit_features_np(counts) -> np.ndarray:
    """float32 [N, 13] v11 habit features from int [N, 15] counters; vectorized twin of
    `model.habit_features` (same float64 arithmetic, so equal to float32 rounding)."""
    from .model import (
        H_AB_END, H_AB_JUMP, H_AIR, H_AIRDASH, H_BLOCK, H_BULLET, H_DASH_B, H_DASH_F, H_HIT, H_JUMP,
        H_MELEE, H_SKILL, H_T, H_WAKE_ROLL, H_WAKE_STAY, HABIT_ABJ_PRIOR_N, HABIT_ABJ_SCALE,
        HABIT_AIR_PRIOR_FRAMES, HABIT_BLOCK_PRIOR_N, HABIT_DIM, HABIT_FEATURE_MAX, HABIT_PRIOR_MINUTES,
        HABIT_PRIORS, HABIT_RATE_SCALE, HABIT_WAKE_PRIOR_N,
    )
    c = np.asarray(counts, dtype=np.float64)
    m = c[:, H_T] / 3600.0
    k = HABIT_PRIOR_MINUTES
    p, s = HABIT_PRIORS, HABIT_RATE_SCALE

    def rate(i, name):
        return (c[:, i] + p[name] * k) / (m + k) / s[name]

    def share(a, b, prior, n):
        return (a + prior * n) / (a + b + n)

    out = np.empty((c.shape[0], HABIT_DIM), dtype=np.float64)
    out[:, 0] = np.minimum(m, 3.0) / 3.0
    out[:, 1] = rate(H_JUMP, "jump")
    out[:, 2] = rate(H_AIRDASH, "airdash")
    out[:, 3] = share(c[:, H_AIR], c[:, H_T] - c[:, H_AIR], p["air"], HABIT_AIR_PRIOR_FRAMES)
    out[:, 4] = rate(H_DASH_F, "dash_f")
    out[:, 5] = rate(H_DASH_B, "dash_b")
    out[:, 6] = rate(H_MELEE, "melee")
    out[:, 7] = rate(H_BULLET, "bullet")
    out[:, 8] = rate(H_SKILL, "skill")
    out[:, 9] = share(c[:, H_BLOCK], c[:, H_HIT], p["block"], HABIT_BLOCK_PRIOR_N)
    out[:, 10] = share(c[:, H_WAKE_ROLL], c[:, H_WAKE_STAY], p["wake"], HABIT_WAKE_PRIOR_N)
    out[:, 11] = np.minimum(c[:, H_WAKE_ROLL] + c[:, H_WAKE_STAY], 6.0) / 6.0
    out[:, 12] = (
        share(c[:, H_AB_JUMP], c[:, H_AB_END] - c[:, H_AB_JUMP], p["abj"], HABIT_ABJ_PRIOR_N) / HABIT_ABJ_SCALE
    )
    return np.clip(out, 0.0, HABIT_FEATURE_MAX).astype(np.float32)


def human_aggression_from_cache(cache: RawWireCache, f_start: int, f_end: int, side: int) -> float:
    """Vectorized exact match to `train_bc.human_aggression` over raw cache shard (memoized per cache)."""
    memo = _derived_memo(cache)
    key = ("aggr", int(f_start), int(f_end), int(side))
    if key in memo:
        return memo[key]
    val = _human_aggression_from_cache(cache, f_start, f_end, side)
    memo[key] = val
    return val


def _human_aggression_from_cache(cache: RawWireCache, f_start: int, f_end: int, side: int) -> float:
    T = f_end - f_start
    if T <= 1:
        return 0.8
    seq = cache.frame_seq[f_start:f_end]
    meta = cache.frame_meta[f_start:f_end]
    hp = cache.p_i16[f_start:f_end, :, 0]
    sc = meta[:, 3]
    ms = meta[:, 5]
    active_f = ((sc == 0) & (ms == 0)) | (ms == 1) | (ms == 2)
    ok = (
        (seq[1:] == seq[:-1] + 1)
        & (meta[:-1, 6] == meta[1:, 6])
        & (meta[:-1, 7] == meta[1:, 7])
        & (meta[:-1, 8] == meta[1:, 8])
        & (hp[:-1, 0] > 0)
        & (hp[:-1, 1] > 0)
        & active_f[:-1]
        & active_f[1:]
    )
    count = int(ok.sum())
    if count == 0:
        return 0.6 + 0.4 * (0.5 + 0.5)
    xs = cache.p_f32[f_start:f_end - 1, :, 0]
    close = int((ok & (np.abs(xs[:, 0] - xs[:, 1]) < 250.0)).sum())
    btns = cache.p_i8[f_start + 1:f_end, side, 4].astype(np.uint8)
    melee = int((ok & ((btns & 1) != 0)).sum())
    shots = int((ok & ((btns & 6) != 0)).sum())
    proximity = close / count
    melee_share = (melee + 1) / (melee + shots + 2)
    return 0.6 + 0.4 * (proximity + melee_share)


# Motion -> skill labelling windows (calibrated on 2148 replays): detected motions start the skill
# 1-5 frames after the last motion edge, but ~850 complete 236/214/623/22 motions per 1000 matches
# started it 6-11 frames later and were silently left as "direct" frames. Motion spans: p75 15, p90 29.
MACRO_MAX_SPAN = 20
MACRO_MAX_TRIGGER_GAP = 12


class IntentLabels(list):
    """Per-frame `(intent, trigger)` labels plus `macro_end[start] = i`: the frame where the native
    skill/dash action began for the macro labelled at `start`. Frames in (start, i) are the rest of the
    human's motion and trigger press, which the runtime macro already performs, so v8 hold chunking
    must not supervise them as direct decisions."""

    def __init__(self, *args):
        super().__init__(*args)
        self.macro_end = {}
        # pre_skip[ms] = t_label: frames in [ms, t_label) are the early part of the human's motion,
        # before the frame where the runtime macro has to start; they are not direct decisions either.
        self.pre_skip = {}


# Frames between a macro decision and its last beat (trigger press / second dash tap): the macro
# sends its three beats on the next three frames (env.Macro).
MACRO_LEAD = 3
_SKILL_PATTERNS = {1: ((2, 3, 5),), 2: ((5, 2, 3), (5, 3, 2, 3), (5, 0, 2, 3)), 3: ((2, 1, 4),), 4: ((2, 0, 2),),
                   8: ((4, 2, 1),)}   # 8 = 421, v12 only (label_intents_engine(with_421=True))
_DASH_PATTERNS = {6: (5, 0, 5), 7: (4, 0, 4)}
_DASH_ACTIONS = {6: (200, 202, 206), 7: (201, 203, 207)}


def label_intents_engine(act, kx, ky, face, btns, char, ok, with_421=False):
    """Engine-outcome macro labels for v8+ (lists of length T; `ok[t-1]`: transition t-1 -> t is playable).

    Skills: every skill action onset (action enters 500..599 or changes skill slot) IS the engine's
    verdict that a command was recognised. The command is read from the engine-verified table
    (`skill_table.SKILL_SLOT_MOTION`), never guessed from the stick path, so 623/236 and 421/214
    cannot be confused and slow or sloppy motions are no longer dropped. Skill-card uses (card button
    edge, no B/C press) and 421 skills (no macro) stay direct. The trigger is the B/C press nearest
    to the onset.
    Dashes: 66/44 still need the stick pattern (the same action can come from the dash button).
    Placement: the label sits MACRO_LEAD frames before the human's final beat, so the runtime macro
    lands its trigger on the same frame the human pressed it; the human's earlier motion frames go
    to `pre_skip`, the frames up to the action onset to `macro_end`.
    """
    from .env import DIR
    from .skill_table import skill_intent
    T = len(act)
    res = IntentLabels([(0, 0)] * T)
    if T <= 1:
        return res
    dir_map = {d: idx for idx, d in enumerate(DIR)}
    edges = []          # (frame, ego dir) since the last break / face flip / label
    dash_cand = {}
    seg_lo = 0          # first frame of the current playable segment
    last_end = 0        # onset frame of the previous macro (its span is already skipped)

    def place(intent, trig, p, ms, onset):
        nonlocal last_end
        lo = max(seg_lo, last_end)
        t_lab = max(p - MACRO_LEAD, lo)
        if t_lab >= onset or res[t_lab][0] != 0:
            return False
        res[t_lab] = (intent, trig)
        res.macro_end[t_lab] = onset
        if ms is not None:
            ms = max(ms, lo)
            if ms < t_lab:
                res.pre_skip[ms] = t_lab
        last_end = onset
        return True

    for i in range(1, T):
        if not ok[i - 1]:
            edges.clear(); dash_cand.clear(); seg_lo = i
            continue
        if face[i] != face[i - 1]:
            edges.clear(); dash_cand.clear()
            # a cross-up breaks the stick pattern, but the engine verdict below still stands
        elif kx[i] != kx[i - 1] or ky[i] != ky[i - 1]:
            edges.append((i, dir_map[(kx[i] * face[i - 1], ky[i])]))
            if len(edges) >= 3:
                last3 = (edges[-3][1], edges[-2][1], edges[-1][1])
                for intent, pat in _DASH_PATTERNS.items():
                    if last3 == pat and i - edges[-3][0] <= MACRO_MAX_SPAN:
                        dash_cand[intent] = (edges[-3][0] - 1, i)
        a = act[i]
        if a == act[i - 1]:
            continue
        prev = act[i - 1]
        if 500 <= a < 600 and not (500 <= prev < 600 and (a - 500) // 20 == (prev - 500) // 20):
            intent = skill_intent(char, a, with_421)
            if intent is None:
                continue
            w_lo = max(seg_lo + 1, i - MACRO_MAX_TRIGGER_GAP)
            p = None; trig = 0
            for t in range(i, w_lo - 1, -1):
                rising = btns[t] & ~btns[t - 1] & 6
                if rising:
                    p = t
                    trig = rising if rising in (2, 4) else (4 if (a - 500) % 5 in (1, 3) else 2)
                    break
            if p is None:
                continue
            if any(btns[t] & ~btns[t - 1] & 32 for t in range(p, i + 1)):
                continue  # card button at/after the last B/C press: a skill-card use, not a motion
            ms = None
            for pat in _SKILL_PATTERNS[intent]:
                n = len(pat)
                for q in range(len(edges) - 1, n - 2, -1):
                    if edges[q][0] > p:
                        continue
                    if p - edges[q][0] > MACRO_MAX_TRIGGER_GAP:
                        break
                    if tuple(e[1] for e in edges[q - n + 1:q + 1]) == pat and edges[q][0] - edges[q - n + 1][0] <= MACRO_MAX_SPAN:
                        cand = edges[q - n + 1][0] - 1
                        ms = cand if ms is None else max(ms, cand)
                        break
            if place(intent, trig, p, ms, i):
                edges.clear(); dash_cand.clear()
            continue
        for intent in (6, 7):
            if intent in dash_cand and a in _DASH_ACTIONS[intent]:
                start, end = dash_cand[intent]
                if i - end <= MACRO_MAX_TRIGGER_GAP and place(intent, 0, end, start, i):
                    edges.clear(); dash_cand.clear()
                break
    return res


def label_intents_from_cache(
    cache: RawWireCache, f_start: int, f_end: int, side: int, *, retire_spell_intent: bool = True,
    with_421: bool = False,
) -> list[tuple[int, int]]:
    """Fast raw-array equivalent of `train_bc.label_intents` (only touches event frames).
    Memoized per cache: labels are deterministic, so every epoch after the first reuses them.
    Callers must treat the returned labels as read-only. `with_421` (v12): 421 skills get intent 8."""
    memo = _derived_memo(cache)
    key = ("labels", int(f_start), int(f_end), int(side), bool(retire_spell_intent)) + ((True,) if with_421 else ())
    hit = memo.get(key)
    if hit is not None:
        return hit
    res = _label_intents_from_cache(cache, f_start, f_end, side, retire_spell_intent=retire_spell_intent,
                                    with_421=with_421)
    memo[key] = res
    return res


def _label_intents_from_cache(
    cache: RawWireCache, f_start: int, f_end: int, side: int, *, retire_spell_intent: bool = True,
    with_421: bool = False,
) -> list[tuple[int, int]]:
    if retire_spell_intent:
        T = f_end - f_start
        if T <= 1:
            return IntentLabels([(0, 0)] * max(0, T))
        seq = cache.frame_seq[f_start:f_end]
        meta = cache.frame_meta[f_start:f_end]
        hp = cache.p_i16[f_start:f_end, :, 0]
        sc = meta[:, 3]; ms = meta[:, 5]
        active_f = ((sc == 0) & (ms == 0)) | (ms == 1) | (ms == 2)
        ok = (
            (seq[1:] == seq[:-1] + 1)
            & (meta[:-1, 6] == meta[1:, 6])
            & (meta[:-1, 7] == meta[1:, 7])
            & (meta[:-1, 8] == meta[1:, 8])
            & (hp[:-1, 0] > 0)
            & (hp[:-1, 1] > 0)
            & active_f[:-1]
            & active_f[1:]
        )
        p8 = np.asarray(cache.p_i8[f_start:f_end, side])
        return label_intents_engine(
            np.asarray(cache.p_u16[f_start:f_end, side, 0]).tolist(),
            p8[:, 2].tolist(), p8[:, 3].tolist(), p8[:, 0].tolist(),
            p8[:, 4].astype(np.uint8).tolist(), int(p8[0, 1]), np.asarray(ok).tolist(), with_421,
        )
    from collections import deque
    from .env import DIR, MOTIONS
    T = f_end - f_start
    result = IntentLabels([(0, 0)] * T)
    if T <= 1:
        return result
    seq = cache.frame_seq[f_start:f_end]
    meta = cache.frame_meta[f_start:f_end]
    hp = cache.p_i16[f_start:f_end, :, 0]
    sc = meta[:, 3]; ms = meta[:, 5]
    active_f = ((sc == 0) & (ms == 0)) | (ms == 1) | (ms == 2)
    ok = (
        (seq[1:] == seq[:-1] + 1)
        & (meta[:-1, 6] == meta[1:, 6])
        & (meta[:-1, 7] == meta[1:, 7])
        & (meta[:-1, 8] == meta[1:, 8])
        & (hp[:-1, 0] > 0)
        & (hp[:-1, 1] > 0)
        & active_f[:-1]
        & active_f[1:]
    )
    face = cache.p_i8[f_start:f_end, side, 0]
    ch = cache.p_i8[f_start:f_end, side, 1]
    kx = cache.p_i8[f_start:f_end, side, 2]
    ky = cache.p_i8[f_start:f_end, side, 3]
    btns = cache.p_i8[f_start:f_end, side, 4].astype(np.uint8)
    act = cache.p_u16[f_start:f_end, side, 0]

    broken = (~ok) | (face[:-1] != face[1:])
    dir_chg = (kx[:-1] != kx[1:]) | (ky[:-1] != ky[1:])
    act_chg = (act[:-1] != act[1:])
    sp_edge = (not retire_spell_intent) & (((btns[1:] & 32) != 0) & ((btns[:-1] & 32) == 0))
    interesting = np.nonzero(np.asarray(broken | dir_chg | act_chg | sp_edge))[0] + 1
    # Plain Python lists for the event loop: per-element np.memmap indexing is ~50x slower.
    broken = np.asarray(broken).tolist(); dir_chg = np.asarray(dir_chg).tolist(); act_chg = np.asarray(act_chg).tolist()
    face = np.asarray(face).tolist(); ch = np.asarray(ch).tolist(); kx = np.asarray(kx).tolist()
    ky = np.asarray(ky).tolist(); btns = np.asarray(btns).tolist(); act = np.asarray(act).tolist()

    dir_map = {d: idx for idx, d in enumerate(DIR)}
    variants = {k: (v,) for k, v in MOTIONS.items()}
    variants[2] += ((5, 3, 2, 3), (5, 0, 2, 3))
    dash_acts = {6: (200, 202, 206), 7: (201, 203, 207)}

    edges = deque(maxlen=5)
    candidates = {}
    for i_np in interesting:
        i = int(i_np)
        if broken[i - 1]:
            edges.clear(); candidates.clear(); continue
        if dir_chg[i - 1]:
            d_idx = dir_map[(int(kx[i]) * int(face[i - 1]), int(ky[i]))]
            edges.append((i, d_idx))
            dirs = tuple(d for _, d in edges)
            for intent, patterns in variants.items():
                for pat in patterns:
                    lp = len(pat)
                    if dirs[-lp:] == pat and i - edges[-lp][0] <= MACRO_MAX_SPAN:
                        candidates[intent] = (edges[-lp][0] - 1, i)
        if not retire_spell_intent and ((int(btns[i]) & 32) and not (int(btns[i - 1]) & 32)):
            result[i - 1] = (5, int(btns[i])); candidates.clear()
        if not act_chg[i - 1]:
            continue
        b_act = int(act[i])
        reimu_skill = {0: 1, 1: 3, 3: 2}.get((b_act - 500) // 20)
        b_char = int(ch[i])
        for intent in (2, 1, 3, 4, 6, 7):
            if intent not in candidates:
                continue
            start, end = candidates[intent]
            if i - end > MACRO_MAX_TRIGGER_GAP:
                continue
            # For v8 skill intents, prefer B/C trigger bit (2|4); fallback to A|B|C (7) for legacy compat
            trig_mask = 6 if (retire_spell_intent and intent <= 4) else 7
            trigger = 0
            for t in range(i, end - 1, -1):
                bt = int(btns[t]) & trig_mask
                if bt:
                    trigger = bt
                    break
            skill = (
                intent <= 4 and 500 <= b_act < 600 and trigger
                and (b_char != 0 or intent == 4 or intent == reimu_skill)
            )
            dash = b_act in dash_acts.get(intent, ())
            if skill or dash:
                result[start] = (intent, trigger if skill else 0)
                result.macro_end[start] = i
                edges.clear(); candidates.clear(); break
    return result


def prepare_v8_segment(
    cache: RawWireCache,
    g_start: int,
    g_end: int,
    side: int,
    delay: int,
    delay_min: int | None,
    delay_seed,
) -> dict[str, np.ndarray]:
    """Precompute per-segment exact delayed indices, FrameTracker 12-dim state, and 6-trigger `intr[T]`.
    100% bit-exact parity with scalar `Delay(expose_opp_cards=True)` + `FrameTracker` + `should_interrupt`.
    """
    T = g_end - g_start
    opp_side = 1 - side
    lags = compute_delay_lags(T, delay, delay_min, delay_seed)
    t_loc = np.arange(T, dtype=np.int32)
    ready = t_loc >= lags
    g_me = (g_start + t_loc).astype(np.int64)
    g_opp = (g_start + np.maximum(0, t_loc - lags)).astype(np.int64)

    # Me fields (0-lag)
    me_x = cache.p_f32[g_me, side, 0]
    me_y = cache.p_f32[g_me, side, 1]
    me_face = cache.p_i8[g_me, side, 0]
    me_act = cache.p_u16[g_me, side, 0]
    me_seq = cache.p_u16[g_me, side, 1]
    me_pose = cache.p_u16[g_me, side, 2]
    me_sub = cache.p_u16[g_me, side, 3]
    me_hits = cache.p_u16[g_me, side, 8]
    me_hp = cache.p_i16[g_me, side, 0]

    # Opp fields: face/x/action at lag (0 when ~ready); hp/spirit at 0-lag (always!)
    opp_face_raw = cache.p_i8[g_opp, opp_side, 0]
    opp_known = ready & (opp_face_raw != 0)
    opp_x = np.where(ready, cache.p_f32[g_opp, opp_side, 0], 0.0)
    opp_act = np.where(ready, cache.p_u16[g_opp, opp_side, 0], np.uint16(0))
    opp_hp = cache.p_i16[g_me, opp_side, 0]
    opp_sp_raw = cache.p_u16[g_me, opp_side, 4]
    opp_sp = np.where(opp_sp_raw > 1000, np.uint16(0), opp_sp_raw)

    # --- Exact vectorized FrameTracker (matches model.py:232-312 bit-for-bit!) ---
    me_same = np.empty(T, dtype=np.bool_)
    me_same[0] = False
    if T > 1:
        me_same[1:] = (me_act[1:] == me_act[:-1])
    me_action_age = _vec_run_age(np.ones(T, dtype=np.bool_), ~me_same)
    me_action_onset = np.zeros(T, dtype=np.float32)
    if T > 1:
        me_action_onset[1:] = (~me_same[1:]).astype(np.float32)

    me_hitstop = np.zeros(T, dtype=np.float32)
    if T > 1:
        me_hitstop[1:] = (
            (me_act[1:] >= 50)
            & me_same[1:]
            & (me_seq[1:] == me_seq[:-1])
            & (me_pose[1:] == me_pose[:-1])
            & (me_sub[1:] == me_sub[:-1])
        ).astype(np.float32)

    me_fly = (me_act >= 208) & (me_act <= 214)
    me_flight_age = _vec_run_age(me_fly, np.zeros(T, dtype=np.bool_))

    me_dmg_edge = np.zeros(T, dtype=np.float32)
    if T > 1:
        me_dmg_edge[1:] = (me_hp[1:] < me_hp[:-1]).astype(np.float32)

    opp_same = np.zeros(T, dtype=np.bool_)
    if T > 1:
        opp_same[1:] = opp_known[1:] & opp_known[:-1] & (opp_act[1:] == opp_act[:-1])
    opp_action_age = _vec_run_age(opp_known, opp_known & (~opp_same))
    opp_action_onset = np.zeros(T, dtype=np.float32)
    if T > 1:
        opp_action_onset[1:] = (opp_known[1:] & opp_known[:-1] & (~opp_same[1:])).astype(np.float32)

    opp_hs_active = opp_known & (((opp_act >= 50) & (opp_act < 97)) | (opp_act == 100))
    opp_hitstun_age = _vec_run_age(opp_hs_active, np.zeros(T, dtype=np.bool_))

    opp_fly_active = opp_known & (opp_act >= 208) & (opp_act <= 214)
    opp_flight_age = _vec_run_age(opp_fly_active, np.zeros(T, dtype=np.bool_))

    opp_dmg_edge = np.zeros(T, dtype=np.float32)
    opp_spirit_edge = np.zeros(T, dtype=np.float32)
    if T > 1:
        opp_dmg_edge[1:] = (opp_known[1:] & (opp_hp[1:] < opp_hp[:-1])).astype(np.float32)
        opp_spirit_edge[1:] = (opp_known[1:] & (opp_sp[1:] < opp_sp[:-1])).astype(np.float32)

    # opp_frames_since_hit: 0 at t=0, 0 if me.hits<=0 or me.hits>prev_me_hits, else prev+1
    opp_fsh = np.zeros(T, dtype=np.int32)
    if T > 1:
        fsh_reset = (me_hits[1:] <= 0) | (me_hits[1:] > me_hits[:-1])
        # Build full-length reset array where t=0 is always 0
        active_fsh = np.zeros(T, dtype=np.bool_)
        active_fsh[1:] = (me_hits[1:] > 0) & (~fsh_reset)
        opp_fsh = _vec_run_age(active_fsh, np.zeros(T, dtype=np.bool_))

    # Pack tracker snapshot [T, 12] float32 (exact field order matching FrameTrackerSnapshot)
    tracker = np.empty((T, 12), dtype=np.float32)
    tracker[:, 0] = me_action_age
    tracker[:, 1] = opp_action_age
    tracker[:, 2] = opp_hitstun_age
    tracker[:, 3] = opp_fsh
    tracker[:, 4] = me_flight_age
    tracker[:, 5] = opp_flight_age
    tracker[:, 6] = me_hitstop
    tracker[:, 7] = me_action_onset
    tracker[:, 8] = opp_action_onset
    tracker[:, 9] = opp_dmg_edge
    tracker[:, 10] = opp_spirit_edge
    tracker[:, 11] = me_dmg_edge

    # --- Exact vectorized 6-trigger `should_interrupt` (matches env.py:155-197 bit-for-bit!) ---
    intr = np.zeros(T, dtype=np.bool_)
    if T > 1:
        me_p = _vec_action_predicates(me_act)
        opp_p = _vec_action_predicates(opp_act)
        # Trigger 6: face flip
        t6 = me_face[1:] != me_face[:-1]
        # Trigger 5: self blockstun enter/switch/exit or recoverable exit
        t5 = (
            (me_p["block"][1:] & (me_act[1:] != me_act[:-1]))
            | (me_p["block"][:-1] & (~me_p["block"][1:]))
            | (me_p["rec_exit"][:-1] & (~me_p["rec_exit"][1:]))
        )
        # Trigger 4a: me.hits increases
        t4a = me_hits[1:] > me_hits[:-1]
        opp_ok = opp_known[:-1] & opp_known[1:]
        # Trigger 1: opp crush onset
        t1 = opp_ok & (~opp_p["crushed"][:-1]) & opp_p["crushed"][1:]
        # Trigger 2: opp close new attack/cancel
        t2 = opp_ok & (np.abs(opp_x[1:] - me_x[1:]) < 320.0) & (opp_act[1:] >= 300) & (opp_act[1:] != opp_act[:-1])
        # Trigger 4b: opp enters blockstun
        t4b = opp_ok & (~opp_p["block"][:-1]) & opp_p["block"][1:]

        # Trigger 3: close live enemy hitbox enters |dx|<180, |dy|<130
        has_close_proj = np.zeros(T, dtype=np.bool_)
        s0 = cache.obj_offsets[g_opp]
        e0 = cache.obj_offsets[g_opp + 1]
        lens = np.where(ready, e0 - s0, 0)
        r_op, i_op = gather_csr_indices(s0, lens)
        if len(i_op):
            of = cache.obj_f32[i_op]
            ou = cache.obj_u8[i_op]
            ox, oy, ow, oh = of[:, 0], of[:, 1], of[:, 4], of[:, 5]
            sentinel = (ow == 0.0) & (oh == 0.0) & ((np.abs(ox) > 3000.0) | (np.abs(oy) > 3000.0))
            close_hit = (
                (ou[:, 0] != side)
                & (ow > 0.0)
                & (oh > 0.0)
                & (ou[:, 3] == 0)
                & (~sentinel)
                & (np.abs(ox - me_x[r_op]) < 180.0)
                & (np.abs(oy - me_y[r_op]) < 130.0)
            )
            if close_hit.any():
                has_close_proj[r_op[close_hit]] = True
        t3 = opp_ok & (~has_close_proj[:-1]) & has_close_proj[1:]
        intr[1:] = t6 | t5 | t4a | t1 | t2 | t4b | t3

    return {
        "g_me": g_me,
        "g_opp": g_opp,
        "ready": ready,
        "tracker": tracker,
        "intr": intr,
    }


def extract_v8_batch(
    cache: RawWireCache,
    g_me: np.ndarray,
    g_opp: np.ndarray,
    ready: np.ndarray,
    sides: np.ndarray,
    tracker: np.ndarray,
    v9: bool = False,
    skill: np.ndarray | None = None,
    habit: np.ndarray | None = None,
    return_obj_idx: bool = False,
):
    """`skill` (uint8 [N, 10]: my 5 slot variants then the opponent's) switches on the v10 dims.
    `habit` (int [N, 15]: the opponent's habit counters, `model.HABIT_COUNTERS`) adds the v11 dims.
    Vectorized exact batch extractor for v8 (and v9 when `v9=True`: numeric[N,144], lagged opp untech) (`numeric[N,134], act[N,2], cards[N,10], weather[N,2],
    obj_flat[E,18], obj_batch_idx[E], state_w[N]`) directly from `RawWireCache`.
    100% bit-exact (<1e-6) with `model._features_v8` and zero padding waste.
    """
    import torch
    N = len(g_me)
    opp_sides = 1 - sides

    # Me raw arrays (0-lag)
    me_f32 = cache.p_f32[g_me, sides]      # x, y, vx, vy
    me_u16 = cache.p_u16[g_me, sides]      # act, seq, pose, sub, sp, unt, lim, air, hits, dmg, msp, sreg, brob
    me_cards = cache.p_cards[g_me, sides]
    me_i16 = cache.p_i16[g_me, sides]      # hp, flight, graze_timer
    me_i8 = cache.p_i8[g_me, sides]        # face, char, kx, ky, btns, gf, gdc

    # Opp raw arrays (lagged when ready, zeroed Fighter(face=0) when ~ready, EXCEPT 0-lag hp & spirit!)
    r_col = ready[:, None]
    opp_f32 = np.where(r_col, cache.p_f32[g_opp, opp_sides], 0.0)
    opp_u16 = np.where(r_col, cache.p_u16[g_opp, opp_sides], np.uint16(0))
    opp_cards = np.where(r_col, cache.p_cards[g_opp, opp_sides], np.uint16(65535))
    opp_i16 = np.where(r_col, cache.p_i16[g_opp, opp_sides], np.int16(0))
    opp_i8 = np.where(r_col, cache.p_i8[g_opp, opp_sides], np.int8(0))
    # Delay.push always keeps 0-lag opp hp & spirit, and zeros untech(5), flight(1), sub(3);
    # when ~ready, max_spirit=1000 default on w.Fighter()!
    opp_i16[:, 0] = cache.p_i16[g_me, opp_sides, 0]
    opp_i16[:, 1] = 0
    opp_u16[:, 4] = cache.p_u16[g_me, opp_sides, 4]
    opp_u16[:, 3] = 0
    if not v9:
        opp_u16[:, 5] = 0  # v8 never saw opponent untech; v9 keeps the lagged value (like Delay.push)
    opp_u16[:, 10] = np.where(ready, opp_u16[:, 10], np.uint16(1000))

    meta = cache.frame_meta[g_me]  # weather, disp_w, w_cnt, sc, sm, ms, rnd, p1w, p2w

    ego = np.where(me_i8[:, 0] >= 0, 1.0, -1.0).astype(np.float32)
    opp_known = (opp_i8[:, 0] != 0).astype(np.float32)
    opp_ego = np.where(opp_i8[:, 0] >= 0, 1.0, -1.0).astype(np.float32)

    dx_w = (opp_f32[:, 0] - me_f32[:, 0]).astype(np.float32)
    dy_w = (opp_f32[:, 1] - me_f32[:, 1]).astype(np.float32)
    rel_dx = (dx_w * ego / 1280.0) * opp_known
    rel_dy = (dy_w / 1000.0) * opp_known
    abs_dx = (np.abs(dx_w) / 1280.0) * opp_known
    dist = (np.hypot(dx_w, dy_w) / 1280.0) * opp_known
    me_front = np.where(ego > 0.0, 1240.0 - me_f32[:, 0], me_f32[:, 0] - 40.0) / 1200.0
    me_back = np.where(ego > 0.0, me_f32[:, 0] - 40.0, 1240.0 - me_f32[:, 0]) / 1200.0
    opp_front = (np.where(opp_ego > 0.0, 1240.0 - opp_f32[:, 0], opp_f32[:, 0] - 40.0) / 1200.0) * opp_known
    opp_back = (np.where(opp_ego > 0.0, opp_f32[:, 0] - 40.0, 1240.0 - opp_f32[:, 0]) / 1200.0) * opp_known
    opp_facing_me = np.where(opp_i8[:, 0].astype(np.int32) == -ego.astype(np.int32), 1.0, -1.0).astype(np.float32) * opp_known
    me_wins = np.where(sides == 0, meta[:, 7], meta[:, 8]).astype(np.float32) / 2.0
    opp_wins = np.where(sides == 0, meta[:, 8], meta[:, 7]).astype(np.float32) / 2.0

    # --- Ragged objects: own from g_me + enemy from g_opp (when ready), dropping sentinels ---
    s_me = cache.obj_offsets[g_me]; e_me = cache.obj_offsets[g_me + 1]
    s_op = cache.obj_offsets[g_opp]; e_op = cache.obj_offsets[g_opp + 1]
    l_me = e_me - s_me
    l_op = np.where(ready, e_op - s_op, 0)
    r_me, i_me = gather_csr_indices(s_me, l_me)
    r_op, i_op = gather_csr_indices(s_op, l_op)

    parts_r = []; parts_i = []
    if len(i_me):
        keep_me = (cache.obj_u8[i_me, 0] == sides[r_me])
        if keep_me.any():
            parts_r.append(r_me[keep_me]); parts_i.append(i_me[keep_me])
    if len(i_op):
        keep_op = (cache.obj_u8[i_op, 0] != sides[r_op])
        if keep_op.any():
            parts_r.append(r_op[keep_op]); parts_i.append(i_op[keep_op])

    max_eta_urgency = np.zeros(N, dtype=np.float32)
    enemy_threat_cnt = np.zeros(N, dtype=np.int32)

    kept_obj_idx = np.empty(0, dtype=np.int64)
    if parts_i:
        row_idx = np.concatenate(parts_r)
        obj_idx = np.concatenate(parts_i)
        of = cache.obj_f32[obj_idx]  # x, y, vx, vy, w, h
        ou = cache.obj_u8[obj_idx]   # owner, alive, graze, col
        ogc = cache.obj_i16[obj_idx]
        sentinel = (of[:, 4] == 0.0) & (of[:, 5] == 0.0) & ((np.abs(of[:, 0]) > 3000.0) | (np.abs(of[:, 1]) > 3000.0))
        if sentinel.any():
            keep = ~sentinel
            row_idx = row_idx[keep]; of = of[keep]; ou = ou[keep]; ogc = ogc[keep]; obj_idx = obj_idx[keep]
        kept_obj_idx = obj_idx
        E = len(row_idx)
        if E > 0:
            ox, oy, ovx, ovy, ow, oh = of[:, 0], of[:, 1], of[:, 2], of[:, 3], of[:, 4], of[:, 5]
            odx = (ox - me_f32[row_idx, 0]) * ego[row_idx]
            ody = oy - me_f32[row_idx, 1]
            odist = np.hypot(odx, ody)
            is_own = (ou[:, 0] == sides[row_idx])
            has_hitbox = (ow > 0.0) & (oh > 0.0)
            col = ou[:, 3]
            is_live_threat = (~is_own) & has_hitbox & (col == 0)
            is_resolved = (col == 1) | (col == 2) | (col == 4) | (col == 6) | (col == 8)
            close_box = (~is_own) & (col == 0) & (np.abs(odx) < 250.0) & (np.abs(ody) < 200.0)
            ok_r = opp_known[row_idx]
            o_vx_ego = np.where(is_own, ovx, np.where(ok_r > 0.0, ovx * (-opp_facing_me[row_idx]), -ovx))
            rel_vx_obj = o_vx_ego - me_f32[row_idx, 2]
            rel_vy_obj = ovy - me_f32[row_idx, 3]
            closing_speed = -(odx * rel_vx_obj + ody * rel_vy_obj) / np.maximum(odist, 1.0)
            eta_cond = (~is_own) & (col == 0) & (np.abs(ody) < 220.0) & (closing_speed > 1.0)
            half_diag = 0.5 * np.hypot(np.clip(ow, 0.0, 640.0), np.clip(oh, 0.0, 640.0))
            safe_cs = np.where(eta_cond, closing_speed, 1.0)
            eta_frames = np.maximum(0.0, odist - half_diag) / safe_cs
            imminent_eta = np.where(eta_cond, np.maximum(0.0, 1.0 - np.minimum(eta_frames, 30.0) / 30.0), 0.0).astype(np.float32)

            if is_live_threat.any():
                lt_rows = row_idx[is_live_threat]
                np.maximum.at(max_eta_urgency, lt_rows, imminent_eta[is_live_threat])
                near_lt = is_live_threat & (np.abs(odx) < 350.0) & (np.abs(ody) < 250.0)
                if near_lt.any():
                    np.add.at(enemy_threat_cnt, row_idx[near_lt], 1)

            obj_feat = np.empty((E, 18), dtype=np.float32)
            obj_feat[:, 0] = np.clip(odx / 1280.0, -2.0, 2.0)
            obj_feat[:, 1] = np.clip(ody / 1000.0, -2.0, 2.0)
            obj_feat[:, 2] = np.clip(odist / 1280.0, 0.0, 3.0)
            obj_feat[:, 3] = close_box.astype(np.float32)
            obj_feat[:, 4] = np.clip(o_vx_ego / 32.0, -3.0, 3.0)
            obj_feat[:, 5] = np.clip(ovy / 32.0, -3.0, 3.0)
            obj_feat[:, 6] = np.clip(ow / 128.0, 0.0, 5.0)
            obj_feat[:, 7] = np.clip(oh / 128.0, 0.0, 5.0)
            obj_feat[:, 8] = is_own.astype(np.float32)
            obj_feat[:, 9] = (ou[:, 1] != 0).astype(np.float32)
            obj_feat[:, 10] = (ou[:, 2] != 0).astype(np.float32)
            obj_feat[:, 11] = np.clip(col.astype(np.float32) / 8.0, 0.0, 2.0)
            obj_feat[:, 12] = np.clip(np.clip(ogc, 0, 8).astype(np.float32) / 8.0, 0.0, 1.0)
            obj_feat[:, 13] = has_hitbox.astype(np.float32)
            obj_feat[:, 14] = is_live_threat.astype(np.float32)
            obj_feat[:, 15] = is_resolved.astype(np.float32)
            obj_feat[:, 16] = np.clip(closing_speed / 32.0, -2.0, 2.0)
            obj_feat[:, 17] = imminent_eta
        else:
            obj_feat = np.empty((0, 18), dtype=np.float32)
            row_idx = np.empty(0, dtype=np.int64)
    else:
        obj_feat = np.empty((0, 18), dtype=np.float32)
        row_idx = np.empty(0, dtype=np.int64)

    # --- Assemble numeric[N, 134] ---
    if skill is not None and not v9:
        raise ValueError("v10 skill dims require v9=True")
    if habit is not None and skill is None:
        raise ValueError("v11 habit dims require the v10 skill dims")
    n_num = 177 if habit is not None else (164 if skill is not None else (144 if v9 else 134))
    numeric = np.empty((N, n_num), dtype=np.float32)
    # [0..13] base geometry & match context
    numeric[:, 0] = opp_known
    numeric[:, 1] = np.clip(rel_dx, -2.0, 2.0)
    numeric[:, 2] = np.clip(rel_dy, -2.0, 2.0)
    numeric[:, 3] = np.clip(abs_dx, 0.0, 2.0)
    numeric[:, 4] = np.clip(dist, 0.0, 3.0)
    numeric[:, 5] = np.clip(me_front, -1.0, 2.0)
    numeric[:, 6] = np.clip(me_back, -1.0, 2.0)
    numeric[:, 7] = np.clip(opp_front, -1.0, 2.0)
    numeric[:, 8] = np.clip(opp_back, -1.0, 2.0)
    numeric[:, 9] = opp_facing_me
    numeric[:, 10] = np.clip((me_i16[:, 0].astype(np.float32) - opp_i16[:, 0].astype(np.float32)) / 10000.0, -1.5, 1.5)
    numeric[:, 11] = np.clip(meta[:, 2].astype(np.float32) / 1000.0, 0.0, 2.0)
    numeric[:, 12] = np.clip(me_wins, 0.0, 1.5)
    numeric[:, 13] = np.clip(opp_wins, 0.0, 1.5)

    me_p = _vec_action_predicates(me_u16[:, 0], v9)
    opp_p = _vec_action_predicates(opp_u16[:, 0], v9)
    opp_vx_ego = opp_f32[:, 2] * (-opp_facing_me) * opp_known
    me_sp = np.where(me_u16[:, 4] > 1000, 0, me_u16[:, 4]).astype(np.int32)
    opp_sp = np.where(opp_u16[:, 4] > 1000, 0, opp_u16[:, 4]).astype(np.int32)

    def _fill_fighter(dst_col: int, f32, u16, i16, i8, sp_i32, vx_e, fl_age, hitstun_mask):
        max_sp = np.where(u16[:, 10] <= 1000, u16[:, 10].astype(np.int32), 1000)
        dst = numeric[:, dst_col:dst_col + 24]
        dst[:, 0] = np.clip(f32[:, 1] / 1000.0, -0.5, 2.5)
        dst[:, 1] = np.clip(vx_e / 32.0, -3.0, 3.0)
        dst[:, 2] = np.clip(f32[:, 3] / 32.0, -3.0, 3.0)
        dst[:, 3] = np.clip(i8[:, 1].astype(np.float32) / 32.0, 0.0, 1.0)
        dst[:, 4] = np.clip(i16[:, 0].astype(np.float32) / 10000.0, 0.0, 1.5)
        dst[:, 5] = sp_i32.astype(np.float32) / 1000.0
        dst[:, 6] = np.clip(u16[:, 6].astype(np.float32) / 100.0, 0.0, 2.0)
        dst[:, 7] = (np.clip(u16[:, 5].astype(np.float32), 0.0, 180.0) / 120.0) * hitstun_mask.astype(np.float32)
        dst[:, 8] = np.clip(u16[:, 7].astype(np.float32) / 4.0, 0.0, 2.0)
        dst[:, 9] = np.clip(fl_age / 120.0, 0.0, 1.5)
        dst[:, 10] = np.clip(u16[:, 1].astype(np.float32) / 16.0, 0.0, 2.0)
        dst[:, 11] = np.clip(u16[:, 2].astype(np.float32) / 32.0, 0.0, 2.0)
        dst[:, 12] = np.clip(u16[:, 3].astype(np.float32) / 32.0, 0.0, 2.0)
        dst[:, 13] = np.clip(u16[:, 8].astype(np.float32) / 32.0, 0.0, 3.0)
        dst[:, 14] = np.clip(u16[:, 9].astype(np.float32) / 10000.0, 0.0, 2.0)
        dst[:, 15] = (i8[:, 5] != 0).astype(np.float32)
        dst[:, 16] = np.clip(np.clip(i16[:, 2], 0, 10).astype(np.float32) / 10.0, 0.0, 1.0)
        dst[:, 17] = (f32[:, 1] == 0.0).astype(np.float32)
        dst[:, 18] = (sp_i32 // 200).astype(np.float32) / 5.0
        dst[:, 19] = (sp_i32 >= 200).astype(np.float32)
        dst[:, 20] = np.clip(np.maximum(0, 1000 - max_sp).astype(np.float32) / 1000.0, 0.0, 1.0)
        dst[:, 21] = np.clip(u16[:, 11].astype(np.float32) / 120.0, 0.0, 1.5)
        dst[:, 22] = np.clip(u16[:, 12].astype(np.float32) / 1500.0, 0.0, 1.5)
        dst[:, 23] = np.clip(i8[:, 6].astype(np.float32) / 2.0, 0.0, 2.0)

    _fill_fighter(14, me_f32, me_u16, me_i16, me_i8, me_sp, me_f32[:, 2], tracker[:, 4], me_p["hitstun"])
    _fill_fighter(38, opp_f32, opp_u16, opp_i16, opp_i8, opp_sp, opp_vx_ego, tracker[:, 5], opp_p["hitstun"])

    # [62..91] 30 per-fighter flags
    state_keys = ("hitstun", "kd", "tech", "crushed", "rblock", "wblock", "be",
                  "hardland", "dash_fly", "melee", "bullet", "skill", "spell")
    numeric[:, 62] = ((me_f32[:, 0] < 220.0) | (me_f32[:, 0] > 1060.0)).astype(np.float32)
    numeric[:, 63] = (((opp_f32[:, 0] < 220.0) | (opp_f32[:, 0] > 1060.0)).astype(np.float32)) * opp_known
    numeric[:, 64] = (opp_sp < 200).astype(np.float32) * opp_known
    for k_i, k in enumerate(state_keys):
        numeric[:, 65 + k_i] = opp_p[k].astype(np.float32) * opp_known
    numeric[:, 78] = (me_sp < 200).astype(np.float32)
    for k_i, k in enumerate(state_keys):
        numeric[:, 79 + k_i] = me_p[k].astype(np.float32)

    # [92..102] 11 global combat scalars
    closing_sign = np.where(rel_dx >= 0.0, 1.0, -1.0).astype(np.float32)
    closing_vx = np.clip(((me_f32[:, 2] - opp_vx_ego) * closing_sign) / 32.0, -3.0, 3.0) * opp_known
    opp_melee_threat = (
        (opp_known > 0.0) & opp_p["melee"] & (np.abs(dx_w) < 280.0) & (np.abs(dy_w) < 180.0)
    ).astype(np.float32)
    if v9:
        opp_untech_open = opp_p["hitstun"] & (opp_u16[:, 5] > 0)
        opp_follow_up_open = (
            (opp_known > 0.0)
            & (opp_p["crushed"] | (opp_untech_open & (opp_u16[:, 6] < 100)) | opp_p["hardland"])
        ).astype(np.float32)
    else:
        opp_follow_up_open = (
            (opp_known > 0.0)
            & (opp_p["crushed"] | (opp_p["hitstun"] & (opp_u16[:, 6] < 100)) | opp_p["hardland"])
        ).astype(np.float32)
    numeric[:, 92] = closing_vx
    numeric[:, 93] = (me_u16[:, 8] > 0).astype(np.float32)
    numeric[:, 94] = (opp_u16[:, 8] > 0).astype(np.float32) * opp_known
    numeric[:, 95] = me_p["can_act"].astype(np.float32)
    numeric[:, 96] = opp_p["can_act"].astype(np.float32) * opp_known
    numeric[:, 97] = opp_melee_threat
    numeric[:, 98] = max_eta_urgency
    numeric[:, 99] = np.minimum(enemy_threat_cnt, 8).astype(np.float32) / 8.0
    numeric[:, 100] = (opp_u16[:, 6] >= 80).astype(np.float32) * opp_known
    numeric[:, 101] = (opp_u16[:, 6] >= 100).astype(np.float32) * opp_known
    numeric[:, 102] = opp_follow_up_open

    # [103..123] 21 public HUD card features
    me_hf, me_cf, me_cids = _vec_hand_card_features(me_i8[:, 1], me_cards)
    opp_hf, opp_cf, opp_cids = _vec_hand_card_features(opp_i8[:, 1], opp_cards)
    numeric[:, 103] = me_hf
    numeric[:, 104] = (me_sp < 400).astype(np.float32)
    numeric[:, 105:114] = me_cf
    numeric[:, 114] = opp_hf * opp_known
    numeric[:, 115:124] = opp_cf * opp_known[:, None]

    # [124..133] 10 FrameTracker causal timing features
    numeric[:, 124] = np.clip(tracker[:, 0] / 60.0, 0.0, 1.0)
    numeric[:, 125] = np.clip(tracker[:, 1] / 60.0, 0.0, 1.0) * opp_known
    numeric[:, 126] = np.clip(tracker[:, 2] / 120.0, 0.0, 1.0) * opp_known
    numeric[:, 127] = np.clip(tracker[:, 3] / 60.0, 0.0, 1.0)
    numeric[:, 128] = tracker[:, 6]
    numeric[:, 129] = tracker[:, 7]
    numeric[:, 130] = tracker[:, 8] * opp_known
    numeric[:, 131] = tracker[:, 9] * opp_known
    numeric[:, 132] = tracker[:, 10] * opp_known
    numeric[:, 133] = tracker[:, 11]

    if v9:
        # [134..143] 10 v9 state dims (matches model._features_v8(v9=True))
        numeric[:, 134] = opp_p["grabbed"].astype(np.float32) * opp_known
        numeric[:, 135] = opp_p["air_tech"].astype(np.float32) * opp_known
        numeric[:, 136] = opp_p["ground_tech"].astype(np.float32) * opp_known
        numeric[:, 137] = opp_p["air_guard"].astype(np.float32) * opp_known
        numeric[:, 138] = opp_p["invuln"].astype(np.float32) * opp_known
        numeric[:, 139] = opp_untech_open.astype(np.float32) * opp_known
        numeric[:, 140] = (
            (np.clip(opp_u16[:, 5].astype(np.float32), 0.0, 60.0) / 60.0) * opp_p["hitstun"].astype(np.float32) * opp_known
        )
        numeric[:, 141] = me_p["grabbed"].astype(np.float32)
        numeric[:, 142] = me_p["air_tech"].astype(np.float32)
        numeric[:, 143] = me_p["ground_tech"].astype(np.float32)

    if skill is not None:
        # [144..163] equipped skill variant flags (alt1, alt2) x 5 slots: me, then opponent
        sk = np.asarray(skill)
        numeric[:, 144:164:2] = (sk == 1).astype(np.float32)
        numeric[:, 145:164:2] = (sk == 2).astype(np.float32)

    if habit is not None:
        # [164..176] opponent habit block (matches model.habit_features)
        numeric[:, 164:177] = habit_features_np(habit)

    # Bayes-unbiased state-only importance weight w(s_t) (#6 / #12):
    # opp_is_crushed=5.0, under_threat=2.0, combo_or_hitstop=1.5, neutral=1.0
    is_opp_crushed = (opp_known > 0.0) & opp_p["crushed"]
    under_threat = (opp_melee_threat > 0.0) | (max_eta_urgency > 0.35) | me_p["block"]
    combo_hs = (me_u16[:, 8] > 0) | (tracker[:, 6] > 0.0) | ((opp_known > 0.0) & opp_p["hitstun"])
    state_w = np.where(is_opp_crushed, 5.0, np.where(under_threat, 2.0, np.where(combo_hs, 1.5, 1.0))).astype(np.float32)

    actions = np.stack(
        [me_u16[:, 0].astype(np.int64), np.where(opp_known > 0.0, opp_u16[:, 0].astype(np.int64), 0)],
        axis=1,
    )
    card_ids = np.concatenate(
        [me_cids, np.where(opp_known[:, None] > 0.0, opp_cids, 0)],
        axis=1,
    )
    weather = meta[:, :2].astype(np.int64)

    out = (
        torch.from_numpy(numeric),
        torch.from_numpy(actions),
        torch.from_numpy(card_ids),
        torch.from_numpy(weather),
        torch.from_numpy(obj_feat),
        torch.from_numpy(row_idx),
        torch.from_numpy(state_w),
    )
    return (out, kept_obj_idx) if return_obj_idx else out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards-dir", default="data/shards_v3")
    p.add_argument("--out-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    man = build_raw_cache(a.shards_dir, a.out_dir, workers=a.workers, limit=a.limit)
    print(json.dumps({k: v for k, v in man.items() if k != "shards"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
