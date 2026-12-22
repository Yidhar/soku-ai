"""High-throughput multiprocess streaming loader, RollingBlockRing, and BC v14 trainer.

Streams V14 `MatchEpisodeV14` chunks from rolling local decompressed blocks (`/tmp/bc_ring`)
sourced from compressed `.npy.zst` archives (e.g. `/mnt/soku/blocks_zst/`), or directly from
uncompressed block directories. Zero full-corpus RAM retention, strict PID-disjoint train/val
split across ring rotations, persistent per-slot `(h_fast, h_slow)` carry-over across chunks
and rounds, and preemption-safe atomic checkpointing (`latest.pt` / `--resume`).
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import assemble_v14 as AS14
from . import bc_v13 as BC13
from . import bc_v14 as BC14
from . import delay_v13
from . import model_v14 as M14
from . import ppo_v14 as P14
from . import tables_v14 as T14
from . import v14_action as A14
from .blocks_v13 import Block
from .wire_cache import playable_segments_from_cache

_LAB_KEYS = (
    "g_opp", "ready", "sup", "h_sup", "intent", "dir", "chord",
    "use_d", "skill_bc", "hold", "cmin", "dir_onset_mask",
    "cancellable_window_mask", "intr", "opp8", "opp15",
    "risk_bits", "hp60", "hp60_ok",
)


# --------------------------------------------------------------------------- 1. Block Discovery & PID Split

def discover_block_dirs(source: str | Path | list[str | Path]) -> list[Path]:
    """Discover V14 block directories (compressed or uncompressed) in deterministic sorted order."""
    paths = source if isinstance(source, (list, tuple)) else [source]
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            continue
        if (p / "block.json").is_file() or (p / "ext_ok.npy").is_file() or (p / "ext_ok.npy.zst").is_file():
            found.append(p)
            continue
        for sub in sorted(p.iterdir()):
            if not sub.is_dir() or sub.name.endswith(".staging") or sub.name.startswith("."):
                continue
            if (sub / "block.json").is_file() or (sub / "ext_ok.npy").is_file() or (sub / "ext_ok.npy.zst").is_file():
                found.append(sub)
    # Deduplicate while preserving deterministic order
    seen: set[str] = set()
    uniq: list[Path] = []
    for d in sorted(found, key=lambda x: str(x)):
        s = str(d.resolve())
        if s not in seen:
            seen.add(s)
            uniq.append(d)
    return uniq


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    """Load `split_manifest_v14.json` into immutable sets for fast match role lookup."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "schema_version": str(data.get("schema_version", "")),
        "val_pids": frozenset(int(x) for x in data.get("val_pids", ())),
        "anon_val_ids": frozenset(str(x) for x in data.get("anon_val_ids", ())),
        "path": str(p),
    }


def _pid_in_val(pid: int, val_frac: float, seed: int) -> bool:
    if val_frac <= 0.0:
        return False
    if val_frac >= 1.0:
        return True
    h = hashlib.blake2b(f"{seed}:pid:{int(pid)}".encode("utf-8"), digest_size=8).digest()
    v = int.from_bytes(h, "little") % 1_000_000
    return v < int(round(float(val_frac) * 1_000_000))


def match_split_role(
    match_meta: dict[str, Any],
    *,
    split_manifest: dict[str, Any] | None = None,
    val_frac: float = 0.05,
    seed: int = 14,
) -> str:
    """Strictly PID-disjoint split classifier returning `'train'`, `'val'`, or `'drop'`.

    `(Train, Val)` and `(Val, Train)` mixed matches ALWAYS return `'drop'` so no player PID
    ever appears in both train and validation.
    """
    p1 = int(match_meta.get("p1_pid", 0) or 0)
    p2 = int(match_meta.get("p2_pid", 0) or 0)
    if split_manifest is not None:
        val_pids = split_manifest["val_pids"]
        anon_ids = split_manifest["anon_val_ids"]
        if p1 != 0 and p2 != 0:
            v1, v2 = (p1 in val_pids), (p2 in val_pids)
            if v1 and v2:
                return "val"
            if (not v1) and (not v2):
                return "train"
            return "drop"
        if p1 != 0 or p2 != 0:
            pid = p1 if p1 != 0 else p2
            return "val" if (pid in val_pids) else "train"
        for key in (match_meta.get("sha256"), match_meta.get("stem"), match_meta.get("id"), match_meta.get("match_id")):
            if key is not None and str(key) in anon_ids:
                return "val"
        return "train"

    if val_frac <= 0.0:
        return "train"
    if p1 != 0 and p2 != 0:
        v1 = _pid_in_val(p1, val_frac, seed)
        v2 = _pid_in_val(p2, val_frac, seed)
        if v1 and v2:
            return "val"
        if (not v1) and (not v2):
            return "train"
        return "drop"
    if p1 != 0 or p2 != 0:
        pid = p1 if p1 != 0 else p2
        return "val" if _pid_in_val(pid, val_frac, seed) else "train"
    stem = str(match_meta.get("sha256") or match_meta.get("stem") or match_meta.get("id") or "")
    h = hashlib.blake2b(f"{seed}:stem:{stem}".encode("utf-8"), digest_size=8).digest()
    return "val" if (int.from_bytes(h, "little") % 1_000_000) < int(round(float(val_frac) * 1_000_000)) else "train"


def is_val_match(
    match_meta: dict[str, Any],
    *,
    split_manifest: dict[str, Any] | None = None,
    val_frac: float = 0.05,
    seed: int = 14,
) -> bool:
    """Return True iff `match_meta` belongs strictly to `'val'` (never `'train'` or `'drop'`)."""
    return match_split_role(match_meta, split_manifest=split_manifest, val_frac=val_frac, seed=seed) == "val"


# --------------------------------------------------------------------------- 2. RollingBlockRing

def _is_compressed_block(bdir: Path) -> bool:
    return any(bdir.rglob("*.npy.zst"))


def _decompress_zst_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None:
        subprocess.run([zstd_bin, "-d", "-q", "-f", str(src), "-o", str(dst)], check=True)
        return
    import zstandard as zstd  # type: ignore[import-not-found]
    with src.open("rb") as fi, dst.open("wb") as fo:
        zstd.ZstdDecompressor().copy_stream(fi, fo)


def unpack_block_zst(src_block: Path, dst_block: Path) -> Path:
    """Copy `src_block` into `dst_block` atomically and decompress `*.npy.zst` -> `*.npy`."""
    tmp = dst_block.with_name(f".unpack_{dst_block.name}_{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_block.rglob("*")):
        rel = item.relative_to(src_block)
        if item.is_dir():
            (tmp / rel).mkdir(parents=True, exist_ok=True)
            continue
        if rel.name == "_DONE.json":
            continue
        if item.name.endswith(".npy.zst"):
            out_npy = tmp / rel.with_name(item.name[:-4])  # strip .zst
            _decompress_zst_file(item, out_npy)
        else:
            out_f = tmp / rel
            out_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, out_f)
    shutil.rmtree(dst_block, ignore_errors=True)
    os.replace(tmp, dst_block)
    return dst_block


class RollingBlockRing:
    """Maintains an active window of `ring_blocks` uncompressed blocks on fast local storage.

    Compressed source blocks (`.npy.zst`) are unpacked into `<ring_dir>/gen_{g}/{name}` without
    modifying sources. Retired generations `< current_gen - 1` are pruned safely so worker
    processes still reading `current_gen - 1` never encounter unlinked mmap files.
    """

    def __init__(
        self,
        source: str | Path | list[str | Path],
        *,
        ring_dir: str | Path | None = None,
        ring_blocks: int = 12,
        seed: int = 14,
        decomp_workers: int = 4,
    ):
        self.source_blocks = discover_block_dirs(source)
        if not self.source_blocks:
            raise FileNotFoundError(f"no blocks found under {source!r}")
        self.ring_blocks = max(1, min(int(ring_blocks), len(self.source_blocks)))
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed + 77)
        self._own_tmp = ring_dir is None
        self.ring_dir = Path(ring_dir) if ring_dir is not None else Path(tempfile.mkdtemp(prefix="bc_v14_ring_"))
        self.ring_dir.mkdir(parents=True, exist_ok=True)
        self.active_manifest = self.ring_dir / "active.json"
        self.order = list(range(len(self.source_blocks)))
        if len(self.order) > 1:
            self.rng.shuffle(self.order)
        self.cursor = 0
        self.generation = 0
        self.current_dirs: list[Path] = []
        self._gen_history: dict[int, list[Path]] = {}
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(decomp_workers)))
        self._next_fut: tuple[int, Future[list[Path]]] | None = None

        self.current_dirs = self._materialize_generation(self.generation, self._take_sources())
        self._write_manifest()
        if len(self.source_blocks) > self.ring_blocks:
            self._schedule_next()

    def _take_sources(self) -> list[Path]:
        picked: list[Path] = []
        for _ in range(self.ring_blocks):
            if self.cursor >= len(self.order):
                self.rng.shuffle(self.order)
                self.cursor = 0
            picked.append(self.source_blocks[self.order[self.cursor]])
            self.cursor += 1
        return picked

    def _materialize_generation(self, gen: int, srcs: list[Path]) -> list[Path]:
        out_dirs: list[Path] = []
        created_unpacked: list[Path] = []
        gen_root = self.ring_dir / f"gen_{gen:05d}"
        for i, src in enumerate(srcs):
            if _is_compressed_block(src):
                dst = gen_root / f"{i:02d}_{src.name}"
                unpack_block_zst(src, dst)
                out_dirs.append(dst)
                created_unpacked.append(dst)
            else:
                out_dirs.append(src)
        if created_unpacked:
            self._gen_history[gen] = [gen_root]
        return out_dirs

    def _schedule_next(self) -> None:
        nxt_gen = self.generation + 1
        srcs = self._take_sources()
        self._next_fut = (nxt_gen, self._pool.submit(self._materialize_generation, nxt_gen, srcs))

    def _write_manifest(self) -> None:
        payload = {"generation": self.generation, "blocks": [str(p) for p in self.current_dirs]}
        tmp = self.active_manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.active_manifest)

    def rotate(self) -> int:
        """Advance to the next block ring generation and prune generations < gen - 1."""
        if len(self.source_blocks) <= self.ring_blocks and self._next_fut is None:
            return self.generation
        if self._next_fut is None:
            self._schedule_next()
        assert self._next_fut is not None
        nxt_gen, fut = self._next_fut
        self._next_fut = None
        self.current_dirs = fut.result()
        self.generation = nxt_gen
        self._write_manifest()
        # Keep gen - 1 alive while workers finish transitioning; delete <= gen - 2
        for old_gen in sorted(list(self._gen_history.keys())):
            if old_gen <= self.generation - 2:
                for p in self._gen_history.pop(old_gen, []):
                    shutil.rmtree(p, ignore_errors=True)
        if len(self.source_blocks) > self.ring_blocks:
            self._schedule_next()
        return self.generation

    def close(self) -> None:
        if self._next_fut is not None:
            try:
                self._next_fut[1].result(timeout=30)
            except Exception:
                pass
            self._next_fut = None
        self._pool.shutdown(wait=False)
        for dirs in self._gen_history.values():
            for p in dirs:
                shutil.rmtree(p, ignore_errors=True)
        self._gen_history.clear()
        if self._own_tmp:
            shutil.rmtree(self.ring_dir, ignore_errors=True)


# --------------------------------------------------------------------------- 3. Episode Assembly (with stores_v14)

def _stores_labels(block: Block, seed: int) -> dict[str, Any] | None:
    if getattr(block, "_stores_v14_lab", None) is False:
        return None
    cache = getattr(block, "_stores_v14_lab_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            block._stores_v14_lab_cache = cache
        except Exception:
            pass
    cache_key = (AS14.STORES_V14_VERSION, int(seed))
    if cache_key in cache:
        return cache[cache_key] or None

    root = getattr(block, "root", None)
    if root is None:
        cache[cache_key] = False
        return None
    sdir = Path(root) / "stores_v14"
    meta_p = sdir / "stores_v14.json"
    ldir = sdir / f"labels_k0_seed{int(seed)}"
    if not meta_p.is_file() or not ldir.is_dir():
        cache[cache_key] = False
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if not meta.get("complete") or meta.get("version") != AS14.STORES_V14_VERSION:
            cache[cache_key] = False
            return None
        meta_seed = meta.get("seed")
        if meta_seed is not None and int(meta_seed) != int(seed):
            cache[cache_key] = False
            return None
        out: dict[str, Any] = {}
        for k in _LAB_KEYS + ("combo_mask", "combo_continue", "combo_finish", "combo_return", "oki_value", "oki_ok", "cancel_branch"):
            fp = ldir / f"{k}.npy"
            if not fp.is_file():
                cache[cache_key] = False
                return None
            out[k] = np.load(fp, mmap_mode="r")
        bp = sdir / "bullet_cls_v14.npy"
        if not bp.is_file():
            cache[cache_key] = False
            return None
        out["bullet_cls"] = np.load(bp, mmap_mode="r")
        cache[cache_key] = out
        return out
    except Exception:
        cache[cache_key] = False
        return None


def assemble_episode_v14(
    block: Block,
    m: dict[str, Any],
    side: int,
    *,
    rng: np.random.Generator,
    seed: int = 14,
    sample_k: bool = True,
    sample_net_lag: bool = True,
    p_net_lag: float = 0.5,
    fixed_k: int | None = None,
    use_stores: bool = True,
) -> BC14.MatchEpisodeV14 | None:
    """Assemble one `(match, side)` into a `MatchEpisodeV14`, using `stores_v14` when present."""
    f0, f1 = int(m["frame_start"]), int(m["frame_end"])
    segs = playable_segments_from_cache(block.cache, f0, f1)
    if not segs:
        return None

    side = int(side)
    opp = 1 - side
    char = int(m[f"p{side + 1}_char"])
    k_probs = delay_v13.K_WEIGHTS / delay_v13.K_WEIGHTS.sum()
    if fixed_k is not None:
        ep_k = int(np.clip(int(fixed_k), 0, M14.K_MAX))
    elif sample_k:
        ep_k = int(rng.choice(M14.K_MAX + 1, p=k_probs))
    else:
        ep_k = 0

    st_lab = _stores_labels(block, seed) if use_stores else None
    no_card = int(T14.NO_CARD)
    s_off = int(AS14.CARD_STATIC_DIM)
    F_tot = int(block.n_frames)
    c = block.cache

    chunks_x: list[dict[str, np.ndarray]] = []
    chunks_tg: list[dict[str, np.ndarray]] = []
    for s_idx, (ss, se) in enumerate(segs):
        L_raw = int(se - ss)
        g0, g1 = f0 + int(ss), f0 + int(se)
        g_kx_end = min(g1 + 1, F_tot)
        n_lab = (g_kx_end - g0) - 1
        if L_raw < 4 or n_lab < 4:
            continue
        K_seg = min(ep_k, max(0, n_lab - 4))
        L = n_lab - K_seg

        if st_lab is not None:
            s1 = g0 + n_lab
            p8 = np.asarray(c.p_i8[g0:g_kx_end, side], dtype=np.int64)
            face_all = p8[:, 0]
            kx_all = p8[:, 2]
            ky_all = p8[:, 3]
            btns_all = p8[:, 4] & 0xFF
            intr_slice = np.asarray(st_lab["intr"][g0:s1, side], dtype=bool)
            lab0 = {
                "intent": np.asarray(st_lab["intent"][g0:s1, side], dtype=np.int64),
                "dir": np.asarray(st_lab["dir"][g0:s1, side], dtype=np.int64),
                "chord": np.asarray(st_lab["chord"][g0:s1, side], dtype=np.int64),
                "use_d": np.asarray(st_lab["use_d"][g0:s1, side], dtype=np.int64),
                "skill_bc": np.asarray(st_lab["skill_bc"][g0:s1, side], dtype=np.int64),
                "hold": np.asarray(st_lab["hold"][g0:s1, side], dtype=np.int64),
                "cmin": np.asarray(st_lab["cmin"][g0:s1, side], dtype=np.int64),
                "sup": np.asarray(st_lab["sup"][g0:s1, side], dtype=bool),
                "h_sup": np.asarray(st_lab["h_sup"][g0:s1, side], dtype=bool),
                "dir_onset_mask": np.asarray(st_lab["dir_onset_mask"][g0:s1, side], dtype=bool),
                "cancellable_window_mask": np.asarray(st_lab["cancellable_window_mask"][g0:s1, side], dtype=bool),
                "intr": intr_slice,
                "intr_v14_self": intr_slice,
                "g_opp": np.asarray(st_lab["g_opp"][g0:s1, side], dtype=np.int64),
                "ready": np.asarray(st_lab["ready"][g0:s1, side], dtype=bool),
                "kx": kx_all,
                "ky": ky_all,
                "btns": btns_all,
                "face": face_all,
            }
        else:
            lab0 = A14.build_labels_v14(block, f0, f1, side, ss, se, K=0, seed=seed)
            kx_all = np.asarray(lab0["kx"], dtype=np.int64)
            ky_all = np.asarray(lab0["ky"], dtype=np.int64)
            btns_all = np.asarray(lab0["btns"], dtype=np.int64)
            face_all = np.asarray(lab0["face"], dtype=np.int64)

        t_obs = np.arange(L, dtype=np.int64)
        g_me = (g0 + t_obs).astype(np.int64)
        if sample_net_lag and rng.random() < float(p_net_lag):
            lag_seq = delay_v13.net_lags(rng, 1, L)[0]
            eff_lag = np.minimum(lag_seq, t_obs)
            g_opp = (g_me - eff_lag).astype(np.int64)
            rd = (t_obs >= lag_seq)
        else:
            g_opp = np.asarray(lab0["g_opp"][:L], dtype=np.int64)
            rd = np.asarray(lab0["ready"][:L], dtype=bool)
        opp_prev_ok = (g_opp - 1) >= g0
        back = (g_me - g_opp).astype(np.int64)

        face_obs = face_all[:L]
        prev_face = np.concatenate((face_obs[:1], face_obs[:-1]))
        pend_keys = np.zeros((L, M14.K_MAX, 3), dtype=np.int64)
        if K_seg > 0:
            for q in range(K_seg):
                fq = t_obs + 1 + q
                pend_keys[:, q, 0] = kx_all[fq]
                pend_keys[:, q, 1] = ky_all[fq]
                pend_keys[:, q, 2] = btns_all[fq]

        xb = AS14.assemble_v14(
            block, g_me, np.full(L, side, np.int64), g_opp, rd,
            K=np.full(L, K_seg, dtype=np.int64),
            pend=pend_keys,
            opp_prev_ok=opp_prev_ok,
        )
        ext_ok_obs = np.asarray(xb.pop("ext_ok"), dtype=np.float32)
        xb["slow_evt"] = xb.get("slow_evt", np.zeros((L, 1), dtype=bool))
        act_me_obs = np.asarray(c.p_u16[g_me, side, 0], dtype=np.int64)
        xb["extra"] = BC14.build_gru_extra_v14(
            kx_all[:L], ky_all[:L], btns_all[:L], face_obs,
            ext_ok_obs, K_seg, back, prev_face=prev_face, act=act_me_obs,
        )
        shifted = BC14._shift_labels_once_for_k(lab0, K_seg, L)

        if st_lab is not None:
            g_obs_end = g0 + L
            act_o_obs = np.asarray(c.p_u16[g0:g_obs_end, opp, 0], dtype=np.int64)
            rb = np.asarray(st_lab["risk_bits"][g0:g_obs_end, side], dtype=np.uint8)
            risk = np.stack(((rb & 1) != 0, (rb & 2) != 0, (rb & 4) != 0), axis=-1).astype(np.float32)
            bullet = np.asarray(st_lab["bullet_cls"][g0:g_obs_end, side], dtype=np.int64)
            bullet_threat = (bullet >= 0) & (bullet <= 1) & ~((act_o_obs >= 300) & (act_o_obs < 700))
            act_seg_m = np.asarray(c.p_u16[g0:g1, side, 0], dtype=np.int64)
            be_pre = BC14.compute_be_pre_mask(act_seg_m, L_obs=L_raw)[K_seg : K_seg + L]
            if "combo_mask" in st_lab:
                combo_extra = dict(
                    combo_mask=np.asarray(st_lab["combo_mask"][g0:g_obs_end, side], dtype=bool),
                    combo_continue=np.asarray(st_lab["combo_continue"][g0:g_obs_end, side], dtype=np.int64),
                    combo_finish=np.asarray(st_lab["combo_finish"][g0:g_obs_end, side], dtype=np.int64),
                    combo_return=np.asarray(st_lab["combo_return"][g0:g_obs_end, side], dtype=np.float32),
                    oki_value=np.asarray(st_lab["oki_value"][g0:g_obs_end, side], dtype=np.float32),
                    oki_ok=np.asarray(st_lab["oki_ok"][g0:g_obs_end, side], dtype=bool),
                    cancel_branch=np.asarray(st_lab["cancel_branch"][g0:g_obs_end, side], dtype=np.int64),
                )
            else:
                combo_extra = BC14.combo_aux_targets_from_block(block, g0, g1, side, L, f1=f1)
            aux_tg = dict(
                opp8=np.asarray(st_lab["opp8"][g0:g_obs_end, side], dtype=np.int64),
                opp15=np.asarray(st_lab["opp15"][g0:g_obs_end, side], dtype=np.int64),
                risk=risk,
                risk_ok=(rb & 0x80) != 0,
                hp60=np.asarray(st_lab["hp60"][g0:g_obs_end, side], dtype=np.float32),
                hp60_ok=np.asarray(st_lab["hp60_ok"][g0:g_obs_end, side], dtype=bool),
                bullet=bullet,
                bullet_threat=bullet_threat,
                be_pre=be_pre,
                **combo_extra,
            )
        else:
            aux_tg = BC14._compute_segment_aux_targets(block, g0, g1, side, L, AS14, K_shift=K_seg)

        cs = xb["card_slots"]
        slot_raw_valid = cs[:, :, s_off + 0] > 0.5
        slot_mv_masked = cs[:, :, s_off + 12] > 0.5
        slot_vis_valid = slot_raw_valid & (~slot_mv_masked)
        usable_now = cs[:, :, s_off + 13] > 0.5
        card_ready = AS14.usable_front_at_v14(block, g_me + K_seg, side) if K_seg > 0 else usable_now[:, 0]

        me_cards_seg = np.asarray(c.p_cards[g0:g1, side], dtype=np.int64)
        op_cards_seg = np.asarray(c.p_cards[g0:g1, opp], dtype=np.int64)
        op_ref_idx = np.clip(g_opp - g0, 0, L_raw - 1)
        my_dep, my_kn = BC14._card_departure_horizons(me_cards_seg, t_obs, no_card, (10, 30, 60))
        op_dep, op_kn = BC14._card_departure_horizons(op_cards_seg, op_ref_idx, no_card, (10, 30, 60))

        ch0 = np.concatenate((my_dep[30], op_dep[30]), axis=1)
        my_ch1, m1_my = BC14.align_my_cast_legality_for_k(
            block, g_me, side, K_seg, cs, me_cards_seg, t_obs,
            shifted["intent"], card_ready, s_off,
        )
        op_ch1 = op_dep[10] & usable_now[:, 5:10]
        ch1 = np.concatenate((my_ch1, op_ch1), axis=1)
        ch2 = np.concatenate((my_dep[60], op_dep[60]), axis=1)
        card_leg = np.stack((ch0, ch1, ch2), axis=-1).astype(np.float32)

        m0 = slot_vis_valid & np.concatenate((my_kn[30], op_kn[30]), axis=1)
        m1 = slot_vis_valid & np.concatenate((m1_my, op_kn[10]), axis=1)
        m2 = slot_vis_valid & np.concatenate((my_kn[60], op_kn[60]), axis=1)
        card_leg_mask = np.stack((m0, m1, m2), axis=-1)

        r_reset = np.zeros(L, dtype=bool)
        r_reset[0] = (s_idx > 0)
        m_reset = np.zeros(L, dtype=bool)
        m_reset[0] = (s_idx == 0)
        applied_w = np.asarray(c.frame_meta[g_me, 0], dtype=np.int64)

        tg_seg = dict(
            sup=shifted["sup"],
            h_sup=shifted["h_sup"],
            intent=shifted["intent"],
            dir=shifted["dir"],
            prev_dir=shifted["prev_dir"],
            chord=shifted["chord"],
            use_d=shifted["use_d"],
            skill_bc=shifted["skill_bc"],
            hold=shifted["hold"],
            cmin=shifted["cmin"],
            dir_onset_mask=shifted["dir_onset_mask"],
            cancellable_window_mask=shifted["cancellable_window_mask"],
            card_ready=card_ready,
            card_legality=card_leg,
            card_legality_mask=card_leg_mask,
            card_slot_valid=slot_vis_valid,
            round_reset=r_reset,
            match_reset=m_reset,
            char=np.full(L, char, dtype=np.int64),
            applied_weather=applied_w,
            **aux_tg,
        )
        chunks_x.append(xb)
        chunks_tg.append(tg_seg)

    if not chunks_x:
        return None
    x_cat = {k: np.concatenate([ck[k] for ck in chunks_x], axis=0) for k in chunks_x[0]}
    tg_cat = {k: np.concatenate([ck[k] for ck in chunks_tg], axis=0) for k in chunks_tg[0]}
    won_side: bool | None = None
    if f1 > f0:
        p1w_end = int(c.frame_meta[f1 - 1, 7])
        p2w_end = int(c.frame_meta[f1 - 1, 8])
        if p1w_end != p2w_end:
            won_side = (p1w_end > p2w_end) if side == 0 else (p2w_end > p1w_end)
    return BC14.MatchEpisodeV14(
        match_id=f"{m['stem']}:s{side}",
        char=char,
        side=side,
        p1_pid=int(m.get("p1_pid", 0) or 0),
        p2_pid=int(m.get("p2_pid", 0) or 0),
        elo=float(m.get("elo") or 1800.0),
        won=won_side,
        x_seq=x_cat,
        tg_seq=tg_cat,
    )


# --------------------------------------------------------------------------- 4. Streaming Worker & Loader

class _SlotSource:
    """Maintains current open ring blocks and samples train episodes with PID-disjoint filtering."""

    def __init__(
        self,
        active_manifest: Path,
        *,
        val_frac: float,
        split_seed: int,
        sample_seed: int,
        split_manifest: str | Path | dict[str, Any] | None = None,
        training: bool = True,
        sample_k: bool = True,
        sample_net_lag: bool = True,
    ):
        self.active_manifest = Path(active_manifest)
        self.val_frac = float(val_frac)
        self.split_seed = int(split_seed)
        if isinstance(split_manifest, dict):
            self._split_manifest: dict[str, Any] | None = split_manifest
        elif split_manifest is not None:
            self._split_manifest = load_split_manifest(split_manifest)
        else:
            self._split_manifest = None
        self.rng = np.random.default_rng(int(sample_seed))
        self.training = bool(training)
        self.sample_k = bool(sample_k)
        self.sample_net_lag = bool(sample_net_lag)
        self.generation = -1
        self.blocks: list[Block] = []
        self.pool: list[tuple[int, dict[str, Any], int]] = []
        self.probs: np.ndarray = np.ones(1, dtype=np.float64)
        self.weights: np.ndarray = np.ones(1, dtype=np.float64)
        self.refresh(force=True)

    def refresh(self, *, force: bool = False) -> bool:
        data = json.loads(self.active_manifest.read_text(encoding="utf-8"))
        gen = int(data["generation"])
        if not force and gen == self.generation:
            return False
        new_blocks = [Block(p, mmap=True) for p in data["blocks"]]
        want_role = "train" if self.training else "val"
        candidates: list[tuple[int, dict[str, Any], int]] = []
        meta_rows: list[dict[str, Any]] = []
        for bi, blk in enumerate(new_blocks):
            for m in blk.matches:
                role = match_split_role(
                    m, split_manifest=self._split_manifest, val_frac=self.val_frac, seed=self.split_seed,
                )
                if role != want_role:
                    continue
                f0, f1 = int(m["frame_start"]), int(m["frame_end"])
                if f1 <= f0:
                    continue
                p1w = int(blk.cache.frame_meta[f1 - 1, 7])
                p2w = int(blk.cache.frame_meta[f1 - 1, 8])
                elo = float(m.get("elo") or 1800.0)
                p1_pid = int(m.get("p1_pid", 0) or 0)
                p2_pid = int(m.get("p2_pid", 0) or 0)
                for side in (0, 1):
                    won: bool | None = None
                    if p1w != p2w:
                        won = (p1w > p2w) if side == 0 else (p2w > p1w)
                    candidates.append((bi, m, side))
                    meta_rows.append(dict(side=side, p1_pid=p1_pid, p2_pid=p2_pid, elo=elo, won=won))
        if not candidates:
            raise RuntimeError(
                f"_SlotSource.refresh(training={self.training}, want_role={want_role}) found 0 eligible matches "
                f"in ring gen={gen} ({len(new_blocks)} blocks); refusing silent train/val fallback"
            )

        self.blocks = new_blocks
        self.pool = candidates
        self.weights = BC14.compute_sample_weights(meta_rows, normalize=True)
        self.probs = self.weights / max(self.weights.sum(), 1e-12)
        self.generation = gen
        return True

    def draw_episode(self) -> BC14.MatchEpisodeV14:
        for _ in range(64):
            idx = int(self.rng.choice(len(self.pool), p=self.probs)) if self.training else int(self.rng.integers(0, len(self.pool)))
            bi, m, side = self.pool[idx]
            ep = assemble_episode_v14(
                self.blocks[bi],
                m,
                side,
                rng=self.rng,
                seed=self.split_seed,
                sample_k=self.sample_k,
                sample_net_lag=self.sample_net_lag,
            )
            if ep is not None and int(ep.x_seq["self"].shape[0]) >= 4:
                return ep
        raise RuntimeError("StreamChunkLoader failed to draw non-empty episode after 64 attempts")


class _WorkerSlotStepper:
    """Runs `B_w` persistent match slots cleanly (used either in-process or in a worker process)."""

    def __init__(
        self,
        source: _SlotSource,
        *,
        slots_count: int,
        chunk: int,
        seed: int,
        training: bool = True,
        weather_w: tuple[float, float] = (BC14.WEATHER_HI, BC14.WEATHER_OTHER),
        bullet_w: float = BC14.BULLET_OVERSAMPLE,
        oversample_cap: float = BC14.OVERSAMPLE_CAP,
        copycat: tuple[float, float] = (BC14.COPYCAT_COVER, BC14.COPYCAT_SPAN),
        ext_drop: float = BC14.EXT_DROP_PROB,
    ):
        self.source = source
        self.B = int(slots_count)
        self.chunk = int(chunk)
        self.rng = np.random.default_rng(int(seed))
        self.training = bool(training)
        self.weather_w = weather_w if training else None
        self.bullet_w = float(bullet_w) if (training and bullet_w != 1.0) else None
        self.oversample_cap = float(oversample_cap)
        self.copycat = copycat if training else None
        self.ext_drop = float(ext_drop) if training else 0.0
        try:
            from .assemble_v13 import PEND_SLOT_MASK
            self._pend_slot_mask: np.ndarray | None = np.asarray(PEND_SLOT_MASK, dtype=bool)
        except Exception:
            self._pend_slot_mask = None

        self.slots: list[dict[str, Any]] = []
        for b in range(self.B):
            ep = self.source.draw_episode()
            L = int(ep.x_seq["self"].shape[0])
            pos = 0
            if self.training and self.B > 1 and b > 0:
                max_pos = max(0, L - 2 * self.chunk)
                if max_pos > 0:
                    pos = min(max_pos, max(1, (b * max_pos) // self.B))
                elif L > self.chunk:
                    pos = min(L - self.chunk, max(1, (b * (L - self.chunk)) // self.B))
            self.slots.append(dict(ep=ep, pos=pos, is_new_match=True))

    def next_chunk(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
        self.source.refresh(force=False)
        Tn, B = self.chunk, self.B
        ref = self.slots[0]["ep"]
        x_out = {k: np.zeros((Tn, B, *v.shape[1:]), dtype=v.dtype) for k, v in ref.x_seq.items()}
        tg_out = {k: np.zeros((Tn, B, *v.shape[1:]), dtype=v.dtype) for k, v in ref.tg_seq.items()}
        sw = np.ones((Tn, B), dtype=np.float32)
        reset_slot = np.zeros(B, dtype=bool)

        for b in range(B):
            sl = self.slots[b]
            ep: BC14.MatchEpisodeV14 = sl["ep"]
            L = int(ep.x_seq["self"].shape[0])
            pos = int(sl["pos"])
            if pos >= L:
                ep = self.source.draw_episode()
                L = int(ep.x_seq["self"].shape[0])
                pos = 0
                sl["ep"] = ep
                sl["pos"] = 0
                sl["is_new_match"] = True

            if sl["is_new_match"]:
                reset_slot[b] = True

            end = min(pos + Tn, L)
            n_copy = end - pos
            for k, arr in ep.x_seq.items():
                x_out[k][:n_copy, b] = arr[pos:end]
            for k, arr in ep.tg_seq.items():
                tg_out[k][:n_copy, b] = arr[pos:end]

            w = np.ones(n_copy, dtype=np.float32)
            if self.weather_w is not None:
                wa = np.asarray(ep.tg_seq["applied_weather"][pos:end], dtype=np.int64)
                wd = np.asarray(ep.x_seq["weather_ids"][pos:end, 1], dtype=np.int64) - 1
                w *= BC14.weather_weight_v14(wa, wd, hi=self.weather_w[0], other=self.weather_w[1])
            if self.bullet_w is not None:
                bt = np.asarray(ep.tg_seq["bullet_threat"][pos:end], dtype=bool)
                w *= np.where(bt, self.bullet_w, 1.0).astype(np.float32)
            if self.training and "be_pre" in ep.tg_seq:
                bp = np.asarray(ep.tg_seq["be_pre"][pos:end], dtype=bool)
                if bp.any():
                    w *= np.where(bp, BC14.BE_SEQ_OVERSAMPLE, 1.0).astype(np.float32)
            sw[:n_copy, b] = np.minimum(w, self.oversample_cap)
            tg_out["match_reset"][0, b] = bool(sl["is_new_match"])

            if self.copycat is not None and "extra" in x_out:
                cm = BC13.copycat_spans(Tn, self.copycat, int(self.rng.integers(0, 1 << 31)))
                if cm.any():
                    x_out["extra"][cm, b, :15] = 0.0
                    if "pend" in x_out and self._pend_slot_mask is not None:
                        mk = cm & (x_out["extra"][:, b, M14.EXTRA_K0] < 0.5)
                        if mk.any() and x_out["pend"].shape[-1] == len(self._pend_slot_mask):
                            x_out["pend"][np.ix_(mk, [b], self._pend_slot_mask)] = 0.0

            if self.ext_drop > 0.0 and self.rng.random() < self.ext_drop:
                if "extra" in x_out and x_out["extra"].shape[-1] > 15:
                    x_out["extra"][:, b, 15] = 0.0
                for ok_k in ("obj_e", "obj_b"):
                    if ok_k in x_out:
                        x_out[ok_k][:, b] = 0.0
                for ok_k in ("obj_e_act", "obj_b_act"):
                    if ok_k in x_out:
                        x_out[ok_k][:, b] = 0
                for ok_k in ("obj_e_mask", "obj_b_mask"):
                    if ok_k in x_out:
                        x_out[ok_k][:, b] = False

            if n_copy < Tn:
                sw[n_copy:, b] = 0.0
                tg_out["sup"][n_copy:, b] = False
                for bk in ("h_sup", "risk_ok", "hp60_ok", "card_slot_valid", "card_legality_mask", "combo_mask", "oki_ok"):
                    if bk in tg_out:
                        tg_out[bk][n_copy:, b] = False
                for ik in ("bullet", "opp8", "opp15", "combo_continue", "combo_finish", "cancel_branch"):
                    if ik in tg_out:
                        tg_out[ik][n_copy:, b] = -1
                sl["pos"] = L
                sl["is_new_match"] = True
            else:
                sl["pos"] = end
                sl["is_new_match"] = False

        return x_out, tg_out, sw, reset_slot


def _worker_main(
    worker_id: int,
    active_manifest: str,
    slots_count: int,
    chunk: int,
    val_frac: float,
    split_seed: int,
    out_q: Any,
    stop_ev: Any,
    sample_k: bool,
    sample_net_lag: bool,
    split_manifest_path: str | None = None,
) -> None:
    src = _SlotSource(
        Path(active_manifest),
        val_frac=val_frac,
        split_seed=split_seed,
        sample_seed=split_seed + 1009 * (worker_id + 1),
        split_manifest=split_manifest_path,
        training=True,
        sample_k=sample_k,
        sample_net_lag=sample_net_lag,
    )
    stepper = _WorkerSlotStepper(
        src,
        slots_count=slots_count,
        chunk=chunk,
        seed=split_seed + 4099 * (worker_id + 1),
        training=True,
    )
    while not stop_ev.is_set():
        item = stepper.next_chunk()
        while not stop_ev.is_set():
            try:
                out_q.put(item, timeout=0.5)
                break
            except queue.Full:
                continue


class StreamChunkLoader:
    """Prefetching multiprocess streaming batcher with locked per-slot `(h_fast, h_slow)` state."""

    def __init__(
        self,
        active_manifest: str | Path,
        *,
        batch_size: int,
        chunk: int = BC14.CHUNK_BC_V14,
        d_fast: int = M14.D,
        d_slow: int = M14.D_SLOW,
        num_workers: int = 4,
        val_frac: float = 0.05,
        split_manifest: str | Path | None = None,
        seed: int = 14,
        prefetch_per_worker: int = 3,
        sample_k: bool = True,
        sample_net_lag: bool = True,
    ):
        self.B = int(batch_size)
        self.chunk = int(chunk)
        self.d_fast = int(d_fast)
        self.d_slow = int(d_slow)
        self.num_workers = max(0, min(int(num_workers), self.B))
        self.h_fast = torch.zeros(self.B, self.d_fast, dtype=torch.float32)
        self.h_slow = torch.zeros(self.B, self.d_slow, dtype=torch.float32)

        self._local_stepper: _WorkerSlotStepper | None = None
        self._procs: list[Any] = []
        self._queues: list[Any] = []
        self._stop_ev: Any = None
        sm_str = str(split_manifest["path"]) if isinstance(split_manifest, dict) else (str(split_manifest) if split_manifest is not None else None)

        if self.num_workers == 0:
            src = _SlotSource(
                Path(active_manifest),
                val_frac=val_frac,
                split_seed=seed,
                sample_seed=seed + 101,
                split_manifest=split_manifest,
                training=True,
                sample_k=sample_k,
                sample_net_lag=sample_net_lag,
            )
            self._local_stepper = _WorkerSlotStepper(
                src, slots_count=self.B, chunk=self.chunk, seed=seed + 202, training=True,
            )
        else:
            ctx = mp.get_context("spawn")
            self._stop_ev = ctx.Event()
            base_w, rem = divmod(self.B, self.num_workers)
            for wi in range(self.num_workers):
                cnt = base_w + (1 if wi < rem else 0)
                q = ctx.Queue(maxsize=max(2, int(prefetch_per_worker)))
                pr = ctx.Process(
                    target=_worker_main,
                    args=(
                        wi, str(active_manifest), cnt, self.chunk,
                        val_frac, seed, q, self._stop_ev, sample_k, sample_net_lag, sm_str,
                    ),
                    daemon=True,
                )
                pr.start()
                self._queues.append(q)
                self._procs.append(pr)

    def next_batch(
        self, device: str | torch.device = "cpu"
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = torch.device(device)
        if self._local_stepper is not None:
            x_np, tg_np, sw_np, reset_slot = self._local_stepper.next_chunk()
        else:
            parts = []
            for wi, q in enumerate(self._queues):
                while True:
                    try:
                        parts.append(q.get(timeout=2.0))
                        break
                    except queue.Empty:
                        if not self._procs[wi].is_alive():
                            raise RuntimeError(f"StreamChunkLoader worker {wi} exited unexpectedly (rc={self._procs[wi].exitcode})")
            x_np = {k: np.concatenate([p[0][k] for p in parts], axis=1) for k in parts[0][0]}
            tg_np = {k: np.concatenate([p[1][k] for p in parts], axis=1) for k in parts[0][1]}
            sw_np = np.concatenate([p[2] for p in parts], axis=1)
            reset_slot = np.concatenate([p[3] for p in parts], axis=0)

        h_fast0 = self.h_fast.clone()
        h_slow0 = self.h_slow.clone()
        if reset_slot.any():
            rm = torch.as_tensor(reset_slot, dtype=torch.bool)
            h_fast0[rm] = 0.0
            h_slow0[rm] = 0.0

        nb = dev.type == "cuda"
        if nb:
            x_t = {k: torch.from_numpy(v).pin_memory().to(dev, non_blocking=True) for k, v in x_np.items()}
            tg_t = {k: torch.from_numpy(v).pin_memory().to(dev, non_blocking=True) for k, v in tg_np.items()}
            sw_t = torch.from_numpy(sw_np).pin_memory().to(dev, non_blocking=True)
            hf0_t = h_fast0.pin_memory().to(dev, non_blocking=True)
            hs0_t = h_slow0.pin_memory().to(dev, non_blocking=True)
        else:
            x_t = {k: torch.from_numpy(v) for k, v in x_np.items()}
            tg_t = {k: torch.from_numpy(v) for k, v in tg_np.items()}
            sw_t = torch.from_numpy(sw_np)
            hf0_t = h_fast0
            hs0_t = h_slow0
        return x_t, tg_t, hf0_t, hs0_t, sw_t

    def commit_hidden(self, h_fast_T: torch.Tensor, h_slow_T: torch.Tensor) -> None:
        self.h_fast = h_fast_T.detach().to("cpu", dtype=torch.float32)
        self.h_slow = h_slow_T.detach().to("cpu", dtype=torch.float32)

    def close(self) -> None:
        if self._stop_ev is not None:
            self._stop_ev.set()
        for q in self._queues:
            while True:
                try:
                    q.get_nowait()
                except Exception:
                    break
        for p in self._procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
        self._procs.clear()
        self._queues.clear()


# --------------------------------------------------------------------------- 5. Validation Helpers & Preemption-Safe Training

def collect_val_episodes(
    ring: RollingBlockRing,
    *,
    max_episodes: int = 64,
    val_frac: float = 0.05,
    split_manifest: dict[str, Any] | str | Path | None = None,
    val_block_dirs: list[Path] | None = None,
    seed: int = 14,
) -> list[BC14.MatchEpisodeV14]:
    """Assemble held-out PID-disjoint val episodes strictly from `'val'` matches (zero train fallback)."""
    sm = (
        load_split_manifest(split_manifest)
        if isinstance(split_manifest, (str, Path))
        else split_manifest
    )
    if val_block_dirs is None and sm is None and float(val_frac) <= 0.0:
        return []
    rng = np.random.default_rng(int(seed) + 999)
    eps: list[BC14.MatchEpisodeV14] = []
    scan_dirs = val_block_dirs if val_block_dirs is not None else ring.current_dirs
    for bdir in scan_dirs:
        blk = Block(bdir, mmap=True)
        for m in blk.matches:
            role = match_split_role(m, split_manifest=sm, val_frac=val_frac, seed=seed)
            if role != "val":
                continue
            for side in (0, 1):
                ep = assemble_episode_v14(blk, m, side, rng=rng, seed=seed)
                if ep is not None and int(ep.x_seq["self"].shape[0]) >= 4:
                    # Prefer replay bytes over file aliases for calibration vs holdout.
                    if m.get("sha256") or m.get("rep_sha256"):
                        ep.match_id = str(m.get("sha256") or m["rep_sha256"]).lower() + f":s{side}"
                    eps.append(ep)
                    if len(eps) >= int(max_episodes):
                        return eps
    if not eps:
        raise RuntimeError(
            f"collect_val_episodes found 0 valid 'val' episodes across {len(scan_dirs)} block(s); "
            "refusing fallback to training matches"
        )
    return eps


def evaluate_val(
    net: M14.PolicyV14,
    val_episodes: list[BC14.MatchEpisodeV14],
    *,
    batch_size: int,
    chunk: int,
    n_batches: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, Any], list[tuple[Any, ...]]]:
    """Evaluate average validation metrics + dir_change_rate gate + buffered batches for calibration."""
    if not val_episodes:
        return {}, {}, []
    net.eval()
    vb = BC14.MatchStreamBatcher(
        val_episodes,
        batch_size=min(int(batch_size), len(val_episodes)),
        chunk=chunk,
        d_fast=net.d,
        d_slow=net.d_slow,
        seed=seed + 999,
        training=False,
    )
    sums: dict[str, float] = {}
    dir_logits_all, prev_d_all, d_mask_all = [], [], []
    cached_batches: list[tuple[Any, ...]] = []
    with torch.no_grad():
        for bi in range(max(1, int(n_batches))):
            vx, vtg, vhf, vhs, _ = vb.next_batch(device=device)
            if bi < 16:
                cached_batches.append((
                    {k: v.cpu() for k, v in vx.items()},
                    {k: v.cpu() for k, v in vtg.items()},
                    vhf.cpu(),
                    vhs.cpu(),
                ))
            _, m, hf_t, hs_t = BC14.compute_bc_v14_loss(net, vx, vtg, h_fast0=vhf, h_slow0=vhs, onset_weight=1.0)
            vb.commit_hidden(hf_t, hs_t)
            for k, val in m.items():
                sums[k] = sums.get(k, 0.0) + float(val)

            feat, _, _, _, _ = net.forward_chunk(
                vx, h_fast0=vhf, h_slow0=vhs,
                round_resets=vtg.get("round_reset"), match_resets=vtg.get("match_reset"),
            )
            dl = net.dir_logits(
                feat.reshape(-1, feat.shape[-1]),
                vtg["intent"].reshape(-1),
                char_idx=vx["ids"].reshape(-1, 4)[:, 2],
            )
            dir_logits_all.append(dl.cpu())
            pd = vtg["prev_dir"].reshape(-1) if "prev_dir" in vtg else torch.zeros(dl.shape[0], dtype=torch.long)
            prev_d_all.append(pd.cpu())
            dm = vtg["sup"].reshape(-1).bool() & (vtg["intent"].reshape(-1) == M14.DIRECT_INTENT)
            d_mask_all.append(dm.cpu())

    n_b = max(1, int(n_batches))
    avg = {k: v / n_b for k, v in sums.items()}
    gate = BC14.validate_dir_change_rate_gate(
        torch.cat(dir_logits_all, dim=0),
        torch.cat(prev_d_all, dim=0),
        active_mask=torch.cat(d_mask_all, dim=0),
        mode="both",
        seed=seed + 999,
    )
    net.train()
    return avg, gate, cached_batches


def _atomic_save_ckpt(
    path: Path,
    net: M14.PolicyV14,
    *,
    config: dict[str, Any],
    extra: dict[str, Any],
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    P14.save_v14_checkpoint(tmp, net, config=config, extra=extra)
    os.replace(tmp, path)


def _prepare_static_val_blocks(
    val_src_dirs: list[Path],
    val_cache_dir: Path,
) -> tuple[list[Path], bool]:
    """Unpack any compressed static val blocks once so held-out validation never rotates."""
    out: list[Path] = []
    unpacked_any = False
    for i, src in enumerate(val_src_dirs):
        if _is_compressed_block(src):
            dst = val_cache_dir / f"{i:02d}_{src.name}"
            unpack_block_zst(src, dst)
            out.append(dst)
            unpacked_any = True
        else:
            out.append(src)
    return out, unpacked_any


def train_bc_v14_stream(
    *,
    blocks_dir: str | Path | list[str | Path],
    out_dir: str | Path,
    val_blocks_dir: str | Path | list[str | Path] | None = None,
    split_manifest: str | Path | None = None,
    ring_dir: str | Path | None = None,
    ring_blocks: int = 12,
    rotate_every: int = 500,
    steps: int = 130_000,
    batch_size: int = 64,
    chunk: int = BC14.CHUNK_BC_V14,
    num_workers: int = 8,
    lr: float = 3e-4,
    warmup: int = 2000,
    min_lr: float = 1e-5,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    h_dropout: float = 0.25,
    base_onset_weight: float = BC14.MAX_ONSET_WEIGHT,
    bf16: bool = False,
    compile_model: bool = False,
    resume: bool = False,
    save_every: int = 1000,
    save_minutes: float = 15.0,
    val_every: int = 2000,
    val_batches: int = 40,
    val_frac: float = 0.05,
    seed: int = 14,
    calibrate_final: bool = True,
    d: int | None = None,
    ff: int | None = None,
    d_fuse: int | None = None,
    d_slow: int | None = None,
    d_skip: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Run Config C BC v14 streaming pretraining with atomic preemption-safe checkpointing."""
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))

    net_kwargs: dict[str, Any] = {}
    if d is not None:
        net_kwargs["d"] = int(d)
    if ff is not None:
        net_kwargs["ff"] = int(ff)
    if d_fuse is not None:
        net_kwargs["d_fuse"] = int(d_fuse)
    if d_slow is not None:
        net_kwargs["d_slow"] = int(d_slow)
    if d_skip is not None:
        net_kwargs["d_skip"] = int(d_skip)
    net = M14.PolicyV14(**net_kwargs).to(dev)

    decay_p, no_decay_p = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and "emb" not in name:
            decay_p.append(p)
        else:
            no_decay_p.append(p)
    fused_ok = (dev.type == "cuda")
    opt = torch.optim.AdamW(
        [
            dict(params=decay_p, weight_decay=float(weight_decay)),
            dict(params=no_decay_p, weight_decay=0.0),
        ],
        lr=float(lr),
        betas=(0.9, 0.95),
        **(dict(fused=True) if fused_ok else {}),
    )

    step = 0
    best_val_loss = float("inf")
    latest_path = out / "latest.pt"
    if resume and latest_path.is_file():
        ck = torch.load(latest_path, map_location=dev, weights_only=False)
        sd_clean = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
        net.load_state_dict(sd_clean)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step = int(ck.get("step", 0))
        best_val_loss = float(ck.get("best_val_loss", float("inf")))
        if "torch_rng" in ck:
            torch.set_rng_state(ck["torch_rng"].cpu())
        print(json.dumps({"resumed_step": step, "best_val_loss": best_val_loss}), flush=True)

    if compile_model and dev.type == "cuda":
        try:
            net.compile(mode="default")
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"compile_fallback": repr(exc)}), flush=True)

    run_cfg = dict(
        steps=int(steps), batch_size=int(batch_size), chunk=int(chunk),
        lr=float(lr), warmup=int(warmup), min_lr=float(min_lr),
        weight_decay=float(weight_decay), grad_clip=float(grad_clip),
        h_dropout=float(h_dropout), base_onset_weight=float(base_onset_weight),
        bf16=bool(bf16), compile_model=bool(compile_model), seed=int(seed),
        split_manifest=str(split_manifest) if split_manifest is not None else None,
    )

    all_block_dirs = discover_block_dirs(blocks_dir)
    if val_blocks_dir is not None:
        val_src_dirs = discover_block_dirs(val_blocks_dir)
        val_resolved = {p.resolve() for p in val_src_dirs}
        train_src_dirs = [p for p in all_block_dirs if p.resolve() not in val_resolved]
    else:
        named_val = [p for p in all_block_dirs if p.name.startswith("val_")]
        named_train = [p for p in all_block_dirs if not p.name.startswith("val_")]
        if named_val and named_train:
            val_src_dirs = named_val
            train_src_dirs = named_train
        else:
            val_src_dirs = []
            train_src_dirs = all_block_dirs
    if not train_src_dirs:
        raise FileNotFoundError(f"no training blocks remained after separating val blocks from {blocks_dir!r}")

    sm_obj = load_split_manifest(split_manifest) if split_manifest is not None else None
    ring = RollingBlockRing(
        train_src_dirs,
        ring_dir=ring_dir,
        ring_blocks=ring_blocks,
        seed=seed,
    )
    static_val_dir = ring.ring_dir / "val_static"
    static_val_dirs, unpacked_static_val = (
        _prepare_static_val_blocks(val_src_dirs, static_val_dir) if val_src_dirs else ([], False)
    )
    loader = StreamChunkLoader(
        ring.active_manifest,
        batch_size=batch_size,
        chunk=chunk,
        d_fast=net.d,
        d_slow=net.d_slow,
        num_workers=num_workers,
        val_frac=val_frac,
        split_manifest=split_manifest,
        seed=seed,
    )

    use_bf16 = bool(bf16 and dev.type == "cuda")
    metrics_f = (out / "metrics.jsonl").open("a", encoding="utf-8")
    t_save = time.monotonic()
    t0 = time.monotonic()
    last_metrics: dict[str, float] = {}
    last_val: dict[str, float] = {}
    last_gate: dict[str, Any] = {}
    val_eps: list[BC14.MatchEpisodeV14] = []
    gate_eps: list[BC14.MatchEpisodeV14] = []

    def load_validation_split():
        # Reserve the holdout before best-model selection, not just before
        # calibration. Never evaluate these episodes via a resampling batcher.
        return BC14.split_postgate_episodes(collect_val_episodes(
            ring, max_episodes=max(batch_size, 64), val_frac=val_frac,
            split_manifest=sm_obj, val_block_dirs=static_val_dirs or None, seed=seed,
        ))

    try:
        net.train()
        with BC13.sdpa_context("no-cudnn", dev, batch=batch_size):
            while step < int(steps):
                x, tg, hf0, hs0, sw = loader.next_batch(device=dev)
                B = int(x["self"].shape[1])

                ow = BC14.annealed_onset_weight(step, int(steps), base_onset_weight)
                cur_lr = BC13.lr_at(step, int(steps), base=lr, final=min_lr, warm=min(int(warmup), max(1, int(steps))))
                for gp in opt.param_groups:
                    gp["lr"] = cur_lr

                h_drop = None
                if h_dropout > 0.0:
                    g = torch.Generator().manual_seed(int(seed) * 1000003 + int(step))
                    h_drop = (torch.rand(B, generator=g) < float(h_dropout)).to(dev)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss, m, hf_T, hs_T = BC14.compute_bc_v14_loss(
                        net, x, tg,
                        h_fast0=hf0, h_slow0=hs0, h_drop=h_drop,
                        onset_weight=ow, sample_weights=sw,
                    )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), float(grad_clip)))
                opt.step()
                loader.commit_hidden(hf_T, hs_T)

                m["grad_norm"] = gn
                m["lr"] = float(cur_lr)
                m["step"] = float(step)
                last_metrics = m

                if not np.isfinite(m["total"]):
                    raise RuntimeError(f"Non-finite BC v14 loss at step {step}: {m}")

                step += 1

                if rotate_every > 0 and (step % int(rotate_every) == 0) and step < int(steps):
                    ring.rotate()

                if step % 20 == 0 or step == int(steps):
                    dt = max(time.monotonic() - t0, 1e-6)
                    rec = dict(m, ring_gen=ring.generation, steps_per_s=round(step / dt, 3))
                    metrics_f.write(json.dumps(rec) + "\n")
                    metrics_f.flush()
                    if step % 100 == 0 or step == int(steps):
                        print(json.dumps(rec), flush=True)

                due_save = (save_every > 0 and (step % int(save_every) == 0)) or (
                    save_minutes > 0 and (time.monotonic() - t_save) >= save_minutes * 60.0
                )
                if due_save and step < int(steps):
                    _atomic_save_ckpt(
                        latest_path, net, config=run_cfg,
                        extra=dict(opt=opt.state_dict(), step=step, best_val_loss=best_val_loss, torch_rng=torch.get_rng_state()),
                    )
                    if save_every > 0 and (step % int(save_every) == 0):
                        _atomic_save_ckpt(
                            out / f"step_{step:06d}.pt", net, config=run_cfg,
                            extra=dict(step=step, best_val_loss=best_val_loss),
                        )
                    t_save = time.monotonic()

                if val_every > 0 and (step % int(val_every) == 0) and step < int(steps):
                    if not val_eps:
                        val_eps, gate_eps = load_validation_split()
                    last_val, last_gate, _ = evaluate_val(
                        net, val_eps, batch_size=batch_size, chunk=chunk,
                        n_batches=val_batches, seed=seed, device=dev,
                    )
                    metrics_f.write(json.dumps({"step": step, "val": last_val, "gate": last_gate}) + "\n")
                    metrics_f.flush()
                    vtot = float(last_val.get("total", float("inf")))
                    if vtot < best_val_loss:
                        best_val_loss = vtot
                        _atomic_save_ckpt(
                            out / "best.pt", net, config=run_cfg,
                            extra=dict(step=step, best_val_loss=best_val_loss, val_metrics=last_val),
                        )

        # Save uncalibrated final checkpoint + latest
        _atomic_save_ckpt(
            latest_path, net, config=run_cfg,
            extra=dict(opt=opt.state_dict(), step=step, best_val_loss=best_val_loss, torch_rng=torch.get_rng_state()),
        )
        _atomic_save_ckpt(
            out / "final.pt", net, config=run_cfg,
            extra=dict(step=step, best_val_loss=best_val_loss, val_metrics=last_val),
        )

        # Final validation & optional per-character temperature calibration
        if not val_eps:
            val_eps, gate_eps = load_validation_split()
        cal_report: dict[str, Any] = {}
        release_gate: dict[str, Any] = {}
        if val_eps:
            last_val, last_gate, cal_batches = evaluate_val(
                net, val_eps, batch_size=batch_size, chunk=chunk,
                n_batches=min(max(1, val_batches), 16), seed=seed, device=dev,
            )
            if calibrate_final and cal_batches:
                cal_report = BC14.calibrate_per_char_v14(net, cal_batches, device=dev)
                release_gate = BC14.post_calibration_gate_v14(net, val_eps, gate_eps, chunk=chunk)
                _atomic_save_ckpt(
                    out / "final_calibrated.pt", net, config=run_cfg,
                    extra=dict(step=step, val_metrics=last_val, pre_calibration_dir_change_gate=last_gate,
                               dir_change_gate=release_gate, calibration=cal_report),
                )

        summary = dict(
            steps=step,
            final_loss=float(last_metrics.get("total", 0.0)),
            val_metrics=last_val,
            pre_calibration_dir_change_gate=last_gate,
            dir_change_gate=release_gate,
            calibration=cal_report,
            best_val_loss=best_val_loss if np.isfinite(best_val_loss) else None,
            final_ckpt=str(out / "final.pt"),
            calibrated_ckpt=str(out / "final_calibrated.pt") if release_gate else None,
            seconds=round(time.monotonic() - t0, 2),
        )
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return summary
    finally:
        metrics_f.close()
        loader.close()
        ring.close()
        if unpacked_static_val and not ring._own_tmp:
            shutil.rmtree(static_val_dir, ignore_errors=True)
