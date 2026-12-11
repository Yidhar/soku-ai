"""Precompute the v13 BC labels of training blocks (bc_v13.SegmentLabels for every playable segment, both sides)
into per-frame arrays next to each block: <block>/labels_v13_seed<seed>/<field>.npy + labels.json, and the
seed-independent habit prefix counts (assemble_v13.habit_rates) into <block>/habit_v13/cum.npy + habit.json.

  python tools/build_labels_v13.py --blocks <dir with blocks> --seed 13 [--workers 4] [--force]

The hold targets depend on the seeded observation-delay walk, so a store belongs to one training seed (bc_v13
--seed, default 13). Idempotent: a block whose store exists with this version and seed is skipped (--force
rebuilds). Each store is written into a temporary directory and renamed when complete. bc_v13 uses a store when it
exists and falls back to computing the labels otherwise; batches are bit-identical either way
(tests/test_v13_labels.py)."""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def build_one(root, seed, force=False):
    from soku_ai import bc_v13 as BC
    from soku_ai.blocks_v13 import Block
    from soku_ai.wire_cache import playable_segments_from_cache
    t0 = time.time()
    out = BC.labels_dir(root, seed)
    meta = out / "labels.json"
    if meta.is_file() and not force:
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("version") == BC.LABELS_VERSION and int(info.get("seed")) == int(seed) and info.get("complete"):
            return dict(block=str(root), skipped=True)
    b = Block(root)
    F = b.n_frames
    arr = {}
    for n, dt in BC.LABEL_FIELDS:
        a = np.zeros((F, 2), dtype=np.dtype(dt))
        if n == "seg_start":
            a[:] = -1
        arr[n] = a
    n_seg = 0
    for m in b.matches:
        f0, f1 = m["frame_start"], m["frame_end"]
        for ss, se in playable_segments_from_cache(b.cache, f0, f1):
            for side in (0, 1):
                lab = BC.SegmentLabels(b, f0, f1, side, ss, se, seed)
                for n, v in BC.segment_label_arrays(lab, f0 + ss).items():
                    arr[n][f0 + ss:f0 + se, side] = v
                n_seg += 1
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for n, a in arr.items():
        np.save(tmp / f"{n}.npy", a, allow_pickle=False)
    (tmp / "labels.json").write_text(json.dumps(dict(
        version=BC.LABELS_VERSION, seed=int(seed), delay=[4, 2], segments=n_seg, frames=F, complete=True,
        fields={n: dt for n, dt in BC.LABEL_FIELDS}, created=time.strftime("%Y-%m-%d %H:%M:%S"),
        seconds=round(time.time() - t0, 1)), indent=1), encoding="utf-8")
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    return dict(block=str(root), segments=n_seg, frames=F, seconds=round(time.time() - t0, 1),
                mb=round(sum(p.stat().st_size for p in out.iterdir()) / 2 ** 20, 1))


def build_habit(root, force=False):
    """<block>/habit_v13/cum.npy: per-frame cumulative onset counts [F, 2, 12] of each match (seed independent)."""
    from soku_ai import assemble_v13 as A
    from soku_ai.blocks_v13 import Block
    out = Path(root) / "habit_v13"
    meta = out / "habit.json"
    if meta.is_file() and not force:
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("version") == A.HABIT_VERSION and info.get("complete"):
            return dict(block=str(root), habit_skipped=True)
    b = Block(root)
    cum = np.zeros((b.n_frames, 2, 12), np.int32)
    for m in b.matches:
        cum[m["frame_start"]:m["frame_end"]] = A.habit_counts_match(b, m["frame_start"], m["frame_end"])
    dt = "<u2" if cum.max() < 65535 else "<i4"
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.save(tmp / "cum.npy", cum.astype(dt), allow_pickle=False)
    (tmp / "habit.json").write_text(json.dumps(dict(version=A.HABIT_VERSION, dtype=dt, frames=b.n_frames,
                                                    complete=True)), encoding="utf-8")
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    return dict(block=str(root), habit_dtype=dt)


def _job(args):
    root, seed, force = args
    return {**build_one(root, seed, force), **build_habit(root, force)}


def main():
    from soku_ai.blocks_v13 import find_blocks
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", required=True, help="a block directory or a directory of blocks")
    p.add_argument("--seed", type=int, default=13, help="the bc_v13 --seed the labels are for")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    roots = find_blocks(a.blocks)
    print(json.dumps(dict(blocks=len(roots), seed=a.seed)), flush=True)
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        for r in ex.map(_job, [(root, a.seed, a.force) for root in roots]):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
