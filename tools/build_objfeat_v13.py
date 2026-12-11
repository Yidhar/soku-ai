"""Precompute the v13 object feature store of training blocks for the device pipeline (bc_v13 --pipeline gpu):
per extension object row its trigger phase id and its game-knowledge code (gpu_pipe_v13.objfeat_arrays), into
<block>/objfeat_v13/{phase,kncode}.npy + objfeat.json. Idempotent (a complete store of this version is skipped,
--force rebuilds); written into a temporary directory and renamed when complete.

  python tools/build_objfeat_v13.py --blocks <dir with blocks> [--workers 4] [--force]
"""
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

CHUNK = 4_000_000


def build_one(root, force=False):
    from soku_ai import gpu_pipe_v13 as G
    from soku_ai.blocks_v13 import Block
    t0 = time.time()
    out = G.objfeat_dir(root)
    meta = out / "objfeat.json"
    if meta.is_file() and not force:
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("version") == G.OBJFEAT_VERSION and info.get("complete"):
            return dict(block=str(root), skipped=True)
    b = Block(root)
    E = len(b.x.o_action)
    ph = np.zeros(E, np.int16)
    code = np.zeros(E, np.int16)
    for r0 in range(0, E, CHUNK):
        r1 = min(E, r0 + CHUNK)
        ph[r0:r1], code[r0:r1] = G.objfeat_arrays(b, r0, r1)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.save(tmp / "phase.npy", ph, allow_pickle=False)
    np.save(tmp / "kncode.npy", code, allow_pickle=False)
    from soku_ai.game_knowledge import KNOWLEDGE_VERSION
    from soku_ai.object_triggers import TRIGGERS_VERSION
    (tmp / "objfeat.json").write_text(json.dumps(dict(
        version=G.OBJFEAT_VERSION, objects=E, knowledge=KNOWLEDGE_VERSION, triggers=TRIGGERS_VERSION, complete=True,
        created=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1)), indent=1), encoding="utf-8")
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    return dict(block=str(root), objects=E, seconds=round(time.time() - t0, 1))


def _job(args):
    return build_one(*args)


def main():
    from soku_ai.blocks_v13 import find_blocks
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    roots = find_blocks(a.blocks)
    print(json.dumps(dict(blocks=len(roots))), flush=True)
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        for r in ex.map(_job, [(root, a.force) for root in roots]):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
