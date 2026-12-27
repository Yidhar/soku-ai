"""Expert blocks -> V15 training files in WORK/data, one directory a block. Stop and start it again at any time.

  python scripts/v15_make_data.py WORK --jobs 64 --format zst    download, unpack, make (.skz), delete raw block
  python scripts/v15_make_data.py WORK --have /data/blocks       the blocks are already here; they are only read
  python scripts/v15_make_data.py WORK --part 0/4                every 4th block, for 4 machines at once
  python scripts/v15_make_data.py WORK --check                   what is finished; fails if anything is missing

Needs about 50 GB under WORK/raw while it runs. Finished blocks have a file `done`.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = "Yidhar/soku-replays-pro"


def names(have):
    if have:
        return sorted(q.parent.name for q in have.glob("*/block.json"))
    from huggingface_hub import HfApi
    found = HfApi().list_repo_tree(REPO, "blocks", repo_type="dataset")
    return sorted(q.path.split("/")[1] for q in found if not q.path.endswith(".json"))


def unpack(src, dst):
    import zstandard

    def one(f):
        if f.suffix == ".zst":
            with open(f, "rb") as a, open(dst/f.stem, "wb") as b:
                zstandard.ZstdDecompressor().copy_stream(a, b)
        else:
            shutil.copyfile(f, dst/f.name)
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, [f for f in src.iterdir() if f.is_file()]))


def fetch(name, raw, have):
    """-> (directory of the open block, whether it is ours to delete)"""
    if have:
        if not any((have/name).glob("*.npy.zst")):
            return have/name, False
        unpack(have/name, raw/"open"/name)
        return raw/"open"/name, True
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, repo_type="dataset", allow_patterns=f"blocks/{name}/*", local_dir=raw)
    unpack(raw/"blocks"/name, raw/"open"/name)
    shutil.rmtree(raw/"blocks"/name)
    return raw/"open"/name, True


def make(name, block, out, jobs, fmt="npz"):
    pp = [str(ROOT/"python")]
    prev_pp = os.environ.get("PYTHONPATH", "")
    if prev_pp:
        pp.append(prev_pp)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(pp), "SOKU_DATA_FORMAT": fmt}
    subprocess.run([sys.executable, "-m", "soku_ai.bc_data_v15", str(out), "--jobs", str(jobs),
                    "--format", fmt, "--blocks", str(block)],
                   env=env, check=True)
    last = {q["file"]: q for q in map(json.loads, (out/"seats.jsonl").read_text(encoding="utf-8").splitlines())}
    good = [q for q in last.values() if "error" not in q]
    info = dict(seats=len(good), failed=len(last)-len(good), rows=sum(q["rows"] for q in good), bytes=sum(q["bytes"] for q in good))
    if not good or info["failed"] > 0.02*len(last):
        raise SystemExit(f"{name}: {info['failed']} of {len(last)} seats failed, see {out/'seats.jsonl'}")
    (out/"done").write_text(json.dumps(info), encoding="utf-8")
    return info


def report(every, data):
    done = {n: json.loads((data/n/"done").read_text(encoding="utf-8")) for n in every if (data/n/"done").exists()}
    total = {k: sum(q[k] for q in done.values()) for k in ("seats", "failed", "rows", "bytes")}
    print(f"{len(done)}/{len(every)} blocks, {total['seats']} seats, {total['failed']} failed, {total['rows']/1e6:.0f}M rows, "
          f"{total['bytes']/1e9:.0f} GB", flush=True)
    return [n for n in every if n not in done]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
    ap.add_argument("--have", type=Path, help="directory of blocks, open or as .npy.zst")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--first", type=int, default=0, help="only the first N blocks")
    ap.add_argument("--format", choices=("npz", "zst", "raw_npz"), default=os.environ.get("SOKU_DATA_FORMAT", "npz"),
                    help="seat file format: npz (legacy zlib), zst (.skz, zstd-1 raw-packed, recommended), raw_npz")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data = a.work/"data"
    part, parts = map(int, a.part.split("/"))
    # Isolate each --part worker's download/unpack dir so parallel Slurm tasks never share HF lock files on NFS.
    raw = a.work/"raw"/f"p{part}" if parts > 1 else a.work/"raw"
    every = names(a.have)
    if not every:
        raise SystemExit("no blocks found")
    every = every[:a.first or None][part::parts]
    todo = report(every, data)
    if a.check:
        raise SystemExit(f"not finished: {' '.join(todo)}" if todo else 0)
    with ThreadPoolExecutor(1) as ahead:                                   # the next block arrives while this one is made
        coming = [ahead.submit(fetch, n, raw, a.have) for n in todo[:1]]
        for i, n in enumerate(todo):
            block, ours = coming.pop().result()
            coming += [ahead.submit(fetch, q, raw, a.have) for q in todo[i+1:i+2]]
            print(n, make(n, block, data/n, a.jobs, fmt=a.format), flush=True)
            if ours:
                shutil.rmtree(block)
            report(every, data)


if __name__ == "__main__":
    main()
