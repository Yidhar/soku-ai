"""Give an existing v12 checkpoint the current structure (model_v12.upgrade_v12_knowledge; rev 3 by default, --rev2:
only the function-preserving rev 2 inputs). Rev 2 inputs: 34-wide object tokens
(object activation statistics, game-knowledge object lookups, 3 reserved trigger dims) and the fixed game
knowledge at the end of the numeric block, all entering through zero weights, so the policy is unchanged.

  python scripts/upgrade_v12_knowledge.py data/v12/var_lock14_5.pt data/v12/var_lock14_5.kn.pt
  python scripts/upgrade_v12_knowledge.py SRC DST --check-frames 3000 [--old-code <tree>/python]

--check-frames N runs N frames of human matches WITH extension packets (data/shards_v3 + data/ext_corpus_v1,
matches of the checkpoint's character first) through the source and the upgraded checkpoint, each in its own
process (scripts/_v12_dump_ext_probs.py), and prints the largest probability differences per head. The source
runs under --old-code (a soku_ai tree from before the change) when given, else under this tree.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai.model_v12 import upgrade_v12_knowledge  # noqa: E402

DATA = Path(os.environ.get("SOKU_AI_ROOT", r"D:/thsoku/soku-ai")) / "data"


def check_items(char, n_matches, shards=DATA / "shards_v3", ext_dir=DATA / "ext_corpus_v1",
                manifest=DATA / "cache" / "shards_v3_raw" / "manifest.json"):
    """[[shard, ext corpus file, side]]: matches with extension packets, the checkpoint's character first."""
    rows = json.load(open(manifest, encoding="utf8"))["shards"]
    mine, other = [], []
    for m in rows:
        sh, ex = Path(shards) / f"{m['stem']}.npz", Path(ext_dir) / f"{m['stem']}.npz"
        if not (sh.is_file() and ex.is_file()):
            continue
        chars = (m["p1_char"], m["p2_char"])
        if char in chars:
            mine.append([str(sh), str(ex), chars.index(char)])
        else:
            other.append([str(sh), str(ex), 0])
    step = max(1, len(mine) // max(1, n_matches))
    return (mine[::step] + other[::max(1, len(other) // max(1, n_matches))])[:n_matches]


def compare(src, dst, n_frames, old_code=None, n_matches=8):
    """Max |p_src - p_dst| per head over n_frames frames with extension packets (separate processes)."""
    ck = torch.load(src, map_location="cpu", weights_only=True)
    items = check_items(ck["config"].get("character", -1), n_matches)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        json.dump(items, open(tmp / "items.json", "w"))
        outs = []
        for name, ck_path, pypath in (("src", src, old_code or ROOT / "python"), ("dst", dst, ROOT / "python")):
            env = dict(os.environ, PYTHONPATH=str(pypath))
            subprocess.run([sys.executable, str(ROOT / "scripts" / "_v12_dump_ext_probs.py"), str(ck_path),
                            str(tmp / "items.json"), str(n_frames), str(tmp / f"{name}.pt")],
                           check=True, env=env, cwd=str(tmp))
            outs.append(torch.load(tmp / f"{name}.pt", weights_only=True))
    a, b = outs
    if not torch.equal(a["meta"], b["meta"]):
        raise RuntimeError(f"runs saw different frames: {a['meta'].tolist()} vs {b['meta'].tolist()}")
    rep = {k: float((a[k] - b[k]).abs().max()) for k in a if k != "meta"}
    fr, ef, no = a["meta"].tolist()
    rep.update(frames=fr, ext_frames=ef, objects_per_frame=round(no / max(fr, 1), 1), matches=len(items),
               src_code=str(old_code or ROOT / "python"))
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--check-frames", type=int, default=0)
    p.add_argument("--old-code", help="soku_ai tree (its python/ dir) to run the source checkpoint under")
    p.add_argument("--rev2", action="store_true", help="stop at rev 2 with the activation / knowledge inputs")
    a = p.parse_args(argv)
    ck = torch.load(a.src, map_location="cpu", weights_only=True)
    new = upgrade_v12_knowledge(ck, rev3=not a.rev2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, a.out)
    report = dict(out=a.out, v12=new["config"]["v12"], ppo="training" in ck)
    if a.check_frames:
        report["check"] = compare(a.src, a.out, a.check_frames, a.old_code)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
