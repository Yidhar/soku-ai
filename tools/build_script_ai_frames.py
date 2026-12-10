"""Build the static frame-data table the script AI uses to answer get_fflags / get_aflags / get_hitarea /
get_attackarea / *_img and to predict hitstop.

The table is read from the game's own character pattern files (data/character/<name>/<name>.pat inside the
.dat archives of a game tree). The game is only read, never started or modified.

  python tools/build_script_ai_frames.py --game-dir D:/thsoku/soku-ai/runtime_headless_worker25

Output: python/soku_ai/script_ai_frames.npz with, per character c (0..19):
  c{c}_key   int64 [N]     action << 32 | sequence << 16 | pose   (sorted)
  c{c}_row   int32 [N, 16] duration, image, fflags, aflags, hit_pstun, hit_estun, block_pstun, block_estun,
                           damage, proration, limit, frame_offset, last_pose, loop, box_start, n_hurt << 8 | n_attack
  c{c}_box   int32 [M, 4]  left, top, right, bottom relative to the character (x forward, y down, as stored);
                           a row's boxes are box[box_start : box_start + n_hurt + n_attack], hurt boxes first
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import soku_dat  # noqa: E402
import soku_pat  # noqa: E402

NAMES = ("reimu", "marisa", "sakuya", "alice", "patchouli", "youmu", "remilia", "yuyuko", "yukari", "suika",
         "udonge", "aya", "komachi", "iku", "tenshi", "sanae", "chirno", "meirin", "utsuho", "suwako")
ARCHIVES = ("th123c.dat", "th123b.dat", "th123a.dat", "th105/th105c.dat", "th105/th105b.dat", "th105/th105a.dat")


def find_patterns(game_dir):
    """{character index: bytes} taking each file from the first archive that has it (the game's own order)."""
    out = {}
    for name in ARCHIVES:
        path = game_dir / name
        if not path.is_file() or len(out) == len(NAMES):
            continue
        index = soku_dat.read_index(path)
        for c, n in enumerate(NAMES):
            key = f"data/character/{n}/{n}.pat"
            if c not in out and key in index:
                out[c] = soku_dat.read_file(path, index[key])
    return out


def character_arrays(actions):
    keys, rows, boxes = [], [], []
    for action, sequences in sorted(actions.items()):
        if not 0 <= action < 65536:
            continue
        for s, seq in enumerate(sequences):
            offset = 0
            for p, f in enumerate(seq["frames"]):
                keys.append(action << 32 | s << 16 | p)
                rows.append((f["duration"], f["image"], f["fflags"], f["aflags"], f["hit_pstun"], f["hit_estun"],
                             f["block_pstun"], f["block_estun"], f["damage"], f["proration"], f["limit"], offset,
                             int(p == len(seq["frames"]) - 1), seq["loop"], len(boxes),
                             len(f["hurt"]) << 8 | len(f["attack"])))
                boxes.extend(f["hurt"])
                boxes.extend(f["attack"])
                offset += f["duration"]
    order = np.argsort(np.array(keys, dtype=np.int64))
    return (np.array(keys, dtype=np.int64)[order],
            np.array(rows, dtype=np.int64).astype(np.int32)[order],     # flags use bit 31: wrap, do not overflow
            np.array(boxes, dtype=np.int32).reshape(-1, 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE.parent / "python" / "soku_ai" / "script_ai_frames.npz")
    a = ap.parse_args()
    patterns = find_patterns(a.game_dir)
    missing = [NAMES[c] for c in range(20) if c not in patterns]
    if missing:
        raise SystemExit(f"no pattern file for: {missing}")
    arrays = {}
    for c in range(20):
        key, row, box = character_arrays(soku_pat.parse(patterns[c]))
        arrays[f"c{c}_key"], arrays[f"c{c}_row"], arrays[f"c{c}_box"] = key, row, box
        print(f"{NAMES[c]:10s} poses {len(key):6d} boxes {len(box):6d}")
    np.savez_compressed(a.out, **arrays)
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
