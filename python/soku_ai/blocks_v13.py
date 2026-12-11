"""Reader of v13 training blocks (format "extcols_v1", written by D:/thsoku/soku-ai/scripts/build_cache_blocks.py).

A block directory = a RawWireCache (frame_seq.npy, p_*.npy, obj_*.npy, manifest.json) plus one .npy per decoded
extension field (no derived features):
  per frame          ext_ok, ext_time, ext_stage [F,3], ext_flags, ext_obj_total [F,2], ext_obj_start / ext_obj_count [F,2]
  per frame, player  ext_p_<ExtFighter field> [F,2,...] (boxes [F,2,5,4], skills [F,2,16], card_cost [F,2,5], keys [F,2,8])
  objects            ext_o_<ExtObject field> [E], ext_o_box_start [E], ext_o_box_n [E,3] (hurt, attack, rot) into ext_box [B,4]
  block.json         format, dtypes, matches {stem: frames [f0, f1], ext_objects, boxes, p1_pid, p2_pid, ext,
                     replay_nondeterministic, ext_error?}
`Block.x` holds the extension arrays under their file names without "ext_" (x.ok, x.p_frame, x.o_x, x.box, ...).
`BlockSet` puts several blocks under one global frame index (block-major).
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .wire_cache import RawWireCache

FORMAT = "extcols_v1"


class Block:
    def __init__(self, root, mmap=True):
        self.root = Path(root)
        self.info = json.loads((self.root / "block.json").read_text(encoding="utf-8"))
        if self.info.get("format") != FORMAT:
            raise ValueError(f"{root}: format {self.info.get('format')}, expected {FORMAT}")
        self.cache = RawWireCache(self.root, mmap=mmap)
        mode = "r" if mmap else None
        self.x = SimpleNamespace(**{n[4:]: np.load(self.root / f"{n}.npy", mmap_mode=mode) for n in self.info["dtypes"]})
        shards = {s["stem"]: s for s in self.cache.shards}
        rows = []
        for stem, m in self.info["matches"].items():
            sh = shards[stem]
            rows.append(dict(m, stem=stem, frame_start=int(m["frames"][0]), frame_end=int(m["frames"][1]),
                             p1_char=int(sh["p1_char"]), p2_char=int(sh["p2_char"]), elo=sh.get("elo")))
        rows.sort(key=lambda r: r["frame_start"])
        self.matches = rows
        self.n_frames = int(self.info["total_frames"])
        self.match_start = np.asarray([m["frame_start"] for m in rows], dtype=np.int64)
        self.match_end = np.asarray([m["frame_end"] for m in rows], dtype=np.int64)

    def match_of(self, g):
        return np.searchsorted(self.match_start, np.asarray(g, dtype=np.int64), side="right") - 1

    def match_bounds(self, g):
        k = self.match_of(g)
        return self.match_start[k], self.match_end[k]


class BlockSet:
    def __init__(self, roots, mmap=True):
        self.blocks = [Block(r, mmap=mmap) for r in roots]
        self.offsets = np.concatenate(([0], np.cumsum([b.n_frames for b in self.blocks]))).astype(np.int64)

    @property
    def n_frames(self):
        return int(self.offsets[-1])

    def matches(self):
        """(block index, match row) of every match."""
        return [(k, m) for k, b in enumerate(self.blocks) for m in b.matches]


def find_blocks(root):
    return sorted(str(p.parent) for p in Path(root).rglob("block.json"))
