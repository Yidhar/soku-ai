"""Reader of v13 / v14 training blocks (formats "extcols_v1" and "extcols_v2" with EXT_V14,
written by scripts/build_cache_blocks.py).

A block directory = a RawWireCache (frame_seq.npy, p_*.npy, obj_*.npy, manifest.json) plus one .npy per decoded
extension field (no derived features):
  per frame          ext_ok, ext_time, ext_stage [F,3], ext_flags, ext_obj_total [F,2], ext_obj_start / ext_obj_count [F,2]
                     (+ ext_v14_ok bool[F] on extcols_v2 / EXT_V14 blocks; synthesized all-False on legacy extcols_v1)
  per frame, player  ext_p_<ExtFighter field> [F,2,...] (boxes [F,2,5,4], skills [F,2,16], card_cost [F,2,5], keys [F,2,8])
                     (+ ext_p_<ExtPlayerV14 field> [F,2,...] on extcols_v2 / EXT_V14 blocks: deck_remaining,
                        hand_card_used, has_spotlight, confusion_timer, magic_potion_timer, stopwatch_timer,
                        skill_levels_raw, charged_attack, red_hp, flight_speed, flight_angle, melee_invul_timer,
                        grab_invul_timer, projectile_invul_timer, superarmor_damage_taken, skill_cancel_count,
                        skill_cancels_used, river_mist_counter, river_mist_speed, spell_stop_counter)
  objects            ext_o_<ExtObject field> [E], ext_o_box_start [E], ext_o_box_n [E,3] (hurt, attack, rot) into ext_box [B,4]
  block.json         format, dtypes, matches {stem: frames [f0, f1], ext_objects, boxes, p1_pid, p2_pid, ext,
                     v14?, replay_nondeterministic, ext_error?}
`Block.x` holds the extension arrays under their file names without "ext_" (x.ok, x.v14_ok, x.p_frame,
x.p_deck_remaining, x.p_charged_attack, x.o_x, x.box, ...), plus zero-copy `x.p_v14_<field>` aliases for all
20 ExtPlayerV14 fields and `block.has_v14` / `block.x.has_v14` booleans.
`BlockSet` puts several blocks under one global frame index (block-major).
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .wire_cache import RawWireCache

FORMAT = "extcols_v1"
FORMAT_V2 = "extcols_v2"
SUPPORTED_FORMATS = (FORMAT, FORMAT_V2)

V14_PLAYER_FIELDS = (
    "deck_remaining", "hand_card_used", "has_spotlight", "confusion_timer",
    "magic_potion_timer", "stopwatch_timer", "skill_levels_raw",
    "charged_attack", "red_hp", "flight_speed", "flight_angle",
    "melee_invul_timer", "grab_invul_timer", "projectile_invul_timer",
    "superarmor_damage_taken", "skill_cancel_count", "skill_cancels_used",
    "river_mist_counter", "river_mist_speed", "spell_stop_counter",
)


class Block:
    def __init__(self, root, mmap=True):
        self.root = Path(root)
        self.info = json.loads((self.root / "block.json").read_text(encoding="utf-8"))
        fmt = self.info.get("format")
        if fmt not in SUPPORTED_FORMATS:
            raise ValueError(f"{root}: format {fmt}, expected one of {SUPPORTED_FORMATS}")
        self.format = fmt
        self.cache = RawWireCache(self.root, mmap=mmap)
        mode = "r" if mmap else None
        arrays = {n[4:]: np.load(self.root / f"{n}.npy", mmap_mode=mode) for n in self.info["dtypes"]}
        self.n_frames = int(self.info["total_frames"])
        if "v14_ok" not in arrays:
            arrays["v14_ok"] = np.zeros(self.n_frames, dtype=np.bool_)
            self.has_v14 = False
        else:
            self.has_v14 = bool(np.any(arrays["v14_ok"]))
        self.has_obj_v3 = bool(self.info.get("has_obj_v3", "o_sequence" in arrays))
        arrays["has_v14"] = self.has_v14
        arrays["has_obj_v3"] = self.has_obj_v3
        # Zero-copy p_v14_<field> aliases alongside canonical p_<field> for ExtPlayerV14 columns
        for fname in V14_PLAYER_FIELDS:
            pkey = "p_" + fname
            if pkey in arrays:
                arrays["p_v14_" + fname] = arrays[pkey]
        self.x = SimpleNamespace(**arrays)
        shards = {s["stem"]: s for s in self.cache.shards}
        rows = []
        for stem, m in self.info["matches"].items():
            sh = shards[stem]
            rows.append(dict(m, stem=stem, frame_start=int(m["frames"][0]), frame_end=int(m["frames"][1]),
                             p1_char=int(sh["p1_char"]), p2_char=int(sh["p2_char"]), elo=sh.get("elo")))
        rows.sort(key=lambda r: r["frame_start"])
        self.matches = rows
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
