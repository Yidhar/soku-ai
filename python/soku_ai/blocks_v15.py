"""One match of an extcols block (blocks_v13) as the packets it was made from: (Frame, Ext), field for field."""
from __future__ import annotations

from pathlib import Path

from . import protocol as wire
from .blocks_v13 import Block

_F_SCALARS = ("frame", "image", "frame_flags", "attack_flags", "hitstop", "n_attack", "n_hurt", "hurt_rot", "attack_rot",
              "time_stop", "correction", "card_count", "combo_rate", "combo_limit", "card_gauge", "speed_power",
              "attack_power", "defense_power", "sor_timer", "heal_timer", "grimoires", "fans", "dolls", "rod",
              "dragon_star", "drops", "drop_timer", "key_valid", "tail_len")
_F_BOXES, _F_TUPLES, _F_BYTES = ("hurt", "attack", "attack_rot_box"), ("card_cost", "keys"), ("skills", "tail")
_O = ("id", "x", "y", "vx", "vy", "frame", "image", "frame_flags", "attack_flags", "action", "hp", "hitstop", "direction",
      "n_attack", "n_hurt", "hurt_rot", "attack_rot", "active", "collision_type", "collision_limit", "prev_collision_type",
      "prev_collision_limit", "graze_counter", "projectile_hits")
_BATCH = 512                                  # frames decoded at a time, so that a long match stays small in memory


class BlockReplay:
    """Same interface as v15_leak_scan.Replay: .n and .packet(i)."""

    def __init__(self, block: Block, stem):
        self.block, self.x = block, block.x
        self.sh = next(s for s in block.cache.shards if s["stem"] == stem)
        self.a, self.n = self.sh["frame_start"], self.sh["frame_end"]-self.sh["frame_start"]
        self.id, self._at, self._ext = self.sh["match_id"], None, None
        if block.has_v14:
            raise NotImplementedError("EXT_V14 columns: only recordings without them are read so far")
        if not self.x.ok[self.a:self.a+self.n].all():
            raise ValueError(f"{stem}: no extension data")

    def _decode(self, lo):
        x, a = self.x, self.a+lo
        b = min(a+_BATCH, self.a+self.n)
        col = lambda n: getattr(x, n)[a:b]                                         # noqa: E731
        fighters = []
        for s in (0, 1):
            f = {n: col("p_"+n)[:, s].tolist() for n in _F_SCALARS}
            f.update({n: [tuple(map(tuple, q)) for q in col("p_"+n)[:, s].tolist()] for n in _F_BOXES})
            f.update({n: list(map(tuple, col("p_"+n)[:, s].tolist())) for n in _F_TUPLES})
            f.update({n: [q.tobytes() for q in col("p_"+n)[:, s]] for n in _F_BYTES})
            names = tuple(f)
            fighters.append([wire.ExtFighter(**dict(zip(names, q))) for q in zip(*f.values())])
        start, count = col("obj_start").tolist(), col("obj_count").tolist()
        lo_o = min(min(q) for q in start)
        hi_o = max(p+c for q, k in zip(start, count) for p, c in zip(q, k))
        objects = []
        if hi_o > lo_o:
            rows = [getattr(x, "o_"+n)[lo_o:hi_o].tolist() for n in _O]
            bs, bn = x.o_box_start[lo_o:hi_o].tolist(), x.o_box_n[lo_o:hi_o].tolist()
            lo_b, hi_b = min(bs), max(p+sum(q) for p, q in zip(bs, bn))
            pool = list(map(tuple, x.box[lo_b:hi_b].tolist()))
            for v, p, (h, k, r) in zip(zip(*rows), bs, bn):
                p -= lo_b
                objects.append(wire.ExtObject(*v[:18], tuple(pool[p:p+h]), tuple(pool[p+h:p+h+k]), tuple(pool[p+h+k:p+h+k+r]),
                                              *v[18:]))
        seq, stage = self.block.cache.frame_seq[a:b].tolist(), col("stage").tolist()
        time, flags, total = col("time").tolist(), col("flags").tolist(), col("obj_total").tolist()
        self._at = lo
        self._ext = [wire.Ext(seq[i], time[i], *stage[i], flags[i], (fighters[0][i], fighters[1][i]),
                              tuple(tuple(objects[p-lo_o:p-lo_o+c]) for p, c in zip(start[i], count[i])), tuple(total[i]))
                     for i in range(b-a)]

    def packet(self, i):
        lo = i-i % _BATCH
        if lo != self._at:
            self._decode(lo)
        return self.block.cache.reconstruct_frame(self.a+i), self._ext[i-lo]


def matches(root):
    """(block, [match rows with ids and characters])"""
    block = Block(Path(root))
    return block, block.matches
