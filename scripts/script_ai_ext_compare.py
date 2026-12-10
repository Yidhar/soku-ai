"""How good are script_ai's estimates? Compare them with the game's real values, frame by frame.

Input: matches recorded with `record_games.py --opponent-script ... --script-ext --save-ext` (each shard mNN_vsX.npz
has its extension packets in ext/mNN_vsX.npz below the same directory). For every fight frame the engine's view is built
twice from the same frames, once with the packet (real values, as the th123_ai tool would read them) and once
without (the estimates a game without SOKU_BRIDGE_EXT gets), and every quantity a script can read is compared.

  python scripts/script_ai_ext_compare.py data/recorded/ext_on_youmu data/recorded/ext_on_utsuho [--json out.json]

Per quantity: frames compared, share that agree, and the same restricted to the frames where the real value is not
its idle (most frequent) value; a quantity that is 0 nearly all the time otherwise looks better than it is.
`my_` is the scripted side (--side, default 1 = P2), `enemy_` the other player. No game is started.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import protocol as w  # noqa: E402
from soku_ai import script_ai as sa  # noqa: E402
from soku_ai.replay_ingest import load  # noqa: E402


def load_ext(path):
    with np.load(path, allow_pickle=False) as z:
        wire, offsets = z["wire"].tobytes(), z["offsets"]
    out = []
    for a, b in zip(offsets[:-1], offsets[1:]):
        _magic, _version, kind, _n, seq = w.HEADER.unpack_from(wire, int(a))
        if kind != w.EXT_KIND:
            raise ValueError(f"{path}: not an extension packet")
        out.append(w.decode_ext(seq, wire[int(a) + w.HEADER.size:int(b)]))
    return out


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) < 1e-3
    return a == b


def near(a, b, tolerance):
    """Two box lists agree within `tolerance` pixels per edge."""
    return len(a) == len(b) and all(x is not None and y is not None and all(abs(p - q) <= tolerance
                                    for p, q in zip(x, y)) for x, y in zip(a, b))


class Table:
    def __init__(self):
        self.rows = defaultdict(lambda: dict(n=0, agree=0, real=Counter(), pairs=Counter(), miss=Counter()))

    def add(self, name, approx, real, agree=None):
        row = self.rows[name]
        ok = same(approx, real) if agree is None else agree
        row["n"] += 1
        row["agree"] += ok
        key = round(real, 3) if isinstance(real, float) else real
        row["real"][key] += 1
        row["pairs"][(key, bool(ok))] += 1
        if not ok and not isinstance(real, tuple) and approx is not None:
            row["miss"][(round(approx, 3) if isinstance(approx, float) else approx, key)] += 1

    def report(self):
        out = {}
        for name, row in self.rows.items():
            idle, idle_n = row["real"].most_common(1)[0]
            busy = row["n"] - idle_n
            busy_ok = sum(c for (key, ok), c in row["pairs"].items() if ok and key != idle)
            out[name] = dict(frames=row["n"], agree=row["agree"] / row["n"], idle_value=idle if not isinstance(
                idle, tuple) else str(idle), busy_frames=busy, busy_agree=(busy_ok / busy) if busy else None,
                misses=[[a, r, c] for (a, r), c in row["miss"].most_common(4)])
        return out


def compare_match(shard, ext_path, side, table, sanity):
    frames, _, _ = load(shard)
    exts = load_ext(ext_path)
    if len(frames) != len(exts) or any(f.seq != e.seq for f, e in zip(frames, exts)):
        raise ValueError(f"{shard}: frames and extension packets do not line up")
    script = sa.default_script(frames[0].players[side].character)
    approx, real = sa.ScriptAI(script, side), sa.ScriptAI(script, side)
    n = 0
    for f, e in zip(frames, exts):
        va = dict(zip(sa._GLOBALS, approx._observe(f)))
        vr = dict(zip(sa._GLOBALS, real._observe(f, e)))
        if f.match_state != 2:
            continue
        n += 1
        for name in sa._GLOBALS:
            if name in ESTIMATED:
                table.add(name, va[name], vr[name])
            elif not same(va[name], vr[name]):
                sanity[name] += 1                       # read from the frame either way: must never differ
        for who, tag in ((0, "my"), (1, "enemy")):
            for skill in range(15):
                table.add(f"{tag} get_skill_lv", approx._host_get_skill_lv(who, skill),
                          real._host_get_skill_lv(who, skill))
            for k in range(28):
                table.add(f"{tag} get_special_data({k})", approx._host_get_special_data(who, k),
                          real._host_get_special_data(who, k))
            table.add(f"{tag} get_key_map2", approx._host_get_key_map2(who), real._host_get_key_map2(who))
            for num in range(5):
                table.add(f"{tag} get_card_cost", approx._host_get_card_cost(who, num),
                          real._host_get_card_cost(who, num))
            for kind, get in (("hitarea", "_host_get_hitarea"), ("attackarea", "_host_get_attackarea")):
                a = [b for b in (getattr(approx, get)(who, i) for i in range(5)) if b is not None]
                r = [b for b in (getattr(real, get)(who, i) for i in range(5)) if b is not None]
                table.add(f"{tag} get_{kind} (all boxes exact)", tuple(a), tuple(r))
                table.add(f"{tag} get_{kind} (within 2 px)", tuple(a), tuple(r), near(a, r, 2))
                table.add(f"{tag} get_{kind} (within 10 px)", tuple(a), tuple(r), near(a, r, 10))
                table.add(f"{tag} get_{kind} (same number)", len(a), len(r))
            a_objs = [approx._host_get_obj_data(who, i) for i in range(len(approx._objects[who]))]
            r_objs = [o.data() for o in real._real[who].objects]
            table.add(f"{tag} objects: positions", None, len(r_objs),
                      sorted((round(o[1]), round(o[2])) for o in a_objs) ==
                      sorted((round(o[1]), round(o[2])) for o in r_objs))
            table.add(f"{tag} objects: number with an attack box", sum(o[9] > 0 for o in a_objs),
                      sum(o[9] > 0 for o in r_objs))
    return n


# Globals script_ai has to estimate without the packet (everything else comes from the frame in both cases).
ESTIMATED = (
    "my_hitstop", "enemy_hitstop", "my_frame", "enemy_frame", "my_spell", "enemy_spell", "my_limit", "enemy_limit",
    "my_rate", "enemy_rate", "my_img", "enemy_img", "my_fflags", "enemy_fflags", "my_aflags", "enemy_aflags",
    "my_hitarea_n", "enemy_hitarea_n", "my_attackarea_n", "enemy_attackarea_n", "my_correction", "enemy_correction",
    "my_attack_power", "enemy_attack_power", "my_defense_power", "enemy_defense_power", "my_speed_power",
    "enemy_speed_power", "my_timestop", "enemy_timestop", "my_obj_n", "enemy_obj_n", "obj_dis", "obj_dis2",
    "is_card_use", "battle_time", "stage_number", "bgm_number",
)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", type=Path, help="directories written with --save-ext")
    p.add_argument("--side", type=int, default=1, choices=(0, 1), help="the scripted side (record_games: 1)")
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()
    files = []
    for path in a.paths:
        files += sorted((path / "ext").glob("*.npz"))
    if not files:
        p.error("no ext/*.npz files below the given directories")
    table, sanity, total = Table(), Counter(), 0
    for ext_path in files:
        shard = ext_path.parent.parent / ext_path.name
        n = compare_match(shard, ext_path, a.side, table, sanity)
        total += n
        print(f"{shard.parent.name}/{shard.name}: {n} fight frames", flush=True)
    rows = table.report()
    print(f"\n{len(files)} matches, {total} fight frames; scripted side = P{a.side + 1}\n")
    print(f"{'quantity':46s} {'agree':>8s} {'idle value':>12s} {'not idle':>9s} {'agree there':>12s}"
          "   most frequent misses (estimate -> real: frames)")
    quiet = 0
    for name, r in rows.items():
        if "get_special_data" in name and r["agree"] == 1.0 and not r["busy_frames"]:
            quiet += 1                                  # never anything but the idle value on both sides
            continue
        busy = "-" if r["busy_agree"] is None else f"{r['busy_agree']:.1%}"
        misses = "  ".join(f"{a}->{b}: {c}" for a, b, c in r["misses"][:3])
        print(f"{name:46s} {r['agree']:8.1%} {str(r['idle_value'])[:12]:>12s} {r['busy_frames']:9d} {busy:>12s}"
              f"   {misses}")
    if quiet:
        print(f"({quiet} get_special_data values that were idle and equal throughout are not listed)")
    if sanity:
        print("\nUNEXPECTED: globals that do not depend on the packet differ:", dict(sanity))
    else:
        print("\nAll other globals are identical with and without the packet (as they must be).")
    if a.json:
        a.json.write_text(json.dumps(dict(matches=len(files), fight_frames=total, side=a.side, rows=rows,
                                          unexpected=dict(sanity)), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
