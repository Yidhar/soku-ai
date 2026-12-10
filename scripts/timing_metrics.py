"""Attack-timing metrics from recorded matches: does a player press buttons when it can win the exchange?

Measurement only (never a reward). Reads match shards in the replay wire format (npz with `wire`/`offsets`:
data/shards_v3, data/live_shards, data/recorded/*), so human replays, live netplay matches and model-vs-model
recordings are compared with the same code. It does not import or touch the validation path.

Definitions (all in simulated frames, fight frames only, match_state == 2)

* blockstun: action 150..166; hitstun: action 50..107; attack: action >= 300.
* GAP. A gap opens on the defender's first frame out of blockstun (not into hitstun) while the fighters are
  within 320 px. Its length is the number of frames until the opponent STARTS its next attack (its action
  changes to a different id >= 300), capped at 45. This depends only on what the opponent does, not on the
  defender's choice. Bins: <=8, 9-20, >20.
* The defender's choice inside the gap (before the opponent's next attack starts, at most 45 frames):
  `attack` (an attack action appears), `move` (jump 6..9, dash/airdash/flight 200..214), else `wait`.
* Outcome of an attack choice, over the 40 frames after the defender's attack starts: `won` = the opponent
  enters hitstun and the defender does not, `lost` = the defender enters hitstun, else `neutral`.
* RANGE. Every attack start is binned by horizontal distance (<200, 200-400, 400-650, >650) with the same
  40-frame outcome, split by whether the attacker is near a wall (within 240 px of it, opponent on the open
  side).

Usage
  python scripts/timing_metrics.py --live --since "2026-12-09 08:50" --char 18
  python scripts/timing_metrics.py --recorded data/recorded/utsuho_r2_vs_human
  python scripts/timing_metrics.py --humans 60 --char 18
Add --json out.json to keep the numbers.
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import protocol as w  # noqa: E402

GAP_BINS = ("<=8", "9-20", ">20")
DIST_BINS = ((0, 200, "<200"), (200, 400, "200-400"), (400, 650, "400-650"), (650, 1e9, ">650"))


def load(path):
    with np.load(path, allow_pickle=False) as z:
        data, off = z["wire"].tobytes(), z["offsets"]
        return [w.decode(w.HEADER.unpack_from(data, int(a))[4], data[int(a) + 16:int(b)]) for a, b in zip(off, off[1:])]


def _dist_bin(d):
    return next(name for lo, hi, name in DIST_BINS if lo <= d < hi)


def _outcome(H, OH, t, n):
    e = min(n, t + 40)
    if H[t:e].any():
        return "lost"
    return "won" if OH[t:e].any() else "neutral"


def study(frames, s, acc):
    """Accumulate the metrics of side `s` of one match into the Counter `acc`."""
    o = 1 - s
    a = np.array([f.players[s].action for f in frames])
    oa = np.array([f.players[o].action for f in frames])
    x = np.array([f.players[s].x for f in frames])
    q = np.array([f.players[o].x for f in frames])
    fight = np.array([f.match_state for f in frames]) == 2
    n = len(a)
    H, OH = (a >= 50) & (a < 108), (oa >= 50) & (oa < 108)
    B = (a >= 150) & (a <= 166)
    start = np.zeros(n, bool)
    start[1:] = (a[1:] >= 300) & (a[1:] != a[:-1]) & fight[1:]
    ostart = np.zeros(n, bool)
    ostart[1:] = (oa[1:] >= 300) & (oa[1:] != oa[:-1])
    acc["frames"] += int(fight.sum())
    acc["matches"] += 1

    for t in np.nonzero(B[:-1] & ~B[1:] & ~H[1:])[0] + 1:
        if not fight[t] or abs(x[t] - q[t]) > 320:
            continue
        nxt = np.nonzero(ostart[t + 1:t + 46])[0]
        gap = int(nxt[0]) + 1 if len(nxt) else 46
        g = "<=8" if gap <= 8 else "9-20" if gap <= 20 else ">20"
        win = a[t:t + min(gap, 45)]
        if (win >= 300).any():
            act = "attack"
            ta = t + int(np.nonzero(win >= 300)[0][0])
            acc[("gap", g, "attack", _outcome(H, OH, ta, n))] += 1
        elif (((win >= 6) & (win <= 9)) | ((win >= 200) & (win <= 214))).any():
            act = "move"
        else:
            act = "wait"
        acc[("gap", g)] += 1
        acc[("gap", g, act)] += 1

    cornered = ((x < 280) & (q > x)) | ((x > 1000) & (q < x))
    for t in np.nonzero(start)[0]:
        key = ("range", "wall" if cornered[t] else "open", _dist_bin(abs(x[t] - q[t])))
        acc[key] += 1
        acc[key + (_outcome(H, OH, t, n),)] += 1


def table(acc):
    mins = acc["frames"] / 3600
    out = dict(matches=acc["matches"], fight_minutes=round(mins, 1), gaps={}, range={})
    for g in GAP_BINS:
        k = acc[("gap", g)]
        at = acc[("gap", g, "attack")]
        out["gaps"][g] = dict(
            n=k, per_min=round(k / max(mins, 1e-9), 2),
            attack=at, move=acc[("gap", g, "move")], wait=acc[("gap", g, "wait")],
            won=acc[("gap", g, "attack", "won")], lost=acc[("gap", g, "attack", "lost")],
            neutral=acc[("gap", g, "attack", "neutral")],
        )
    for where in ("open", "wall"):
        for _, _, d in DIST_BINS:
            key = ("range", where, d)
            if acc[key]:
                out["range"][f"{where} {d}"] = dict(
                    n=acc[key], per_min=round(acc[key] / max(mins, 1e-9), 2),
                    won=acc[key + ("won",)], lost=acc[key + ("lost",)], neutral=acc[key + ("neutral",)])
    return out


def show(name, t):
    pct = lambda a, b: f"{100 * a / b:3.0f}%" if b else "  - "
    print(f"\n== {name}: {t['matches']} matches, {t['fight_minutes']} fight min")
    print("  gap     n  /min | attack  move  wait | of attacks: won lost neutral")
    for g, r in t["gaps"].items():
        print(f"  {g:5s} {r['n']:4d} {r['per_min']:5.2f} | {pct(r['attack'], r['n'])}  {pct(r['move'], r['n'])}  {pct(r['wait'], r['n'])} |"
              f" {r['won']:4d} {r['lost']:4d} {r['neutral']:4d}   (won {pct(r['won'], r['attack'])}, lost {pct(r['lost'], r['attack'])})")
    print("  attacks by range      n  /min |  won  lost  neutral")
    for k, r in t["range"].items():
        print(f"  {k:16s} {r['n']:5d} {r['per_min']:5.2f} | {pct(r['won'], r['n'])}  {pct(r['lost'], r['n'])}  {pct(r['neutral'], r['n'])}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--live", action="store_true", help="data/live_shards: the AI side of matches against people")
    src.add_argument("--recorded", type=Path, help="a data/recorded/<name> directory (the model is P1)")
    src.add_argument("--humans", type=int, metavar="N", help="N random matches of the human corpus")
    p.add_argument("--char", type=int, help="only this character (the studied side)")
    p.add_argument("--opp-char", type=int, help="only against this character")
    p.add_argument("--since", default="", help="--live: played_at >= this")
    p.add_argument("--until", default="9", help="--live: played_at <= this")
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--json", type=Path)
    p.add_argument("--name")
    a = p.parse_args()
    acc = collections.Counter()
    ok = lambda mine, theirs: (a.char is None or mine == a.char) and (a.opp_char is None or theirs == a.opp_char)
    if a.live:
        d = ROOT / "data" / "live_shards"
        for line in (d / "index.jsonl").read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            s = r["ai_side"]
            if r["vs_com"] or r.get("ai_fault") or s is None or not a.since <= r["played_at"] <= a.until:
                continue
            if ok(r[f"p{s + 1}_char"], r[f"p{2 - s}_char"]):
                study(load(d / r["shard"]), s, acc)
        name = a.name or f"live AI vs people (char {a.char}, vs {a.opp_char})"
    elif a.recorded:
        for f in sorted(a.recorded.glob("m*.npz")):
            with np.load(f, allow_pickle=False) as z:
                c1, c2 = int(z["p1_char"]), int(z["p2_char"])
            if ok(c1, c2):
                study(load(f), 0, acc)
        name = a.name or a.recorded.name
    else:
        man = json.loads((ROOT / "data/cache/shards_v3_raw/manifest.json").read_text(encoding="utf8"))["shards"]
        rows = [m for m in man if any(ok(int(m[f"p{i + 1}_char"]), int(m[f"p{2 - i}_char"])) for i in (0, 1))]
        random.Random(a.seed).shuffle(rows)
        for m in rows[:a.humans]:
            frames = load(ROOT / "data" / "shards_v3" / (m["stem"] + ".npz"))
            for i in (0, 1):
                if ok(int(m[f"p{i + 1}_char"]), int(m[f"p{2 - i}_char"])):
                    study(frames, i, acc)
        name = a.name or f"human players (char {a.char}, vs {a.opp_char})"
    t = table(acc)
    show(name, t)
    if a.json:
        a.json.write_text(json.dumps(dict(name=name, **t), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
