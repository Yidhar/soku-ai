"""Tag fighting-game events in match recordings: reversals (凹), punishes (确反), mixups (择).

Measurement only (never a reward, never a training input). Reads the replay wire format (npz with
`wire`/`offsets`: data/shards_v3, data/live_shards, data/recorded/*) or the live agent's observed traces
(npz with `blob`/`size`: data/live_agent/observed). Writes one JSON line per event.

The engine gives no hit attributes (high/low, invulnerability, frame advantage), so every tag is defined
from what the two fighters did and what happened next:

  reversal      actor starts an attack within REV_WINDOW frames of leaving a defensive state (blockstun,
                hitstun, knockdown, tech) while the opponent is pressuring (attacking now or within the
                last PRESS_WINDOW frames, distance <= PRESS_DIST), and the opponent is NOT still in the
                attack the actor just defended. sub = spell / skill / melee / bullet ("凹卡" = spell).
  punish        same start, but the opponent is still in the very attack action the actor just blocked
                ("确反": hitting the recovery of a blocked move).
  whiff_punish  actor was not defending; starts an attack while the opponent has been in one attack action
                for WHIFF_AGE+ frames without touching anything, and the exchange is decided before that
                action ends. Loose: it also catches plain trades, so read its outcome, not its count.
  mixup         defender enters a wrong-block state (159..166), or is hit by a melee attack after holding
                back for HOLD_BACK frames on the ground. `crossup` is set when the attacker changed sides
                in the 15 frames before.

Outcome of reversal / punish / whiff_punish, first thing within OUTCOME frames:
  hit (opponent enters hitstun), lost (actor enters hitstun), blocked (opponent blocks), whiff.

  python scripts/tag_events.py --live --since "2026-12-09 23:40"
  python scripts/tag_events.py --observed 3 --timeline
  python scripts/tag_events.py --humans 100 --char 7
  python scripts/tag_events.py --recorded data/recorded/exploit_7_vs_u18
"""
from __future__ import annotations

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

REV_WINDOW = 12
PRESS_WINDOW = 20
PRESS_DIST = 400
OUTCOME = 45
HOLD_BACK = 8
WHIFF_AGE = 15


def is_hit(a): return 50 <= a <= 107
def is_block(a): return 150 <= a <= 166
def is_wrong_block(a): return 159 <= a <= 166
def is_attack(a): return a >= 300
def is_defending(a): return is_hit(a) or is_block(a) or a in (180, 181, 197, 198, 199)


def kind(a):
    return "melee" if a < 400 else "bullet" if a < 500 else "skill" if a < 600 else "spell"


def load(path):
    with np.load(path, allow_pickle=False) as z:
        if "wire" in z:
            d = z["wire"].tobytes()
            o = z["offsets"]
            return [w.decode(w.HEADER.unpack_from(d, int(a))[4], d[int(a) + 16:int(b)]) for a, b in zip(o, o[1:])]
        b = z["blob"].tobytes()
        out, o = [], 0
        for n in z["size"]:
            pk = b[o:o + int(n)]
            o += int(n)
            out.append(w.decode(w.HEADER.unpack_from(pk)[4], pk[16:]))
        return out


def away(me, op):
    return me.kx * (1 if op.x >= me.x else -1) < 0


def outcome(F, i, s):
    """First decisive thing in the OUTCOME frames after the actor (side s) started attacking at i."""
    # skills and spell cards have long start-up (and a card flash), so they get twice the window
    span = OUTCOME * 2 if F[i].players[s].action >= 500 else OUTCOME
    for k in range(i + 1, min(len(F), i + span)):
        me, op = F[k].players[s].action, F[k].players[1 - s].action
        pm, po = F[k - 1].players[s].action, F[k - 1].players[1 - s].action
        if is_hit(op) and not is_hit(po):
            return "hit"
        if is_hit(me) and not is_hit(pm):
            return "lost"
        if is_block(op) and not is_block(po):
            return "blocked"
    return "whiff"


def tag(F):
    """Events of one match, both sides. Each: frame, round, side (actor), type, sub, outcome, dist."""
    ev = []
    n = len(F)
    last_def = [-999, -999]          # last frame each side was in a defensive state
    blocked_act = [0, 0]             # opponent's attack action while that side was last in blockstun
    last_atk = [-999, -999]          # last frame each side was in an attack action
    touched = [False, False]         # did the side's current attack action hit or get blocked
    back_run = [0, 0]                # consecutive grounded frames holding away from the opponent
    side_flip = [-999, -999]         # last frame the side crossed over its opponent
    rel = 0                          # which side P1 is on (sign), ignoring frames of exact overlap
    atk_start = [-999, -999]         # frame the side's current attack action began
    for i in range(1, n):
        f, g = F[i], F[i - 1]
        if f.match_state != 2 or g.match_state != 2 or f.current_round != g.current_round:
            last_def, last_atk, back_run = [-999, -999], [-999, -999], [0, 0]
            continue
        P, Q = f.players, g.players
        dist = abs(P[0].x - P[1].x)
        sgn = (P[0].x > P[1].x) - (P[0].x < P[1].x)
        if sgn and rel and sgn != rel:
            # whoever moved more since the last frame is the one who crossed over
            mover = 0 if abs(P[0].x - Q[0].x) >= abs(P[1].x - Q[1].x) else 1
            side_flip[mover] = i
        rel = sgn or rel
        for s in (0, 1):
            me, op, pm, po = P[s], P[1 - s], Q[s], Q[1 - s]
            base = dict(frame=i, round=f.current_round, side=s, dist=round(dist))

            # ---- mixup: `s` is the defender, the opponent is the actor
            crossed = i - side_flip[1 - s] <= 15
            if is_wrong_block(me.action) and not is_wrong_block(pm.action):
                ev.append(dict(base, side=1 - s, type="mixup", sub="wrong_block", outcome="blocked", crossup=crossed))
            elif (is_hit(me.action) and not is_hit(pm.action) and not is_attack(pm.action)
                  and 300 <= op.action < 400 and back_run[s] >= HOLD_BACK):
                ev.append(dict(base, side=1 - s, type="mixup", sub="hit_through_guard", outcome="hit", crossup=crossed))

            # ---- reversal / punish / whiff punish: `s` is the actor
            if is_attack(me.action) and not is_attack(pm.action):
                since_def = i - last_def[s]
                if since_def <= REV_WINDOW:
                    same = is_attack(op.action) and op.action == blocked_act[s]
                    pressing = dist <= PRESS_DIST and i - last_atk[1 - s] <= PRESS_WINDOW
                    if same:
                        ev.append(dict(base, type="punish", sub=kind(me.action), outcome=outcome(F, i, s), delay=since_def))
                    elif pressing:
                        ev.append(dict(base, type="reversal", sub=kind(me.action), outcome=outcome(F, i, s), delay=since_def))
                elif (is_attack(op.action) and not touched[1 - s] and dist <= PRESS_DIST
                      and i - atk_start[1 - s] >= WHIFF_AGE):
                    oa = op.action
                    res = "whiff"
                    for k in range(i + 1, min(n, i + OUTCOME)):
                        a, b = F[k].players[1 - s].action, F[k].players[s].action
                        if is_hit(a):
                            res = "hit"
                            break
                        if is_hit(b):
                            res = "lost"
                            break
                        if a != oa:
                            break
                    if res != "whiff":
                        ev.append(dict(base, type="whiff_punish", sub=kind(me.action), outcome=res))

            # ---- state for the next frame
            if is_defending(me.action):
                last_def[s] = i
            if is_block(me.action):
                if is_attack(op.action):
                    blocked_act[s] = op.action
            elif i - last_def[s] > REV_WINDOW:
                blocked_act[s] = 0
            if is_attack(me.action):
                last_atk[s] = i
                if me.action != pm.action:
                    touched[s] = False
                    atk_start[s] = i
                if (is_hit(op.action) and not is_hit(po.action)) or (is_block(op.action) and not is_block(po.action)):
                    touched[s] = True
            back_run[s] = back_run[s] + 1 if (me.y <= 0 and away(me, op) and not is_hit(me.action)) else 0
    return ev


def fight_minutes(F):
    return sum(f.match_state == 2 for f in F) / 3600


def summarise(acc, label):
    print(f"\n[{label}] {acc['matches']} matches, {acc['minutes']:.1f} min")
    for who in sorted(acc["by"]):
        c = acc["by"][who]
        m = max(acc["minutes"], 1e-9)
        print(f"  {who}")
        for t in ("reversal", "punish", "whiff_punish"):
            tot = collections.Counter()
            for (tt, sub, out), v in c.items():
                if tt == t:
                    tot[out] += v
            nall = sum(tot.values())
            if not nall:
                print(f"    {t:13s} 0")
                continue
            subs = collections.Counter()
            for (tt, sub, out), v in c.items():
                if tt == t:
                    subs[sub] += v
            print(f"    {t:13s} {nall:4d} ({nall / m:.2f}/min)  hit {100 * tot['hit'] / nall:.0f}%  lost {100 * tot['lost'] / nall:.0f}%"
                  f"  blocked {100 * tot['blocked'] / nall:.0f}%  whiff {100 * tot['whiff'] / nall:.0f}%  | {dict(subs)}")
        mx = {sub: v for (tt, sub, out), v in c.items() if tt == "mixup"}
        nm = sum(mx.values())
        print(f"    {'mixup':13s} {nm:4d} ({nm / m:.2f}/min)  {mx}  crossup {c[('crossup', '', '')]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--live", action="store_true", help="data/live_shards: AI vs people (sides named AI / human)")
    src.add_argument("--observed", type=int, metavar="N", help="latest N live-agent observed traces (AI is P1 view side 0)")
    src.add_argument("--recorded", type=Path, help="directory of recorded matches (m*.npz), sides named P1 / P2")
    src.add_argument("--humans", type=int, metavar="N", help="N random matches of the human corpus")
    ap.add_argument("--since", default="", help="--live: played_at >= this (YYYY-MM-DD HH:MM)")
    ap.add_argument("--char", type=int, help="only matches with this character (for --humans: tag only that side)")
    ap.add_argument("--timeline", action="store_true", help="print every event")
    ap.add_argument("--out", type=Path, help="JSONL output (default data/events/<source>.jsonl)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    jobs = []   # (name, path, {side: label})
    if a.live:
        d = ROOT / "data" / "live_shards"
        for line in (d / "index.jsonl").read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("vs_com") or r.get("ai_fault") or r.get("ai_side") is None or r["played_at"] < a.since:
                continue
            s = r["ai_side"]
            if a.char is not None and a.char not in (r["p1_char"], r["p2_char"]):
                continue
            jobs.append((r["played_at"].replace(" ", "_").replace(":", ""), d / r["shard"], {s: "AI", 1 - s: "human"}))
        label = "live"
    elif a.observed:
        fs = sorted((ROOT / "data/live_agent/observed").glob("*.npz"))[-a.observed:]
        jobs = [(f.stem, f, {0: "AI", 1: "human"}) for f in fs]
        label = "observed"
    elif a.recorded:
        jobs = [(f.stem, f, {0: "P1", 1: "P2"}) for f in sorted(a.recorded.glob("m*.npz"))]
        label = a.recorded.name
    else:
        man = json.loads((ROOT / "data/cache/shards_v3_raw/manifest.json").read_text(encoding="utf8"))["shards"]
        rows = [m for m in man if a.char is None or a.char in (int(m["p1_char"]), int(m["p2_char"]))]
        random.Random(a.seed).shuffle(rows)
        for m in rows[:a.humans]:
            lab = {}
            for i in (0, 1):
                c = int(m[f"p{i + 1}_char"])
                lab[i] = "human" if a.char is None or c == a.char else "other"
            jobs.append((m["stem"], ROOT / "data" / "shards_v3" / (m["stem"] + ".npz"), lab))
        label = f"humans{'' if a.char is None else '_c%d' % a.char}"

    out = a.out or ROOT / "data" / "events" / f"{label}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    acc = dict(matches=0, minutes=0.0, by=collections.defaultdict(collections.Counter))
    with out.open("w", encoding="utf8") as fh:
        for name, path, lab in jobs:
            try:
                F = load(path)
            except Exception as e:  # unreadable shard: skip, say so
                print(f"skip {path.name}: {e}", file=sys.stderr)
                continue
            evs = tag(F)
            acc["matches"] += 1
            acc["minutes"] += fight_minutes(F)
            starts = {}
            for i, f in enumerate(F):
                if f.match_state == 2:
                    starts.setdefault(f.current_round, i)
            if a.timeline:
                print(f"\n== {name}")
            for e in evs:
                who = lab[e["side"]]
                e["match"], e["actor"] = name, who
                e["t"] = round((e["frame"] - starts.get(e["round"], e["frame"])) / 60, 1)
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
                acc["by"][who][(e["type"], e["sub"], e["outcome"])] += 1
                if e.get("crossup"):
                    acc["by"][who][("crossup", "", "")] += 1
                if a.timeline:
                    print(f"  r{e['round'] + 1} {e['t']:5.1f}s f{e['frame']:5d} {who:5s} {e['type']:12s} {e['sub']:17s} -> {e['outcome']:7s} dist {e['dist']}"
                          + (" crossup" if e.get("crossup") else ""))
    summarise(acc, label)
    print(f"\nevents -> {out}")


if __name__ == "__main__":
    main()
