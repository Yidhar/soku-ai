"""How well a delayed view and the extension packet the actor gets go together, on human ext-corpus matches.

  PYTHONPATH=python python tools/measure_delay_ext.py --matches 10 [--lags 0,1,2,4]

For each lag (fixed, Delay(n=lag, min_delay=lag)) and both sides of each match, every frame is pushed through
`env.Delay` with its packet and compared two ways:
  before: the packet of the newest frame (what info["ext"] was until 2026-12-11);
  after:  Delay.view_ext (own part from the newest frame, opponent part from the frame the view's opponent is from).
Reported: share of own / enemy / moving enemy objects of the view that `match_ext_objects` pairs with a packet
object, and share of frames whose opponent (action, sequence, pose) differs from the opponent of the frame whose
packet supplied the opponent part (0 means the pose tables read the packet of the same frame as the view).
"""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import protocol as w  # noqa: E402
from soku_ai.env import Delay  # noqa: E402
from soku_ai.model_v12 import match_ext_objects  # noqa: E402
from soku_ai.replay_ingest import load  # noqa: E402
from soku_ai.wire_cache_v12 import ext_bodies  # noqa: E402

DATA = Path("D:/thsoku/soku-ai/data")


def match_pairs(stem):
    frames = load(str(DATA / "shards_v3" / f"{stem}.npz"))[0]
    bodies = ext_bodies(DATA / "ext_corpus_v1" / f"{stem}.npz")
    if len(bodies) != len(frames):
        return None
    exts = []
    for f, b in zip(frames, bodies):
        try:
            exts.append(w.decode_ext(f.seq, b))
        except ValueError:
            exts.append(None)
    return frames, exts


def measure(frames, exts, side, lag):
    c = dict(own=[0, 0], enemy=[0, 0], moving=[0, 0], pose=[[0, 0], [0, 0]])
    d = Delay(lag, side, min_delay=lag if lag else None)
    for t, (f, e) in enumerate(zip(frames, exts)):
        if t and f.seq != frames[t - 1].seq + 1:
            d = Delay(lag, side, min_delay=lag if lag else None)
        view = d.push(f, e)
        if e is None or t < lag:
            continue
        src = frames[t - lag]          # the frame the view's opponent comes from
        o_view = view.players[1 - side]
        key_view = (o_view.action, o_view.sequence, o_view.pose)
        for k, packet in enumerate((e, d.view_ext)):
            # the opponent part of `packet` is from frame t (before) or t - lag (after)
            o_pk = f.players[1 - side] if k == 0 else src.players[1 - side]
            c["pose"][k][0] += key_view != (o_pk.action, o_pk.sequence, o_pk.pose)
            c["pose"][k][1] += 1
        for k, packet in enumerate((e, d.view_ext)):
            m = match_ext_objects(view.objects, packet)
            for o, eo in zip(view.objects, m):
                if o.owner not in (0, 1):
                    continue
                if k == 1:
                    grp = "own" if o.owner == side else "enemy"
                    c[grp][0] += eo is not None; c[grp][1] += 1
                    if o.owner != side and (o.vx or o.vy):
                        c["moving"][0] += eo is not None; c["moving"][1] += 1
                else:
                    grp = "own_b" if o.owner == side else "enemy_b"
                    c.setdefault(grp, [0, 0])
                    c[grp][0] += eo is not None; c[grp][1] += 1
                    if o.owner != side and (o.vx or o.vy):
                        c.setdefault("moving_b", [0, 0])
                        c["moving_b"][0] += eo is not None; c["moving_b"][1] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=10)
    ap.add_argument("--lags", default="0,1,2,4")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    stems = sorted(p.stem for p in (DATA / "ext_corpus_v1").glob("*.npz"))
    random.Random(a.seed).shuffle(stems)
    pairs = []
    for s in stems:
        if len(pairs) >= a.matches:
            break
        if (DATA / "shards_v3" / f"{s}.npz").is_file():
            p = match_pairs(s)
            if p:
                pairs.append(p)
    pct = lambda v: f"{100 * v[0] / max(v[1], 1):5.1f}%"
    print(f"{len(pairs)} matches")
    print("lag | own obj match before/after | enemy obj before/after | moving enemy before/after | opp pose/packet mismatch before/after")
    for lag in (int(x) for x in a.lags.split(",")):
        tot = {}
        for frames, exts in pairs:
            for side in (0, 1):
                c = measure(frames, exts, side, lag)
                for k, v in c.items():
                    if k == "pose":
                        for j in (0, 1):
                            t = tot.setdefault(f"pose{j}", [0, 0]); t[0] += v[j][0]; t[1] += v[j][1]
                    else:
                        t = tot.setdefault(k, [0, 0]); t[0] += v[0]; t[1] += v[1]
        g = lambda k: tot.get(k, [0, 0])
        print(f"{lag:3d} | {pct(g('own_b'))} / {pct(g('own'))} | {pct(g('enemy_b'))} / {pct(g('enemy'))} | "
              f"{pct(g('moving_b'))} / {pct(g('moving'))} | {pct(g('pose0'))} / {pct(g('pose1'))}")


if __name__ == "__main__":
    main()
