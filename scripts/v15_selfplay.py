"""Closed loop: two V15 networks fight in the real engine; how often do they do things, compared with people?

  python -B scripts/v15_selfplay.py CKPT OUT.json --lanes 6 --fights 12 --frames 6000
Lanes are ordinary headless workers (weather as the game goes). Nothing is trained and nothing in the root changes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"scripts")]
GAME = "D:/thsoku/ft-youmu-cornerfix-1218/root"
CACHE = Path("D:/thsoku/soku-ai/data/cache/shards_v3_raw")
KINDS = {"jump": (6, 9), "dash forward": (200, 200), "dash back": (201, 201), "air dash": (202, 213), "flight": (214, 214),
         "melee": (300, 399), "shot": (400, 499), "skill": (500, 599), "spell": (600, 689), "card": (690, 698),
         "border escape": (220, 226)}
PAIRS = ((5, 18), (5, 5), (18, 18), (18, 5))


def rates(actions, live, keys):
    """Starts per 1000 fighting frames; shares of time; how often and how briefly keys are held. keys [n, 3] x y buttons"""
    live, keys = np.asarray(live, bool), np.asarray(keys)
    a = np.asarray(actions)[live]
    n = max(1, len(a))
    on = np.r_[True, a[1:] != a[:-1]]
    out = {k: 1000*int((on & (a >= lo) & (a <= hi)).sum())/n for k, (lo, hi) in KINDS.items()}
    out.update({"% standing or walking": 100*float(((a <= 5) | (a == 10)).mean()), "% guarding": 100*float(((a >= 150) & (a <= 166)).mean()),
                "% being hit": 100*float(((a >= 50) & (a <= 114)).mean())})
    for name, k in (("stick", keys[live][:, :2]), ("key", keys[live])):
        turn = np.flatnonzero(np.r_[True, (k[1:] != k[:-1]).any(1)]) if len(k) else np.zeros(0, int)
        out[f"new {name}"] = 1000*len(turn)/n
        out[f"% {name} held 1-3 frames"] = 100*float((np.diff(turn) <= 3).mean()) if len(turn) > 1 else 0.0
    return out, n


def human(char):
    U, F, K = (np.load(CACHE/f"{k}.npy", mmap_mode="r") for k in ("p_u16", "frame_meta", "p_i8"))
    got, n = [], []
    for s in json.loads((CACHE/"manifest.json").read_text(encoding="utf-8"))["shards"]:
        for side in (0, 1):
            if s[f"p{side+1}_char"] == char:
                a, b = s["frame_start"], s["frame_end"]
                r, k = rates(U[a:b, side, 0].astype(int), F[a:b, 5] == 2, K[a:b, side, 2:5].astype(int))
                got.append(r)
                n.append(k)
        if len(got) >= 200:
            break
    return {k: float(np.average([g[k] for g in got], weights=n)) for k in got[0]}


def fight(job):
    ckpt, lane, chars, seed, frames, temperature = job
    import torch
    torch.set_num_threads(1)
    import v15_leak_scan as S
    S.low_priority(Path(GAME))
    os.environ["SOKU_AI_ROOT"] = GAME
    os.environ.pop("SOKU_L5_TEST", None)
    from soku_ai import bc_v15, play_v15
    from soku_ai.env import HeadlessBattleEnv
    from soku_ai.trial_l5_native import tick
    net, _ = bc_v15.load(ckpt)
    nets = {c: play_v15.LiveNet(net, c) for c in set(chars)}
    env = HeadlessBattleEnv("selfplay", worker=lane, port=25793+lane, p1_char=chars[0], p2_char=chars[1], delay=0, delay_min=0, ext=True)
    pilots = [play_v15.PilotV15(nets[c], s, temperature=temperature, sample_seed=seed*2+s) for s, c in enumerate(chars)]
    acts, held, live, hp, spent, late = ([], []), ([], []), [], [], [], [0, 0]
    try:
        env.reset()
        import psutil
        psutil.Process(env.proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        f, e = env.current, env.current_ext
        for _ in range(frames):
            t = time.perf_counter()
            keys = [p(f, e) for p in pilots]
            spent.append((time.perf_counter()-t)/2)
            for p, a, k in zip(f.players, acts, held):
                a.append(p.action)
                k.append((p.kx, p.ky, p.buttons & 63))
            live.append(f.match_state == 2)
            hp.append((f.players[0].hp, f.players[1].hp, f.p1_wins, f.p2_wins))
            f, e = tick(env, *keys)
            if f.match_state == 2:                                         # the key has to be the one this frame ran on
                for s, (q, k) in enumerate(zip(f.players, keys)):
                    late[s] += (q.kx, q.ky, q.buttons & 63) != tuple(k)
            if max(f.p1_wins, f.p2_wins) >= 2:
                break
    finally:
        env.close(abandon=True)
    q = np.maximum(np.asarray([h[:2] for h in hp]), 0)
    lost = np.maximum(0, -np.diff(q, axis=0))*np.asarray(live[1:])[:, None]
    drop = lost.sum(1)
    # longest stretch without 400 damage in total: a fight where nothing happens
    c, worst, j = np.r_[0, np.cumsum(drop)], 0, 0
    for i in range(len(c)):
        while c[i]-c[j] >= 400:
            j += 1
        worst = max(worst, i-j)
    return dict(chars=chars, seed=seed, frames=len(live), wins=(f.p1_wins, f.p2_wins), finished=max(f.p1_wins, f.p2_wins) >= 2,
                quiet=worst, lost=lost.sum(0).tolist(), key_not_applied=late, damage_per_1000=1000*float(drop.sum())/max(1, sum(live)),
                rates=[rates(a, live, k) for a, k in zip(acts, held)], ms=[round(1e3*float(np.percentile(spent[60:], z)), 2) for z in (50, 99)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("out", type=Path)
    ap.add_argument("--lanes", type=int, default=6)
    ap.add_argument("--fights", type=int, default=12)
    ap.add_argument("--frames", type=int, default=6000)
    ap.add_argument("--temperature", type=float, default=1.0)
    a = ap.parse_args()
    jobs = [(a.ckpt, 21+i % a.lanes, PAIRS[i % len(PAIRS)], i, a.frames, a.temperature) for i in range(a.fights)]
    done = []
    for k in range(0, len(jobs), a.lanes):                                 # a lane is one game directory: never two at once
        with ProcessPoolExecutor(a.lanes) as pool:
            for r in pool.map(fight, jobs[k:k+a.lanes]):
                done.append(r)
                print({q: r[q] for q in ("chars", "frames", "wins", "quiet", "lost", "key_not_applied", "ms")}, flush=True)
    table = {}
    for c, name in ((5, "youmu"), (18, "utsuho")):
        mine = [r["rates"][s] for r in done for s in (0, 1) if r["chars"][s] == c]
        if not mine:
            continue
        people, n = human(c), [w for _, w in mine]
        table[name] = {k: dict(network=round(float(np.average([m[k] for m, _ in mine], weights=n)), 2), human=round(people[k], 2)) for k in people}
        print(name)
        for k, v in table[name].items():
            print(f"  {k:24s} {v['network']:8.2f}  human {v['human']:8.2f}  x{v['network']/max(v['human'], 1e-9):.2f}")
    a.out.write_text(json.dumps(dict(ckpt=a.ckpt, fights=done, table=table), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
