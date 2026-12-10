"""Score one checkpoint against the fixed set of seven opponents and write the numbers as JSON.

The same comparison that was done by hand on 2026-12-09/10: the candidate plays N matches (default 12) against
each of six first-stage models (Reimu, Remilia, Marisa, Patchouli, Yuyuko, Alice) and the universal
human-imitation model (as Sakuya / Youmu), every model under the condition stored in its own checkpoint.
One game process per opponent, so seven worker trees starting at --worker-base are used at once.

  python scripts/eval_candidate.py --checkpoint data/<run>/best.pt --char 18 --out data/<run>/eval
Result: <out>/eval.json with wins, rounds, damage dealt/taken per minute, damage and hits per opening.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import protocol as w  # noqa: E402

OPPONENTS = (("0", "data/p10_v10_0_reimu/best.pt"), ("6", "data/p10_v10_6_remilia/best.pt"),
             ("1", "data/p10_v10_1_marisa/best.pt"), ("4", "data/p10_v10_4_patchouli/best.pt"),
             ("7", "data/p10_v10_7_yuyuko/best.pt"), ("3", "data/p10_v10_3_alice/best.pt"), ("u", "data/v10_bc_all.pt"))


def load(path):
    with np.load(path, allow_pickle=False) as z:
        data = z["wire"].tobytes()
        off = z["offsets"]
        return [w.decode(w.HEADER.unpack_from(data, int(a))[4], data[int(a) + 16:int(b)]) for a, b in zip(off, off[1:])]


def hit(a):
    return 50 <= a <= 107


def summarize(out):
    tot = dict(matches=0, wins=0, rounds_won=0, rounds_lost=0, fight=0, dealt=0, taken=0, openings=0, open_dmg=0, open_hits=0)
    per = {}
    for oid, _ in OPPONENTS:
        d, ow, om = out / f"vs{oid}", 0, 0
        rows = [json.loads(line) for line in open(d / "index.jsonl")] if (d / "index.jsonl").is_file() else []
        for row in rows:
            fr = load(d / row["shard"])
            won = row["score"][0] > row["score"][1]
            tot["matches"] += 1; om += 1; tot["wins"] += won; ow += won
            tot["rounds_won"] += row["score"][0]; tot["rounds_lost"] += row["score"][1]
            combo = None
            for t in range(1, len(fr)):
                f, p = fr[t], fr[t - 1]
                me, op, pm, po = f.players[0], f.players[1], p.players[0], p.players[1]
                if f.match_state != 2:
                    combo = None
                    continue
                tot["fight"] += 1
                if op.hp < po.hp and po.hp - op.hp < 6000:
                    tot["dealt"] += po.hp - op.hp
                if me.hp < pm.hp and pm.hp - me.hp < 6000:
                    tot["taken"] += pm.hp - me.hp
                if combo is None and hit(op.action) and not hit(po.action):
                    combo = [0, 0]; tot["openings"] += 1
                if combo is not None:
                    if op.hp < po.hp:
                        combo[0] += po.hp - op.hp; combo[1] += 1
                    if not hit(op.action):
                        tot["open_dmg"] += combo[0]; tot["open_hits"] += combo[1]; combo = None
        per[oid] = [ow, om]
    mins = max(1e-9, tot["fight"] / 3600)
    return dict(matches=tot["matches"], wins=tot["wins"], rounds=[tot["rounds_won"], tot["rounds_lost"]],
                dealt_per_min=round(tot["dealt"] / mins), taken_per_min=round(tot["taken"] / mins),
                damage_per_opening=round(tot["open_dmg"] / max(1, tot["openings"])),
                hits_per_opening=round(tot["open_hits"] / max(1, tot["openings"]), 2), fight_minutes=round(mins, 1),
                per_opponent=per)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--char", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--matches", type=int, default=12)
    p.add_argument("--worker-base", type=int, default=0)
    p.add_argument("--only", help="comma separated opponent keys (default: all seven)")
    p.add_argument("--recorder-args", default="", help="extra arguments passed to every record_games.py call, e.g. \"--netplay-like 0\"")
    p.add_argument("--vs-script", action="store_true",
                   help="play the in-process th123_ai scripts (the user's \"神AI\") of the same seven characters instead of the models")
    p.add_argument("--deck-pool", default="data/deck_pool_v1.json",
                   help="opponents draw their decks from this pool, same draws for every candidate ('none': slot 0 as before)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": "python"}
    flags = dict(creationflags=0x4000) if os.name == "nt" else {}
    todo = [o for o in OPPONENTS if not a.only or o[0] in a.only.split(",")]
    procs, t0 = [], time.time()
    for k, (oid, opath) in enumerate(todo):
        opps = ",".join(["2", "5"] * (a.matches // 2)) if oid == "u" else ",".join([oid] * a.matches)
        if a.vs_script:
            opps = ",".join([{"u": "5"}.get(oid, oid)] * a.matches)
        cmd = [sys.executable, "-u", os.environ.get("SOKU_RECORDER", "scripts/record_games.py"), "--checkpoint", a.checkpoint, "--char", str(a.char),
               "--opponents", opps, *(["--opponent-script", "auto", "--script-seed", str(1000 * (k + 1))] if a.vs_script else ["--opponent-checkpoint", opath]), "--worker", str(a.worker_base + k), "--out", str(a.out / f"vs{oid}")]
        cmd += a.recorder_args.split()
        if a.deck_pool != "none":
            cmd += ["--opponent-deck-pool", a.deck_pool, "--deck-seed", str(k + 1)]
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(a.out / f"vs{oid}.log", "wb"), stderr=subprocess.STDOUT, **flags))
    for proc in procs:
        proc.wait()
    res = summarize(a.out)
    res.update(checkpoint=a.checkpoint, char=a.char, seconds=round(time.time() - t0), vs_script=a.vs_script, recorder_args=a.recorder_args,
               protocol="slot0" if a.deck_pool == "none" else "pool:" + os.path.basename(a.deck_pool) + "+pro_decks@" + time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(ROOT / "data/pro_decks_v1.json"))))
    (a.out / "eval.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
