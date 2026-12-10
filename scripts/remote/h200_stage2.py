"""Second stage on the H200 server: every character continues from its best model against the whole new roster.

Same slot mechanics as h200_slot.py (shared list, first slot to claim a character runs it, four resume attempts),
but each run starts from the character's finished first-stage model (`data/p10_v10_<id>_<name>/best.pt`; the live
second-stage models for Youmu and Utsuho) and uses the second-stage recipe of roster_queue.stage2_cmd. Runs go
to `data/p10d_v10_<id>_<name>`; the pool is everything finished at the moment the run starts."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "scripts")
sys.path.insert(0, "python")
import roster_queue as q  # noqa: E402

TARGET = 300
SLOT = os.environ.get("SLOT", "s0")
chars = [int(x) for x in sys.argv[1].split(",")]
INIT = {5: "data/p10c_v10_5_youmu_r2/best.pt", 18: "data/p10c_v10_18_utsuho_r2/best.pt"}
REWARD = {18: "clean_v10"}
EXTRA = ["data/p10_v10_18_utsuho/snapshot_000003703388.pt", "data/p10c_v10_18_utsuho_r2/best.pt",
         "data/p10c_v10_5_youmu_r2/best.pt"]


def run_name(c):
    return f"p10d_v10_{c}_{q.CHARACTER_NAMES[c]}"


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{SLOT}] " + msg
    print(line, flush=True)
    with open("data/h200_stage2.log", "a", encoding="utf8") as fh:
        fh.write(line + "\n")


def complete(c):
    out = Path("data") / run_name(c)
    return (out / "early_stop.json").is_file() or (q.run_updates(out) or 0) >= TARGET


def first_stage_done(c):
    return (q.run_dir(c) / "best.pt").is_file() and (q.ppo_updates(c) or 0) >= 400


def claim(c):
    path = Path(f"data/h200_s2_claim_{c}")
    try:
        with open(path, "x", encoding="utf8") as fh:
            fh.write(SLOT)
        return True
    except FileExistsError:
        return path.read_text(encoding="utf8").strip() == SLOT


def best_validation(c):
    best = None
    for vf in (Path("data") / run_name(c)).glob("validation_*.json"):
        val = json.loads(vf.read_text(encoding="utf8"))
        gate = val.get("best_gate") or {}
        if "score" in gate and gate.get("passed") and not val.get("alarms"):
            neu, com = val.get("neural") or {}, val.get("com_script") or val.get("com_lunatic") or {}
            cand = (float(gate["score"]), f"neural {neu.get('bo3_wins')}/{neu.get('total')} com {com.get('bo3_wins')}/{com.get('total')}")
            best = max(best, cand) if best else cand
    return f"best validation {best[0]:.3f} ({best[1]})" if best else "no validation passed the gate"


for c in chars:
    name = q.CHARACTER_NAMES[c]
    init = INIT.get(c, f"data/p10_v10_{c}_{name}/best.pt")
    if complete(c) or not Path(init).is_file() or not claim(c):
        continue
    out = Path("data") / run_name(c)
    job = dict(name=run_name(c), char=c, reward=REWARD.get(c, "clean_v9"), seed=23)
    for attempt in range(1, 5):
        if complete(c):
            break
        done = q.run_updates(out)
        pool_file = Path(f"data/h200_s2_pool_{c}.json")
        if pool_file.is_file():
            pool = json.loads(pool_file.read_text(encoding="utf8"))
        else:
            everyone = sorted(q.CHARACTER_NAMES)
            ppo = [p for p in (*q.SEED_POOL, *EXTRA) if Path(p).is_file()]
            ppo += [f"data/p10_v10_{k}_{q.CHARACTER_NAMES[k]}/best.pt" for k in everyone if k not in (5, 18) and first_stage_done(k)]
            ppo += [f"data/{run_name(k)}/best.pt" for k in everyone if k != c and complete(k) and (Path("data") / run_name(k) / "best.pt").is_file()]
            human = [q.UNIVERSAL_BC] if Path(q.UNIVERSAL_BC).is_file() else []
            human += [f"data/v10_bc_{k}_{q.CHARACTER_NAMES[k]}.pt" for k in everyone if k != c and q.gate_passed(k)]
            pool = list(dict.fromkeys([*q.BASE_POOL, *ppo, *human]))
            pool_file.write_text(json.dumps(pool), encoding="utf8")
        start = out / "latest.pt" if done is not None else Path(init)
        cmd = q.stage2_cmd(job, start, pool, TARGET - (done or 0), fresh=done is None)
        cmd = [sys.executable, "-u", "run_ppo.py", *cmd[4:]]
        log(f"{name}: attempt {attempt}, {TARGET - (done or 0)} updates from {'update ' + str(done) if done else init}, pool={len(pool)} opponents")
        t0 = time.time()
        with open(f"data/{run_name(c)}.log", "ab") as o, open(f"data/{run_name(c)}.err", "ab") as e:
            rc = subprocess.run(cmd, stdout=o, stderr=e).returncode
        log(f"{name}: exit={rc} after {(time.time() - t0) / 60:.0f} min")
    log(f"{name}: {'DONE' if complete(c) else 'INCOMPLETE'} - {best_validation(c)}")
log("slot finished")
