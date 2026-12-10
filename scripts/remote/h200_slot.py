"""One training slot on the H200 server: runs the roster recipe for a list of characters, one after another.
Runs inside the soku-wine container with the slot directory mounted at /soku-ai and the shared data directory at
/soku-ai/data. A character starts once its BC specialist (with a passed gate file) has been copied into data/."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "scripts")
sys.path.insert(0, "python")
import roster_queue as q  # noqa: E402

TARGET = 400
SLOT = os.environ.get("SLOT", "s0")
chars = [int(x) for x in sys.argv[1].split(",")]


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{SLOT}] " + msg
    print(line, flush=True)
    with open("data/h200_slots.log", "a", encoding="utf8") as fh:
        fh.write(line + "\n")


def complete(c):
    return (q.run_dir(c) / "early_stop.json").is_file() or (q.ppo_updates(c) or 0) >= TARGET


def best_validation(c):
    best = None
    for vf in q.run_dir(c).glob("validation_*.json"):
        val = json.loads(vf.read_text(encoding="utf8"))
        gate = val.get("best_gate") or {}
        if "score" in gate and gate.get("passed") and not val.get("alarms"):
            neu, com = val.get("neural") or {}, val.get("com_script") or val.get("com_lunatic") or {}
            cand = (float(gate["score"]), f"neural {neu.get('bo3_wins')}/{neu.get('total')} com {com.get('bo3_wins')}/{com.get('total')}")
            best = max(best, cand) if best else cand
    return f"best validation {best[0]:.3f} ({best[1]})" if best else "no validation passed the gate"


def claim(c):
    """Every slot is given the same character list; a character belongs to the first slot that claims it."""
    path = Path(f"data/h200_claim_{c}")
    try:
        with open(path, "x", encoding="utf8") as fh:
            fh.write(SLOT)
        return True
    except FileExistsError:
        return path.read_text(encoding="utf8").strip() == SLOT


for c in chars:
    name = q.CHARACTER_NAMES[c]
    if complete(c) or not claim(c):
        continue
    waited = False
    while q.gate_passed(c) is None and not complete(c):
        if not waited:
            log(f"{name}: waiting for the BC specialist to be copied in")
            waited = True
        time.sleep(60)
    if not complete(c) and not q.gate_passed(c):
        log(f"{name}: BC gate failed, skipped")
        continue
    for attempt in range(1, 5):
        if complete(c):
            break
        done = q.ppo_updates(c)
        pool_file = Path(f"data/h200_pool_{c}.json")
        if pool_file.is_file():
            pool = json.loads(pool_file.read_text(encoding="utf8"))
        else:
            others = [k for k in sorted(q.CHARACTER_NAMES) if k != c]
            ppo = [p for p in q.SEED_POOL if Path(p).is_file()]
            ppo += [f"data/p10_v10_{k}_{q.CHARACTER_NAMES[k]}/best.pt" for k in others
                    if (q.run_dir(k) / "best.pt").is_file() and complete(k)]
            human = [q.UNIVERSAL_BC] if Path(q.UNIVERSAL_BC).is_file() else []
            human += [f"data/v10_bc_{k}_{q.CHARACTER_NAMES[k]}.pt" for k in others if q.gate_passed(k)]
            pool = [*q.BASE_POOL, *ppo, *human]
            pool_file.write_text(json.dumps(pool), encoding="utf8")
        init = q.run_dir(c) / "latest.pt" if done is not None else q.bc_path(c)
        cmd = q.ppo_cmd(c, init, pool, TARGET - (done or 0))
        cmd = [sys.executable, "-u", "run_ppo.py", *cmd[4:]]
        log(f"{name}: attempt {attempt}, {TARGET - (done or 0)} updates from {'update ' + str(done) if done else 'BC'}, pool={len(pool)} opponents")
        t0 = time.time()
        with open(f"data/p10_v10_{c}_{name}.log", "ab") as out, open(f"data/p10_v10_{c}_{name}.err", "ab") as err:
            rc = subprocess.run(cmd, stdout=out, stderr=err).returncode
        log(f"{name}: exit={rc} after {(time.time() - t0) / 60:.0f} min")
    log(f"{name}: {'DONE' if complete(c) else 'INCOMPLETE'} - {best_validation(c)}")
log("slot finished")
