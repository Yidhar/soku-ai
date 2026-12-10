"""Job list runner for the H200 slots (runs inside a slot container, after or instead of h200_stage2.py).

Reads `data/h200_jobs.json`, a list worked through in order; every slot takes the first job nobody has claimed
(`data/h200_job_claim_<name>`), runs it to the end (four resume attempts), then looks at the list again, so jobs
can be appended while slots are running. Two kinds of job:

  {"name": ..., "char": 5, "init": "data/.../best.pt", "reward": "minimal_v1", "pool_file": "data/....json",
   "updates": 300, "seed": 23, "extra_args": ["--gamma", "0.999"]}
   (optional "set_args": {"--workers": "4"} replaces a recipe value, "drop_args": ["--standby-workers"] removes a flag)
      one training run with the second-stage recipe (roster_queue.stage2_cmd); only what the job names differs.

  {"name": "stage2_9", "stage2_char": 9}
      the ordinary second stage of one character (h200_stage2.py), e.g. one that was held back with a claim
      file containing "hold" so that other jobs could go first.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "scripts")
sys.path.insert(0, "python")
import roster_queue as q  # noqa: E402

SLOT = os.environ.get("SLOT", "s0")
JOBS = Path("data/h200_jobs.json")


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"[{SLOT}] " + msg
    print(line, flush=True)
    with open("data/h200_jobs.log", "a", encoding="utf8") as fh:
        fh.write(line + "\n")


def claim(name):
    path = Path(f"data/h200_job_claim_{name}")
    try:
        with open(path, "x", encoding="utf8") as fh:
            fh.write(SLOT)
        return True
    except FileExistsError:
        return path.read_text(encoding="utf8").strip() == SLOT


def finished(job):
    if "stage2_char" in job:
        out = Path("data") / f"p10d_v10_{job['stage2_char']}_{q.CHARACTER_NAMES[int(job['stage2_char'])]}"
        target = 300
    else:
        out, target = Path("data") / job["name"], int(job.get("updates", 300))
    return (out / "early_stop.json").is_file() or (q.run_updates(out) or 0) >= target


def best_validation(out):
    best = None
    for vf in Path(out).glob("validation_*.json"):
        val = json.loads(vf.read_text(encoding="utf8"))
        gate = val.get("best_gate") or {}
        if "score" in gate:
            neu, com = val.get("neural") or {}, val.get("com_script") or val.get("com_lunatic") or {}
            cand = (float(gate["score"]), bool(gate.get("passed") and not val.get("alarms")),
                    f"neural {neu.get('bo3_wins')}/{neu.get('total')} com {com.get('bo3_wins')}/{com.get('total')}")
            best = max(best, cand) if best else cand
    return f"best validation {best[0]:.3f} ({best[2]}, gate {'passed' if best[1] else 'not passed'})" if best else "no validation"


def run_training(job):
    out, target = Path("data") / job["name"], int(job.get("updates", 300))
    for attempt in range(1, 5):
        if finished(job):
            break
        done = q.run_updates(out)
        pool = [p for p in json.loads(Path(job["pool_file"]).read_text(encoding="utf8")) if Path(p).is_file()]
        start = out / "latest.pt" if done is not None else Path(job["init"])
        cmd = q.stage2_cmd(job, start, pool, target - (done or 0), fresh=done is None)
        for flag, value in job.get("set_args", {}).items():      # e.g. fewer workers on a small machine
            cmd[cmd.index(flag) + 1] = str(value)
        cmd = [x for x in cmd if x not in job.get("drop_args", [])]
        cmd = [sys.executable, "-u", "run_ppo.py", *cmd[4:], *[str(x) for x in job.get("extra_args", [])]]
        log(f"{job['name']}: attempt {attempt}, {target - (done or 0)} updates from "
            f"{'update ' + str(done) if done else job['init']}, reward={job['reward']}, pool={len(pool)}, "
            f"extra={' '.join(str(x) for x in job.get('extra_args', [])) or '-'}")
        t0 = time.time()
        with open(f"data/{job['name']}.log", "ab") as o, open(f"data/{job['name']}.err", "ab") as e:
            rc = subprocess.run(cmd, stdout=o, stderr=e).returncode
        log(f"{job['name']}: exit={rc} after {(time.time() - t0) / 60:.0f} min")
    log(f"{job['name']}: {'DONE' if finished(job) else 'INCOMPLETE'} - {best_validation(out)}")


def run_stage2(job):
    c = int(job["stage2_char"])
    held = Path(f"data/h200_s2_claim_{c}")
    if held.is_file() and held.read_text(encoding="utf8").strip() == "hold":
        held.unlink()
    log(f"{job['name']}: ordinary second stage of character {c}")
    rc = subprocess.run([sys.executable, "-u", "h200_stage2.py", str(c)]).returncode
    log(f"{job['name']}: h200_stage2 exit={rc}, {'DONE' if finished(job) else 'INCOMPLETE'}")


while True:
    jobs = json.loads(JOBS.read_text(encoding="utf8")) if JOBS.is_file() else []
    todo = next((j for j in jobs if not finished(j) and claim(j["name"])), None)
    if todo is None:
        log("no job left for this slot")
        break
    (run_stage2 if "stage2_char" in todo else run_training)(todo)
