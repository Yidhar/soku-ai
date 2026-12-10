"""Run one job of the h200_jobs.json kind on this machine (the Windows box): same second-stage recipe, four
resume attempts, below-normal priority so that a game being played is not disturbed.

usage: python scripts/remote/local_job.py '<job as json>'"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, "scripts")
sys.path.insert(0, "python")
import roster_queue as q  # noqa: E402

job = json.loads(sys.argv[1])
out, target = Path("data") / job["name"], int(job.get("updates", 300))
env = {**os.environ, "PYTHONPATH": "python", "PYTHONFAULTHANDLER": "1"}
BELOW_NORMAL = 0x4000 if os.name == "nt" else 0


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open("data/local_jobs.log", "a", encoding="utf8") as fh:
        fh.write(line + "\n")


def finished():
    return (out / "early_stop.json").is_file() or (q.run_updates(out) or 0) >= target


for attempt in range(1, 5):
    if finished():
        break
    done = q.run_updates(out)
    pool = [p for p in json.loads(Path(job["pool_file"]).read_text(encoding="utf8")) if Path(p).is_file()]
    start = out / "latest.pt" if done is not None else Path(job["init"])
    cmd = q.stage2_cmd(job, start, pool, target - (done or 0), fresh=done is None) + [str(x) for x in job.get("extra_args", [])]
    log(f"{job['name']}: attempt {attempt}, {target - (done or 0)} updates from {'update ' + str(done) if done else job['init']}, "
        f"reward={job['reward']}, pool={len(pool)}, seed={job.get('seed', 23)}")
    t0 = time.time()
    with open(f"data/{job['name']}.log", "ab") as o, open(f"data/{job['name']}.err", "ab") as e:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=o, stderr=e, creationflags=BELOW_NORMAL).returncode
    log(f"{job['name']}: exit={rc} after {(time.time() - t0) / 60:.0f} min")
log(f"{job['name']}: {'DONE' if finished() else 'INCOMPLETE'}")
