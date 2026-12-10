"""Runs ON a training machine: print one JSON line describing its jobs, finished runs and evaluations."""
import json, os, glob, subprocess
os.chdir("/nfs/datas/soku-ai")
jobs = json.load(open("data/h200_jobs.json")) if os.path.isfile("data/h200_jobs.json") else []
log = open("data/h200_jobs.log").read() if os.path.isfile("data/h200_jobs.log") else ""
out = {"jobs": [], "evals": {}, "containers": subprocess.run("docker ps --format '{{.Names}}'", shell=True, capture_output=True, text=True).stdout.split()}
for j in jobs:
    n = j["name"]; m = f"data/{n}/metrics.jsonl"
    out["jobs"].append({"name": n, "char": j.get("char"), "init": j.get("init"), "updates": sum(1 for _ in open(m)) if os.path.isfile(m) else 0,
                        "target": j.get("updates", 300), "done": f"{n}: DONE" in log, "failed": f"{n}: INCOMPLETE" in log})
for d in glob.glob("data/eval_*"):
    f = os.path.join(d, "eval.json")
    out["evals"][os.path.basename(d)[5:]] = json.load(open(f)) if os.path.isfile(f) else None
print(json.dumps(out))
