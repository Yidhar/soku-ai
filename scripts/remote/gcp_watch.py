"""Babysit the GCP training machines from the Windows box (one pass every few minutes).

For every machine of the two projects:
  * a stopped (preempted) spot machine is started again and its slots are restarted, runs resume from latest.pt;
  * when a training run of the job list finishes, its best checkpoint and the model it started from are scored
    on that machine with scripts/eval_candidate.py (84 matches each, containers soku-ev-*);
  * when both scores exist, best.pt, the validation files and both eval.json are copied to data/<run>/ here.
The script prints one line per event and exits after a pass that collected something (so the caller is told),
or when nothing is left to do. State: data/gen/watch_state.json. Re-run it to continue."""
import json, os, subprocess, sys, time
ROOT = "D:/thsoku/soku-ai"; KEY = "C:/Users/yidhar/.ssh/id_rsa"; PROJECTS = ("<gcp-project-a>", "<gcp-project-b>")
SSH = f'-o BatchMode=yes -o ConnectTimeout=25 -o StrictHostKeyChecking=accept-new -i {KEY}'
STATE = f"{ROOT}/data/gen/watch_state.json"
os.makedirs(os.path.dirname(STATE), exist_ok=True)
state = json.load(open(STATE)) if os.path.isfile(STATE) else {}
def save(): json.dump(state, open(STATE, "w"), indent=1)
def log(msg): print(time.strftime("%H:%M:%S ") + msg, flush=True)
def run(cmd, timeout=600):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding="utf8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess(cmd, 124, "", "timeout")
def ssh(ip, remote, timeout=600): return run(f'ssh {SSH} ubuntu@{ip} "{remote}"', timeout)
def machines():
    out = []
    for p in PROJECTS:
        r = run(f"gcloud compute instances list --project {p} --format=json")
        for i in json.loads(r.stdout or "[]"):
            if i["name"].startswith("soku-train-"):
                out.append(dict(name=i["name"], project=p, zone=i["zone"].rsplit("/", 1)[-1], status=i["status"],
                                ip=(i["networkInterfaces"][0].get("accessConfigs") or [{}])[0].get("natIP")))
    return out
passes = 0; got = 0; t_start = time.time(); BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 6
while True:
    passes += 1; collected = False; pending = 0
    for m in machines():
        if m["status"] in ("TERMINATED", "STOPPED"):
            todo = [n for n, s in state.items() if s.get("machine") == m["name"] and s.get("stage") != "collected"]
            if state.get("_started_" + m["name"]) and not todo: continue          # finished machine, leave it off
            log(f"{m['name']} is stopped with work left: starting it again"); run(f"gcloud compute instances start {m['name']} --project {m['project']} --zone {m['zone']} --quiet"); pending += 1; continue
        if m["status"] != "RUNNING" or not m["ip"]: pending += 1; continue
        r = ssh(m["ip"], "python3 /nfs/datas/soku-ai/scripts/remote/gcp_status.py", 90)
        try: st = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception: log(f"{m['name']}: no status ({r.stderr.strip()[-80:]})"); pending += 1; continue
        state["_started_" + m["name"]] = True
        unfinished = [j for j in st["jobs"] if not j["done"] and not j["failed"]]
        if unfinished and not any(c.startswith("soku-s") for c in st["containers"]):
            log(f"{m['name']}: jobs left but no slot container (after a restart?): starting slots and the idle guard")
            ssh(m["ip"], "cd /nfs/datas/soku-ai && ./start_slot_jobs.sh s1 16 >/dev/null; ./start_slot_jobs.sh s2 16 >/dev/null; pgrep -f gcp_idle_guard >/dev/null || (setsid nohup bash gcp_idle_guard.sh >/dev/null 2>&1 < /dev/null &)", 180)
        pending += len(unfinished)
        evaluating = any(c.startswith("soku-ev-") for c in st["containers"])
        for j in st["jobs"]:
            if not j["done"]: continue
            s = state.setdefault(j["name"], dict(machine=m["name"], stage="trained", char=j["char"], init=j["init"]))
            if s["stage"] == "trained" and not evaluating:
                log(f"{m['name']}: {j['name']} finished training, scoring it and its starting model")
                ssh(m["ip"], f"cd /nfs/datas/soku-ai && ./start_eval.sh cand_{j['name']} data/{j['name']}/best.pt {j['char']} 0 >/dev/null && ./start_eval.sh base_{j['name']} {j['init']} {j['char']} 7 >/dev/null", 240)
                s["stage"] = "evaluating"; evaluating = True; save()
            if s["stage"] == "evaluating":
                c, b = st["evals"].get(f"cand_{j['name']}"), st["evals"].get(f"base_{j['name']}")
                if c and b:
                    dst = f"{ROOT}/data/{j['name']}"; os.makedirs(dst, exist_ok=True)
                    run(f'scp -q {SSH} ubuntu@{m["ip"]}:/nfs/datas/soku-ai/data/{j["name"]}/best.pt ubuntu@{m["ip"]}:/nfs/datas/soku-ai/data/{j["name"]}/metrics.jsonl "{dst}/"')
                    run(f'scp -q {SSH} "ubuntu@{m["ip"]}:/nfs/datas/soku-ai/data/{j["name"]}/validation_*.json" "{dst}/"')
                    json.dump(dict(candidate=c, base=b), open(f"{dst}/eval_pair.json", "w"), indent=1)
                    ssh(m["ip"], f"docker rm -f soku-ev-cand_{j['name']} soku-ev-base_{j['name']} >/dev/null 2>&1", 60)
                    ok = os.path.isfile(f"{dst}/best.pt")
                    s.update(stage="collected" if ok else "evaluating", cand=[c["wins"], c["matches"]], base=[b["wins"], b["matches"]]); save(); collected = collected or ok
                    log(f"COLLECTED {j['name']}: candidate {c['wins']}/{c['matches']} (rounds {c['rounds'][0]}:{c['rounds'][1]}, dealt {c['dealt_per_min']} taken {c['taken_per_min']}) vs start {b['wins']}/{b['matches']} (rounds {b['rounds'][0]}:{b['rounds'][1]})")
            if s["stage"] != "collected": pending += 1
    save()
    got += int(collected)
    # report in batches: stop after BATCH passes that collected something, when all is done, or after 100 minutes
    if pending == 0 or got >= BATCH or time.time() - t_start > 6000: break
    time.sleep(180)
log("nothing left to do" if pending == 0 else "pass ended")
