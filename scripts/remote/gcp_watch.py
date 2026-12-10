"""Babysit the GCP training machines from the Windows box (one pass every few minutes).

For every machine of the two projects:
  * a stopped (preempted) spot machine is started again and its slots are restarted, runs resume from latest.pt;
  * when a training run of the job list finishes, its best checkpoint and the model it started from are scored
    on that machine with scripts/eval_candidate.py (84 matches each, containers soku-ev-*);
  * when both scores exist, best.pt, the validation files and both eval.json are copied to data/<run>/ here.
The script prints one line per event and exits after a pass that collected something (so the caller is told),
or when nothing is left to do. State: data/gen/watch_state.json. Re-run it to continue."""
import json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
ROOT = "D:/thsoku/soku-ai"; KEY = "C:/Users/yidhar/.ssh/id_rsa"; PROJECTS = ("daddt-499004", "noob-508102")
SSH = f'-o BatchMode=yes -o ConnectTimeout=25 -o StrictHostKeyChecking=accept-new -i {KEY}'
STATE = f"{ROOT}/data/gen/watch_state.json"
os.makedirs(os.path.dirname(STATE), exist_ok=True)
state = json.load(open(STATE)) if os.path.isfile(STATE) else {}
LOCK = threading.RLock()
def save():
    # threads change the state while another one writes it: retry a dump that saw a change mid-way
    with LOCK:
        for _ in range(20):
            try: txt = json.dumps(state, indent=1); break
            except RuntimeError: time.sleep(0.05)
        else: return
        open(STATE + ".tmp", "w").write(txt); os.replace(STATE + ".tmp", STATE)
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
def handle(m):
    """One machine; returns (pending, collected). Machines are handled in parallel."""
    pending = 0; collected = False
    # Spot VMs come back with new ephemeral IPs that other machines of ours used before: forget the old host
    # key of an IP when the machine behind it changed, then accept the new one.
    if m.get("ip") and state.get("_ip_" + m["name"]) != m["ip"]:
        with LOCK: run(f"ssh-keygen -R {m['ip']}", 30)
        state["_ip_" + m["name"]] = m["ip"]; save()
    if m["status"] in ("TERMINATED", "STOPPED"):
        todo = [n for n, s in list(state.items()) if isinstance(s, dict) and s.get("machine") == m["name"] and s.get("stage") != "collected"]
        # runs still training when the machine stopped have no entry above: remember them from the last status read
        todo += state.get("_training_" + m["name"], [])
        # a machine started before this was tracked: we do not know, so look once
        if state.get("_started_" + m["name"]) and "_training_" + m["name"] not in state: todo.append("?")
        if state.get("_started_" + m["name"]) and not todo: return 0, False          # finished machine, leave it off
        log(f"{m['name']} is stopped with work left: starting it again"); run(f"gcloud compute instances start {m['name']} --project {m['project']} --zone {m['zone']} --quiet"); return pending + 1, collected
    if m["status"] != "RUNNING" or not m["ip"]: return pending + 1, collected
    r = ssh(m["ip"], "python3 /nfs/datas/soku-ai/scripts/remote/gcp_status.py", 90)
    if "Host key verification failed" in r.stderr:   # the IP was another of our machines' before: drop the stale key
        with LOCK: run(f"ssh-keygen -R {m['ip']}", 30)
        r = ssh(m["ip"], "python3 /nfs/datas/soku-ai/scripts/remote/gcp_status.py", 90)
    try: st = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: log(f"{m['name']}: no status ({r.stderr.strip()[-80:]})"); return pending + 1, collected
    state["_started_" + m["name"]] = True
    unfinished = [j for j in st["jobs"] if not j["done"] and not j["failed"]]
    state["_training_" + m["name"]] = [j["name"] for j in unfinished]
    if unfinished and not any(c.startswith("soku-s") for c in st["containers"]):
        log(f"{m['name']}: jobs left but no slot container (after a restart?): starting slots and the idle guard")
        ssh(m["ip"], "cd /nfs/datas/soku-ai && ./start_slot_jobs.sh s1 16 >/dev/null; ./start_slot_jobs.sh s2 16 >/dev/null; pgrep -f gcp_idle_guard >/dev/null || (setsid nohup bash gcp_idle_guard.sh >/dev/null 2>&1 < /dev/null &)", 180)
    pending += len(unfinished)
    evaluating = any(c.startswith("soku-ev-") for c in st["containers"])
    for j in st["jobs"]:
        if not j["done"]: continue
        s = state.setdefault(j["name"], dict(machine=m["name"], stage="trained", char=j["char"], init=j["init"]))
        if s["stage"] == "trained" and ssh(m["ip"], f"test -f /nfs/datas/soku-ai/data/{j['name']}/best.pt", 60).returncode != 0:
            # Ended without a best checkpoint (an early stop before the first validation): nothing to score.
            es = ssh(m["ip"], f"cat /nfs/datas/soku-ai/data/{j['name']}/early_stop.json 2>/dev/null", 60).stdout
            reason = (json.loads(es).get("reason") if es.strip().startswith("{") else None) or "no best.pt"
            log(f"{m['name']}: {j['name']} ended without a best checkpoint ({reason}): skipped")
            s["stage"] = "collected"; s["failed"] = reason; save(); continue
        just_started = False
        busy = [x.get("wb") for n, x in list(state.items()) if isinstance(x, dict) and x.get("machine") == m["name"] and x.get("stage") == "evaluating"]
        free_wb = [w for w in (0, 14) if w not in busy]
        if s["stage"] == "trained" and free_wb:
            # Two runs can be scored at once on a machine: game trees 0-13 and 14-27 of the evaluation slot.
            wb = free_wb[0]
            log(f"{m['name']}: {j['name']} finished training, scoring it against the models and against the scripted AI (trees {wb}+)")
            ssh(m["ip"], f"cd /nfs/datas/soku-ai && SLOT_TREES=28 bash make_slot.sh ev >/dev/null; ./start_eval.sh cand_{j['name']} data/{j['name']}/best.pt {j['char']} {wb} >/dev/null && ./start_eval.sh scr_{j['name']} data/{j['name']}/best.pt {j['char']} {wb + 7} --vs-script >/dev/null", 300)
            s["stage"] = "evaluating"; s["wb"] = wb; save(); just_started = True
        if s["stage"] == "evaluating":
            c, b = st["evals"].get(f"cand_{j['name']}"), st["evals"].get(f"scr_{j['name']}")
            if not just_started and not (c and b) and not any(x in (f"soku-ev-cand_{j['name']}", f"soku-ev-scr_{j['name']}") for x in st["containers"]):
                # The machine stopped (spot preemption / idle stop) while scoring: score again.
                log(f"{m['name']}: {j['name']} evaluation was interrupted, starting it again"); s["stage"] = "trained"; s.pop("wb", None); save(); continue
            if c and b:
                dst = f"{ROOT}/data/{j['name']}"; os.makedirs(dst, exist_ok=True)
                run(f'scp -q {SSH} ubuntu@{m["ip"]}:/nfs/datas/soku-ai/data/{j["name"]}/best.pt ubuntu@{m["ip"]}:/nfs/datas/soku-ai/data/{j["name"]}/metrics.jsonl "{dst}/"')
                run(f'scp -q {SSH} "ubuntu@{m["ip"]}:/nfs/datas/soku-ai/data/{j["name"]}/validation_*.json" "{dst}/"')
                json.dump(dict(candidate=c, script=b), open(f"{dst}/eval_pair.json", "w"), indent=1)
                os.makedirs(f"{ROOT}/data/evalS_{j['name']}", exist_ok=True); json.dump(b, open(f"{ROOT}/data/evalS_{j['name']}/eval.json", "w"), indent=1)
                ssh(m["ip"], f"docker rm -f soku-ev-cand_{j['name']} soku-ev-scr_{j['name']} >/dev/null 2>&1", 60)
                ok = os.path.isfile(f"{dst}/best.pt")
                s.update(stage="collected" if ok else "evaluating", cand=[c["wins"], c["matches"]], script=[b["wins"], b["matches"]]); save(); collected = collected or ok
                log(f"COLLECTED {j['name']}: candidate {c['wins']}/{c['matches']} (rounds {c['rounds'][0]}:{c['rounds'][1]}, dealt {c['dealt_per_min']} taken {c['taken_per_min']}) | vs scripted AI {b['wins']}/{b['matches']} (rounds {b['rounds'][0]}:{b['rounds'][1]})")
        if s["stage"] != "collected": pending += 1
    return pending, collected
passes = 0; got = 0; t_start = time.time(); BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 6
while True:
    passes += 1; collected = False; pending = 0
    ms = machines()
    if not ms:   # a failed gcloud listing must not look like 'all done'
        log("no machine list from gcloud, retrying"); time.sleep(120); continue
    with ThreadPoolExecutor(len(ms)) as ex:
        for pe, co in ex.map(handle, ms): pending += pe; collected = collected or co
    save()
    got += int(collected)
    # report in batches: stop after BATCH passes that collected something, when all is done, or after 100 minutes
    if pending == 0 or got >= BATCH or time.time() - t_start > 6000: break
    time.sleep(180)
log("nothing left to do" if pending == 0 else "pass ended")
