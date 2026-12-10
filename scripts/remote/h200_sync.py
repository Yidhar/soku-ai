"""Keep the H200 slots fed and bring their results home (runs on the Windows machine).
Every pass: start slots whose game trees are ready, push new BC specialists / finished local runs, pull finished
H200 runs. Exits after a pass that pulled a result or saw a problem, so the caller gets told and can re-arm it."""
import json, os, subprocess, sys, time
ROOT = "D:/thsoku/soku-ai"; BASH = "C:/Program Files/Git/bin/bash.exe"; SP = "C:/Users/yidhar/AppData/Local/Temp/claude/s/760132487355/scratchpad"
CHARS = "2,4,8,13,15,3,7,10,11,17,19"
NAMES = "reimu marisa sakuya alice patchouli youmu remilia yuyuko yukari suika reisen aya komachi iku tenshi sanae cirno meiling utsuho suwako".split()
def sh(cmd, timeout=900):
    return subprocess.run([BASH, "-c", cmd], capture_output=True, text=True, encoding="utf8", errors="replace", timeout=timeout)
def last_update(run):
    p = f"{ROOT}/data/{run}/metrics.jsonl"
    if not os.path.isfile(p): return -1
    with open(p, "rb") as fh:
        fh.seek(max(0, os.path.getsize(p) - 400000)); lines = fh.read().decode("utf8", "replace").strip().splitlines()
    try: return int(json.loads(lines[-1])["update"])
    except Exception: return -1
def log(msg): print(time.strftime("%H:%M:%S ") + msg, flush=True)
while True:
    event = False
    r = sh("ssh -o BatchMode=yes -o ConnectTimeout=20 h200 'cd /nfs/datas/soku-ai; for s in s4 s5 s6; do if [ \"$(tail -1 slots_$s.log 2>/dev/null)\" = \"24\" ] && ! docker ps -a --format \"{{.Names}}\" | grep -qx soku-$s; then cp h200_slot.py slots/$s/; cp scripts/roster_queue.py slots/$s/scripts/; cp python/soku_ai/*.py slots/$s/python/soku_ai/; ./start_slot.sh $s " + CHARS + " 30 >/dev/null && echo started $s; fi; done; echo ---; grep -E \"DONE|INCOMPLETE|skipped|attempt\" data/h200_slots.log | tail -200; echo ---; docker ps --filter name=soku- --format \"{{.Names}}\" | sort | tr \"\n\" \" \"'")
    if r.returncode != 0:
        log(f"ssh failed ({r.returncode}); retrying in 2 min"); time.sleep(120); continue
    started, done_lines, running = (r.stdout.split("---") + ["", "", ""])[:3]
    for line in started.split("\n"):
        if line.strip(): log(line.strip())
    # push: specialists with a gate file, and finished local runs
    push = []
    for c, n in enumerate(NAMES):
        pt, gate = f"data/v10_bc_{c}_{n}.pt", f"data/v10_bc_{c}_{n}.bc_gate.json"
        if os.path.isfile(f"{ROOT}/{pt}") and os.path.isfile(f"{ROOT}/{gate}") and os.path.getmtime(f"{ROOT}/{gate}") >= os.path.getmtime(f"{ROOT}/{pt}"):
            push += [pt, gate]
        run = f"p10_v10_{c}_{n}"
        if last_update(run) >= 400 and os.path.isfile(f"{ROOT}/data/{run}/best.pt"):
            push += [f"data/{run}/best.pt", f"data/{run}/latest.pt"]
    open(f"{SP}/h200_push.txt", "w", newline="\n", encoding="utf8").write("\n".join(push) + "\n")
    r2 = subprocess.run([sys.executable, f"{ROOT}/scripts/remote/par_upload.py", f"{SP}/h200_push.txt", "6"], cwd=ROOT, capture_output=True, text=True, encoding="utf8", errors="replace")
    head = (r2.stdout.strip().splitlines() or [""])[0]
    if " 0 to send" not in head: log("push: " + head + " | " + (r2.stdout.strip().splitlines() or [""])[-1])
    # pull finished H200 runs
    last = {}                                  # character -> its newest status line (a later attempt clears an old failure)
    for line in done_lines.splitlines():
        if "] " in line and ":" in line.split("] ", 1)[1]:
            last[line.split("] ", 1)[1].split(":", 1)[0].strip()] = line
    for name, line in last.items():
        if "DONE" not in line and "INCOMPLETE" not in line: continue
        c = NAMES.index(name); run = f"p10_v10_{c}_{name}"
        if "INCOMPLETE" in line:
            log("PROBLEM on H200: " + line.strip()); event = True; continue
        if last_update(run) >= 400: continue
        # one connection per file, in parallel, each checked against the remote size and retried: a single
        # stream to this server is slow and the connection drops now and then
        listing = sh(f"ssh -o BatchMode=yes -o ConnectTimeout=20 h200 'cd /nfs/datas/soku-ai && stat -c \"%s %n\" data/{run}/best.pt data/{run}/latest.pt data/{run}/metrics.jsonl data/{run}/validation_*.json data/{run}.log data/{run}.err'")
        want = [ln.split(" ", 1) for ln in listing.stdout.splitlines() if " " in ln]
        if listing.returncode != 0 or not want:
            log(f"pull {run}: could not list remote files, will retry"); continue
        def fetch(item):
            size, path = int(item[0]), item[1]
            local = f"{ROOT}/{path}"; os.makedirs(os.path.dirname(local), exist_ok=True)
            for _ in range(4):
                sh(f"ssh -o BatchMode=yes -o ConnectTimeout=20 h200 'cat /nfs/datas/soku-ai/{path}' > '{local.replace('D:', '/d')}.part'")
                if os.path.isfile(local + ".part") and os.path.getsize(local + ".part") == size:
                    os.replace(local + ".part", local); return True
                time.sleep(5)
            return False
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex: ok = all(ex.map(fetch, sorted(want, key=lambda it: it[1].endswith("latest.pt"))))
        log(f"pulled {run}: {'ok' if ok and last_update(run) >= 400 else 'FAILED (will retry)'} | {line.strip()[20:]}"); event = True
    if event: break
    time.sleep(240)
