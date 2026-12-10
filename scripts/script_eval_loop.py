"""Score every collected Utsuho/Youmu run against the scripted AI (eval_candidate --vs-script), three at a time
on this machine (worker trees 0..20), as runs arrive in data/<run>/best.pt with data/<run>/eval_pair.json.
Results: data/evalS_<run>/eval.json. Stops after --minutes."""
import argparse, glob, json, os, subprocess, sys, time
p = argparse.ArgumentParser(); p.add_argument("--prefixes", default="p10q_,p10s_"); p.add_argument("--minutes", type=float, default=180); a = p.parse_args()
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V12_ENV = {"PYTHONPATH": "D:/thsoku/soku-ai-v12/python", "SOKU_AI_ROOT": "D:/thsoku/soku-ai",
           "SOKU_RECORDER": "D:/thsoku/soku-ai-v12/scripts/record_games.py"}
procs = {}; free = [0, 7, 14]; t0 = time.time()
def log(m): print(time.strftime("%H:%M:%S ") + m, flush=True)
while time.time() - t0 < a.minutes * 60:
    for run, (pr, wb) in list(procs.items()):
        if pr.poll() is not None:
            free.append(wb); del procs[run]
            f = f"data/evalS_{run}/eval.json"
            if os.path.isfile(f):
                d = json.load(open(f)); log(f"{run}: vs scripted AI {d['wins']}/{d['matches']} rounds {d['rounds'][0]}:{d['rounds'][1]}")
    for pair in sorted(glob.glob("data/*/eval_pair.json")):
        run = os.path.basename(os.path.dirname(pair))
        if not any(run.startswith(x) for x in a.prefixes.split(",")) or not (run.endswith("_18_utsuho") or run.endswith("_5_youmu")): continue
        if run in procs or os.path.isfile(f"data/evalS_{run}/eval.json") or not free: continue
        ch = "18" if run.endswith("utsuho") else "5"; wb = free.pop(0)
        procs[run] = (subprocess.Popen([sys.executable, "scripts/eval_candidate.py", "--vs-script", "--checkpoint", f"data/{run}/best.pt", "--char", ch, "--out", f"data/evalS_{run}", "--worker-base", str(wb), "--deck-pool", "D:/thsoku/soku-ai/data/deck_pool_v1.json"],
                                       env={**os.environ, **(V12_ENV if run.startswith("p12") else {"PYTHONPATH": "python"})}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x4000), wb)
        log(f"{run}: scoring against the scripted AI")
    time.sleep(60)
for pr, _ in procs.values(): pr.wait()
