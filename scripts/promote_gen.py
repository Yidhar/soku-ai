"""Promote a generation: for every character, score the live roster model (or, if the character has none, the
universal fallback playing it) on the standard opponent set, compare with the new candidate's score, and deploy
the candidate when it won more matches (the user's rule of 2026-12-10: "胜过就换").

Candidates: data/<prefix>_<id>_<name>/best.pt with its score in data/<run>/eval_pair.json (cloud) or
data/eval_cand_<run>/eval.json (local). Live scores: data/eval_live_char_<id>/eval.json, computed here on
worker trees 0..20 (three evaluations at a time) when missing. Decisions: data/gen/promotions.jsonl.
Exits when every character with a candidate is decided, or after --minutes."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
sys.path.insert(0, "scripts"); sys.path.insert(0, "python")
import auto_deploy  # noqa: E402
NAMES = "reimu marisa sakuya alice patchouli youmu remilia yuyuko yukari suika reisen aya komachi iku tenshi sanae cirno meiling utsuho suwako".split()
p = argparse.ArgumentParser(); p.add_argument("--prefix", default="p10m"); p.add_argument("--skip", default="5,18"); p.add_argument("--minutes", type=float, default=110)
a = p.parse_args()
skip = {int(x) for x in a.skip.split(",") if x}
LOG = Path("data/gen/promotions.jsonl"); LOG.parent.mkdir(parents=True, exist_ok=True)
decided = {json.loads(l)["char"] for l in LOG.read_text(encoding="utf8").splitlines()} if LOG.exists() else set()
def log(msg): print(time.strftime("%H:%M:%S ") + msg, flush=True)
def cand(c):
    run = f"{a.prefix}_{c}_{NAMES[c]}"; ck = Path(f"data/{run}/best.pt")
    for f in (Path(f"data/{run}/eval_pair.json"), Path(f"data/eval_cand_{run}/eval.json")):
        if f.is_file() and ck.is_file():
            d = json.load(open(f)); return run, ck, d.get("candidate", d)
    return run, ck, None
def live_ck(c):
    m = json.load(open("data/roster_models/manifest.json", encoding="utf8"))["models"]
    f = Path("data/roster_models") / m[str(c)]["checkpoint"] if str(c) in m else Path("data/roster_models/char_%d.pt" % c)
    return (f, m.get(str(c), {}).get("source_tag", "?")) if f.is_file() else (Path("data/roster_models/fallback.pt"), "universal fallback")
procs = {}; free = [0, 7, 14]; t0 = time.time()
while True:
    todo = [c for c in range(20) if c not in skip and c not in decided]
    for c, (pr, wb) in list(procs.items()):
        if pr.poll() is not None: free.append(wb); del procs[c]
    for c in todo:
        run, ck, cs = cand(c)
        lf = Path(f"data/eval_live_char_{c}/eval.json")
        if not lf.is_file():
            if c not in procs and free and cs is not None:
                wb = free.pop(0); lck, tag = live_ck(c)
                log(f"{NAMES[c]}: scoring the live model ({tag})")
                procs[c] = (subprocess.Popen([sys.executable, "scripts/eval_candidate.py", "--checkpoint", str(lck), "--char", str(c), "--out", f"data/eval_live_char_{c}", "--worker-base", str(wb)],
                                             env={**os.environ, "PYTHONPATH": "python"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x4000), wb)
            continue
        if cs is None: continue
        ls = json.load(open(lf)); lck, tag = live_ck(c)
        win = cs["wins"] > ls["wins"]
        rec = dict(char=c, name=NAMES[c], run=run, candidate=[cs["wins"], cs["matches"], cs["rounds"]], live=[ls["wins"], ls["matches"], ls["rounds"]],
                   live_tag=tag, deployed=win, time=time.strftime("%Y-%m-%d %H:%M"))
        if win:
            old = Path(f"data/roster_models/char_{c}.pt")
            if old.is_file(): shutil.copyfile(old, f"data/roster_backups/char_{c}.before_{a.prefix}.pt")
            val = [json.load(open(v)) for v in Path(f"data/{run}").glob("validation_*.json")]
            gate = max((v.get("best_gate") or {}).get("score", 0) for v in val) if val else None
            auto_deploy.deploy(ck, Path("data/roster_models"), c, dict(character=NAMES[c], delay_frames=[1, 4], pro_decks="data/pro_decks_v1.json",
                               source_tag=f"{run}@best", tier="ppo_live", validation_score=round(gate, 4) if gate else None, gate_passed=True,
                               reward_profile="minimal_v1", opp_pred_coef=0.5, eval_wins=f"{cs['wins']}/{cs['matches']}", replaced=tag))
        with open(LOG, "a", encoding="utf8") as fh: fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        decided.add(c)
        log(f"{NAMES[c]}: candidate {cs['wins']}/{cs['matches']} vs live {ls['wins']}/{ls['matches']} ({tag}) -> {'DEPLOYED' if win else 'kept live'}")
    if not [c for c in range(20) if c not in skip and c not in decided] or time.time() - t0 > a.minutes * 60: break
    time.sleep(60)
for pr, _ in procs.values(): pr.wait()
log("done: %d decided" % len(decided))
