"""Ground truth from replays: state IDs, durations, which side carries hits/limit/untech, punishability."""
import sys, collections, statistics as st
from pathlib import Path
ROOT = Path(r"D:\thsoku\soku-ai")
sys.path.insert(0, str(ROOT / "python"))
from soku_ai.replay_ingest import load
from soku_ai.train_bc import playable

N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
files = sorted((ROOT / "data/shards_v3").glob("*.npz"))[:N]

def cat(a):
    if 50 <= a < 90: return "hitstun"
    if a in (97, 98): return "knockdown"
    if a == 100: return "grabbed"
    if 143 <= a <= 146: return "crush"
    if 150 <= a <= 157: return "block"
    if a == 158: return "airguard"
    if 159 <= a <= 166: return "wrongblock"
    if a in (180, 181): return "airtech"
    if 197 <= a <= 199: return "groundtech"
    if 90 <= a < 200: return f"other{a}"
    return None

hist = collections.Counter()
runs = collections.defaultdict(list)        # category -> run lengths
nextcat = collections.defaultdict(collections.Counter)
carrier = collections.Counter()             # on a hit, whose counters move
untech_traj = []                            # untech values of defender at hitstun start, and before tech
tech_untech = []
limit_side = collections.Counter()
punish = collections.defaultdict(lambda: [0, 0])  # category -> [hit within 20f, total entries]
for f in files:
    frames = load(f)[0]
    for s in (0, 1):
        o = 1 - s
        cur = None; start = 0
        for t in range(1, len(frames)):
            if not playable(frames[t - 1], frames[t]):
                cur = None; continue
            a = frames[t].players[s].action
            c = cat(a)
            if c: hist[a] += 1
            if c != cur:
                if cur: runs[cur].append(t - start); nextcat[cur][c or f"act{a//100*100}"] += 1
                if c:
                    # punishability: does s lose hp within 20 frames after entering this state?
                    hp0 = frames[t].players[s].hp
                    hit = any(frames[u].players[s].hp < hp0 for u in range(t + 1, min(len(frames), t + 21)))
                    punish[c][0] += hit; punish[c][1] += 1
                    if c in ("airtech", "groundtech"):
                        tech_untech.append(frames[t - 1].players[s].untech)
                cur, start = c, t
            # hit carrier: s takes damage this frame
            p0, p1 = frames[t - 1].players, frames[t].players
            if p1[s].hp < p0[s].hp:
                carrier[("attacker_hits_up" if p1[o].hits > p0[o].hits else "attacker_hits_same",
                         "defender_hits_up" if p1[s].hits > p0[s].hits else "defender_hits_same")] += 1
                limit_side[("def_limit_up" if p1[s].limit > p0[s].limit else "def_limit_same",
                            "atk_limit_up" if p1[o].limit > p0[o].limit else "atk_limit_same")] += 1
                if cat(p1[s].action) == "hitstun" and cat(p0[s].action) != "hitstun":
                    untech_traj.append(p1[s].untech)

print("action id counts (40-230):", sorted(hist.items()))
for c, v in sorted(runs.items()):
    print(f"{c:11s} runs={len(v):5d} median_len={st.median(v):5.1f} p90={sorted(v)[int(len(v)*.9)]:4d}  next={nextcat[c].most_common(5)}")
print("hit carriers:", carrier.most_common())
print("limit on hit:", limit_side.most_common())
print("defender untech at hitstun start: median", st.median(untech_traj) if untech_traj else None, "n", len(untech_traj),
      "nonzero", sum(1 for u in untech_traj if u > 0))
print("defender untech the frame before a tech:", collections.Counter(tech_untech).most_common(6))
print("P(defender takes damage within 20f of entering state):")
for c, (h, n) in sorted(punish.items(), key=lambda kv: -kv[1][1]):
    print(f"  {c:11s} {h/n:.2f}  (n={n})")
