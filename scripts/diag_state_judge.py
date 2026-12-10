"""Per opponent-state: human attack-onset rate vs model P(attack onset). python probe_judge.py <ckpt> <matches> [char|-1]"""
import sys, collections, torch
from pathlib import Path
ROOT = Path(r"D:\thsoku\soku-ai")
sys.path.insert(0, str(ROOT / "python"))
from soku_ai.replay_ingest import load, metadata
from soku_ai.env import Delay, DIR
from soku_ai.model import ActionHistory, features, human_policy_logits
from soku_ai.policy import load_policy
from soku_ai.train_bc import playable

ck_path, N = sys.argv[1], int(sys.argv[2]); char = int(sys.argv[3]) if len(sys.argv) > 3 else -1
torch.set_num_threads(4)
net, w, ck = load_policy(ck_path); fv = net.feature_version; uses_pa = fv in (5, 7)

def cat(p):
    a = p.action
    if 50 <= a < 90: return "hitstun(untech>0)" if p.untech > 0 else "hitstun(untech=0)"
    if a in (97, 98): return "knockdown"
    if 143 <= a <= 146: return "crush"
    if 150 <= a <= 157 or a == 158: return "block"
    if 159 <= a <= 166: return "wrongblock"
    if a in (180, 181): return "airtech"
    if 197 <= a <= 199: return "groundtech"
    if a < 50: return "neutral"
    if a >= 300: return "attacking"
    return None

stats = collections.defaultdict(lambda: [0, 0., 0])   # human onsets, model P sum, n
elo = torch.tensor([2000.]); style = torch.tensor([0])
rows = []
for f in sorted((ROOT / "data/shards_v3").glob("*.npz")):
    m = metadata(f)
    sides = [i for i in range(2) if char in (-1, m[f"p{i+1}_char"])]
    if sides: rows.append((f, sides))
for f, sides in rows[:N]:
    frames = load(f)[0]
    for s in sides:
        o = 1 - s
        dl = Delay(4, s, 1, 1); hist = ActionHistory(); h = None
        for t in range(len(frames) - 1):
            f0, g = frames[t], frames[t + 1]
            if not playable(f0, g):
                dl = Delay(4, s, 1, 1); hist = ActionHistory(); h = None; continue
            x = features(dl.push(f0), s, "cpu", fv)
            pa = hist.vector() if uses_pa else None
            with torch.inference_mode():
                heads, h = (net.policy_encoded(net.actor(x), elo, style, h, None, pa) if uses_pa
                            else net.policy_encoded(net.actor(x), elo, style, h))
            d, b, i, *rest = human_policy_logits(heads, w)
            p, q = f0.players[s], g.players[s]
            ego = 1 if p.face >= 0 else -1
            hist.update(DIR.index((q.kx * ego, q.ky)), q.buttons)
            c = cat(f0.players[o])
            if c is None or p.buttons & 7 or p.action >= 300 or abs(f0.players[0].x - f0.players[1].x) > 350:
                continue   # only decision moments where we are free and not already pressing
            pb = b.sigmoid()[0][:3]
            st_ = stats[c]
            st_[0] += bool(q.buttons & 7); st_[1] += float(1 - (1 - pb).prod()); st_[2] += 1
print(f"checkpoint={ck_path} fv={fv}")
print(f"{'opp state':20s} {'frames':>7s} {'human P(attack)':>16s} {'model P(attack)':>16s} {'ratio':>6s}")
for c, (hn, mp, n) in sorted(stats.items(), key=lambda kv: -kv[1][2]):
    print(f"{c:20s} {n:7d} {hn/n:16.3f} {mp/n:16.3f} {(mp/n)/max(1e-6,hn/n):6.2f}")
