"""Guard-crush follow-up: humans vs policy. python probe_crush.py <ckpt|-> <max_matches>"""
import sys, torch
from pathlib import Path
ROOT = Path(r"D:\thsoku\soku-ai")
sys.path.insert(0, str(ROOT / "python"))
from soku_ai.replay_ingest import load
from soku_ai.env import Delay
from soku_ai.model import ActionHistory, features, human_policy_logits
from soku_ai.policy import load_policy
from soku_ai.train_bc import playable
from soku_ai.env import DIR

ck_path, max_matches = sys.argv[1], int(sys.argv[2])
torch.set_num_threads(4)
net = None
if ck_path != "-":
    net, w, ck = load_policy(ck_path); fv = net.feature_version; uses_pa = fv in (5, 7)
files = sorted((ROOT / "data/shards_v3").glob("*.npz"))[:max_matches]
CRUSH = (143, 144, 145, 146)
BLOCK = range(150, 167)
hum = dict(crush=0, hit60=0, press_lat=[], press20=0)
mod = {"crush": [0., 0., 0], "block": [0., 0., 0]}   # sum P(ABC any), sum P(fwd dirs), n
elo = torch.tensor([2000.]); style = torch.tensor([0])
for f in files:
    frames = load(f)[0]
    for side in (0, 1):
        o = 1 - side
        # human statistics
        for t in range(1, len(frames) - 61):
            a, b = frames[t - 1].players[o], frames[t].players[o]
            if b.action in CRUSH and a.action not in CRUSH and playable(frames[t - 1], frames[t]):
                hum["crush"] += 1
                hp0 = b.hp
                if any(frames[u].players[o].hp < hp0 for u in range(t, t + 60)):
                    hum["hit60"] += 1
                for u in range(t, t + 60):
                    p, q = frames[u].players[side], frames[u + 1].players[side]
                    if q.buttons & ~p.buttons & 7:
                        hum["press_lat"].append(u - t); hum["press20"] += (u - t) < 20; break
        if net is None:
            continue
        dl = Delay(4, side, 1, 1); hist = ActionHistory(); h = None
        for t in range(len(frames) - 1):
            f0, g = frames[t], frames[t + 1]
            if not playable(f0, g):
                dl = Delay(4, side, 1, 1); hist = ActionHistory(); h = None; continue
            view = dl.push(f0)
            x = features(view, side, "cpu", fv)
            pa = hist.vector() if uses_pa else None
            with torch.inference_mode():
                enc = net.actor(x)
                heads, h = (net.policy_encoded(enc, elo, style, h, None, pa) if uses_pa
                            else net.policy_encoded(enc, elo, style, h))
            d, bl, i, *rest = human_policy_logits(heads, w)
            q = g.players[side]; p = f0.players[side]
            ego = 1 if p.face >= 0 else -1
            hist.update(DIR.index((q.kx * ego, q.ky)), q.buttons)
            oa = view.players[o].action   # what the policy actually sees (delayed)
            key = "crush" if oa in CRUSH else ("block" if oa in BLOCK else None)
            if key and abs(f0.players[0].x - f0.players[1].x) < 300:
                pb = bl.sigmoid()[0][:3]
                pd = d.softmax(-1)[0]
                mod[key][0] += float(1 - (1 - pb).prod()); mod[key][1] += float(pd[3] + pd[5] + pd[8]); mod[key][2] += 1
lat = sorted(hum["press_lat"])
print(f"human: crush events={hum['crush']} damage_within_60f={hum['hit60']/max(1,hum['crush']):.2f} "
      f"press_within_20f={hum['press20']/max(1,hum['crush']):.2f} median_press_latency={lat[len(lat)//2] if lat else None}f")
if net is not None:
    for k, (pa_, pf, n) in mod.items():
        print(f"model[{ck_path.split('/')[-2] if '/' in ck_path else ck_path}] opp {k:5s} (dist<300) frames={n} mean P(press A/B/C)={pa_/max(1,n):.3f} mean P(forward dir)={pf/max(1,n):.3f}")
