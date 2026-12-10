"""Teacher-forced probe: does the policy copy its previous input or read the game state?
Usage: python probe_policy.py <checkpoint> <max_matches> [character]
"""
import sys, random, torch
from pathlib import Path
ROOT = Path(r"D:\thsoku\soku-ai")
sys.path.insert(0, str(ROOT / "python"))
from soku_ai.replay_ingest import load, metadata
from soku_ai.env import Delay, DIR
from soku_ai.model import ActionHistory, features, human_policy_logits
from soku_ai.policy import load_policy
from soku_ai.train_bc import playable, label_intents, split_hold_runs, _playable_segments

ck_path, max_matches = sys.argv[1], int(sys.argv[2])
char = int(sys.argv[3]) if len(sys.argv) > 3 else 0
torch.set_num_threads(4)
net, w, ck = load_policy(ck_path)
fv = net.feature_version
uses_pa = fv in (5, 7)
val_ids = set(ck.get("stats", {}).get("val_ids", []))
files = sorted((ROOT / "data/shards_v3").glob("*.npz"))
rows = []
for f in files:
    m = metadata(f)
    sides = [i for i in range(2) if m[f"p{i+1}_char"] == char]
    if sides and (not val_ids or str(m["match_id"]) in val_ids):
        rows.append((f, sides))
rows = rows[:max_matches]
elo = torch.tensor([2000.]); style = torch.tensor([0])

def run(frames, side, mode, shift=0):
    """mode: normal | nopa | shuffled (state from another time, true prev-action)."""
    lab = label_intents(frames, side)
    out = []
    for s0, s1 in _playable_segments(frames, 0, len(frames) - 1):
        if s1 - s0 < 200:
            continue
        sup, _, _ = split_hold_runs(frames, side, lab, s0, s1) if fv in (6, 7) else ([True] * (s1 - s0), None, None)
        dl = Delay(4, side, 1, 1); hist = ActionHistory(); h = None
        n = s1 - s0
        for t in range(s0, s1):
            f, g = frames[t], frames[t + 1]
            src = frames[s0 + (t - s0 + shift) % n] if mode == "shuffled" else f
            if mode == "shuffled":
                # keep Delay contiguous: rebuild seq
                from dataclasses import replace
                src = replace(src, seq=f.seq)
            view = dl.push(src)
            x = features(view, side, "cpu", fv)
            pa = torch.zeros(1, 17) if (mode == "nopa" or not uses_pa) else hist.vector()
            with torch.inference_mode():
                enc = net.actor(x)
                heads, h = (net.policy_encoded(enc, elo, style, h, None, pa) if uses_pa
                            else net.policy_encoded(enc, elo, style, h))
            d, b, i, *rest = human_policy_logits(heads, w)
            p = f.players[side]; q = g.players[side]
            ego = 1 if p.face >= 0 else -1
            y = DIR.index((q.kx * ego, q.ky))
            prev = DIR.index((p.kx * ego, p.ky))
            if sup[t - s0]:
                pd = d.softmax(-1)[0]
                pb = b.sigmoid()[0]
                out.append(dict(t=t, y=y, prev=prev, pred=int(pd.argmax()), p_prev=float(pd[prev]), p_y=float(pd[y]),
                                yb=q.buttons, pbtn=pb.tolist(), prevb=p.buttons,
                                hold=int(rest[0].argmax()) if rest else -1))
            hist.update(y, q.buttons)
    return out

def summarize(tag, rs):
    n = len(rs)
    chg = [r for r in rs if r["y"] != r["prev"]]
    stay = [r for r in rs if r["y"] == r["prev"]]
    onset = [r for r in rs if r["yb"] & ~r["prevb"] & 7]
    acc = sum(r["pred"] == r["y"] for r in rs) / n
    copy = sum(r["pred"] == r["prev"] for r in rs) / n
    acc_chg = sum(r["pred"] == r["y"] for r in chg) / max(1, len(chg))
    pp_chg = sum(r["p_prev"] for r in chg) / max(1, len(chg))
    py_chg = sum(r["p_y"] for r in chg) / max(1, len(chg))
    on_rec = sum(any(r["pbtn"][k] >= .5 and (r["yb"] & ~r["prevb"]) >> k & 1 for k in range(3)) for r in onset) / max(1, len(onset))
    print(f"{tag:9s} n={n} human_stay={len(stay)/n:.3f} acc={acc:.3f} pred_copies_prev={copy:.3f} "
          f"| change frames: n={len(chg)} acc={acc_chg:.3f} P(prev)={pp_chg:.3f} P(true)={py_chg:.3f} "
          f"| ABC onset recall@.5={on_rec:.3f} (n={len(onset)})")
    return rs

res = {}
for mode in ("normal", "nopa", "shuffled"):
    allr = []
    for f, sides in rows:
        frames = load(f)[0]
        for s in sides:
            allr += run(frames, s, mode, shift=901)
    res[mode] = summarize(mode, allr)
a, b_ = res["normal"], res["shuffled"]
same = sum(x["pred"] == y["pred"] for x, y in zip(a, b_)) / max(1, min(len(a), len(b_)))
print(f"argmax direction agreement normal vs shuffled-state = {same:.3f}  (1.0 = state ignored)")
