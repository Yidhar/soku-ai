"""Helper of scripts/upgrade_v12_knowledge.py (not a tool of its own): run a v12 checkpoint over recorded human
matches WITH their extension packets, using whatever soku_ai is on sys.path (PYTHONPATH), and save the action
probabilities of every frame, so that the old code (original checkpoint) and the new code (upgraded checkpoint)
can be compared.

  python scripts/_v12_dump_ext_probs.py <checkpoint> <items.json> <frames> <out.pt> [--upgrade]

items.json: [[shard path, ext corpus path, side], ...]. Each frame goes through env.Delay(0) (the live fair view)
and a FrameTracker, then features(..., ext=packet). Heads are scored teacher-forced at a model-independent
prefix (intent t % 9, direction t % 9, buttons t % 64), so both runs condition on the same actions. Each match
contributes an equal share of the frames, recorded from its frame 600 on (the state runs from frame 0).
"""
import json
import sys

import torch

SKIP = 600


def main(ck_path, items_path, n_frames, out, *flags):
    from soku_ai import protocol as w
    from soku_ai.env import Delay
    from soku_ai.model import FrameTracker, features, net_from_checkpoint
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache_v12 import ext_bodies

    torch.set_num_threads(1)
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    try:                                       # this tree builds rev 2 only: older checkpoints are converted
        from soku_ai.model_v12 import ensure_v12_rev
        ck = ensure_v12_rev(ck)
    except ImportError:                        # an old tree (--old-code) runs the checkpoint as it is
        pass
    if "--upgrade" in flags:
        from soku_ai.model_v12 import upgrade_v12_knowledge
        ck = upgrade_v12_knowledge(ck)
    net = net_from_checkpoint(ck).eval()
    net.load_state_dict(ck["model_state_dict"])
    elo = torch.tensor([float(ck["config"].get("infer_elo") or 2000.0)])
    style = torch.tensor([0])
    n_frames = int(n_frames)
    rec = {k: [] for k in ("intent", "direction", "buttons", "hold", "value", "opp_pred")}
    meta = dict(frames=0, ext_frames=0, objects=0)
    items = json.load(open(items_path))
    per_match = -(-n_frames // max(1, len(items)))
    with torch.inference_mode():
        for shard, ext_path, side in items:
            frames = load(shard)[0]
            bodies = ext_bodies(ext_path)
            if len(bodies) != len(frames):
                continue
            dl, tr, h = Delay(0, side, 0, expose_opp_cards=True), FrameTracker(v12=True), None
            taken = 0
            for t, f in enumerate(frames):
                if meta["frames"] >= n_frames or taken >= per_match:
                    break
                try:
                    e = w.decode_ext(f.seq, bodies[t])
                except ValueError:
                    e = None
                v = dl.push(f)
                tr.update(v, side)
                s = features(v, side, "cpu", 12, tracker=tr, ext=e)
                h, feat = net.actor_step(net.encode_actor(s), elo, style, h, 1.0)
                if t < SKIP:                 # warm-up (round intro): run the recurrent state, record nothing
                    continue
                taken += 1
                d, b, i, hl = net.ar_heads(feat, t % 9, t % 9, t % 64)
                rec["intent"].append(i.softmax(-1))
                rec["direction"].append(d.softmax(-1))
                rec["buttons"].append(b.sigmoid())
                rec["hold"].append(hl.softmax(-1))
                rec["value"].append(net.critic_value(h, net.encode_critic(s)).reshape(1, -1))
                if net.opp_pred is not None:
                    rec["opp_pred"].append(net.opp_pred(feat).softmax(-1))
                meta["frames"] += 1
                meta["ext_frames"] += e is not None
                meta["objects"] += int(s[4].shape[1])
            if meta["frames"] >= n_frames:
                break
    out_d = {k: torch.cat(v) for k, v in rec.items() if v}
    out_d["meta"] = torch.tensor([meta["frames"], meta["ext_frames"], meta["objects"]])
    torch.save(out_d, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
