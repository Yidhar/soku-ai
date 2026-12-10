"""Helper of tests/test_v12.py (not a test): run a checkpoint over recorded frames with whatever soku_ai is on
sys.path and save every output, so the same script under the old and the new code can be compared bit for bit.

  python tests/_v12_dump_outputs.py <checkpoint> <shard.npz> <frames> <out.pt>
"""
import sys

import torch


def main(ck_path, shard, n_frames, out):
    from soku_ai.model import FrameTracker, features
    from soku_ai.policy import load_policy, make_predictor
    from soku_ai.replay_ingest import load

    torch.set_num_threads(1)
    frames = load(shard)[0][: int(n_frames)]
    net, weights, ck = load_policy(ck_path)
    fv = net.feature_version
    char = ck["config"].get("character", -1)
    chars = [frames[0].players[s].character for s in (0, 1)]
    side = chars.index(char) if char in chars else 0
    elo = torch.tensor([float(ck["config"].get("infer_elo") or 2000.0)])
    style = torch.tensor([0])
    rec = {k: [] for k in ("d", "b", "i", "hold", "value", "opp", "h")}
    tr, h = FrameTracker(), None
    with torch.inference_mode():
        for f in frames:
            tr.update(f, side)
            s = features(f, side, "cpu", fv, tracker=tr)
            h, feat = net.actor_step(net.encode_actor(s), elo, style, h, 1.0)
            d, b, i = net.actor_heads(feat)
            rec["d"].append(d)
            rec["b"].append(b)
            rec["i"].append(i)
            rec["hold"].append(net.hold_logits(feat, int(d.argmax()), 1))
            rec["value"].append(net.critic_value(h, net.encode_critic(s)))
            rec["h"].append(h)
            if net.opp_pred is not None:
                rec["opp"].append(net.opp_pred(feat))
        # The live predictor, sampling with a fixed seed (actions must be identical too).
        torch.manual_seed(1234)
        predict = make_predictor(ck)
        acts, ph = [], None
        for f in frames:
            a, ph = predict(f, side, ph)
            acts.append(list(a))
    out_d = {k: torch.cat(v) for k, v in rec.items() if v}
    out_d["actions"] = torch.tensor(acts)
    torch.save(out_d, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
