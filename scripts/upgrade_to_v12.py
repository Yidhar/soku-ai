"""Convert v8..v11 checkpoints (imitation or PPO, with or without the opp_pred head) into v12 checkpoints with
the same policy (model_v12.upgrade_to_v12), and report how close the upgraded model is on recorded frames.

  python scripts/upgrade_to_v12.py data/roster_models/char_18.pt data/v12/char_18.v12.pt
  python scripts/upgrade_to_v12.py data/v10_bc_all.pt data/v12/v10_bc_all.v12.pt --d 192 --check-frames 3000

--check-frames N replays N frames of the newest live shards through both models (the source at its own
feature version, the upgrade at v12, same frames, no delay) and prints the largest probability differences.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai.model_v12 import HOLD_LOCK_PX_DEFAULT, upgrade_to_v12  # noqa: E402


def compare(src_ck, new_ck, frames, side_of, n_frames):
    """Max |p_old - p_new| per head over `n_frames` frames (the v12 model gets no extension packets)."""
    from soku_ai.model import FrameTracker, features, net_from_checkpoint
    from soku_ai.policy import human_policy_logits
    old = net_from_checkpoint(src_ck).eval()
    old.load_state_dict(src_ck["model_state_dict"])
    new = net_from_checkpoint(new_ck).eval()
    new.load_state_dict(new_ck["model_state_dict"])
    w_old = torch.tensor(src_ck["config"]["intent_loss_weights"], dtype=torch.float32)
    w_new = torch.tensor(new_ck["config"]["intent_loss_weights"], dtype=torch.float32)
    fv = src_ck["config"]["feature_version"]
    elo = torch.tensor([float(src_ck["config"].get("infer_elo") or 2000.0)])
    style = torch.tensor([0])
    out = dict(intent=0.0, direction=0.0, buttons=0.0, hold=0.0, value=0.0, opp_pred=0.0, p421=0.0, frames=0)
    with torch.inference_mode():
        for frs in frames:
            side = side_of(frs)
            to, tn = FrameTracker(), FrameTracker(v12=True)
            ho = hn = None
            for f in frs:
                if out["frames"] >= n_frames:
                    return out
                to.update(f, side)
                tn.update(f, side)
                so = features(f, side, "cpu", fv, tracker=to)
                sn = features(f, side, "cpu", 12, tracker=tn)
                ho, fo = old.actor_step(old.encode_actor(so), elo, style, ho, 1.0)
                hn, fn = new.actor_step(new.encode_actor(sn), elo, style, hn, 1.0)
                d, b, i = human_policy_logits(old.actor_heads(fo), w_old)
                dir_ = int(d.argmax(-1))
                bits = int(sum(int(x) << j for j, x in enumerate((b[0] >= 0).tolist())))
                dn, bn, i_n, hl_n = human_policy_logits(new.ar_heads(fn, torch.tensor([0]), torch.tensor([dir_]),
                                                                      torch.tensor([bits])), w_new)
                hl = old.hold_logits(fo, dir_, bits)
                pi_old = i.softmax(-1)
                pi_new = i_n.softmax(-1)
                upd = dict(
                    intent=(pi_old - pi_new[:, :8]).abs().max(),
                    direction=(d.softmax(-1) - dn.softmax(-1)).abs().max(),
                    buttons=(b.sigmoid() - bn.sigmoid()).abs().max(),
                    hold=(hl.softmax(-1) - hl_n.softmax(-1)).abs().max(),
                    value=(old.critic_value(ho, old.encode_critic(so)) - new.critic_value(hn, new.encode_critic(sn))).abs().max(),
                    p421=pi_new[0, 8],
                )
                if old.opp_pred is not None:
                    upd["opp_pred"] = (old.opp_pred(fo).softmax(-1) - new.opp_pred(fn).softmax(-1)).abs().max()
                for k, v in upd.items():
                    out[k] = max(out[k], float(v))
                out["frames"] += 1
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--d", type=int, default=192, help="v12 width (source width + extension stream)")
    p.add_argument("--input-delay", type=int, default=0)
    p.add_argument("--hold-lock-px", type=float, default=HOLD_LOCK_PX_DEFAULT)
    p.add_argument("--no-ext", action="store_true", help="the model does not ask for extension packets")
    p.add_argument("--check-frames", type=int, default=0)
    p.add_argument("--shards", default=str(ROOT / "data" / "live_shards"))
    a = p.parse_args(argv)
    ck = torch.load(a.src, map_location="cpu", weights_only=True)
    new = upgrade_to_v12(ck, a.d, input_delay=a.input_delay, hold_lock_px=a.hold_lock_px, ext=not a.no_ext)
    new["config"]["upgraded_from_path"] = str(a.src)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, a.out)
    report = dict(out=a.out, d=a.d, source_fv=ck["config"]["feature_version"], source_d=ck["config"]["d"],
                  ppo="training" in ck, opp_pred=bool(ck["config"].get("opp_pred")))
    if a.check_frames:
        from soku_ai.replay_ingest import load
        torch.set_num_threads(1)
        char = ck["config"].get("character", -1)
        files = sorted(Path(a.shards).glob("*.npz"))[::-1]
        frames = (load(f)[0] for f in files)

        def side_of(frs):
            chars = [frs[0].players[s].character for s in (0, 1)]
            return chars.index(char) if char in chars else 0
        report["check"] = compare(ck, new, frames, side_of, a.check_frames)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
