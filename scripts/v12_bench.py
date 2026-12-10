"""Timing of v12 against v10 (one CPU thread): per-frame live inference at batch 1, and one PPO update with
64-step chunks against 32-step chunks on the same rollouts (scripted game, no real game).

  python scripts/v12_bench.py --v10 data/roster_models/char_18.pt --frames 2000
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))


def per_frame(ck, frames, side, exts=None):
    from soku_ai.policy import make_predictor
    torch.manual_seed(0)
    predict = make_predictor(ck)
    h, ts = None, []
    v12 = ck["config"]["feature_version"] >= 12
    for k, f in enumerate(frames):
        kw = {"ext": exts[k] if exts else None} if v12 else {}
        t = time.perf_counter()
        _, h = predict(f, side, h, **kw)
        ts.append((time.perf_counter() - t) * 1000)
    ts = ts[50:]
    return dict(mean_ms=round(statistics.mean(ts), 3), p50_ms=round(statistics.median(ts), 3),
                p95_ms=round(sorted(ts)[int(0.95 * len(ts))], 3))


def ppo_update_time(ck, steps, workers, repeats=2):
    import test_v12 as T
    from soku_ai import rollout
    from soku_ai.model import net_from_checkpoint
    from soku_ai.ppo import compute_hoisted_critic_and_anchor, update
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    path = tmp / "m.pt"
    ck = {k: v for k, v in ck.items() if k != "training"}
    torch.save(ck, path)
    rollout.HeadlessBattleEnv = T.ScriptedGame
    plan = dict(dual=False, p1_char=18, opponents=(15,), difficulty=3, aggressive=False, reward_profile="clean_v9")
    rolls = []
    for wkr in range(workers):
        s = rollout.Sampler(wkr, str(path), seed=9, hoist_critic_anchor=True, anchor_fv=ck["config"]["feature_version"])
        rolls.append(s.collect(str(path), steps, plan))
        s.close()
    net = net_from_checkpoint(ck)
    net.load_state_dict(ck["model_state_dict"])
    anchor = net_from_checkpoint(ck).eval()
    anchor.load_state_dict(ck["model_state_dict"])
    w = torch.tensor(ck["config"]["intent_loss_weights"], dtype=torch.float32)
    compute_hoisted_critic_and_anchor(net, anchor, w, rolls)
    out = {}
    for chunk, bc in ((32, 8), (64, 4), (64, 8)):
        opt = torch.optim.Adam(net.parameters(), lr=1e-5)
        ts = []
        for _ in range(repeats):
            t = time.perf_counter()
            update(net, w, opt, rolls, chunk=chunk, batch_chunks=bc, epochs=2)
            ts.append(time.perf_counter() - t)
        out[f"chunk{chunk}_x{bc}"] = round(min(ts), 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v10", default="data/roster_models/char_18.pt")
    p.add_argument("--shards", default="data/live_shards")
    p.add_argument("--frames", type=int, default=2000)
    p.add_argument("--rollout-steps", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    from soku_ai.model_v12 import upgrade_to_v12
    from soku_ai.replay_ingest import load
    v10 = torch.load(a.v10, map_location="cpu", weights_only=True)
    v12 = upgrade_to_v12(v10)
    frames = load(sorted(Path(a.shards).glob("*.npz"))[0])[0][: a.frames]
    import random
    import test_v12 as T
    rng = random.Random(0)
    exts = [T._synthetic_ext(f, k, rng) for k, f in enumerate(frames)]
    rep = dict(
        objects_per_frame=round(sum(len(f.objects) for f in frames) / len(frames), 1),
        inference_v10=per_frame(v10, frames, 0),
        inference_v12=per_frame(v12, frames, 0),
        inference_v12_with_ext=per_frame(v12, frames, 0, exts),
    )
    print(json.dumps(rep), flush=True)
    torch.set_num_threads(1)
    rep["ppo_update_s_v12_d192"] = ppo_update_time(v12, a.rollout_steps, a.workers)
    print(json.dumps(rep), flush=True)
    rep["ppo_update_s_v10_d128"] = ppo_update_time(v10, a.rollout_steps, a.workers)
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
