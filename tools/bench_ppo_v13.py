"""Forward-cost micro benchmark of the v13 actor (PPO-throughput track).

    python tools/bench_ppo_v13.py --ckpt <v13 .pt> [--rows flat.npy] [--threads 1] [--batches 1,2,4,8,16,32,64]

Times, per decision, (a) today's rollout path at batch 1: encode_actor + actor_step + act (PPOAdapterV13), and
(b) batched_actor_v13.BatchedStep at batch B, fp32 and bf16 autocast. --rows: real actor rows dumped by a batched
run (SOKU_DUMP_FLAT); without it all-zero rows (no objects: the attention pools are cheaper than in play).
--check: compare the action distribution of BatchedStep and PPOAdapterV13.act on one row (sampling test).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np
import torch


def timeit(fn, n, warm=5):
    for _ in range(warm):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--rows")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batches", default="1,2,4,8,16,32,64")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    from soku_ai.batched_actor_v13 import BatchedStep
    from soku_ai.policy import load_policy
    from soku_ai.ppo_v13 import FLAT_DIM
    net, _, _ = load_policy(a.ckpt)
    net.requires_grad_(False)
    rows = np.load(a.rows).astype(np.float32) if a.rows else np.zeros((256, FLAT_DIM), np.float32)
    if not a.rows:
        rows[:, -32] = 1.0
    d = net.cfg["d"]
    step = BatchedStep(net).eval()
    print(f"torch {torch.__version__} threads {torch.get_num_threads()} rows {rows.shape} "
          f"mkldnn_bf16 {torch.backends.mkldnn.is_available()}", flush=True)

    if a.check:
        x = torch.from_numpy(rows[:1])
        h = torch.zeros(1, d)
        n = 20000
        with torch.no_grad():
            ref = {}
            for _ in range(2000):
                enc = net.encode_actor([x])
                _, feat = net.actor_step(enc, h=h)
                ego, _, _ = net.act(feat, 1)
                ref[ego] = ref.get(ego, 0) + 1
            xb = x.expand(n, -1).contiguous()
            out = step(xb, h.expand(n, -1).contiguous(), torch.rand(n, 30), torch.ones(n, 1))
            got = {}
            for e in zip(out[2].tolist(), out[3].tolist(), out[1].tolist(), out[4].tolist()):
                got[e] = got.get(e, 0) + 1
        keys = sorted(set(ref) | set(got), key=lambda k: -(ref.get(k, 0) / 2000 + got.get(k, 0) / n))[:12]
        print("action (dir, packed, intent, hold): act() share vs BatchedStep share")
        for k in keys:
            print(f"  {k}: {ref.get(k, 0) / 2000:.3f} vs {got.get(k, 0) / n:.3f}")

    def path_b1(i=[0]):
        x = torch.from_numpy(rows[i[0] % len(rows)][None])
        i[0] += 1
        enc = net.encode_actor([x])
        _, feat = net.actor_step(enc, h=torch.zeros(1, d))
        net.act(feat, 1)

    with torch.no_grad():
        t1 = timeit(path_b1, 200)
    print(f"today batch 1 (encode_actor + actor_step + act): {t1 * 1e3:.2f} ms/decision", flush=True)
    for B in [int(b) for b in a.batches.split(",")]:
        x = torch.from_numpy(np.resize(rows, (B, rows.shape[1])))
        h = torch.zeros(B, d)
        tmp = torch.ones(B, 1)
        for bf16 in (False, True):
            def run():
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    step(x, h, torch.rand(B, 30), tmp)
            t = timeit(run, max(20, 400 // B))
            print(f"batched B={B:3d} {'bf16' if bf16 else 'fp32'}: {t * 1e3:7.2f} ms/batch "
                  f"{t * 1e3 / B:6.3f} ms/decision", flush=True)


if __name__ == "__main__":
    main()
