"""Game-free smoke test of batched_actor_v13: 2 actor groups x T slots, each slot runs fake_collect (decisions on
real or zero actor rows with a sleep standing in for the game step) through VirtualPool / Hub / BatchedNet.

    python tools/smoke_batched_actor_v13.py --ckpt <v13 .pt> [--slots 8] [--group 4] [--steps 200] [--game-ms 2]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def fake_init(slot, ckpt, game_ms):
    import threading
    t = threading.current_thread()
    t.cfg = (slot, ckpt, game_ms)


def fake_collect(steps):
    import threading
    import numpy as np
    import torch
    from soku_ai import rollout
    from soku_ai.batched_actor_v13 import hub
    from soku_ai.ppo_v13 import FLAT_DIM
    slot, ckpt, game_ms = threading.current_thread().cfg
    net, _, _ = rollout.load_policy(ckpt)
    row = np.zeros((1, FLAT_DIM), np.float32)
    row[0, -32] = 1.0
    h = None
    t0 = time.perf_counter()
    acts = []
    for _ in range(steps):
        python_work = time.perf_counter() + 0.0005          # feature build stand-in (holds the GIL)
        while time.perf_counter() < python_work:
            pass
        h, feat = net.actor_step(net.encode_actor([torch.from_numpy(row)]), h=h)
        ego, world, heads = net.act(feat, 1)
        acts.append(ego)
        time.sleep(game_ms / 1000)                          # game step stand-in (GIL released)
    return dict(slot=slot, fps=steps / (time.perf_counter() - t0), h=tuple(h.shape), heads=[tuple(x.shape) for x in heads],
                n_actions=len(set(acts)), stats=dict(hub().stats))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--game-ms", type=float, default=2.0)
    a = p.parse_args()
    import multiprocessing as mp
    mp.set_start_method("spawn")
    from soku_ai.batched_actor_v13 import GroupFactory
    fac = GroupFactory(a.slots, a.group, dict(max_wait=0.05))
    pools = [fac(1, initializer=fake_init, initargs=(i, a.ckpt, a.game_ms)) for i in range(a.slots)]
    t0 = time.perf_counter()
    futs = [p.submit(fake_collect, a.steps) for p in pools]
    res = [f.result() for f in futs]
    el = time.perf_counter() - t0
    for r in res:
        print(r)
    print(f"total {a.slots * a.steps / el:.0f} decisions/s over {a.slots} slots in {len(fac.groups)} groups")
    for p in pools:
        p.shutdown()
    for g in fac.groups:
        g.join(10)


if __name__ == "__main__":
    main()
