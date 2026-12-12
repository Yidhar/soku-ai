"""Rollout-collection throughput of v13 self-play without a learner (PPO-throughput track).

    python tools/bench_collect_v13.py --ckpt <v13 .pt> --workers 32 [--group 4] [--steps 1024] [--rounds 4]

--group 0: today's layout (one process per game, rollout.collect as train_ppo runs it); --group T: actor groups of
T samplers with batched inference (soku_ai.batched_actor_v13). Every round each worker collects --steps frames of
league self-play (learner = opponent pool = the checkpoint, like the first block of a v13 league); frames/s per
round and the steady mean (rounds after the first) are printed as JSON. Worker ids may go up to 127 with --group.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--group", type=int, default=0)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--chars", default=",".join(map(str, range(20))))
    p.add_argument("--deck-pool")
    p.add_argument("--max-wait", type=float, default=0.05)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--no-jit", action="store_true")
    p.add_argument("--worker-base", type=int, default=0)
    p.add_argument("--fused", action="store_true", help="plan v13_fused (ppo_v13.fused_act) - group 0 only")
    p.add_argument("--lean-critic", action="store_true", help="plan v13_lean_critic")
    p.add_argument("--nice", action="store_true", help="below-normal / nice 10 for this process and its workers")
    a = p.parse_args()
    mp.set_start_method("spawn")
    if a.nice:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS") else 10)
    import torch
    from soku_ai import rollout
    from soku_ai.batched_actor_v13 import GroupFactory
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    layout = rollout.feature_layout(ck)
    chars = [int(c) for c in a.chars.split(",")]
    if a.group:
        fac = GroupFactory(a.workers, a.group, dict(max_wait=a.max_wait, bf16=a.bf16, jit=not a.no_jit))
    else:
        fac = ProcessPoolExecutor
    pools = [fac(1, initializer=rollout.initialize,
                 initargs=(a.worker_base + i, a.ckpt, 7, True, None, 13, layout)) for i in range(a.workers)]
    plan = dict(dual=True, p1_chars=chars, opponents=chars, difficulty=3, pool={a.ckpt: [0, 0]},
                reward_profile="minimal_t125", prod_opponent_parity=True, random_decks=False, deck_pool=a.deck_pool,
                pool_p1=1.0 if a.deck_pool else None, pool_p2=1.0 if a.deck_pool else None, pool_chars={},
                **({"v13_fused": True} if a.fused else {}), **({"v13_lean_critic": True} if a.lean_critic else {}))
    rows = []
    try:
        for r in range(a.rounds):
            t0 = time.perf_counter()
            res = [f.result() for f in [pl.submit(rollout.collect, a.ckpt, a.steps, plan) for pl in pools]]
            dt = time.perf_counter() - t0
            frames = sum(len(x["done"]) for x in res)
            rows.append(dict(round=r, frames=frames, seconds=round(dt, 2), fps=round(frames / dt, 1)))
            print(json.dumps(rows[-1]), flush=True)
    finally:
        for pl in pools:
            try:
                pl.submit(rollout.close_slot).result(timeout=120)
            except Exception:
                pass
            pl.shutdown()
    st = rows[1:] or rows
    print(json.dumps(dict(workers=a.workers, group=a.group, steps=a.steps,
                          steady_fps=round(sum(x["frames"] for x in st) / sum(x["seconds"] for x in st), 1))), flush=True)


if __name__ == "__main__":
    main()
