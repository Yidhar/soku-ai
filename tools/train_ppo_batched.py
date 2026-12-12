"""train_ppo with batched v13 actor inference (prototype; see python/soku_ai/batched_actor_v13.py).

Same command line as `python -m soku_ai.train_ppo`, plus (removed before train_ppo parses the rest):
    --actor-group T        samplers per actor-group process (default 8; 1 = one process per game as today)
    --actor-max-wait S     flush a partial batch after S seconds (default 0.05)
    --actor-bf16           bf16 autocast for the batched actor forward (default off: fp32)
    --actor-threads N      intra-op threads of the batched forward (default 1)
    --actor-no-jit         eager batched forward (default: traced + frozen once per net, ~0.2 s)
    --actor-nice N         os.nice(N) in the actor processes so the learner is not starved (e.g. 10)
    --actor-stats          print the hub statistics to stderr after every collect
The workers are spawned (as scripts/remote/run_ppo.py does on Linux).
"""
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def _pop(argv, name, default=None, flag=False, cast=str):
    if name not in argv:
        return default
    i = argv.index(name)
    if flag:
        del argv[i]
        return True
    v = argv[i + 1]
    del argv[i:i + 2]
    return cast(v)


def main():
    argv = sys.argv[1:]
    group = _pop(argv, "--actor-group", 8, cast=int)
    cfg = dict(max_wait=_pop(argv, "--actor-max-wait", 0.05, cast=float),
               bf16=bool(_pop(argv, "--actor-bf16", False, flag=True)),
               threads=_pop(argv, "--actor-threads", 1, cast=int),
               stats=bool(_pop(argv, "--actor-stats", False, flag=True)),
               jit=not _pop(argv, "--actor-no-jit", False, flag=True),
               nice=_pop(argv, "--actor-nice", 0, cast=int))
    mp.set_start_method("spawn")
    import os
    if os.environ.get("SOKU_BENCH_ALLOW_NAN"):
        # benchmarks only: a metrics row with an inf value (train_ppo dumps with allow_nan=False) must not end the run
        import json
        _dumps = json.dumps
        json.dumps = lambda *a, **k: _dumps(*a, **{**k, "allow_nan": True})
    import soku_ai.train_ppo as tp
    from soku_ai.batched_actor_v13 import GroupFactory
    a = tp.parser().parse_args(argv)
    tp.ProcessPoolExecutor = GroupFactory(a.workers, group, cfg)
    res = tp.train(a)
    if res and res.get("early_stopped"):
        sys.exit(2)


if __name__ == "__main__":
    main()
