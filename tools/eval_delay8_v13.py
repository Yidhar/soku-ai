"""delay-8 acceptance metrics of v13 checkpoints on held-out blocks: the v13.2 validation (old range: K from the v13.2
mix, the stored 2..4 walk) and the same windows at every fixed own input delay K 0..8 and every fixed netplay lag L
2..9 (one condition per pass; the other at its old default K = 2 / walk).

  python tools/eval_delay8_v13.py --blocks D:/tmp/v13/valblk --ckpt a.pt b.pt [--steps 8] [--batch 64] > out.json

Prints one JSON object: {checkpoint: {"old": {...}, "K": {k: {...}}, "lag": {L: {...}}}} with the bc_v13.evaluate
metrics (dir / intent / btn / hold NLL, dir_acc, change / spell F1, onset_dir_acc, ...)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from soku_ai import bc_v13 as BC  # noqa: E402
from soku_ai import model_v13 as M  # noqa: E402
from soku_ai.blocks_v13 import BlockSet, find_blocks  # noqa: E402

KEYS = ("dir", "intent", "btn", "hold", "dir_acc", "intent_acc", "change_f1", "spell_f1", "onset_dir_acc")


class Fixed:
    """StepData-like source: the validation windows of `idx` with a fixed K and / or a fixed netplay lag."""

    def __init__(self, bs, idx, lc, batch, chunk, seed, K=None, lag=None):
        self.bs, self.idx, self.lc, self.batch, self.chunk, self.seed = bs, idx, lc, batch, chunk, seed
        self.K, self.lag = K, lag

    def __getitem__(self, step):
        wins = self.idx.windows(int(step), self.batch, self.chunk, self.seed, val=True)
        if self.K is not None or self.lag is not None:
            T = self.chunk
            out = []
            for w in wins:
                K = self.K if self.K is not None else 2
                dp = dict(K=np.full(T, K, np.int64), off=np.arange(T, dtype=np.int64), net=self.lag is not None,
                          lag=np.full(T, self.lag if self.lag is not None else -1, np.int64))
                out.append(w[:2] + (K,) + w[3:6] + (dp,))
            wins = out
        return BC.build_batch(self.bs, self.idx, self.lc, wins, self.chunk)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", required=True)
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--val-frac", type=float, default=1.0,
                   help="1.0: every match of --blocks is held out (valblk); 0.05 + --seed 13: the training run's split")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    bs = BlockSet(find_blocks(a.blocks))
    # every match of held-out blocks is validation (val_frac 0: rows marked val by the tiny-set rule otherwise)
    idx = BC.Index(bs, a.chunk, val_frac=a.val_frac, seed=a.seed, min_len=a.chunk + 8 + 4, **BC.NATURAL)
    lc = BC.LabelCache(bs, idx, a.seed)
    steps = range(a.steps)
    res = {}
    for path in a.ckpt:
        net = M.policy_from_checkpoint(torch.load(path, map_location="cpu", weights_only=False)).to(dev).eval()
        ev = lambda data: {k: round(v, 4) for k, v in BC.evaluate(net, data, steps, dev, None).items() if k in KEYS}
        r = dict(old=ev(Fixed(bs, idx, lc, a.batch, a.chunk, a.seed)))
        r["K"] = {k: ev(Fixed(bs, idx, lc, a.batch, a.chunk, a.seed, K=k)) for k in range(9)}
        r["lag"] = {L: ev(Fixed(bs, idx, lc, a.batch, a.chunk, a.seed, lag=L)) for L in range(2, 10)}
        res[path] = r
        print(json.dumps({path: r}), file=sys.stderr, flush=True)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
