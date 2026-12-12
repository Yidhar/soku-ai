"""Exact calibration of a v13 checkpoint (bc_v13.calibrate, the "v2" method: fixed-point intent biases over the labelled
classes only - intent 5 untouched - and bisection for the change-card / spell bits) on held-out blocks, natural clean
windows; writes a copy with the shifted biases and a `calibration` record.

  python tools/calibrate_v13.py --ckpt out/latest.pt --blocks valblk --out out/final_calibrated.pt [--steps 50]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from soku_ai import bc_v13 as BC  # noqa: E402
from soku_ai import model_v13 as M  # noqa: E402
from soku_ai.blocks_v13 import find_blocks  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--blocks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = M.policy_from_checkpoint(ck)
    roots = find_blocks(a.blocks)
    data = BC.StepData(roots, a.chunk, a.batch, a.seed, val_frac=0.0, sampling=BC.NATURAL)
    shifts = BC.calibrate(net, data, range(10 ** 9, 10 ** 9 + a.steps), "cpu")
    out = dict(ck)
    out["model"] = net.state_dict()
    out.setdefault("config", {}).setdefault("v13", {})["delay8"] = True
    out["calibration"] = dict(shifts, source=str(a.ckpt), data=f"{a.blocks}: {a.steps} x {a.batch} natural windows, "
                              f"seed {a.seed}", method="calibrate v2: exact bit bisection; intent fixed point over "
                                                       "labelled classes only (intent 5 untouched)")
    tmp = Path(a.out + ".tmp")
    torch.save(out, tmp)
    tmp.replace(a.out)
    print(json.dumps(dict(out=a.out, calibration=shifts)))


if __name__ == "__main__":
    main()
