"""PPO learner cost per minibatch (forward + backward + optimizer), fp32 vs CPU bf16 autocast, on real rollouts.

1. Capture real rollouts once (runs a short train_ppo with the given argument file and saves the first update's
   input: hoisted values / priors included):
     python tools/bench_train_step.py capture --args D:/tmp/g13/smoke_args.txt --out D:/tmp/amx/rolls.pt
2. Time it (any machine; copy rolls.pt + the checkpoint there):
     python tools/bench_train_step.py bench --rolls D:/tmp/amx/rolls.pt --threads 4 --modes fp32,bf16 --reps 3
   prints one JSON line: ms per minibatch per mode, CPU bf16 capability, threads, shapes.
3. Equivalence on the same real batch:
     python tools/bench_train_step.py check --rolls D:/tmp/amx/rolls.pt
   - fp32 fused nn.GRU unroll vs fast_gru fp32 unroll: parameters after one full update must agree (~1e-6);
   - bf16 vs fp32: relative size and cosine of the parameter step, and the update's reported losses / KL.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402

from soku_ai import fast_gru, ppo, train_ppo  # noqa: E402
from soku_ai.model import SokuActorCritic  # noqa: E402
from soku_ai.policy import load_policy  # noqa: E402


def capture(args_file, out):
    argv = [x.strip() for x in Path(args_file).read_text(encoding="utf8").splitlines() if x.strip()]
    if "--updates" in argv:
        argv[argv.index("--updates") + 1] = "1"
    real_update = train_ppo.update
    saved = {}

    def grab(net, weights, opt, rolls, **kw):
        if not saved:
            init = argv[argv.index("--init-from") + 1]
            saved.update(rolls=rolls, kw=kw, weights=weights, init=init,
                         state=copy.deepcopy(net.state_dict()), args=argv)
            torch.save(saved, out)
            print(json.dumps({"captured": str(out), "rolls": len(rolls), "steps": len(rolls[0]["reward"])}), flush=True)
        return real_update(net, weights, opt, rolls, **kw)

    train_ppo.update = grab
    try:
        train_ppo.train(train_ppo.parser().parse_args(argv))
    finally:
        train_ppo.update = real_update


def _load(rolls_file):
    d = torch.load(rolls_file, map_location="cpu", weights_only=False)
    net, weights, _ = load_policy(d["init"])
    if net.opp_pred is None and any(k.startswith("opp_pred.") for k in d["state"]):
        net.add_opp_pred(int(d["state"]["opp_pred.2.bias"].numel()))      # train_ppo attaches it the same way
    net.load_state_dict(d["state"])
    return d, net


def _opt(net, fused=False):
    actor, critic = ppo.parameter_groups(net)
    return torch.optim.Adam([{"params": actor}, {"params": critic}], lr=3e-5, eps=1e-5,
                            **(dict(fused=True) if fused else {}))


def _run(d, net, *, bf16, seed=0, epochs=1, fused_adam=False):
    torch.manual_seed(seed)
    kw = dict(d["kw"], epochs=epochs, critic_only=False)   # the captured first update is a critic warm-up one
    kw.pop("bf16", None)
    if bf16:
        kw["bf16"] = True
    opt = _opt(net, fused_adam)
    rolls = copy.deepcopy(d["rolls"])
    t0 = time.perf_counter()
    stats = ppo.update(net, d["weights"], opt, rolls, **kw)
    return time.perf_counter() - t0, stats


def bench(rolls_file, threads, modes, reps):
    d, net0 = _load(rolls_file)
    torch.set_num_threads(threads)
    n, t = len(d["rolls"]), len(d["rolls"][0]["reward"])
    chunk, bc = d["kw"].get("chunk", 32), d["kw"].get("batch_chunks", 8)
    minibatches = (n * t // chunk + bc - 1) // bc
    res = dict(cpu_bf16=fast_gru.cpu_bf16_support(), threads=threads, rolls=n, steps=t, chunk=chunk,
               batch_chunks=bc, minibatches_per_epoch=minibatches, torch=torch.__version__)
    for mode in modes:
        times = []
        for r in range(reps + 1):          # first rep warms up oneDNN kernels
            net = copy.deepcopy(net0)
            dt, _ = _run(d, net, bf16=(mode == "bf16"), seed=r, fused_adam=(mode == "bf16"))
            if r:
                times.append(dt)
        res[f"{mode}_ms_per_minibatch"] = round(1000 * min(times) / minibatches, 2)
    if "fp32" in modes and "bf16" in modes:
        res["bf16_speedup"] = round(res["fp32_ms_per_minibatch"] / res["bf16_ms_per_minibatch"], 3)
    print(json.dumps(res), flush=True)


def check(rolls_file):
    d, net0 = _load(rolls_file)
    torch.set_num_threads(4)
    base = {k: v.clone() for k, v in net0.state_dict().items()}

    def after(net):
        return torch.cat([(net.state_dict()[k].float() - base[k].float()).flatten()
                          for k in base if base[k].is_floating_point()])

    net_a = copy.deepcopy(net0)
    _, s_a = _run(d, net_a, bf16=False)
    step_a = after(net_a)
    # fp32 through fast_gru instead of the fused kernel (same math, different kernel)
    orig = SokuActorCritic.unroll_gru

    def fast_unroll(self, x_seq, h0=None, done=None):
        B, L, _ = x_seq.shape
        resets = None
        if done is not None and L > 1:
            resets = torch.zeros((B, L), dtype=torch.bool)
            resets[:, 1:] = done[:, :-1]
        return fast_gru.gru_sequence(x_seq, h0, self.gru.weight_ih, self.gru.weight_hh, self.gru.bias_ih,
                                     self.gru.bias_hh, resets, batch_first=True, lowp=False)

    SokuActorCritic.unroll_gru = fast_unroll
    try:
        net_b = copy.deepcopy(net0)
        _, s_b = _run(d, net_b, bf16=False)
    finally:
        SokuActorCritic.unroll_gru = orig
    step_b = after(net_b)
    net_c = copy.deepcopy(net0)
    _, s_c = _run(d, net_c, bf16=True)
    step_c = after(net_c)
    cos = float(torch.nn.functional.cosine_similarity(step_a, step_c, dim=0))
    out = dict(
        fp32_fused_vs_fast_max_abs_param_diff=float((step_a - step_b).abs().max()),
        fp32_step_max_abs=float(step_a.abs().max()),
        bf16_vs_fp32_step_cosine=round(cos, 5),
        bf16_vs_fp32_step_norm_ratio=round(float(step_c.norm() / step_a.norm().clamp_min(1e-30)), 4),
        fp32_stats={k: round(float(v), 5) for k, v in s_a.items() if isinstance(v, (int, float))},
        bf16_stats={k: round(float(v), 5) for k, v in s_c.items() if isinstance(v, (int, float))},
    )
    print(json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--args", required=True)
    c.add_argument("--out", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--rolls", required=True)
    b.add_argument("--threads", type=int, default=0, help="0: the affinity mask size")
    b.add_argument("--modes", default="fp32,bf16")
    b.add_argument("--reps", type=int, default=3)
    k = sub.add_parser("check")
    k.add_argument("--rolls", required=True)
    a = ap.parse_args()
    if a.cmd == "capture":
        os.makedirs(Path(a.out).parent, exist_ok=True)
        capture(a.args, a.out)
    elif a.cmd == "bench":
        bench(a.rolls, a.threads or fast_gru.affinity_cpus(), [m.strip() for m in a.modes.split(",")], a.reps)
    else:
        check(a.rolls)


if __name__ == "__main__":
    main()
