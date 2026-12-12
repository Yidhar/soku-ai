"""Throughput of the v13 BC input pipelines and the training step (run on the training machine).

  python tools/bench_gpu_pipe_v13.py --blocks <block root> [--device cuda] [--batch 512] [--chunk 64]
      [--steps 20] [--cpu-workers 14] [--compile] [--batches 512,1024,2048]

Prints JSON lines: device pipeline frames/s (sampling + gather + assembly + labels, no training), the training step
alone on a fixed pre-built batch (bf16 autocast, fused AdamW on CUDA; optional torch.compile of the encoder),
both together, GPU memory, and (with --cpu-workers > 0) the CPU DataLoader path for comparison. Kernel-launch
count of one pipeline batch from the profiler (the device pipeline is launch-bound on a big GPU).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--batches", default="")
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--slots", type=int, default=0)
    p.add_argument("--cpu-workers", type=int, default=0)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                   help="torch.compile the encoder (default: on for CUDA, like bc_v13)")
    p.add_argument("--sdpa", choices=("auto", "no-cudnn", "all", "math", "efficient"), default="auto")
    p.add_argument("--compile-scope", choices=("encoder", "loss"), default="encoder")
    p.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"), default="default")
    p.add_argument("--reset-cut", choices=("shared", "grid", "independent"), default="shared")
    p.add_argument("--sync-debug", action="store_true", help="torch.cuda.set_sync_debug_mode('warn') in the step loop")
    p.add_argument("--pipe-proc", action="store_true", help="also time the loop with the pipeline in its own process")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--stage-threads", type=int, default=0)
    a = p.parse_args()
    with BC_sdpa(a):
        run(a)


def BC_sdpa(a):
    from soku_ai import bc_v13 as BC
    return BC.sdpa_context(a.sdpa, a.device, max([a.batch] + [int(v) for v in a.batches.split(",") if v]))


class UtilSampler:
    """GPU utilization / memory sampled with nvidia-smi every 0.2 s while active (CUDA only)."""

    def __init__(self, dev):
        import subprocess
        import threading
        self.on = dev.type == "cuda"
        self.samples, self.stop = [], threading.Event()
        if self.on:
            def loop():
                while not self.stop.is_set():
                    try:
                        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                            "--format=csv,noheader,nounits", "-i", str(dev.index or 0)],
                                           capture_output=True, text=True, timeout=5).stdout.split(",")
                        self.samples.append((float(o[0]), float(o[1])))
                    except Exception:
                        pass
                    self.stop.wait(0.2)
            self.th = threading.Thread(target=loop, daemon=True)
            self.th.start()

    def result(self):
        self.stop.set()
        if not self.samples:
            return None
        u = [v[0] for v in self.samples]
        return dict(util_mean=round(sum(u) / len(u), 1), util_min=min(u), util_max=max(u),
                    mem_used_gib=round(max(v[1] for v in self.samples) / 1024, 1), n=len(u))


def run(a):
    from soku_ai import bc_v13 as BC
    from soku_ai import model_v13 as M
    from soku_ai.blocks_v13 import find_blocks
    from soku_ai.fast_gru import resolve_bf16
    from soku_ai.gpu_pipe_v13 import GpuData
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    roots = find_blocks(a.blocks)
    args = BC.parser().parse_args(["--blocks", a.blocks, "--out", "-"])
    sampling = dict(weather_w=(args.weather_hi, args.weather_other), bullet_w=args.bullet_oversample,
                    cap=args.oversample_cap, copycat=(args.copycat_cover, args.copycat_span), h_zero=args.h_zero,
                    ext_drop=args.ext_drop, reset_cut=a.reset_cut)
    t0 = time.time()
    # timing runs never rotate (rotation / staging is measured separately below): no prefetch thread competing
    # for the CPU / GIL with the launch-bound pipeline, no block swap inside a timed loop
    gd = GpuData(roots, a.chunk, a.batch, 13, dev, sampling, slots=a.slots or None, rotate_every=10 ** 9,
                 prefetch=False, stage_threads=a.stage_threads or None)
    mem = torch.cuda.memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None
    print(json.dumps(dict(setup_s=round(time.time() - t0, 1), setup=gd.setup, stage=gd.stage_log,
                          resident_blocks=len(gd.slot_of_block), store_gib=round(mem, 2) if mem else None)), flush=True)
    step_s = None
    for B in [a.batch] + [int(v) for v in a.batches.split(",") if v]:
        gd.batch = B
        x, tg = gd.batch_at(0)
        sync(dev)
        t0 = time.perf_counter()
        for s in range(1, a.steps + 1):
            gd.batch_at(s)
        sync(dev)
        dt = (time.perf_counter() - t0) / a.steps
        print(json.dumps(dict(stage="device_pipeline", batch=B, s_per_batch=round(dt, 4),
                              frames_per_s=round(B * a.chunk / dt))), flush=True)
        net = M.PolicyV13().to(dev)
        targs = BC.parser().parse_args(["--blocks", "-", "--out", "-", "--batch", str(B), "--device", a.device,
                                        "--compile-scope", a.compile_scope, "--compile-mode", a.compile_mode,
                                        "--reset-cut", a.reset_cut] + (["--compile"] if a.compile else
                                                                       ["--no-compile"] if a.compile is False else []))
        compiled = BC.maybe_compile(net, targs.compile, a.device, targs.compile_scope, targs.compile_mode)
        targs._compiled_scope = targs.compile_scope if compiled else None
        loss_fn = BC.make_loss_fn(net, targs, dev)          # exactly the training loop's step function
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, **(dict(fused=True) if dev.type == "cuda" else {}))
        hd = torch.zeros(B, dtype=torch.bool, device=dev)

        def step(x, tg, cuts):
            loss, parts = loss_fn(x, tg, hd, cuts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        cuts0 = gd.cuts_for(0)
        for _ in range(3):
            step(x, tg, cuts0)
        sync(dev)
        if a.sync_debug and dev.type == "cuda":
            torch.cuda.set_sync_debug_mode("warn")          # prints a warning for every sync inside the step
        t0 = time.perf_counter()
        for _ in range(a.steps):
            step(x, tg, cuts0)
        sync(dev)
        if a.sync_debug and dev.type == "cuda":
            torch.cuda.set_sync_debug_mode(0)
        ts = (time.perf_counter() - t0) / a.steps
        from soku_ai.gpu_pipe_v13 import StreamPrefetch
        # warm-up over the cut shapes the timed window will see: with a compiled whole step every distinct reset
        # cut is its own graph (grid: 3) and is compiled / captured the first time it appears - that is a one-off
        # cost of the run, not a per-step one (it made pipeline_plus_step look like seconds per step)
        seen = {tuple(gd.cuts_for(s) or ()) for s in range(100, 100 + a.steps)}
        for c in sorted(seen):
            step(x, tg, list(c) or None)
        sync(dev)
        try:
            from torch._dynamo.utils import counters
            n_graphs = dict(counters.get("stats", {})).get("unique_graphs")
        except Exception:
            n_graphs = None
        us = UtilSampler(dev)
        t0 = time.perf_counter()
        for xx, tt, cc in StreamPrefetch(gd, 100, 100 + a.steps):     # the training loop's overlapped pipeline
            step(xx, tt, cc)
        sync(dev)
        tb = (time.perf_counter() - t0) / a.steps
        util = us.result()
        tproc = None
        if a.pipe_proc and B == a.batch:
            # the same loop with the pipeline in its own process (its own store copy in the producer's context)
            from soku_ai.gpu_pipe_v13 import ProcPipe
            pp = ProcPipe(roots, a.chunk, B, 13, dev, sampling, 100, 100 + 2 * a.steps, slots=a.slots or None,
                          rotate_every=10 ** 9, stage_threads=a.stage_threads or None)
            it = iter(pp)
            for _ in range(a.steps // 2):
                step(*next(it))
            sync(dev)
            us2 = UtilSampler(dev)
            t0 = time.perf_counter()
            k = 0
            for xx, tt, cc in it:
                step(xx, tt, cc)
                k += 1
            sync(dev)
            tproc = dict(s_per_step=round((time.perf_counter() - t0) / max(k, 1), 4), steps=k,
                         batch_wait_s=round(pp.pipe_wait_seconds, 2), gpu=us2.result())
            pp.close()
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None
        if B == a.batch:
            step_s = tb
        print(json.dumps(dict(stage="train_step", batch=B, step_only_s=round(ts, 4), step_frames_per_s=round(B * a.chunk / ts),
                              pipeline_plus_step_s=round(tb, 4), end_to_end_frames_per_s=round(B * a.chunk / tb),
                              peak_gib=round(peak, 2) if peak else None, compile=compiled, sdpa=a.sdpa,
                              compile_scope=a.compile_scope, compile_mode=a.compile_mode, reset_cut=a.reset_cut,
                              cut_shapes=len(seen), dynamo_graphs=n_graphs, pipe_proc=tproc,
                              gpu=util)), flush=True)
        del net, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    # block staging (what a rotation costs): a block that is not resident, read with the parallel reader
    rest = [k for k in range(len(gd.bs.blocks)) if k not in gd.slot_of_block]
    if rest:
        import math
        gd.stage_log.clear()
        st = gd._stage(rest[0])
        t = st.timing
        rec = math.ceil(1.3 * t["total_s"] / step_s) if step_s else None
        print(json.dumps(dict(stage="block_staging", **t, step_s=round(step_s, 4) if step_s else None,
                              recommended_rotate_every=rec,
                              corpus_cycle_steps=rec * len(gd.bs.blocks) if rec else None)), flush=True)
    # launch count of one pipeline batch
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == "cuda" else [])
    with profile(activities=acts) as prof:
        gd.batch = a.batch
        gd.batch_at(999)
        sync(dev)
    ev = prof.key_averages()
    n_ops = sum(e.count for e in ev if e.key.startswith("aten::"))
    print(json.dumps(dict(stage="profile", aten_calls_per_batch=n_ops)), flush=True)
    print(ev.table(sort_by="cuda_time_total" if dev.type == "cuda" else "self_cpu_time_total", row_limit=15))
    if a.cpu_workers:
        data = BC.StepData(roots, a.chunk, a.batch, 13, sampling=sampling)
        loader = torch.utils.data.DataLoader(data, batch_size=None, sampler=range(a.steps + 4), num_workers=a.cpu_workers,
                                             prefetch_factor=2, pin_memory=dev.type == "cuda")
        it = iter(loader)
        for _ in range(4):
            next(it)
        t0 = time.perf_counter()
        for _ in range(a.steps):
            next(it)
        dt = (time.perf_counter() - t0) / a.steps
        print(json.dumps(dict(stage="cpu_loader", workers=a.cpu_workers, s_per_batch=round(dt, 4),
                              frames_per_s=round(a.batch * a.chunk / dt))), flush=True)


if __name__ == "__main__":
    main()
