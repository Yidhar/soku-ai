"""Training-time GRU unroll and CPU precision / thread helpers for AMX machines.

`gru_sequence` runs exactly the `nn.GRUCell` recurrence over a whole chunk, but computes the input projection of
every step in ONE matrix product ([T*B, in] x [in, 3H]) - under `torch.autocast("cpu", torch.bfloat16)` that is a
large bf16 GEMM that oneDNN runs on AMX tiles - and leaves only `h @ W_hh^T` plus the gate math inside the time
loop. The hidden state and the gate arithmetic stay fp32 under autocast (only the two matrix products drop to
bf16), so the recurrence does not accumulate bf16 rounding.

ATen's fused CPU `torch._VF.gru` already precomputes the input projection, but autocast leaves it in fp32 (it is
not on the CPU autocast lower-precision list), so on an AMX machine the GRU would be the one fp32 island of the
update. `SokuActorCritic.unroll_gru` therefore keeps the fused kernel in fp32 and switches to this function only
while CPU bf16 autocast is active.

GRUCell math (gate order r, z, n as in torch):
    gi = x W_ih^T + b_ih ; gh = h W_hh^T + b_hh
    r = sigmoid(gi_r + gh_r) ; z = sigmoid(gi_z + gh_z) ; n = tanh(gi_n + r * gh_n) ; h' = (1 - z) * n + z * h
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F


def _mm(a, b_t, lowp):
    """a @ b_t.T with bf16 operands (fp32 accumulate in oneDNN, AMX tiles where present) when `lowp`."""
    if lowp:
        return torch.mm(a.to(torch.bfloat16), b_t.to(torch.bfloat16).t()).float()
    return torch.mm(a, b_t.t())


class _GRURecurrence(torch.autograd.Function):
    """The recurrent part of a GRU over T steps, given the precomputed input projections `gi` [T, B, 3H] (b_ih
    included). Hand-written backward: the time loop only does dh @ W_hh (one [B, 3H] x [3H, H] product per step);
    dW_hh and db_hh are ONE [3H, T*B] x [T*B, H] product after the loop, and d gi is returned whole so the input
    projection's weight / input gradients are again single big GEMMs (autograd of the F.linear outside)."""

    @staticmethod
    def forward(ctx, gi, h0, w_hh, b_hh, keep, lowp):
        T, B, H3 = gi.shape
        H = H3 // 3
        hp_all = gi.new_empty((T, B, H))      # h entering each step (after the reset)
        r_all = gi.new_empty((T, B, H))
        z_all = gi.new_empty((T, B, H))
        n_all = gi.new_empty((T, B, H))
        ghn_all = gi.new_empty((T, B, H))
        out = gi.new_empty((T, B, H))
        h = h0
        with torch.autocast("cpu", enabled=False):
            for t in range(T):
                if keep is not None:
                    h = h * keep[t]
                hp_all[t] = h
                gh = _mm(h, w_hh, lowp)
                if b_hh is not None:
                    gh = gh + b_hh
                i_r, i_z, i_n = gi[t].chunk(3, dim=1)
                h_r, h_z, h_n = gh.chunk(3, dim=1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h = n + z * (h - n)          # == (1 - z) * n + z * h  (ATen's gru_cell form)
                r_all[t], z_all[t], n_all[t], ghn_all[t], out[t] = r, z, n, h_n, h
        ctx.save_for_backward(hp_all, r_all, z_all, n_all, ghn_all, w_hh, keep)
        ctx.lowp = lowp
        ctx.has_bias = b_hh is not None
        return out, h

    @staticmethod
    def backward(ctx, g_out, g_hT):
        hp_all, r_all, z_all, n_all, ghn_all, w_hh, keep = ctx.saved_tensors
        lowp = ctx.lowp
        T, B, H = hp_all.shape
        d_gi = hp_all.new_empty((T, B, 3 * H))
        d_gh = hp_all.new_empty((T, B, 3 * H))
        carry = g_hT if g_hT is not None else hp_all.new_zeros((B, H))
        with torch.autocast("cpu", enabled=False):
            for t in range(T - 1, -1, -1):
                dh = carry if g_out is None else carry + g_out[t]
                r, z, n, hp, ghn = r_all[t], z_all[t], n_all[t], hp_all[t], ghn_all[t]
                dpre_n = dh * (1 - z) * (1 - n * n)
                dpre_z = dh * (hp - n) * z * (1 - z)
                dr = dpre_n * ghn
                dpre_r = dr * r * (1 - r)
                d_gi[t, :, :H], d_gi[t, :, H:2 * H], d_gi[t, :, 2 * H:] = dpre_r, dpre_z, dpre_n
                d_gh[t, :, :H], d_gh[t, :, H:2 * H], d_gh[t, :, 2 * H:] = dpre_r, dpre_z, dpre_n * r
                dhp = dh * z
                if lowp:
                    dhp = dhp + torch.mm(d_gh[t].to(torch.bfloat16), w_hh.to(torch.bfloat16)).float()
                else:
                    dhp = dhp + torch.mm(d_gh[t], w_hh)
                carry = dhp if keep is None else dhp * keep[t]
            dgh2 = d_gh.reshape(T * B, 3 * H)
            hp2 = hp_all.reshape(T * B, H)
            if lowp:
                d_w = torch.mm(dgh2.t().to(torch.bfloat16), hp2.to(torch.bfloat16)).float()
            else:
                d_w = torch.mm(dgh2.t(), hp2)
            d_b = dgh2.sum(0) if ctx.has_bias else None
        return d_gi, carry, d_w.to(w_hh.dtype), (d_b.to(w_hh.dtype) if d_b is not None else None), None, None


def gru_sequence(x, h0, weight_ih, weight_hh, bias_ih=None, bias_hh=None, resets=None, *, batch_first=False,
                 lowp=None):
    """Unroll a GRUCell over a chunk.

    x: [T, B, in] ([B, T, in] with batch_first); h0: [B, H] or None (zeros); resets: optional bool [T, B]
    ([B, T] with batch_first): where set, h is zeroed BEFORE that step (so `done[:, j-1]` of the PPO / BC code
    becomes `resets[:, j]`). `lowp` (default: CPU bf16 autocast is active) runs the two matrix products of the
    recurrence with bf16 operands; the input projection follows autocast (one big GEMM either way). Hidden state,
    gates and outputs stay fp32. Returns (outputs [T, B, H] or [B, T, H], h_T [B, H]).
    """
    if batch_first:
        x = x.transpose(0, 1)
        if resets is not None:
            resets = resets.transpose(0, 1)
    T, B, _ = x.shape
    H = weight_hh.shape[1]
    hdt = torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype
    h = x.new_zeros((B, H), dtype=hdt) if h0 is None else h0.to(hdt)
    if lowp is None:
        lowp = autocast_cpu_active()
    if T == 0:
        out = x.new_zeros((0, B, H), dtype=hdt)
        return (out.transpose(0, 1) if batch_first else out), h
    # One big GEMM for all steps' input projections (the AMX-friendly part).
    gi = F.linear(x.reshape(T * B, -1), weight_ih, bias_ih).to(hdt).view(T, B, 3 * H)
    keep = None if resets is None else (~resets.to(torch.bool)).to(hdt).unsqueeze(-1).contiguous()
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        # CUDA autocast would cast the recurrence's products to bf16 while h stays fp32: run it in fp32 there
        # (model_v13 uses the fused cuDNN kernel on CUDA; this keeps fast_gru correct if it is called anyway).
        with torch.autocast("cuda", enabled=False):
            out, h = _GRURecurrence.apply(gi.contiguous().float(), h, weight_hh.float(),
                                          None if bias_hh is None else bias_hh.float(), keep, False)
    else:
        out, h = _GRURecurrence.apply(gi.contiguous(), h, weight_hh, bias_hh, keep, bool(lowp))
    return (out.transpose(0, 1) if batch_first else out), h


# ---- CPU capability / precision / threads ---------------------------------------------------------------------

def _cpuinfo_flags():
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def cpu_bf16_support():
    """'amx' (AMX-BF16 tiles: Sapphire Rapids / Emerald Rapids / Granite Rapids - GCP C3, C4, N4 ...),
    'avx512_bf16' (e.g. Zen 4 / Cooper Lake: bf16 dot products, no tiles), or 'none'."""
    flags = _cpuinfo_flags()
    amx = ("amx_bf16" in flags and "amx_tile" in flags) if flags else False
    avx = "avx512_bf16" in flags if flags else False
    cpu = getattr(torch, "cpu", None)
    try:
        amx = amx or bool(cpu._is_amx_tile_supported())
    except Exception:
        pass
    try:
        avx = avx or bool(cpu._is_avx512_bf16_supported())
    except Exception:
        pass
    return "amx" if amx else ("avx512_bf16" if avx else "none")


def resolve_bf16(mode="auto", feature_version=None, device="cpu"):
    """--bf16 {auto,on,off} -> bool. 'on' / 'off' force it. 'auto': off for feature versions 8..12 (their PPO update
    is slower in bf16 even on AMX: casts + small matmuls, C3 benchmark 0.48-0.92x of fp32); for v13 (or when the
    version is not given) on with CUDA or AMX tiles - on AVX512-BF16 without tiles the casts cost about what the bf16
    dot products save (measured on a 7950X, tools/bench_train_step.py)."""
    mode = str(mode).lower()
    if mode in ("on", "true", "1", "yes"):
        return True
    if mode in ("off", "false", "0", "no"):
        return False
    if mode != "auto":
        raise ValueError("--bf16 must be auto, on or off")
    if feature_version is not None and int(feature_version) < 13:
        return False
    if str(device).startswith("cuda"):
        return True
    return cpu_bf16_support() == "amx"


def cpu_autocast(enabled):
    """CPU bf16 autocast context (a no-op context when disabled)."""
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(enabled))


def autocast_cpu_active():
    try:
        return bool(torch.is_autocast_enabled("cpu")) and torch.get_autocast_dtype("cpu") == torch.bfloat16
    except TypeError:   # older torch
        return bool(torch.is_autocast_cpu_enabled()) and torch.get_autocast_cpu_dtype() == torch.bfloat16


def physical_cores():
    """Physical cores among the CPUs of the affinity mask (hyperthread siblings count once): Linux sysfs topology;
    elsewhere psutil when available, else the logical count."""
    if hasattr(os, "sched_getaffinity"):
        try:
            cpus = os.sched_getaffinity(0)
            cores = set()
            for c in cpus:
                base = f"/sys/devices/system/cpu/cpu{c}/topology/"
                with open(base + "core_id") as fh:
                    core = fh.read().strip()
                try:
                    with open(base + "physical_package_id") as fh:
                        pkg = fh.read().strip()
                except OSError:
                    pkg = "0"
                cores.add((pkg, core))
            if cores:
                return len(cores)
        except OSError:
            pass
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    return affinity_cpus()


def affinity_cpus():
    """CPUs this process may run on (the affinity mask on Linux; os.cpu_count() elsewhere)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def configure_cpu_threads(n=None):
    """Set intra-op threads to `n` (or the physical cores of the affinity mask) and one inter-op thread; returns
    (threads, notes).

    oneDNN / OpenMP advice for AMX boxes (set in the environment BEFORE python starts - OpenMP reads it once):
      OMP_NUM_THREADS=<physical cores of the learner>, KMP_BLOCKTIME=1 (Intel OpenMP: do not spin after a GEMM,
      the game workers need those cores), KMP_AFFINITY=granularity=fine,compact,1,0 (pin learner threads to
      physical cores), and keep game workers off the learner's cores (taskset / docker --cpuset-cpus).
      Use physical cores, not hyperthreads: AMX has one tile unit per core.
    """
    threads = int(n) if n else physical_cores()      # one thread per physical core (hyperthreads hurt AMX)
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:     # already set (only allowed before the first parallel op)
        pass
    notes = []
    if sys.platform.startswith("linux"):
        for k, want in (("KMP_BLOCKTIME", "1"), ("OMP_NUM_THREADS", str(threads))):
            if os.environ.get(k) != want:
                notes.append(f"{k}={want} recommended (now {os.environ.get(k)!r})")
    return torch.get_num_threads(), notes
