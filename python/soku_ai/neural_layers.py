"""Network-only primitives shared by policy and critic implementations.

No checkpoint readers, game tables, action schemas or version-specific models.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALIGN = 32
LAG_SCALE = 8.0
GRU_EXTRA_WIDTH = 32


def extra_lag(lag):
    """(L / 8, [L > 4]) of observation lag L: the explicit lag inputs of the GRU extra (delay-8)."""
    lag = np.asarray(lag, np.float32)
    return lag / LAG_SCALE, (lag > 4).astype(np.float32)


def _al(n):
    return int(math.ceil(n / ALIGN) * ALIGN)


class AlignedLinear(nn.Module):
    """Linear whose in / out features are padded to multiples of 32 (zero input columns, sliced outputs)."""

    def __init__(self, n_in, n_out, bias=True):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out
        self.lin = nn.Linear(_al(n_in), _al(n_out), bias=bias)

    def forward(self, x):
        if x.shape[-1] != self.lin.in_features:
            x = F.pad(x, (0, self.lin.in_features - x.shape[-1]))
        y = self.lin(x)
        return y if self.n_out == y.shape[-1] else y[..., :self.n_out]


def stem(n_in, n_out):
    return nn.Sequential(AlignedLinear(n_in, n_out), nn.LayerNorm(n_out), nn.SiLU())


class SwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.w12 = AlignedLinear(d, 2 * ff)
        self.w3 = AlignedLinear(ff, d)

    def forward(self, x):
        a, b = self.w12(self.norm(x)).chunk(2, -1)
        return x + self.w3(F.silu(a) * b)


def _onehot(idx, n, dtype):
    """F.one_hot without its index-range check (a device -> host sync on CUDA); same values for indices in range."""
    return (idx[..., None] == torch.arange(n, device=idx.device)).to(dtype)


def gru_fused_segments(x, h0, weight_ih, weight_hh, bias_ih, bias_hh, resets=None, cuts=None):
    """The same recurrence through the fused (cuDNN on CUDA) GRU kernel: the chunk is cut at every step where some
    row resets, and each piece runs as one fused call with the reset rows' state zeroed before it. Weights are fp32
    parameters; under CUDA autocast the kernel runs in the autocast dtype, the returned state is fp32.
    cuts: the reset steps as host ints (a superset is fine: a cut where no row resets changes nothing) - given, no
    device -> host sync is needed to find them (batch samplers supply host indices)."""
    Tn = x.shape[0]
    if cuts is not None:
        cuts = [0] + [int(t) for t in cuts if 0 < int(t) < Tn]
    else:
        cuts = [0]
        if resets is not None:
            cuts += [int(t) for t in torch.nonzero(resets.any(1)).flatten().tolist() if t > 0]
    cuts = sorted(set(cuts)) + [Tn]
    h = h0.float()
    outs = []
    params = [weight_ih, weight_hh, bias_ih, bias_hh]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if resets is not None:
            h = h * (~resets[a]).to(h.dtype)[:, None]
        xin = x[a:b]
        hx = h.to(xin.dtype)[None]
        # args: has_biases, num_layers, dropout, train (must be True when gradients flow: cuDNN refuses a backward
        # of an inference-mode RNN), bidirectional, batch_first
        out, hn = torch._VF.gru(xin, hx, [p.to(xin.dtype) for p in params], True, 1, 0.0, torch.is_grad_enabled(),
                                False, False)
        outs.append(out.float())
        h = hn[0].float()
    return torch.cat(outs), h


def gru_sequence(x, h0, weight_ih, weight_hh, bias_ih, bias_hh, resets=None, cuts=None):
    """GRU over a chunk with the input projection hoisted: x [T, B, in] -> outputs [T, B, H], hT [B, H].
    Same numerics as stepping nn.GRUCell (gate order r, z, n). resets: bool [T, B] -> h is zeroed before step t.
    CUDA: the fused kernel (gru_fused_segments); CPU: fast_gru (one big input GEMM, bf16 recurrence under autocast)."""
    if x.is_cuda:
        return gru_fused_segments(x, h0, weight_ih, weight_hh, bias_ih, bias_hh, resets, cuts)
    try:
        from .fast_gru import gru_sequence as fast
        return fast(x, h0, weight_ih, weight_hh, bias_ih, bias_hh, resets)
    except ImportError:
        pass
    Tn, B, _ = x.shape
    H = h0.shape[-1]
    gi = (x.reshape(Tn * B, -1) @ weight_ih.t() + bias_ih).view(Tn, B, 3 * H)
    h = h0
    out = []
    for t in range(Tn):
        if resets is not None:
            h = h * (~resets[t]).to(h.dtype)[:, None]
        gh = h @ weight_hh.t() + bias_hh
        i_r, i_z, i_n = gi[t].chunk(3, -1)
        h_r, h_z, h_n = gh.chunk(3, -1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h = (1 - z) * n + z * h
        out.append(h)
    return torch.stack(out), h


def film_mod(h, gamma, beta):
    """Weather FiLM: h * (1 + tanh(gamma)) + beta (zero-initialised projection: identity at the start; the scale can
    reach (0, 2), the shift is free - not capped at 10% like the first version)."""
    return h * (1 + torch.tanh(gamma)) + beta
