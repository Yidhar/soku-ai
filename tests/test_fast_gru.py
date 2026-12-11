"""fast_gru.gru_sequence: exact GRUCell recurrence with one input-projection GEMM and a hand-written backward."""
import pytest
import torch

from soku_ai.fast_gru import (
    autocast_cpu_active, configure_cpu_threads, cpu_autocast, cpu_bf16_support, gru_sequence, resolve_bf16,
)
from soku_ai.model import SokuActorCritic


def _ref(cell, x, h0, resets):
    h, outs = h0, []
    for t in range(x.shape[0]):
        if resets is not None:
            h = h * (~resets[t]).to(h.dtype).unsqueeze(-1)
        h = cell(x[t], h)
        outs.append(h)
    return torch.stack(outs), h


@pytest.mark.parametrize("with_resets", [False, True])
@pytest.mark.parametrize("bias", [True, False])
def test_matches_grucell_loop_and_gradients_in_double(with_resets, bias):
    torch.manual_seed(3)
    T, B, D, H = 11, 6, 7, 5
    cell = torch.nn.GRUCell(D, H, bias=bias).double()
    x = torch.randn(T, B, D, dtype=torch.double, requires_grad=True)
    h0 = torch.randn(B, H, dtype=torch.double, requires_grad=True)
    resets = (torch.rand(T, B) < 0.25) if with_resets else None
    params = [x, h0, *cell.parameters()]

    o1, h1 = _ref(cell, x, h0, resets)
    (o1.sin().sum() + h1.cos().sum()).backward()
    g1 = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None
    o2, h2 = gru_sequence(x, h0, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh, resets)
    (o2.sin().sum() + h2.cos().sum()).backward()
    g2 = [p.grad.clone() for p in params]
    assert torch.allclose(o1, o2, atol=1e-12) and torch.allclose(h1, h2, atol=1e-12)
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, atol=1e-12)


def test_gradcheck_and_batch_first():
    torch.manual_seed(4)
    cell = torch.nn.GRUCell(4, 3).double()
    x = torch.randn(5, 2, 4, dtype=torch.double, requires_grad=True)
    h0 = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
    resets = torch.tensor([[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]], dtype=torch.bool)
    p = (cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh)
    assert torch.autograd.gradcheck(lambda a, b: gru_sequence(a, b, *p, resets)[0].sum(), (x, h0))
    o_tb, h_tb = gru_sequence(x, h0, *p, resets)
    o_bt, h_bt = gru_sequence(x.transpose(0, 1), h0, *p, resets.t(), batch_first=True)
    assert torch.equal(o_tb, o_bt.transpose(0, 1)) and torch.equal(h_tb, h_bt)


def test_fp32_matches_and_bf16_is_close():
    torch.manual_seed(5)
    T, B, D, H = 64, 16, 202, 192
    cell = torch.nn.GRUCell(D, H)
    x = torch.randn(T, B, D, requires_grad=True)
    h0 = torch.randn(B, H) * 0.5
    p = (cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh)
    o_ref, _ = _ref(cell, x, h0, None)
    o32, _ = gru_sequence(x, h0, *p)
    assert (o_ref - o32).abs().max() < 1e-5
    g_ref = torch.autograd.grad(o_ref.square().sum(), [x, *cell.parameters()])
    with cpu_autocast(True):
        assert autocast_cpu_active()
        o16, _ = gru_sequence(x, h0, *p)
    assert o16.dtype == torch.float32                      # hidden state / outputs stay fp32
    assert (o_ref - o16).abs().max() < 5e-2
    g16 = torch.autograd.grad(o16.square().sum(), [x, *cell.parameters()])
    for a, b in zip(g_ref, g16):
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
        assert cos > 0.995


def test_unroll_gru_keeps_the_fused_kernel_in_fp32_and_uses_fast_gru_under_autocast():
    torch.manual_seed(6)
    net = SokuActorCritic(32, 10)
    B, L = 4, 9
    x = torch.randn(B, L, net.gru.input_size, requires_grad=True)
    h0 = torch.randn(B, net.d)
    done = torch.zeros(B, L, dtype=torch.bool)
    done[1, 3] = done[2, 0] = True                         # done[:, j-1] resets h before step j
    # reference: the GRUCell loop with the PPO reset convention
    h, ref = h0, []
    for j in range(L):
        if j:
            h = h * (~done[:, j - 1]).float().unsqueeze(-1)
        h = net.gru(x[:, j], h)
        ref.append(h)
    ref = torch.stack(ref, 1)
    out32, last32 = net.unroll_gru(x, h0, done)
    assert (out32 - ref).abs().max() < 1e-5 and torch.allclose(last32, ref[:, -1], atol=1e-5)
    with cpu_autocast(True):
        out16, last16 = net.unroll_gru(x, h0, done)
    assert out16.dtype == torch.float32 and (out16 - ref).abs().max() < 5e-2
    out16.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_precision_and_thread_helpers():
    assert cpu_bf16_support() in ("amx", "avx512_bf16", "none")
    assert resolve_bf16("on") is True and resolve_bf16("off") is False
    assert resolve_bf16("auto") == (cpu_bf16_support() == "amx")
    with pytest.raises(ValueError):
        resolve_bf16("maybe")
    before = torch.get_num_threads()
    try:
        n, notes = configure_cpu_threads(2)
        assert n == 2 and isinstance(notes, list)
    finally:
        torch.set_num_threads(before)
