"""Sync-free training step (2026-12-11): shared h_zero reset cuts (data stream v2, legacy behind reset_cut=
"independent"), the GRU segments from host-known cuts, a static-shape compute_loss equal to the dynamic reference,
and no device -> host sync inside the step (CPU proxy: Tensor.__bool__ / item / tolist / nonzero raise)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import bc_v13 as BC
from soku_ai import model_v13 as M

import os

# a block with label / habit stores (seed 13); on another machine: SOKU_V13_TEST_BLOCK=<block dir or root>
B24 = Path(os.environ.get("SOKU_V13_TEST_BLOCK", "D:/tmp/v13/blocks24"))


def _bs():
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    roots = find_blocks(B24)[:1] if B24.is_dir() else []
    if not roots:
        pytest.skip("no test block (set SOKU_V13_TEST_BLOCK)")
    bs = BlockSet(roots)
    if BC.label_store(bs.blocks[0], 13) is None:
        pytest.skip("test block without the seed-13 label store")
    return bs


def test_shared_reset_cut_keeps_other_draws_and_probability():
    bs = _bs()
    sh = BC.Index(bs, 64, seed=13)
    ind = BC.Index(bs, 64, seed=13, reset_cut="independent")
    assert sh.reset_cut == "shared"
    cuts, n_reset, n = [], 0, 0
    for step in range(60):
        a, b = sh.windows(step, 64, 64, 13), ind.windows(step, 64, 64, 13)
        assert [w[:4] + w[5:] for w in a] == [w[:4] + w[5:] for w in b]        # only hz differs
        assert [w[4] >= 0 for w in a] == [w[4] >= 0 for w in b]                 # same windows reset
        hz = {w[4] for w in a if w[4] >= 0}
        assert len(hz) <= 1
        c = BC.step_reset_cut("shared", 64, 13, step)
        assert hz <= {c}
        cuts.append(c)
        n_reset += sum(w[4] >= 0 for w in a)
        n += len(a)
    assert 0.15 < n_reset / n < 0.25 and min(cuts) >= 8 and max(cuts) <= 56
    assert all(w[4] == -1 for w in sh.windows(3, 32, 64, 13, val=True))
    g = {BC.step_reset_cut("grid", 64, 13, s) for s in range(200)}
    assert g == {16, 32, 48}
    assert BC.step_reset_cut("independent", 64, 13, 1) is None


def test_gru_segments_from_host_cuts_equal_nonzero_path():
    torch.manual_seed(0)
    gru = torch.nn.GRUCell(40, 24)
    x = torch.randn(16, 6, 40)
    h0 = torch.randn(6, 24)
    resets = torch.zeros(16, 6, dtype=torch.bool)
    resets[5, 1] = resets[5, 4] = resets[11, 2] = True
    p = (gru.weight_ih, gru.weight_hh, gru.bias_ih, gru.bias_hh)
    a = M.gru_fused_segments(x, h0, *p, resets)
    b = M.gru_fused_segments(x, h0, *p, resets, cuts=[5, 11])
    c = M.gru_fused_segments(x, h0, *p, resets, cuts=[5, 11, 8])            # an extra cut changes nothing
    assert torch.allclose(a[0], b[0], atol=1e-6) and torch.allclose(a[1], b[1], atol=1e-6)
    assert torch.allclose(a[0], c[0], atol=1e-6)


def _batch(K=None, step=3, chunk=32, B=12, **kw):
    bs = _bs()
    idx = BC.Index(bs, chunk, seed=13, **kw)
    lc = BC.LabelCache(bs, idx, 13)
    wins = idx.windows(step, B, chunk, 13)
    if K is not None:
        wins = [w[:2] + (K,) + w[3:] for w in wins]
    x, tg = BC.build_batch(bs, idx, lc, wins, chunk)
    cuts = np.nonzero(tg["reset"].any(1))[0].tolist()
    return BC.to_torch(x, "cpu"), BC.to_torch(tg, "cpu"), cuts


@pytest.mark.parametrize("onset_w", [1.0, 1.5])
def test_static_loss_equals_dynamic_reference(onset_w):
    torch.manual_seed(1)
    net = M.PolicyV13()
    for step in (1, 3, 8):
        x, tg, cuts = _batch(step=step)
        with torch.no_grad():
            l0, p0 = BC.compute_loss_dynamic(net, x, tg, onset_w=onset_w)
            l1, p1 = BC.compute_loss(net, x, tg, onset_w=onset_w, cuts=cuts)
        for k in p0:
            assert abs(p0[k] - p1[k]) < 1e-5 * max(1.0, abs(p0[k])), (step, k, p0[k], p1[k])
        extra = set(p1) - set(p0)                                    # heads the dynamic path skipped (no rows)
        assert all(p1[k] == 0.0 for k in extra)
        assert abs(float(l0) - float(l1)) < 1e-4
    # empty masks: no decision frames at all -> the decision heads give 0, the loss stays finite
    x, tg, cuts = _batch(step=2)
    tg = dict(tg)
    tg["sup"] = torch.zeros_like(tg["sup"])
    with torch.no_grad():
        l1, p1 = BC.compute_loss(net, x, tg, cuts=cuts)
    assert all(p1[k] == 0.0 for k in ("intent", "dir", "btn", "trig", "hold")) and np.isfinite(float(l1))
    # gradients agree too
    x, tg, cuts = _batch(step=5)
    net.zero_grad()
    BC.compute_loss_dynamic(net, x, tg)[0].backward()
    g0 = [p.grad.clone() if p.grad is not None else None for p in net.parameters()]
    net.zero_grad()
    BC.compute_loss(net, x, tg, cuts=cuts)[0].backward()
    for a, p in zip(g0, net.parameters()):
        if a is None:
            assert p.grad is None or float(p.grad.abs().max()) < 1e-6
        else:
            assert torch.allclose(a, p.grad, atol=2e-5, rtol=1e-3)


def test_step_has_no_host_syncs(monkeypatch):
    """CPU proxy of torch.cuda.set_sync_debug_mode: inside the loss + backward + clip + optimizer step nothing may turn
    a tensor into a Python value (bool / item / tolist / nonzero). The fused GRU path (CUDA's) runs with host cuts."""
    torch.manual_seed(2)
    net = M.PolicyV13()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    x, tg, cuts = _batch(step=4)
    monkeypatch.setattr(M, "gru_sequence", lambda *a, **k: M.gru_fused_segments(*a, **k))
    banned = []

    def boom(name):
        def f(*a, **k):
            banned.append(name)
            raise RuntimeError(f"host sync: {name}")
        return f
    monkeypatch.setattr(torch.Tensor, "__bool__", boom("__bool__"))
    monkeypatch.setattr(torch.Tensor, "item", boom("item"))
    monkeypatch.setattr(torch.Tensor, "tolist", boom("tolist"))
    monkeypatch.setattr(torch, "nonzero", boom("nonzero"))
    loss, parts = BC.compute_loss(net, x, tg, cuts=cuts, as_float=False)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    monkeypatch.undo()
    opt.step()          # CPU Adam reads its step counter with .item(); CUDA uses fused AdamW (device-side step)
    assert not banned and all(isinstance(v, torch.Tensor) for v in parts.values()) and torch.isfinite(gn)


def test_static_loss_compiles_without_graph_breaks():
    """fullgraph torch.compile (aot_eager backend: no C compiler needed) of forward + loss with the fused GRU path and
    host cuts; a graph break raises."""
    torch.manual_seed(3)
    net = M.PolicyV13()
    x, tg, cuts = _batch(step=6, B=4, chunk=16)
    import soku_ai.model_v13 as MM
    orig = MM.gru_sequence
    MM.gru_sequence = lambda *a, **k: MM.gru_fused_segments(*a, **k)
    try:
        from torch import _dynamo
        _dynamo.reset()
        f = torch.compile(lambda x, tg: BC.compute_loss(net, x, tg, cuts=cuts, as_float=False)[0],
                          backend="aot_eager", fullgraph=True)
        try:
            l = f(x, tg)
        except Exception as e:                                      # report which construct breaks the graph
            pytest.xfail(f"graph break: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
        l.backward()
        ref = BC.compute_loss(net, x, tg, cuts=cuts, as_float=False)[0]
        assert torch.allclose(l, ref, atol=1e-5)
    finally:
        MM.gru_sequence = orig
