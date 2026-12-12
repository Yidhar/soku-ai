"""v13.2 (coordinator brief + user corrections, 2026-12-11): threat skip (separate LayerNorms on ca / mp / bc, gated
skip of cat(LN(ca), LN(mp)) projected + the stop-gradient bullet probabilities straight into the intent / direction /
button heads, bypassing the trunk and the GRU in BC, live and PPO alike), exact calibration, legacy checkpoints
unchanged bit for bit."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import assemble_v13 as A
from soku_ai import bc_v13 as BC
from soku_ai import model_v13 as M

B8 = Path("D:/tmp/v13/blocks")
REF = Path("D:/tmp/v13/ref_logits_pre_v132.npz")
VALBLK = Path("D:/tmp/v13/valblk")
CKPTS = dict(smoke=Path("D:/thsoku/soku-ai/data/v13/bc_smoke/final_calibrated.pt"),
             v131=Path("D:/thsoku/soku-ai/data/v13/bc_v131/final_calibrated.pt"))


def _bs():
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    roots = find_blocks(B8) if B8.is_dir() else []
    if not roots:
        pytest.skip("no test block")
    return BlockSet(roots)


def _batch(K=2, n=3, chunk=12, step=4):
    bs = _bs()
    idx = BC.Index(bs, chunk, seed=1, **BC.NATURAL)
    lc = BC.LabelCache(bs, idx, 1)
    wins = [w[:2] + (K,) + w[3:] for w in idx.windows(step, n, chunk, 1, val=True)]
    return BC.build_batch(bs, idx, lc, wins, chunk)


def _trained_like(seed=0):
    torch.manual_seed(seed)
    net = M.PolicyV13().eval()
    with torch.no_grad():                       # make the skip matter
        for k in M.SKIP_HEADS:
            net.skip_gate[k].lin.weight.normal_(std=0.3)
            net.skip_proj[k].lin.weight.normal_(std=0.3)
    return net


def test_threat_skip_structure_and_init():
    net = M.PolicyV13()
    assert net.cfg["threat_skip"] and M.unaligned_layers(net) == []
    assert isinstance(net.ln_ca, torch.nn.LayerNorm) and isinstance(net.ln_mp, torch.nn.LayerNorm)
    assert isinstance(net.ln_bc, torch.nn.LayerNorm)
    assert net.skip_in.n_in == 2 * M.D_EN and net.skip_in.n_out == M.D_SKIP and M.SKIP_IN == 68
    for k in M.SKIP_HEADS:
        assert net.skip_gate[k].n_out == 2 * M.D and float(net.skip_gate[k].lin.bias.abs().sum()) == 0
        assert float(net.skip_proj[k].lin.weight.abs().sum()) > 0            # active from the start
    x, tg = _batch()
    xt = BC.to_torch(x, "cpu")
    with torch.no_grad():
        f, _, _, st = net.eval().forward_chunk(xt, torch.zeros(3, M.D))
    assert f.shape[-1] == 2 * M.D + M.SKIP_IN
    g = net.skip_gate_mean(f.reshape(-1, f.shape[-1]))
    assert all(0.45 < float(v.mean()) < 0.55 for v in g.values())          # gate ~0.5 at init
    fl = f.reshape(-1, f.shape[-1])
    with torch.no_grad():
        assert not torch.equal(net.dir_logits(fl), net.h_dir(fl[:, :2 * M.D]))   # the skip changes the heads
        assert torch.equal(net.hold_logits(fl, torch.zeros(len(fl), dtype=torch.long), torch.zeros(len(fl), 6)),
                           net.hold_logits(fl[:, :2 * M.D], torch.zeros(len(fl), dtype=torch.long), torch.zeros(len(fl), 6)))
    # the bullet probabilities in the skip are stop-gradient: decision losses do not train the bullet head through it
    net.train()
    f, _, _, st = net.forward_chunk(xt, torch.zeros(3, M.D))
    net.zero_grad()
    net.dir_logits(f.reshape(-1, f.shape[-1])).sum().backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in net.h_bullet.parameters())
    assert float(net.skip_in.lin.weight.grad.abs().sum()) > 0 and float(net.ln_ca.weight.grad.abs().sum()) > 0


def test_bc_live_ppo_parity_with_skip_active():
    from soku_ai.ppo_v13 import FLAT_DIM, PPOAdapterV13, pack
    net = _trained_like(1)
    x, tg = _batch(K=2, n=2, chunk=10)
    Tn, B = tg["sup"].shape
    xt = BC.to_torch(x, "cpu")
    with torch.no_grad():
        f_bc, _, _, _ = net.forward_chunk(xt, torch.zeros(B, M.D))
    # live: the traced / frozen LiveStep, one frame at a time, same noise -> same samples as the BC features
    example = {k: xt[k][0, :1] for k in M.LIVE_KEYS}
    live = M.make_live_step(net, example)
    gen = torch.Generator().manual_seed(3)
    for b in range(B):
        h = torch.zeros(1, M.D)
        for t in range(Tn):
            u = torch.rand(1, 30, generator=gen)
            vals = [xt[k][t, b:b + 1] for k in M.LIVE_KEYS]
            with torch.inference_mode():
                h, i_l, d_l, b_l, ho_l = live(h, u, torch.tensor(1.0), *vals)
                i_b, d_b, b_b, ho_b = M.gumbel_sample(net, f_bc[t, b:b + 1], u, 1.0)
            assert (int(i_l), int(d_l), int(ho_l)) == (int(i_b), int(d_b), int(ho_b)) and torch.equal(b_l, b_b)
    # PPO: flat columns -> encode_actor (skip after the GRU input) -> unroll -> policy_features -> ar_heads
    ad = PPOAdapterV13()
    ad.load_state_dict(net.state_dict())
    ad.eval()
    flat = np.stack([pack({k: x[k][:, b] for k in x if k != "extra"}, x["extra"][:, b]) for b in range(B)])
    assert flat.shape == (B, Tn, FLAT_DIM)
    with torch.no_grad():
        enc = ad.encode_actor(torch.from_numpy(flat.reshape(B * Tn, -1)))
        assert enc.shape[-1] == M.D + M.EXTRA + M.SKIP_IN
        h_seq, _ = ad.unroll_gru(ad.gru_input(enc).view(B, Tn, -1))
        feat = ad.policy_features(enc, h_seq.reshape(B * Tn, -1))
        fb = f_bc.transpose(0, 1).reshape(B * Tn, -1)
        assert torch.allclose(feat, fb, atol=1e-5)
        it = torch.as_tensor(tg["iy"].T.reshape(-1))
        dt = torch.as_tensor(tg["dir"].T.reshape(-1))
        pk = torch.as_tensor((tg["bits"].transpose(1, 0, 2).reshape(-1, 6) * (1 << np.arange(6))).sum(-1).astype(np.int64))
        dl, bl, il, hl = ad.ar_heads(feat, it, dt, pk)
        dl2, bl2, il2, hl2 = ad.ar_heads(fb, it, dt, pk)
        for a, b in ((dl, dl2), (bl, bl2), (il, il2), (hl, hl2)):
            assert torch.allclose(a, b, atol=1e-4)
        # rollout path: actor_step frame by frame gives the same features
        h = torch.zeros(1, M.D)
        for t in range(Tn):
            h, ft = ad.actor_step(enc[t:t + 1], h=h)
            assert torch.allclose(ft, fb[t:t + 1], atol=1e-5)


def test_exact_calibration_solvers():
    torch.manual_seed(0)
    z = torch.randn(5000) * 2 - 4                                           # rare, skewed (Jensen case)
    for target in (0.0081, 0.03, 0.5):
        d = BC.solve_bias(z, target)
        assert abs(float(torch.sigmoid(z.double() + d).mean()) - target) < 1e-7
    first_order = np.log(0.0081 / (1 - 0.0081)) - np.log(float(torch.sigmoid(z).mean()) / (1 - float(torch.sigmoid(z).mean())))
    assert abs(float(torch.sigmoid(z.double() + first_order).mean()) - 0.0081) > 1e-3    # the old rule misses
    lg = torch.randn(4000, 9) * 3
    freq = torch.tensor([0.9, 0.02, 0.02, 0.01, 0.01, 1e-4, 0.02, 0.01, 0.0099])
    freq = freq / freq.sum()
    s = BC.solve_intent_shift(lg, freq)
    assert torch.allclose(torch.softmax(lg.double() + s.double(), -1).mean(0), freq.double(), atol=1e-6)


def test_legacy_checkpoints_bit_exact_after_v132():
    if not (REF.is_file() and VALBLK.is_dir() and all(p.is_file() for p in CKPTS.values())):
        pytest.skip("reference outputs / checkpoints not on this machine")
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    ref = np.load(REF)
    bs = BlockSet(find_blocks(VALBLK))
    idx = BC.Index(bs, 16, val_frac=0.0, seed=13, **BC.NATURAL)
    lc = BC.LabelCache(bs, idx, 13)
    wins = [tuple(int(v) for v in w) + (False, -1) for w in ref["wins"]]
    x, tg = BC.build_batch(bs, idx, lc, wins, 16)
    xt, tt = BC.to_torch(x, "cpu"), BC.to_torch(tg, "cpu")
    t = {k: v.reshape(48, *v.shape[2:]) for k, v in tt.items()}
    for name, p in CKPTS.items():
        net = M.policy_from_checkpoint(torch.load(p, map_location="cpu", weights_only=False)).eval()
        assert not net.threat_skip
        with torch.no_grad():
            f, _, trunk, _ = net.forward_chunk(xt, torch.zeros(3, 320))
            f = f.reshape(48, -1)
            got = dict(intent=net.intent_logits(f), dir=net.dir_logits(f), btn=net.btn_logits(f, t["iy"], t["dir"]),
                       hold=net.hold_logits(f, t["dir"], t["bits"]), trunk=trunk)
        for k, v in got.items():
            assert np.array_equal(v.numpy(), ref[f"{name}_{k}"]), (name, k)


def test_calibration_leaves_never_labelled_intents_alone():
    """A class with zero human count (the retired intent 5) is masked while solving and keeps shift 0 (no unbounded
    push); the other classes match their frequencies under that mask (as the live policy samples)."""
    torch.manual_seed(1)
    lg = torch.randn(5000, 9) * 2
    lg[:, 5] -= 20                                           # the model never predicts it
    cnt = torch.tensor([900., 20, 20, 10, 10, 0, 20, 10, 10])
    freq = cnt / cnt.sum()
    s = BC.solve_intent_shift(lg, freq)
    assert float(s[5]) == 0.0
    mask = torch.zeros(9)
    mask[5] = float("-inf")
    p = torch.softmax(lg.double() + s.double() + mask.double(), -1).mean(0)
    keep = torch.arange(9) != 5
    assert torch.allclose(p[keep], freq.double()[keep], atol=1e-6)
    # the old Laplace target would have pushed class 5 far up
    lap = (cnt + 1) / (cnt.sum() + 9)
    s_old = BC.solve_intent_shift(lg, lap, valid=torch.ones(9, dtype=torch.bool))
    assert float(s_old[5]) > 8
