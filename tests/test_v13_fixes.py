"""Regression tests of the v13 bug list (P0-1 .. P1-5), on the test blocks under D:/tmp/v13 where data is needed."""
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import assemble_v13 as A
from soku_ai import bc_v13 as BC
from soku_ai import model_v13 as M

B8, B24 = Path("D:/tmp/v13/blocks"), Path("D:/tmp/v13/blocks24")


def _bs(root):
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    roots = find_blocks(root) if root.is_dir() else []
    if not roots:
        pytest.skip(f"no test block under {root}")
    return BlockSet(roots[:1])


# P0-1 -------------------------------------------------------------------------------------------------------------
def test_gru_fused_segments_match_cell_with_resets():
    """The CUDA path (fused kernel, cut at resets) computes the GRUCell recurrence; run here on CPU."""
    torch.manual_seed(0)
    cell = torch.nn.GRUCell(64, 32)
    x = torch.randn(12, 5, 64)
    h0 = torch.randn(5, 32)
    resets = torch.zeros(12, 5, dtype=torch.bool)
    resets[4, 1] = resets[9, 3] = resets[0, 2] = True
    out, hT = M.gru_fused_segments(x, h0, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh, resets)
    h = h0
    for t in range(12):
        h = h * (~resets[t]).float()[:, None]
        h = cell(x[t], h)
        assert torch.allclose(out[t], h, atol=1e-5)
    assert torch.allclose(hT, h, atol=1e-5)


def test_chunk_forward_under_bf16_autocast_has_no_dtype_mismatch():
    bs = _bs(B8)
    idx = BC.Index(bs, 16, seed=1)
    x, tg = BC.build_batch(bs, idx, BC.LabelCache(bs, idx, 1), idx.windows(0, 3, 16, 1), 16)
    net = M.PolicyV13()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _ = BC.compute_loss(net, BC.to_torch(x, "cpu"), BC.to_torch(tg, "cpu"))
    loss.backward()
    assert net.gru.weight_hh.grad is not None and torch.isfinite(net.gru.weight_hh.grad).all()


# P0-2 -------------------------------------------------------------------------------------------------------------
def test_habit_rates_equal_brute_force_on_every_match():
    from soku_ai.opp_pred import action_class
    bs = _bs(B8)
    b = bs.blocks[0]
    for k, m in enumerate(b.matches):
        f0, f1 = m["frame_start"], m["frame_end"]
        act = np.asarray(b.cache.p_u16[f0:f1, :, 0], np.int64)
        for loc in (5, (f1 - f0) // 2, f1 - f0 - 1):
            for s in (0, 1):
                cnt = np.zeros(12)
                for t in range(1, loc + 1):
                    if act[t, s] != act[t - 1, s]:
                        cnt[action_class(int(act[t, s]))] += 1
                want = np.minimum(cnt / (max(loc, 60) / 3600.0) / 30.0, 2.0)
                got = A.habit_rates(b, np.array([f0 + loc]), np.array([s]))[0, :12]
                assert np.allclose(got, want), (k, loc, s)


def test_batch_memory_does_not_grow_with_block_size():
    peaks = []
    for root in (B8, B24):
        bs = _bs(root)
        idx = BC.Index(bs, 32, seed=1)
        lc = BC.LabelCache(bs, idx, 1)
        BC.build_batch(bs, idx, lc, idx.windows(0, 4, 32, 1), 32)       # warm imports / tables
        tracemalloc.start()
        BC.build_batch(bs, idx, lc, idx.windows(1, 4, 32, 1), 32)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    n8 = _bs(B8).n_frames
    n24 = _bs(B24).n_frames
    assert n24 > 2.5 * n8
    assert peaks[1] < 1.6 * peaks[0] + (8 << 20), peaks          # not proportional to the block
    assert peaks[1] < (96 << 20)


# P0-3 / P0-4 ------------------------------------------------------------------------------------------------------
def test_fighter_vx_is_own_facing_and_own_keys_are_signed():
    bs = _bs(B8)
    b = bs.blocks[0]
    c = b.cache
    face = np.asarray(c.p_i8[:, 0, 0])
    vx = np.asarray(c.p_f32[:, 0, 2])
    g = np.concatenate((np.nonzero((face < 0) & (np.abs(vx) > 1))[0][:20], np.nonzero((face > 0) & (np.abs(vx) > 1))[0][:20]))
    g = g[(g > 10) & np.asarray(b.x.ok[g])]
    x = A.assemble(b, g, np.zeros(len(g), np.int64), g, np.ones(len(g), bool))
    col = A.FIGHTER_COLS.index("vx_ego")
    assert np.allclose(x["self"][:, col], np.clip(vx[g] / 16.0, -4, 4))
    fo = np.where(np.asarray(c.p_i8[g, 1, 0]) < 0, -1.0, 1.0)
    fm = np.where(face[g] < 0, -1.0, 1.0)
    assert np.allclose(x["opp"][:, col], np.clip(np.asarray(c.p_f32[g, 1, 2]) * fo * fm / 16.0, -4, 4))
    k0 = A.FIGHTER_COLS.index("keyhold0")
    keys = np.asarray(b.x.p_keys[g, 0], np.float64)
    assert np.allclose(x["self"][:, k0], np.clip(keys[:, 0] * fm, -60, 60) / 60.0)
    assert np.allclose(x["self"][:, k0 + 1], np.clip(keys[:, 1], -60, 60) / 60.0)
    assert (x["opp"][:, k0:k0 + 8] == 0).all()
    every = np.nonzero(np.asarray(b.x.ok))[0]
    xs = A.assemble(b, every[::50], np.zeros(len(every[::50]), np.int64), every[::50], np.ones(len(every[::50]), bool))
    assert (xs["self"][:, k0] < 0).any()                          # signed: holding back shows up negative


# P0-5 -------------------------------------------------------------------------------------------------------------
def test_cloudy_reduces_spell_cost_with_ext_and_in_legal_spell():
    bs = _bs(B8)
    b = bs.blocks[0]
    c = b.cache
    from soku_ai import tables_v13 as T
    cards = np.asarray(c.p_cards[:, 0, 0], np.int64)
    ci = T.card_index(np.asarray(c.p_i8[:, 0, 1], np.int64), cards)
    g = np.nonzero((cards >= 200) & (cards < T.NO_CARD) & (T.CARD_COST[ci] > 1) & np.asarray(b.x.ok))[0][:30]
    assert len(g)
    clear = A.assemble(b, g, np.zeros(len(g), np.int64), g, None, weather_override=(21, 21, 0))
    cloudy = A.assemble(b, g, np.zeros(len(g), np.int64), g, None, weather_override=(2, 2, 500))
    cost = A.CARD_SLOT.index("cost")
    assert np.allclose(cloudy["card"][:, cost], clear["card"][:, cost] - 0.2)
    idx = BC.Index(bs, 32, seed=1)
    ri = idx.train[0]
    k, stem, f0, f1, s, ss, se, w, v = idx.rows[ri]
    fm = np.array(c.frame_meta)
    try:
        c.frame_meta = fm.copy()
        c.frame_meta[:, 0] = 2
        lab = BC.SegmentLabels(b, f0, f1, s, ss, se, 1)
    finally:
        c.frame_meta = fm
    cards = np.asarray(c.p_cards[f0 + ss:f0 + se, s], np.int64)
    n = (cards < T.NO_CARD).sum(1)
    base = T.CARD_COST[T.card_index(np.asarray(c.p_i8[f0 + ss:f0 + se, s, 1], np.int64)[:, None], cards)[:, 0]]
    want = (cards[:, 0] < T.NO_CARD) & (np.where((cards[:, 0] >= 200) & (base > 1), base - 1, base) <= n)
    assert (lab.legal_spell == want).all()


# P1-1 -------------------------------------------------------------------------------------------------------------
def test_guard_requirement_is_bit1_xor_bit2():
    assert A.guard_requirement(np.array([0, 2, 4, 6, 16, 2 | 16])).tolist() == [0, 1, 1, 0, 0, 1]


# P1-2 -------------------------------------------------------------------------------------------------------------
def test_aux_targets_stop_at_the_segment_end():
    bs = _bs(B8)
    idx = BC.Index(bs, 32, seed=1)
    lc = BC.LabelCache(bs, idx, 1)
    for ri in idx.train[:6]:
        lab = lc.get(ri)
        assert (lab.opp8[-8:] == -1).all() and (lab.opp15[-15:] == -1).all()
        assert not lab.risk_ok[-20:].any() and not lab.hp60_ok[-60:].any()
        assert lab.risk_ok[:-20].all()


# P1-3 -------------------------------------------------------------------------------------------------------------
def test_film_identity_at_init_and_not_capped():
    net = M.PolicyV13()
    assert float(net.film.lin.weight.abs().sum()) == 0 and net.film.lin.bias is None      # v13.1: relative, no bias
    old = M.PolicyV13(**M.ARCH_LEGACY)
    assert float(old.film.lin.weight.abs().sum()) == 0 and float(old.film.lin.bias.abs().sum()) == 0
    h = torch.ones(2, 4)
    assert torch.equal(M.film_mod(h, torch.zeros(2, 4), torch.zeros(2, 4)), h)
    assert M.film_mod(h, torch.full((2, 4), 3.0), torch.zeros(2, 4)).min() > 1.9


# P1-4 -------------------------------------------------------------------------------------------------------------
def test_sample_skill_intents_press_exactly_b_or_c():
    torch.manual_seed(0)
    net = M.PolicyV13()
    f = torch.randn(400, 2 * M.D)
    with torch.no_grad():
        for intent_id, expect in ((2, "trigger"), (6, "none")):
            net.h_intent.lin.bias.zero_()
            net.h_intent.lin.weight.zero_()
            net.h_intent.lin.bias[intent_id] = 50.0
            i, d, b, h = net.sample(f)
            assert (i == intent_id).all()
            if expect == "trigger":
                assert (b.sum(-1) == 1).all() and (b[:, 1:3].sum(-1) == 1).all()
            else:
                assert (b == 0).all()


# P1-5 -------------------------------------------------------------------------------------------------------------
def test_critic_does_not_train_the_actor_and_eval_is_unweighted(monkeypatch):
    net = M.PolicyV13()
    st = {k: torch.randn(3, w, requires_grad=True) for k, w in M.STEMS.items()}
    h = torch.randn(3, M.D, requires_grad=True)
    net.value(st, h).sum().backward()
    assert h.grad is None and all(v.grad is None for v in st.values())
    seen = []
    real = BC.compute_loss
    monkeypatch.setattr(BC, "compute_loss", lambda *a, **k: (seen.append(k.get("pos_weight")), real(*a, **k))[1])
    bs = _bs(B8)
    data = BC.StepData([str(r.root) for r in bs.blocks], 16, 2, 1, val=True)
    BC.evaluate(net, data, range(1), torch.device("cpu"), None)
    assert seen and all(v == 1.0 for v in seen)          # (+ the vertical-slice pass)


# bf16 auto / threads (C3 AMX benchmark decision) ---------------------------------------------------------------------
def test_bf16_auto_only_for_v13_and_threads_per_physical_core():
    from soku_ai.fast_gru import affinity_cpus, configure_cpu_threads, cpu_bf16_support, physical_cores, resolve_bf16
    for fv in (8, 10, 12):
        assert resolve_bf16("auto", feature_version=fv) is False
        assert resolve_bf16("auto", feature_version=fv, device="cuda") is False
        assert resolve_bf16("on", feature_version=fv) is True
    assert resolve_bf16("auto", feature_version=13, device="cuda") is True
    assert resolve_bf16("auto", feature_version=13) == (cpu_bf16_support() == "amx")
    assert resolve_bf16("off", feature_version=13, device="cuda") is False
    assert resolve_bf16("auto") == (cpu_bf16_support() == "amx")      # unchanged without a version
    assert 1 <= physical_cores() <= affinity_cpus()
    before = torch.get_num_threads()
    try:
        n, _ = configure_cpu_threads(None)
        assert n == physical_cores()
    finally:
        torch.set_num_threads(before)
