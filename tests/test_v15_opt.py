"""Checks for the B300/CPU optimizations: .skz roundtrip, CharPlan parity, and batched evaluate()."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"python"))
from soku_ai import bc_data_v15 as D, bc_v15 as BC, features_v15 as FV, model_v15 as M  # noqa: E402


def _synthetic_seat(rng, n=320, char=5, foe=18):
    z = {}
    for k in D.DENSE:
        z[k] = rng.normal(0, 0.5, (n, *FV.SHAPES[k])).astype(np.float16)
    z["prefix"] = np.clip(z["prefix"], 0.0, 1.0).astype(np.float16)
    for k in D.RARE:
        m = max(1, n // 40)
        z[k] = rng.normal(0, 0.5, (m, *FV.SHAPES[k])).astype(np.float16)
        z[k+"_at"] = np.sort(rng.integers(0, m, size=n)).astype(np.int32)
    z["cards"] = rng.normal(0, 0.5, (10, FV.SHAPES["cards"][-1])).astype(np.float16)
    z["cards_at"] = np.tile(np.arange(10, dtype=np.int32), (n, 1))
    for k, i in D.OBJECTS:
        cap, w = FV.SHAPES[k]
        counts = rng.integers(0, min(3, cap) + 1, size=n)
        at = np.r_[0, np.cumsum(counts)].astype(np.int32)
        tot = int(at[-1])
        z[k] = rng.normal(0, 0.5, (tot, w)).astype(np.float16)
        z[i] = rng.integers(0, FV.N_IDS[i], size=tot).astype(np.int16)
        z[k+"_at"] = at
    for k in D.IDS:
        z[k] = rng.integers(0, FV.N_IDS[k], size=(n, len(FV.INT_BLOCKS[k]))).astype(np.int16)
    z["chars"] = np.tile(np.array([char + 1, foe + 1], dtype=np.int16), (n, 1))
    z["card_id"] = rng.integers(0, FV.N_IDS["card_id"], size=(n, 10)).astype(np.int16)
    z["flags"] = np.zeros((n, 4), dtype=bool)
    z["flags"][::16, 0] = True
    z["flags"][::80, 1] = True
    z["flags"][::160, 2] = True
    z["root"] = rng.integers(0, 3, size=n).astype(np.uint8)
    z["mask"] = np.full(n, 0xFFFF, dtype=np.uint16)
    ans = np.full((n, 4), -1, dtype=np.int16)
    for t in range(n):
        if z["root"][t] == 1:
            ans[t, 0] = rng.integers(0, M.N_PREFIX)
            if ans[t, 0] == 0:
                ans[t, 1:] = rng.integers(0, M.N_STICK), rng.integers(0, M.N_CHORD), rng.integers(0, M.N_HOLD)
        elif z["root"][t] == 2:
            ans[t, 0] = rng.integers(0, M.N_FINISH)
            if ans[t, 0] == 0:
                ans[t, 1:] = rng.integers(0, M.N_STICK), rng.integers(0, M.N_CHORD), rng.integers(0, M.N_HOLD)
    z["answer"] = ans
    z["sup"] = (z["root"] > 0) & (ans[:, 0] >= 0)
    z["tau"] = np.arange(n, dtype=np.int32)
    h = len(M.HORIZONS)
    z["y_tactic"] = rng.integers(0, 2, size=(n, h, len(M.TACTICS))).astype(bool)
    z["y_offset"] = rng.normal(0, 40, size=(n, h, 2)).astype(np.float16)
    z["y_future_ok"] = np.ones((n, h), dtype=bool)
    z["y_soon"] = rng.integers(0, 2, size=(n, len(M.SOON))).astype(bool)
    z["y_soon_ok"] = np.ones((n, len(M.SOON)), dtype=bool)
    z["y_tech"] = rng.integers(0, len(M.TECH), size=n).astype(np.uint8)
    z["y_tech_ok"] = np.ones(n, dtype=bool)
    z["y_contact"] = rng.integers(0, 32, size=n).astype(np.uint8)
    z["y_contact_ok"] = np.ones(n, dtype=bool)
    z["y_chase"] = rng.integers(0, 2, size=n).astype(bool)
    z["y_chase_ok"] = np.ones(n, dtype=bool)
    z["y_swing"] = rng.integers(0, 2, size=n).astype(bool)
    z["y_swing_ok"] = np.ones(n, dtype=bool)
    return z


def test_skz_roundtrip_and_keys(tmp_path):
    pytest.importorskip("zstandard")
    rng = np.random.default_rng(42)
    raw = _synthetic_seat(rng, n=256, char=5, foe=18)
    p_npz, p_skz = tmp_path/"s.npz", tmp_path/"s.skz"
    np.savez_compressed(p_npz, **raw)
    D._save_skz(p_skz, raw)
    a, b = D.Seat(p_npz), D.Seat(p_skz)
    assert a.n == b.n
    assert set(a.z) == set(b.z)
    for k in a.z:
        assert np.array_equal(a.z[k], b.z[k]), k
    assert np.array_equal(a.keys, b.keys)
    ia, ib = a.inputs(10, 120), b.inputs(10, 120)
    assert set(ia) == set(ib)
    for k in ia:
        assert np.array_equal(ia[k], ib[k]), k


def test_grouped_forward_backward_parity_net2():
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    net = M.ActorV15(d=64, ff=96, blocks=2, d_opp=48, d_slow=32, d_belief=16, rank=8)
    with torch.no_grad():
        net.film_in[2].weight.normal_(std=0.02)
        net.keys_in.weight.normal_(std=0.05)
        for p in net.residual.parameters():
            p.normal_(std=0.03)
    chars = [0, 3, 0, 5, 3, 0]
    t, b = 32, len(chars)
    seats = [D.Seat(_synthetic_seat(rng, n=t, char=c, foe=18)) for c in chars]
    comp = D.join([[s.compact(0, t)] for s in seats], t)
    x = D.expand({k: torch.from_numpy(v) for k, v in comp.items()})
    y = {k: torch.from_numpy(np.stack([s.targets(0, t)[k] for s in seats], axis=1)) for k in seats[0].targets(0, t)}

    # Reference ungrouped path
    net.zero_grad()
    f_ref, bel_ref, _ = net.sequence(x, None)
    row, terms = BC.policy_terms(net, f_ref.flatten(0, 1), x["chars"][..., 0].flatten() - 1,
                                 {k: v.flatten(0, 1) for k, v in y.items()})
    n_sup = max(1, y["sup"].sum().item())
    loss_ref = sum(v[1].sum() for v in terms.values()) / n_sup
    loss_ref.backward()
    grads_ref = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}

    # Grouped sync-free path
    net.zero_grad()
    plan = M.make_char_plan(chars, t, torch.device("cpu"))
    f_grp, bel_grp, _ = net.sequence(x, None, meta=plan)
    loss_grp, _ = BC.policy_loss_syncfree(net, f_grp, y, plan)
    loss_grp.backward()
    assert torch.allclose(f_ref, f_grp, atol=1e-5), (f_ref - f_grp).abs().max().item()
    assert torch.allclose(loss_ref, loss_grp, atol=1e-5), abs(loss_ref.item() - loss_grp.item())
    for k, p in net.named_parameters():
        if k in grads_ref:
            diff = (p.grad - grads_ref[k]).abs().max().item()
            assert diff < 1e-4, f"{k}: max grad diff {diff}"


def test_evaluate_batched_parity_net2(tmp_path):
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    net, aux = M.ActorV15(d=64, ff=96, blocks=2, d_opp=48, d_slow=32, d_belief=16, rank=8), M.ContactAux(d=64)
    with torch.no_grad():
        net.keys_in.weight.normal_(std=0.05)
    files = []
    for idx, (c, n) in enumerate([(2, 180), (2, 300), (2, 240), (7, 150), (7, 290)]):
        raw = _synthetic_seat(rng, n=n, char=c, foe=18)
        p = tmp_path/f"seat_{idx}.npz"
        np.savez(p, **raw)
        files.append(dict(path=str(p), char=c, match=f"m{idx}", rows=n))
    r1 = BC.evaluate(net, aux, files, t=128, eval_batch=1)
    r4 = BC.evaluate(net, aux, files, t=128, eval_batch=4)
    assert r1["decisions"] == r4["decisions"]
    assert abs(r1["nll"] - r4["nll"]) < 1e-5
    assert r1["nll_by_char"] == r4["nll_by_char"]
    assert r1["new_direction"] == r4["new_direction"]
    assert r1["hold_rate"] == r4["hold_rate"]
    assert r1["prefix_rate"] == r4["prefix_rate"]
    assert r1["finish_rate"] == r4["finish_rate"]
