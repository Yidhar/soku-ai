"""Network and live pilot: the training unroll, the plain step and the frozen live graphs must be one function."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"scripts")]
V = pytest.importorskip("v15_feature_probe")
from soku_ai import features_v15 as FV, model_v15 as M, play_v15 as P, v15_action as X  # noqa: E402

N = 240


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    net = M.ActorV15().eval()
    with torch.no_grad():                                                 # not the neutral birth values
        net.film_in[2].weight.normal_(std=0.01)
        net.keys_in.weight.normal_(std=0.05)
        for p in net.residual.parameters():
            p.normal_(std=0.02)
    return net


@pytest.fixture(scope="module")
def data():
    """Both characters, two opponents; a round start is forced in the middle."""
    out = []
    for k, side in V.pick(1, 13, (5,))+V.pick(1, 13, (18,))+V.pick(1, 14, (5,)):
        r = V.open_match(k)
        f, a = FV.FeaturesV15(side), V.begin(r, side, 2500)
        keys = [(*X.PAD[1+i*7 % 9], i % 3) for i in range(N) for _ in range(1+i % 5)]
        rows = [M.tensors({**f.step(v, p), "keys": M.KEYS.row(keys[:t], p.now.face, p.edges)})
                for t, (v, p) in enumerate(V.views((r.packet(i) for i in range(a, a+N)), side, 1))]
        rows[150]["flags"][0, 3] = True
        out.append(rows)
    return out


def stack(data):
    return {k: torch.stack([torch.cat([m[t][k] for m in data]) for t in range(N)]) for k in data[0][0]}


def test_the_data_exercises_what_the_network_branches_on(data):
    x = stack(data)
    assert len(set(x["chars"][0, :, 0].tolist())) == 2
    for i in range(1, 4):
        assert 0 < int(x["flags"][1:, :, i].sum()) < x["flags"][..., i].numel()


@torch.no_grad()
def test_step_and_frozen_live_graphs_equal_the_training_unroll(net, data):
    f, b, last = net.sequence(stack(data))
    for j, rows in enumerate(data):
        char = int(rows[0]["chars"][0, 0])-1
        one, live, h, g = net.merged(char), P.LiveNet(net, char), None, None
        for t, x in enumerate(rows):
            y, c, h = one.step(x, h)
            (z, prefix, finish, sticks), e, g = live.step(x, g)
            assert torch.allclose(y[0], f[t, j], atol=3e-5), (j, t)
            assert torch.allclose(z, y, atol=3e-5), (j, t)
            for p, q, r in zip(c, e, b):
                assert torch.allclose(p[0], r.view(N, len(data), *r.shape[1:])[t, j], atol=3e-5)
                assert torch.allclose(p, q, atol=3e-5)
        k = torch.tensor([3])
        want = net.answers(y, torch.tensor([char]), torch.tensor([1]), k, k)
        got = (prefix, finish, sticks[1:], live.head_chord(z, k), live.head_hold(z, k, k))
        assert all(torch.allclose(p, q, atol=3e-5) for p, q in zip(want, got))
        for p, q in zip(h[:3], last[:3]):
            assert torch.allclose(p[0], q[j], atol=3e-5)


@torch.no_grad()
def test_a_chunk_boundary_changes_nothing(net, data):
    x = stack(data)
    f, _, last = net.sequence(x)
    g, _, s = net.sequence({k: v[:97] for k, v in x.items()})
    h, _, s = net.sequence({k: v[97:] for k, v in x.items()}, s)
    assert torch.allclose(torch.cat((g, h)), f, atol=3e-5)
    assert all(torch.allclose(p, q, atol=3e-5) for p, q in zip(s[:3], last[:3]))


@torch.no_grad()
def test_a_new_match_forgets_everything_and_a_new_round_keeps_the_slow_memory(net, data):
    x = stack(data)
    new = torch.zeros(N, len(data), dtype=torch.bool)
    new[100] = True
    f, _, last = net.sequence(x, new_match=new)
    g, _, s = net.sequence({k: v[100:] for k, v in x.items()})
    assert torch.allclose(f[100:], g, atol=3e-5)
    assert all(torch.allclose(p, q, atol=3e-5) for p, q in zip(s[:3], last[:3]))
    whole, _, _ = net.sequence(x)
    late, _, _ = net.sequence({k: v[150:] for k, v in x.items()})        # row 150 is a round start
    assert not torch.allclose(whole[150:], late, atol=1e-3)


def test_policy_gradients_do_not_reach_the_belief_heads_and_characters_stay_apart(net, data):
    x = stack(data)
    f, b, _ = net.sequence({k: v[:40] for k, v in x.items()})
    net.zero_grad()
    f.square().mean().backward(retain_graph=True)
    assert net.b_tactic.weight.grad is None and net.b_x.weight.grad is None
    assert net.opp_gru.weight_ih.grad.abs().sum() > 0
    net.zero_grad()
    one = x["chars"][0, :, 0].tolist().index(5+1)
    f[:, one].square().mean().backward()
    assert all(p.grad is None or not p.grad.any() for p in net.residual["18"].parameters())
    assert any(p.grad is not None and p.grad.any() for p in net.residual["5"].parameters())
    net.zero_grad()


def test_columns_missing_from_recordings_start_without_effect():
    net = M.ActorV15()
    assert not net.self_in[0].weight[:, list(FV.NATIVE_ONLY["self"])].any()
    assert not net.opp_in[0].weight[:, list(FV.NATIVE_ONLY["opp"])].any()
    f = torch.randn(4, net.d)                                             # and residuals start as nothing
    k = torch.zeros(4, dtype=torch.long)
    a, b = (net.answers(f, torch.full((4,), c), k, k, k) for c in (5, 18))
    assert all(torch.equal(p, q) for p, q in zip(a, b))


def test_answers_respect_every_mask():
    class Rng:
        def __init__(self): self.r = np.random.default_rng(0)
        def random(self): return self.r.random()
    net, rng = P.LiveNet(M.ActorV15(), 5), Rng()
    out = net.step({**{k: torch.zeros((1, *M.SHAPES[k])) for k in M.INPUT_FLOATS},
                    **{k: torch.zeros((1, len(FV.INT_BLOCKS[k])), dtype=torch.long) for k in M.INPUT_IDS},
                    "flags": torch.zeros(1, 4, dtype=torch.bool)}, None)[0]
    now = X.Cues(*(0 for _ in X.Cues._fields))
    seen = set()
    for name, choices in (("prefix", ("none", "214", "66")), ("finish", ("wait", "drop")), ("finish", ("B",))):
        for _ in range(60):
            plan = X.Plan(X.Head(name, choices), now, ())
            a = P.decide(net, out, plan, rng)
            assert a[0] in choices and plan.ask(a) is None
            seen.add((name, a[0], len(a)))
    assert {(n, a, k) for n, a, k in seen} >= {("prefix", "none", 4), ("prefix", "214", 1), ("finish", "wait", 1),
                                               ("finish", "drop", 4), ("finish", "B", 1)}
    assert P.decide(net, out, X.Plan(None, now, (), "motion"), rng) == ()


def test_pilot_replays_a_rollback_to_the_same_state(net):
    k, side = V.pick(1, 13, (5,))[0]
    r = V.open_match(k)
    a = V.begin(r, side, 2500)
    live = P.LiveNet(net, 5)
    p, q = (P.PilotV15(live, side, sample_seed=4) for _ in range(2))
    for i in range(a, a+120):
        packet = r.packet(i)
        assert p(*packet[:2]) == q(*packet[:2])
        if i % 40 == 39:
            q.rollback([r.packet(j)[:2] for j in range(i-8, i+1)])
    assert all(torch.equal(x, y) for x, y in zip(p.live.hidden[:3], q.live.hidden[:3]))
    with pytest.raises(ValueError):
        P.PilotV15(P.LiveNet(net, 18), side)(*r.packet(a)[:2])


def test_the_gpu_way_to_unroll_gives_the_same_numbers_and_gradients():
    torch.manual_seed(5)
    cell, x = torch.nn.GRUCell(12, 16), torch.randn(60, 9, 12, requires_grad=True)
    h, clear = torch.randn(9, 16, requires_grad=True), torch.rand(60, 9) < 0.06
    clear[0, 2] = clear[0, 5] = clear[59, 1] = clear[30, 3] = clear[31, 3] = True
    clear[:, 7] = False
    for c in (clear, None, torch.zeros_like(clear)):
        got = []
        for fused in (False, True):
            out, last = M.unroll(x, h, M._weights(cell), c, fused)
            g = torch.autograd.grad((out*torch.arange(16.)).sum()+last.square().sum(), (x, h, *cell.parameters()))
            got.append((out, last, *g))
        assert all(torch.allclose(p, q, atol=1e-4, rtol=1e-4) for p, q in zip(*got))
        slow = torch.zeros(9, 16)
        want = []                                                         # the slow memory: a plain loop
        on = torch.rand(60, 9) < 0.2
        for t in range(60):
            if c is not None:
                slow = slow*(~c[t])[:, None]
            slow = torch.where(on[t][:, None], cell(x[t], slow), slow)
            want.append(slow)
        for fused in (False, True):
            seq, last = M._gated(x, on, torch.zeros(9, 16), cell, c, fused)
            assert torch.allclose(seq, torch.stack(want), atol=1e-5) and torch.allclose(last, slow, atol=1e-5)


def test_characters_unrolled_side_by_side_are_the_same_as_one_by_one():
    torch.manual_seed(6)
    many, t = (3, 1, 5), 40
    x = [torch.randn(t, n, 12, requires_grad=True) for n in many]
    h = [torch.randn(n, 16, requires_grad=True) for n in many]
    clear = [torch.rand(t, n) < 0.06 for n in many]
    clear[0][0, 1] = clear[2][0, 0] = clear[2][-1, 4] = True
    base = torch.nn.GRUCell(12, 16)
    own = [[torch.randn_like(base.weight_ih, requires_grad=True), torch.randn_like(base.weight_hh, requires_grad=True)] for _ in many]
    got = []
    for together in (False, True):
        w = [(base.weight_ih+a*0.3, base.weight_hh+b*0.3, base.bias_ih, base.bias_hh) for a, b in own]
        out, last = M.unroll_many(x, h, w, clear, together)
        loss = sum((o*torch.arange(16.)).sum()+z.square().sum() for o, z in zip(out, last))
        got.append([*out, *last, *torch.autograd.grad(loss, (*x, *h, *base.parameters(), *(q for p in own for q in p)))])
    assert all(torch.allclose(p, q, atol=1e-4, rtol=1e-4) for p, q in zip(*got))
