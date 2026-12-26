"""BC loss: the likelihood of the player's whole answer, one row at a time and by hand; and it can be learned."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"scripts")]
V = pytest.importorskip("v15_feature_probe")
import v15_action_probe as AP  # noqa: E402
from soku_ai import bc_data_v15 as D, bc_v15 as BC, model_v15 as M  # noqa: E402


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Two seats of each character, cut to 1500 rows to keep this quick."""
    out, lines = tmp_path_factory.mktemp("bc"), []
    for char, seed in ((5, 31), (18, 32), (5, 33), (18, 34)):
        k, side = V.pick(1, seed, (char,))[0]
        r, sh = V.open_match(k), V.cache().shards[k]

        class Cut(D._Packets):
            def __init__(self, r):
                self.all = [r.packet(i)[:2] for i in range(1501)]
        demo = AP.demo(V.cache(), sh, side)
        demo = demo._replace(**{n: getattr(demo, n)[:1501] for n in ("actions", "keys", "faces", "active", "front", "intro")})
        raw = D.Raw.of(V.cache(), sh)
        raw = D.Raw(*(q[:1501] if isinstance(q, np.ndarray) else q for q in raw))
        z, _ = D.seat(Cut(r), demo, raw, side, 12)
        np.savez(out/f"{k}-{side}.npz", **z)
        lines.append(json.dumps(dict(file=f"{k}-{side}.npz", match=str(k), side=side, char=char, rows=1500)))
    (out/"seats.jsonl").write_text("\n".join(lines), encoding="utf-8")
    return out


@pytest.fixture(scope="module")
def files(folder):
    train, val = BC.seats(folder)
    return train+val


def test_columns_keep_one_character_and_lose_no_row(files):
    s = BC.Stream(files, 4, 700, seed=3, workers=2, ahead=0)
    for c in s.columns:
        c.at = 0
    (batch, _, new), (more, _, again), (third, _, last) = (
        (D.expand(x), y, n) for x, y, n in (s._make() for _ in range(3)))
    chars = torch.cat((batch["chars"], more["chars"], third["chars"]))[..., 0]
    assert (chars == chars[0]).all() and set(chars[0].tolist()) == {6, 19}
    where = torch.nonzero(torch.cat((new, again, last))).tolist()
    assert sorted(where) == [[1500, i] for i in range(4)]                 # 1500 rows a match, then the next one
    got = torch.cat((batch["self"], more["self"], third["self"]))[:1500, 0].numpy()
    assert any(np.array_equal(got, D.Seat(q["path"]).inputs(0, 1500)["self"]) for q in files if q["char"]+1 == chars[0, 0])


def test_characters_get_columns_by_their_recordings_and_each_recording_comes_once():
    """No character is favoured: columns follow the recorded rows, and a character's columns share out its files."""
    rows = {c: 1000*(3+c % 7) for c in range(20)}
    files = [dict(char=c, rows=rows[c], path=f"{c}-{i}") for c in rows for i in range(40)]
    n, total = BC.shares(files, 256), sum(rows.values())
    assert sum(n.values()) == 256 and all(abs(n[c]-256*rows[c]/total) <= 1 for c in rows)
    assert set(BC.shares(files, 20).values()) == {1}
    with pytest.raises(ValueError):
        BC.shares(files, 19)

    class NoLoad(BC.Column):
        def __init__(self, files, rng, loader):
            self.files = files
    old, BC.Column = BC.Column, NoLoad
    try:
        s = BC.Stream(files, 256, 8, workers=1, ahead=0)
    finally:
        BC.Column = old
    given = [q["path"] for c in s.columns for q in c.files]
    assert sorted(given) == sorted(q["path"] for q in files) and all(len({q["char"] for q in c.files}) == 1 for c in s.columns)


def test_policy_loss_is_the_log_likelihood_of_whole_answers(files):
    torch.manual_seed(1)
    net, aux = M.ActorV15(), M.ContactAux()
    with torch.no_grad():
        for p in (*net.policy.prefix.parameters(), *net.policy.finish.parameters(), *net.residual.parameters()):
            p.add_(torch.randn_like(p)*0.05)
    compact, y, new = next(BC.Stream(files, 2, 512, seed=5, workers=2))
    batch = {**D.expand(compact), **y}
    with torch.no_grad():
        _, parts, _ = BC.losses(net, aux, compact, y, new, None)
        f, _, _ = net.sequence({k: batch[k] for k in (*M.INPUT_FLOATS, *M.INPUT_IDS, "flags")}, None, new if new.any() else None)
    total, n = 0.0, 0
    for j in range(2):
        one = net.merged(int(batch["chars"][0, j, 0])-1).policy
        for t in torch.nonzero(batch["sup"][:, j])[:, 0].tolist():
            root, d, b, h = batch["answer"][t, j].tolist()
            g, kind = f[t, j][None], int(batch["root"][t, j])
            with torch.no_grad():
                logits = (one.prefix if kind == 1 else one.finish)(g)[0]
                legal = [i for i in range(len(logits)) if int(batch["mask"][t, j]) >> i & 1]
                assert root in legal
                total -= float(logits[root]-torch.logsumexp(logits[legal], 0))
                if d >= 0:
                    assert (kind, root) in ((1, 0), (2, 3))              # `none` or `drop` are the two that ask on
                    i = lambda q: torch.tensor([q])                       # noqa: E731
                    total -= float(one.head_stick(g, i(kind-1))[0].log_softmax(0)[d])
                    total -= float(one.head_chord(g, i(d))[0].log_softmax(0)[b])
                    total -= float(one.head_hold(g, i(d), i(b))[0].log_softmax(0)[h])
            n += 1
    assert n > 100 and abs(total/n-float(parts["policy"])) < 2e-3


def test_a_small_batch_can_be_learned(files):
    torch.manual_seed(2)
    torch.set_num_threads(4)
    net, aux = M.ActorV15(), M.ContactAux()
    opt = BC.optimiser(net, aux, 2e-3)
    batch = next(BC.Stream(files, 2, 128, seed=6, workers=2))
    first = None
    for _ in range(40):
        total, parts, _ = BC.losses(net, aux, *batch, None)
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        first = first or {k: float(v) for k, v in parts.items()}
    assert float(parts["policy"]) < 0.5*first["policy"]
    assert float(parts["b_x"]) < 0.6*first["b_x"] and float(parts["b_tactic"]) < 0.6*first["b_tactic"]


def test_checks_run_and_a_checkpoint_loads_back(files, tmp_path):
    torch.manual_seed(3)
    net, aux = M.ActorV15(), M.ContactAux()
    out = BC.evaluate(net, aux, files[:2])
    assert out["decisions"] > 300 and np.isfinite(out["nll"])
    BC.save(tmp_path/"a.pt", net, aux, None, 7, {})
    again, ck = BC.load(tmp_path/"a.pt")
    assert ck["step"] == 7 and all(torch.equal(p, q) for p, q in zip(net.state_dict().values(), again.state_dict().values()))


def test_auc_counts_ties_as_half():
    assert BC.auc([1, 0, 1, 0], [2, 1, 2, 1]) == 1.0
    assert BC.auc([1, 0], [1, 1]) == 0.5
    assert BC.auc([0, 1, 1, 0], [3, 1, 2, 0]) == 0.5


def test_compact_batches_expand_to_the_plain_inputs(files):
    a, b = (D.Seat(q["path"]) for q in files[:2])
    cols = [[(a, 100, 400), (b, 0, 212)], [(b, 700, 1212)]]
    z = D.join([[s.compact(i, j) for s, i, j in c] for c in cols], 512)
    got = D.expand({k: torch.from_numpy(v) for k, v in z.items()})
    for c, parts in enumerate(cols):
        want = [s.inputs(i, j) for s, i, j in parts]
        for k in want[0]:
            assert np.array_equal(got[k][:, c].numpy(), np.concatenate([w[k] for w in want])), k


def test_weighting_rare_events_leaves_the_probability_true():
    """Whatever the weight, the best constant answer for events seen 3 times in 1000 is 0.003."""
    y = torch.zeros(1000)
    y[:3] = 1
    for w in (1.0, 20.0, 500.0):
        z = torch.zeros((), requires_grad=True)
        opt = torch.optim.LBFGS([z], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = BC.rare_loss(z.expand(1000), y, torch.tensor(w)).mean()
            loss.backward()
            return loss
        for _ in range(5):
            opt.step(closure)
        assert abs(float(z.detach().sigmoid())-0.003) < 1e-4
