"""BC loss: the likelihood of the player's whole answer, one row at a time and by hand; and it can be learned."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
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
        def __init__(self, files, rng, loader, skip=0):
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


def test_a_later_start_and_a_split_batch_give_the_same_rows(files):
    """Going on after 5 batches, or sharing the columns out among 2 cards, must not change what each column holds."""
    whole = BC.Stream(files, 4, 700, seed=3, workers=2, ahead=0)
    batches = [whole._make() for _ in range(8)]
    for rank in range(2):
        part = BC.Stream(files, 4, 700, seed=3, workers=2, ahead=0, rank=rank, ranks=2, done=5)
        for x, y, new in batches[5:]:
            x2, y2, new2 = part._make()
            x, x2 = D.expand(x), D.expand(x2)
            assert torch.equal(new[:, rank::2], new2)
            assert all(torch.equal(x[k][:, rank::2], x2[k]) for k in x) and all(torch.equal(y[k][:, rank::2], y2[k]) for k in y)


def test_batches_from_other_processes_are_the_same_in_another_order(files):
    whole = BC.Stream(files, 6, 300, seed=8, workers=2, ahead=0, done=2)
    many = BC.Streams(files, 6, 300, 8, makers=2, rank=1, ranks=2, done=2)
    mine = BC.columns(6, 1, 2, 2)
    assert sorted(torch.cat([BC.columns(6, r, 2, 2) for r in range(2)]).tolist()) == list(range(6))
    try:
        for _ in range(5):
            x, y, new = whole._make()
            x2, y2, new2 = BC.to_device(next(many), "cpu")
            x, x2 = D.expand(x), [D.expand(q) for q in x2]
            assert len(x2) == 2 and torch.equal(new[:, mine], new2) and all(torch.equal(y[k][:, mine], y2[k]) for k in y)
            assert all(torch.equal(x[k][:, mine], torch.cat([q[k] for q in x2], 1)) for k in x)
    finally:
        many.close()
    broken = BC.Streams([{**q, "path": "no such file"} for q in files], 6, 300, 8, makers=1)
    with pytest.raises(RuntimeError, match="no such file"):
        next(broken)
    broken.close()


@pytest.fixture(scope="module")
def data(folder, tmp_path_factory):
    """The same seats, one of them held out."""
    out = tmp_path_factory.mktemp("data")/"block"
    shutil.copytree(folder, out)
    pid = next(i for i in range(1, 9999) if D.held_out("x", (i, 0)))
    free = next(i for i in range(1, 9999) if not D.held_out("x", (i, 0)))
    lines = [json.loads(q) for q in (out/"seats.jsonl").read_text(encoding="utf-8").splitlines()]
    for i, q in enumerate(lines):
        q.update(pid=pid if i == 0 else free, foe_pid=free)
    (out/"seats.jsonl").write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    train, val = BC.seats(out.parent)
    assert len(val) == 1 and {q["char"] for q in train} == {5, 18}
    return out.parent


def test_every_epoch_is_kept_and_a_stopped_run_goes_on_exactly(data, tmp_path, monkeypatch):
    args = [str(data), "--epochs", "2", "--batch", "2", "--chunk", "250", "--warm", "2", "--threads", "2", "--save-every", "4",
            "--eval-every", "99", "--val-seats", "1"]
    BC.main([args[0], str(tmp_path/"a"), *args[1:]])
    names = sorted(q.name for q in (tmp_path/"a").glob("*.pt"))
    assert names == ["epoch1.pt", "epoch2.pt", "latest.pt"]
    real = BC.save

    def killed(path, *rest):
        real(path, *rest)
        if path.name == "latest.pt":
            raise KeyboardInterrupt
    monkeypatch.setattr(BC, "save", killed)
    with pytest.raises(KeyboardInterrupt):
        BC.main([args[0], str(tmp_path/"b"), *args[1:]])
    monkeypatch.setattr(BC, "save", real)
    with pytest.raises(SystemExit):                                        # never over an earlier run by accident
        BC.main([args[0], str(tmp_path/"b"), *args[1:]])
    with pytest.raises(SystemExit):                                        # nor with other settings
        BC.main([args[0], str(tmp_path/"b"), *args[1:], "--resume", "--seed", "1"])
    BC.main([args[0], str(tmp_path/"b"), *args[1:], "--resume"])
    for name in ("epoch1.pt", "epoch2.pt"):
        (one, p), (two, q) = (BC.load(tmp_path/d/name) for d in "ab")
        assert p["step"] == q["step"] and all(torch.equal(u, v) for u, v in zip(one.state_dict().values(), two.state_dict().values()))


def test_a_run_can_begin_with_the_weights_of_an_older_network(data, tmp_path):
    args = ["--steps", "2", "--batch", "2", "--chunk", "200", "--warm", "2", "--threads", "2", "--val-seats", "1"]
    torch.manual_seed(9)
    net, aux = M.ActorV15(), M.ContactAux()
    BC.save(tmp_path/"new.pt", net, aux, None, 0, {})
    ck = torch.load(tmp_path/"new.pt", weights_only=True)                  # as v15.net.1 wrote it: no layer for the held key
    del ck["net"]["keys_in.weight"]
    ck["version"] = "v15.net.1"
    torch.save(ck, tmp_path/"old.pt")
    again, _ = BC.load(tmp_path/"old.pt")
    assert all(torch.equal(u, v) for u, v in zip(net.state_dict().values(), again.state_dict().values()))
    BC.main([str(data), str(tmp_path/"a"), *args, "--init", str(tmp_path/"old.pt")])
    BC.main([str(data), str(tmp_path/"b"), *args, "--init", str(tmp_path/"new.pt")])
    (a, _), (b, _), = (BC.load(tmp_path/k/"latest.pt") for k in "ab")
    assert all(torch.equal(u, v) for u, v in zip(a.state_dict().values(), b.state_dict().values()))
    assert a.keys_in.weight.any() and not torch.equal(a.trunk.weight, net.trunk.weight)
    with pytest.raises(SystemExit):                                        # an unfinished run of the old network
        torch.save({**torch.load(tmp_path/"a"/"latest.pt", weights_only=True), "version": "v15.net.1"}, tmp_path/"a"/"latest.pt")
        BC.main([str(data), str(tmp_path/"a"), *args, "--init", str(tmp_path/"old.pt"), "--resume"])


def test_two_processes_learn_from_the_mean_of_their_gradients(data, tmp_path):
    """As torchrun starts them, against the same two steps worked out here one half after the other."""
    port = socket.socket()
    port.bind(("127.0.0.1", 0))
    env = {**os.environ, "WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port.getsockname()[1]), "USE_LIBUV": "0",
           "PYTHONPATH": str(Path(BC.__file__).resolve().parents[1])}
    port.close()
    cmd = [sys.executable, "-m", "soku_ai.bc_v15", str(data), str(tmp_path/"two"), "--steps", "2", "--batch", "2", "--chunk", "200",
           "--warm", "2", "--threads", "2", "--val-seats", "1", "--seed", "4", "--makers", "1", "--loaders", "2"]
    ran = [subprocess.Popen(cmd, env={**env, "RANK": str(r), "LOCAL_RANK": str(r)}) for r in range(2)]
    assert [q.wait(240) for q in ran] == [0, 0]

    train, _ = BC.seats(data)
    torch.manual_seed(4)
    net, aux = M.ActorV15(), M.ContactAux()
    params = [*net.parameters(), *aux.parameters()]
    opt = BC.optimiser(net, aux, 5e-4)
    half, state = [BC.Stream(train, 2, 200, 4, 2, rank=r, ranks=2) for r in range(2)], [None, None]
    for step in (1, 2):
        for g in opt.param_groups:
            g["lr"] = 5e-4*BC.rate(step, 2, 2)
        mean = [torch.zeros_like(p) for p in params]
        for r in range(2):
            opt.zero_grad()
            total, _, state[r] = BC.losses(net, aux, *next(half[r]), state[r])
            total.backward()
            for m, p in zip(mean, params):
                if p.grad is not None:
                    m += p.grad/2
        for m, p in zip(mean, params):
            p.grad = m
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    ck = torch.load(tmp_path/"two"/"latest.pt", weights_only=True)
    for k, v in net.state_dict().items():
        assert torch.allclose(v, ck["net"][k], atol=2e-6), k
    assert torch.allclose(torch.cat([q.fast for q in state]), ck["info"]["memories"][1], atol=1e-4)
