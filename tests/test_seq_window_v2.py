"""Sequential evalq2 windows, with the real queue API over an in-memory bucket."""
import importlib.util
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from soku_ai import evalq
from soku_ai.seqtest import SeqTest

try:
    from test_evalq import FakeGCS
except ImportError:
    from tests.test_evalq import FakeGCS


spec = importlib.util.spec_from_file_location("league", Path(__file__).parents[1] / "scripts/run_v13_league.py")
league = importlib.util.module_from_spec(spec)
spec.loader.exec_module(league)


def batch(test, chunk=4, window=16, chars=(18,), queue=None, adopt=None, seed_chunk=None):
    runner = SimpleNamespace(_enc=str, _dec=lambda s: s)
    queue = queue or evalq.Queue(FakeGCS(), "league/evalq2", "test")
    jobs = [[i, "neural", c, "rival", {"p1_char": c}]
            for i, c in enumerate(chars * (test.max_n if test else 40))]
    seq = (lambda j: j[4]["p1_char"], test) if test else None
    return league.Batch(runner, queue, dict(chunk=chunk, window=window, seed_chunk=seed_chunk), "ckpt", jobs,
                        script_com=False, difficulty=3, prio=0, seq=seq, adopt=adopt)


def complete(b, ci, outcomes):
    job, _ = b.q.g.get_json(f"{b.q.p}/jobs/{b.batch}/{ci:04d}.json")
    # Deliberately upload the rows in reverse order.
    rows = [dict(index=j[0], score=[2, 0] if outcomes[j[0]] else [0, 2]) for j in reversed(job["jobs"])]
    b.q.complete(job, rows, .1)
    b.poll(every=0)
    b.pump()


def test_h2h_only_contiguous_results_release_work_for_that_character():
    b = batch(SeqTest.from_rule(design="eps005"), chars=(18, 5))
    assert b.published == {0, 1, 2, 3}  # two 4-game chunks per character
    outcomes = [x for i in range(40) for x in (1, i % 2)]
    complete(b, 2, outcomes)  # char 18's second chunk beats its first
    assert b.published == {0, 1, 2, 3}
    complete(b, 3, outcomes)
    complete(b, 1, outcomes)
    # 4/8 cannot decide at 12 (4..8 wins vs reject <=3, accept >=10); fill through 16 immediately.
    assert b.published == {0, 1, 2, 3, 5, 7}
    complete(b, 0, outcomes)
    assert b.decisions[18]["n"] == 8 and b.closed == {18}
    assert not b.withdrawn


def test_mx_publishes_only_to_a_reachable_look():
    b = batch(SeqTest.from_rule(design="eps005"))
    outcomes = [0] * 6 + [1, 1] + [0] * 32
    complete(b, 0, outcomes)
    complete(b, 1, outcomes)
    assert b.published == {0, 1, 2}  # 2/8 can still reject at 12
    complete(b, 2, outcomes)
    assert b.ready() and b.result()[18]["n"] == 12
    assert b.result()[18]["decision"] == "reject" and not b.withdrawn


def test_adopt_legacy_overpublished_batch_without_replaying_or_changing_seeds():
    test = SeqTest.from_rule(design="eps005")
    old = batch(test, chunk=8)
    assert old.published == {0}
    # The old 16-game window could have advanced to chunk 2 with chunk 0 still leased.
    for ci in (1, 2):
        old.q.publish_chunk(old.batch, ci, old.payload[ci])
    complete(old, 1, [1] * 40)
    uid = old.q.g.n
    b = batch(test, chunk=8, queue=old.q, adopt=dict(batch=old.batch, seed0=old.seed0))
    assert old.q.g.n == uid and b.published == {0, 1, 2} and b.adopted_results == 1
    assert b.payload == old.payload
    complete(b, 0, [1] * 40)
    assert b.ready() and b.withdrawn == {2} and b.result()[18]["n"] == 8
    assert not b.q.open_chunks()


@pytest.mark.parametrize("chunk,window", [(4, 16), (8, 16), (3, 7), (4, 1)])
@pytest.mark.parametrize("test", [
    SeqTest.from_rule(design="eps005"), SeqTest.from_rule(design="exact"),
    SeqTest.from_rule(design="old"), SeqTest({5: 5, 13: 8}, {5: 1, 13: 7}, 13),
], ids=lambda t: t.name)
def test_reverse_completion_matches_serial_decisions_and_never_starves(test, chunk, window):
    rng = random.Random(123)
    for p in (0., .25, .5, .6, .8, 1.):
        outcomes = [rng.random() < p for _ in range(test.max_n)]
        b = batch(test, chunk, window)
        while not b.ready():
            pending = b.published - b.results.keys()
            assert pending
            prefix = len(b.group_rows(18))
            assert max(pending) * chunk < prefix + window
            complete(b, max(pending), outcomes)
        r = b.result()[18]
        assert (r["decision"], r["n"]) == test.decide(outcomes)
        assert [v["index"] for v in r["rows"]] == list(range(r["n"]))
        assert len(b.published) == (r["n"] + chunk - 1) // chunk


def test_non_sequential_jobs_remain_unlimited():
    b = batch(None, chunk=4, window=1)
    assert b.published == set(range(10))


@pytest.mark.parametrize("test,chars", [
    (None, (18,)),  # L1/L2
    (SeqTest.from_rule(design="eps005"), (18,)),  # MX
    (SeqTest.from_rule(design="eps005"), (5, 18, 12)),  # H2H
    (SeqTest({13: 7}, {13: 6}, 13), (5, 18)),  # partial parent and child chunks
])
def test_split_keeps_per_game_seed_from_original_round_robin(test, chars):
    seed0 = 1357
    opts = dict(chars=chars, adopt=dict(batch="p0-test", seed0=seed0))
    original = batch(test, chunk=8, **opts)
    split = batch(test, chunk=4, seed_chunk=8, **opts)
    expected = {job[0]: seed0 + ci for ci, payload in original.payload.items() for job in payload["jobs"]}
    actual = {job[0]: payload["seed"] for payload in split.payload.values() for job in payload["jobs"]}
    assert actual == expected
    assert len(actual) == len(split.jobs)
    assert all(payload["seed"] == seed0 + i for i, payload in original.payload.items())


@pytest.mark.parametrize("seed_chunk", [None, 0, -8, 6, 4, "8", 8.5])
def test_only_a_positive_integral_multiple_can_split_seeds(seed_chunk):
    b = batch(SeqTest.from_rule(), chunk=4, chars=(18, 5), seed_chunk=seed_chunk)
    assert all(payload["seed"] == b.seed0 + ci for ci, payload in b.payload.items())
