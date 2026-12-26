"""LiveV15: order of calls, attach rule, snapshot, rollback. Bitwise, on recorded packets."""
from pathlib import Path
import random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
CORPUS = Path(__file__).resolve().parents[2]/"soku-ai/data/cache/shards_v3_raw"
pytestmark = pytest.mark.skipif(not CORPUS.exists(), reason="private recordings")

from soku_ai.live_v15 import LiveV15, can_start  # noqa: E402


@pytest.fixture(scope="module")
def V():
    import v15_feature_probe
    return v15_feature_probe


@pytest.fixture(scope="module")
def match(V):
    k, side = V.pick(2, 13, (5, 18))[0]
    r = V.open_match(k)
    a = V.begin(r, side, 2000)
    return side, [r.packet(i) for i in range(a, a+700)]


def play(V, live, packets, first=0):
    out = []
    for i, (f, e) in enumerate(packets, first):
        tick = live.observe(f, e)
        out.append((V.bits(tick.features), live.act(V.drive(tick.plan, random.Random(i)), (live.hidden or 0)+1)))
    return out


def test_calls_come_in_pairs(match):
    side, packets = match
    live = LiveV15(side)
    with pytest.raises(RuntimeError):
        live.act()
    live.observe(*packets[0])
    for call in (lambda: live.observe(*packets[1]), lambda: live.rollback(packets[:1]), live.snapshot):
        with pytest.raises(RuntimeError):
            call()


def test_input_delay_rooms_are_refused():
    with pytest.raises(NotImplementedError):
        LiveV15(0, local_delay=2)


def test_attach_only_outside_a_contact(V, match):
    side, packets = match
    i = next(i for i, (f, _) in enumerate(packets) if not can_start(f, side))
    with pytest.raises(ValueError):
        LiveV15(side).observe(*packets[i])


def test_random_numbers_depend_on_the_tick_only(match):
    side, packets = match
    a, b = LiveV15(side, sample_seed=5), LiveV15(side, sample_seed=5)
    for live in (a, b):
        live.observe(*packets[0])
    a.rng().random()
    assert a.rng().random() == b.rng().random()


def test_snapshot_continues_bit_for_bit(V, match):
    side, packets = match
    live = LiveV15(side)
    play(V, live, packets[:400])
    copy = LiveV15(side)
    copy.restore(live.snapshot())
    assert play(V, live, packets[400:], 400) == play(V, copy, packets[400:], 400)


@pytest.mark.parametrize("depth", (1, 9, 63))
def test_rollback_after_wrong_frames(V, match, depth):
    side, packets = match
    ref, live = LiveV15(side), LiveV15(side)
    truth = play(V, ref, packets[:300])
    play(V, live, packets[:300])
    wrong = [(V.replace(g[0], seq=f.seq), V.replace(g[1], seq=e.seq))
             for g, (f, e) in zip(packets[:depth], packets[300-depth:300])]
    think = lambda tick: (tick.hidden or 0)+1        # noqa: E731
    live.rollback(wrong, think)
    live.rollback(packets[300-depth:300], think)
    assert live.hidden == ref.hidden and live.executor.state == ref.executor.state
    assert play(V, live, packets[300:], 300) == play(V, ref, packets[300:], 300) and truth


def test_rollback_needs_think_and_history(match):
    side, packets = match
    live = LiveV15(side, hidden=1)
    live.act(("none", 5, 0, 1) if live.observe(*packets[0]).plan.root else (), 2)
    with pytest.raises(ValueError):
        live.rollback(packets[:1])
    with pytest.raises(ValueError):
        live.rollback(packets[:2], lambda t: 0)


@pytest.mark.parametrize("seat", (0, 1))
def test_long_rollback_probe(V, seat):
    job = V.pick(8, 13, (5, 18))[seat]
    out = V._rollback((job, V.pick(2, 14, (3, 4, 15, 19))[0][0], 100+seat, 2000))
    assert out["ok"] and out["kinds"]["rollbacks"] > 10
