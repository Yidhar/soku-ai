"""The held key: the live numbers by their definition, and the same numbers out of a stored file."""
from pathlib import Path
import random
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"scripts")]
from soku_ai import keys_v15 as K, v15_action as X  # noqa: E402


def test_row_by_its_definition():
    rng = random.Random(0)
    for _ in range(400):
        past = []
        while len(past) < rng.randint(0, 30):
            past += [(*X.PAD[rng.randint(1, 9)], rng.choice((0, 0, 1, 8)))]*rng.randint(1, 9)
        face, event = rng.choice((1, -1)), rng.random() < 0.5
        got = dict(zip(K.NAMES, K.row(past, face, event)))
        assert got.pop("event") == event
        want, past = dict.fromkeys(got, 0.0), past[-16:]
        if past:
            sticks = [k[:2] for k in past][::-1]
            age = next((i for i, s in enumerate(sticks) if s != sticks[0]), len(past))
            key = next((i for i, k in enumerate(past[::-1]) if k != past[-1]), len(past))
            want[f"stick{X.direction(past[-1], face)}"] = 1.0
            want["stick_age"], want["key_age"] = age/16, key/16
            if key <= 8:
                want[f"key_age{key}"] = 1.0
        assert got == want


V = pytest.importorskip("v15_feature_probe")


@pytest.fixture(scope="module", params=[(5, 31), (18, 32), (3, 33), (6, 34), (13, 35)])
def made(request):
    import v15_action_probe as AP
    from soku_ai import bc_data_v15 as B
    from soku_ai.live_v15 import offline
    char, seed = request.param
    k, side = V.pick(1, seed, (char,))[0]
    r, sh = V.open_match(k), V.cache().shards[k]
    packets, demo = B._Packets(r), AP.demo(V.cache(), sh, side)
    z, _ = B.seat(packets, demo, B.Raw.of(V.cache(), sh), side, 13)
    record = X.label_episode(packets, side, demo, delay=13)
    live, events, faces = [], [], []
    for f, v, plan, _ in offline(packets, side, record.labels, delay=13):
        live.append(f["keys"].copy())
        events.append(bool(plan.edges))
        faces.append(plan.now.face)
    return z, np.array(live), np.array(events), np.array(faces)


def test_a_stored_file_gives_the_live_numbers(made):
    z, live, events, faces = made
    got = K.rows(z)
    assert np.array_equal(K.events(z), events) and np.array_equal(got[:, K.EVENT], events)
    changes = lambda v: set((np.flatnonzero(v[1:] != v[:-1])+1).tolist())                       # noqa: E731
    assert changes(faces) <= changes(K.turns(z)) and len(changes(K.turns(z))-changes(faces)) <= 2      # round starts
    asked = z["sup"] > 0
    # What a file cannot tell: the stick under a chord the network has no word for, a skill started during the turn of a get-up.
    assert asked.sum() > 1000 and np.abs(got-live)[asked].max(1).__gt__(1e-6).mean() < 0.01


def test_nothing_of_the_future_is_in_it(made):
    """The answer of row t looks ahead (how long the key will be held). It may reach row t+1, never row t."""
    z, *_ = made
    whole, n = K.rows(z), len(z["root"])
    rng = np.random.default_rng(0)
    for t in rng.choice(n-100, 40)+50:
        cut = {k: v[:t+1].copy() for k, v in z.items() if k in ("self", "prefix", "opp", "rel", "acts", "root", "answer")}
        cut["answer"][t] = rng.integers(0, 4, 4)
        assert np.array_equal(K.rows(cut), whole[:t+1])


def test_people_change_when_time_is_up_and_go_on_after_an_event(made):
    """The reason these columns exist."""
    z, *_ = made
    rows = K.rows(z)
    a = z["answer"]
    on = (z["sup"] > 0) & (a[:, 1] >= 0) & rows[:, K.STICK].any(1)
    other = rows[np.arange(len(a)), a[:, 1].clip(0)] == 0
    event = rows[:, K.EVENT] > 0
    assert other[on & ~event].mean() > 3*other[on & event].mean()
