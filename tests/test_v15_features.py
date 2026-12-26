"""Network inputs of V15: registry, object tracker, and one recorded match through every probe.

The recordings are private; without them only the first half runs. The large runs are
scripts/v15_feature_probe.py, their results are in phase0/features.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

from soku_ai import features_v15 as F
from soku_ai.perception_v15 import FIELD_CLOCKS, OBJECT_FIELDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
CORPUS = Path(__file__).resolve().parents[2]/"soku-ai/data/cache/shards_v3_raw"
recorded = pytest.mark.skipif(not CORPUS.exists(), reason="private recordings")


# ------------------------------------------------------------------ registry
def test_registry_covers_every_column():
    assert set(F.REGISTRY) == set(F.SHAPES)
    for block, cols in F.REGISTRY.items():
        assert len(cols) == int(np.prod(F.SHAPES[block])), block
        names = [c.name for c in cols]
        assert len(set(names)) == len(names), block
    assert len(F.SCHEMA_SHA256) == 64


def test_registry_names_only_public_view_fields():
    known = set(FIELD_CLOCKS) | set(F.EXTRA_SOURCES)
    for block, cols in F.REGISTRY.items():
        for c in cols:
            assert c.sources, (block, c.name)
            for s in c.sources:
                assert s in known, (block, c.name, s)
            assert c.clocks and (not c.known or c.known in {o.name for o in cols}), (block, c.name)


def test_native_only_columns_are_listed():
    for block, idx in F.NATIVE_ONLY.items():
        assert idx and max(idx) < len(F.REGISTRY[block])


# ------------------------------------------------------------ object tracker
def obj(x, y=0., frame=0, action=800, vx=0., vy=0., direction=1):
    row = dict.fromkeys(OBJECT_FIELDS, 0)
    row.update(x=x, y=y, frame=frame, action=action, vx=vx, vy=vy, direction=direction)
    return tuple(row[k] for k in OBJECT_FIELDS)


def grow(*ticks, dt=1):
    """Feed lists tick by tick; the owner is the tick number, so a new object is easy to see."""
    old, t = (), 0
    for objs in ticks:
        t += dt
        old = F.follow(old, objs, t, dt, t, t)
    return old


def test_middle_object_vanishes_and_the_rest_keep_their_birth():
    a = grow([obj(0, frame=5)], [obj(0, frame=6), obj(10, frame=0)], [obj(0, frame=7), obj(10, frame=1), obj(20, frame=0)],
             [obj(0, frame=8), obj(20, frame=1)])
    assert [q.owner for q in a] == [1, 3]


def test_new_object_in_place_of_a_dead_one_is_new():
    a = grow([obj(0), obj(600, action=801)], [obj(600, frame=1, action=801), obj(700, frame=0)])
    assert [q.owner for q in a] == [1, 2]


def test_hitstop_freezes_the_counter():
    a = grow([obj(0, frame=3), obj(5, frame=2)], [obj(0, frame=3), obj(5, frame=2)], [obj(0, frame=4), obj(5, frame=3)])
    assert [q.owner for q in a] == [1, 1]


def test_launch_jump_is_the_same_object():
    a = grow([obj(662, 182, 8)], [obj(553, 177, 9)])
    assert [q.owner for q in a] == [1]


def test_restarted_sequence_before_a_survivor_is_the_same_object():
    a = grow([obj(-93, 227, 120), obj(833, 100, 140)], [obj(400, 252, 0), obj(833, 100, 141)])
    assert [q.owner for q in a] == [1, 1]


def test_old_ghost_wins_over_its_short_trail_after_a_jump_of_the_clock():
    old = F.follow((), [obj(441, 200, 23, 899)], 1, 1, 7, 0)
    old = F.follow(old, [obj(441, 200, 423, 899), obj(615, 222, 14, 899), obj(524, 182, 9, 899)], 401, 400, 8, 0)
    new = F.follow(old, [obj(796, 137, 9, 899), obj(524, 208, 19, 899)], 411, 10, 9, 0)
    assert [q.owner for q in new] == [7, 8]


def test_trail_born_on_the_spot_of_the_ghost_does_not_take_its_place():
    old = F.follow((), [obj(370, 275, 0, 899)], 1, 1, 7, 0)
    old = F.follow(old, [obj(370, 275, 1, 899), obj(331, 268, 1, 899)], 2, 1, 8, 0)
    new = F.follow(old, [obj(409, 282, 2, 899), obj(331, 268, 2, 899), obj(370, 275, 1, 899)], 3, 1, 9, 0)
    assert [q.owner for q in new] == [7, 8, 9]


def test_twins_keep_their_order():
    a = grow([obj(0, frame=1), obj(0, frame=1)], [obj(9, frame=2, vx=9.), obj(9, frame=2, vx=9.)])
    assert [q.owner for q in a] == [1, 1]


def test_facing_relative_speed():
    q = F.follow((), [obj(100, vx=4., direction=-1)], 1, 1, 0, 0)[0]
    assert q.vx == -4.


def test_in_order_drops_the_crossing_pair():
    pair = [3, 0, 1, -1, 2]
    F._in_order(pair)
    assert pair == [-1, 0, 1, -1, 2]


# --------------------------------------------------------- one recorded match
@pytest.fixture(scope="module")
def probe():
    import v15_feature_probe
    return v15_feature_probe


@recorded
def test_inputs_do_not_move_before_a_change_is_public(probe):
    job, donor = probe.pick(2, 18, (5, 18))[0], probe.pick(2, 14, (3, 4, 15, 19))[0][0]
    rows = probe._leak((job, donor, 12))
    assert {r[0] for r in rows} >= {"opponent", "my own result", "opponent keys"}
    for kind, start, moved, allowed in rows:
        assert moved == allowed, (kind, start)       # None == None: never moves


@recorded
def test_same_numbers_as_v14(probe):
    bad, n = probe._against(probe.pick(6, 15, (5, 18))[1])
    # V14 reads their card levels under the weather of 12 frames ago, V15 under the present one.
    assert set(+bad) <= {"opp card slot_level"} and sum(n.values()) > 100_000


@recorded
def test_finite_and_inside_the_id_tables(probe):
    n, lo, hi, seen, cut, char = probe._health(probe.pick(2, 16, (5,))[0])
    assert n and not seen
    assert max(float(x.max()) for x in hi.values()) <= 10 and min(float(x.min()) for x in lo.values()) >= -10
    assert not cut["enemy cap full of live"]
