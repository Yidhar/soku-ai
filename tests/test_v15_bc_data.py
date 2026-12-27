"""BC files against slow, independent recomputation from the raw recording."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"scripts")]
V = pytest.importorskip("v15_feature_probe")
import v15_action_probe as AP  # noqa: E402
from soku_ai import bc_data_v15 as B, features_v15 as FV, model_v15 as M, tables_v15 as TB, v15_action as X  # noqa: E402
from soku_ai.live_v15 import offline  # noqa: E402

DELAY = 13


@pytest.fixture(scope="module", params=[(5, 31), (18, 32), (3, 33), (6, 34), (13, 35)])
def made(request):
    char, seed = request.param
    k, side = V.pick(1, seed, (char,))[0]
    r, sh = V.open_match(k), V.cache().shards[k]
    packets, demo, raw = B._Packets(r), AP.demo(V.cache(), sh, side), B.Raw.of(V.cache(), sh)
    z, _ = B.seat(packets, demo, raw, side, DELAY)
    return packets, demo, side, z


def test_inputs_read_back_as_the_features(made):
    packets, demo, side, z = made
    seat, n = B.Seat(z), 3000
    record = X.label_episode(packets, side, demo, delay=DELAY)
    got = [seat.inputs(a, min(a+700, n)) for a in range(0, n, 700)]
    got = {k: np.concatenate([g[k] for g in got]) for k in got[0]}
    assert set(got) == set(M.INPUT_FLOATS) | set(M.INPUT_IDS) | {"flags"}
    for t, (f, v, plan, step) in enumerate(offline(packets, side, record.labels, delay=DELAY)):
        if t == n:
            break
        for k in M.INPUT_FLOATS:
            if k == "keys":                                              # not stored but worked out: test_v15_keys.py
                continue
            assert np.array_equal(got[k][t], f[k].astype(np.float16).astype(np.float32)), (t, k)
        for k in (*M.INPUT_IDS, "flags"):
            assert np.array_equal(got[k][t], f[k]), (t, k)


def test_stored_answers_drive_a_fresh_executor_to_the_same_keys(made):
    """The network has to give these answers, so they must be legal under the stored mask and reproduce the player."""
    packets, demo, side, z = made
    ex, names, same, used = X.Executor(), {1: X.MOTIONS, 2: M.FINISH}, 0, 0
    from soku_ai.perception_v15 import PerceptionV15
    pv, last, inside, outside = PerceptionV15(side, DELAY), X.ZERO, 0, 0
    for t in range(len(z["root"])):
        f, e = packets[t]
        v = ex.inputs(pv.step(f, e, sent=(last, X.ZERO) if not side else (X.ZERO, last)))
        plan = ex.plan(v)
        assert (plan.root is None) == (z["root"][t] == 0)
        a = z["answer"][t]
        if plan.root is not None:
            assert z["mask"][t] == sum(1 << names[z["root"][t]].index(c) for c in plan.root.choices)
        if plan.root is not None and a[0] < 0:                       # unsupported chord: played literally, never a target
            assert not z["sup"][t]
            step = X._drive(ex, v, plan, X.Label(literal=demo.keys[t+1]))
        else:
            answers = ()
            if plan.root is not None:
                answers = (names[z["root"][t]][a[0]],)
                if a[1] >= 0:
                    answers += (X.STICKS[a[1]], X.CHORDS[a[2]], X.HOLDS[a[3]])
            step = ex.step(v, answers)
        last = step.key
        inside += v["prefix_frames"] > 0
        used += z["sup"][t]
        same += step.key == demo.keys[t+1]
        command = v["prefix_frames"] > 0 or (plan.root is not None and plan.root.name == "prefix" and
                                             X.MOTIONS[max(a[0], 0)] in X.SKILL)
        outside += step.key != demo.keys[t+1] and not command
    # Skill commands are put into standard form, so the stick may differ inside one. Everywhere else: the same key.
    assert used > 1000 and outside == 0 and same/len(z["root"]) > 0.95


def test_future_labels_by_brute_force(made):
    packets, demo, side, z = made
    o, n = 1-side, len(z["root"])
    frames = [packets[i][0] for i in range(n+1)]
    act = [f.players[o].action for f in frames]
    rng = np.random.default_rng(0)
    seen = set()
    rows = np.concatenate([rng.choice(n-80, 500), np.flatnonzero(z["y_tech"][:n-80])[:60], np.flatnonzero(z["y_soon"][:n-80].any(1))[:200]])
    for t in rows.tolist():
        tau = int(z["tau"][t])
        live = lambda h: all(frames[i].match_state == 2 for i in range(t, t+h+1))            # noqa: E731
        me = frames[t].players[side]
        for k, h in enumerate(M.HORIZONS):
            assert z["y_future_ok"][t, k] == (live(h) and tau >= 0)
            if not z["y_future_ok"][t, k]:
                continue
            q, was = frames[t+h].players[o], frames[tau].players[o]
            age = t-tau+h
            x = min(1240., max(40., was.x+was.vx*was.face*age))
            y = max(0., was.y+was.vy*age-.3*age*(age+1))
            assert abs(z["y_offset"][t, k, 0]-(q.x-x)*(1 if me.face > 0 else -1)) < 0.6
            assert abs(z["y_offset"][t, k, 1]-(q.y-y)) < 0.6
            T, a = dict(zip(M.TACTICS, z["y_tactic"][t, k])), q.action
            assert T["melee"] == (300 <= a < 400) and T["shot"] == (400 <= a < 500) and T["skill"] == (500 <= a < 600)
            assert (T["guard_stand"] or T["guard_crouch"] or T["guard_air"]) == (150 <= a <= 166)
            assert T["be_in"] or T["be_out"] or not 220 <= a <= 226
            if 300 <= a < 400:
                g = TB.guard(q.character, a)
                assert T["melee_low"] == (g["stand"] == 0 and g["crouch"] == 1)
                assert T["melee_high"] == (g["stand"] == 1 and g["crouch"] == 0)
            seen |= {i for i, v in T.items() if v}
        starts = [i for i in range(t+1, t+17) if act[i] != act[i-1]]
        assert z["y_soon"][t, 0] == any(300 <= act[i] < 400 for i in starts if i <= t+8)
        tech = [act[i] for i in starts if act[i] in (180, 181, 197, 198, 199)]
        assert (z["y_tech"][t] > 0) == bool(tech)
        if len(set(tech)) == 1:
            assert M.TECH[z["y_tech"][t]] == str(tech[0])
    assert {"ground_free", "stunned", "melee", "guard_stand", "air_dash"} <= seen


def test_contact_labels_by_brute_force(made):
    packets, demo, side, z = made
    o, n = 1-side, len(z["root"])
    P = [packets[i][0].players for i in range(n+1)]
    kinds = set()

    def edge(i, d):
        a, b = P[i][d], P[i-1][d]
        hit, block = 50 <= a.action <= 96 or a.action in (100, 143, 145), 150 <= a.action <= 166
        before = 50 <= b.action <= 96 or b.action in (100, 143, 145) or 150 <= b.action <= 166
        if packets[i][0].match_state == 2 and (hit or block) and (
                not before or a.action != b.action or a.hp < b.hp or (block and a.spirit < b.spirit)):
            return "hit" if hit else "block"

    for t in np.random.default_rng(1).choice(n-40, 1500).tolist():
        if not z["y_contact_ok"][t]:
            continue
        want = 32
        for i in range(t+1, t+33):
            mine, theirs = edge(i, o), edge(i, side)
            if mine or theirs:
                kind = {"hit": 0, "block": 1}[mine] if mine else {"hit": 2, "block": 3}[theirs]
                want = (i-t-1)//4*4+kind
                break
        assert z["y_contact"][t] == want
        kinds.add(want % 4 if want < 32 else 4)
    assert kinds == {0, 1, 2, 3, 4}


def test_damage_of_an_exchange_never_crosses_a_round(made):
    z = made[3]
    ok = z["y_swing_ok"]
    assert ok.any() and np.abs(z["y_swing"][ok]).max() < 10
    assert not (z["y_chase"] & ~z["y_chase_ok"] & (z["y_contact"] % 4 != 0)).any()


def test_delay_is_fixed_per_seat_and_covers_the_range():
    d = [B.delay_of(str(i), s) for i in range(400) for s in (0, 1)]
    assert set(d) == set(B.DELAYS) and B.delay_of("7", 0) == B.delay_of("7", 0)
