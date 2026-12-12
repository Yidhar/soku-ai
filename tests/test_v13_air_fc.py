"""v13 air-combo frame control (env.air_combo_lock): one predicate for training (env), evaluation and live, on the
fair delayed view; motions are never cut; holds become 1 frame only while it is on."""
import pickle
from pathlib import Path

import numpy as np
import pytest

from soku_ai import env as E
from soku_ai import protocol as w

LIVE = Path("D:/thsoku/soku-ai/data/diag_v13_utsuho_flip/live_fixed.pkl")


def _frame(me_y=0.0, op_y=0.0, op_act=0, dx=100.0, face=1, hits=2, me_act=300):
    me = w.Fighter(x=400.0, y=me_y, face=face, hits=hits, action=me_act)
    op = w.Fighter(x=400.0 + dx, y=op_y, action=op_act, face=-face)
    return w.Frame(1, 0, (me, op))


def test_predicate_truth_table():
    lock = E.air_combo_lock
    assert lock(_frame(me_y=80, op_act=60), 0)                    # my air attack in my combo
    assert lock(_frame(me_y=80, op_y=120, op_act=96), 0)          # juggle
    assert not lock(_frame(op_y=120, op_act=60), 0)               # only the opponent airborne: off
    assert not lock(_frame(me_y=80, op_act=60, me_act=10), 0)     # airborne but not attacking (jump / dash)
    assert not lock(_frame(me_y=80, op_act=60, hits=0), 0)        # not MY combo (no hit counted yet)
    assert not lock(_frame(op_act=60), 0)                         # grounded combo: normal holds
    assert not lock(_frame(me_y=80, op_act=97), 0)                # knocked down (97+) is not hit stun
    assert not lock(_frame(me_y=80, op_act=60, dx=E.AIR_COMBO_DX + 1), 0)   # too far
    assert not lock(_frame(me_y=80, op_act=60, me_act=70), 0)     # I am in hit stun myself
    assert not lock(_frame(me_y=80, op_act=60, me_act=155), 0)    # I am in block stun myself
    f = _frame(me_y=80, op_act=60)
    assert not lock(w.Frame(1, 0, (f.players[0], w.Fighter(face=0))), 0)   # opponent not observed yet


def test_macro_frame_control_never_cuts_motions_and_forces_hold_1():
    m = E.Macro(hold_durations=(1, 2, 3, 4), v8_mode=True)
    m.tick((5, 1, 0, 3), 1)                                        # direct input, hold index 3 = 4 frames
    assert len(m.q) == 3
    m.set_frame_control(True)                                      # turning it on drops a queued hold
    assert len(m.q) == 0
    k = m.tick((5, 1, 0, 3), 1)
    assert len(m.q) == 0                                           # held 1 frame only
    m.set_frame_control(False)
    m.tick((0, 0, 1, 0), 1)                                        # a 3-frame skill motion (236)
    assert m._in_motion and len(m.q) == 2
    m.set_frame_control(True)
    assert len(m.q) == 2                                           # never cut a motion


@pytest.mark.skipif(not LIVE.is_file(), reason="no recorded live frames")
def test_env_and_live_use_the_same_predicate_on_the_delayed_view():
    """Recorded frames through a training-style Delay: HeadlessBattleEnv._apply_frame_control (training /
    evaluation) and run_agent's rule (live) switch identically, and both read the lagged view, not the true frame."""
    d = pickle.load(open(LIVE, "rb"))
    frames = [f for f in d["frames"] if f.match_state == 2]
    env = E.HeadlessBattleEnv("vscom", worker=24, p1_char=18, p2_char=15, p1_air_frame_control=True)
    env.sides = (0,)
    env.macros = [E.Macro(hold_durations=(1, 2, 3, 4), v8_mode=True), None]
    delay = E.Delay(9, 0, 2, seed=3, process="mix")
    on_env, on_live, on_true = [], [], []
    prev = None
    for f in frames:
        if prev is not None and f.seq != prev + 1:
            delay = E.Delay(9, 0, 2, seed=3, process="mix")         # a new round segment
        prev = f.seq
        view = delay.push(f)
        env._apply_frame_control([view, None])
        on_env.append(env.macros[0].frame_control)
        on_live.append(E.air_combo_lock(view, 0))                 # run_agent: macro.set_frame_control(lock(iview))
        on_true.append(E.air_combo_lock(f, 0))
    on_env, on_live, on_true = map(np.array, (on_env, on_live, on_true))
    assert (on_env == on_live).all() and on_env.any()
    assert (on_env != on_true).any()                              # the lag matters: the fair view is used
    print("air-combo frames", round(float(on_env.mean()), 4), "of", len(frames))
