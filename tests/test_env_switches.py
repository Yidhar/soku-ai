"""Experiment switches of the headless environment: input delay and single-frame decisions. Both default to off."""
import inspect

import pytest

from soku_ai.env import DIR, HeadlessBattleEnv, InputDelay, Macro
from soku_ai.model import HOLD_DURATIONS_V8


def test_input_delay_shifts_keys_by_exactly_n_frames():
    d = InputDelay(3)
    keys = [(1, 0, k) for k in range(1, 8)]
    out = [d.push(k) for k in keys]
    assert out[:3] == [(0, 0, 0)] * 3 and out[3:] == keys[:4]
    z = InputDelay(0)
    assert [z.push(k) for k in keys] == keys
    with pytest.raises(ValueError):
        InputDelay(-1)


def test_macro_frame_control_holds_one_frame_and_drops_a_queued_hold():
    m = Macro(hold_durations=HOLD_DURATIONS_V8, interruptible=True, v8_mode=True)
    first = m.tick((5, 1, 0, 3), 1)                    # forward + A, hold index 3 = four frames
    assert first == (*DIR[5], 1) and len(m.q) == 3     # default: three repeats queued
    m.set_frame_control(True)
    assert len(m.q) == 0                               # switching on drops the queued hold
    assert m.tick((4, 0, 0, 3), 1) == (*DIR[4], 0) and len(m.q) == 0   # and a new action lasts one frame
    m.set_frame_control(False)
    m.tick((5, 0, 0, 3), 1)
    assert len(m.q) == 3


def test_macro_frame_control_never_cuts_a_motion_input():
    m = Macro(hold_durations=HOLD_DURATIONS_V8, interruptible=True, v8_mode=True)
    m.tick((0, 2, 1, 0), 1)                            # a 3-beat skill motion
    queued = len(m.q)
    assert queued >= 1
    m.set_frame_control(True)
    assert len(m.q) == queued


def test_switches_default_off():
    sig = inspect.signature(HeadlessBattleEnv.__init__).parameters
    assert sig["p1_input_delay"].default == 0 and sig["p2_input_delay"].default == 0
    assert sig["p1_combo_frame_control"].default is False and sig["p2_combo_frame_control"].default is False
    env = HeadlessBattleEnv("selfplay", worker=63, p1_char=18, p2_char=5, delay=4, delay_min=1)
    assert env.input_delay == (0, 0) and env.combo_frame_control == (False, False)
    with pytest.raises(ValueError):
        HeadlessBattleEnv("selfplay", worker=63, p1_char=18, p2_char=5, delay=4, delay_min=1, p1_input_delay=99)
    zero = HeadlessBattleEnv("selfplay", worker=63, p1_char=18, p2_char=5, delay=0, delay_min=0, p2_delay=4, p2_delay_min=1, p1_input_delay=3)
    assert (zero.delay, zero.delay_min, zero.p2_delay, zero.p2_delay_min) == (0, 0, 4, 1)
