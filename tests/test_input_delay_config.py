"""A model can carry a netplay input delay in its checkpoint; every older checkpoint reads as 0."""
import pytest

from soku_ai.policy import checkpoint_delay, checkpoint_input_delay
from soku_ai.train_ppo import DEFAULTS


def test_input_delay_defaults_to_zero_and_is_validated():
    old = {"config": {"delay": 4, "delay_min": 1}}
    assert checkpoint_input_delay(old) == 0 and checkpoint_delay(old) == (4, 1)
    net = {"config": {"delay": 0, "delay_min": 0, "input_delay": 3}}
    assert checkpoint_input_delay(net) == 3 and checkpoint_delay(net) == (0, 0)
    for bad in (-1, 11, 2.0, "3", None):
        with pytest.raises(ValueError):
            checkpoint_input_delay({"config": {"input_delay": bad}})


def test_training_flag_is_off_by_default():
    assert DEFAULTS["netplay_input_delay"] is None
