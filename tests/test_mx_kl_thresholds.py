"""Regression checks for role-specific PPO KL alarms; no models or game required."""
from math import inf, nextafter

import pytest

from soku_ai.telemetry import check_rollout_alarms, should_early_stop


MX = "main_exploiter"


@pytest.mark.parametrize("role,total_cap,dir_cap", [
    (MX, 2.00, .85),
    ("main", 1.00, .45),
    ("league_exploiter", 1.00, .45),
    (None, 1.00, .45),
])
def test_kl_thresholds_are_strict_and_independent(role, total_cap, dir_cap):
    def check(kl, kl_dir):
        return check_rollout_alarms([dict(kl=kl, kl_dir=kl_dir)], role=role)

    clean = dict(alarms=[], warnings=[])
    high = dict(alarms=[], warnings=["KL_HIGH"])
    explode = dict(alarms=["KL_EXPLOSION"], warnings=[])
    assert check(.55, .25) == clean
    assert check(nextafter(.55, inf), .20) == high
    assert check(.50, nextafter(.25, inf)) == high
    assert check(total_cap, dir_cap) == high
    assert check(nextafter(total_cap, inf), .20) == explode
    assert check(.95, nextafter(dir_cap, inf)) == explode


@pytest.mark.parametrize("total", [None, inf, float("nan")])
def test_mx_nonfinite_kl_still_checks_finite_heads(total):
    def check(direction, button):
        row = dict(kl=total, kl_dir=direction, kl_btn=button, kl_hold=.25, kl_intent=inf)
        result = check_rollout_alarms([row], role=MX)
        assert "KL_INF_FRAMES" in result["warnings"]
        return result

    high = check(.75, 1.00)  # finite heads sum to exactly 2
    assert high["alarms"] == [] and "KL_HIGH" in high["warnings"]
    assert check(.75, 1.01)["alarms"] == ["KL_EXPLOSION"]
    assert check(.86, .10)["alarms"] == ["KL_EXPLOSION"]


@pytest.mark.parametrize("alarm,metrics", [
    ("SPAM_COLLAPSE", dict(entropy_dir=.20)),
    ("HOLD_COLLAPSE", dict(hold_hist=[100, 0, 0, 0])),
    ("TURTLE_COLLAPSE", dict(passive_rate=.51)),
])
def test_mx_behavior_guards_survive_both_kl_levels(alarm, metrics):
    rows = [dict(guard_rate=.12, kl=1.7, kl_dir=.70, **metrics) for _ in range(5)]
    high = check_rollout_alarms(rows, role=MX)
    assert high == dict(alarms=[alarm], warnings=["KL_HIGH"])
    history = [dict(update=u, alarms=high["alarms"]) for u in range(11, 26)]
    assert should_early_stop([], history, role=MX, mode="collapse_only")[0]
    rows[-1]["kl"] = 2.01
    critical = check_rollout_alarms(rows, role=MX)
    assert set(critical["alarms"]) == {alarm, "KL_EXPLOSION"}
    assert "KL_HIGH" not in critical["warnings"]


def test_mx_only_sustained_critical_alarms_stop_training():
    def record(u, kl):
        alarms = check_rollout_alarms([dict(kl=kl, kl_dir=.6)], role=MX)["alarms"]
        return dict(update=u, alarms=alarms)

    def stop(rows):
        return should_early_stop([], rows, role=MX, mode="collapse_only")

    assert stop([record(u, 1.8) for u in range(11, 26)]) == (False, None)
    critical = [record(u, 2.1) for u in range(10, 26)]
    assert stop(critical[:-1]) == (False, None)  # u24: before the minimum update
    assert stop(critical[-14:]) == (False, None)
    assert stop(critical) == (True, "sustained_rollout_collapse_15u:KL_EXPLOSION")
    critical[8] = record(18, 2.0)  # KL_HIGH breaks the streak
    assert stop(critical) == (False, None)
    critical[8]["alarms"] = ["SPAM_COLLAPSE"]  # different critical alarms can alternate
    assert stop(critical)[0]
