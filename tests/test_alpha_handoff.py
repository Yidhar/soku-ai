"""Targeted migration checks with fake trainers. Never contacts a bucket."""
import pytest

from test_v13_league import FakeRunner, L, _pop, _strength, no_l4


@pytest.mark.parametrize("name", ["mx_pressure", "lx_1"])
def test_reload_is_not_a_reset_and_does_not_ignore_an_operator_stop(tmp_path, no_l4, name):
    runner = FakeRunner(_strength)
    st, cfg, lr, c = _pop(tmp_path, runner)
    lr["main_utsuho"].step()
    c.step()
    actor = lr[name]
    actor.step()
    before = actor.out / "latest.pt"
    assert before.is_file()
    ctl = f"control/{name}.json"
    st.write_json(ctl, dict(generation=0, stop={"reload": "alpha-20261213-v1"}))
    assert actor.step() is False
    st.write_json("config.json", dict(cfg, alpha_curriculum=True))
    new = L.Learner(st, name, tmp_path / "work", runner)
    assert new.step() and new.s["block"] == 2 and new.out == before.parent
    cmd = runner.calls[-1][1]
    assert "--alpha-exploiter" in cmd and "--fresh" not in cmd
    assert cmd[cmd.index("--init-from")+1] == str(before)
    st.write_json(ctl, dict(generation=0, stop=True))
    assert new.step() is False


@pytest.mark.parametrize("name", ["mx_pressure", "lx_1"])
def test_old_freeze_after_successor_started_keeps_optimizer_checkpoint(tmp_path, no_l4, name):
    runner = FakeRunner(_strength)
    st, cfg, lr, c = _pop(tmp_path, runner, alpha_curriculum=True)
    lr["main_utsuho"].step()
    c.step()
    actor = lr[name]
    actor.s.update(generation=1, restarts=1, block=0)
    actor.save()
    ctl = f"control/{name}.json"
    st.write_json(ctl, dict(generation=1))
    actor.step()
    before = actor.out / "latest.pt"
    expected = before.read_bytes()
    st.write_json(ctl, dict(generation=2, expected=dict(generation=1, restarts=0)))
    assert actor.step() and actor.s["generation"] == 2
    assert before.read_bytes() == (actor.out / "latest.pt").read_bytes() == expected
    assert actor.step() and actor.s["block"] == 2
    assert "--fresh" not in runner.calls[-1][1]
