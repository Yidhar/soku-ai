"""An MX freeze must survive a hard stop on either side of its restart signal."""
import pytest

from test_v13_league import L, _Killed, _pop, _queue_world, no_l4


@pytest.mark.parametrize("cut", ["after_persist", "after_control"])
def test_mx_freeze_recovery_advances_generation_once(tmp_path, monkeypatch, no_l4, cut):
    world, runner = _queue_world(tmp_path, monkeypatch)
    st, _, learners, coord = _pop(tmp_path, runner())
    world["store"] = st
    st.write_json("control/evalq.json", dict(enabled=True, local=False, chunk=4, seed_chunk=8, window=8))
    learners["main_utsuho"].step()
    learners["main_youmu"].step()
    coord.step()

    # The fake league's pressure exploiter wins its first freeze check.
    name = "mx_pressure"
    control = f"control/{name}.json"
    assert learners[name].step() is True
    milestone = learners[name].s["milestones"][-1]["path"]
    write = st.write_json

    def interrupt_signal(rel, obj, *args, **kwargs):
        if rel == control and obj.get("generation") == 1:
            if cut == "after_control":
                write(rel, obj, *args, **kwargs)
            raise _Killed()
        return write(rel, obj, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(st, "write_json", interrupt_signal)
        with pytest.raises(_Killed):
            coord.step()

    saved = st.read_json("coordinator.json")
    assert saved["generation"][name] == 1
    assert st.read_json(control, {}).get("generation", 0) == int(cut == "after_control")
    assert len(saved["frozen"]) == 1
    frozen = saved["frozen"][0]
    assert st.path(frozen).is_file()
    played = world["played"].copy()

    # Restart from disk with a fresh runner. A second restart must also be a no-op.
    for _ in range(2):
        restarted = L.Coordinator(st, tmp_path / "work", runner(), log=lambda s: None)
        restarted.reconcile()
        restarted.step()
        state = st.read_json("coordinator.json")
        assert state["generation"][name] == st.read_json(control)["generation"] == 1
        assert state["frozen"] == [frozen]
        assert [e["path"] for e in st.read_json("pool.json")["entries"]].count(frozen) == 1
        assert state["seen"][name].count(milestone) == 1
        assert not state.get("admitted") and not state.get("batches")
        assert world["played"] == played
