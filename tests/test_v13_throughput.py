"""PPO throughput changes (2026-12-12): the fused traced decision equals encode_actor + actor_step + act, the lean
critic column gives the same critic stems, wide worker ids, NaN-safe metrics rows."""
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import model_v13 as M
from soku_ai import ppo_v13 as P13
from soku_ai.live_v13 import LiveV13

ROWS = Path("D:/tmp/v13/ref_live_rows.pkl")         # real live frames + ext packets (net_youmu re-simulated)


def _net(seed=0):
    torch.manual_seed(seed)
    net = P13.PPOAdapterV13().eval()
    with torch.no_grad():                            # make the delay-8 columns and the skip matter
        net.gru.weight_ih.normal_(std=0.05)
    return net


def _frames():
    if not ROWS.is_file():
        pytest.skip("no live frames here")
    rows = [r for r in pickle.load(open(ROWS, "rb")) if r[0].match_state == 2]
    return rows[200:320]


def test_fused_act_equals_the_three_calls():
    net = _net()
    lv = LiveV13(None)
    lv.new_segment()
    h_f = h_e = None
    for f, e in _frames():
        lv.push(f, e)
        x = lv.features(1, 3, 2, ((1, 0, 0), (0, 1, 2)))
        fa = P13.pack(x, P13.gru_extra(f, 1, x["ext_ok"][0], 2, 3))
        h_f, ego, world, heads = P13.fused_act(net, fa, h_f, f.players[1].face)
        with torch.no_grad():
            h_e, feat = net.actor_step(net.encode_actor([torch.from_numpy(fa)]), h=h_e)
            ref = net.ar_heads(feat, torch.tensor([ego[2]]), torch.tensor([ego[0]]), torch.tensor([ego[1]]))
        assert torch.allclose(h_f, h_e, atol=1e-5)
        for a, b in zip(heads, ref):
            assert torch.allclose(a, b, atol=1e-4)
        if ego[2] != 0:
            assert ego[0] == 0 and ego[3] == 0
        assert ego[2] != M.INVALID_INTENT
        h_e = h_f                                    # same state for the next frame


def test_fused_act_samples_the_act_distribution():
    net = _net(1)
    f, e = _frames()[40]
    lv = LiveV13(None)
    lv.new_segment()
    lv.push(f, e)
    x = lv.features(1, 0, 0, ())
    fa = P13.pack(x, P13.gru_extra(f, 1, x["ext_ok"][0], 0))
    torch.manual_seed(3)
    n = 3000
    a = np.array([P13.fused_act(net, fa, None, 1)[1][2] for _ in range(n)])
    with torch.no_grad():
        _, feat = net.actor_step(net.encode_actor([torch.from_numpy(fa)]))
        b = np.array([net.act(feat, 1)[0][2] for _ in range(n)])
    pa, pb = np.bincount(a, minlength=9) / n, np.bincount(b, minlength=9) / n
    assert np.abs(pa - pb).max() < 0.04


def test_lean_critic_column_has_the_same_stems():
    net = _net()
    lv = LiveV13(None)
    lv.new_segment()
    for f, e in _frames()[:60]:
        lv.push(f, e)
        full = lv.features(1, 0, 1, ((1, 0, 0),))
        lean = lv.features(1, 0, 1, ((1, 0, 0),), stems_only=True)
        ex = P13.gru_extra(f, 1, full["ext_ok"][0], 1)
        a = net.encode_critic([torch.from_numpy(P13.pack(full, ex))])
        b = net.encode_critic([torch.from_numpy(P13.pack(lean, ex))])
        assert torch.equal(a, b)
        assert not lean["obj_e_mask"].any() and np.array_equal(lean["rel"], full["rel"])


def test_finite_metrics_rows_and_wide_worker_ids():
    import json
    from soku_ai import train_ppo
    from soku_ai.env import HeadlessBattleEnv
    row = dict(a=float("inf"), b=[1.0, float("nan")], c={"d": -float("inf"), "e": 2})
    assert json.dumps(train_ppo._finite(row), allow_nan=False) == '{"a": null, "b": [1.0, null], "c": {"d": null, "e": 2}}'
    env = HeadlessBattleEnv("vscom", worker=100)
    assert env.port == 17300
    with pytest.raises(ValueError):
        HeadlessBattleEnv("vscom", worker=128)


def test_out_dir_overrides_replace_arguments(tmp_path):
    import json
    from soku_ai import train_ppo
    a = train_ppo.parser().parse_args(["--out-dir", str(tmp_path), "--train-threads", "8", "--actor-group", "2"])
    assert train_ppo.apply_overrides(a) == {}
    (tmp_path / "overrides.json").write_text(json.dumps({"train_threads": 16, "actor-group": 1, "nonsense": 3}))
    assert train_ppo.apply_overrides(a) == {"train_threads": 16, "actor-group": 1}
    assert a.train_threads == 16 and a.actor_group == 1
    # a learner-level file (work/<name>/overrides.json) covers every generation; the run's own file wins
    b = train_ppo.parser().parse_args(["--out-dir", str(tmp_path / "g1r0")])
    (tmp_path / "g1r0").mkdir()
    (tmp_path / "g1r0" / "overrides.json").write_text(json.dumps({"kl_coef": 0.05}))
    assert train_ppo.apply_overrides(b) == {"train_threads": 16, "actor-group": 1, "kl_coef": 0.05}
    assert b.kl_coef == 0.05
    # a rolled-back league learner (state.json kl_scale 1.5): override KL values are scaled like the league's own
    (tmp_path / "state.json").write_text(json.dumps({"kl_scale": 1.5}))
    (tmp_path / "g1r0" / "overrides.json").write_text(json.dumps({"kl_coef": 0.05, "kl_final": 0.04}))
    c = train_ppo.parser().parse_args(["--out-dir", str(tmp_path / "g1r0")])
    train_ppo.apply_overrides(c)
    assert abs(c.kl_coef - 0.075) < 1e-12 and abs(c.kl_final - 0.06) < 1e-12 and c.train_threads == 16


def test_physical_core_split(monkeypatch, tmp_path):
    import os
    from soku_ai import train_ppo
    if not hasattr(os, "sched_getaffinity"):
        assert train_ppo.physical_core_split(4) is None             # Windows: no pinning
        return
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)))
    real = train_ppo.Path

    class FakePath(type(real())):
        pass
    sib = {c: f"{c % 4},{c % 4 + 4}" for c in range(8)}              # cpu c and c + 4 share a core
    monkeypatch.setattr(train_ppo, "Path", lambda p: type("P", (), {"read_text": lambda self: sib[int(str(p).split("cpu")[2].split("/")[0])]})())
    learner, actors = train_ppo.physical_core_split(1)
    assert learner == [0, 4] and actors == [1, 2, 3, 5, 6, 7]


def test_memory_guard_caps_workers(tmp_path):
    from soku_ai.train_ppo import memory_capped_workers
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal:       181403648 kB\nMemFree: 1 kB\n")          # 173 GiB (vm1)
    assert memory_capped_workers(64, 2.4, 8.0, meminfo=str(mi)) == (57, 181403648 / 2 ** 20)
    assert memory_capped_workers(48, 2.4, 8.0, meminfo=str(mi))[0] == 48
    assert memory_capped_workers(48, 2.4, 8.0, meminfo=str(tmp_path / "missing")) == (48, None)


def test_killed_game_at_close_is_a_game_failure():
    from soku_ai.rollout import _game_failure
    assert _game_failure(RuntimeError("unclean game exit: -9"))
    assert _game_failure(RuntimeError("game exited: 1"))
    e = OSError("x")
    e.add_note("worker=3 pid=1 exit=None")
    assert _game_failure(e)
    assert not _game_failure(RuntimeError("something else")) and not _game_failure(KeyboardInterrupt())
