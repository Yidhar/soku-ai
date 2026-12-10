"""train_ppo --script-com: the COM share of training and the COM gauntlet of the validation are played by the
th123_ai scripts (soku_ai.script_ai). Scripted-game harness of test_opp_pred.py, no real game."""
from concurrent.futures import ThreadPoolExecutor
import json

import pytest
import torch

from soku_ai import evaluation, rollout, script_ai, train_ppo
from soku_ai.model import SokuActorCritic
from soku_ai.telemetry import compute_composite_score

from test_opp_pred import D, FV, MATCH, ScriptedGame, _rows, _save, _train

pytest.importorskip("lupa")
OPP = 15                                    # the opponent character of the scripted match (Sanae)
TIMING = {"sample_seconds", "hoist_seconds", "update_seconds", "worker_pids", "seconds", "fps", "run_fps"}


class Game(ScriptedGame):
    """The scripted game, remembering how it was configured and what it was sent."""

    log = []

    def __init__(self, mode, **kw):
        super().__init__(mode, **kw)
        self.kw = dict(kw, mode=mode)
        self.cmds = []
        Game.log.append(self)

    def step(self, cmd):
        self.cmds.append(cmd)
        return super().step(cmd)


class Stub:
    """Stands in for script_ai.script_com_predictor: records every call of the predictors it hands out."""

    def __init__(self, usable=True):
        self.usable = usable
        self.made = []                      # (character, seed) per predictor
        self.calls = []                     # (predictor number, frame, side, state passed in)

    def __call__(self, character, seed=None, **options):
        if not self.usable:
            return None, "ImportError: no lupa here"
        number = len(self.made)
        self.made.append((character, seed))

        def predict(frame, side, state):
            self.calls.append((number, frame, side, state))
            return (2, 1, 0, 0), ("state", number)      # crouch + A, one frame of raw input

        predict.errors = []
        return predict, None


@pytest.fixture
def harness(tmp_path, monkeypatch):
    Game.log = []
    monkeypatch.setattr(rollout, "HeadlessBattleEnv", Game)
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", Game)
    monkeypatch.setattr(train_ppo, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)
    plans = []
    real_collect = train_ppo.collect
    monkeypatch.setattr(train_ppo, "collect", lambda path, steps, plan: (plans.append(plan), real_collect(path, steps, plan))[1])
    torch.manual_seed(41)
    bc = _save(tmp_path / "bc.pt", SokuActorCritic(D, FV).eval())
    return tmp_path, bc, plans


def _args(bc, *, eval_every=0, com_fraction="1.0", workers="1"):
    # One worker and a COM share of 1: every training match is a COM match, and a single sampler thread makes
    # two runs comparable bit for bit.
    return [
        "--kl-anchor", str(bc), "--allow-failed-bc-gate", "--schedule", "league", "--com-fraction", com_fraction,
        "--p1-char", "5", "--opponents", str(OPP), "--workers", workers, "--rollout-steps", "96", "--chunk", "8",
        "--batch-chunks", "4", "--epochs", "1", "--train-threads", "1", "--eval-every", str(eval_every),
        "--eval-com-opponents", str(OPP), "--eval-matches", "1", "--probe-bundle", "none", "--no-auto-stop",
        "--reward-profile", "clean_v9", "--lr", "1e-3", "--prioritize-com", "--no-strict-best-gate",
    ]


def _run(out, bc, *extra, updates=1, **kw):
    torch.manual_seed(0)
    Game.log = []
    _train(out, bc, *_args(bc, **kw), *extra, updates=updates)
    return torch.load(out / "latest.pt", map_location="cpu", weights_only=True)


def _same_weights(a, b):
    sa, sb = a["model_state_dict"], b["model_state_dict"]
    return list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def _same_optimizer(a, b):
    oa, ob = a["optimizer"]["state"], b["optimizer"]["state"]
    return oa.keys() == ob.keys() and all(
        torch.equal(oa[k][f], ob[k][f]) for k in oa for f in ("exp_avg", "exp_avg_sq") if f in oa[k])


def _comparable(row):
    return {k: v for k, v in row.items() if k not in TIMING}


def _p1(kw):
    """What the environment was told about player 1 and the match itself."""
    return {k: v for k, v in kw.items() if not k.startswith("p2_") and k not in ("mode", "reward_factory")}


def test_flag_off_changes_nothing(harness):
    tmp, bc, plans = harness
    ck_a = _run(tmp / "a", bc, eval_every=1)
    games_a, plans_a = Game.log, list(plans)
    plans.clear()
    ck_b = _run(tmp / "b", bc, "--no-script-com", eval_every=1)
    assert _same_weights(ck_a, ck_b) and _same_optimizer(ck_a, ck_b)
    assert [_comparable(r) for r in _rows(tmp / "a")] == [_comparable(r) for r in _rows(tmp / "b")]
    for ck in (ck_a, ck_b):
        assert "script_com" not in ck["training"]["settings"]
        assert set(ck["training"]["com_pool"]) == {(3, OPP)}
    strip = lambda ps: [{k: v for k, v in p.items() if k != "pool"} for p in ps]   # the pool names the run folder
    assert strip(plans_a) == strip(plans) and all("script_com" not in p for p in plans)
    assert {g.kw["mode"] for g in games_a} == {"vscom"} and {g.kw["mode"] for g in Game.log} == {"vscom"}
    row = _rows(tmp / "a")[0]
    assert not any("script" in k for k in row) and not any("script" in e for e in row["episodes"])
    assert all(o.startswith("COM:3:") for w in row["worker_opponents"] for o in w)
    for d in ("a", "b"):
        val = json.loads(next((tmp / d).glob("validation_*.json")).read_text(encoding="utf8"))
        assert "com_script" not in val and "script_com" not in val and val["com_lunatic"]["total"] == 1
        assert "score_com" not in val["best_gate"]


def test_com_matches_go_through_the_script_predictor(harness, monkeypatch):
    tmp, bc, plans = harness
    ck_com = _run(tmp / "com", bc)
    com_games = Game.log
    plans.clear()
    stub = Stub()
    monkeypatch.setattr(script_ai, "script_com_predictor", stub)
    ck = _run(tmp / "script", bc, "--script-com")
    games = Game.log

    # The plan carries the flag, and the PFSP weights of the scripted opponents.
    assert all(p["script_com"] is True and not p["dual"] and p["com_weights"] == [1.0] for p in plans)
    # Player 2 is driven from outside on the true frame; player 1 and the match are set up as for the COM.
    assert len(games) == len(com_games) >= 2 and len(stub.made) == len(games)
    for g, c in zip(games, com_games):
        assert g.kw["mode"] == "selfplay" and c.kw["mode"] == "vscom"
        assert (g.kw["p2_delay"], g.kw["p2_delay_min"], g.kw["p2_input_delay"]) == (0, 0, 0)
        assert g.kw["p2_hold_durations"] == (1,) and g.kw["p2_interruptible"] is False and g.kw["p2_v8_macro"] is True
        assert g.kw["p2_deck"] == script_ai.SCRIPT_DECKS[OPP]
        assert _p1(g.kw) == _p1(c.kw)
    assert [character for character, _ in stub.made] == [OPP] * len(games)
    assert len({seed for _, seed in stub.made}) == len(games)          # every match its own script seed
    # One call per game step, with the true frame of that step, for side 1, and its own state handed back.
    steps = [(i, n) for i, g in enumerate(games) for n in range(len(g.cmds))]
    assert len(stub.calls) == len(steps) == 96
    for (number, frame, side, state), (i, n) in zip(stub.calls, steps):
        assert number == i and frame is MATCH[n] and side == 1
        assert state == (None if n == 0 else ("state", i))            # kept across rounds, new per match
    assert all(type(cmd) is tuple and len(cmd) == 2 and cmd[1] == (2, 1, 0, 0) for g in games for cmd in g.cmds)
    assert all(type(cmd) is tuple and len(cmd) == 4 for g in com_games for cmd in g.cmds)

    # What the learner stored and learned is what the COM run gave it (the scripted game ignores inputs).
    assert _same_weights(ck, ck_com) and _same_optimizer(ck, ck_com)
    row, com_row = _rows(tmp / "script")[0], _rows(tmp / "com")[0]
    skip = TIMING | {"episodes", "worker_opponents", "script_com_matches", "script_com_fallbacks", "script_com_errors"}
    assert {k: v for k, v in row.items() if k not in skip} == {k: v for k, v in com_row.items() if k not in skip}
    assert (row["script_com_matches"], row["script_com_fallbacks"], row["script_com_errors"]) == (len(games), 0, 0)
    assert row["worker_opponents"] == [[f"SCRIPT:{OPP}"]]
    assert [dict(e, script=None) for e in row["episodes"]] == [dict(e, script=None) for e in com_row["episodes"]]
    assert all(e["script"] is True and e["mode"] == "vscom" for e in row["episodes"]) and row["episodes"]
    # Saved with the run, and booked in its own PFSP record.
    assert ck["training"]["settings"]["script_com"] is True
    assert set(ck["training"]["com_pool"]) == {(train_ppo.SCRIPT_COM_KEY, OPP)}
    assert set(ck_com["training"]["com_pool"]) == {(3, OPP)}
    assert ck["training"]["com_pool"][(train_ppo.SCRIPT_COM_KEY, OPP)] == ck_com["training"]["com_pool"][(3, OPP)]


def test_real_script_plays_the_com_matches(harness):
    tmp, bc, _ = harness
    ck_com = _run(tmp / "com", bc)
    script_ai._PROBED.clear()
    ck = _run(tmp / "script", bc, "--script-com")
    row = _rows(tmp / "script")[0]
    assert row["script_com_matches"] == len(Game.log) >= 2
    assert (row["script_com_fallbacks"], row["script_com_errors"]) == (0, 0)
    replies = [cmd[1] for g in Game.log for cmd in g.cmds]
    assert len(replies) == 96 and all(len(r) == 4 and 0 <= r[0] < 9 and 0 <= r[1] < 64 and r[2:] == (0, 0) for r in replies)
    assert len(set(replies)) > 1                                       # the Sanae script does press keys
    assert _same_weights(ck, ck_com)


def test_fallback_to_the_built_in_com_is_counted(harness, monkeypatch):
    tmp, bc, plans = harness
    ck_com = _run(tmp / "com", bc)
    monkeypatch.setattr(script_ai, "script_com_predictor", Stub(usable=False))
    ck = _run(tmp / "fallback", bc, "--script-com", eval_every=1)
    assert {g.kw["mode"] for g in Game.log} == {"vscom"}
    assert all("p2_deck" not in g.kw and type(cmd) is tuple and len(cmd) == 4 for g in Game.log for cmd in g.cmds)
    row = _rows(tmp / "fallback")[0]
    training_matches = sum(len(g.cmds) > 0 for g in Game.log) - 1      # the last game is the validation match
    assert (row["script_com_matches"], row["script_com_errors"]) == (0, 0)
    assert row["script_com_fallbacks"] == training_matches >= 2
    assert not any("script" in e for e in row["episodes"]) and row["worker_opponents"] == [[f"COM:3:{OPP}"]]
    assert set(ck["training"]["com_pool"]) == {(3, OPP)} and _same_weights(ck, ck_com)
    val = json.loads(next((tmp / "fallback").glob("validation_*.json")).read_text(encoding="utf8"))
    assert val["com_script"] is None and val["com_lunatic"]["total"] == 1
    assert val["script_com"] == dict(matches=0, fallbacks=1, errors=0)
    assert "no lupa" in val["com_lunatic"]["matches"][0]["script_fallback"]
    assert "score_com" not in val["best_gate"] and row["validation_com_win_rate"] == 1.0


def test_validation_reports_the_scripted_gauntlet_under_its_own_key(harness, monkeypatch):
    tmp, bc, _ = harness
    stub = Stub()
    monkeypatch.setattr(script_ai, "script_com_predictor", stub)
    _run(tmp / "on", bc, "--script-com", eval_every=1)
    val = json.loads(next((tmp / "on").glob("validation_*.json")).read_text(encoding="utf8"))
    assert val["com_lunatic"] is None and val["script_com"] == dict(matches=1, fallbacks=0, errors=0)
    rep = val["com_script"]
    assert rep["total"] == 1 and rep["bo3_wins"] == 1 and rep["matches"][0]["kind"] == "com_script"
    assert rep["matches"][0]["opponent"] == OPP and rep["matches"][0]["script_errors"] == 0
    assert val["combined"]["total"] == 1 and val["total"] == 1
    # The score of the gate: the scripted gauntlet takes the place of the Lunatic COM in the composite.
    gate = val["best_gate"]
    assert gate["score_com"] == "com_script" and gate["score"] == compute_composite_score(None, rep)
    row = _rows(tmp / "on")[0]
    assert row["validation_com_win_rate"] == 1.0 and row["validation_score"] == gate["score"]
    game = Game.log[-1]                                                # the validation match
    assert game.kw["mode"] == "selfplay" and game.kw["p2_hold_durations"] == (1,) and game.kw["p2_delay"] == 0
    assert game.kw["p2_interruptible"] is False and game.kw["p2_deck"] == script_ai.SCRIPT_DECKS[OPP]
    assert all(cmd[1] == (2, 1, 0, 0) for cmd in game.cmds)
    number = len(stub.made) - 1
    calls = [c for c in stub.calls if c[0] == number]
    assert [c[1] for c in calls] == MATCH[:len(game.cmds)] and {c[2] for c in calls} == {1}

    # evaluate_suite itself, mixed with a model opponent: three groups, one combined report.
    res = evaluation.evaluate_suite(
        tmp / "on" / "latest.pt", neural_pool=[str(bc)], com_opponents=(OPP,), workers=1, p1_char=5,
        allow_bc_eval=True, script_com=True)
    assert res["neural"]["total"] == 1 and res["com_script"]["total"] == 1 and res["com_lunatic"] is None
    assert res["combined"]["total"] == 2 and [m["kind"] for m in res["matches"]] == ["neural", "com_script"]
    plain = evaluation.evaluate_suite(tmp / "on" / "latest.pt", com_opponents=(OPP,), workers=1, p1_char=5)
    assert "com_script" not in plain and "script_com" not in plain and plain["com_lunatic"]["total"] == 1


def test_resume_inherits_the_flag_and_refuses_to_switch_the_validation_task(harness, monkeypatch):
    tmp, bc, plans = harness
    monkeypatch.setattr(script_ai, "script_com_predictor", Stub())
    ck = _run(tmp / "on", bc, "--script-com", eval_every=1)
    assert ck["training"]["best"] is not None
    plans.clear()
    torch.manual_seed(0)
    _train(tmp / "on", tmp / "on" / "latest.pt")                       # no flag: inherited from the run
    ck2 = torch.load(tmp / "on" / "latest.pt", map_location="cpu", weights_only=True)
    assert ck2["training"]["settings"]["script_com"] is True and ck2["training"]["updates"] == 2
    assert plans and all(p["script_com"] is True for p in plans)
    assert _rows(tmp / "on")[1]["script_com_matches"] >= 1
    with pytest.raises(ValueError, match="changed validation task"):
        _train(tmp / "on", tmp / "on" / "latest.pt", "--no-script-com")

    _run(tmp / "off", bc, eval_every=1)
    with pytest.raises(ValueError, match="changed validation task"):
        _train(tmp / "off", tmp / "off" / "latest.pt", "--script-com")
    # Before any validation there is nothing to compare: the flag can still be switched on.
    _run(tmp / "early", bc)
    plans.clear()
    _train(tmp / "early", tmp / "early" / "latest.pt", "--script-com")
    assert plans and all(p["script_com"] is True for p in plans)


def test_script_com_predictor_probe(monkeypatch, tmp_path):
    script_ai._PROBED.clear()
    predict, reason = script_ai.script_com_predictor(5, seed=3)
    assert reason is None and predict.is_script and predict.errors == []
    action, state = predict(MATCH[0], 1, None)
    assert len(action) == 4 and state.script.name == "05_youmu_main.ai"
    # A missing data file is a reason to fall back, not an error; the answer is remembered per character.
    script_ai._PROBED.clear()
    monkeypatch.setattr(script_ai, "FRAME_TABLE_PATH", tmp_path / "missing.npz")
    assert script_ai.script_com_predictor(5) == (None, "FileNotFoundError: missing.npz is missing")
    monkeypatch.undo()
    assert script_ai.script_com_predictor(5)[0] is None                # remembered
    script_ai._PROBED.clear()
    assert script_ai.script_com_predictor(5)[0] is not None
