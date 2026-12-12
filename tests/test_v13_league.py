"""v13 league machinery without a game: PFSP mixing and per-(opponent, character) books, the all-character
learner's own-character draw, the BC anchor's share, collapse-only early stop, the v13 training-pool rule,
the per-frame own-input delay (InputDelay.set_frames, env.input_delay_now) and the league scheduler's state
machine / Bradley-Terry Elo (scripts/run_v13_league.py)."""
import random
from collections import Counter
from pathlib import Path

import pytest
import torch

from soku_ai import rollout, telemetry, train_ppo
from soku_ai.env import InputDelay
from soku_ai.ppo_v13 import current_input_delay
from soku_ai.rollout import p1_char_weights, pfsp_weights


def test_pfsp_hard_frac_one_is_the_old_weighting_and_mixing_is_normalised():
    rec = [(0, 0), (9, 10), (1, 10), (5, 10)]
    old = [.05 + (1 - (w + 1) / (n + 2)) ** 2 for w, n in rec]
    old = [v / sum(old) for v in old]
    assert pfsp_weights(rec) == pytest.approx(old)
    assert pfsp_weights(rec, hard_frac=1.) == pytest.approx(old)
    mix = pfsp_weights(rec, hard_frac=.7)
    assert sum(mix) == pytest.approx(1.)
    even = [.05 + p * (1 - p) for p in ((w + 1) / (n + 2) for w, n in rec)]
    even = [v / sum(even) for v in even]
    assert mix == pytest.approx([.7 * h + .3 * e for h, e in zip(old, even)])
    # the even part prefers the 50 % opponent over the one the learner always beats
    assert mix[3] > mix[1]


def test_p1_char_weights_favour_losing_characters_with_a_floor():
    w = p1_char_weights([0, 5, 18], {"0": [10, 10], "5": [0, 10], 18: [5, 10]})
    assert sum(w) == pytest.approx(1.)
    assert w[1] > w[2] > w[0]
    assert w[0] / w[1] > .25 / 1.25 * .9         # floor 0.25 against at most 1.25


class _Spec:
    """A Sampler whose opponents are fake checkpoints: just what _sample_match_spec reads."""

    def __init__(self, chars, seed=0):
        self.rng = random.Random(seed)
        self.chars = chars           # path -> fixed character or None

    def load(self, path):
        c = self.chars[path]
        if isinstance(c, list):                                   # an opponent trained on a character subset
            return None, None, {"config": dict(character=None, characters=c, delay=14, feature_version=4)}
        return None, None, {"config": dict(character=c, delay=14, feature_version=4)}


def _sample(chars, plan, n, seed=0):
    spec = _Spec(chars, seed)
    s = object.__new__(rollout.Sampler)
    s.rng = spec.rng
    s._load_opponent_cached = spec.load
    return [rollout.Sampler._sample_match_spec(s, plan, None) for _ in range(n)]


def _plan(**kw):
    return {**dict(dual=True, p1_char=0, opponents=[0, 1, 2, 3], difficulty=3), **kw}


def test_all_character_learner_draws_its_own_character_per_match():
    out = _sample({"a": None}, _plan(pool={"a": [0, 0]}, p1_chars=[3, 7, 11]), 300)
    got = Counter(s["p1_char"] for s in out)
    assert set(got) == {3, 7, 11} and min(got.values()) > 60
    assert all(s["env_kwargs"]["p1_char"] == s["p1_char"] for s in out)
    weighted = _sample({"a": None}, _plan(pool={"a": [0, 0]}, p1_chars=[3, 7], p1_char_weights=[.9, .1]), 400)
    assert Counter(s["p1_char"] for s in weighted)[3] > 300
    # a single-character plan stays exactly as before
    assert {s["p1_char"] for s in _sample({"a": None}, _plan(pool={"a": [0, 0]}, p1_char=5), 20)} == {5}


def test_pfsp_per_opponent_character_and_fixed_characters():
    pool_chars = {"a": {"0": [50, 50], "1": [50, 50], "2": [50, 50], "3": [0, 50]}}
    out = _sample({"a": None, "b": 2}, _plan(pool={"a": [0, 0]}, pool_chars=pool_chars), 400)
    got = Counter(s["env_kwargs"]["p2_char"] for s in out)
    assert got[3] > 250                       # the character the learner loses to comes up most
    # without per-character books the character is uniform, and a fixed-character opponent plays its own
    out = _sample({"a": None}, _plan(pool={"a": [0, 0]}), 400)
    assert min(Counter(s["env_kwargs"]["p2_char"] for s in out).values()) > 60
    out = _sample({"b": 2}, _plan(pool={"b": [0, 0]}, pool_chars=pool_chars), 30)
    assert {s["env_kwargs"]["p2_char"] for s in out} == {2}


def test_bc_anchor_keeps_its_share_whatever_pfsp_says():
    pool = {"anchor": [1000, 1000], "snap": [0, 1000]}         # PFSP alone almost never picks the anchor
    base = _sample({"anchor": None, "snap": None}, _plan(pool=pool), 1000, seed=1)
    with_frac = _sample({"anchor": None, "snap": None},
                        _plan(pool=pool, anchor_path="anchor", bc_anchor_frac=.15), 2000, seed=1)
    share0 = sum(s["opp_path"] == "anchor" for s in base) / 1000
    share = sum(s["opp_path"] == "anchor" for s in with_frac) / 2000
    assert share0 < .05 and .12 < share < .2


def test_record_episodes_per_character_only_when_asked():
    state = dict(pool={"a": [0, 0]})
    eps = [dict(complete=True, mode="selfplay", opponent="a", opponent_char=3, p1_char=5, win=1),
           dict(complete=True, mode="selfplay", opponent="a", opponent_char=3, p1_char=6, win=0),
           dict(complete=False, mode="selfplay", opponent="a", opponent_char=4, p1_char=6, win=0)]
    train_ppo.record_episodes(state, eps, False)
    assert state == dict(pool={"a": [1, 2]})                  # an older run's state is exactly as before
    state = dict(pool={"a": [0, 0]})
    train_ppo.record_episodes(state, eps, False, per_char=True)
    assert state["pool"] == {"a": [1, 2]}
    assert state["pool_chars"] == {"a": {"3": [1, 2]}}
    assert state["p1_char_pool"] == {"5": [1, 1], "6": [0, 1]}


def test_collapse_only_keeps_rule_1_and_drops_stagnation_and_overcook():
    collapse = [dict(update=10, alarms=["GUARD_COLLAPSE"]), dict(update=20, alarms=["GUARD_COLLAPSE"])]
    assert telemetry.should_early_stop(collapse, [], mode="collapse_only")[0]
    roll = [dict(update=30 + i, alarms=["SPAM_COLLAPSE"]) for i in range(15)]
    assert telemetry.should_early_stop([], roll, mode="collapse_only")[0]
    stagnant = [dict(update=90, com_win_rate=.1, alarms=[])]
    assert telemetry.should_early_stop(stagnant, [], mode="full")[0]
    assert not telemetry.should_early_stop(stagnant, [], mode="collapse_only")[0]
    over = [dict(update=u, score=.1, passed=False, alarms=[]) for u in (10, 20, 30)]
    assert telemetry.should_early_stop(over, [], has_best=True, best_score=.9)[0]
    assert not telemetry.should_early_stop(over, [], has_best=True, best_score=.9, mode="collapse_only")[0]
    with pytest.raises(ValueError):
        telemetry.should_early_stop([], [], mode="bogus")


def _ck(path, fv, ppo):
    ck = {"config": dict(feature_version=fv, delay=4, delay_min=2)}
    if ppo:
        ck["training"] = {}
    torch.save(ck, path)
    return str(path)


def test_v13_training_pool_is_anchor_snapshots_and_exploiters_only(tmp_path):
    anchor = _ck(tmp_path / "anchor.pt", 13, False)
    snap = _ck(tmp_path / "snap.pt", 13, True)
    train_ppo.check_v13_training_pool(anchor, [anchor, snap])
    old = _ck(tmp_path / "p10f.pt", 10, True)
    with pytest.raises(ValueError, match="evaluation-only"):
        train_ppo.check_v13_training_pool(anchor, [anchor, old])
    other_bc = _ck(tmp_path / "final_calibrated.pt", 13, False)
    with pytest.raises(ValueError, match="other than the KL anchor"):
        train_ppo.check_v13_training_pool(anchor, [anchor, other_bc])


def test_input_delay_change_semantics():
    q = InputDelay(2)
    assert q.frames == 2 and q.push("a") == (0, 0, 0) and q.push("b") == (0, 0, 0) and q.push("c") == "a"
    q.set_frames(3)                                            # grow: the last executed key runs again
    assert q.frames == 3 and [q.push(k) for k in "def"] == ["a", "b", "c"]
    q.set_frames(1)                                            # shrink: the oldest pending keys are dropped
    assert q.frames == 1 and q.push("g") == "f"
    n = InputDelay(1, grow="neutral", shrink="drop_newest")
    n.push("a")
    n.set_frames(3)
    assert [n.push(k) for k in "bcd"] == [(0, 0, 0), (0, 0, 0), "a"]
    n.set_frames(1)
    assert list(n.q) == ["b"]
    with pytest.raises(ValueError):
        InputDelay(1, grow="sometimes")
    with pytest.raises(ValueError):
        q.set_frames(11)


def test_v13_players_read_the_current_input_delay_every_frame():
    from soku_ai.env import HeadlessBattleEnv
    env = object.__new__(HeadlessBattleEnv)
    env.input_delay = (2, 0)
    assert env.input_delay_now(0) == 2                        # before the first round: the configured value
    env.pending = [InputDelay(2), InputDelay(0)]
    env.pending[0].set_frames(1)
    assert env.input_delay_now(0) == 1 and current_input_delay(env, 0, 3) == 1
    assert current_input_delay(object(), 0, 3) == 3           # test doubles without the notion: the net's K


# ------------------------------------------------------------------------------- the league scheduler (no game)
import importlib.util
import json
import math as _math

_spec = importlib.util.spec_from_file_location("run_v13_league", Path(__file__).resolve().parents[1] / "scripts/run_v13_league.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def test_bradley_terry_anchor_and_scale():
    games = [("m", "anchor", 1.0)] * 75 + [("m", "anchor", 0.0)] * 25
    elo = L.bradley_terry(games, "anchor", prior=0.0)
    assert elo["anchor"] == 1500.0
    assert elo["m"] == pytest.approx(1500 + 400 * _math.log10(3), abs=1.0)
    # transitive: b beats m like m beats anchor
    games += [("b", "m", 1.0)] * 75 + [("b", "m", 0.0)] * 25
    elo = L.bradley_terry(games, "anchor", prior=0.0)
    assert elo["b"] - elo["m"] == pytest.approx(elo["m"] - 1500, abs=2.0)
    assert L.bradley_terry([("x", "anchor", 1.0)] * 5, "anchor")["x"] < 4000      # the prior keeps it finite


def test_subset_opponents_play_their_characters_and_mirrors_are_thinned():
    out = _sample({"g": [3, 4]}, _plan(pool={"g": [0, 0]}), 200)
    assert {s["env_kwargs"]["p2_char"] for s in out} == {3}             # opponents of the plan: 0..3
    out = _sample({"g": [7, 8]}, _plan(pool={"g": [0, 0]}), 50)
    assert {s["env_kwargs"]["p2_char"] for s in out} <= {7, 8}           # none in common: its own characters
    pool = {"self": [0, 0], "other": [0, 0]}
    chars = {"self": 0, "other": None}                                   # the learner (char 0)'s own lineage
    base = _sample(chars, _plan(pool=pool), 2000, seed=4)
    thin = _sample(chars, _plan(pool=pool, mirror_keep=0.25), 2000, seed=4)
    mirror = lambda ss: sum(x["opp_path"] == "self" for x in ss) / len(ss)
    assert 0.4 < mirror(base) < 0.6 and mirror(thin) < 0.25


# ------------------------------------------------------------------------- the population league (no game)
class FakeRunner:
    """train_ppo writes latest.pt with the update count (exit codes scripted per learner); games are won with a
    logistic chance from scripted strengths: strength(learner, generation, block) of the checkpoint's name."""

    def __init__(self, strength, fail=None):
        self.strength, self.fail = strength, dict(fail or {})
        self.calls = []

    def _who(self, path):
        import re
        name = Path(str(path)).name
        m = re.match(r"^(.*?)_?g(\d+)r\d+_b(\d+)\.pt$", name)
        if m:
            learner = m.group(1) or Path(str(path)).parent.name
            return learner, int(m.group(2)), int(m.group(3))
        return "anchor", 0, 0

    def s(self, path):
        who = self._who(path)
        return 0.0 if who[0] == "anchor" else self.strength(*who)

    def train(self, args, log):
        args = [str(x) for x in args]
        out = Path(args[args.index("--out-dir") + 1])
        name = out.parent.name
        self.calls.append((name, args))
        seq = self.fail.get(name)
        if seq:
            rc = seq.pop(0)
            if rc:
                return rc
        n = int(args[args.index("--updates") + 1])
        out.mkdir(parents=True, exist_ok=True)
        latest = out / "latest.pt"
        done = torch.load(latest, weights_only=True)["training"]["updates"] if latest.exists() else 0
        torch.save({"training": {"updates": done + n}, "config": {}, "model_state_dict": {}}, latest)
        return 0

    def games(self, ckpt, jobs, *, script_com=False, difficulty=3):
        rows, seen = [], Counter()
        s1 = self.s(ckpt)
        tag = lambda j: (j[4] or {}).get("tag") if len(j) > 4 else None
        for j in jobs:
            rival = j[3]
            s2 = self.s(rival) if rival else -1.0
            p = 1 / (1 + _math.exp(s2 - s1))
            key = (rival, tag(j))              # wins spread per rival and tag (L1 + L2 share one batch since 12-12)
            seen[key] += 1
            i = seen[key]                      # wins spread evenly over the sequence (sequential tests read it in order)
            win = _math.floor(i * p + .5) > _math.floor((i - 1) * p + .5)
            rows.append(dict(index=j[0], target=str(rival) if rival else None, score=(2, 0) if win else (0, 2),
                             p1_char=j[4].get("p1_char"), avg_hp_diff=1000.0 if win else -1000.0))
        return rows

    def diag(self, ckpt):
        return None


def _pop(tmp_path, runner, vms=6, **over):
    anchor = tmp_path / "v3.pt"
    torch.save({"config": {}}, anchor)
    a = L.parser().parse_args(["init", "--store", str(tmp_path / "store"), "--anchor", str(anchor), "--vms", str(vms),
                               "--block-updates", "2", "--exploiter-games", "40", "--l1-games", "24",
                               "--l2-script-games", "4", "--l2-com-games", "2"])
    cfg = L.init_config(a)
    cfg.update(over)
    st = L.Store(tmp_path / "store")
    st.put_file(anchor, cfg["anchor_rel"])
    st.write_json("config.json", cfg)
    learners = {l["name"]: L.Learner(st, l["name"], tmp_path / "work", runner, log=lambda s: None)
                for l in cfg["learners"]}
    coord = L.Coordinator(st, tmp_path / "work", runner, log=lambda s: None)
    return st, cfg, learners, coord


@pytest.fixture
def no_l4(monkeypatch):
    monkeypatch.setattr(L, "l4_findings", lambda rows: [])


def _strength(learner, gen, block):
    return {"main_utsuho": .6 * block, "main_youmu": .5 * block, "main_universal": .4 * block,
            "mx_pressure": 3.0 + block if gen == 0 else -1.0, "lx_1": 2.0 * block}.get(learner, -2.0)


def test_population_league_end_to_end(tmp_path, no_l4):
    runner = FakeRunner(_strength)
    st, cfg, learners, coord = _pop(tmp_path, runner)
    for tick in range(4):
        for name, lr in learners.items():
            lr.step()
        coord.step()
    pool = st.read_json("pool.json")
    kinds = Counter(e["kind"] for e in pool["entries"])
    assert kinds["anchor"] == 1 and kinds["main"] == 12 and kinds["frozen_exploiter"] >= 2
    owners = {e["owner"] for e in pool["entries"] if e["kind"] == "frozen_exploiter"}
    assert "mx_pressure" in owners and "lx_1" in owners and "mx_zoning" not in owners
    # the frozen main exploiter restarts from the anchor (new generation), the league exploiter does not
    assert st.read_json("control/mx_pressure.json")["generation"] >= 1
    assert learners["mx_pressure"].s["generation"] >= 1 and learners["lx_1"].s["generation"] == 0
    tg = st.read_json("targets.json")["main_exploiter_targets"]
    assert len(tg) == 2 and "main_utsuho" in tg[0] and "main_youmu" in tg[1]
    # per-character best: specialists for 18 / 5, the universal Main for the others
    assert st.read_json("best/18.json")["owner"] == "main_utsuho" and st.read_json("best/5.json")["owner"] == "main_youmu"
    assert st.read_json("best/0.json")["owner"] == "main_universal"
    # learner command lines
    calls = {}
    for name, args in runner.calls:
        calls.setdefault(name, []).append(args)
    u1 = calls["main_utsuho"][0]
    assert u1[u1.index("--p1-char") + 1] == "18" and u1[u1.index("--mirror-keep") + 1] == "0.25"
    assert u1[u1.index("--batch-chunks") + 1] == "16" and u1[u1.index("--com-fraction") + 1] == "0"
    later = calls["main_utsuho"][-1]
    assert "--opponent-pool" in later and any("main_youmu" in x for x in later)
    mx = calls["mx_hybrid"][0]
    assert mx[mx.index("--schedule") + 1] == "exploiter" and mx[mx.index("--p1-chars") + 1] == "0,1,2,8,13"
    t = mx.index("--target")
    assert "main_utsuho" in mx[t + 1] and "main_youmu" in mx[t + 2]
    # two learners of one VM take disjoint worker ranges and half the learner threads
    wb = {n: int(c[0][c[0].index("--worker-base") + 1]) for n, c in calls.items() if n in ("mx_pressure", "mx_zoning")}
    assert sorted(wb.values()) == [0, 40]
    assert calls["mx_zoning"][0][calls["mx_zoning"][0].index("--train-threads") + 1] == "4"
    ev = st.read_json("eval/events.json")
    assert any(e["event"] == "exploiter_frozen" for e in ev) and any(e["event"] == "main_milestone" for e in ev)
    # a coordinator / learner restarted from the store carries on without re-evaluating anything
    coord2 = L.Coordinator(st, tmp_path / "work", runner, log=lambda s: None)
    assert coord2.step() == []
    lr2 = L.Learner(st, "main_youmu", tmp_path / "work", runner, log=lambda s: None)
    assert lr2.s["block"] == learners["main_youmu"].s["block"]


def test_main_rolls_back_once_then_stops(tmp_path, no_l4):
    runner = FakeRunner(_strength, fail={"main_youmu": [0, 2, 2]})
    st, cfg, learners, coord = _pop(tmp_path, runner)
    lr = learners["main_youmu"]
    assert lr.step() is True and lr.s["block"] == 1
    assert lr.step() is True and lr.s["lr_scale"] == .5 and lr.s["kl_scale"] == 1.5 and lr.s["status"] == "rolled_back"
    assert lr.step() is False and "ALARM" in lr.s["status"]
    assert st.read_json("published/main_youmu.json")["status"].startswith("ALARM")


def test_exploiters_wait_for_a_target_and_collapsed_exploiters_restart(tmp_path, no_l4):
    runner = FakeRunner(_strength, fail={"mx_zoning": [2]})
    st, cfg, learners, coord = _pop(tmp_path, runner)
    assert learners["mx_zoning"].step() == "wait"                     # no Main snapshot yet
    learners["main_utsuho"].step(); learners["main_youmu"].step(); coord.step()
    assert learners["mx_zoning"].step() is True
    assert learners["mx_zoning"].s["restarts"] == 1 and learners["mx_zoning"].s["generation"] == 0
    ov = json.loads((tmp_path / "work" / "mx_zoning" / "overrides.json").read_text())
    assert ov == {"kl_coef": 0.05, "kl_final": 0.03, "bc_anchor_frac": 0.15, "gamma": 0.997}
    assert learners["mx_zoning"].s["hardened"]


def test_placements_place_every_learner_once():
    names = sorted(l["name"] for l in L.default_learners())
    for n, pl in L.PLACEMENTS.items():
        assert sorted(x for ls in pl.values() for x in ls) == names
    groups = [c for g in L.GROUPS.values() for c in g["chars"]]
    assert sorted(groups) == list(range(20))
    assert sorted(L.UNIVERSAL_CHARS + [5, 18]) == list(range(20))


def test_init_refuses_training_flags_it_owns(tmp_path):
    a = L.parser().parse_args(["init", "--store", str(tmp_path), "--anchor", "x.pt", "--", "--com-fraction", "0.1"])
    with pytest.raises(SystemExit):
        L.init_config(a)


def test_bucket_sync_pushes_only_what_this_vm_writes(tmp_path, monkeypatch):
    import subprocess as sp
    cfg = dict(placement=L.PLACEMENTS[6], coordinator_host="vm1")
    store = tmp_path / "s"
    (store / "snapshots" / "mx_pressure").mkdir(parents=True)
    (store / "published").mkdir()
    (store / "published" / "mx_pressure.json").write_text("{}")
    calls = []
    monkeypatch.setattr(sp, "call", lambda args, **kw: calls.append(args) or 0)
    L.sync_once(store, "gs://b/lg", cfg, "vm4")
    pushes = [c for c in calls if str(c[-1]).startswith("gs://")]
    pulls = [c for c in calls if str(c[-2]).startswith("gs://")]
    assert any("snapshots/mx_pressure" in c[-1] for c in pushes) and any("published/mx_pressure.json" in c[-1] for c in pushes)
    assert not any("pool.json" in c[-1] for c in pushes)                 # the coordinator's file: pulled, never pushed
    assert any(c[-2].endswith("/pool.json") for c in pulls)
    pub = [c for c in pulls if c[-2].endswith("/published")][0]
    assert any("mx_pressure" in x for x in pub if x.startswith("--exclude"))   # its own published file is not pulled back
    text = L.plan_text(dict(placement=L.PLACEMENTS[4], coordinator_host="vm1"), "/d", "gs://b")
    assert text.count(" sync ") == 4 and text.count(" coordinator ") == 1


SMOKE_CK = Path("D:/thsoku/soku-ai/data/v13/tp_smoke/fused/latest.pt")


@pytest.mark.skipif(not SMOKE_CK.is_file(), reason="no v13 PPO checkpoint here")
def test_slim_milestones_load_everywhere(tmp_path):
    from soku_ai.model import checkpoint_feature_version
    from soku_ai.policy import InferenceSpec, checkpoint_character, load_policy, opponent_temperature
    from soku_ai.ppo_v13 import adapter_from_checkpoint
    from soku_ai.train_ppo import check_v13_training_pool
    slim = L.write_slim(SMOKE_CK, tmp_path / "slim.pt")
    full = torch.load(SMOKE_CK, map_location="cpu", weights_only=False)
    ck = torch.load(slim, map_location="cpu", weights_only=True)
    assert set(ck) == {"config", "model_state_dict", "training"} and "optimizer" not in ck["training"]
    assert slim.stat().st_size < 0.6 * SMOKE_CK.stat().st_size
    assert checkpoint_feature_version(ck) == 13 and checkpoint_character(ck, None) is None
    assert ck["config"].get("characters") == full["config"].get("characters")
    assert opponent_temperature(ck) == 1.0 and InferenceSpec.from_checkpoint(ck).temperature == 1.0
    net, w, ck2 = load_policy(str(slim))
    ref, _, _ = load_policy(str(SMOKE_CK))
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), ref.state_dict().values()))
    adapter_from_checkpoint(ck)
    anchor = "D:/thsoku/soku-ai/data/v13/bc_v3_d8/final_calibrated_v3.pt"
    if Path(anchor).is_file():
        check_v13_training_pool(anchor, [anchor, str(slim)])


def test_anchor_quota_only_keeps_the_anchor_out_of_the_target_draw():
    pool = {"anchor": [0, 0], "t1": [0, 0], "t2": [0, 0]}
    out = _sample({"anchor": None, "t1": 18, "t2": 5},
                  _plan(pool=pool, anchor_path="anchor", bc_anchor_frac=0.15, anchor_quota_only=True), 3000, seed=2)
    share = Counter(s["opp_path"] for s in out)
    assert 0.12 < share["anchor"] / 3000 < 0.18 and abs(share["t1"] - share["t2"]) < 250


def _rows(n=15, **kw):
    base = dict(guard_rate=0.05, passive_rate=0.1, self_true_crushes=0, rounds_played=3, self_crushes_per_round=0.0,
                entropy=3.0, top3=0.3, entropy_dir=1.0, avg_hp_diff=0.0, self_guard_eps=5, self_clean_hit_eps=5)
    return [dict(base, update=30 + i, **kw) for i in range(n)]


def test_role_aware_turtle_rule():
    from soku_ai.telemetry import check_rollout_alarms as alarms, collapse_findings
    turtle = lambda rows, role: "TURTLE_COLLAPSE" in alarms(rows, role=role)["alarms"]
    # a winning guard-heavy main exploiter is not stopped; one idling in the corner is
    assert not turtle(_rows(guard_rate=0.6, avg_hp_diff=900.0), "main_exploiter")
    assert not turtle(_rows(guard_rate=0.6, avg_hp_diff=-900.0), "main_exploiter")
    assert turtle(_rows(passive_rate=0.55), "main_exploiter")
    # Mains / league exploiters: guard rate 0.31 trips, 0.25 no longer does (the old rule did)
    assert turtle(_rows(guard_rate=0.31), "main") and turtle(_rows(guard_rate=0.31), "league_exploiter")
    assert not turtle(_rows(guard_rate=0.25), "main") and turtle(_rows(guard_rate=0.25), None)
    assert turtle(_rows(passive_rate=0.46), "main")
    # 0.85 crushes per round on one update with a single round is no collapse: pooled over >= 5 rounds
    one = _rows(5, rounds_played=1)
    one[-1].update(self_true_crushes=1, self_crushes_per_round=1.0)
    assert not turtle(one, "main")
    many = _rows(5, self_true_crushes=3, rounds_played=3, self_crushes_per_round=1.0, guard_rate=0.22)
    assert turtle(many, "main")
    # the stop decision: a main exploiter stops for passive / KL / spam / hold only
    from soku_ai.telemetry import should_early_stop
    hist = [dict(update=30 + i, alarms=["TURTLE_COLLAPSE", "GUARD_COLLAPSE"]) for i in range(15)]
    assert should_early_stop([], hist, mode="collapse_only", role="main_exploiter")[0]         # TURTLE = passive
    hist = [dict(update=30 + i, alarms=["GUARD_COLLAPSE"]) for i in range(15)]
    assert not should_early_stop([], hist, mode="collapse_only", role="main_exploiter")[0]
    assert should_early_stop([], hist, mode="collapse_only", role="main")[0]
    # the coordinator's L4 for Mains uses the same thresholds
    assert collapse_findings(dict(guard_rate=0.27, entropy=3, top3=.3), role="main") == []
    assert collapse_findings(dict(guard_rate=0.27, entropy=3, top3=.3))[0][0] == "TURTLE_COLLAPSE"


def test_exploiter_reward_gamma_and_roles(tmp_path, no_l4):
    runner = FakeRunner(_strength, fail={"mx_zoning": [2], "lx_1": [2]})
    st, cfg, learners, coord = _pop(tmp_path, runner)
    learners["main_utsuho"].step(); learners["main_youmu"].step(); coord.step()
    for name in ("mx_zoning", "lx_1"):
        out = learners[name].out
        out.mkdir(parents=True, exist_ok=True)
        (out / "early_stop.json").write_text(json.dumps({"reason": "sustained_rollout_collapse_15u:TURTLE_COLLAPSE"}))
        assert learners[name].step() is True
    # a main exploiter is not hardened after a turtle collapse, a league exploiter is; both get gamma .997 next run
    assert json.loads((tmp_path / "work" / "mx_zoning" / "overrides.json").read_text()) == {"gamma": 0.997}
    lx = json.loads((tmp_path / "work" / "lx_1" / "overrides.json").read_text())
    assert lx["kl_coef"] == 0.05 and lx["gamma"] == 0.997
    for name, role in (("mx_hybrid", "main_exploiter"), ("lx_2", "league_exploiter"), ("main_youmu", "main")):
        a = learners[name].args([], ["t1", "t2"], 1)
        assert a[a.index("--collapse-role") + 1] == role


def test_a_collapsed_main_exploiter_leaves_a_freeze_candidate(tmp_path, no_l4):
    runner = FakeRunner(_strength, fail={"mx_zoning": [0, 2]})
    st, cfg, learners, coord = _pop(tmp_path, runner)
    learners["main_utsuho"].step(); learners["main_youmu"].step(); coord.step()
    lr = learners["mx_zoning"]
    assert lr.step() is True and lr.s["block"] == 1
    assert lr.step() is True and lr.s["restarts"] == 1
    m = lr.s["milestones"][-1]
    assert m.get("pre_collapse") and m["generation"] == 0 and st.path(m["path"]).is_file()
    assert st.read_json("published/mx_zoning.json")["milestones"][-1]["path"] == m["path"]


def test_coordinator_reconciles_freezes_a_killed_pass_did_not_persist(tmp_path, no_l4):
    runner = FakeRunner(_strength)
    st, cfg, learners, coord = _pop(tmp_path, runner)
    learners["main_utsuho"].step(); learners["main_youmu"].step(); coord.step()
    # a pass froze mx_zoning (frozen file + control file written) and was killed before pool / state were saved
    snap = st.path("snapshots/main_utsuho/g0r0_b1.pt")
    st.put_file(snap, "frozen/mx_zoning_g0r0_b2.pt")
    st.put_file(snap, "frozen/mx_pressure2_g0r1_b4.pt")
    st.write_json("control/mx_zoning.json", dict(generation=1))
    cfg["learners"].append(dict(next(l for l in cfg["learners"] if l["name"] == "mx_pressure"), name="mx_pressure2"))
    st.write_json("config.json", cfg)
    c2 = L.Coordinator(st, tmp_path / "work", runner, log=lambda s: None)
    fixed = c2.reconcile()
    pool = st.read_json("pool.json")
    fz = {e["path"]: e for e in pool["entries"] if e["kind"] == "frozen_exploiter"}
    assert fz["frozen/mx_zoning_g0r0_b2.pt"]["owner"] == "mx_zoning"
    assert fz["frozen/mx_pressure2_g0r1_b4.pt"]["owner"] == "mx_pressure2"      # not mx_pressure
    assert st.read_json("coordinator.json")["generation"]["mx_zoning"] == 1 and len(fixed) == 3
    assert L.Coordinator(st, tmp_path / "work", runner, log=lambda s: None).reconcile() == []   # idempotent


def test_coordinator_pass_is_prioritised_persisted_and_time_boxed(tmp_path, no_l4, monkeypatch):
    runner = FakeRunner(_strength)
    st, cfg, learners, coord = _pop(tmp_path, runner)
    learners["main_utsuho"].step(); learners["main_youmu"].step(); coord.step()
    for n in ("mx_pressure", "mx_zoning", "lx_2", "main_universal"):
        learners[n].step()
    # mx_zoning's training games already beat the Mains: it is checked before mx_pressure
    pub = st.read_json("published/mx_zoning.json")
    pub["milestones"][-1]["train"] = dict(round_wr=0.7, hp_diff=900.0, rounds=40, updates=20)
    st.write_json("published/mx_zoning.json", pub)
    order = [it[2] for it in coord.queue()]
    assert order[0] == "main_universal" and order.index("mx_zoning") < order.index("mx_pressure") < order.index("lx_2")
    # every item is persisted at once: a crash in a later item loses nothing before it
    real = coord._process_g
    def boom(name, spec, m, pool, *a, **kw):            # the evaluation generator of one item (2026-12-12 pipeline)
        if name == "lx_2":
            raise RuntimeError("killed")
        return (yield from real(name, spec, m, pool, *a, **kw))
    monkeypatch.setattr(coord, "_process_g", boom)
    with pytest.raises(RuntimeError):
        coord.step()
    saved = st.read_json("coordinator.json")
    assert "mx_pressure" in saved["frozen"][-1] and saved["generation"]["mx_pressure"] == 1
    assert any(e["path"] == saved["frozen"][-1] for e in st.read_json("pool.json")["entries"])
    assert not saved["seen"].get("lx_2")
    # the time box: with no budget left after the first item, the rest waits for the next pass
    learners["main_utsuho"].step(); learners["main_youmu"].step()
    ev = coord.step(budget=0)
    assert [e["event"] for e in ev].count("main_milestone") == 1 and ev[-1]["event"] == "pass_budget"
    assert len(coord.queue()) >= 1


def test_infinite_intent_kl_is_no_kl_explosion():
    from soku_ai.telemetry import check_rollout_alarms
    rows = _rows(5)
    rows[-1].update(kl=float("inf"), kl_dir=0.13, kl_btn=0.11, kl_hold=0.05)
    out = check_rollout_alarms(rows, role="main")
    assert "KL_EXPLOSION" not in out["alarms"] and "KL_INF_FRAMES" in out["warnings"]
    rows[-1].update(kl=None, kl_dir=0.5)                  # a real explosion on a finite head still trips
    assert "KL_EXPLOSION" in check_rollout_alarms(rows, role="main")["alarms"]


def test_exploiter_freeze_check_screens_with_20_games(tmp_path, no_l4):
    runner = FakeRunner(_strength)
    st, cfg, learners, coord = _pop(tmp_path, runner)
    learners["main_utsuho"].step(); learners["main_youmu"].step(); coord.step()
    learners["mx_zoning"].step(); learners["mx_pressure"].step()     # weak (-2) / strong (3 + block)
    ev = {e["learner"]: e for e in coord.step() if e["event"] == "exploiter_check"}
    # the 20 + 20 rule as a curtailed sequential test (soku_ai.seqtest "exact"): a lost screen stops as soon as 10
    # wins in 20 are out of reach, a pass as soon as 22 wins are in
    assert ev["mx_zoning"]["games"] <= 20 and ev["mx_zoning"]["wr"] < .5
    assert 22 <= ev["mx_pressure"]["games"] <= 40 and ev["mx_pressure"]["wr"] >= .55
    assert "mx_pressure" in coord.s["frozen"][-1] and not any("mx_zoning" in f for f in coord.s["frozen"])


def test_best_by_head_to_head_not_elo(tmp_path, no_l4):
    # main_utsuho: b1 strong, b2 weak (lower Elo would not matter either way), b3 much stronger
    strength = lambda learner, gen, block: {1: 1.0, 2: 0.2, 3: 3.0}.get(block, 0.0) if learner == "main_utsuho" else \
        _strength(learner, gen, block)
    runner = FakeRunner(strength)
    st, cfg, learners, coord = _pop(tmp_path, runner)
    lr = learners["main_utsuho"]
    lr.step(); coord.step()
    assert coord.s["best"]["18"]["path"].endswith("g0r0_b1.pt") and coord.s["best"]["18"]["h2h_wr"] is None
    lr.step(); ev = [e for e in coord.step() if e["event"] == "main_milestone"][0]
    assert ev["best_for"] == [] and ev["h2h"]["18"]["n"] <= 20            # lost the 20-game screen: no 40
    assert coord.s["best"]["18"]["path"].endswith("g0r0_b1.pt")
    lr.step(); ev = [e for e in coord.step() if e["event"] == "main_milestone"][0]
    assert ev["best_for"] == [18] and 22 <= ev["h2h"]["18"]["n"] <= 40 and ev["h2h"]["18"]["wr"] >= .55
    rec = st.read_json("best/18.json")
    assert rec["path"].endswith("g0r0_b3.pt") and rec["replaced"].endswith("g0r0_b1.pt")


def test_per_character_l4_needs_enough_rounds(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "l4_findings", lambda rows: [["TURTLE_COLLAPSE", "x"]] if len(rows) < 24 else [])
    runner = FakeRunner(_strength)
    st, cfg, learners, coord = _pop(tmp_path, runner)
    learners["main_universal"].step()
    ev = coord.step()
    res = st.read_json("eval/main_universal/g0r0_b1.json")
    pcs = list(res["per_char"].values())
    assert all(pc["l4"] == [] and pc["l4_note"] == "insufficient data" for pc in pcs)    # 24 games over 18 chars
    assert sorted(int(k) for k in coord.s["best"]) == sorted(c for c in L.UNIVERSAL_CHARS
                                                              if str(c) in res["per_char"])
    # a specialist's 24 games are enough rounds: its findings count
    monkeypatch.setattr(L, "l4_findings", lambda rows: [])
    res = coord.eval_main("main_youmu", next(l for l in cfg["learners"] if l["name"] == "main_youmu"),
                          dict(path=cfg["anchor_rel"]), coord.pool())
    assert res["per_char"][5]["rounds"] >= 20 and "l4_note" not in res["per_char"][5]


def test_reevaluation_requests(tmp_path, no_l4):
    strength = lambda learner, gen, block: {1: 1.0, 2: 3.0}.get(block, 0.0) if learner == "main_youmu" else \
        _strength(learner, gen, block)
    runner = FakeRunner(strength)
    st, cfg, learners, coord = _pop(tmp_path, runner)
    learners["main_youmu"].step(); coord.step()
    learners["main_youmu"].step()
    coord.mark_seen("main_youmu", ["snapshots/main_youmu/g0r0_b2.pt"])        # passed over (newest-only rule)
    st.write_json("control/reeval.json", dict(items=[dict(name="main_youmu", milestone="snapshots/main_youmu/g0r0_b2.pt")]))
    ev = [e for e in coord.step() if e["event"] == "main_reevaluated"][0]
    assert ev["best_for"] == [5] and ev["h2h"]["5"]["wr"] >= .55 and st.read_json("control/reeval.json")["items"] == []


def test_l3_gate_is_an_absolute_cap(tmp_path, no_l4):
    st, cfg, learners, coord = _pop(tmp_path, FakeRunner(_strength))
    coord.s["anchor_l3"] = dict(val_dir_nll=0.514)
    spec = dict(chars=[18])
    ev = lambda **l3: dict(l4=[], l3=dict(typhoon_blanked_rel=-0.2, **l3), per_char={18: dict(n=24, rounds=60, l4=[])})
    assert coord.gates(spec, ev(val_dir_nll=0.634, k2_dir_nll=0.70))[0] == [18]       # utsuho b5: 1.23x anchor
    assert coord.gates(spec, ev(val_dir_nll=1.06, k2_dir_nll=0.70))[0] == []
    assert coord.gates(spec, ev(val_dir_nll=0.9, k2_dir_nll=1.12))[0] == []
    assert coord.gates(spec, ev(val_dir_nll=None))[0] == []


def _fake_gcs():
    try:
        from test_evalq import FakeGCS
    except ImportError:                                  # run from the repository root
        from tests.test_evalq import FakeGCS
    return FakeGCS()


def _serve_all(g, prefix, play):
    """A remote evaluator: claims every open chunk and completes it with play(job) rows."""
    from soku_ai import evalq
    q = evalq.Queue(g, prefix, "ws", 300)
    for name in q.open_chunks():
        c = q.claim(name)
        if c:
            q.complete(c[0], [play(j) for j in c[0]["jobs"]], 1.0)


def test_coordinator_shared_evaluation_queue(tmp_path, monkeypatch):
    """Queue version 2 (evalq2): Runner.games publishes priority-named chunks that another evaluator plays; rows
    come back with the local target paths, by index; sequential-test batches open a window of games per group and
    withdraw the rest once a group's test decided; the legacy yardsticks are uploaded under league/legacy/."""
    from soku_ai import evalq
    from soku_ai.seqtest import SeqTest
    g = _fake_gcs()
    monkeypatch.setattr(evalq, "GCS", lambda bucket: g)
    store = L.Store(tmp_path / "store")
    (store.root / "control").mkdir(parents=True)
    (store.root / "control" / "evalq.json").write_text(json.dumps(dict(enabled=True, chunk=3, local=False)))
    snap = store.root / "snapshots" / "main_utsuho" / "g0r0_b1.pt"
    snap.parent.mkdir(parents=True)
    snap.write_bytes(b"x")
    r = L.Runner(dict(eval_workers=6, eval_worker_base=40, data_root=str(tmp_path), below_normal=False), tmp_path / "w")
    r.store_root = str(store.root)
    assert r.is_async()
    prefix = "league/" + evalq.PREFIX_V2
    seen_chunks = []
    real_tick = L.Runner.tick

    def tick(self, batches):
        for name in evalq.Queue(g, prefix, "x").open_chunks():
            ch = g.get_json(name)[0]
            seen_chunks.append((name, ch))
        _serve_all(g, prefix, lambda j: dict(index=j[0], target=j[3], score=[2, 0] if j[0] % 2 else [0, 2],
                                             p1_char=j[4]["p1_char"], tag=j[4].get("tag")))
        return real_tick(self, batches)
    monkeypatch.setattr(L.Runner, "tick", tick)
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    jobs = [[i, "neural", 18, str(snap), {"p1_char": 18, "tag": "l1"}] for i in range(8)]
    rows = r.games(store.root / "snapshots" / "main_utsuho" / "g0r0_b2.pt", jobs)
    assert [x["index"] for x in rows] == list(range(8)) and {x["tag"] for x in rows} == {"l1"}
    assert all(x["target"] == str(snap) for x in rows)                       # decoded back to the local path
    names = {n for n, _ in seen_chunks}
    assert len(names) == 3 and all(n.split("/jobs/")[1].startswith("p0-") for n in names)
    assert all(ch["v"] == 2 and not ch["local_only"] and ch["jobs"][0][3] == "league:snapshots/main_utsuho/g0r0_b1.pt"
               for _, ch in seen_chunks)
    assert not [k for k in g.o if "/jobs/" in k or "/results/" in k]          # batch dropped
    # sequential test: char 5 loses every game (stops at 12), char 18 wins every game (stops at 24 = 22 wins)
    test = SeqTest.from_rule()
    jobs = []
    for c in (5, 18):
        for k in range(40):
            jobs.append([len(jobs), "neural", c, str(snap), {"p1_char": c}])
    monkeypatch.setattr(L.Runner, "tick", lambda self, batches: (
        _serve_all(g, prefix, lambda j: dict(index=j[0], target=j[3], score=[2, 0] if j[4]["p1_char"] == 18 else [0, 2],
                                            p1_char=j[4]["p1_char"])), real_tick(self, batches)))
    published = []
    real_pub = evalq.Queue.publish_chunk
    monkeypatch.setattr(evalq.Queue, "publish_chunk", lambda self, b, i, ch: (published.append(i), real_pub(self, b, i, ch)))
    b = r.submit(store.root / "snapshots" / "main_utsuho" / "g0r0_b2.pt", jobs, prio=1, seq=(lambda j: j[4]["p1_char"], test))
    assert b.batch.startswith("p1-") and b.window == 16
    while not b.ready():
        r.tick([b])
    res = b.result()
    assert res[5]["decision"] == "reject" and res[5]["n"] == 12 and len(res[5]["rows"]) == 12
    assert res[18]["decision"] == "accept" and res[18]["n"] == 24
    assert [x["index"] for x in res[18]["rows"]] == list(range(40, 64))
    assert len(published) < len(b.chunks)                                    # the rest was never published
    b.drop()
    # legacy yardsticks: copied into the store under legacy/ and uploaded to the league bucket
    leg = tmp_path / "p10f_utsuho_18.pt"
    leg.write_bytes(b"legacy")
    st = L.Store(tmp_path / "store")
    rel = "legacy/p10f_utsuho_18.pt"
    st.put_file(leg, rel)
    assert r.publish_file(rel) and g.o["league/" + rel][0] == b"legacy"
    assert not r.publish_file(rel)                                            # same size there: not again
    # disabled: the plain local call
    (store.root / "control" / "evalq.json").write_text(json.dumps(dict(enabled=False)))
    assert r.evalq_settings() is None and not r.is_async()


# ------------------------------------------------------------------- evaluation speed-up (2026-12-12)
class AsyncFakeRunner(FakeRunner):
    """FakeRunner behind the asynchronous queue interface: each request is answered after 1-4 ticks (random), so
    the coordinator's tasks finish in a scrambled order; records the requests and the in-flight overlap."""

    def __init__(self, strength, fail=None, seed=0):
        super().__init__(strength, fail)
        self.r = random.Random(seed)
        self.requests, self.inflight, self.max_inflight = [], set(), 0

    def is_async(self):
        return True

    def submit(self, ckpt, jobs, *, script_com=False, difficulty=3, prio=0, seq=None, item=None):
        from types import SimpleNamespace
        rows = self.games(ckpt, jobs, script_com=script_com, difficulty=difficulty)
        req = SimpleNamespace(seq=seq, jobs=jobs)
        out = L.seq_result(req, rows) if seq else rows
        b = SimpleNamespace(left=self.r.randint(1, 4), prio=prio, out=out)
        b.ready = lambda: b.left <= 0
        b.result = lambda: b.out
        b.drop = lambda: self.inflight.discard(id(b))
        self.requests.append((prio, len(jobs), [j[4].get("tag") for j in jobs]))
        self.inflight.add(id(b))
        self.max_inflight = max(self.max_inflight, len(self.inflight))
        return b

    def tick(self, batches):
        for b in batches:
            b.left -= 1


def _outcome(st, coord):
    pool = st.read_json("pool.json")
    ev = st.read_json("eval/events.json") or []
    return dict(pool=sorted((e["kind"], e["path"]) for e in pool["entries"]),
                best={k: v["path"] for k, v in coord.s["best"].items()}, frozen=sorted(coord.s["frozen"]),
                generation=coord.s["generation"], elo_rounds=coord.s["elo_rounds"],
                events=sorted((e["event"], e.get("learner", ""), e.get("milestone", "")) for e in ev),
                elo=sorted((g[0], g[1], g[2], g[4]) for g in st.read_json("eval/elo_games.json")))


def test_pipelined_pass_keeps_the_serial_results(tmp_path, no_l4):
    """Every milestone of a pass in flight at once (shared queue) gives the same pool, freezes, bests, Elo games /
    rounds and events as the serial pass; requests overlap; Mains go first."""
    outs = []
    for kind in ("sync", "async"):
        runner = FakeRunner(_strength) if kind == "sync" else AsyncFakeRunner(_strength, seed=3)
        (tmp_path / kind).mkdir()
        st, cfg, learners, coord = _pop(tmp_path / kind, runner)
        coord.poll_s = 0
        for tick in range(4):
            for name, lr in learners.items():
                lr.step()
            coord.step()
        outs.append(_outcome(st, coord))
        if kind == "async":
            assert runner.max_inflight >= 4
    assert outs[0] == outs[1]


def test_l1_and_l2_are_one_batch_with_the_diag_alongside(tmp_path, no_l4, monkeypatch):
    runner = AsyncFakeRunner(_strength)
    diag_calls = []
    runner.diag = lambda ck: diag_calls.append(str(ck)) or {"new": {}}
    st, cfg, learners, coord = _pop(tmp_path, runner, diag_blocks="valblk", l2_legacy_games=4,
                                    legacy_pool=[str(tmp_path / "leg" / "p10f_utsuho_18.pt")])
    (tmp_path / "leg").mkdir()
    torch.save({"config": {}}, tmp_path / "leg" / "p10f_utsuho_18.pt")
    coord.poll_s = 0
    lr = learners["main_utsuho"]
    for b in range(4):
        lr.step()
        coord.step()
        main_reqs = [r for r in runner.requests if "l1" in r[2]]
        assert len(main_reqs) == b + 1                     # L1 + L2 in ONE request per milestone
        tags = Counter(main_reqs[-1][2])
        assert tags["l1"] == 24 and tags["script_k0"] == tags["script_k2"] == 2 and tags["legacy_k0"] == 2
        assert tags["com"] == (4 if b % 3 == 0 else 0)     # COM: a 4-game spot check every 3rd evaluation
        ev = st.read_json(f"eval/main_utsuho/g0r0_b{b + 1}.json")
        assert ev["l2"]["script_k0"]["n"] == 2 and ev["l2"]["legacy_k2"]["n"] == 2
        assert (ev["l2"]["com"] is None) == (b % 3 != 0)
    assert len(diag_calls) == 4
    # the legacy yardstick is a store file now (fetchable by every evaluator), never a training pool entry
    assert st.path("legacy/p10f_utsuho_18.pt").is_file()
    assert not any("legacy" in e["path"] for e in st.read_json("pool.json")["entries"])


def test_universal_h2h_on_signal_with_a_periodic_sweep(tmp_path, no_l4):
    # main_universal gets stronger every block: every character's L1 rate climbs, but the H2H runs only for the
    # characters whose L1 rate went up, and for all of them every 3rd evaluation
    runner = FakeRunner(_strength)
    st, cfg, learners, coord = _pop(tmp_path, runner, l1_games=72)
    lr = learners["main_universal"]
    modes = []
    for b in range(4):
        lr.step()
        ev = [e for e in coord.step() if e["event"] == "main_milestone"][0]
        modes.append((ev["h2h_mode"], len(ev["h2h"])))
    assert [m for m, _ in modes] == ["sweep", "signal", "signal", "sweep"]
    assert modes[0][1] == 0                                # the first milestone: every character's first best
    assert modes[3][1] >= modes[1][1] and modes[3][1] >= modes[2][1]
    # the sweep follows the block number (b1, b4, ...), so a pass re-run after a restart asks for the same games


def test_queue_v2_never_shares_the_first_versions_prefix(tmp_path, monkeypatch):
    from soku_ai import evalq
    g = _fake_gcs()
    monkeypatch.setattr(evalq, "GCS", lambda bucket: g)
    store = L.Store(tmp_path / "store")
    (store.root / "control").mkdir(parents=True)
    (store.root / "control" / "evalq.json").write_text(json.dumps(dict(
        enabled=True, chunk=4, local=False, remote="gs://soku-league-v13-as2/league/evalq")))   # written for v1
    r = L.Runner(dict(eval_workers=0, eval_worker_base=40, data_root=str(tmp_path), below_normal=False), tmp_path / "w")
    r.store_root = str(store.root)
    qs, q, _ = r.queue_client()
    assert q.p == "league/evalq2"


def test_league_exploiter_crush_clause_needs_guard():
    from soku_ai.telemetry import check_rollout_alarms as alarms
    turtle = lambda rows, role: "TURTLE_COLLAPSE" in alarms(rows, role=role)["alarms"]
    crushed_low_guard = _rows(5, self_true_crushes=8, rounds_played=3, guard_rate=0.12)
    crushed_guarding = _rows(5, self_true_crushes=8, rounds_played=3, guard_rate=0.22)
    assert not turtle(crushed_low_guard, "league_exploiter") and turtle(crushed_guarding, "league_exploiter")
    assert not turtle(crushed_low_guard, "main") and turtle(crushed_guarding, "main")   # Mains: same rule (Gen 1)


def _game(g_eps, h_eps, frames=6000, guard=0.08, rounds=2, crushes=0):
    d = g_eps + h_eps
    return dict(frames=frames, rounds_played=rounds, self_guard_eps=g_eps, self_clean_hit_eps=h_eps,
                defensive_interactions=d, block_vs_hit_ratio=(g_eps / d) if d >= 5 else None, guard_rate=guard,
                passive_rate=0.1, self_true_crushes=crushes, self_crushes_per_round=crushes / rounds, entropy=3.0,
                top3=0.3, score=[2, 0], p1_char=18)


def test_l4_aggregates_counts_over_chunked_rows_and_ignores_missing_metrics():
    """main_utsuho b15 (2026-12-12): its first game had < 5 defensive interactions (block_vs_hit_ratio None), the old
    aggregation took the keys from that row only, lost the ratio and reported GUARD_COLLAPSE with n = 1968."""
    rnd = random.Random(3)
    rows = [_game(1, 2)] + [_game(rnd.randint(10, 30), rnd.randint(10, 30), frames=rnd.randint(4000, 9000))
                            for _ in range(60)]
    assert L.l4_findings(rows) == []
    comb = L.l4_combine(rows)
    g, d = sum(r["self_guard_eps"] for r in rows), sum(r["defensive_interactions"] for r in rows)
    assert comb["defensive_interactions"] == d and abs(comb["block_vs_hit_ratio"] - g / d) < 1e-12
    fr = sum(r["frames"] for r in rows)
    assert abs(comb["guard_rate"] - sum(r["guard_rate"] * r["frames"] for r in rows) / fr) < 1e-12
    # any chunking / order of the same games gives the same report
    for _ in range(5):
        shuffled = rows[:]
        rnd.shuffle(shuffled)
        chunks = [shuffled[i:i + 8] for i in range(0, len(shuffled), 8)]
        other = L.l4_combine([r for c in chunks for r in c])
        assert all(abs(other[k] - comb[k]) < 1e-9 for k in comb if comb[k] is not None)
    # a real guard collapse is still found
    bad = [_game(1, 40) for _ in range(20)]
    assert [f[0] for f in L.l4_findings(bad)] == ["GUARD_COLLAPSE"]
    # a metric the rows do not carry is unknown, not a collapse (guard_rate would default to 0 = "collapse")
    logs = []
    nog = [{k: v for k, v in r.items() if k not in ("guard_rate", "block_vs_hit_ratio")} for r in rows]
    assert L.l4_findings(nog, log=logs.append) == []
    assert logs and "l4_unknown_metric" in logs[0] and "guard_rate" in logs[0]


# ------------------------------------------------------------- non-destructive coordinator restarts (2026-12-12)
class _Killed(BaseException):
    pass


def _queue_world(tmp_path, monkeypatch):
    """A shared in-memory bucket, a fake evaluator that plays a few chunks per coordinator tick (deterministic
    per-job outcomes from the FakeRunner strengths, whatever the batch / chunking), plays counted per (batch, chunk)."""
    import hashlib
    from soku_ai import evalq
    g = _fake_gcs()
    monkeypatch.setattr(evalq, "GCS", lambda bucket: g)
    fake = FakeRunner(_strength)
    world = dict(g=g, played=[], ticks=0, kill_at=None, drain_at=None, store=None)

    def outcome(ckpt, j):
        dec = lambda x: x[len("league:"):] if isinstance(x, str) and x.startswith("league:") else x
        s1, s2 = fake.s(dec(ckpt)), (fake.s(dec(j[3])) if j[3] else -1.0)
        p = 1 / (1 + _math.exp(s2 - s1))
        u = int(hashlib.sha1(json.dumps([ckpt, j[0], j[3], j[4].get("p1_char")]).encode()).hexdigest()[:8], 16) / 2 ** 32
        return dict(index=j[0], target=j[3], score=[2, 0] if u < p else [0, 2], p1_char=j[4].get("p1_char"),
                    tag=j[4].get("tag"), avg_hp_diff=0.0)

    class QRunner(L.Runner):
        poll_every = 0.0

        def train(self, args, log):
            return fake.train(args, log)

        def diag(self, ckpt):
            return None

        def tick(self, batches):
            world["ticks"] += 1
            if world["kill_at"] is not None and world["ticks"] >= world["kill_at"]:
                world["kill_at"] = None
                raise _Killed()
            if world["drain_at"] is not None and world["ticks"] >= world["drain_at"]:
                world["drain_at"] = None
                world["store"].write_json("control/coord.json", dict(drain=True))
            q = evalq.Queue(g, "league/evalq2", "ws", 300)
            for name in q.open_chunks()[:3]:                 # a few chunks per tick: work stays in flight
                c = q.claim(name)
                if c:
                    world["played"].append((c[0]["batch"], c[0]["chunk"]))
                    world.setdefault("content", []).append(json.dumps([c[0]["ckpt"], c[0]["jobs"]]))
                    q.complete(c[0], [outcome(c[0]["ckpt"], j) for j in c[0]["jobs"]], 1.0)
            return super().tick(batches)

    def runner():
        return QRunner(dict(eval_workers=0, eval_worker_base=40, data_root=str(tmp_path), below_normal=False),
                       tmp_path / "w")
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    return world, runner


def _queue_league(tmp_path, monkeypatch, kill=None, drain=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    world, runner = _queue_world(tmp_path, monkeypatch)
    st, cfg, learners, coord = _pop(tmp_path, runner())
    world["store"] = st
    st.write_json("control/evalq.json", dict(enabled=True, chunk=4, local=False, window=8))
    coord.poll_s = 0
    for tick in range(3):
        for lr in learners.values():
            lr.step()
        if tick == 1 and (kill or drain):
            world["ticks"] = 0
            world["kill_at"], world["drain_at"] = kill, drain
            exc = _Killed if kill else L.Drained
            with pytest.raises(exc):
                coord.step()
            assert st.read_json("coordinator.json")["batches"]                  # in-flight batches recorded
            assert [k for k in world["g"].o if "/jobs/" in k]                   # ... and still queued
            st.write_json("control/coord.json", dict(drain=False))
            coord = L.Coordinator(st, tmp_path / "work", runner(), log=lambda s: None)   # a fresh process
            coord.poll_s = 0
        coord.step()
    assert not coord.s["batches"] and not [k for k in world["g"].o if "/jobs/" in k]
    return _outcome(st, coord), world


def test_coordinator_restart_adopts_in_flight_batches(tmp_path, monkeypatch, no_l4):
    """Killed (or drained) mid-pass at several points and restarted as a fresh process: the same final pool, bests,
    freezes, Elo games / rounds and events as an uninterrupted run; no chunk and no game content played twice."""
    ref, w0 = _queue_league(tmp_path / "ref", monkeypatch)
    for kw in (dict(kill=3), dict(kill=6), dict(kill=15), dict(drain=4), dict(drain=12)):
        tag = "_".join(f"{k}{v}" for k, v in kw.items())
        out, w1 = _queue_league(tmp_path / tag, monkeypatch, **kw)
        assert out == ref, tag
        assert len(w1["played"]) == len(set(w1["played"])), tag                 # no chunk played twice
        assert len(w1["content"]) == len(set(w1["content"])), tag               # nor re-published under a new batch
        assert len(w1["played"]) <= len(w0["played"]) + 4, tag                  # at most a window's stragglers more


def test_league_exploiter_warmup_leaves_out_older_main_generations(tmp_path, no_l4):
    runner = FakeRunner(_strength)
    st, cfg, learners, coord = _pop(tmp_path, runner, lx_warmup_blocks=4)
    rels = {"anchor": cfg["anchor_rel"], "u0": "snapshots/main_utsuho/g0r0_b5.pt",
            "y0": "snapshots/main_youmu/g0r0_b17.pt", "u1": "snapshots/main_utsuho/g1r0_b4.pt",
            "y1": "snapshots/main_youmu/g1r0_b1.pt", "f0": "frozen/gen0_main_youmu_g0r0_b17.pt",
            "mx": "frozen/mx_zoning_g0r0_b2.pt", "lx": "frozen/lx_1_g1r0_b3.pt"}
    for rel in rels.values():
        if not st.path(rel).is_file():
            st.path(rel).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": {}}, st.path(rel))
    pool = {"entries": [
        dict(name="anchor", path=rels["anchor"], kind="anchor"),
        dict(name="u0", path=rels["u0"], kind="main", owner="main_utsuho"),
        dict(name="y0", path=rels["y0"], kind="main", owner="main_youmu"),
        dict(name="u1", path=rels["u1"], kind="main", owner="main_utsuho"),
        dict(name="y1", path=rels["y1"], kind="main", owner="main_youmu"),
        dict(name="f0", path=rels["f0"], kind="frozen_exploiter", owner="gen0_main_youmu"),
        dict(name="mx", path=rels["mx"], kind="frozen_exploiter", owner="mx_zoning"),
        dict(name="lx", path=rels["lx"], kind="frozen_exploiter", owner="lx_1"),
        dict(name="late", path="snapshots/main_youmu/g1r0_b9.pt", kind="main", owner="main_youmu")]}  # not synced yet
    names = lambda es: sorted(e["name"] for e in es)
    every = ["f0", "lx", "mx", "u0", "u1", "y0", "y1"]
    lx, main = learners["lx_1"], learners["main_utsuho"]
    for block in range(4):          # the first 4 blocks of a run: Gen 1 Mains, exploiters only
        lx.s["block"] = block
        assert names(lx.pool_for_me(pool)) == ["lx", "mx", "u1", "y1"]
    lx.s["block"] = 4               # from the 5th block on: everything
    assert names(lx.pool_for_me(pool)) == every
    main.s["block"] = 0             # Mains are never warmed up
    assert names(main.pool_for_me(pool)) == every
    # off by default (config without the key), and a pool of one Main generation is left as it is
    lx.cfg.pop("lx_warmup_blocks")
    lx.s["block"] = 0
    assert names(lx.pool_for_me(pool)) == every
    lx.cfg["lx_warmup_blocks"] = 4
    one_gen = {"entries": [e for e in pool["entries"] if e["name"] not in ("u1", "y1")]}
    assert names(lx.pool_for_me(one_gen)) == every[:4] + ["y0"]
    assert L.main_generation(dict(kind="main", path="snapshots/x/odd.pt")) is None
