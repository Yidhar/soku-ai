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
        for j in jobs:
            rival = j[3]
            s2 = self.s(rival) if rival else -1.0
            p = 1 / (1 + _math.exp(s2 - s1))
            seen[rival] += 1
            n = sum(1 for x in jobs if x[3] == rival)
            win = (seen[rival] - .5) / n < p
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
    many = _rows(5, self_true_crushes=3, rounds_played=3, self_crushes_per_round=1.0)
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
    real = coord.process
    def boom(name, spec, m, pool):
        if name == "lx_2":
            raise RuntimeError("killed")
        return real(name, spec, m, pool)
    monkeypatch.setattr(coord, "process", boom)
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
    assert ev["mx_zoning"]["games"] == 20 and ev["mx_pressure"]["games"] == 40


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
    assert ev["best_for"] == [] and ev["h2h"]["18"]["n"] == 20            # lost the 20-game screen: no 40
    assert coord.s["best"]["18"]["path"].endswith("g0r0_b1.pt")
    lr.step(); ev = [e for e in coord.step() if e["event"] == "main_milestone"][0]
    assert ev["best_for"] == [18] and ev["h2h"]["18"]["n"] == 40 and ev["h2h"]["18"]["wr"] >= .55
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


def test_coordinator_shared_evaluation_queue(tmp_path, monkeypatch):
    """Runner.games through soku_ai.evalq: chunks published, one played by a 'remote' evaluator, the rest by the
    coordinator's own subprocesses; rows come back with the local target paths, in chunk order."""
    from soku_ai import evalq
    import tests.test_evalq as T
    g = T.FakeGCS()
    monkeypatch.setattr(evalq, "GCS", lambda bucket: g)
    monkeypatch.setattr(evalq, "EVAL_CODE", (
        "import json,sys; a=json.load(open(sys.argv[1]));"
        "json.dump([dict(index=j[0], target=j[3], score=[2,0], p1_char=j[4]['p1_char'], w=a['worker_ids'][0],"
        " seed=a['seed']) for j in a['jobs']], open(sys.argv[2],'w'))"))
    real_publish = evalq.Queue.publish

    def publish(self, batch, chunks):
        real_publish(self, batch, chunks)
        remote = evalq.Queue(g, self.p, "ws", 300)
        name = remote.open_chunks(batch)[1]
        ch, gen, lease = remote.claim(name)
        remote.complete(ch, [dict(index=j[0], target=j[3], score=[0, 2], p1_char=18, w=-1) for j in ch["jobs"]], 1.0)
    monkeypatch.setattr(evalq.Queue, "publish", publish)
    store = L.Store(tmp_path / "store")
    (store.root / "control").mkdir(parents=True)
    (store.root / "control" / "evalq.json").write_text(json.dumps(dict(enabled=True, chunk=3, remote="gs://b/league/evalq")))
    snap = store.root / "snapshots" / "main_utsuho" / "g0r0_b1.pt"
    snap.parent.mkdir(parents=True)
    snap.write_bytes(b"x")
    r = L.Runner(dict(eval_workers=6, eval_worker_base=40, data_root=str(tmp_path), below_normal=False), tmp_path / "w")
    r.store_root = str(store.root)
    jobs = [[i, "neural", 18, str(snap), {"p1_char": 18}] for i in range(8)]
    rows = r.games(store.root / "snapshots" / "main_utsuho" / "g0r0_b2.pt", jobs)
    assert [x["index"] for x in rows] == list(range(8))
    assert all(x["target"] == str(snap) for x in rows)                       # decoded back to the local path
    assert [x["score"] for x in rows[3:6]] == [[0, 2]] * 3 and {x["w"] for x in rows[3:6]} == {-1}
    assert {x["w"] for x in rows[:3] + rows[6:]} <= {40, 43}                 # coordinator slots of 3 workers
    assert not [k for k in g.o if "/jobs/" in k]                             # batch dropped
    # disabled: the plain local call
    (store.root / "control" / "evalq.json").write_text(json.dumps(dict(enabled=False)))
    assert r.evalq_settings() is None
