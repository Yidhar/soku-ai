"""Track C fixes of 2026-12-11:
  * the extension packet a delayed view is observed with is composed like the view (env.Delay.view_ext);
  * the scripted AI gets packets only when the match asked for them (script_ext), never because a v12 learner
    made the game send them;
  * a KL anchor whose feature layout differs from the learner's (input delay) gets its own feature rows, and a
    PPO run that widens a trained v12 checkpoint for --netplay-input-delay hands the widened weights to its
    workers."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import torch

from soku_ai import evaluation, protocol as w, rollout, train_ppo
from soku_ai.env import Delay, delayed_ext, side_ext
from soku_ai.model import SokuActorCritic
from soku_ai.model_v12 import match_ext_objects


def _fighter(x, action=0):
    return w.Fighter(x=float(x), y=0.0, face=1, character=5, action=action)


def _frame(seq, own_x, opp_x, own_objs, enemy_objs, side=0):
    """A frame whose own fighter / objects belong to `side`; every object carries its frame number in x."""
    players = [None, None]
    players[side] = _fighter(own_x, action=seq)
    players[1 - side] = _fighter(opp_x, action=1000 + seq)
    objs = tuple(w.Object(float(x), 50.0, 1.0, 0.0, 10.0, 10.0, side, 1, 0, 0) for x in own_objs)
    objs += tuple(w.Object(float(x), 60.0, -2.0, 0.0, 10.0, 10.0, 1 - side, 1, 0, 0) for x in enemy_objs)
    return w.Frame(seq, 0, tuple(players), objs)


def _ext(f, side=0):
    """The packet of frame `f`: per player a fighter tagged with the frame (image = seq) and its objects."""
    players, objects = [None, None], [None, None]
    for s in (0, 1):
        players[s] = w.ExtFighter(frame=f.seq + 100 * s, image=f.seq)
        objects[s] = tuple(w.ExtObject(id=k, x=o.x, y=o.y, action=800 + f.seq, active=1)
                           for k, o in enumerate(o for o in f.objects if o.owner == s))
    return w.Ext(seq=f.seq, time=f.seq, players=tuple(players), objects=tuple(objects),
                 object_totals=tuple(len(o) for o in objects))


def _sequence(n, side=0):
    frames = [_frame(t, 100 + t, 500 - 3 * t, [10 * t + 1], [1000 + 7 * t, 2000 + 7 * t], side) for t in range(1, n + 1)]
    return frames, [_ext(f, side) for f in frames]


@pytest.mark.parametrize("side", [0, 1])
def test_delayed_ext_takes_the_opponent_part_from_the_frame_the_view_shows(side):
    frames, exts = _sequence(8, side)
    lag = 2
    d = Delay(lag, side, min_delay=lag)
    for t, (f, e) in enumerate(zip(frames, exts)):
        view = d.push(f, e)
        ve = d.view_ext
        assert ve.seq == e.seq and ve.time == e.time                     # global fields: newest frame
        assert ve.players[side] is e.players[side] and ve.objects[side] == e.objects[side]
        if t < lag:                                                     # warm-up: opponent unknown, as in the view
            assert view.players[1 - side].face == 0
            assert ve.players[1 - side] == w.ExtFighter() and ve.objects[1 - side] == ()
            assert ve.object_totals[1 - side] == 0
        else:
            old = exts[t - lag]
            assert ve.players[1 - side] is old.players[1 - side] and ve.objects[1 - side] == old.objects[1 - side]
            assert ve.object_totals[1 - side] == old.object_totals[1 - side]
            # every object of the view (own: newest, enemy: lagged) finds its packet object by position
            matched = match_ext_objects(view.objects, ve)
            assert all(m is not None for m in matched)
            # the newest packet does not fit the lagged enemy objects (the bug this replaces)
            stale = match_ext_objects(view.objects, e)
            assert all(m is None for o, m in zip(view.objects, stale) if o.owner != side)


def test_delayed_ext_without_delay_or_packet():
    frames, exts = _sequence(4)
    d = Delay(0, 0)
    for f, e in zip(frames, exts):
        d.push(f, e)
        assert d.view_ext is e                                          # lag 0: the packet itself, no copy
    d = Delay(2, 0, min_delay=2)
    for f in frames:
        d.push(f)
        assert d.view_ext is None
    assert delayed_ext(None, exts[0], 0, True) is None


def test_varying_lag_pairs_view_and_packet_of_the_same_frame():
    frames, exts = _sequence(200)
    d = Delay(4, 0, min_delay=2, seed=3)
    for t, (f, e) in enumerate(zip(frames, exts)):
        view = d.push(f, e)
        if t >= 4:
            src = view.players[1].action - 1000                        # frame number of the opponent in the view
            assert d.view_ext.players[1].image == src and d.view_ext.players[0].image == f.seq


def test_side_ext():
    a, b = object(), object()
    assert side_ext({"ext_views": (a, b), "ext": a}, 1) is b
    assert side_ext({"ext_views": (a,), "ext": a}, 1) is None
    assert side_ext({"ext": a}, 0) is a and side_ext({"ext": a}, 1) is None and side_ext({}, 0) is None


# --- the scripted AI and packets ---------------------------------------------------------------------------

from test_script_com import Game as ScriptGame, Stub, _run  # noqa: E402
import test_script_com  # noqa: E402

SENT = w.Ext(seq=0)


class PacketGame(ScriptGame):
    """The scripted game, sending a packet with every frame (as a game started for a v12 learner does)."""

    def reset(self):
        views, info = super().reset()
        return views, dict(info, ext=SENT, ext_now=SENT, ext_views=(SENT,))

    def step(self, cmd):
        out = super().step(cmd)
        return (*out[:4], dict(out[4], ext=SENT, ext_now=SENT, ext_views=(SENT,)))


class ExtStub(Stub):
    def __call__(self, character, seed=None, **options):
        predict, err = super().__call__(character, seed, **options)
        if predict is None:
            return predict, err
        inner = predict

        def wrapped(frame, side, state, *ext):
            self.ext_args.append(ext)
            return inner(frame, side, state)
        wrapped.errors = []
        return wrapped, None

    ext_args = None


def test_script_ai_gets_no_packet_it_did_not_ask_for(tmp_path, monkeypatch):
    pytest.importorskip("lupa")
    from soku_ai import script_ai
    monkeypatch.setattr(rollout, "HeadlessBattleEnv", PacketGame)
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", PacketGame)
    monkeypatch.setattr(train_ppo, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)
    stub = ExtStub()
    stub.ext_args = []
    monkeypatch.setattr(script_ai, "script_com_predictor", stub)
    torch.manual_seed(41)
    bc = test_script_com._save(tmp_path / "bc.pt", SokuActorCritic(test_script_com.D, test_script_com.FV).eval())
    _run(tmp_path / "run", bc, "--script-com", eval_every=1)
    assert stub.ext_args and all(a == () for a in stub.ext_args)


# --- KL anchor layout / widened input layers ---------------------------------------------------------------

from test_v12 import D, V12CFG, ScriptedGame, _save  # noqa: E402


def test_anchor_gets_its_own_rows_when_input_delays_differ_and_resume_widening_reaches_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "HeadlessBattleEnv", ScriptedGame)
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", ScriptedGame)
    monkeypatch.setattr(train_ppo, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)
    torch.manual_seed(41)
    bc = _save(tmp_path / "bc.pt", SokuActorCritic(D, 12, 12, v12=V12CFG), opp_pred={"horizon": 15, "classes": 12})
    common = ["--kl-anchor", str(bc), "--allow-failed-bc-gate", "--schedule", "league", "--com-fraction", "0.5",
              "--p1-char", "5", "--opponents", "15", "--workers", "1", "--rollout-steps", "128", "--batch-chunks",
              "2", "--epochs", "1", "--train-threads", "1", "--eval-every", "0", "--eval-com-opponents", "15",
              "--eval-matches", "1", "--probe-bundle", "none", "--no-auto-stop", "--reward-profile", "clean_v9",
              "--lr", "1e-3"]
    first = tmp_path / "first"
    train_ppo.train(train_ppo.parser().parse_args(["--out-dir", str(first), "--init-from", str(bc), "--updates", "1",
                                                   *common]))
    calls = []
    real = rollout.features

    def spy(*args, **kw):
        if len(args) >= 4 and args[3] >= 12:
            calls.append((int(kw.get("input_delay") or 0), kw.get("pending") is None))
        return real(*args, **kw)
    monkeypatch.setattr(rollout, "features", spy)
    second = tmp_path / "second"
    # a trained (PPO) v12 checkpoint widened for 2 delayed inputs: the workers must get the widened weights
    train_ppo.train(train_ppo.parser().parse_args(["--out-dir", str(second), "--init-from", str(first / "latest.pt"),
                                                   "--updates", "1", "--netplay-input-delay", "2", *common]))
    ck = torch.load(second / "latest.pt", map_location="cpu", weights_only=True)
    assert ck["training"]["updates"] >= 1 and ck["config"]["input_delay"] == 2
    learner = [c for c in calls if c[0] == 2]
    anchor = [c for c in calls if c[0] == 0]
    assert learner and anchor                      # the input-delay-0 anchor got rows of its own layout
    assert all(no_pending for _, no_pending in anchor)


def test_feature_layout():
    from soku_ai.rollout import feature_layout
    from test_v12 import _config
    a = {"config": _config()}
    b = {"config": _config(input_delay=2, v12=dict(V12CFG, input_delay=2))}
    c = {"config": _config(v12=dict(V12CFG, hold_lock=False, hold_lock_px=None))}
    assert feature_layout(a) != feature_layout(b) and feature_layout(a) == feature_layout(c)


# --- delayed-observation imitation: cached batch == live Delay / view_ext / features ------------------------

from test_v12 import DATA_ROOT, RAW_CACHE_DIR, _short_shard_with_corpus, needs_data  # noqa: E402


@needs_data
@pytest.mark.parametrize("delay,delay_min", [(4, 2), (2, 2)])
def test_delayed_v12_cache_path_equals_live_delay_on_real_ext_packets(tmp_path, delay, delay_min):
    """The v12 imitation batch of a segment with observation delay (prepare_v8_segment lags, opponent parts at
    g_opp, habit12_delayed_segment, ExtSidecar.lookup_delayed) equals the live path on the same real match with
    its real packets: env.Delay with the same seed, Delay.view_ext, a fresh FrameTracker inheriting the undelayed
    match state, model.features -- every numeric dim (incl. the rev 3 threat / weather tail), the action /
    character ids, cards, weather and all 54 object token dims (incl. the rev 3 geometry of lagged enemy objects)."""
    import numpy as np
    from soku_ai.model import FrameTracker, features
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache import RawWireCache, prepare_v8_segment, skill_state_from_cache
    from soku_ai.wire_cache_v12 import ExtSidecar, build_ext_sidecar, ext_bodies, extract_v12_batch, \
        habit12_delayed_segment
    from pathlib import Path
    corpus = DATA_ROOT / "data" / "ext_corpus_v1"
    if not corpus.is_dir():
        pytest.skip("no extension corpus")
    cache = RawWireCache(RAW_CACHE_DIR, mmap=True)
    sh, g0, f1, segs = _short_shard_with_corpus(cache, corpus)
    frames, _, _ = load(Path(sh["path"]) if Path(sh["path"]).is_absolute() else DATA_ROOT / sh["path"])
    exts = []
    for t, body in enumerate(ext_bodies(corpus / f"{sh['stem']}.npz")):
        try:
            exts.append(w.decode_ext(int(cache.frame_seq[g0 + t]), body))
        except ValueError:
            exts.append(None)
    build_ext_sidecar(RAW_CACHE_DIR, corpus, tmp_path / "side", workers=1, only={sh["stem"]})
    side_car = ExtSidecar(tmp_path / "side", cache)
    checked = dict(rows=0, lagged=0, enemy_obj=0, live_threat=0, tail=0)
    for side in (0, 1):
        sk = [skill_state_from_cache(cache, g0, f1, s) for s in (0, 1)]
        pre, pre_dl, pre_t = FrameTracker(v12=True), Delay(0, side, 0, expose_opp_cards=True), 0
        for r, (seg_s, seg_e) in enumerate(segs[:3]):
            seed = f"7:{sh['stem']}:{side}:{seg_s}"
            seg = prepare_v8_segment(cache, g0 + seg_s, g0 + seg_e, side, delay, delay_min, seed)
            n = seg_e - seg_s
            skill = np.concatenate((sk[side][seg["g_me"] - g0], sk[1 - side][seg["g_opp"] - g0]), axis=1)
            h12 = habit12_delayed_segment(cache, g0, side, seg)
            num, a, c, wt, obj, ob, _ = extract_v12_batch(
                cache, seg["g_me"], np.full(n, side), seg["tracker"], skill, h12, side_car,
                g_opp=seg["g_opp"], ready=seg["ready"])
            # the undelayed match state up to the segment (what the cached habits / skills start from)
            for t in range(pre_t, seg_s):
                pre.update(pre_dl.push(frames[t]), side)
            pre_t = seg_s
            dl = Delay(delay, side, delay_min if delay_min != delay else None,
                       seed=seed if delay_min != delay else None, expose_opp_cards=True)
            tr = FrameTracker(v12=True)
            tr.inherit_match(pre)
            for k, t in enumerate(range(seg_s, seg_e)):
                v = dl.push(frames[t], exts[t])
                tr.update(v, side)
                s = features(v, side, "cpu", 12, tracker=tr, ext=dl.view_ext)
                assert torch.allclose(s[0], num[k:k + 1], atol=1e-6, rtol=0), (side, r, k, torch.nonzero(
                    (s[0] - num[k:k + 1]).abs() > 1e-6)[:5].tolist())
                assert torch.equal(s[1], a[k:k + 1]), (side, r, k)
                assert torch.equal(s[2], c[k:k + 1]) and torch.equal(s[3], wt[k:k + 1]), (side, r, k)
                o_live, o_cache = s[4][0], obj[ob == k]
                assert o_live.shape == o_cache.shape and torch.allclose(o_live, o_cache, atol=1e-6, rtol=0), (side, r, k)
                checked["rows"] += 1
                checked["lagged"] += int(dl.lag > 0 and seg["ready"][k])
                checked["enemy_obj"] += sum(o.owner != side for o in v.objects)
                checked["live_threat"] += int((o_live[:, 43] > 0).sum()) if len(o_live) else 0
                checked["tail"] += int((s[0][0, -55:] != 0).any())
    assert checked["rows"] > 500 and checked["lagged"] > 400 and checked["enemy_obj"] > 0, checked
    assert checked["live_threat"] > 0 and checked["tail"] > 0, checked
