"""Evaluation speed-up (2026-12-12): the frozen single-graph v13 decision (soku_ai.eval_fast) keeps the action
semantics of the eager evaluation path.

* recorded states: per-frame action distributions (intent / direction / buttons / hold logits at the sampled prefix,
  GRU state) of the frozen graph equal the eager encode_actor + actor_step + ar_heads to float tolerance, at the PPO
  (1.0) and BC-opponent (0.6) temperatures;
* given the same uniforms the sampled actions are EXACTLY those of the eager logits (eval_fast.reference_decision),
  batch 1 and in cross-thread batches of any size / mix of nets (HubDecider), traced at any batch size;
* the sampler draws PPOAdapterV13.act's distribution (statistical check against torch.multinomial);
* eval_worker_jobs (fake env replaying recorded frames): every v13_infer mode builds the same environments (K and
  delay processes, decks, ext, difficulty), returns the same row layout, and fused / hub replay identical games for
  the same seed whatever the thread mix.
"""
import copy
import pickle
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from soku_ai import eval_fast as EF
from soku_ai import evaluation
from soku_ai import ppo_v13 as P13
from soku_ai.live_v13 import LiveV13

ROWS = Path("D:/tmp/v13/ref_live_rows.pkl")
ANCHOR = Path("D:/thsoku/soku-ai/data/v13/bc_v3_d8/final_calibrated_v3.pt")


def _need():
    if not ROWS.is_file() or not ANCHOR.is_file():
        pytest.skip("needs the recorded live frames and the v3 anchor")


_CACHE = {}


def _rows():
    if "rows" not in _CACHE:
        _CACHE["rows"] = pickle.load(open(ROWS, "rb"))
    return _CACHE["rows"]


def _net(perturb=0.0, seed=0):
    from soku_ai.policy import load_policy
    net, _, ck = load_policy(str(ANCHOR))
    net.requires_grad_(False)
    if perturb:
        net = copy.deepcopy(net)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn(p.shape, generator=g) * perturb * (p.std() if p.numel() > 1 else 1.0))
    return net, ck


def _flats(start, n, side=0, lag=3, K=2):
    """Packed actor rows of consecutive recorded fighting frames (one LiveV13 segment)."""
    rows = [r for r in _rows() if r[0].match_state == 2][start:start + n]
    lv = LiveV13(None)
    lv.new_segment()
    out = []
    for i, (f, e) in enumerate(rows):
        lv.push(f, e)
        pend = tuple(((i + q) % 3 - 1, (i // 2 + q) % 3 - 1, (i * 7 + q) % 64) for q in range(K))
        x = lv.features(side, lag, K, pend)
        out.append(P13.pack(x, P13.gru_extra(f, side, x["ext_ok"][0], K, min(lag, i))))
    return out


def _probs(dl, bl, il, hl, T):
    from soku_ai.batched_actor_v13 import _VALID
    return (F.softmax(dl / T, -1), torch.sigmoid(bl), F.softmax(il + _VALID, -1), F.softmax(hl / T, -1))


@pytest.mark.parametrize("T", [1.0, 0.6])
def test_frozen_decision_equals_the_eager_path_on_recorded_states(T):
    _need()
    net, _ = _net()
    flats = _flats(400, 120)
    gen = torch.Generator().manual_seed(5)
    h_f = h_e = None
    worst = 0.0
    for fa in flats:
        u = torch.rand(1, 30, generator=gen)
        x = torch.from_numpy(fa)
        temp = torch.tensor([[T]])
        hz = torch.zeros(1, net.cfg["d"]) if h_f is None else h_f
        out = EF.STEPS.run(net, x, hz, u, temp)
        h_new, ego = EF._rows([SimpleNamespace()], out)[0]
        heads_f = [t.float() for t in out[5:9]]
        # the old evaluation path: eager encode_actor + actor_step, the heads PPOAdapterV13.act scores (ar_heads)
        with torch.no_grad():
            h_e2, feat = net.actor_step(net.encode_actor([x]), h=h_e)
            ref = net.ar_heads(feat, torch.tensor([ego[2]]), torch.tensor([ego[0]]), torch.tensor([ego[1]]))
        assert torch.allclose(h_new, h_e2, atol=1e-5)
        for a, b in zip(heads_f, ref):
            assert torch.allclose(a, b.float(), atol=1e-4)
        for a, b in zip(_probs(*heads_f, T), _probs(*[r.float() for r in ref], T)):
            worst = max(worst, float((a - b).abs().max()))
        # exact action equality with the eager logits under the same uniforms
        _, ego_ref, _ = EF.reference_decision(net, fa, h_e, u, T)
        assert ego == ego_ref
        if ego[2] != 0:
            assert ego[0] == 0 and ego[3] == 0
        h_f = h_e = h_new
    assert worst < 2e-5


def test_hub_batches_mixed_nets_and_sizes_row_identically():
    _need()
    cand, _ = _net(perturb=0.02, seed=1)
    best, _ = _net()
    flats = {g: _flats(1000 + 300 * g, 30, side=g % 2) for g in range(6)}
    # reference: batch 1 (FusedDecider), traced at batch 1
    fused = EF.FusedDecider()
    ref = {}
    for g, fl in flats.items():
        net, T = (cand, 1.0) if g % 2 == 0 else (best, 0.6)
        gen, h, seq = EF.side_generator(7, g, g % 2), None, []
        for fa in fl:
            (h, ego), = fused.decide([EF.Request(net, fa, h, T, gen)])
            seq.append(ego)
        ref[g] = seq
    # six game threads on one hub: batches mix both nets and change size as threads finish
    hub = EF.HubDecider(max_wait=0.5)
    got = {}

    def game(g):
        hub.register()
        try:
            net, T = (cand, 1.0) if g % 2 == 0 else (best, 0.6)
            gen, h, seq = EF.side_generator(7, g, g % 2), None, []
            for fa in flats[g][:10 + 4 * g]:
                (h, ego), = hub.decide([EF.Request(net, fa, h, T, gen)])
                seq.append(ego)
            got[g] = seq
        finally:
            hub.unregister()
    ts = [threading.Thread(target=game, args=(g,)) for g in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert hub.stats["max_batch"] == 3 and hub.stats["rows"]                 # per net: 3 candidate + 3 best rows == sum(10 + 4 * g for g in range(6))
    for g in range(6):
        assert got[g] == ref[g][:len(got[g])]
    # a fresh net traced at batch 6 then run at batch 1
    fresh, _ = _net(perturb=0.01, seed=3)
    steps = EF.FrozenSteps()
    rows = [flats[g][3] for g in range(6)]
    x = torch.from_numpy(np.concatenate(rows))
    u = torch.rand(6, 30, generator=torch.Generator().manual_seed(2))
    big = steps.run(fresh, x, torch.zeros(6, fresh.cfg["d"]), u, torch.ones(6, 1))
    for i in range(6):
        one = steps.run(fresh, x[i:i + 1], torch.zeros(1, fresh.cfg["d"]), u[i:i + 1], torch.ones(1, 1))
        assert [int(t[0]) for t in one[1:5]] == [int(t[i]) for t in big[1:5]]
        assert torch.allclose(one[0], big[0][i:i + 1], atol=1e-5)


def test_sampler_draws_the_act_distribution():
    _need()
    net, _ = _net()
    fa = _flats(2000, 1)[0]
    n = 4000
    for T in (1.0, 0.6):
        gen = torch.Generator().manual_seed(11)
        fused = EF.FusedDecider()
        a = [fused.decide([EF.Request(net, fa, None, T, gen)])[0][1] for _ in range(n)]
        torch.manual_seed(12)
        with torch.no_grad():
            _, feat = net.actor_step(net.encode_actor([torch.from_numpy(fa)]))
            b = [net.act(feat, 1, temperature=T)[0] for _ in range(n)]
        for k in range(4):                           # marginals of direction, buttons, intent, hold
            ca = np.bincount([x[k] for x in a], minlength=64) / n
            cb = np.bincount([x[k] for x in b], minlength=64) / n
            assert 0.5 * np.abs(ca - cb).sum() < 0.04, (T, k)


# --------------------------------------------------------------------------- eval_worker_jobs on a fake env
def _match_frames():
    """Two rounds that player 1 wins 2-0 from recorded true frames (seq renumbered): 2 intro, 40 fought, 2 KO each."""
    rows = [r for r in _rows() if r[0].match_state == 2]
    out = []
    for rnd, start in ((0, 3000), (1, 5000)):
        src = rows[start:start + 44]
        for i, (f, e) in enumerate(src):
            ms = 1 if i < 2 else (2 if i < 42 else 3)
            wins = rnd + (1 if i == 43 else 0)
            out.append((replace(f, seq=len(out) + 1, match_state=ms, p1_wins=wins, p2_wins=0), e))
    return out


class FakeV13Env:
    """HeadlessBattleEnv stand-in: replays _match_frames whatever the players do, with real env.Delay buffers and
    InputDelay queues that hold the keys the players actually sent (so features depend on the sampled actions)."""
    made = []

    def __init__(self, mode, **kw):
        from soku_ai.env import validate_delay  # noqa: F401  (same argument checks as the real env below)
        self.mode, self.kw = mode, kw
        FakeV13Env.made.append((mode, dict(kw)))
        self.proc = SimpleNamespace(pid=4242, poll=lambda: 0)
        self.sent = []
        self.sides = range(2 if mode == "selfplay" else 1)

    def _round(self):
        from soku_ai.env import Delay, InputDelay
        self.buffers = [Delay(4, i, 4) for i in self.sides]
        self.pending = [InputDelay(int(self.kw.get(f"p{i + 1}_input_delay", 0))) for i in self.sides]

    def input_delay_now(self, i=0):
        return len(self.pending[i].q)

    def pending_keys(self, i=0):
        return tuple(self.pending[i].q)

    def _views(self, f, e):
        v = [b.push(f, e) for b in self.buffers]
        return tuple(v) if self.mode == "selfplay" else v[0]

    def reset(self):
        self.frames = _match_frames()
        self.i = 0
        self._round()
        f, e = self.frames[0]
        return self._views(f, e), {"critic": f, "ext_now": e}

    def step(self, cmd):
        from soku_ai.env import DIR, is_true_round_start
        from soku_ai.rewards import Event
        cmds = cmd if self.mode == "selfplay" else (cmd,)
        self.sent.append(tuple(tuple(c) for c in cmds))
        for i in self.sides:
            d, packed = cmds[i][0], cmds[i][1]
            self.pending[i].push((DIR[d][0], DIR[d][1], packed & 0x3F))
        prev = self.frames[self.i][0]
        self.i += 1
        cur, e = self.frames[self.i]
        start = is_true_round_start(prev, cur)
        if start:
            self._round()
        ev = Event(active_decision=True, result=int(cur.match_state == 3 and prev.match_state == 2), hp=9000)
        term = cur.p1_wins == 2
        return self._views(cur, e), 0.0, term, False, dict(critic=cur, ext_now=e, events=[ev], round_change=start,
                                                           true_round_start=start)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _ckpts(tmp_path):
    """Candidate (a PPO checkpoint: T 1.0) and best (the BC anchor: T 0.6)."""
    cand, ck = _net(perturb=0.02, seed=4)
    p1 = tmp_path / "cand.pt"
    torch.save(dict(config=ck["config"], model_state_dict=cand.state_dict(), training=dict(settings={}, slim=True)), p1)
    return str(p1), str(ANCHOR)


def test_eval_worker_jobs_modes_share_the_game_semantics(tmp_path, monkeypatch):
    _need()
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", FakeV13Env)
    sent = {}
    real_init = FakeV13Env.__init__

    def init(self, mode, **kw):
        real_init(self, mode, **kw)
        sent.setdefault(threading.get_ident(), []).append(self.sent)
    monkeypatch.setattr(FakeV13Env, "__init__", init)
    p1, p2 = _ckpts(tmp_path)
    jobs = [(0, "neural", 5, p2, dict(p1_char=18, target_char=5, p1_k=2, p2_k=2, tag="h2h", p1_kproc=True)),
            (1, "neural", 5, p2, dict(p1_char=18, target_char=5, p1_k=0, p2_k=0, tag="h2h")),
            (2, "com", 15, None, dict(p1_char=18, p1_k=2, difficulty=2, tag="com"))]
    out, made = {}, {}
    for mode in ("eager", "fused"):
        FakeV13Env.made.clear()
        sent.clear()
        res = evaluation.eval_worker_jobs(p1, 0, jobs, 3, False, False, 7, v13_infer=mode)
        out[mode] = ([r for r, _, _ in res], [s for v in sent.values() for s in v])
        made[mode] = list(FakeV13Env.made)
    # the same environments: K, delay / K processes, decks, ext, difficulty per job
    assert made["eager"] == made["fused"]
    assert made["fused"][0][1]["p1_input_delay"] == 2 and made["fused"][0][1]["p2_input_delay"] == 2
    assert made["fused"][0][1].get("p1_input_delay_process") is True and made["fused"][0][1]["ext"] is True
    assert made["fused"][2][0] == "vscom" and made["fused"][2][1]["difficulty"] == 2
    rows_e, rows_f = out["eager"][0], out["fused"][0]
    assert [set(r) for r in rows_e] == [set(r) for r in rows_f]
    assert [r["tag"] for r in rows_f] == ["h2h", "h2h", "com"] and {r["infer"] for r in rows_f} == {"fused"}
    assert [(r["score"], r["p1_k"], r["p2_k"], r["frames"]) for r in rows_e] == \
        [(r["score"], r["p1_k"], r["p2_k"], r["frames"]) for r in rows_f]
    # the same seed replays the same games: fused alone vs three game threads on one hub
    hub = EF.HubDecider(max_wait=0.5)
    hub_sent = {}
    cache = EF.NetCache()
    cache(p1), cache(p2)

    def thread(j):
        hub.register()
        try:
            res = evaluation.eval_worker_jobs(p1, 10 + j, [jobs[j]], 3, False, False, 7, v13_infer="hub",
                                              decider=hub, nets=cache)
            hub_sent[j] = (res[0][0], sent[threading.get_ident()][-1])
        finally:
            hub.unregister()
    sent.clear()
    ts = [threading.Thread(target=thread, args=(j,)) for j in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert hub.stats["max_batch"] >= 3
    for j in range(3):
        assert hub_sent[j][1] == out["fused"][1][j], j          # identical commands frame by frame
        assert hub_sent[j][0]["infer"] == "hub"


def test_air_frame_control_follows_each_sides_checkpoint(tmp_path, monkeypatch):
    """Gen 1 checkpoints (config v13.air_frame_control) play evaluation games with air-combo frame control on their
    own side, as in training; Gen 0 / the v3 anchor stay off. Same environment in every inference mode."""
    _need()
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", FakeV13Env)
    net, ck = _net(perturb=0.01, seed=6)
    gen1 = tmp_path / "gen1.pt"
    cfg = dict(ck["config"], v13={**(ck["config"].get("v13") or {}), "air_frame_control": True})
    torch.save(dict(config=cfg, model_state_dict=net.state_dict(), training=dict(settings={}, slim=True)), gen1)
    gen0 = tmp_path / "gen0.pt"
    torch.save(dict(config=ck["config"], model_state_dict=net.state_dict(), training=dict(settings={}, slim=True)),
               gen0)
    job = lambda rival: [(0, "neural", 5, str(rival), dict(p1_char=18, target_char=5, p1_k=0, p2_k=0))]
    cases = {(gen1, ANCHOR): (True, False), (gen0, gen1): (False, True), (gen0, ANCHOR): (False, False),
             (gen1, gen1): (True, True)}
    for (p1, p2), want in cases.items():
        for mode in ("eager", "fused", "hub"):
            FakeV13Env.made.clear()
            evaluation.eval_worker_jobs(str(p1), 0, job(p2), 3, False, False, 7, v13_infer=mode)
            kw = FakeV13Env.made[-1][1]
            assert (bool(kw.get("p1_air_frame_control")), bool(kw.get("p2_air_frame_control"))) == want, (p1, p2, mode)
    FakeV13Env.made.clear()                             # a COM game: only player 1's flag
    evaluation.eval_worker_jobs(str(gen1), 0, [(0, "com", 15, None, dict(p1_char=18))], 3, False, False, 7,
                                v13_infer="fused")
    kw = FakeV13Env.made[-1][1]
    assert kw.get("p1_air_frame_control") is True and "p2_air_frame_control" not in kw
