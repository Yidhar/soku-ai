"""Auxiliary opponent-prediction head (`train_ppo --opp-pred-coef`): class map, labels, the optional head,
checkpoint loading and the PPO auxiliary loss. Pure Python: the game is replaced by a scripted match."""
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from soku_ai import evaluation, policy, protocol as w, rollout, train_ppo
from soku_ai.env import is_active_match_state, is_true_round_start
from soku_ai.model import HOLD_DURATIONS_V8, SokuActorCritic, checkpoint_opp_pred, features
from soku_ai.opp_pred import (
    CLASS_NAMES,
    HORIZON,
    N_CLASSES,
    action_class,
    opp_pred_labels,
    opp_pred_terms,
    opp_pred_tick,
)
from soku_ai.policy import log_prob
from soku_ai.ppo import parameter_groups, update
from soku_ai.rewards import Event
from soku_ai.train_bc import collate

ROOT = Path(__file__).resolve().parents[1]
FV, D = 10, 32
HEAD_KEYS = ("opp_pred.0.weight", "opp_pred.0.bias", "opp_pred.2.weight", "opp_pred.2.bias")
OPP_ACTIONS = (0, 4, 7, 200, 201, 205, 150, 60, 181, 300, 400, 500, 600)  # every class (class 0 twice)


def _frame(seq, *, opp_action=0, ms=2, wins=0, opp_hp=9000, me_hp=9000):
    return w.Frame(
        seq=seq, weather=0, scene_id=5, match_state=ms, p1_wins=wins,
        players=(
            w.Fighter(x=400.0, face=1, character=5, action=seq % 3, hp=me_hp),
            w.Fighter(x=800.0, face=-1, character=15, action=opp_action, hp=opp_hp),
        ),
    )


def _spec_labels(frames, side, episodes=None):
    """The specification, written directly on the true frames."""
    out = []
    for t, f in enumerate(frames):
        j = t + HORIZON
        ok = (
            j < len(frames)
            and f.match_state == 2 and frames[j].match_state == 2
            and f.p1_wins + f.p2_wins == frames[j].p1_wins + frames[j].p2_wins
            and all(p.hp > 0 for p in f.players)
            and (episodes is None or episodes[t] == episodes[j])
        )
        out.append(action_class(frames[j].players[1 - side].action) if ok else -1)
    return out


def _config(**extra):
    return dict(
        wire_version=w.VERSION, feature_version=FV, ego_dir=True, character=5, delay=4, delay_min=1, d=D,
        intent_loss_weights=[1.0] * 8, hold_durations=list(HOLD_DURATIONS_V8), infer_elo=2000.0, **extra,
    )


# ---------------------------------------------------------------------------------------------------
# 1. Class map and labels
# ---------------------------------------------------------------------------------------------------

def test_class_map_is_the_offline_experiments():
    spec = importlib.util.spec_from_file_location("opp_model_common", ROOT / "scripts" / "opp_model" / "common.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    assert [action_class(a) for a in range(800)] == [common.action_class(a) for a in range(800)]
    assert (N_CLASSES, CLASS_NAMES, HORIZON) == (common.N_CLASSES, common.CLASS_NAMES, common.HORIZON)
    assert (N_CLASSES, len(CLASS_NAMES), HORIZON) == (12, 12, 15)
    assert {action_class(a) for a in range(800)} == set(range(N_CLASSES))
    assert sorted({action_class(a) for a in OPP_ACTIONS}) == list(range(N_CLASSES))


def test_labels_on_a_synthetic_sequence():
    act = [OPP_ACTIONS[(i // 4) % len(OPP_ACTIONS)] for i in range(100)]
    frames = (
        [_frame(i + 1, opp_action=act[i], ms=1) for i in range(10)]                         # 0..9 intro, not fought
        + [_frame(i + 1, opp_action=act[i]) for i in range(10, 40)]                         # 10..39 round 1
        + [_frame(i + 1, opp_action=act[i], ms=3, wins=1, opp_hp=0) for i in range(40, 45)]  # 40..44 KO
        + [_frame(i + 1, opp_action=act[i], ms=1, wins=1) for i in range(45, 50)]           # 45..49 intro
        + [_frame(i + 1, opp_action=act[i], wins=1, opp_hp=0 if i == 70 else 9000) for i in range(50, 100)]
    )
    label, cur = opp_pred_labels([opp_pred_tick(f, 0) for f in frames])
    assert label.dtype == cur.dtype == np.int8 and label.shape == cur.shape == (100,)
    assert cur.tolist() == [action_class(a) for a in act]
    assert label.tolist() == _spec_labels(frames, 0)

    future = [action_class(a) for a in act[HORIZON:]]
    assert (label[:10] == -1).all()                          # frame t is not a fought frame
    assert label[10:25].tolist() == future[10:25]            # the normal case
    assert (label[10:25] != cur[10:25]).all()                # (here the opponent always changes class in between)
    assert (label[25:35] == -1).all()                        # frame t+15 is a KO / intro frame
    assert frames[35].match_state == frames[35 + HORIZON].match_state == 2
    assert (label[35:40] == -1).all()                        # both fought, but the round changed in between
    assert (label[40:50] == -1).all()
    assert label[50:70].tolist() == future[50:70] and label[71:85].tolist() == future[71:85]
    assert label[70] == -1                                   # a player is dead at t
    assert label[70 - HORIZON] == action_class(act[70])      # ... which does not mask the frames looking at t
    assert (label[85:] == -1).all()                          # the future of the last 15 ticks is unknown

    # Seen from the other side the opponent is player 0.
    label1, cur1 = opp_pred_labels([opp_pred_tick(f, 1) for f in frames])
    assert cur1.tolist() == [action_class(f.players[0].action) for f in frames]
    assert label1.tolist() == _spec_labels(frames, 1)

    # A new match (episode) inside the window masks the label even when the round counters agree.
    fought = [_frame(i + 1, opp_action=act[i]) for i in range(40)]
    episodes = [0] * 20 + [1] * 20
    label2, _ = opp_pred_labels([opp_pred_tick(f, 0, e) for f, e in zip(fought, episodes)])
    assert label2.tolist() == _spec_labels(fought, 0, episodes)
    assert (label2[:5] >= 0).all() and (label2[5:20] == -1).all() and (label2[20:25] >= 0).all()
    assert (label2[25:] == -1).all()
    # A shorter sequence than the horizon has no label at all.
    assert opp_pred_labels([opp_pred_tick(f, 0) for f in fought[:HORIZON]])[0].tolist() == [-1] * HORIZON


# ---------------------------------------------------------------------------------------------------
# 2. The optional head and checkpoint loading
# ---------------------------------------------------------------------------------------------------

def test_network_without_head_is_unchanged_and_head_is_extra():
    torch.manual_seed(3)
    plain = SokuActorCritic(D, FV)
    torch.manual_seed(3)
    off = SokuActorCritic(D, FV, 0)
    torch.manual_seed(3)
    head = SokuActorCritic(D, FV, N_CLASSES)
    sd, sd_head = plain.state_dict(), head.state_dict()

    # The parameter layout of a v10 d=32 network as it was before the head existed.
    layout = "\n".join(f"{k}:{tuple(v.shape)}" for k, v in sd.items())
    assert len(sd) == 79 and sum(p.numel() for p in plain.parameters()) == 143484
    assert hashlib.sha256(layout.encode()).hexdigest().startswith("d20f01d0e17b60d2")
    assert plain.opp_pred is None and off.opp_pred is None
    assert list(off.state_dict()) == list(sd) and not any(k.startswith("opp_pred") for k in sd)

    assert list(sd_head) == [*sd, *HEAD_KEYS]
    assert [tuple(sd_head[k].shape) for k in HEAD_KEYS] == [(128, 2 * D), (128,), (N_CLASSES, 128), (N_CLASSES,)]
    # The head is created last: with the same seed the rest of the network is initialised as before.
    assert all(torch.equal(sd[k], sd_head[k]) for k in sd)
    assert all(torch.equal(sd[k], v) for k, v in off.state_dict().items())

    # Same outputs, and the head reads the features the policy heads read.
    x = features(_frame(1, opp_action=300), 0, "cpu", FV)
    elo, style = torch.tensor([2000.0]), torch.tensor([0])
    with torch.no_grad():
        (heads_a, v_a, h_a), (heads_b, v_b, h_b) = plain(x, x, elo, style), head(x, x, elo, style)
        assert all(torch.equal(p, q) for p, q in zip(heads_a, heads_b)) and torch.equal(v_a, v_b) and torch.equal(h_a, h_b)
        _, feat = head.actor_step(head.encode_actor(x), elo, style)
        assert head.opp_pred(feat).shape == (1, N_CLASSES)
    # An old-style network (v4: the heads read the GRU state only) gets a head of the matching width.
    assert SokuActorCritic(16, 4, N_CLASSES).opp_pred[0].in_features == 16


def test_checkpoints_with_and_without_head_load(tmp_path):
    torch.manual_seed(4)
    net = SokuActorCritic(D, FV, N_CLASSES).eval()
    full = net.state_dict()
    plain_sd = {k: v for k, v in full.items() if k not in HEAD_KEYS}
    with_head, without = tmp_path / "with_head.pt", tmp_path / "without.pt"
    torch.save(dict(config=_config(opp_pred={"horizon": HORIZON, "classes": N_CLASSES}), model_state_dict=full,
                    training={"updates": 1}), with_head)
    torch.save(dict(config=_config(), model_state_dict=plain_sd, training={"updates": 1}), without)

    a, _, ck_a = policy.load_policy(with_head)
    b, _, ck_b = policy.load_policy(without)
    assert (checkpoint_opp_pred(ck_a), checkpoint_opp_pred(ck_b)) == (N_CLASSES, 0)
    assert a.opp_pred is not None and b.opp_pred is None
    assert list(a.state_dict()) == list(full) and all(torch.equal(v, full[k]) for k, v in a.state_dict().items())
    assert list(b.state_dict()) == list(plain_sd)

    # Inference ignores the head: the live predictor decides the same from both files.
    f = _frame(1, opp_action=300)
    seen = []
    for path in (with_head, without):
        ck = policy.read_inference_checkpoint(path)
        predict = policy.make_predictor(ck)
        torch.manual_seed(11)
        action, (h, _) = predict(f, 0, None)
        seen.append((action, h))
    assert seen[0][0] == seen[1][0] and torch.equal(seen[0][1], seen[1][1])

    # Requesting the head on a network loaded without one: a fresh head, everything else untouched.
    b.add_opp_pred(N_CLASSES)
    after = b.state_dict()
    assert list(after) == list(full) and all(torch.equal(after[k], v) for k, v in plain_sd.items())
    assert not torch.equal(after["opp_pred.0.weight"], full["opp_pred.0.weight"])

    # The presence of the head follows the config; a state dict that disagrees with it is refused.
    bad = tmp_path / "bad.pt"
    torch.save(dict(config=_config(opp_pred={"horizon": HORIZON, "classes": N_CLASSES}), model_state_dict=plain_sd), bad)
    with pytest.raises(RuntimeError, match="opp_pred"):
        policy.load_policy(bad)
    torch.save(dict(config=_config(), model_state_dict=full), bad)
    with pytest.raises(RuntimeError, match="opp_pred"):
        policy.load_policy(bad)


# ---------------------------------------------------------------------------------------------------
# 3. The auxiliary loss
# ---------------------------------------------------------------------------------------------------

def test_opp_pred_terms_counts_and_mask():
    logits = torch.zeros((5, N_CLASSES), requires_grad=True)
    with torch.no_grad():
        logits[0, 3] = logits[1, 4] = logits[2, 5] = logits[4, 7] = 5.0
    label = torch.tensor([3, 9, 5, -1, -1])
    cur = torch.tensor([3, 4, 2, 0, 0])
    loss, n, hits, n_change, hits_change = opp_pred_terms(logits, label, cur)
    assert (n, hits, n_change, hits_change) == (3, 2, 2, 1)
    expected = torch.nn.functional.cross_entropy(logits[:3], label[:3])
    assert torch.equal(loss, expected)
    loss.backward()
    assert logits.grad[3:].abs().sum() == 0 and logits.grad[:3].abs().sum() > 0
    # No valid label: a zero that still backpropagates (to zero gradients).
    zero, *counts = opp_pred_terms(logits, torch.full((5,), -1), cur)
    assert zero.item() == 0.0 and counts == [0, 0, 0, 0] and zero.requires_grad


def _roll(net, n=32, *, zero_advantage=False, seed=5):
    """A synthetic single-worker rollout of n independent frames (every tick is a boundary)."""
    frames = [_frame(t + 1, opp_action=OPP_ACTIONS[(t // 2) % len(OPP_ACTIONS)]) for t in range(n)]
    cols = collate([features(f, 0, "cpu", FV) for f in frames])
    g = torch.Generator().manual_seed(seed)
    acts = torch.stack((
        torch.randint(0, 9, (n,), generator=g), torch.randint(0, 64, (n,), generator=g),
        torch.zeros(n, dtype=torch.long), torch.randint(0, 4, (n,), generator=g),
    ), dim=1)
    with torch.no_grad():
        enc = net.encode_actor(cols)
        h = net.gru(net.gru_input(enc, torch.full((n,), 2000.0), torch.zeros(n, dtype=torch.long), torch.ones(n)))
        feat = net.policy_features(enc, h)
        heads = (*net.actor_heads(feat), net.hold_logits(feat, acts[:, 0], acts[:, 1]))
        value = net.critic_value(h, net.encode_critic(cols)).flatten()
        prior = torch.cat(heads, dim=1)
        prior[:, :9] += torch.randn((n, 9), generator=g)
    label, cur = opp_pred_labels([opp_pred_tick(f, 0) for f in frames])
    return dict(
        actor=[c.numpy() for c in cols],
        critic=[c.numpy() for c in cols],
        hidden=np.zeros((n, D), dtype=np.float32),
        action=acts.numpy(),
        old=log_prob(heads, acts, v8_mode=True).numpy(),
        prior=prior.numpy(),
        value=value.tolist(),
        reward=value.tolist() if zero_advantage else torch.randn(n, generator=g).tolist(),
        done=[True] * n,
        active=[True] * n,
        alive=[True] * n,
        threat=[False] * n,
        bootstrap=0.0,
        opp_pred_label=label,
        opp_pred_cur=cur,
    )


def _without_labels(roll):
    return {k: v for k, v in roll.items() if not k.startswith("opp_pred")}


KW = dict(chunk=8, batch_chunks=2, epochs=2)


def test_coefficient_zero_is_exactly_the_old_update():
    torch.manual_seed(21)
    old_net = SokuActorCritic(D, FV)
    new_net = copy.deepcopy(old_net)
    new_net.add_opp_pred(N_CLASSES)
    head_before = [p.detach().clone() for p in new_net.opp_pred.parameters()]
    roll = _roll(old_net)
    assert (roll["opp_pred_label"] >= 0).sum() == 32 - HORIZON

    # Old call: no head, no labels, no argument. New call: head and labels present, coefficient 0.
    torch.manual_seed(77)
    old = update(old_net, torch.ones(8), torch.optim.SGD(old_net.parameters(), lr=0.1), [_without_labels(roll)], **KW)
    torch.manual_seed(77)
    new = update(new_net, torch.ones(8), torch.optim.SGD(new_net.parameters(), lr=0.1), [roll], opp_pred_coef=0.0, **KW)
    assert old == new and not any(k.startswith("opp_pred") for k in new)
    assert old["policy_loss"] != 0 and old["kl"] > 0 and old["actor_grad_norm"] > 0
    # One SGD step per minibatch from identical weights: equal parameters <=> equal total-loss gradients.
    new_sd = new_net.state_dict()
    assert all(torch.equal(v, new_sd[k]) for k, v in old_net.state_dict().items())
    assert all(torch.equal(p, q) for p, q in zip(new_net.opp_pred.parameters(), head_before))

    # The coefficient is only usable with the head and the labels.
    with pytest.raises(ValueError, match="opp_pred"):
        update(old_net, torch.ones(8), torch.optim.SGD(old_net.parameters(), lr=0.1), [roll], opp_pred_coef=0.5, **KW)
    with pytest.raises(ValueError, match="opp_pred"):
        update(new_net, torch.ones(8), torch.optim.SGD(new_net.parameters(), lr=0.1), [_without_labels(roll)],
               opp_pred_coef=0.5, **KW)


def test_auxiliary_loss_trains_head_and_backbone_and_decreases():
    torch.manual_seed(22)
    net = SokuActorCritic(D, FV, N_CLASSES)
    # Zero advantage, no KL / entropy term: the only actor-side gradient left is the auxiliary one.
    roll = _roll(net, zero_advantage=True)
    kw = dict(KW, kl_coef=0.0, entropy_coef=0.0)
    actor_params, _ = parameter_groups(net)
    backbone = [p for p in actor_params if all(p is not q for q in net.opp_pred.parameters())]

    ref = copy.deepcopy(net)
    ref_backbone = [p for p in parameter_groups(ref)[0] if all(p is not q for q in ref.opp_pred.parameters())]
    start = [p.detach().clone() for p in ref_backbone]
    update(ref, torch.ones(8), torch.optim.SGD(ref.parameters(), lr=0.1), [roll], **kw)
    assert all(torch.equal(p, q) for p, q in zip(ref_backbone, start))        # coefficient 0: actor untouched

    # critic-only warm-up: the task is measured but neither the head nor the actor is trained
    warm = copy.deepcopy(net)
    warm_actor = [p.detach().clone() for p in parameter_groups(warm)[0]]
    m = update(warm, torch.ones(8), torch.optim.SGD(warm.parameters(), lr=0.1), [roll], opp_pred_coef=1.0,
               critic_only=True, **kw)
    assert all(torch.equal(p, q) for p, q in zip(parameter_groups(warm)[0], warm_actor))
    assert m["opp_pred_n"] == 32 - HORIZON and m["opp_pred_loss"] > 0 and m["critic_only"] is True

    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    first = update(net, torch.ones(8), opt, [roll], opp_pred_coef=1.0, **kw)
    assert set(first) >= {"opp_pred_loss", "opp_pred_acc", "opp_pred_acc_change", "opp_pred_n"}
    assert first["opp_pred_n"] == 32 - HORIZON and first["actor_grad_norm"] > 0
    assert 0.0 <= first["opp_pred_acc_change"] <= 1.0 and 0.0 <= first["opp_pred_acc"] <= 1.0
    # The gradient reaches the shared actor backbone (encoder and GRU), not only the head.
    moved = {id(p) for p, q in zip(backbone, start) if not torch.equal(p, q)}
    assert id(net.actor.query[0].weight) in moved and id(net.gru.weight_ih) in moved
    for _ in range(40):
        last = update(net, torch.ones(8), opt, [roll], opp_pred_coef=1.0, **kw)
    assert last["opp_pred_loss"] < 0.5 * first["opp_pred_loss"]
    assert last["opp_pred_acc"] > first["opp_pred_acc"] and last["opp_pred_acc"] > 0.8
    json.dumps(last, allow_nan=False)


# ---------------------------------------------------------------------------------------------------
# 4. Rollout workers and the training loop (scripted game instead of the native one)
# ---------------------------------------------------------------------------------------------------

def _match():
    """True frames of a scripted BO3 that player 1 wins 2-0; per round: 3 intro, 32 fought and 2 KO frames."""
    frames = []
    for rnd in (0, 1):
        frames += [_frame(len(frames) + i + 1, ms=1, wins=rnd) for i in range(3)]
        frames += [
            _frame(len(frames) + i + 1, opp_action=OPP_ACTIONS[(i // 3 + rnd) % len(OPP_ACTIONS)], wins=rnd)
            for i in range(32)
        ]
        frames.append(_frame(len(frames) + 1, ms=3, wins=rnd, opp_hp=0))
        frames.append(_frame(len(frames) + 1, ms=3, wins=rnd + 1, opp_hp=0))
    return frames


MATCH = _match()


class ScriptedGame:
    """Stands in for HeadlessBattleEnv: replays MATCH, one frame per step, whatever the players press."""

    def __init__(self, mode, **kw):
        self.mode = mode
        self.chars = (kw.get("p1_char", 5), kw.get("p2_char", 15))
        self.difficulty = kw.get("difficulty", 3)
        self.proc = SimpleNamespace(pid=4242, poll=lambda: 0)
        self.done = True
        self.steps = self.idx = 0

    def _views(self, f):
        return (f, f) if self.mode == "selfplay" else f

    def reset(self):
        self.done = False
        self.steps = self.idx = 0
        return self._views(MATCH[0]), {"critic": MATCH[0]}

    def step(self, cmd):
        prev = MATCH[self.idx]
        self.idx += 1
        self.steps += 1
        cur = MATCH[self.idx]
        term = cur.p1_wins == 2
        self.done = term
        e = Event(active_decision=True, result=int(cur.match_state == 3 and prev.match_state == 2), hp=9000)
        start = is_true_round_start(prev, cur)
        reward = (0.1, -0.1) if self.mode == "selfplay" else 0.1
        return self._views(cur), reward, term, False, dict(
            critic=cur, events=[e], round_change=start, true_round_start=start,
            active_match_state=is_active_match_state(cur),
        )

    def close(self):
        self.done = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _save(path, net, **extra):
    torch.save(dict(config=_config(), model_state_dict=net.state_dict(), **extra), path)
    return path


def test_rollout_attaches_labels_only_on_request(tmp_path, monkeypatch):
    torch.manual_seed(31)
    bc = _save(tmp_path / "bc.pt", SokuActorCritic(D, FV).eval())
    monkeypatch.setattr(rollout, "HeadlessBattleEnv", ScriptedGame)
    plan = dict(dual=False, p1_char=5, opponents=(15,), difficulty=3, aggressive=False, reward_profile="clean_v9")
    steps = 100                                   # a full match (73 ticks) and the start of the next one
    assert len(MATCH) == 74

    outs = []
    for extra in ({}, {"opp_pred": HORIZON}):
        s = rollout.Sampler(0, str(bc), seed=9, hoist_critic_anchor=True, anchor_fv=FV)
        torch.manual_seed(13)
        outs.append(s.collect(str(bc), steps, {**plan, **extra}))
        s.close()
    off, on = outs
    assert not any(k.startswith("opp_pred") for k in off)
    assert set(on) - set(off) == {"opp_pred_label", "opp_pred_cur"}
    # Asking for the labels changes nothing else in what the worker returns.
    assert np.array_equal(off["action"], on["action"]) and np.array_equal(off["old"], on["old"])
    assert off["done"] == on["done"] and off["reward"] == on["reward"] and off["alive"] == on["alive"]

    label, cur = on["opp_pred_label"], on["opp_pred_cur"]
    assert label.dtype == cur.dtype == np.int8 and label.shape == cur.shape == (steps,)
    ticks = [MATCH[t % 73] for t in range(steps)]              # the true frame of every tick
    episodes = [t // 73 for t in range(steps)]
    assert cur.tolist() == [action_class(f.players[1].action) for f in ticks]
    assert label.tolist() == _spec_labels(ticks, 0, episodes)
    valid = label >= 0
    # per round 32 fought frames -> 17 labels; the second match is cut by the end of the rollout
    assert valid[:73].sum() == 2 * (32 - HORIZON) and valid.sum() > valid[:73].sum()
    assert (label[steps - HORIZON:] == -1).all() and (label[valid] != cur[valid]).any()
    assert not valid[np.array(on["alive"]) == 0].any()


def _train(out, init, *extra, updates=1):
    return train_ppo.train(train_ppo.parser().parse_args([
        "--out-dir", str(out), "--init-from", str(init), "--updates", str(updates), *extra,
    ]))


def _first_run_args(bc, eval_every=0):
    return [
        "--kl-anchor", str(bc), "--allow-failed-bc-gate", "--schedule", "league", "--com-fraction", "0.5",
        "--p1-char", "5", "--opponents", "15", "--workers", "2", "--rollout-steps", "64", "--chunk", "8",
        "--batch-chunks", "4", "--epochs", "1", "--train-threads", "1", "--eval-every", str(eval_every),
        "--eval-com-opponents", "15", "--eval-matches", "1", "--probe-bundle", "none", "--no-auto-stop",
        "--reward-profile", "clean_v9", "--lr", "1e-3",
    ]


def _rows(out):
    return [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf8").splitlines()]


def _steps(ck, group):
    """Adam step counts of one saved optimizer group's parameters."""
    opt = ck["optimizer"]
    return sorted({int(opt["state"][i]["step"]) for i in opt["param_groups"][group]["params"] if i in opt["state"]})


def test_training_loop_creates_keeps_and_trains_the_head(tmp_path, monkeypatch):
    torch.manual_seed(41)
    bc = _save(tmp_path / "bc.pt", SokuActorCritic(D, FV).eval())
    plain_keys = list(SokuActorCritic(D, FV).state_dict())
    monkeypatch.setattr(rollout, "HeadlessBattleEnv", ScriptedGame)
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", ScriptedGame)
    monkeypatch.setattr(train_ppo, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)
    plans = []
    real_collect = train_ppo.collect

    def spy_collect(path, steps, plan):
        plans.append(plan)
        return real_collect(path, steps, plan)

    monkeypatch.setattr(train_ppo, "collect", spy_collect)
    opp_keys = {"opp_pred_loss", "opp_pred_acc", "opp_pred_acc_change", "opp_pred_n"}

    # A. Default (coefficient 0): no head, no labels, nothing about the feature anywhere.
    off = tmp_path / "off"
    _train(off, bc, *_first_run_args(bc))
    ck = torch.load(off / "latest.pt", map_location="cpu", weights_only=True)
    assert "opp_pred" not in ck["config"] and "opp_pred_coef" not in ck["training"]["settings"]
    assert list(ck["model_state_dict"]) == plain_keys and len(ck["optimizer"]["param_groups"]) == 2
    assert not any(k.startswith("opp_pred") for k in _rows(off)[0])
    assert all("opp_pred" not in p for p in plans) and {p["dual"] for p in plans} == {False, True}

    # B. Switching the feature on in that run: a fresh head, the Adam state of everything else is kept.
    plans.clear()
    _train(off, off / "latest.pt", "--opp-pred-coef", "0.5")
    ck_b = torch.load(off / "latest.pt", map_location="cpu", weights_only=True)
    assert ck_b["config"]["opp_pred"] == {"horizon": HORIZON, "classes": N_CLASSES}
    assert ck_b["training"]["settings"]["opp_pred_coef"] == 0.5
    assert list(ck_b["model_state_dict"]) == [*plain_keys, *HEAD_KEYS]
    assert [g["lr"] for g in ck_b["optimizer"]["param_groups"]] == [1e-3, 5e-4, 1e-3]
    # 4 minibatches per update: the actor's Adam state continues, the head's starts now (a minibatch
    # without a valid label does not step the head).
    assert _steps(ck, 0) == [4] and _steps(ck_b, 0) == [8] and 1 <= _steps(ck_b, 2)[0] <= 4
    assert all(p["opp_pred"] == HORIZON for p in plans)
    row = _rows(off)[1]
    assert opp_keys <= set(row) and row["opp_pred_n"] > 0 and row["opp_pred_loss"] > 0

    # C. From a checkpoint without the head, feature on from the start (and validating every update, so the
    #    rollout workers and evaluation.py both load checkpoints that have the head); resuming keeps head
    #    and coefficient.
    on = tmp_path / "on"
    _train(on, bc, *_first_run_args(bc, eval_every=1), "--opp-pred-coef", "0.5", updates=2)
    ck_1 = torch.load(on / "latest.pt", map_location="cpu", weights_only=True)
    assert ck_1["config"]["opp_pred"] == {"horizon": HORIZON, "classes": N_CLASSES}
    assert len(ck_1["optimizer"]["param_groups"]) == 3 and 1 <= _steps(ck_1, 2)[0] <= 8
    plans.clear()
    _train(on, on / "latest.pt")                                  # no flag: inherited from the run
    ck_2 = torch.load(on / "latest.pt", map_location="cpu", weights_only=True)
    assert ck_2["training"]["settings"]["opp_pred_coef"] == 0.5 and ck_2["training"]["updates"] == 3
    assert ck_2["config"]["opp_pred"] == ck_1["config"]["opp_pred"] and _steps(ck_2, 2)[0] > _steps(ck_1, 2)[0]
    assert all(p["opp_pred"] == HORIZON for p in plans)
    assert not torch.equal(ck_2["model_state_dict"]["opp_pred.2.weight"], ck_1["model_state_dict"]["opp_pred.2.weight"])
    rows = _rows(on)
    assert len(rows) == 3 and all(opp_keys <= set(r) and r["opp_pred_n"] > 0 for r in rows)
    assert all(r["validation_com_win_rate"] == 1.0 for r in rows) and len(list(on.glob("validation_*.json"))) == 3

    # The trained checkpoint loads in the inference code (which ignores the head).
    net, _, loaded = policy.load_policy(on / "latest.pt")
    assert net.opp_pred is not None and checkpoint_opp_pred(loaded) == N_CLASSES
    predict = policy.make_predictor(policy.read_inference_checkpoint(on / "latest.pt"))
    action, _ = predict(MATCH[5], 0, None)
    assert len(action) == 4

    # D. Resuming with the coefficient explicitly 0: the head stays in the checkpoint but is no longer trained.
    _train(on, on / "latest.pt", "--opp-pred-coef", "0")
    ck_3 = torch.load(on / "latest.pt", map_location="cpu", weights_only=True)
    assert ck_3["config"]["opp_pred"] == ck_1["config"]["opp_pred"]
    assert "opp_pred_coef" not in ck_3["training"]["settings"]
    assert all(torch.equal(ck_3["model_state_dict"][k], ck_2["model_state_dict"][k]) for k in HEAD_KEYS)
    assert not any(k.startswith("opp_pred") for k in _rows(on)[3]) and _steps(ck_3, 2) == _steps(ck_2, 2)

    with pytest.raises(ValueError, match="invalid schedule, rollout, or optimizer arguments"):
        _train(tmp_path / "bad", bc, *_first_run_args(bc), "--opp-pred-coef", "-1")
