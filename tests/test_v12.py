"""Feature / model version 12 (soku_ai.model_v12): pure Python, no game is started.

Tests marked `needs_data` read the real project's data (raw wire cache, live shards, roster checkpoints) from
SOKU_AI_ROOT (default D:/thsoku/soku-ai) and skip without it; `needs_old_code` also runs that project's own
(unmodified) Python package in a subprocess to compare old and new code bit for bit.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from soku_ai import evaluation, protocol as w, rollout, train_ppo
from soku_ai.env import Delay, HeadlessBattleEnv, MOTIONS, Macro, is_active_match_state, is_true_round_start
from soku_ai.model import (
    FrameTracker,
    HOLD_DURATIONS_V8,
    NO_HABIT12,
    SokuActorCritic,
    checkpoint_v12,
    features,
    net_from_checkpoint,
)
from soku_ai.model_v12 import (
    AB_ATTACK,
    AB_DASH,
    AB_JUMP,
    AB_WAIT,
    HABIT12_DIM,
    H12_START,
    EXT_START,
    NUM_NUMERIC_V12,
    NUM_TAIL_V12,
    OBJ_DIM_V12,
    V12_REV,
    habit12_features,
    habit12_step,
    hold_lock_on,
    set_v12_input_delay,
    upgrade_to_v12,
)
from soku_ai.game_knowledge import KN_NUMERIC_DIM, KNOWLEDGE_VERSION, knowledge
from soku_ai.policy import act, human_policy_logits, load_policy, log_prob, make_predictor, policy_stats
from soku_ai.rewards import Event

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SOKU_AI_ROOT", r"D:/thsoku/soku-ai"))
RAW_CACHE_DIR = DATA_ROOT / "data" / "cache" / "shards_v3_raw"
LIVE_SHARDS = DATA_ROOT / "data" / "live_shards"
ROSTER = DATA_ROOT / "data" / "roster_models"
needs_data = pytest.mark.skipif(not (RAW_CACHE_DIR / "manifest.json").is_file() or not LIVE_SHARDS.is_dir(),
                                reason="real project data not found (SOKU_AI_ROOT)")
needs_old_code = pytest.mark.skipif(not (DATA_ROOT / "python" / "soku_ai" / "model.py").is_file(),
                                    reason="the unmodified project code is not found")
D, DE = 32, 16
V12CFG = dict(d_ext=DE, input_delay=0, hold_lock_px=220.0, ext=True, obj_dim=OBJ_DIM_V12, knowledge=KNOWLEDGE_VERSION,
              rev=V12_REV)
# the game-knowledge block sits before the rev 3 tail (threat summary + weather) at the end of the numeric block
KB = slice(-(KN_NUMERIC_DIM + NUM_TAIL_V12), -NUM_TAIL_V12)
TAIL = slice(-NUM_TAIL_V12, None)


def _config(**extra):
    cfg = dict(wire_version=w.VERSION, feature_version=12, ego_dir=True, character=5, delay=0, delay_min=0, d=D,
               intent_loss_weights=[1.0] + [16.0] * 4 + [1.0] + [16.0] * 3, hold_durations=list(HOLD_DURATIONS_V8),
               infer_elo=2000.0, v12=dict(V12CFG), input_delay=0)
    cfg.update(extra)
    return cfg


def _net(seed=0, **cfg):
    torch.manual_seed(seed)
    return SokuActorCritic(D, 12, v12={**V12CFG, **cfg}).eval()


def _frame(seq, *, me_x=400.0, opp_x=800.0, opp_action=0, me_action=0, ms=2, wins=0, opp_hp=9000, opp_y=0.0,
           objects=(), me_char=5, opp_char=15):
    return w.Frame(
        seq=seq, weather=0, scene_id=5, match_state=ms, p1_wins=wins, objects=tuple(objects),
        players=(
            w.Fighter(x=me_x, face=1, character=me_char, action=me_action, hp=9000),
            w.Fighter(x=opp_x, y=opp_y, face=-1, character=opp_char, action=opp_action, hp=opp_hp),
        ),
    )


def _live_shard(i=0):
    from soku_ai.replay_ingest import load
    files = sorted(LIVE_SHARDS.glob("*.npz"))
    return load(files[i])[0]


# ---------------------------------------------------------------------------------------------------
# 1. v8..v11 are untouched (old code vs new code, bit for bit)
# ---------------------------------------------------------------------------------------------------

@needs_data
@needs_old_code
@pytest.mark.parametrize("ck", ["roster_models/char_18.pt", "v11_bc_all.pt"])
def test_old_checkpoints_bit_identical_with_old_code(tmp_path, ck):
    path = DATA_ROOT / "data" / ck
    if not path.is_file():
        pytest.skip(f"{path} missing")
    shard = sorted(LIVE_SHARDS.glob("*.npz"))[0]
    outs = []
    for name, pypath in (("old", DATA_ROOT / "python"), ("new", REPO / "python")):
        out = tmp_path / f"{name}.pt"
        env = dict(os.environ, PYTHONPATH=str(pypath))
        subprocess.run([sys.executable, str(REPO / "tests" / "_v12_dump_outputs.py"), str(path), str(shard), "400",
                        str(out)], check=True, env=env, cwd=str(tmp_path))
        outs.append(torch.load(out, weights_only=True))
    old, new = outs
    assert old.keys() == new.keys()
    for k in old:
        assert torch.equal(old[k], new[k]), k


# ---------------------------------------------------------------------------------------------------
# 2. Upgrade v10/v11 -> v12 keeps the policy
# ---------------------------------------------------------------------------------------------------

@needs_data
@pytest.mark.parametrize("ck", ["roster_models/char_18.pt", "roster_models/char_5.pt", "v10_bc_all.pt"])
def test_upgrade_to_v12_preserves_action_probabilities(ck):
    path = DATA_ROOT / "data" / ck
    if not path.is_file():
        pytest.skip(f"{path} missing")
    sys.path.insert(0, str(REPO / "scripts"))
    from upgrade_to_v12 import compare
    src = torch.load(path, map_location="cpu", weights_only=True)
    new = upgrade_to_v12(src)
    assert new["config"]["feature_version"] == 12 and new["config"]["d"] == 192
    assert new["config"]["delay"] == 0 and ("training" in new) == ("training" in src)
    assert bool(new["config"].get("opp_pred")) == bool(src["config"].get("opp_pred"))
    char = src["config"].get("character", -1)
    frames = (_live_shard(i) for i in range(3))

    def side_of(frs):
        chars = [frs[0].players[s].character for s in (0, 1)]
        return chars.index(char) if char in chars else 0
    torch.set_num_threads(1)
    rep = compare(src, new, frames, side_of, 1500)
    assert rep["frames"] == 1500
    for k in ("intent", "direction", "buttons", "hold", "value", "opp_pred"):
        assert rep[k] < 1e-4, (k, rep)
    assert rep["p421"] < 1e-4                       # the new 421 intent starts (almost) impossible


def test_upgrade_widens_from_any_v8_family_width_and_keeps_gru_core_exact():
    torch.manual_seed(3)
    src_net = SokuActorCritic(16, 10, 12).eval()
    src = dict(config=dict(wire_version=w.VERSION, feature_version=10, d=16, delay=4, delay_min=1, character=5,
                           intent_loss_weights=[1.0] + [16.0] * 7, hold_durations=[1, 2, 3, 4],
                           opp_pred={"horizon": 15, "classes": 12}),
               model_state_dict=src_net.state_dict())
    up = upgrade_to_v12(src, d=32)
    net = net_from_checkpoint(up).eval()
    net.load_state_dict(up["model_state_dict"])
    # GRU unrolled over a random sequence: the core units are the old units exactly (up to rounding).
    x_old = torch.randn(3, 20, 16 + 10)
    x_new = torch.cat((x_old[..., :16], torch.randn(3, 20, 16), x_old[..., 16:]), -1)
    h_old, _ = src_net.unroll_gru(x_old)
    h_new, _ = net.unroll_gru(x_new)
    assert float((h_old - h_new[..., :16]).detach().abs().max()) < 1e-5
    assert float(h_new[..., 16:].detach().abs().max()) > 1e-3   # the new units are live (their outgoing weights are 0)


def test_v11_source_drops_only_its_habit_columns():
    torch.manual_seed(4)
    src_net = SokuActorCritic(16, 11).eval()
    src = dict(config=dict(wire_version=w.VERSION, feature_version=11, d=16, delay=4, delay_min=1,
                           intent_loss_weights=[1.0] + [16.0] * 7), model_state_dict=src_net.state_dict())
    up = upgrade_to_v12(src, d=32)
    wq = up["model_state_dict"]["actor.query.0.weight"]
    old = src["model_state_dict"]["actor.query.0.weight"]
    assert torch.equal(wq[:, :164], old[:, :164]) and not wq[:, 164:NUM_NUMERIC_V12].any()
    assert torch.equal(wq[:, NUM_NUMERIC_V12:NUM_NUMERIC_V12 + 80], old[:, 177:257])


# ---------------------------------------------------------------------------------------------------
# 3. Autoregressive heads: sampling, scoring, entropy / KL, greedy, temperatures, gates
# ---------------------------------------------------------------------------------------------------

def _feat(net, seed=0, n_obj=3):
    torch.manual_seed(seed)
    f = _frame(1, objects=[w.Object(500.0 + 30 * k, 100.0, 3.0, 0.0, 30.0, 30.0, 1, 1, 0, 0) for k in range(n_obj)])
    tr = FrameTracker(v12=True)
    tr.update(f, 0)
    s = features(f, 0, "cpu", 12, tracker=tr)
    _, feat = net.actor_step(net.encode_actor(s), torch.tensor([2000.0]), torch.tensor([0]), None, 1.0)
    return f, feat


def test_sampled_actions_log_prob_matches_teacher_forced_scoring():
    net = _net(1)
    weights = torch.tensor(_config()["intent_loss_weights"])
    f, feat = _feat(net)
    with torch.no_grad():
        # make every intent likely enough to be sampled
        net.intent.bias.copy_(torch.log(weights))
        seen = set()
        for k in range(400):
            torch.manual_seed(k)
            ego, world, heads = act(None, weights, 1, net=net, policy_feat=feat, return_heads=True,
                                    temperature=0.8, btn_temperature=1.3)
            a = torch.tensor([ego])
            lp_sample = log_prob(human_policy_logits(heads, weights), a, v8_mode=True)
            tf = net.ar_heads(feat, a[:, 2], a[:, 0], a[:, 1])
            lp_tf = log_prob(human_policy_logits(tf, weights), a, v8_mode=True)
            assert torch.equal(lp_sample, lp_tf)
            assert torch.isfinite(lp_tf).all()
            seen.add(ego[2])
            kl, ent = policy_stats(human_policy_logits(tf, weights), human_policy_logits(tf, weights),
                                   intent=a[:, 2], v8_mode=True)
            assert torch.isfinite(ent).all() and float(kl.abs().max()) < 1e-6
        assert {0, 1, 8, 6} <= seen


def test_log_probs_of_all_actions_sum_to_one():
    """Enumerate the whole action space at T = 1 and check the autoregressive distribution is normalised."""
    net = _net(2)
    weights = torch.tensor(_config()["intent_loss_weights"])
    _, feat = _feat(net, 2)
    acts = []
    for intent in (0, 1, 2, 3, 4, 6, 7, 8):
        if intent == 0:
            acts += [(d, b, 0, h) for d in range(9) for b in range(64) for h in range(4)]
        elif intent in (6, 7):
            acts.append((0, 0, intent, 0))
        else:
            acts += [(0, 2, intent, 0), (0, 4, intent, 0)]
    a = torch.tensor(acts)
    with torch.no_grad():
        feats = feat.expand(len(acts), -1)
        heads = human_policy_logits(net.ar_heads(feats, a[:, 2], a[:, 0], a[:, 1]), weights)
        total = log_prob(heads, a, v8_mode=True).exp().sum()
    assert abs(float(total) - 1.0) < 1e-4


def test_sampling_frequencies_follow_the_conditionals():
    net = _net(3)
    weights = torch.ones(9)
    _, feat = _feat(net, 3)
    with torch.no_grad():
        net.direction.weight[:, -9:] = torch.randn(9, 9) * 3      # strong intent -> direction coupling
        i = net.intent(feat)
        pi = i.index_select(-1, torch.tensor([0, 1, 2, 3, 4, 6, 7, 8])).softmax(-1)[0]
        counts = {}
        n = 3000
        for k in range(n):
            torch.manual_seed(10_000 + k)
            ego, _ = act(None, weights, 1, net=net, policy_feat=feat)
            counts[ego[2]] = counts.get(ego[2], 0) + 1
    for c_i, intent in enumerate((0, 1, 2, 3, 4, 6, 7, 8)):
        p = float(pi[c_i])
        assert abs(counts.get(intent, 0) / n - p) < 4 * math.sqrt(p * (1 - p) / n) + 1e-3


def test_greedy_is_deterministic_and_temperatures_and_gates_keep_their_meaning():
    net = _net(4)
    weights = torch.tensor(_config()["intent_loss_weights"])
    _, feat = _feat(net, 4)
    with torch.no_grad():
        g = [act(None, weights, -1, net=net, policy_feat=feat, greedy=True) for _ in range(5)]
        assert all(x == g[0] for x in g)
        # greedy picks the argmax at every step of the chain
        i = (net.intent(feat) - weights.log()).index_select(-1, torch.tensor([0, 1, 2, 3, 4, 6, 7, 8]))
        assert g[0][0][2] == (0, 1, 2, 3, 4, 6, 7, 8)[int(i.argmax())]
        # macro off -> always direct; the button temperature only moves button probabilities
        net.intent.bias.fill_(-50.0)
        net.intent.bias[0] = 50.0
        net.buttons.bias.fill_(-1.0)
        torch.manual_seed(0)
        hot = sum(act(None, weights, 1, net=net, policy_feat=feat, btn_temperature=4.0)[0][1] != 0 for _ in range(300))
        torch.manual_seed(0)
        cold = sum(act(None, weights, 1, net=net, policy_feat=feat, btn_temperature=0.25)[0][1] != 0 for _ in range(300))
        assert hot > cold
        # btn_floor zeroes A..D probabilities below the floor
        torch.manual_seed(0)
        floored = [act(None, weights, 1, net=net, policy_feat=feat, btn_floor=0.9)[0][1] for _ in range(200)]
        assert all(b & 15 == 0 for b in floored)


def test_ppo_terms_are_finite_on_v12_heads():
    from soku_ai.ppo import _policy_terms
    net = _net(5)
    weights = torch.tensor(_config()["intent_loss_weights"])
    _, feat = _feat(net, 5)
    feats = feat.expand(6, -1)
    a = torch.tensor([[3, 1, 0, 2], [0, 2, 1, 0], [0, 4, 8, 0], [0, 0, 6, 0], [5, 33, 0, 3], [0, 2, 3, 0]])
    heads = human_policy_logits(net.ar_heads(feats, a[:, 2], a[:, 0], a[:, 1]), weights)
    ref_net = _net(6)
    ref = human_policy_logits(ref_net.ar_heads(feats, a[:, 2], a[:, 0], a[:, 1]), weights)
    old = log_prob(heads, a, v8_mode=True).detach()
    pg, kl, kl_w, ent, cf, ak = _policy_terms(heads, ref, a, old, torch.ones(6), torch.ones(6, dtype=torch.bool), .2,
                                              v8_mode=True)
    assert torch.isfinite(kl).all() and torch.isfinite(ent).all() and float(kl.detach().sum()) > 0
    assert abs(float(ak.detach())) < 1e-7


# ---------------------------------------------------------------------------------------------------
# 4. Hold lock and the 421 motion
# ---------------------------------------------------------------------------------------------------

def test_hold_lock_rule():
    assert hold_lock_on(_frame(1, me_x=400, opp_x=600), 0, 220.0)                 # 200 px
    assert not hold_lock_on(_frame(1, me_x=400, opp_x=640), 0, 220.0)             # 240 px
    assert hold_lock_on(_frame(1, me_x=100, opp_x=900, opp_action=60), 0, 220.0)  # hitstun anywhere
    assert hold_lock_on(_frame(1, me_x=100, opp_x=900, opp_action=143), 0, 220.0)  # guard crush
    assert not hold_lock_on(_frame(1, me_x=100, opp_x=900, opp_action=97), 0, 220.0)  # knocked down
    assert not hold_lock_on(_frame(1, me_x=400, opp_x=600), 0, None)               # distance rule off
    far_air = _frame(1, me_x=400, opp_x=550, opp_y=200.0)                         # 150 x 200 -> 250 px
    assert not hold_lock_on(far_air, 0, 220.0)


def test_env_applies_the_hold_lock_to_its_macro():
    env = HeadlessBattleEnv("vscom", p1_combo_frame_control=True, p1_hold_lock_px=220.0,
                             p1_hold_durations=HOLD_DURATIONS_V8, p1_v8_macro=True)
    env._round()
    m = env.macros[0]
    m.tick((5, 0, 0, 3), 1)                      # a 4-frame hold is queued
    assert len(m.q) == 3
    env._apply_frame_control([_frame(2, me_x=400, opp_x=600)])
    assert m.frame_control and not m.q           # close: the queued hold is dropped, decide every frame
    assert m.tick((5, 0, 0, 3), 1) == (1, 0, 0) and not m.q
    env._apply_frame_control([_frame(3, me_x=100, opp_x=900)])
    assert not m.frame_control
    legacy = HeadlessBattleEnv("vscom", p1_combo_frame_control=True)
    legacy._round()
    legacy._apply_frame_control([_frame(2, me_x=400, opp_x=600)])
    assert not legacy.macros[0].frame_control    # the old experiment switch ignores distance


def test_421_motion_and_label():
    m = Macro(hold_durations=HOLD_DURATIONS_V8, interruptible=True, v8_mode=True)
    keys = [m.tick((0, 4, 8, 0), 1) for _ in range(3)]
    assert MOTIONS[8] == (4, 2, 1) and keys == [(-1, 0, 0), (0, 1, 0), (-1, 1, 4)]   # 4, 2, 1C facing right
    m.clear()
    assert [m.tick((0, 2, 8, 0), -1) for _ in range(3)] == [(1, 0, 0), (0, 1, 0), (1, 1, 2)]  # mirrored, B
    with pytest.raises(ValueError):
        Macro().tick((0, 0, 9, 0), 1)
    # Labels: Reimu's slot 2 is 421 (skill_table). Stick 4 -> 2 -> 1, then C, then the skill action.
    from soku_ai.wire_cache import label_intents_engine
    T = 30
    kx = [0] * T; ky = [0] * T; btn = [0] * T; act_ = [0] * T
    for t, (x, y) in ((10, (-1, 0)), (11, (0, 1)), (12, (-1, 1))):
        kx[t], ky[t] = x, y
    kx[13], ky[13] = -1, 1
    btn[14] = 4
    for t in range(16, T):
        act_[t] = 500 + 20 * 2 + 1
    ok = [True] * (T - 1)
    face = [1] * T
    with_421 = label_intents_engine(act_, kx, ky, face, btn, 0, ok, with_421=True)
    without = label_intents_engine(act_, kx, ky, face, btn, 0, ok)
    lab = [(t, l) for t, l in enumerate(with_421) if l[0]]
    assert lab == [(11, (8, 4))] and with_421.macro_end[11] == 16
    assert not any(l[0] for l in without)


# ---------------------------------------------------------------------------------------------------
# 5. v12 habits
# ---------------------------------------------------------------------------------------------------

def _drive(seq, fight=True):
    st, prev = NO_HABIT12, None
    for a in seq:
        st = habit12_step(st, prev, a, 0.0, fight)
        prev = a
    return st


def test_habit12_choices_and_rates():
    # knocked down -> forward roll, knocked down -> in place, knocked down -> back roll
    st = _drive([0, 97, 197, 0, 98, 199, 0, 97, 198, 0])
    assert st[2] == (1, 2, 0, -1)                      # newest first: back, in place, forward
    # after block: attack, then jump, then dash, then nothing for 31 frames (wait)
    seq = [0, 150, 300, 0, 151, 7, 0, 150, 200, 0, 150, 0] + [0] * 31
    st = _drive(seq)
    assert st[3] == (AB_WAIT, AB_DASH, AB_JUMP, AB_ATTACK)
    # blocked again inside the window: the open window counts as a wait
    st = _drive([0, 150, 0, 0, 152, 300])
    assert st[3][:2] == (AB_ATTACK, AB_WAIT)
    f = habit12_features(st)
    assert len(f) == HABIT12_DIM and all(0.0 <= v <= 4.0 for v in f)
    # outside the fight nothing moves and an open window closes without a record
    st = _drive([0, 150, 0])
    assert _drive([0], fight=False) == NO_HABIT12
    closed = habit12_step(st, 0, 0, 0.0, False)
    assert closed[4] == -1 and closed[3] == st[3]


def test_habit12_rates_decay_and_are_bias_corrected():
    st, prev = NO_HABIT12, None
    for t in range(3600):                              # a melee onset every second for a minute
        a = 300 if t % 60 == 0 else 0
        st = habit12_step(st, prev, a, 0.0, True)
        prev = a
    f = habit12_features(st)
    melee = 4                                          # index of melee among the 9 onset rates
    assert abs(f[melee] * 40.0 - 60.0) < 6.0           # ~60 per minute (10 s average)
    assert abs(f[10 + melee] * 40.0 - 60.0) < 3.0      # same over 60 s
    for t in range(1800):                              # then 30 s of nothing
        st = habit12_step(st, 0, 0, 0.0, True)
    g = habit12_features(st)
    # e^-3 of it is left over 10 s; about half (e^-0.5, bias corrected) over 60 s
    assert g[melee] < 0.06 * f[melee] and g[10 + melee] > 0.4 * f[10 + melee]
    assert 0.3 < g[21] < 1.0                           # 60 s average has ~90 s of the possible history


def test_tracker_keeps_habit12_across_rounds_and_clears_on_new_match():
    tr = FrameTracker(v12=True)
    for t, a in enumerate([0, 97, 197, 0], 1):
        tr.update(_frame(t, opp_action=a), 0)
    assert tr.habit12[2][0] == 0
    nxt = FrameTracker(v12=True)
    nxt.inherit_match(tr)
    nxt.update(_frame(5, wins=1), 0)
    assert nxt.habit12[2][0] == 0                      # a new round keeps it
    fresh = FrameTracker(v12=True)
    fresh.inherit_match(nxt)
    fresh.update(_frame(1), 0)                         # frame counter restarted: new match
    assert fresh.habit12[2] == (-1, -1, -1, -1)
    assert FrameTracker().snapshot().habit12 == NO_HABIT12   # v8..v11 trackers do not compute it


# ---------------------------------------------------------------------------------------------------
# 6. Cache path == live path (habits, ext fields, objects), on a real match with synthetic ext packets and on a
#    real match with its real extension packets
# ---------------------------------------------------------------------------------------------------

def _pose_frame(p, rng):
    """A motion frame counter for fighter `p`: mostly the true one (offset of its pose + sub), else random."""
    r = knowledge()._row_of_key.get((p.character << 48) | (p.action << 32) | (p.sequence << 16) | p.pose)
    if r is None or rng.random() < 0.25:
        return rng.randrange(200)
    return r[0] + min(p.sub, max(r[1] - 1, 0)) + (r[2] * rng.randrange(3) if r[3] else 0)


def _object_kind(char, rng):
    """(action, image, frame, fflags, aflags, n_attack) of a real object pose of `char` (game knowledge table)."""
    kn = knowledge()
    rows = np.nonzero((kn.keys >> 48 == char) & (((kn.keys >> 32) & 0xFFFF) >= 800))[0]
    i = int(rows[rng.randrange(len(rows))])
    r = kn.rows[i]
    frame = int(r[0]) + rng.randrange(max(int(r[1]), 1)) + (int(r[2]) * rng.randrange(3) if r[3] else 0)
    return (int(kn.keys[i] >> 32 & 0xFFFF), int(r[7]), frame, int(r[8]) & 0xFFFFFFFF, int(r[9]) & 0xFFFFFFFF,
            int(r[4]))


def _synthetic_ext(frame, t, rng):
    """An extension packet for `frame`: random player values (motion frame counters mostly consistent with the
    pose), every frame object as an active extension object (same position; half of them a real object pose of
    the owner's character, the rest random kinds), plus inactive ones in between that must be skipped."""
    ps = []
    for s in (0, 1):
        ps.append(w.ExtFighter(
            frame=_pose_frame(frame.players[s], rng), hitstop=rng.randrange(20), time_stop=rng.choice((0, 0, 40)),
            card_count=rng.randrange(6), combo_rate=rng.random() * 2, combo_limit=rng.randrange(150),
            card_gauge=rng.randrange(500), speed_power=1.0 + rng.random(), attack_power=1.0 + rng.random(),
            defense_power=1.0 - rng.random() / 2, card_cost=tuple(rng.choice((65535, 1, 2, 3)) for _ in range(5)),
            skills=bytes(rng.choice((0xFF, 0, 1, 2, 3, 4)) for _ in range(16)), sor_timer=rng.randrange(900),
            heal_timer=rng.randrange(900),
        ))
    objs = [[], []]
    for o in frame.objects:
        if rng.random() < 0.3:
            objs[o.owner].append(w.ExtObject(x=-1.0, y=-1.0, active=0, action=999))
        if rng.random() < 0.5:
            act, img, fr, ff, af, na = _object_kind(frame.players[o.owner].character, rng)
            objs[o.owner].append(w.ExtObject(
                id=t, x=o.x, y=o.y, action=act, image=img, frame=fr, frame_flags=ff, attack_flags=af,
                n_attack=na, attack=((5, 6, 7, 8),) * na, n_hurt=1, hurt=((1, 2, 3, 4),), active=1,
            ))
        else:
            objs[o.owner].append(w.ExtObject(
                id=t, x=o.x, y=o.y, action=800 + rng.randrange(100), image=rng.randrange(3000),
                frame=rng.randrange(100), n_hurt=1, hurt=((1, 2, 3, 4),), active=1,
            ))
    return w.Ext(frame.seq, players=tuple(ps), objects=tuple(map(tuple, objs)),
                 object_totals=(len(objs[0]), len(objs[1])))


def _short_multi_round_shard(cache, max_frames=6000):
    from soku_ai.wire_cache import playable_segments_from_cache
    for sh in cache.shards[:60]:
        g0, f1 = int(sh["frame_start"]), int(sh["frame_end"])
        seq = np.asarray(cache.frame_seq[g0:f1])
        segs = playable_segments_from_cache(cache, g0, f1)
        if len(segs) >= 2 and f1 - g0 <= max_frames and (np.diff(seq) == 1).all():
            return sh, g0, f1, segs
    pytest.skip("no short gap-free multi-round shard")


@needs_data
def test_v12_cache_path_equals_live_path_with_ext(tmp_path):
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache import RawWireCache, prepare_v8_segment, skill_state_from_cache
    from soku_ai.wire_cache_v12 import (
        ExtSidecar, build_ext_sidecar, extract_v12_batch, habit12_segment_from_cache, hold_lock_from_cache,
    )
    cache = RawWireCache(RAW_CACHE_DIR, mmap=True)
    sh, g0, f1, segs = _short_multi_round_shard(cache)
    frames, _, _ = load(Path(sh["path"]) if Path(sh["path"]).is_absolute() else DATA_ROOT / sh["path"])
    rng = random.Random(5)
    exts = [_synthetic_ext(f, t, rng) for t, f in enumerate(frames)]
    # A corpus file in the producer's format, then the sidecar.
    bodies = [w.encode_ext(e)[w.HEADER.size:] for e in exts]
    offs = np.cumsum([0] + [len(b) for b in bodies]).astype(np.int64)
    (tmp_path / "corpus").mkdir()
    np.savez(tmp_path / "corpus" / f"{sh['stem']}.npz", ext=np.frombuffer(b"".join(bodies), dtype=np.uint8),
             offsets=offs)
    rep = build_ext_sidecar(RAW_CACHE_DIR, tmp_path / "corpus", tmp_path / "side", workers=1)
    assert rep[sh["stem"]]["ext_frames"] == len(frames) and rep[sh["stem"]]["matched"] > 0
    side_car = ExtSidecar(tmp_path / "side", cache)
    seen = dict(kn=0, obj_res=0, dormant=0, trig=0, geo=0, live=0, kind=0, tail=0)
    for side in (0, 1):
        sk = [skill_state_from_cache(cache, g0, f1, s) for s in (0, 1)]
        last = None
        for r, (seg_s, seg_e) in enumerate(segs):
            seg = prepare_v8_segment(cache, g0 + seg_s, g0 + seg_e, side, 0, 0, "v12")
            n = seg_e - seg_s
            skill = np.concatenate((sk[side][seg["g_me"] - g0], sk[1 - side][seg["g_opp"] - g0]), axis=1)
            h12 = habit12_segment_from_cache(cache, g0, f1, side, seg["g_me"])
            num, a, c, wt, obj, ob, _ = extract_v12_batch(cache, seg["g_me"], np.full(n, side), seg["tracker"],
                                                          skill, h12, side_car)
            lock = hold_lock_from_cache(cache, seg["g_me"], side, 220.0)
            # live: run_agent's way (new Delay + tracker inheriting the match each round)
            dl, tr = Delay(0, side, 0, expose_opp_cards=True), FrameTracker(v12=True)
            if last is not None:
                tr.inherit_match(last)
            for k, t in enumerate(range(seg_s, seg_e)):
                v = dl.push(frames[t])
                tr.update(v, side)
                if k % 7 == 0 or k < 50:
                    s = features(v, side, "cpu", 12, tracker=tr, ext=exts[t])
                    assert torch.equal(s[1], a[k:k + 1]) and torch.equal(s[2], c[k:k + 1])
                    assert float((s[0] - num[k:k + 1]).abs().max()) < 1e-5, (side, r, k)
                    # the game-knowledge tail and the object dims past the v8 ones: bit for bit
                    assert torch.equal(s[0][:, KB], num[k:k + 1, KB]), (side, r, k)
                    assert float((s[0][:, TAIL] - num[k:k + 1, TAIL]).abs().max()) < 1e-5, (side, r, k)   # reads v8 dims
                    o_live = s[4][0]
                    o_cache = obj[ob == k]
                    assert o_live.shape == o_cache.shape and o_live.shape[-1] == OBJ_DIM_V12
                    assert float((o_live - o_cache).abs().max() if len(o_live) else 0) < 1e-5
                    assert torch.equal(o_live[:, 18:], o_cache[:, 18:]), (side, r, k)
                    seen["kn"] += int((s[0][0, -(KN_NUMERIC_DIM + NUM_TAIL_V12) + 64 + 28 + 1] > 0).item())
                    seen["geo"] += int((o_live[:, 34] > 0).sum())
                    seen["live"] += int((o_live[:, 43] > 0).sum())
                    seen["kind"] += int((o_live[:, 48:54] > 0).sum())
                    seen["tail"] += int((s[0][0, TAIL] != 0).any())
                    seen["obj_res"] += int((o_live[:, 27] > 0).sum())
                    seen["dormant"] += int((o_live[:, 25] > 0).sum())
                    seen["trig"] += int((o_live[:, 33] > 0).sum())
                    assert bool(lock[k]) == hold_lock_on(v, side, 220.0)
            stop = segs[r + 1][0] if r + 1 < len(segs) else len(frames)
            for t in range(seg_e, stop):
                tr.update(dl.push(frames[t]), side)
            last = tr
        assert float(num[:, EXT_START]) == 0.0 if num.shape[0] == 1 else not num[:, EXT_START].any()
        assert num[-1, H12_START:H12_START + 20].abs().max() > 0   # habits have accumulated
    assert seen["kn"] > 0 and seen["obj_res"] > 0 and seen["trig"] > 0, seen   # covered resolved lookups and rules
    assert seen["geo"] > 0 and seen["live"] > 0 and seen["kind"] > 0 and seen["tail"] > 0, seen   # rev 3 inputs
    # Without a sidecar entry the block is the "missing" flag and zeros.
    empty = ExtSidecar(tmp_path / "none", cache)
    num2 = extract_v12_batch(cache, seg["g_me"][:5], np.full(5, 0), seg["tracker"][:5], skill[:5], h12[:5], empty)[0]
    assert (num2[:, EXT_START] == 1).all() and not num2[:, EXT_START + 1:NUM_NUMERIC_V12].any()


def _short_shard_with_corpus(cache, corpus, chars_any=(5, 18, 4, 2), max_frames=9000):
    """A short gap-free shard with an extension corpus file, preferring characters with conditional object
    kinds (Youmu's half-phantom, Utsuho's sun / rings, Patchouli, Sakuya)."""
    from soku_ai.wire_cache import playable_segments_from_cache
    fallback = None
    for sh in cache.shards[:400]:
        g0, f1 = int(sh["frame_start"]), int(sh["frame_end"])
        if f1 - g0 > max_frames or not (corpus / f"{sh['stem']}.npz").is_file():
            continue
        if not (np.diff(np.asarray(cache.frame_seq[g0:f1])) == 1).all():
            continue
        segs = playable_segments_from_cache(cache, g0, f1)
        if not segs:
            continue
        chars = {int(cache.p_i8[g0, 0, 1]), int(cache.p_i8[g0, 1, 1])}
        if chars & set(chars_any):
            return sh, g0, f1, segs
        fallback = fallback or (sh, g0, f1, segs)
    if fallback is None:
        pytest.skip("no short gap-free shard with an extension corpus file")
    return fallback


@needs_data
def test_v12_cache_path_equals_live_path_on_real_ext_packets(tmp_path):
    """Object dims [18, 34) (ext dims, activation, knowledge and the trigger rules) on a real match with ITS REAL
    extension packets: the sidecar is built from the corpus file, the live features read the decoded packets;
    equal bit for bit, and the trigger dims are exercised (armed, eta, every kind code of the match)."""
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache import RawWireCache, prepare_v8_segment, skill_state_from_cache
    from soku_ai.wire_cache_v12 import (
        ExtSidecar, build_ext_sidecar, ext_bodies, extract_v12_batch, habit12_segment_from_cache,
    )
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
    assert len(exts) == len(frames) and sum(e is not None for e in exts) > 0.9 * len(frames)
    rep = build_ext_sidecar(RAW_CACHE_DIR, corpus, tmp_path / "side", workers=1, only={sh["stem"]})
    assert rep[sh["stem"]]["matched"] > 0
    side_car = ExtSidecar(tmp_path / "side", cache)
    seen = dict(rows=0, armed=0, eta=0, kinds=set())
    for side in (0, 1):
        sk = [skill_state_from_cache(cache, g0, f1, s) for s in (0, 1)]
        last = None
        for r, (seg_s, seg_e) in enumerate(segs[:3]):
            seg = prepare_v8_segment(cache, g0 + seg_s, g0 + seg_e, side, 0, 0, "v12")
            n = seg_e - seg_s
            skill = np.concatenate((sk[side][seg["g_me"] - g0], sk[1 - side][seg["g_opp"] - g0]), axis=1)
            h12 = habit12_segment_from_cache(cache, g0, f1, side, seg["g_me"])
            num, a, c, wt, obj, ob, _ = extract_v12_batch(cache, seg["g_me"], np.full(n, side), seg["tracker"],
                                                          skill, h12, side_car)
            dl, tr = Delay(0, side, 0, expose_opp_cards=True), FrameTracker(v12=True)
            if last is not None:
                tr.inherit_match(last)
            for k, t in enumerate(range(seg_s, seg_e)):
                v = dl.push(frames[t])
                tr.update(v, side)
                if k % 3 == 0:
                    s = features(v, side, "cpu", 12, tracker=tr, ext=exts[t])
                    o_live, o_cache = s[4][0], obj[ob == k]
                    assert o_live.shape == o_cache.shape and o_live.shape[-1] == OBJ_DIM_V12
                    assert torch.equal(o_live[:, 18:], o_cache[:, 18:]), (side, r, k)
                    assert torch.equal(s[0][:, KB], num[k:k + 1, KB]), (side, r, k)
                    assert float((s[0][:, TAIL] - num[k:k + 1, TAIL]).abs().max()) < 1e-5, (side, r, k)   # reads v8 dims
                    trig = o_live[:, 31:]
                    seen["rows"] += len(trig)
                    seen["armed"] += int((trig[:, 0] > 0).sum())
                    seen["eta"] += int((trig[:, 1] > 0).sum())
                    seen["kinds"] |= set(np.round(trig[:, 2].numpy(), 2).tolist())
            stop = segs[r + 1][0] if r + 1 < len(segs) else len(frames)
            for t in range(seg_e, stop):
                tr.update(dl.push(frames[t]), side)
            last = tr
    assert seen["armed"] > 0 and seen["eta"] > 0 and len(seen["kinds"] - {0.0}) >= 2, seen


# ---------------------------------------------------------------------------------------------------
# 7. Live predictor, input delay, checkpoint plumbing
# ---------------------------------------------------------------------------------------------------

def _save(path, net, **extra):
    torch.save(dict(config=_config(**{k: v for k, v in extra.items() if k != "training"}),
                    model_state_dict=net.state_dict(), **({"training": extra["training"]} if "training" in extra else {})),
               path)
    return path


def test_predictor_runs_v12_with_and_without_ext(tmp_path):
    p = _save(tmp_path / "v12.pt", _net(7))
    net, weights, ck = load_policy(p)
    assert net.feature_version == 12 and weights.shape == (9,) and checkpoint_v12(ck)["hold_lock_px"] is None
    predict = make_predictor(ck)
    assert predict.hold_lock and predict.wants_ext and predict.delay == 0
    h = None
    rng = random.Random(1)
    for t in range(1, 30):
        f = _frame(t, objects=[w.Object(500.0, 100.0, 3.0, 0.0, 30.0, 30.0, 1, 1, 0, 0)])
        a, h = predict(f, 0, h, ext=_synthetic_ext(f, t, rng) if t % 2 else None)
        assert len(a) == 4 and 0 <= a[2] < 9
    assert h[1].v12 and h[1].habit12 is not None


def test_input_delay_adds_pending_columns_without_changing_the_policy():
    net0 = _net(8)
    ck = dict(config=_config(), model_state_dict=net0.state_dict())
    ck2 = set_v12_input_delay(ck, 2)
    net2 = net_from_checkpoint(ck2).eval()
    net2.load_state_dict(ck2["model_state_dict"])
    assert net2.input_delay == 2 and ck2["config"]["input_delay"] == 2
    f = _frame(3)
    tr0, tr2 = FrameTracker(v12=True), FrameTracker(v12=True)
    tr0.update(f, 0)
    tr2.update(f, 0)
    s0 = features(f, 0, "cpu", 12, tracker=tr0)
    s2 = features(f, 0, "cpu", 12, tracker=tr2, pending=((1, 0, 1), (0, 1, 0)), input_delay=2)
    assert s2[0].shape[1] == NUM_NUMERIC_V12 + 30 + KN_NUMERIC_DIM + NUM_TAIL_V12
    assert s2[0][0, NUM_NUMERIC_V12 + 5] == 1.0  # ego 6
    assert torch.equal(s2[0][:, KB], s0[0][:, KB])   # knowledge after the pending
    assert torch.equal(s2[0][:, TAIL], s0[0][:, TAIL])
    assert torch.allclose(net0.encode_actor(s0), net2.encode_actor(s2), atol=1e-6)


# ---------------------------------------------------------------------------------------------------
# 8. PPO on v12 (scripted game) and an imitation step
# ---------------------------------------------------------------------------------------------------

def _match():
    frames = []
    acts = (0, 300, 0, 150, 7, 60, 0, 200, 400, 0, 500, 97, 197)
    for rnd in (0, 1):
        frames += [_frame(len(frames) + i + 1, ms=1, wins=rnd) for i in range(3)]
        frames += [_frame(len(frames) + i + 1, opp_action=acts[(i // 3 + rnd) % len(acts)], wins=rnd,
                          opp_x=800.0 - 15 * i,
                          objects=[w.Object(600.0, 50.0, 2.0, 0.0, 20.0, 20.0, 1, 1, 0, 0)] if i % 4 else ())
                   for i in range(40)]
        frames.append(_frame(len(frames) + 1, ms=3, wins=rnd, opp_hp=0))
        frames.append(_frame(len(frames) + 1, ms=3, wins=rnd + 1, opp_hp=0))
    return frames


MATCH = _match()


class ScriptedGame:
    """Stands in for HeadlessBattleEnv: replays MATCH whatever the players press (records the kwargs)."""
    made = []

    def __init__(self, mode, **kw):
        self.mode, self.kw = mode, kw
        ScriptedGame.made.append(kw)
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
        return self._views(MATCH[0]), {"critic": MATCH[0], "ext": None}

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
            active_match_state=is_active_match_state(cur), ext=None,
        )

    def close(self):
        self.done = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_ppo_harness_runs_v12_updates_with_chunk_64(tmp_path, monkeypatch):
    torch.manual_seed(41)
    bc = _save(tmp_path / "bc.pt", _net(9), opp_pred={"horizon": 15, "classes": 12})
    # (a v12 imitation model as the KL anchor: same file)
    monkeypatch.setattr(rollout, "HeadlessBattleEnv", ScriptedGame)
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", ScriptedGame)
    monkeypatch.setattr(train_ppo, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)
    ScriptedGame.made.clear()
    out = tmp_path / "run"
    net = SokuActorCritic(D, 12, 12, v12=V12CFG)
    _save(bc, net, opp_pred={"horizon": 15, "classes": 12})
    train_ppo.train(train_ppo.parser().parse_args([
        "--out-dir", str(out), "--init-from", str(bc), "--updates", "2", "--kl-anchor", str(bc),
        "--allow-failed-bc-gate", "--schedule", "league", "--com-fraction", "0.5", "--p1-char", "5",
        "--opponents", "15", "--workers", "2", "--rollout-steps", "128", "--batch-chunks", "2", "--epochs", "1",
        "--train-threads", "1", "--eval-every", "0", "--eval-com-opponents", "15", "--eval-matches", "1",
        "--probe-bundle", "none", "--no-auto-stop", "--reward-profile", "clean_v9", "--lr", "1e-3",
        "--opp-pred-coef", "0.5",
    ]))
    ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
    assert ck["config"]["feature_version"] == 12 and ck["training"]["updates"] == 2
    assert ck["training"]["settings"]["chunk"] == 64
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
    assert rows and all(math.isfinite(r["kl"]) and math.isfinite(r["entropy_dir"]) for r in rows)
    assert all(math.isfinite(r["opp_pred_loss"]) for r in rows)
    # v12 learners decide every frame in combos only (the 220 px distance rule is off even for a checkpoint saved
    # with it) and ask for extension packets
    assert ScriptedGame.made and all(k.get("p1_combo_frame_control") and "p1_hold_lock_px" in k
                                     and k["p1_hold_lock_px"] is None and k.get("ext") for k in ScriptedGame.made)
    assert any(k.get("p2_combo_frame_control") and "p2_hold_lock_px" in k and k["p2_hold_lock_px"] is None
               for k in ScriptedGame.made)   # the v12 pool opponent too
    before = torch.load(bc, map_location="cpu", weights_only=True)["model_state_dict"]
    assert any(not torch.equal(before[k], v) for k, v in ck["model_state_dict"].items())


def test_v12_learner_refuses_a_v10_anchor():
    from soku_ai.ppo import compute_hoisted_critic_and_anchor
    with pytest.raises(ValueError, match="v12"):
        compute_hoisted_critic_and_anchor(_net(1), SokuActorCritic(16, 10), torch.ones(8), [dict(reward=[0.0])])


def test_imitation_step_on_a_synthetic_batch_learns():
    """train_bc's v8 loss step on v12 heads (teacher forcing on intent / direction / buttons), fixed batch."""
    from soku_ai.model_v12 import V12_INTENT_INDICES, V12_INTENT_TO_COMPACT, ar_dbi
    from soku_ai.train_bc import _new_v8_acc, _v8_step_and_accumulate
    torch.manual_seed(0)
    net = _net(10).train()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    B, L = 4, 16
    N = B * L
    num = torch.randn(N, NUM_NUMERIC_V12 + KN_NUMERIC_DIM + NUM_TAIL_V12).clamp(-2, 2)
    num[:, 0] = 1.0
    act_t = torch.randint(0, 500, (N, 4))
    act_t[:, 2:] = torch.randint(0, 20, (N, 2))
    cards = torch.randint(0, 50, (N, 10))
    wth = torch.randint(0, 20, (N, 2))
    obj = torch.randn(N // 2, OBJ_DIM_V12)
    obj[:, 18:20] = torch.randint(0, 4096, (N // 2, 2)).float()
    obj_b = torch.randint(0, N, (N // 2,)).sort().values
    iy = torch.tensor(np.random.default_rng(0).choice([0, 0, 0, 0, 1, 2, 3, 4, 6, 7, 8], N))
    y = torch.randint(0, 9, (N,))
    bits = torch.randint(0, 2, (N, 6)).float()
    trig = torch.where(torch.rand(N) < 0.5, 2, 4)
    sup = torch.ones(N, dtype=torch.bool)
    h_mask = iy == 0
    weights = torch.tensor([1.0] + [4.0] * 8)
    losses = []
    for step in range(40):
        acc = _new_v8_acc(9)
        enc = net.encode_actor_ragged(num, act_t, cards, wth, obj, obj_b).reshape(B, L, -1)
        x = net.gru_input(enc, torch.full((B,), 2000.0), torch.zeros(B, dtype=torch.long), torch.ones(B))
        h_seq, _ = net.unroll_gru(x)
        feat = net.policy_features(enc, h_seq).reshape(N, -1)
        d, b, i = ar_dbi(net, feat, iy, torch.where(iy == 0, y, 0))
        _v8_step_and_accumulate(
            net=net, opt=opt, dev=torch.device("cpu"), feat_flat=feat, d_all=d, b_all=b, i_all=i,
            sup_mask=sup, h_mask=h_mask, y_all=y, raw_bits_all=bits, prev_bits_all=bits.bool(), iy_all=iy,
            trig_all=trig, hy_all=torch.randint(0, 4, (N,)) * 0, cmin_all=torch.zeros(N, dtype=torch.long),
            sw_all=torch.ones(N), dir_chg_all=torch.zeros(N, dtype=torch.bool),
            btn_on_all=torch.zeros(N, 6, dtype=torch.bool), weights=weights,
            v8_idx_t=torch.tensor(V12_INTENT_INDICES), v8_map_t=torch.tensor(V12_INTENT_TO_COMPACT),
            hold_durs_t=torch.tensor(HOLD_DURATIONS_V8, dtype=torch.float32), acc=acc,
        )
        losses.append(acc["loss_sum"] / acc["n"])
    assert losses[-1] < 0.5 * losses[0], losses[::8]
    assert acc["label_hist"][8] > 0


@needs_data
def test_v12_bc_epoch_on_the_real_cache_with_421_labels():
    from soku_ai import train_bc as tb
    from soku_ai.wire_cache import load_raw_cache
    torch.set_num_threads(2)
    rc = load_raw_cache(RAW_CACHE_DIR)
    old = os.getcwd()
    os.chdir(DATA_ROOT)                     # the manifest's shard paths are relative to the project
    try:
        rows, _ = tb.split(DATA_ROOT / "data" / "shards_v3", 0, 42, val_fraction=0.10, global_val_split=True,
                           cache_dir=rc)    # Reimu: slot 2 is a 421 skill
        torch.manual_seed(0)
        net = SokuActorCritic(64, 12, v12=dict(d_ext=16, obj_dim=OBJ_DIM_V12, knowledge=KNOWLEDGE_VERSION))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        m = tb._run_epoch_v8_cached(rows[:6], net, torch.device("cpu"), 64, opt, 4, None, 7, rc, False,
                                    torch.tensor([1.0] + [16.0] * 8), 0, 0, 6, 0.3, 0.15, False)
        assert m["updates"] == 4 and math.isfinite(m["loss"]) and len(m["intent_label_hist"]) == 9
        labels = [tb.label_intents_from_cache(rc, int(rc.shard_for(p)["frame_start"]), int(rc.shard_for(p)["frame_end"]),
                                              s, with_421=True) for p, _, sides in rows[:20] for s in sides]
        assert sum(l[0] == 8 for lab in labels for l in lab) > 0
    finally:
        os.chdir(old)


@pytest.mark.skip(reason="run_agent.py is V14-only since V14.1 (Mushin 1); pre-V14 checkpoints are no longer served live")
def test_live_agent_runs_a_v12_checkpoint_against_the_mock_bridge(tmp_path):
    """scripts/run_agent.py with a v12 checkpoint (hold lock, no extension packets: 'missing' flag)."""
    import threading
    from soku_ai.mock_server import Handler, Server
    torch.manual_seed(2)
    ck = dict(config=_config(character=0), model_state_dict=SokuActorCritic(D, 12, v12=V12CFG).state_dict(),
              training={"upgraded_to_v12": True})
    torch.save(ck, tmp_path / "char_0.pt")
    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            run = subprocess.run([sys.executable, str(REPO / "scripts/run_agent.py"), "--model-dir", str(tmp_path),
                                  "--port", str(server.server_address[1]), "--frames", "40"],
                                 capture_output=True, text=True, timeout=60, check=True)
        finally:
            server.shutdown()
            thread.join()
    assert "SPECIALIST char_0.pt" in run.stdout and "ppo frame=" in run.stdout
