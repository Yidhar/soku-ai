"""Phase 8 (v6) tests: clean_v8 unbiased reward, AlphaStar hold head {1,2,3,6}, lossless BC chunking, and batched BC."""
import math
import pytest
import torch

from soku_ai import protocol as w
from soku_ai.env import HOLD_DURATIONS, Macro
from soku_ai.model import SokuActorCritic, features, upgrade_v4_to_v6
from soku_ai.policy import act, load_policy, log_prob, make_predictor, policy_stats
from soku_ai.ppo import parameter_groups, update
from soku_ai.rewards import Event, RLReward
from soku_ai.router import RosterRouter, write_manifest
from soku_ai.train_bc import decompose_hold, run_epoch, split_hold_runs


def _frame(seq=1, *, p1=None, p2=None, current_round=1):
    return w.Frame(
        seq,
        0,
        (p1 or w.Fighter(character=5, x=400, face=1), p2 or w.Fighter(character=9, x=750, face=-1)),
        scene_id=5,
        sub_mode=1,
        match_state=2,
        current_round=current_round,
    )


def _dummy_v4_ckpt(d=16, cid=5):
    torch.manual_seed(42)
    net = SokuActorCritic(d=d, feature_version=4).eval()
    return {
        "config": {
            "d": d,
            "character": cid,
            "wire_version": w.VERSION,
            "feature_version": 4,
            "ego_dir": True,
            "delay": 4,
            "delay_min": 1,
            "intent_loss_weights": [1.0] * 8,
        },
        "model_state_dict": net.state_dict(),
    }


def test_clean_v8_reward_unbiased_exact_formula():
    rew = RLReward.factory("clean_v8", aggression=1.6)()
    assert rew.clean_mode and not rew.pressure_shaping
    assert rew.effective_taken_weight == pytest.approx(1.05)

    # Zero pay for pure guard onset, dir flips, key changes, far whiff A, dry BC, burn empty, empty fire.
    e_noise = Event(
        self_guard_onset=True,
        dir_flip=True,
        key_change=True,
        far_whiff_a=True,
        dry_bc_onset=True,
        burn_empty=True,
        empty_fire=True,
        opp_cornered=True,
        opp_blockstun=True,
        distance=120.0,
    )
    assert rew(e_noise) == pytest.approx(0.0)

    # Distance-invariant & spell-invariant HP exchange with exact hit quality multiplier.
    rew_close = RLReward.factory("clean_v8")()
    rew_far = RLReward.factory("clean_v8")()
    e_close = Event(move=300, dealt=1000, taken=500, hits=4, counter=True, guard_counter=True, distance=120.0, spell_dealt=1000)
    e_far = Event(move=400, dealt=1000, taken=500, hits=4, counter=True, guard_counter=True, distance=650.0, spell_dealt=0)
    # repeat=0 -> mult = (1.0 + 0.15 + 0.20 + min(0.30, 0.03 * 3)) / 1.0 = 1.44
    expected = 0.55 * (1000 * 1.44 - 1.05 * 500) / 10000.0
    assert rew_close(e_close) == pytest.approx(expected)
    assert rew_far(e_far) == pytest.approx(expected)

    # Repeat decay divides mult by (1 + 0.35 * repeat), and never charges a whiff/swing penalty.
    r2 = rew_close(Event(move=300, dealt=0))
    assert r2 == pytest.approx(0.0)
    r3 = rew_close(Event(move=300, dealt=1000, hits=1))
    assert r3 == pytest.approx(0.55 * (1000 / (1.0 + 0.35 * 2)) / 10000.0)

    # Orb breaks & round/match win + perfect bonus.
    r_win = rew(Event(result=1, match_result=1, hp=10000, opp_orb_breaks=1, self_orb_breaks=1))
    assert r_win == pytest.approx(1.0 + 0.5 + 0.40 + 0.20 + 0.12 - 0.18)

    # Anti-AFK floor activates only at passive >= 30.
    rew_afk = RLReward.factory("clean_v8")()
    for _ in range(29):
        assert rew_afk(Event(passive=True)) == pytest.approx(0.0)
    assert rew_afk(Event(passive=True)) == pytest.approx(-0.0002)


def test_macro_hold_execution_and_no_early_interrupt():
    m = Macro()
    # Direct action with hold_idx=3 -> HOLD_DURATIONS[3] == 6 identical frames; subsequent calls ignored until q empties.
    out = [m.tick((4, 0, 0, 3), 1)]
    assert len(m.q) == 5
    for _ in range(5):
        out.append(m.tick((5, 1, 0, 0), 1))  # ignored while hold is active
    assert len(m.q) == 0
    assert out == [(-1, 0, 0)] * 6

    # Macro intent != 0 ignores hold_idx and plays exact 3-beat motion.
    m_skill = Macro()
    seq = [m_skill.tick((0, 2, 1, 3), 1)]
    assert len(m_skill.q) == 2
    seq.append(m_skill.tick((4, 0, 0, 3), 1))
    seq.append(m_skill.tick((4, 0, 0, 3), 1))
    assert len(m_skill.q) == 0
    assert seq == [(0, 1, 0), (1, 1, 0), (1, 0, 2)]

    # Spellcard intent == 5 ignores hold_idx (1-frame emit, q stays empty).
    m_spell = Macro()
    assert m_spell.tick((0, 0, 5, 3), 1) == (0, 0, 32)
    assert len(m_spell.q) == 0

    # Legacy 3-tuple still works identically.
    m_leg = Macro()
    assert m_leg.tick((5, 1, 0), 1) == (1, 0, 1)
    assert len(m_leg.q) == 0


def test_decompose_hold_and_split_hold_runs_lossless():
    assert [HOLD_DURATIONS[i] for i in decompose_hold(10)] == [6, 3, 1]
    assert [HOLD_DURATIONS[i] for i in decompose_hold(5)] == [3, 2]
    assert [HOLD_DURATIONS[i] for i in decompose_hold(14)] == [6, 6, 2]
    assert [HOLD_DURATIONS[i] for i in decompose_hold(1)] == [1]

    # Build 16 playable transitions: 10f back, then 1f macro intent (consumes 3f), then 3f fwd+A.
    frames = [_frame(1, p1=w.Fighter(character=5, x=400, face=1, kx=0, ky=0, buttons=0))]
    for seq in range(2, 12):  # 10 transitions of (-1, 0, 0)
        frames.append(_frame(seq, p1=w.Fighter(character=5, x=400, face=1, kx=-1, ky=0, buttons=0)))
    for seq in range(12, 15):  # 3 transitions during macro
        frames.append(_frame(seq, p1=w.Fighter(character=5, x=400, face=1, kx=1, ky=1, buttons=2)))
    for seq in range(15, 18):  # 3 transitions of (1, 0, 1)
        frames.append(_frame(seq, p1=w.Fighter(character=5, x=400, face=1, kx=1, ky=0, buttons=1)))
    labels = [(0, 0)] * len(frames)
    labels[10] = (1, 2)  # 236B macro starting at t=10

    sup, h_sup, hold_y = split_hold_runs(frames, 0, labels, 0, 16)
    # Chunk starts: 0 (6f), 6 (3f), 9 (1f), 10 (macro 3f, h_sup=False), 13 (3f)
    assert [i for i, s in enumerate(sup) if s] == [0, 6, 9, 10, 13]
    assert [i for i, s in enumerate(h_sup) if s] == [0, 6, 9, 13]
    assert [HOLD_DURATIONS[hold_y[i]] for i in (0, 6, 9, 13)] == [6, 3, 1, 3]


def test_v6_model_hold_masking_ppo_and_router(tmp_path):
    ck6 = upgrade_v4_to_v6(_dummy_v4_ckpt(d=16, cid=5))
    assert ck6["config"]["feature_version"] == 6 and ck6["config"]["has_hold"] is True
    net = SokuActorCritic(16, feature_version=6)
    net.load_state_dict(ck6["model_state_dict"])
    weights = torch.ones(8)

    # Verify intent != 0 masks hold gradient in log_prob and policy_stats.
    d = torch.randn(2, 9, requires_grad=True)
    b = torch.randn(2, 6, requires_grad=True)
    i = torch.randn(2, 8, requires_grad=True)
    h = torch.randn(2, 4, requires_grad=True)
    actions = torch.tensor([[0, 0, 0, 3], [0, 0, 2, 3]], dtype=torch.long)
    lp = log_prob((d, b, i, h), actions)
    lp[1].backward(retain_graph=True)
    assert h.grad[1].abs().sum().item() == 0.0
    h.grad.zero_()
    kl, ent = policy_stats((d, b, i, h), (d.detach(), b.detach(), i.detach(), torch.zeros_like(h)), intent=actions[:, 2])
    assert kl[1, 3].item() == 0.0 and ent[1, 3].item() == 0.0
    assert ent[0, 3].item() > 0.0

    # PPO update trains hold head cleanly on 4-col actions and 27-col prior.
    actor, critic = parameter_groups(net)
    opt = torch.optim.Adam([{"params": actor, "lr": 1e-2}, {"params": critic, "lr": 1e-2}])
    T = 16
    feat = features(_frame(1), 0, "cpu", 6)
    cols = [
        feat[0].repeat(T, 1).numpy(),
        feat[1].repeat(T, 1).numpy(),
        feat[2].repeat(T, 1).numpy(),
        feat[3].repeat(T, 1).numpy(),
        torch.zeros((T, 0, 13)).numpy(),
        torch.zeros((T, 1), dtype=torch.bool).numpy(),
    ]
    act_arr = torch.zeros((T, 4), dtype=torch.long)
    act_arr[:, 3] = 3
    roll = dict(
        actor=cols, critic=cols,
        action=act_arr.numpy(),
        prior=torch.zeros((T, 27)).numpy(),
        old=torch.full((T,), -5.0).numpy(),
        hidden=torch.zeros((T, 16)).numpy(),
        value=[0.1 * k for k in range(T)],
        done=[False] * T,
        active=[k % 2 == 0 for k in range(T)],
        reward=[0.05] * T,
        aggression=[1.0] * T,
        bootstrap=0.0,
    )
    stats = update(net, weights, opt, [roll], chunk=8, batch_chunks=2, epochs=2, kl_coef=0.02)
    assert "kl_hold" in stats and "entropy_hold" in stats
    assert net.hold.weight.abs().sum().item() > 0.0

    # Save and round-trip via load_policy + RosterRouter + make_predictor + act.
    ck6["model_state_dict"] = net.state_dict()
    ck6["training"] = {"updates": 1}
    p = tmp_path / "char_5.pt"
    torch.save(ck6, p)
    write_manifest(tmp_path, models={5: {"checkpoint": "char_5.pt", "temperature": 1.0}})
    loaded, _, _ = load_policy(p)
    assert loaded.feature_version == 6 and loaded.has_hold
    router = RosterRouter(tmp_path, use_macro=True)
    pred, info = router.resolve(5)
    assert info.is_specialist
    a_out, h_out = pred(_frame(1), 0, None)
    assert len(a_out) == 4 and 0 <= a_out[3] < 4 and h_out.shape == (1, 16)
    ego, world = act((d[:1].detach(), b[:1].detach(), i[:1].detach(), h[:1].detach()), weights, 1)
    assert len(ego) == 4 and len(world) == 4


def test_v6_batched_bc_run_epoch_trains_hold_head():
    frames = []
    for seq in range(1, 50):
        # 6f holds alternating back and forward+A
        blk = (seq - 1) // 6
        kx = -1 if blk % 2 == 0 else 1
        btns = 1 if blk % 2 == 1 else 0
        frames.append(_frame(
            seq,
            p1=w.Fighter(character=5, x=400, face=1, kx=kx, ky=0, buttons=btns),
            p2=w.Fighter(character=9, x=600, face=-1, kx=-kx, ky=0, buttons=0),
        ))
    net = SokuActorCritic(16, feature_version=6)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    rows = [
        ("m1", {"match_id": "m1", "p1_elo": 2000.0, "p2_elo": 2000.0}, [0, 1]),
        ("m2", {"match_id": "m2", "p1_elo": 2100.0, "p2_elo": 1900.0}, [0, 1]),
    ]
    res = run_epoch(rows, net, torch.device("cpu"), chunk=16, opt=opt,
                    cache={"m1": frames, "m2": frames}, use_mirror=False,
                    delay_frames=2, delay_min=1, batch_size=4)
    assert res["samples"] > 0 and "hold_acc" in res and sum(res["hold_true_hist"]) > 0
    # 6f runs should dominate hold_true_hist[3]
    assert res["hold_true_hist"][3] > res["hold_true_hist"][0]
