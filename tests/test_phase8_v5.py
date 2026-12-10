"""Phase 8 (v5) tests: zero-shock v4->v5 upgrade, prev_action BPTT gradients, human_v8 rewards, and router inference."""
import torch

from soku_ai import protocol as w
from soku_ai.model import (
    ActionHistory,
    PREV_ACTION_DIM,
    SokuActorCritic,
    features,
    upgrade_v4_to_v5,
)
from soku_ai.policy import load_policy, make_predictor
from soku_ai.ppo import parameter_groups, update
from soku_ai.rewards import Detector, RLReward
from soku_ai.router import RosterRouter, write_manifest
from soku_ai.telemetry import Metrics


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


def test_v4_to_v5_zero_shock_equivalence():
    ck4 = _dummy_v4_ckpt(d=16, cid=5)
    ck5 = upgrade_v4_to_v5(ck4)
    assert ck5["config"]["feature_version"] == 5
    assert ck5["model_state_dict"]["gru.weight_ih"].shape == (48, 16 + 10 + PREV_ACTION_DIM)
    assert ck5["model_state_dict"]["action_continuity.weight"].shape == (15, PREV_ACTION_DIM)
    assert ck5["model_state_dict"]["action_continuity.weight"].abs().sum().item() == 0.0

    n4 = SokuActorCritic(16, feature_version=4).eval()
    n4.load_state_dict(ck4["model_state_dict"])
    n5 = SokuActorCritic(16, feature_version=5).eval()
    n5.load_state_dict(ck5["model_state_dict"])

    elo, style = torch.tensor([2200.0]), torch.tensor([0])
    h4 = h5 = None
    hist = ActionHistory()
    with torch.inference_mode():
        for seq in range(1, 6):
            f = _frame(seq)
            s4 = features(f, 0, "cpu", 4)
            s5 = features(f, 0, "cpu", 5)
            heads4, v4, h4 = n4(s4, s4, elo, style, h4, 1.2)
            heads5, v5, h5 = n5(s5, s5, elo, style, h5, 1.2, hist.vector())
            for a, b in zip(heads4, heads5):
                assert (a - b).abs().max().item() < 1e-6
            assert (v4 - v5).abs().max().item() < 1e-6
            hist.update(seq % 9, seq & 63)


def test_v5_ppo_update_trains_prev_action_columns():
    ck5 = upgrade_v4_to_v5(_dummy_v4_ckpt(d=16, cid=5))
    net = SokuActorCritic(16, feature_version=5)
    net.load_state_dict(ck5["model_state_dict"])
    weights = torch.ones(8)
    actor, critic = parameter_groups(net)
    opt = torch.optim.Adam([{"params": actor, "lr": 1e-2}, {"params": critic, "lr": 1e-2}])

    T = 16
    f = _frame(1)
    feat = features(f, 0, "cpu", 5)
    # Build one synthetic worker rollout with non-zero prev_action
    actor_cols = [
        feat[0].repeat(T, 1).numpy(),
        feat[1].repeat(T, 1).numpy(),
        feat[2].repeat(T, 1).numpy(),
        feat[3].repeat(T, 1).numpy(),
        torch.zeros((T, 0, 13)).numpy(),
        torch.zeros((T, 1), dtype=torch.bool).numpy(),
    ]
    pa = torch.zeros((T, PREV_ACTION_DIM))
    pa[:, 4] = 1.0
    pa[:, 15] = 0.5
    roll = dict(
        actor=actor_cols,
        critic=actor_cols,
        action=torch.zeros((T, 3), dtype=torch.long).numpy(),
        prev_action=pa.numpy(),
        prior=torch.zeros((T, 23)).numpy(),
        old=torch.full((T,), -5.0).numpy(),
        hidden=torch.zeros((T, 16)).numpy(),
        value=[0.1 * i for i in range(T)],
        done=[False] * T,
        active=[True] * T,
        reward=[0.05] * T,
        aggression=[1.2] * T,
        bootstrap=0.0,
    )
    assert net.gru.weight_ih[:, -PREV_ACTION_DIM:].abs().sum().item() == 0.0
    assert net.action_continuity.weight.abs().sum().item() == 0.0
    stats = update(net, weights, opt, [roll], chunk=8, batch_chunks=2, epochs=2,
                   kl_coef=0.02, kl_btn_scale=0.25, kl_dir_scale=0.5, entropy_btn_scale=0.25)
    assert stats["kl"] >= 0.0
    assert net.gru.weight_ih[:, -PREV_ACTION_DIM:].abs().sum().item() > 0.0
    assert net.action_continuity.weight.abs().sum().item() > 0.0


def test_human_v8_detector_and_reward_signals():
    det = Detector(0)
    rew = RLReward.factory("human_v8", aggression=1.0)()
    m = Metrics()

    # 1. Instant direction flip + far whiff A at 350px
    f1 = _frame(1, p1=w.Fighter(x=300, face=1, action=0, spirit=1000), p2=w.Fighter(x=650, face=-1))
    f2 = _frame(2, p1=w.Fighter(x=300, face=1, action=0, spirit=1000), p2=w.Fighter(x=650, face=-1))
    f3 = _frame(3, p1=w.Fighter(x=300, face=1, action=0, spirit=1000), p2=w.Fighter(x=650, face=-1))
    e1 = det.update(f1, f2, sent=(1, 0, 0))
    e2 = det.update(f2, f3, sent=(-1, 0, 1))
    assert not e1.dir_flip and not e1.key_change and e2.dir_flip and e2.key_change and e2.far_whiff_a
    r_bad = rew(e2)
    assert r_bad < 0.0
    # Steady hold produces zero key_change penalty; changing key incurs key_change_penalty.
    e_hold = det.update(f1, f2, sent=(-1, 0, 1))
    assert not e_hold.key_change
    r_hold = rew(e_hold)
    e_chg = det.update(f1, f2, sent=(0, 0, 0))
    assert e_chg.key_change
    assert rew(e_chg) < r_hold

    # 2. Clean guard onset -> guard counter hit with spellcard
    f4 = _frame(4, p1=w.Fighter(x=500, face=1, action=150, spirit=800), p2=w.Fighter(x=620, face=-1, hp=10000))
    e3 = det.update(f3, f4, sent=(-1, 0, 0))
    assert e3.self_blockstun and e3.self_guard_onset and not e3.far_whiff_a
    r_guard = rew(e3)
    assert r_guard > 0.005

    f5 = _frame(5, p1=w.Fighter(x=500, face=1, action=605, spirit=800), p2=w.Fighter(x=620, face=-1, hp=8000))
    e4 = det.update(f4, f5, sent=(0, 0, 32))
    assert e4.guard_counter and e4.spell_dealt == 2000
    r_counter = rew(e4)
    assert r_counter > 0.15

    for e in (e1, e2, e3, e4):
        m.add(e)
    rep = m.report(extended=True)
    assert rep["self_guards"] == 1 and rep["guard_counters"] == 1
    assert rep["far_whiff_a"] == 1 and rep["spell_dmg_share"] == 1.0


def test_v5_predictor_and_router_roundtrip(tmp_path):
    ck5 = upgrade_v4_to_v5(_dummy_v4_ckpt(d=16, cid=5))
    ck5["training"] = {"updates": 1}
    path = tmp_path / "char_5.pt"
    torch.save(ck5, path)
    write_manifest(tmp_path, models={5: {"checkpoint": "char_5.pt", "temperature": 0.7, "guard_gate": 0.35}})

    net, _, _ = load_policy(path)
    assert net.feature_version == 5
    router = RosterRouter(tmp_path, use_macro=True, aggression=1.2)
    pred, info = router.resolve(5)
    assert info.is_specialist and info.temperature == 0.7

    f = _frame(1, p1=w.Fighter(character=9, x=400, face=1), p2=w.Fighter(character=5, x=560, face=-1))
    act1, h1 = pred(f, 1, None)
    assert isinstance(h1, tuple) and len(h1) == 2 and h1[1].dir_hold == 1
    act2, h2 = pred(f, 1, h1)
    assert h2[1].prev_dir is not None and 0 <= act2[0] < 9

    # Legacy v5 checkpoint without action_continuity.weight loads cleanly with zeros.
    ck_legacy = {
        "config": dict(ck5["config"]),
        "model_state_dict": {k: v for k, v in ck5["model_state_dict"].items() if k != "action_continuity.weight"},
        "training": {"updates": 1},
    }
    legacy_path = tmp_path / "legacy_v5.pt"
    torch.save(ck_legacy, legacy_path)
    net_leg, _, _ = load_policy(legacy_path)
    assert net_leg.action_continuity.weight.abs().sum().item() == 0.0
    pred_leg = make_predictor(ck_legacy, 2200.0, 0, 0.7)
    act_leg, _ = pred_leg(f, 0, None)
    assert 0 <= act_leg[0] < 9


def test_v5_bc_run_epoch_trains_continuity():
    from soku_ai.train_bc import run_epoch
    frames = []
    for seq in range(1, 36):
        # Hold back for 10 frames, then hold forward+A for 10 frames, etc.
        kx = -1 if (seq // 10) % 2 == 0 else 1
        btns = 1 if (seq // 10) % 2 == 1 else 0
        frames.append(_frame(
            seq,
            p1=w.Fighter(character=5, x=400, face=1, kx=kx, ky=0, buttons=btns),
            p2=w.Fighter(character=9, x=600, face=-1),
        ))
    net = SokuActorCritic(16, feature_version=5)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    rows = [("mem", {"match_id": "m1", "p1_elo": 2000.0, "p2_elo": 2000.0}, [0])]
    assert net.action_continuity.weight.abs().sum().item() == 0.0
    res = run_epoch(rows, net, torch.device("cpu"), chunk=16, opt=opt, cache={"mem": frames},
                    use_mirror=False, delay_frames=2, delay_min=1, prev_action_dropout=0.2)
    assert res["samples"] > 0
    assert net.action_continuity.weight.abs().sum().item() > 0.0
    assert net.gru.weight_ih[:, -PREV_ACTION_DIM:].abs().sum().item() > 0.0
