"""Phase 8 (v7) tests: authoritative card costs, char-scoped card embeddings, v7 GRU+hold without shortcut, and executed-key ActionHistory alignment."""
import json
import math
from pathlib import Path
import pytest
import torch

from soku_ai import protocol as w
from soku_ai.cards import CARD_VOCAB_SIZE, SPELLCARD_COSTS, SYSTEM_CARD_IDS, card_cost, char_scoped_card_id, hand_card_features
from soku_ai.env import Macro
from soku_ai.model import ActionHistory, PREV_ACTION_DIM, SokuActorCritic, features
from soku_ai.policy import load_policy, make_predictor
from soku_ai.ppo import parameter_groups, update
from soku_ai.router import RosterRouter, write_manifest
from soku_ai.train_bc import run_epoch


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


def test_card_cost_table_covers_all_20_chars_and_pro_decks():
    assert set(SPELLCARD_COSTS.keys()) == set(range(20))
    for ch, spells in SPELLCARD_COSTS.items():
        assert len(spells) >= 9
        for cid, cost in spells.items():
            assert 200 <= cid < 256
            assert 1 <= cost <= 5
            assert card_cost(ch, cid) == cost
    for sys_id in SYSTEM_CARD_IDS:
        assert card_cost(0, sys_id) == (0 if sys_id == 12 else 1)
    assert card_cost(5, 100) == 1
    assert card_cost(5, 65535) == 0

    # Zero collisions for character-scoped card IDs across all 20 chars x (100..255).
    seen = set()
    for ch in range(20):
        for cid in range(100, 256):
            idx = char_scoped_card_id(ch, cid)
            assert 101 <= idx < CARD_VOCAB_SIZE
            assert idx not in seen
            seen.add(idx)
    # System cards are shared across characters; empty maps to 0.
    assert char_scoped_card_id(0, 12) == char_scoped_card_id(9, 12) == 13
    assert char_scoped_card_id(0, 65535) == 0

    # Cross-check against real pro_decks_v1.json if present in repo.
    decks_path = Path(__file__).resolve().parents[1] / "data" / "pro_decks_v1.json"
    if decks_path.is_file():
        decks = json.loads(decks_path.read_text(encoding="utf8"))
        for k, entries in decks.items():
            if not str(k).isdigit():
                continue
            ch = int(k)
            for item in entries:
                for cid in item["cards"]:
                    if cid < 100:
                        assert cid in SYSTEM_CARD_IDS
                    elif cid >= 200:
                        assert cid in SPELLCARD_COSTS[ch]


def test_v7_hand_card_features_and_zero_opp_leakage():
    assert hand_card_features(0, (65535,) * 5) == [0.0] * 9

    # Reimu (0): c0=201 (5-cost), c1=208 (1-cost), c2=0 (system), hand_count=3
    feats = hand_card_features(0, (201, 208, 0, 65535, 65535))
    assert feats == pytest.approx([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.2])

    # Same cards with 5 cards in hand -> c0_can_cast flips to 1.0
    feats5 = hand_card_features(0, (201, 208, 0, 100, 101))
    assert feats5[5] == 1.0

    # v7 features: 83 numeric dims, zero opponent card leakage into numeric, distinct char-scoped card IDs.
    f_a = _frame(1, p1=w.Fighter(character=0, cards=(200, 100, 0, 65535, 65535)),
                 p2=w.Fighter(character=1, cards=(200, 65535, 65535, 65535, 65535)))
    f_b = _frame(1, p1=w.Fighter(character=0, cards=(200, 100, 0, 65535, 65535)),
                 p2=w.Fighter(character=1, cards=(65535,) * 5))
    num_a, _, cards_a, _, _ = features(f_a, 0, "cpu", 7)
    num_b, _, cards_b, _, _ = features(f_b, 0, "cpu", 7)
    assert num_a.shape == (1, 83)
    assert torch.allclose(num_a, num_b)
    # Reimu's 200 vs Marisa's 200 map to distinct embedding indices.
    assert cards_a[0, 0].item() != cards_a[0, 5].item()
    assert cards_b[0, 5].item() == 0


def test_v7_architecture_no_continuity_shortcut_and_ppo_update():
    net = SokuActorCritic(16, feature_version=7)
    assert net.has_hold and net.uses_prev_action
    assert not hasattr(net, "action_continuity")
    assert net.hold.weight.shape == (4, 16)
    assert net.gru.weight_ih.shape == (48, 16 + 10 + PREV_ACTION_DIM)
    assert net.actor.card.num_embeddings == CARD_VOCAB_SIZE
    assert net.actor.query[0].in_features == 163

    weights = torch.ones(8)
    actor, critic = parameter_groups(net)
    opt = torch.optim.Adam([{"params": actor, "lr": 1e-2}, {"params": critic, "lr": 1e-2}])
    T = 16
    feat = features(_frame(1), 0, "cpu", 7)
    cols = [
        feat[0].repeat(T, 1).numpy(),
        feat[1].repeat(T, 1).numpy(),
        feat[2].repeat(T, 1).numpy(),
        feat[3].repeat(T, 1).numpy(),
        torch.zeros((T, 0, 13)).numpy(),
        torch.zeros((T, 1), dtype=torch.bool).numpy(),
    ]
    pa = torch.zeros((T, PREV_ACTION_DIM))
    pa[:, 4] = 1.0
    act_arr = torch.zeros((T, 4), dtype=torch.long)
    act_arr[:, 3] = 2
    roll = dict(
        actor=cols, critic=cols,
        action=act_arr.numpy(),
        prev_action=pa.numpy(),
        prior=torch.zeros((T, 27)).numpy(),
        old=torch.full((T,), -5.0).numpy(),
        hidden=torch.zeros((T, 16)).numpy(),
        value=[0.1 * k for k in range(T)],
        done=[False] * T,
        active=[k % 3 == 0 for k in range(T)],
        reward=[0.05] * T,
        aggression=[1.0] * T,
        bootstrap=0.0,
    )
    before_hold = net.hold.weight.detach().clone()
    before_pa = net.gru.weight_ih[:, -PREV_ACTION_DIM:].detach().clone()
    stats = update(net, weights, opt, [roll], chunk=8, batch_chunks=2, epochs=2, kl_coef=0.02)
    assert "kl_hold" in stats and "entropy_hold" in stats
    assert not torch.allclose(net.hold.weight, before_hold)
    assert not torch.allclose(net.gru.weight_ih[:, -PREV_ACTION_DIM:], before_pa)


def test_v7_executed_key_history_alignment_during_hold_and_macro(tmp_path):
    net = SokuActorCritic(16, feature_version=7).eval()
    ck7 = {
        "config": {
            "d": 16, "character": 5, "wire_version": w.VERSION, "feature_version": 7,
            "has_hold": True, "uses_prev_action": True, "ego_dir": True,
            "delay": 4, "delay_min": 1, "intent_loss_weights": [1.0] * 8,
        },
        "model_state_dict": net.state_dict(),
        "training": {"updates": 1},
    }
    p = tmp_path / "char_5.pt"
    torch.save(ck7, p)
    write_manifest(tmp_path, models={5: {"checkpoint": "char_5.pt", "temperature": 1.0}})
    loaded, _, _ = load_policy(p)
    assert loaded.feature_version == 7
    router = RosterRouter(tmp_path, use_macro=True)
    pred, _ = router.resolve(5)

    # Simulate run_agent loop: defer_hist=True + update_world(sent, face) tracks ACTUAL Macro output.
    macro = Macro()
    f = _frame(1, p1=w.Fighter(character=5, x=400, face=1), p2=w.Fighter(character=9, x=600, face=-1))
    _, h = pred(f, 0, None, defer_hist=True)
    # Initial history is still untouched before update_world!
    assert h[1].prev_dir is None and h[1].dir_hold == 0

    # Tick 1: commit a 6f hold of back (dir=4, btn=0, intent=0, hold=3 -> 6 frames).
    sent = macro.tick((4, 0, 0, 3), 1)
    assert sent == (-1, 0, 0)
    h[1].update_world(sent, 1)
    assert h[1].prev_dir == 4 and h[1].dir_hold == 1

    # Ticks 2..6: even if policy suggests fwd+A (dir=5, btn=1), Macro emits back (-1,0,0) and hist tracks back!
    for expected_hold in range(2, 7):
        _, h = pred(f, 0, h, defer_hist=True)
        sent = macro.tick((5, 1, 0, 0), 1)
        assert sent == (-1, 0, 0)
        h[1].update_world(sent, 1)
        assert h[1].prev_dir == 4 and h[1].prev_btns == 0 and h[1].dir_hold == expected_hold

    # Next: 3-beat 236B macro (intent=1, btn=2) tracks actual (2 -> 3 -> 5+B) in ActionHistory!
    expected_dirs = [(2, 0), (3, 0), (5, 2)]
    for exp_d, exp_b in expected_dirs:
        _, h = pred(f, 0, h, defer_hist=True)
        sent = macro.tick((0, 2, 1, 3), 1)
        h[1].update_world(sent, 1)
        assert (h[1].prev_dir, h[1].prev_btns) == (exp_d, exp_b)


def test_v7_batched_bc_trains_hold_prev_action_and_cards():
    frames = []
    for seq in range(1, 50):
        blk = (seq - 1) // 6
        kx = -1 if blk % 2 == 0 else 1
        btns = 32 if seq == 25 else (16 if seq == 13 else (1 if blk % 2 == 1 else 0))
        frames.append(_frame(
            seq,
            p1=w.Fighter(character=5, x=400, face=1, kx=kx, ky=0, buttons=btns,
                         cards=(200, 100, 0, 65535, 65535)),
            p2=w.Fighter(character=9, x=600, face=-1, kx=-kx, ky=0, buttons=0,
                         cards=(200, 65535, 65535, 65535, 65535)),
        ))
    net = SokuActorCritic(16, feature_version=7)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    rows = [
        ("m1", {"match_id": "m1", "p1_elo": 2000.0, "p2_elo": 2000.0}, [0, 1]),
        ("m2", {"match_id": "m2", "p1_elo": 2100.0, "p2_elo": 1900.0}, [0, 1]),
    ]
    before_card = net.actor.card.weight.detach().clone()
    before_pa = net.gru.weight_ih[:, -PREV_ACTION_DIM:].detach().clone()
    res = run_epoch(rows, net, torch.device("cpu"), chunk=16, opt=opt,
                    cache={"m1": frames, "m2": frames}, use_mirror=False,
                    delay_frames=2, delay_min=1, prev_action_dropout=0.30, batch_size=4)
    assert res["samples"] > 0 and "hold_acc" in res
    assert "change_card_f1" in res and "spell_btn_f1" in res
    assert not torch.allclose(net.actor.card.weight, before_card)
    assert not torch.allclose(net.gru.weight_ih[:, -PREV_ACTION_DIM:], before_pa)


def test_v7_bc_uses_joint_button_nll_sum():
    # With zeroed heads, joint NLL over 6 independent Bernoulli buttons is 6 * ln(2) ≈ 4.159,
    # whereas legacy mean(1) is ln(2) ≈ 0.693. Combined with dir ln(9)=2.197, hold ln(4)=1.386,
    # intent ln(8)=2.079 (weights=1), total loss must exceed 9.0 (not ~6.3).
    frames = [
        _frame(seq, p1=w.Fighter(character=5, x=400, face=1, kx=0, ky=0, buttons=0),
               p2=w.Fighter(character=9, x=600, face=-1, kx=0, ky=0, buttons=0))
        for seq in range(1, 20)
    ]
    net = SokuActorCritic(16, feature_version=7).eval()
    for head in (net.direction, net.buttons, net.intent, net.hold):
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
    rows = [("m1", {"match_id": "m1", "p1_elo": 2000.0, "p2_elo": 2000.0}, [0])]
    res = run_epoch(rows, net, torch.device("cpu"), chunk=16, opt=None,
                    cache={"m1": frames}, use_mirror=False, intent_weights=[1.0] * 8,
                    delay_frames=1, delay_min=1, batch_size=1)
    expected = math.log(9) + 6 * math.log(2) + math.log(8) + math.log(4)
    assert abs(res["loss"] - expected) < 0.05
