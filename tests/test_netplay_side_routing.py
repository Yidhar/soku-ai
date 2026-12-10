"""Verify automatic P1/P2 netplay side detection, spectate silence, and RosterRouter switching in run_agent."""
import importlib.util
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import torch

from soku_ai import protocol as w
from soku_ai.model import FEATURE_VERSION, SokuActorCritic
from soku_ai.router import RosterRouter, write_manifest

ROOT = Path(__file__).resolve().parents[1]


def _load_run_agent():
    spec = importlib.util.spec_from_file_location("run_agent_mod", ROOT / "scripts/run_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _save_dummy(path: Path, cid: int | None):
    net = SokuActorCritic(d=16, feature_version=FEATURE_VERSION)
    cfg = {
        "d": 16,
        "wire_version": w.VERSION,
        "feature_version": FEATURE_VERSION,
        "ego_dir": True,
        "delay": 4,
        "delay_min": 1,
        "intent_loss_weights": [1.0] * 8,
    }
    if cid is not None:
        cfg["character"] = cid
    ck = {"config": cfg, "model_state_dict": net.state_dict()}
    if cid is not None:
        ck["training"] = {"updates": 1}
    torch.save(ck, path)


def test_netplay_auto_p1_p2_and_spectate_silence(tmp_path):
    mod = _load_run_agent()
    assert mod._effective_side(w.Frame(1, 0, (w.Fighter(), w.Fighter()), scene_id=13), 1) == 0
    assert mod._effective_side(w.Frame(1, 0, (w.Fighter(), w.Fighter()), scene_id=14), 0) == 1
    assert mod._effective_side(w.Frame(1, 0, (w.Fighter(), w.Fighter()), scene_id=5), 1) == 1
    assert not mod._controllable_frame(w.Frame(1, 0, (w.Fighter(), w.Fighter()), scene_id=15))
    assert not mod._controllable_frame(w.Frame(1, 0, (w.Fighter(), w.Fighter()), scene_id=13, sub_mode=2))
    assert mod._controllable_frame(w.Frame(1, 0, (w.Fighter(), w.Fighter()), scene_id=14, sub_mode=1))

    # Build a tiny roster dir with char_18 (Utsuho), char_6 (Remilia), and fallback
    _save_dummy(tmp_path / "char_18.pt", 18)
    _save_dummy(tmp_path / "char_6.pt", 6)
    _save_dummy(tmp_path / "fallback.pt", None)
    write_manifest(tmp_path)

    router = RosterRouter(tmp_path, use_macro=True, aggression=1.2)
    routed = []
    orig_resolve = router.resolve

    def spy_resolve(cid):
        pred, info = orig_resolve(cid)
        routed.append((cid, info.checkpoint.name, info.is_specialist))
        return pred, info

    router.resolve = spy_resolve

    # Spin up a mock bridge sending:
    # 1. Match 1 as NET-P1 (scene_id=13, P1=Utsuho(18), P2=Reimu(0)), 2 active frames + 1 terminal
    # 2. Spectate frame (scene_id=15) -> must receive ZERO inputs
    # 3. Match 2 as NET-P2 (scene_id=14, P1=Reimu(0), P2=Remilia(6)), 2 active frames + 1 terminal
    # 4. Match 3 as NET-P2 (scene_id=14, P1=Marisa(1), P2=Alice(3)), 1 active frame (hits --frames 5)
    received_seqs = []
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def server():
        conn, _ = srv.accept()
        with conn:
            conn.settimeout(5)
            # Hello capability=1, initial side=0 (P1)
            conn.sendall(w.packet(1, 0, w.HELLO.pack(1, 0, 128)))
            seq = 1
            # Match 1: NET-P1 (scene_id=13)
            for _ in range(2):
                f = w.Frame(seq, 0, (w.Fighter(character=18, x=400, face=1), w.Fighter(character=0, x=880, face=-1)), scene_id=13, sub_mode=1, match_state=2)
                conn.sendall(w.encode(f))
                k, rseq, _ = w.receive(conn)
                assert k == 3 and rseq == seq
                received_seqs.append((13, rseq))
                seq += 1
            # Match 1 terminal
            conn.sendall(w.encode(w.Frame(seq, 0, (w.Fighter(character=18), w.Fighter(character=0)), scene_id=13, sub_mode=1, p1_wins=2)))
            seq += 3
            # Spectate frame (scene_id=15) — client must NOT respond!
            conn.sendall(w.encode(w.Frame(seq, 0, (w.Fighter(character=4), w.Fighter(character=5)), scene_id=15, sub_mode=1)))
            seq += 3
            # Match 2: NET-P2 (scene_id=14)
            for _ in range(2):
                f = w.Frame(seq, 0, (w.Fighter(character=0, x=400, face=1), w.Fighter(character=6, x=880, face=-1)), scene_id=14, sub_mode=1, match_state=2)
                conn.sendall(w.encode(f))
                k, rseq, _ = w.receive(conn)
                assert k == 3 and rseq == seq
                received_seqs.append((14, rseq))
                seq += 1
            # Match 2 terminal
            conn.sendall(w.encode(w.Frame(seq, 0, (w.Fighter(character=0), w.Fighter(character=6)), scene_id=14, sub_mode=1, p2_wins=2)))
            seq += 3
            # Match 3: NET-P2 fallback (Alice=3)
            f = w.Frame(seq, 0, (w.Fighter(character=1, x=400, face=1), w.Fighter(character=3, x=880, face=-1)), scene_id=14, sub_mode=1, match_state=2)
            conn.sendall(w.encode(f))
            k, rseq, _ = w.receive(conn)
            assert k == 3 and rseq == seq
            received_seqs.append((14, rseq))

    th = threading.Thread(target=server, daemon=True)
    th.start()
    args = SimpleNamespace(policy="ppo", loop=True, native_lockstep=False, verify_live=False, frames=5)
    agent = mod.Agent(args, router=router)
    with socket.create_connection(("127.0.0.1", port), 5) as sock:
        agent.play_connection(sock)
    th.join(timeout=5)
    srv.close()

    assert [sc for sc, _ in received_seqs] == [13, 13, 14, 14, 14]
    assert routed == [
        (18, "char_18.pt", True),
        (6, "char_6.pt", True),
        (3, "fallback.pt", False),
    ]


def test_structured_decoding_gates_and_router_manifest(tmp_path, monkeypatch):
    import pytest
    from soku_ai import policy

    _save_dummy(tmp_path / "char_5.pt", 5)
    ck = policy.read_inference_checkpoint(tmp_path / "char_5.pt")

    # Force deterministic logits: ego dir 4 (back) dominant, buttons [0.20, 0.015, 0.40, 0.10, 0.99, 0.99]
    def _logits(p):
        import math
        return math.log(p / (1.0 - p))

    fixed_d = torch.tensor([[-8.0, -8.0, -8.0, -8.0, 8.0, -8.0, -8.0, -8.0, -8.0]])
    fixed_b = torch.tensor([[_logits(p) for p in (0.20, 0.015, 0.40, 0.10, 0.99, 0.99)]])
    fixed_i = torch.zeros(1, 8)
    monkeypatch.setattr(policy.SokuActorCritic, "policy_encoded",
                        lambda self, *a, **kw: ((fixed_d, fixed_b, fixed_i), None))

    # 1. guard_gate=0.35 suppresses A(0.20), B(0.015), D(0.10) when holding back, preserves C(0.40) and SW/SC(0.99)
    pred = policy.make_predictor(ck, 2200, 0, 0.70, 1.0, btn_floor=0.02, guard_gate=0.35, far_a_floor=0.25)
    f_p2 = w.Frame(1, 0, (w.Fighter(character=9, x=400, face=1), w.Fighter(character=5, x=550, face=-1)), scene_id=14)
    torch.manual_seed(0)
    seen_bits = 0
    for _ in range(40):
        (d_idx, btns, _), _ = pred(f_p2, 1, None)
        assert d_idx == 5  # ego back (4) flipped for face=-1 -> world right (5)
        seen_bits |= btns
    assert (seen_bits & (1 | 2 | 8)) == 0, "A/B/D below guard_gate must stay suppressed while blocking"
    assert (seen_bits & 4) != 0 and (seen_bits & 16) != 0 and (seen_bits & 32) != 0

    # 2. far_a_floor=0.25 suppresses A(0.20) beyond 280px even when NOT holding back, but allows A at close range
    fixed_d_fwd = torch.tensor([[-8.0, -8.0, -8.0, -8.0, -8.0, 8.0, -8.0, -8.0, -8.0]])
    monkeypatch.setattr(policy.SokuActorCritic, "policy_encoded",
                        lambda self, *a, **kw: ((fixed_d_fwd, fixed_b, fixed_i), None))
    f_far = w.Frame(1, 0, (w.Fighter(character=5, x=200, face=1), w.Fighter(character=9, x=600, face=-1)), scene_id=13)
    f_close = w.Frame(1, 0, (w.Fighter(character=5, x=400, face=1), w.Fighter(character=9, x=550, face=-1)), scene_id=13)
    far_a = sum((pred(f_far, 0, None)[0][1] & 1) for _ in range(40))
    close_a = sum((pred(f_close, 0, None)[0][1] & 1) for _ in range(40))
    assert far_a == 0 and close_a > 0

    # 3. Manifest loading & CLI override + validation
    write_manifest(tmp_path, models={5: {
        "checkpoint": "char_5.pt", "temperature": 0.70, "btn_temperature": 1.0,
        "btn_floor": 0.02, "guard_gate": 0.35, "far_a_floor": 0.25,
    }})
    r = RosterRouter(tmp_path)
    _, info = r.resolve(5)
    assert (info.temperature, info.btn_floor, info.guard_gate, info.far_a_floor) == (0.70, 0.02, 0.35, 0.25)
    _, ov = RosterRouter(tmp_path, btn_floor=0.0, guard_gate=0.40).resolve(5)
    assert (ov.btn_floor, ov.guard_gate, ov.far_a_floor) == (0.0, 0.40, 0.25)
    with pytest.raises(ValueError):
        RosterRouter(tmp_path, guard_gate=1.0)


def test_netplay_zero_extra_delay_preserves_fair_mask():
    mod = _load_run_agent()
    observed = []

    def fake_predict(view, side, h):
        observed.append((view.seq, view.players[1 - side].face, view.players[1 - side].cards, view.players[1 - side].kx))
        return (0, 0, 0), h
    fake_predict.delay = 4
    fake_predict.delay_min = 1

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def server():
        conn, _ = srv.accept()
        with conn:
            conn.settimeout(5)
            conn.sendall(w.packet(1, 0, w.HELLO.pack(1, 0, 128)))
            f1 = w.Frame(1, 0, (w.Fighter(character=5, x=400, face=1),
                                w.Fighter(character=9, x=700, face=-1, cards=(10, 11, 12, 13, 14), kx=1)),
                         scene_id=13, sub_mode=1, match_state=2)
            conn.sendall(w.encode(f1))
            assert w.receive(conn)[0] == 3
            f2 = w.Frame(2, 0, (w.Fighter(character=5, x=400, face=1),
                                w.Fighter(character=9, x=700, face=-1)),
                         scene_id=13, sub_mode=1, p1_wins=2)
            conn.sendall(w.encode(f2))

    th = threading.Thread(target=server, daemon=True)
    th.start()
    args = SimpleNamespace(policy="ppo", loop=False, native_lockstep=False, verify_live=False, frames=1, netplay_delay=0)
    agent = mod.Agent(args, predict=fake_predict)
    with socket.create_connection(("127.0.0.1", port), 5) as sock:
        agent.play_connection(sock)
    th.join(timeout=5)
    srv.close()

    # On frame 1 in netplay with netplay_delay=0: opponent is IMMEDIATELY visible (face=-1, not lagged unknown face=0),
    # while private opponent fields (cards, kx) remain strictly fair-masked!
    assert observed == [(1, -1, (65535, 65535, 65535, 65535, 65535), 0)]
