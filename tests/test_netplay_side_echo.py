"""The netplay scene id does not say which fighter the agent drives: with lobby/relay hosting the local game
can run the BattleServer scene (13) while the local player is P2. The agent must follow its input echo."""
import importlib.util
import random
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

from soku_ai import protocol as w

ROOT = Path(__file__).resolve().parents[1]


def _load_run_agent():
    spec = importlib.util.spec_from_file_location("run_agent_side_mod", ROOT / "scripts/run_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frame(e0, e1):
    return w.Frame(1, 0, (w.Fighter(kx=e0[0], ky=e0[1], buttons=e0[2]), w.Fighter(kx=e1[0], ky=e1[1], buttons=e1[2])),
                   scene_id=13, sub_mode=1, match_state=2)


def _drive(mod, lag, echo_side, n=400, busy=True, seed=0):
    """Feed a SideEcho n frames in which `echo_side` executes our inputs `lag` frames late."""
    rng = random.Random(seed)
    echo = mod.SideEcho()
    sent, verdicts = [], []
    ours = other = (0, 0, 0)
    for i in range(n):
        mine = sent[i - lag] if i >= lag else (0, 0, 0)
        if i % 7 == 0:   # the opponent is a different player: other timing, plenty of neutral frames
            other = rng.choice([(0, 0, 0), (0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (1, 0, 1), (0, 0, 2)])
        pair = (mine, other) if echo_side == 0 else (other, mine)
        verdicts.append(echo.feed(_frame(*pair)))
        if i % 5 == 0:
            ours = rng.choice([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (-1, 1, 0), (1, 0, 1), (0, 0, 4), (0, 0, 0)]) if busy else (0, 0, 0)
        sent.append(ours)
        echo.push(ours)
    return verdicts


def test_echo_finds_the_driven_side_at_any_netplay_lag():
    mod = _load_run_agent()
    for lag in (1, 3, 5, 8):
        for side in (0, 1):
            verdicts = [v for v in _drive(mod, lag, side, seed=lag * 2 + side) if v is not None]
            assert verdicts and set(verdicts) == {side}, (lag, side, verdicts[:5])


def test_echo_stays_silent_without_evidence():
    mod = _load_run_agent()
    assert not any(v is not None for v in _drive(mod, 3, 1, busy=False))     # we sent nothing but neutral
    assert not any(v is not None for v in _drive(mod, 3, 1, n=80))           # too short to judge


class _StubPolicy:
    hold_durations = (1, 2, 3, 4)
    v8_mode = True
    interruptible = False
    expose_opp_cards = False
    feature_version = 10
    delay = 4
    delay_min = 1

    def __init__(self):
        self.sides = []
        self.calls = 0

    def __call__(self, view, side, h):
        self.sides.append(side)
        direction = 1 + (self.calls // 2) % 6      # keeps changing, like live play
        self.calls += 1
        return (direction, 0, 0, 1), ("state", self.calls)


def _play(mod, agent, policy_sides, n_frames=260, lag=3):
    """One match on scene 13 in which the agent's inputs come back on P2."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def server():
        conn, _ = srv.accept()
        with conn:
            conn.settimeout(5)
            conn.sendall(w.packet(1, 0, w.HELLO.pack(1, 0, 128)))     # bridge: scene 13 -> "you are P1"
            got = []
            for i in range(n_frames):
                mine = got[i - lag] if i >= lag else (0, 0, 0)
                theirs = ((1, 0, 0), (0, 0, 0), (0, 1, 0), (0, 0, 2))[(i // 9) % 4]
                conn.sendall(w.encode(w.Frame(
                    i + 1, 0,
                    (w.Fighter(character=3, x=400, face=1, kx=theirs[0], ky=theirs[1], buttons=theirs[2]),
                     w.Fighter(character=18, x=880, face=-1, kx=mine[0], ky=mine[1], buttons=mine[2])),
                    scene_id=13, sub_mode=1, match_state=2)))
                k, _, payload = w.receive(conn)
                assert k == 3
                got.append(w.INPUT.unpack(payload))
            conn.sendall(w.encode(w.Frame(n_frames + 1, 0, (w.Fighter(character=3), w.Fighter(character=18)),
                                          scene_id=13, sub_mode=1, p1_wins=2)))

    th = threading.Thread(target=server, daemon=True)
    th.start()
    with socket.create_connection(("127.0.0.1", port), 5) as sock:
        agent.play_connection(sock)
    th.join(timeout=5)
    srv.close()


def test_agent_switches_to_the_side_its_inputs_drive_and_keeps_it_for_the_rematch(tmp_path, monkeypatch):
    mod = _load_run_agent()
    monkeypatch.setattr(mod, "LOG_DIR", tmp_path)
    policy = _StubPolicy()
    args = SimpleNamespace(policy="ppo", loop=False, native_lockstep=False, verify_live=False, frames=0)
    agent = mod.Agent(args, predict=policy)
    _play(mod, agent, policy.sides)
    first = list(policy.sides)
    assert first[0] == 0 and first[-1] == 1                  # started from the scene's guess, ended on the echo
    switch = first.index(1)
    assert switch <= 150 and set(first[switch:]) == {1}      # within ~2.5 s, and no flapping afterwards
    assert agent.net_side == {13: 1}
    policy.sides.clear()
    _play(mod, agent, policy.sides)                          # rematch: right seat from the first frame
    assert set(policy.sides) == {1}
    import json
    rows = [json.loads(line) for line in (tmp_path / "matches.jsonl").read_text(encoding="utf8").splitlines()]
    assert [r["side_fixes"] for r in rows] == [1, 0]
    assert "our inputs drive P2" in (tmp_path / "agent.log").read_text(encoding="utf8")
