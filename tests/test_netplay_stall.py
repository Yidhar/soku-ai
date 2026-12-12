"""giuroll stall ticks (netplay scene ticks that simulate no frame, published with match_state 4) must
not step the policy, burn hold ticks, or wipe the recurrent state when the game resumes."""
import importlib.util
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

from soku_ai import protocol as w

ROOT = Path(__file__).resolve().parents[1]


def _load_run_agent():
    spec = importlib.util.spec_from_file_location("run_agent_stall_mod", ROOT / "scripts/run_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _StubPolicy:
    """Asks for a 4-frame hold whose direction alternates per decision; records what it was shown."""
    hold_durations = (1, 2, 3, 4)
    v8_mode = True
    interruptible = False
    expose_opp_cards = False
    feature_version = 10
    delay = 4
    delay_min = 1

    def __init__(self):
        self.seen = []       # (seq, match_state, had_state)
        self.calls = 0

    def __call__(self, view, side, h):
        self.seen.append((view.seq, int(view.match_state), h is not None))
        direction = 1 + (self.calls // 4) % 2
        self.calls += 1
        return (direction, 0, 0, 3), ("state", self.calls)


def _world(seq, i, ms):
    # P2 (the agent, BattleClient scene 14) walks a little every simulated frame.
    return w.Frame(seq, 0, (w.Fighter(character=0, x=400, face=1, hp=10000),
                            w.Fighter(character=18, x=880 - i, face=-1, hp=10000)),
                   scene_id=14, sub_mode=1, match_state=ms)


def _run(mod, stalls_after, n_frames=12, tmp_log=None):
    policy = _StubPolicy()
    replies = []            # (kind, real_index, wire_seq, input)
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def server():
        conn, _ = srv.accept()
        with conn:
            conn.settimeout(5)
            conn.sendall(w.packet(1, 0, w.HELLO.pack(1, 0, 128)))
            seq = 1
            for i in range(n_frames):
                conn.sendall(w.encode(_world(seq, i, 2)))
                k, rseq, payload = w.receive(conn)
                assert k == 3 and rseq == seq
                replies.append(("frame", i, rseq, w.INPUT.unpack(payload)))
                seq += 1
                for _ in range(stalls_after(i)):
                    conn.sendall(w.encode(_world(seq, i, 4)))      # same world, giuroll pause state
                    k, rseq, payload = w.receive(conn)
                    assert k == 3 and rseq == seq
                    replies.append(("stall", i, rseq, w.INPUT.unpack(payload)))
                    seq += 1
            conn.sendall(w.encode(w.Frame(seq, 0, (w.Fighter(character=0), w.Fighter(character=18)),
                                          scene_id=14, sub_mode=1, p2_wins=2)))

    th = threading.Thread(target=server, daemon=True)
    th.start()
    args = SimpleNamespace(policy="ppo", loop=False, native_lockstep=False, verify_live=False, frames=0)
    agent = mod.Agent(args, predict=policy)
    with socket.create_connection(("127.0.0.1", port), 5) as sock:
        agent.play_connection(sock)
    th.join(timeout=5)
    srv.close()
    return policy, replies


def test_stall_tick_predicate():
    mod = _load_run_agent()
    f = lambda scene, ms: w.Frame(1, 0, (w.Fighter(), w.Fighter()), scene_id=scene, sub_mode=1, match_state=ms)
    assert mod._net_stall_tick(f(13, 4)) and mod._net_stall_tick(f(14, 4))
    assert not any(mod._net_stall_tick(f(14, ms)) for ms in (0, 1, 2, 3, 5))
    assert not mod._net_stall_tick(f(5, 4))            # local scenes are never paused by giuroll


def test_stall_ticks_do_not_step_or_reset_the_policy(tmp_path, monkeypatch):
    mod = _load_run_agent()
    monkeypatch.setattr(mod, "LOG_DIR", tmp_path)
    clean_policy, clean = _run(mod, lambda i: 0)
    # Every simulated frame is followed by three stall ticks (the 2026-12-09 failure pattern), and a
    # long stall sits in the middle of a hold.
    policy, replies = _run(mod, lambda i: 9 if i == 5 else 3)

    frames = [r for r in replies if r[0] == "frame"]
    # One policy step per simulated frame, never on a stall tick, and the state is carried through.
    assert policy.calls == clean_policy.calls == 12
    assert all(ms == 2 for _, ms, _ in policy.seen)
    assert [had for _, _, had in policy.seen] == [False] + [True] * 11
    seqs = [s for s, _, _ in policy.seen]
    assert seqs == list(range(seqs[0], seqs[0] + 12))              # gap-free for the delay line / tracker
    # The executed inputs are identical to a stall-free match: 4-frame holds survive.
    assert [r[3] for r in frames] == [r[3] for r in clean]
    assert len({r[3] for r in frames[:4]}) == 1 and frames[3][3] != frames[4][3]
    # A stall tick is answered with the same input (keeps the bridge lease armed) under its own seq.
    last = None
    for kind, _, _, inp in replies:
        if kind == "stall":
            assert inp == last
        last = inp
    # The match summary records what happened.
    import json
    rows = [json.loads(line) for line in (tmp_path / "matches.jsonl").read_text(encoding="utf8").splitlines()]
    assert rows[-1]["frames"] == 12 and rows[-1]["stall_ticks"] == 11 * 3 + 9
    assert rows[-1]["resets"] == {"start": 1}
    # What the agent was shown is kept for offline comparison with the replay: every packet, stall ticks too.
    import numpy as np
    (trace,) = (tmp_path / "observed").glob("*.npz")
    obs = np.load(trace)
    assert len(obs["size"]) == len(obs["t"]) == len(obs["sent"]) == 12 + 11 * 3 + 9
    assert int(obs["size"].sum()) == len(obs["blob"])
    first = bytes(obs["blob"][: obs["size"][0]])
    body = first[mod.w.HEADER.size:]
    assert mod.w.decode(mod.w.HEADER.unpack(first[: mod.w.HEADER.size])[-1], body).scene_id in (13, 14)


def _run_with_pause(mod, monkeypatch, clock_continues):
    """A > 0.5 s silence of the bridge between frames 5 and 6 (giuroll waiting for the peer). With an extension
    packet whose game clock continues, it is a netplay pause (state kept); a clock jump is a real discontinuity."""
    clock = {"t": 1000.0, "i": 0}
    real_read = mod.Agent.read_frame

    def read_frame(self, reader):
        f = real_read(self, reader)
        i = clock["i"]
        clock["i"] += 1
        clock["t"] += 0.9 if i == 6 else 0.016
        game_time = 100 + i if (clock_continues or i < 6) else 5000 + i
        self.cur_ext = w.Ext(seq=f.seq, time=game_time)
        return f

    monkeypatch.setattr(mod.Agent, "read_frame", read_frame)
    monkeypatch.setattr(mod.time, "perf_counter", lambda: clock["t"])
    return _run(mod, lambda i: 0)


def test_netplay_pause_with_a_continuous_game_clock_keeps_the_state(tmp_path, monkeypatch):
    import json
    mod = _load_run_agent()
    monkeypatch.setattr(mod, "LOG_DIR", tmp_path)
    policy, _ = _run_with_pause(mod, monkeypatch, clock_continues=True)
    assert [had for _, _, had in policy.seen] == [False] + [True] * 11
    row = json.loads((tmp_path / "matches.jsonl").read_text(encoding="utf8").splitlines()[-1])
    assert row["resets"] == {"start": 1} and row["net_pauses"] == 1


def test_wall_gap_with_a_clock_jump_still_resets(tmp_path, monkeypatch):
    mod = _load_run_agent()
    monkeypatch.setattr(mod, "LOG_DIR", tmp_path)
    policy, _ = _run_with_pause(mod, monkeypatch, clock_continues=False)
    assert [had for _, _, had in policy.seen].count(False) == 2
