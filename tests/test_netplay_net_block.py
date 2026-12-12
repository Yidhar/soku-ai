"""run_agent's per-match summary of the bridge's netplay block (protocol.ExtNet in the extension packets):
a netplay match streamed through a socket like the bridge does (--ext), summary row in matches.jsonl."""
import importlib.util
import json
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

from soku_ai import protocol as w

ROOT = Path(__file__).resolve().parents[1]


def _load_run_agent():
    spec = importlib.util.spec_from_file_location("run_agent_net_mod", ROOT / "scripts/run_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _StubPolicy:
    hold_durations = (1, 2, 3, 4)
    v8_mode = True
    interruptible = False
    expose_opp_cards = False
    feature_version = 10
    delay = 4
    delay_min = 1

    def __call__(self, view, side, h):
        return (1, 0, 0, 1), None


def _net(i):
    """Frame i's block: delay 2, 0..3 speculative frames, a 4-deep rollback every 10th frame, a 2-tick stall
    before every 25th frame."""
    return w.ExtNet(local_delay=2, spec_frames=i % 4, rollback_depth=4 if i % 10 == 0 else 0,
                    rollbacks=1 if i % 10 == 0 else 0, stall_ticks=2 if i % 25 == 0 else 0, giuroll=3, is_host=1)


def _play(agent, n_frames=200, net=True):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def send(conn, f, i):
        conn.sendall(w.encode(f))
        e = w.Ext(f.seq, flags=w.EXT_NET if net else 0, net=_net(i) if net else None)
        conn.sendall(w.encode_ext(e))

    def server():
        conn, _ = srv.accept()
        with conn:
            conn.settimeout(5)
            conn.sendall(w.packet(1, 0, w.HELLO.pack(1 | w.EXT_FLAG, 0, 128)))
            for i in range(n_frames):
                send(conn, w.Frame(i + 1, 0, (w.Fighter(character=18, x=400, face=1), w.Fighter(character=3, x=880, face=-1)),
                                   scene_id=13, sub_mode=1, match_state=2), i)
                k, _, _ = w.receive(conn)
                assert k == 3
            send(conn, w.Frame(n_frames + 1, 0, (w.Fighter(character=18), w.Fighter(character=3)),
                               scene_id=13, sub_mode=1, p1_wins=2), n_frames)

    th = threading.Thread(target=server, daemon=True)
    th.start()
    with socket.create_connection(("127.0.0.1", port), 5) as sock:
        agent.play_connection(sock)
    th.join(timeout=5)
    srv.close()


def test_match_summary_carries_the_netplay_block(tmp_path, monkeypatch):
    mod = _load_run_agent()
    monkeypatch.setattr(mod, "LOG_DIR", tmp_path)
    args = SimpleNamespace(policy="ppo", loop=False, native_lockstep=False, verify_live=False, frames=0, ext=True)
    _play(mod.Agent(args, predict=_StubPolicy()))
    _play(mod.Agent(args, predict=_StubPolicy()), net=False)          # an older bridge / no net object: no block
    rows = [json.loads(line) for line in (tmp_path / "matches.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows) == 2 and rows[1]["net"] is None
    net = rows[0]["net"]
    assert net["frames"] == 200 and net["giuroll"] == 3 and net["is_host"] == 1
    assert net["rollbacks"] == 20 and net["rollback_frames"] == 20 and net["stall_ticks"] == 2 * 8
    assert net["delay"] == dict(mean=2.0, p50=2, p95=2, max=2)
    assert net["spec"]["max"] == 3 and net["spec"]["mean"] == 1.5
    assert net["rb_depth"] == dict(mean=4.0, p50=4, p95=4, max=4)
    assert net["hist"]["spec"] == {"0": 50, "1": 50, "2": 50, "3": 50} and net["hist"]["stall_run"] == {"2": 8}
    assert net["hist"]["rb_per_frame"] == {"0": 180, "1": 20}
