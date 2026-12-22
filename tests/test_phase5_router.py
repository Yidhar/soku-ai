import importlib.util
import io
import json
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch

from soku_ai import protocol as w
from soku_ai import router as roster
from soku_ai.mock_server import Handler, Server
from soku_ai.model import FEATURE_VERSION, SokuActorCritic

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(path, character, *, ppo=False):
    net = SokuActorCritic(8)
    ck = dict(config=dict(character=character, d=8, delay=14, ego_dir=True,
                          feature_version=FEATURE_VERSION, wire_version=w.VERSION),
              model_state_dict=net.state_dict())
    if ppo:
        ck["training"] = {}
    torch.save(ck, path)


def test_roster_scan_and_shared_lazy_cache(tmp_path, monkeypatch):
    assert roster.CHARACTER_NAMES == script("download_replays").CHARACTERS
    save(tmp_path / "char_4.pt", 4, ppo=True)
    save(tmp_path / "fallback.pt", 0)
    reads = []
    load = roster.RosterRouter._read_checkpoint

    def record(path):
        reads.append(path.name)
        return load(path)

    monkeypatch.setattr(roster.RosterRouter, "_read_checkpoint", staticmethod(record))
    router = roster.RosterRouter(tmp_path)
    assert not reads
    specialist, info = router.resolve(4)
    assert router.resolve(4)[0] is specialist
    assert (info.char_name, info.is_specialist, info.temperature, info.btn_temperature) == (
        "patchouli", True, 1., 1.)
    fallback, info = router.resolve(11)
    assert (info.char_id, info.char_name, info.is_specialist, info.temperature, info.btn_temperature) == (
        11, "aya", False, .6, 1.)
    other, info = router.resolve(19)
    assert other is fallback and other is not specialist
    assert (info.char_id, info.char_name) == (19, "suwako")
    assert reads == ["char_4.pt", "fallback.pt"]


def test_manifest_overrides_scan_and_refresh(tmp_path):
    (tmp_path / "char_0.pt").touch()  # must not be loaded
    save(tmp_path / "winner.pt", 0, ppo=True)
    save(tmp_path / "char_1.pt", None)  # legacy specialist
    save(tmp_path / "universal.pt", 4)
    entry = dict(checkpoint="winner.pt", tier="grandmaster", temperature=.85, btn_temperature=.9)
    fallback = dict(checkpoint="universal.pt", tier="bc_universal", temperature=.7)
    manifest = roster.write_manifest(tmp_path, models={0: entry}, fallback=fallback)
    assert json.loads(manifest.read_text())["models"]["0"] == entry
    # Even entries omitted from an existing manifest remain discoverable.
    manifest.write_text(json.dumps(dict(models={"0": entry}, fallback=fallback)))
    router = roster.RosterRouter(tmp_path)
    _, info = router.resolve(0)
    assert (info.checkpoint.name, info.tier, info.temperature, info.btn_temperature) == (
        "winner.pt", "grandmaster", .85, .9)
    assert router.resolve(1)[1].is_specialist
    _, info = router.resolve(19)
    assert (info.checkpoint.name, info.tier, info.temperature, info.btn_temperature) == (
        "universal.pt", "bc_universal", .7, 1.)
    _, info = roster.RosterRouter(tmp_path, btn_temperature=.5).resolve(0)
    assert (info.temperature, info.btn_temperature) == (.85, .5)


def test_missing_route_and_mismatched_specialist(tmp_path):
    save(tmp_path / "char_4.pt", 3)
    router = roster.RosterRouter(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"char=11.*no fallback"):
        router.resolve(11)
    with pytest.raises(ValueError, match="character 3 does not match specialist 4"):
        router.resolve(4)


@pytest.mark.parametrize("section", ["models", "fallback"])
@pytest.mark.parametrize("relative", [True, False])
def test_manifest_cannot_escape(tmp_path, section, relative):
    entry = dict(checkpoint="../outside.pt" if relative else str(tmp_path.parent / "outside.pt"))
    (tmp_path / "manifest.json").write_text(json.dumps(
        {section: {"0": entry} if section == "models" else entry}))
    with pytest.raises(ValueError, match="escapes|relative path"):
        roster.RosterRouter(tmp_path)


LEGACY_LIVE = pytest.mark.skip(reason="run_agent.py is V14-only since V14.1 (Mushin 1); pre-V14 checkpoints are no longer served live")


@LEGACY_LIVE
@pytest.mark.parametrize(("options", "policy", "temps"), [
    ([], "ppo", "1.00/1.00"),
    (["--policy", "bc", "--temperature", "0.3", "--btn-temperature", "0.7"], "bc", "0.30/0.70"),
])
def test_cli_model_dir_mock_closed_loop(tmp_path, options, policy, temps):
    save(tmp_path / "char_0.pt", 0, ppo=True)
    if options:
        roster.write_manifest(tmp_path, models={0: dict(checkpoint="char_0.pt", temperature=.85,
                                                        btn_temperature=.9)})
    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            run = subprocess.run([sys.executable, str(ROOT / "scripts/run_agent.py"), "--model-dir",
                                  str(tmp_path), "--port", str(server.server_address[1]), "--frames",
                                  "18", *options], capture_output=True, text=True, timeout=45, check=True)
        finally:
            server.shutdown()
            thread.join()
    assert run.stdout.count("[router]") == 1
    assert "char=0(reimu) -> SPECIALIST char_0.pt" in run.stdout
    assert f"T={temps})" in run.stdout and f"{policy} frame=17" in run.stdout


def test_cli_model_source_contract(monkeypatch):
    agent = script("run_agent")
    for argv in (["--checkpoint", "a"], ["--policy", "ppo"], ["--policy", "rule", "--model-dir", "m"],
                 ["--policy", "bc", "--checkpoint", "a", "--model-dir", "m"],
                 ["--policy", "bc", "--checkpoint", "a", "--temperature", "0"]):
        with pytest.raises(SystemExit) as exc:
            agent.main(argv)
        assert exc.value.code == 2
    calls = []
    monkeypatch.setattr(agent, "policy_bc", lambda *args: calls.append(args))
    monkeypatch.setattr(agent.Agent, "finished", lambda self: True)
    agent.main(["--policy", "ppo", "--checkpoint", "a"])
    # Unset temperatures defer to the checkpoint's InferenceSpec (PPO T=1.0, BC T=0.6), like eval/router.
    assert calls[0][3:5] == (None, None)


def frame(seq, char, *, wins=0, side=0):
    player = w.Fighter(character=char, action=seq % 2, kx=1)
    opp = w.Fighter(character=10, x=900)
    return w.Frame(seq, 0, (player, opp) if side == 0 else (opp, player), p1_wins=wins, scene_id=5)


class WirePeer:
    """Pre-recorded bridge bytes. EOF is a real disconnect to protocol.exact."""
    def __init__(self, frames, *, side=0, mode=1):
        hello = w.packet(1, 0, w.HELLO.pack(mode, side, w.CAP))
        self.stream = io.BytesIO(hello + b"".join(w.encode(f) for f in frames))
        self.commands = []
        self.closed = False

    def recv(self, n):
        return self.stream.read(min(n, 7))

    def sendall(self, data):
        _, _, kind, _, seq = w.HEADER.unpack_from(data)
        self.commands.append((kind, seq, data[w.HEADER.size:]))

    def settimeout(self, _):
        pass

    def setsockopt(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True


@LEGACY_LIVE
def test_loop_gui_reuses_socket_then_reconnects(tmp_path, monkeypatch, capsys):
    agent = script("run_agent")
    save(tmp_path / "char_4.pt", 4, ppo=True)
    save(tmp_path / "fallback.pt", 0)
    # Warm the full opponent delay, leave a macro queued, change fighter
    # without a round/seq boundary, then switch BO3 on the SAME stream.
    gui = WirePeer([*(frame(i, 4, side=1) for i in range(1, 16)),
                    frame(16, 11, side=1), frame(17, 11, wins=2, side=1),
                    frame(18, 11, wins=2, side=1), frame(19, 11, side=1)], side=1)
    next_gui = WirePeer([frame(1, 4)])
    peers = iter([gui, next_gui])
    monkeypatch.setattr(socket, "create_connection", lambda *_: next(peers))
    monkeypatch.setattr(agent.select, "select", lambda readers, *_: (readers, [], []))
    seen = []
    factories = []

    def make(ck, **opts):
        factories.append(ck["config"]["character"])

        def predict(f, side, h):
            seen.append((f.seq, h, f.players[1-side].face, side))
            # Queue different three-tick motions immediately before the fighter
            # switch and terminal; neither second motion step may leak across.
            intent = {15: 1, 16: 2}.get(f.seq, 0)
            return (5, 1, intent), f.seq
        return predict

    monkeypatch.setattr(roster, "make_predictor", make)
    agent.main(["--model-dir", str(tmp_path), "--loop", "--frames", "18"])
    assert factories == [4, 0]
    assert seen[14:] == [(15, 14, 1, 1), (16, None, 0, 1), (19, None, 0, 1), (1, None, 0, 0)]
    assert [(seq, w.INPUT.unpack(data)) for _, seq, data in gui.commands[-3:]] == [
        (15, (0, 1, 0)), (16, (1, 0, 0)), (19, (1, 0, 1))]
    assert gui.closed and next_gui.closed
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[router]")]
    assert len(lines) == 4
    assert "side=1 char=11(aya) -> FALLBACK" in lines[1] and lines[1] == lines[2]


def test_loop_retries_then_ctrl_c_closes_idle_peer(monkeypatch, capsys):
    agent = script("run_agent")
    peer = WirePeer([])
    attempts = []

    def connect(*_):
        attempts.append(True)
        if len(attempts) == 1:
            raise ConnectionRefusedError("not listening yet")
        return peer

    def interrupt(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(socket, "create_connection", connect)
    monkeypatch.setattr(agent.select, "select", interrupt)
    agent.main(["--policy", "rule", "--loop"])
    assert len(attempts) == 2 and peer.closed
    assert "Agent stopped." in capsys.readouterr().out


@LEGACY_LIVE
@pytest.mark.parametrize("specialist", [False, True])
def test_verify_live_roster(tmp_path, monkeypatch, specialist, capsys):
    agent = script("run_agent")
    # Give the fallback a DIFFERENT advertised character. Verification must
    # still require real non-neutral readbacks, but not that training character.
    save(tmp_path / ("char_11.pt" if specialist else "fallback.pt"), 11 if specialist else 0)
    def make(ck, **opts):
        def predict(*_):
            return (5, 0, 0), None
        predict.character = ck["config"]["character"]
        return predict
    monkeypatch.setattr(roster, "make_predictor", make)
    peer = WirePeer([*(frame(i, 11) for i in range(7)), frame(7, 11, wins=2), frame(8, 0)])
    monkeypatch.setattr(socket, "create_connection", lambda *_: peer)
    agent.main(["--policy", "ppo", "--model-dir", str(tmp_path), "--verify-live"])
    assert "nonneutral_next_frame_exact=6/6" in capsys.readouterr().out
    assert len(peer.commands) == 7 and peer.closed


def test_router_hot_reloads_changed_checkpoint_and_manifest(tmp_path):
    import os
    import time

    save(tmp_path / "char_4.pt", 4, ppo=True)
    save(tmp_path / "fallback.pt", 0)
    router = roster.RosterRouter(tmp_path)
    first, info = router.resolve(4)
    assert router.resolve(4)[0] is first                       # unchanged file: same predictor
    fb, _ = router.resolve(11)
    # A new checkpoint dropped in place (what scripts/auto_deploy.py does) is picked up on resolve().
    save(tmp_path / "new.pt", 4, ppo=True)
    time.sleep(0.02)
    os.replace(tmp_path / "new.pt", tmp_path / "char_4.pt")
    os.utime(tmp_path / "char_4.pt", ns=(time.time_ns() + 5_000_000_000,) * 2)
    second, _ = router.resolve(4)
    assert second is not first and router.resolve(4)[0] is second
    assert router.resolve(11)[0] is fb                         # other slots stay loaded
    # A half-written file keeps the model that is already in memory.
    (tmp_path / "char_4.pt").write_bytes(b"not a checkpoint")
    os.utime(tmp_path / "char_4.pt", ns=(time.time_ns() + 9_000_000_000,) * 2)
    assert router.resolve(4)[0] is second
    # Manifest edits (temperature here) rebuild only the affected predictor.
    save(tmp_path / "char_4.pt", 4, ppo=True)
    (tmp_path / "manifest.json").write_text(json.dumps({"models": {"4": {"checkpoint": "char_4.pt", "temperature": 0.8}}}))
    third, info3 = router.resolve(4)
    assert third is not second and info3.temperature == 0.8


def test_auto_deploy_picks_best_validated_snapshot(tmp_path):
    ad = script("auto_deploy")
    run = tmp_path / "run"; run.mkdir()
    models = tmp_path / "models"; models.mkdir()
    for step, score, alarms in ((100, 0.40, []), (200, 0.62, []), (300, 0.90, ["GUARD_COLLAPSE"]), (400, 0.55, [])):
        save(run / f"snapshot_{step:012}.pt", 4, ppo=True)
        (run / f"validation_{step}.json").write_text(json.dumps(
            {"best_gate": {"score": score, "passed": step == 100}, "alarms": alarms,
             "neural": {"bo3_wins": 3, "total": 4}, "com_lunatic": {"bo3_wins": 2, "total": 2}}))
    score, step, snap, val = ad.best_validation(run, require_gate=False)
    assert (score, step) == (0.62, 200)                        # 300 raised an alarm, 400 is weaker
    assert ad.best_validation(run, require_gate=True)[1] == 100
    target = ad.deploy(snap, models, 4, dict(tier="ppo_live", source_tag="run@200"))
    assert target.read_bytes() == snap.read_bytes()
    entry = json.loads((models / "manifest.json").read_text())["models"]["4"]
    assert entry["checkpoint"] == "char_4.pt" and entry["source_tag"] == "run@200" and entry["temperature"] == 1.0
    assert roster.RosterRouter(models).resolve(4)[1].tier == "ppo_live"
