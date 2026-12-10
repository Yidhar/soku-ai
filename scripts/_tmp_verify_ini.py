"""Check the bridge's extension mode against existing shards: replay a .rep headless with SOKU_BRIDGE_EXT=1 and
compare every v3 frame packet, byte for byte, with the shard the same replay produced without the extension.

A replay is deterministic, so this is the direct test that the extension packets ride next to the frame stream
without changing it (on Windows and under Wine alike). Each extension packet is also decoded and re-encoded, and
`ext_digest` is a hash of all of them without the two things that differ from run to run (object addresses and
the character-specific tail bytes, which contain uninitialised padding): the same replay gives the same digest
every time, on every machine.

  python scripts/verify_ext_replay.py --worker 25 --count 5            # the newest replays of data/live_shards
  python scripts/verify_ext_replay.py --worker 25 --rep some.rep --shard data/live_shards/0123456789abcdef.npz

Nothing is written except the temporary copy of the replay inside the worker's game tree. `--no-ext` replays
without the variable (the same comparison for the plain stream).
"""
import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_headless import tree  # noqa: E402
from soku_ai import protocol as w  # noqa: E402
from soku_ai.worker import owned_game, worker_lock  # noqa: E402


def replay(rep, worker, port, ext, timeout=600.0):
    """-> (frame packets, extension packets) of one replay, raw."""
    root = tree(worker)
    name = f"extcheck_{hashlib.sha256(rep.read_bytes()).hexdigest()[:16]}.rep"
    target = root / "replay" / "dataset_v1" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rep, target)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SOKU_BRIDGE_")}
    env.update(SOKU_BATCH_REP=name, SOKU_BRIDGE_MODE="telemetry_only", SOKU_BRIDGE_PORT=str(port),
               SOKU_BRIDGE_SIDE="0", SOKU_BRIDGE_HEADLESS="1", SOKU_BRIDGE_FAST_REPLAY="1")
    if ext:
        pass  # ini test: ext comes from soku_bridge.ini
    launch = {}
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = subprocess.SW_HIDE
        launch["startupinfo"] = si
    (root / "currentModule.txt").unlink(missing_ok=True)
    exe = root / "th123_rl.exe"
    if not exe.is_file():
        exe = root / "th123.exe"
    frames, exts = [], []
    try:
        with worker_lock(root), owned_game([exe], cwd=root, env=env, **launch) as proc:
            start = time.monotonic()
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"game exited: {proc.returncode}")
                try:
                    sock = socket.create_connection(("127.0.0.1", port), 0.5)
                    break
                except OSError:
                    if time.monotonic() - start > 60:
                        raise TimeoutError("no bridge listener")
                    time.sleep(0.1)
            with sock:
                sock.sendall(b"REP2")
                sock.settimeout(45)
                mode, _ = w.handshake(sock, ext)
                if mode != 0:
                    raise ValueError("telemetry_only required")
                while time.monotonic() - start < timeout:
                    kind, seq, body = w.receive(sock)
                    if kind != 2:
                        raise ValueError("expected frame")
                    frames.append(w.packet(2, seq, body))
                    f = w.decode(seq, body)
                    if ext:
                        kind, eseq, ebody = w.receive(sock)
                        if kind != w.EXT_KIND or eseq != seq:
                            raise ValueError("expected extension packet")
                        exts.append(w.packet(w.EXT_KIND, eseq, ebody))
                    if max(f.p1_wins, f.p2_wins) >= 2:
                        break
                else:
                    raise TimeoutError("match deadline")
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.terminate()
    finally:
        target.unlink(missing_ok=True)
    return frames, exts


def check(rep, shard, worker, ext):
    with np.load(shard, allow_pickle=False) as z:
        want = z["wire"].tobytes()
        want_offsets = z["offsets"].astype("<u4")
    frames, exts = replay(rep, worker, 17100 + worker, ext)
    got = b"".join(frames)
    offsets = np.cumsum([0] + [len(p) for p in frames]).astype("<u4")
    identical = got == want and np.array_equal(offsets, want_offsets)
    round_trip = objects = 0
    digest = hashlib.sha256()
    for raw in exts:
        e = w.decode_ext(w.HEADER.unpack_from(raw)[4], raw[w.HEADER.size:])
        round_trip += w.encode_ext(e) == raw
        objects += sum(map(len, e.objects))
        digest.update(w.encode_ext(replace(
            e, players=tuple(replace(p, tail=bytes(len(p.tail))) for p in e.players),
            objects=tuple(tuple(replace(o, id=0) for o in objs) for objs in e.objects))))
    return dict(shard=Path(shard).name, frames=len(frames), frames_identical=bool(identical), ext_packets=len(exts),
                ext_round_trip=round_trip, ext_bytes=sum(map(len, exts)), ext_objects=objects,
                ext_digest=digest.hexdigest()[:16] if exts else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--worker", type=int, required=True)
    p.add_argument("--shards", type=Path, default=ROOT / "data" / "live_shards",
                   help="directory with index.jsonl (rows: shard, source) as written by ingest_live_replays.py")
    p.add_argument("--count", type=int, default=5, help="how many of the newest indexed replays to check")
    p.add_argument("--rep", type=Path, default=None, help="one replay file (with --shard)")
    p.add_argument("--shard", type=Path, default=None, help="the shard that replay produced")
    p.add_argument("--no-ext", action="store_true", help="replay without SOKU_BRIDGE_EXT")
    a = p.parse_args()
    if (a.rep is None) != (a.shard is None):
        p.error("--rep and --shard go together")
    if a.rep is not None:
        pairs = [(a.rep, a.shard)]
    else:
        rows = [json.loads(line) for line in (a.shards / "index.jsonl").read_text(encoding="utf8").splitlines()
                if line.strip()]
        pairs = [(Path(r["source"]), a.shards / r["shard"]) for r in rows
                 if Path(r["source"]).is_file() and (a.shards / r["shard"]).is_file()][-a.count:]
    bad = 0
    for rep, shard in pairs:
        row = check(rep, shard, a.worker, not a.no_ext)
        ok = row["frames_identical"] and row["ext_round_trip"] == row["ext_packets"] and (
            a.no_ext or row["ext_packets"] == row["frames"])
        bad += not ok
        print(("OK   " if ok else "FAIL ") + json.dumps(row), flush=True)
    print(f"{len(pairs) - bad}/{len(pairs)} replays: frame packets identical to the shard"
          + ("" if a.no_ext else ", one valid extension packet per frame"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
