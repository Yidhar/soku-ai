"""Turn replays saved by the live (GUI / netplay) game into frame shards.

Live replay file names carry no usable metadata (the naming mod writes non-ASCII parts as 'x'), so each
.rep is replayed in a spare headless tree and characters, score and winner are read from the frames
themselves. Shards go to `data/live_shards/<id>.npz` (same wire format as data/shards_v3, readable with
`soku_ai.replay_ingest.load`) and one JSON line per match is appended to `data/live_shards/index.jsonl`
with the source path, the players' profile names and which side the AI played.

  python scripts/ingest_live_replays.py --worker 24 --since-hours 6 --ai-name ai学习中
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_headless import tree  # noqa: E402
from worker_guard import owned_game  # noqa: E402
from soku_ai.replay_ingest import capture, load  # noqa: E402
from soku_ai.worker import worker_lock  # noqa: E402

GUI_REPLAYS = ROOT / "runtime_gui_fixed" / "replay"


def replay_once(rep: Path, out: Path, worker: int, port: int, timeout: float = 600.0) -> int:
    root = tree(worker)
    name = f"live_{out.stem}.rep"
    target = root / "replay" / "dataset_v1" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rep, target)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SOKU_BRIDGE_")}
    env.update(SOKU_BATCH_REP=name, SOKU_BRIDGE_MODE="telemetry_only", SOKU_BRIDGE_PORT=str(port),
               SOKU_BRIDGE_SIDE="0", SOKU_BRIDGE_HEADLESS="1", SOKU_BRIDGE_FAST_REPLAY="1")
    launch = {}
    if os.name == "nt":           # elsewhere the game runs under Wine on a virtual display (worker_posix)
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = subprocess.SW_HIDE
        launch["startupinfo"] = si
    (root / "currentModule.txt").unlink(missing_ok=True)
    exe = root / "th123_rl.exe"   # renamed copy: keeps the Swarm lobby client from seeing a second game dir
    if not exe.is_file():
        exe = root / "th123.exe"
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
                # metadata=None: characters / score are taken from the frames, not from a manifest
                n = capture(out, port=port, deadline=start + timeout, timeout=45, connection=sock)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.terminate()
            return n
    finally:
        target.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, default=GUI_REPLAYS)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "live_shards")
    p.add_argument("--worker", type=int, default=24)
    p.add_argument("--since-hours", type=float, default=24.0)
    p.add_argument("--ai-name", default="ai学习中", help="profile name the agent plays under")
    p.add_argument("--include-vs-com", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index = a.out / "index.jsonl"
    known = set()
    if index.exists():
        known = {json.loads(line)["sha256"] for line in index.read_text(encoding="utf8").splitlines() if line.strip()}
    cutoff = time.time() - a.since_hours * 3600
    reps = sorted((f for f in a.src.rglob("*.rep") if "dataset_v1" not in f.parts and f.stat().st_mtime >= cutoff),
                  key=lambda f: f.stat().st_mtime)
    done = 0
    for rep in reps:
        vs_com = "VS_COM" in rep.parts
        if vs_com and not a.include_vs_com:
            continue
        sha = hashlib.sha256(rep.read_bytes()).hexdigest()
        if sha in known:
            continue
        out = a.out / f"{sha[:16]}.npz"
        out.unlink(missing_ok=True)
        try:
            n = replay_once(rep, out, a.worker, 17100 + a.worker)
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            print(f"FAILED {rep.name}: {exc!r}", flush=True)
            continue
        frames, _, _ = load(out)
        last = frames[-1]
        # File name: <date>_<time>_<p1 name>(<char>)_<p2 name>(<char>)_(score).rep
        stem = rep.stem.split("_", 2)[2] if rep.stem.count("_") >= 2 else rep.stem
        p1_name = stem.split("(", 1)[0]
        p2_name = stem.split(")_", 1)[1].split("(", 1)[0] if ")_" in stem else ""
        ai_side = 0 if a.ai_name and a.ai_name in p1_name else (1 if a.ai_name and a.ai_name in p2_name else None)
        row = dict(
            sha256=sha, shard=out.name, source=str(rep), played_at=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(rep.stat().st_mtime)),
            vs_com=vs_com, frames=n, p1_name=p1_name, p2_name=p2_name, ai_side=ai_side,
            p1_char=frames[0].players[0].character, p2_char=frames[0].players[1].character,
            p1_rounds=last.p1_wins, p2_rounds=last.p2_wins,
        )
        with index.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        done += 1
        print(f"{row['played_at']} P1 {p1_name}(char {row['p1_char']}) {last.p1_wins}:{last.p2_wins} "
              f"P2 {p2_name}(char {row['p2_char']}) frames={n} ai_side={ai_side} vs_com={vs_com}", flush=True)
    print(f"{done} new match(es) -> {a.out}")


if __name__ == "__main__":
    main()
