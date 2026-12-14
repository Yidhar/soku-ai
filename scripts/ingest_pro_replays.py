"""Convert expert or rated .rep replays (manifest.jsonl) in one replay pass per match into shards + V14 ext packets.

Each .rep is replayed once in a headless game tree (fast replay, bridge extension + EXT_V14 on) and two files
are written:

  <shards_dir>/<id>.npz   frame stream (wire, offsets, round_offsets, wire_version, elo, side, match_id,
                          p1_char, p2_char, p1_elo, p2_elo, winner, source_rep, p1_pid, p2_pid,
                          p1_rounds, p2_rounds, rep_sha256)
  <ext_dir>/<id>.npz      extension packets (ext, offsets, n_frames, match_id, rep_sha256, shard_sha256,
                          wire_version, ext_kind, ext_obj_version=2, ext_v14=1)

Upgraded for V14 cloud extraction:
  - Enforces `(flags & w.EXT_OBJ_V2)` AND `(flags & w.EXT_V14)` when `--require-v14` (default True).
  - Supports `--manifest`, `--src-root`, `--shards-dir`, `--ext-dir`, `--runtime-root`, `--ids-file`
    so multiple workers/nodes can stream 1,000-match micro-batches cleanly under Linux Wine (`CV_PREFIXES`).
  - Supports both pro manifest (`p1_char`, `p2_char`, `p1_pid`, `p2_pid`, `file`) and rated manifest
    (`serverCharacter`, `clientCharacter`, `serverUserElo`, `clientUserElo`, `file`).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from soku_ai import protocol as w  # noqa: E402
from soku_ai.worker import owned_game, worker_lock  # noqa: E402

DATA = ROOT / "data"
PRO = DATA / "replays_pro"
SHARDS = DATA / "pro_shards_v3"
EXT = DATA / "pro_ext_v2"
BELOW_NORMAL = 0x4000
MAX_FRAMES = 65536


class Failed(Exception):
    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def normalize_manifest_row(row: dict) -> dict:
    """Normalize either a replays_pro or rated replays manifest row into a canonical dict."""
    r = dict(row)
    r["id"] = str(r["id"])
    if "p1_char" not in r:
        r["p1_char"] = int(r["serverCharacter"])
    if "p2_char" not in r:
        r["p2_char"] = int(r["clientCharacter"])
    if "p1_elo" not in r:
        r["p1_elo"] = int(r.get("serverUserElo", 0) or 0)
    if "p2_elo" not in r:
        r["p2_elo"] = int(r.get("clientUserElo", 0) or 0)
    if "p1_pid" not in r:
        r["p1_pid"] = 0
    if "p2_pid" not in r:
        r["p2_pid"] = 0
    if "mode" not in r:
        r["mode"] = -1
    return r


def _tree(worker: int, runtime_root: Path | None) -> Path:
    if not 0 <= worker < 128:
        raise ValueError(f"worker index {worker} outside 0..127")
    if runtime_root is not None:
        return runtime_root / ("runtime_headless" if worker == 0 else f"runtime_headless_worker{worker}")
    from prepare_headless import tree
    return tree(worker)


def wait_port_free(port: int, limit: float = 300.0):
    deadline = time.monotonic() + limit
    while True:
        try:
            with socket.socket() as probe:
                if os.name == "nt":
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", port))
            return
        except OSError as ex:
            if time.monotonic() > deadline:
                raise Failed("port busy", repr(ex)) from ex
            time.sleep(5)


def validate_ext_packet_flags(ebody: bytes, frame_idx: int, *, require_v14: bool = True, require_obj_v3: bool = True) -> int:
    """Validate extension packet header flags (EXT_OBJ_V2, optional EXT_V14, and optional EXT_OBJ_V3). Returns flags int."""
    flags = int(w.EXT_HEAD.unpack_from(ebody)[4])
    if not (flags & w.EXT_OBJ_V2):
        raise Failed("extension packet is not v2", f"frame {frame_idx} flags=0x{flags:x}")
    if require_v14 and not (flags & w.EXT_V14):
        raise Failed("extension packet missing EXT_V14", f"frame {frame_idx} flags=0x{flags:x}")
    if require_v14 and require_obj_v3 and not (flags & w.EXT_OBJ_V3):
        raise Failed("extension packet missing EXT_OBJ_V3", f"frame {frame_idx} flags=0x{flags:x}")
    return flags


def run_replay(
    rep: Path,
    name: str,
    worker: int,
    port: int,
    chars: tuple[int, int],
    timeout: float,
    want: bytes | None = None,
    want_off: np.ndarray | None = None,
    *,
    runtime_root: Path | None = None,
    require_v14: bool = True,
):
    """Replay `rep` in headless `worker` tree; return `(frames, exts, rounds, last, rc)`."""
    root = _tree(worker, runtime_root)
    target = root / "replay" / "dataset_v1" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rep, target)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SOKU_BRIDGE_") and k != "SOKU_BATCH_REP"}
    env.update(
        SOKU_BATCH_REP=name,
        SOKU_BRIDGE_MODE="telemetry_only",
        SOKU_BRIDGE_PORT=str(port),
        SOKU_BRIDGE_SIDE="0",
        SOKU_BRIDGE_HEADLESS="1",
        SOKU_BRIDGE_FAST_REPLAY="1",
        SOKU_BRIDGE_EXT="1",
    )
    if os.environ.get("CV_PREFIXES") and env.get("WINEPREFIX"):
        env["WINEPREFIX"] = f"{env['WINEPREFIX']}_{worker % int(os.environ['CV_PREFIXES'])}"
    launch = {}
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = subprocess.SW_HIDE
        launch.update(startupinfo=si, creationflags=BELOW_NORMAL)
    (root / "currentModule.txt").unlink(missing_ok=True)
    exe = root / "th123_rl.exe"
    if not exe.is_file():
        exe = root / "th123.exe"
    crashes = root / "crashes"
    old_dumps = set(crashes.glob("*.dmp")) if crashes.is_dir() else set()
    frames, exts, rounds = [], [], [0]
    last = prev_round = None
    rc = None
    wait_port_free(port)
    try:
        with worker_lock(root), owned_game([exe], cwd=root, env=env, **launch) as proc:
            start = time.monotonic()
            while True:
                if proc.poll() is not None:
                    raise Failed("game exited before listening", f"rc={proc.returncode}")
                try:
                    sock = socket.create_connection(("127.0.0.1", port), 0.5)
                    break
                except OSError:
                    if time.monotonic() - start > 60:
                        raise Failed("no bridge listener")
                    time.sleep(0.1)
            with sock:
                sock.sendall(b"REP2")
                sock.settimeout(45)
                try:
                    mode, _ = w.handshake(sock, True)
                except (TimeoutError, socket.timeout) as ex:
                    raise Failed("no handshake") from ex
                except EOFError as ex:
                    raise Failed("no handshake", "connection closed") from ex
                if mode != 0:
                    raise Failed("not telemetry_only", f"mode={mode}")
                for i in range(MAX_FRAMES):
                    if time.monotonic() - start > timeout:
                        raise Failed("match deadline", f"frame {i}")
                    try:
                        kind, seq, body = w.receive(sock)
                    except (TimeoutError, socket.timeout) as ex:
                        raise Failed("stream stalled", f"frame {i}") from ex
                    except (EOFError, ConnectionError) as ex:
                        raise Failed("replay ended before the match did", f"after {i} frames") from ex
                    if kind != 2:
                        raise Failed("expected frame packet", f"kind {kind} at frame {i}")
                    f = w.decode(seq, body)
                    if want is not None:
                        if i >= len(want_off) - 1:
                            raise Failed("frame differs from shard", f"more frames than the shard ({len(want_off) - 1})")
                        a, b = int(want_off[i]), int(want_off[i + 1])
                        if want[a:b] != w.packet(2, seq, body):
                            raise Failed("frame differs from shard", f"first at frame {i}")
                    if f.scene_id != 5 or f.sub_mode != 2:
                        raise Failed("not a local replay", f"scene {f.scene_id} sub {f.sub_mode} at frame {i}")
                    if i == 0 and (f.seq != 1 or f.p1_wins or f.p2_wins):
                        raise Failed("missed replay start", f"seq {f.seq}")
                    if tuple(p.character for p in f.players) != chars:
                        raise Failed("characters differ from the replay header",
                                     f"{tuple(p.character for p in f.players)} != {chars}")
                    if last is not None and f.seq != last.seq + 1:
                        raise Failed("capture gap", f"seq {last.seq} -> {f.seq}")
                    try:
                        kind, eseq, ebody = w.receive(sock)
                    except (TimeoutError, socket.timeout, EOFError, ConnectionError) as ex:
                        raise Failed("extension packet missing", f"after frame {i}") from ex
                    if kind != w.EXT_KIND or eseq != seq:
                        raise Failed("extension packet missing", f"kind {kind} seq {eseq} after frame seq {seq}")
                    try:
                        w.decode_ext(eseq, ebody)
                    except ValueError as ex:
                        raise Failed("invalid extension packet", f"frame {i}: {ex}") from ex
                    validate_ext_packet_flags(ebody, i, require_v14=require_v14)
                    if prev_round is not None and prev_round != f.current_round:
                        rounds.append(i)
                    prev_round = f.current_round
                    frames.append(w.packet(2, seq, body))
                    exts.append(w.packet(w.EXT_KIND, eseq, ebody))
                    last = f
                    if max(f.p1_wins, f.p2_wins) >= 2:
                        break
                else:
                    raise Failed("frame cap before match end")
            try:
                rc = proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.terminate()
        if crashes.is_dir() and (set(crashes.glob("*.dmp")) - old_dumps):
            raise Failed("game crash dump")
    finally:
        target.unlink(missing_ok=True)
    return frames, exts, rounds, last, rc


def publish(path: Path, arrays: dict, *, compress: bool = True):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    tmp_p = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as f:
            if compress:
                np.savez_compressed(f, **arrays)
            else:
                np.savez(f, **arrays)
        os.link(tmp_p, path)
    finally:
        tmp_p.unlink(missing_ok=True)


_WORKER = None
_CFG = None


def init_worker(slots, cfg):
    global _WORKER, _CFG
    _WORKER = slots.get()
    _CFG = cfg
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL)


def convert(row: dict, timeout: float):
    """Runs in a pool process bound to one tree. Never raises."""
    cfg = _CFG or {}
    shards_dir = Path(cfg.get("shards_dir", SHARDS))
    ext_dir = Path(cfg.get("ext_dir", EXT))
    src_root = Path(cfg.get("src_root", PRO / "src"))
    rt_root = Path(cfg["runtime_root"]) if cfg.get("runtime_root") else None
    require_v14 = bool(cfg.get("require_v14", True))
    base_port = int(cfg.get("base_port", 17100))

    row = normalize_manifest_row(row)
    mid = row["id"]
    t0 = time.monotonic()
    res = dict(id=mid, worker=_WORKER, mode=row.get("mode"))
    shard, ext = shards_dir / f"{mid}.npz", ext_dir / f"{mid}.npz"
    try:
        if shard.exists() and ext.exists():
            return dict(res, status="exists")
        want = want_off = None
        if shard.exists():
            with np.load(shard, allow_pickle=False) as z:
                want = z["wire"].tobytes()
                want_off = z["offsets"].astype(np.int64)
        rep = src_root / row["file"]
        raw = rep.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise Failed("replay sha256 mismatch")
        frames, exts, rounds, last, rc = run_replay(
            rep,
            f"pro_{mid}.rep",
            _WORKER,
            base_port + _WORKER,
            (int(row["p1_char"]), int(row["p2_char"])),
            timeout,
            want,
            want_off,
            runtime_root=rt_root,
            require_v14=require_v14,
        )
        n = len(frames)
        if want is not None and n != len(want_off) - 1:
            raise Failed("frame differs from shard", f"{n} frames, shard has {len(want_off) - 1}")
        wire = b"".join(frames)
        blob = b"".join(exts)
        if max(len(wire), len(blob)) >= 2**32:
            raise Failed("too large for u4 offsets")
        winner = "0" if last.p1_wins > last.p2_wins else "1"
        if want is None:
            publish(
                shard,
                dict(
                    wire=np.frombuffer(wire, dtype="u1"),
                    wire_version=w.VERSION,
                    offsets=np.cumsum([0] + [len(p) for p in frames], dtype=np.int64).astype("<u4"),
                    round_offsets=np.array([*rounds, n], dtype="<u4"),
                    elo=int(row.get("p1_elo", 0) or 0),
                    side=0,
                    match_id=mid,
                    p1_char=int(row["p1_char"]),
                    p2_char=int(row["p2_char"]),
                    p1_elo=int(row.get("p1_elo", 0) or 0),
                    p2_elo=int(row.get("p2_elo", 0) or 0),
                    winner=winner,
                    source_rep=row["file"],
                    p1_pid=int(row.get("p1_pid", 0) or 0),
                    p2_pid=int(row.get("p2_pid", 0) or 0),
                    p1_rounds=last.p1_wins,
                    p2_rounds=last.p2_wins,
                    rep_sha256=row["sha256"],
                ),
            )
        publish(
            ext,
            dict(
                ext=np.frombuffer(blob, dtype="u1"),
                offsets=np.cumsum([0] + [len(p) for p in exts], dtype=np.int64).astype("<u4"),
                n_frames=n,
                match_id=mid,
                rep_sha256=row["sha256"],
                shard_sha256=hashlib.sha256(wire).hexdigest(),
                wire_version=w.VERSION,
                ext_kind=w.EXT_KIND,
                ext_obj_version=2,
                ext_v14=int(bool(require_v14)),
            ),
        )
        return dict(
            res,
            status="ok",
            verified_against_shard=want is not None,
            frames=n,
            score=[last.p1_wins, last.p2_wins],
            wire_bytes=len(wire),
            ext_bytes=len(blob),
            shard_file=shard.stat().st_size,
            ext_file=ext.stat().st_size,
            seconds=round(time.monotonic() - t0, 2),
            game_rc=rc,
        )
    except Failed as ex:
        return dict(res, status="failed", reason=ex.reason, detail=str(ex), seconds=round(time.monotonic() - t0, 2))
    except Exception as ex:  # noqa: BLE001
        return dict(
            res,
            status="failed",
            reason=type(ex).__name__,
            detail=repr(ex)[:500],
            trace=traceback.format_exc()[-1500:],
            seconds=round(time.monotonic() - t0, 2),
        )


def last_attempts(shards_dir: Path):
    last = {}
    p = shards_dir / "attempts.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf8").splitlines():
            if line.strip():
                try:
                    a = json.loads(line)
                except ValueError:
                    continue
                last[str(a["id"])] = a
    return last


def write_summary(rows, shards_dir: Path, ext_dir: Path):
    last = last_attempts(shards_dir)
    ok = [last[str(r["id"])] for r in rows if (ext_dir / f"{r['id']}.npz").exists() and last.get(str(r["id"]), {}).get("status") == "ok"]
    done = sum((ext_dir / f"{r['id']}.npz").exists() for r in rows)
    failed = {
        str(r["id"]): last[str(r["id"])]
        for r in rows
        if not (ext_dir / f"{r['id']}.npz").exists() and last.get(str(r["id"]), {}).get("status") == "failed"
    }
    by_mode = {}
    for r in rows:
        a = last.get(str(r["id"]))
        if a:
            m = str(r.get("mode", -1))
            by_mode.setdefault(m, Counter())[a["status"] if a["status"] != "failed" else "failed: " + a["reason"]] += 1
    frames = sum(a["frames"] for a in ok)
    s = dict(
        collection=len(rows),
        converted=done,
        failed=len(failed),
        not_attempted=len(rows) - done - len(failed),
        failed_by_reason=dict(Counter(a["reason"] for a in failed.values()).most_common()),
        by_header_mode={k: dict(v) for k, v in sorted(by_mode.items())},
        frames=frames,
        shard_bytes_per_frame=round(sum(a["shard_file"] for a in ok) / max(frames, 1), 1),
        ext_bytes_per_frame=round(sum(a["ext_file"] for a in ok) / max(frames, 1), 1),
        ext_raw_bytes_per_frame=round(sum(a["ext_bytes"] for a in ok) / max(frames, 1), 1),
        replay_seconds_per_match=round(sum(a["seconds"] for a in ok) / max(len(ok), 1), 2),
        updated=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    (shards_dir / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf8")
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, nargs="+", default=[21], help="headless tree indexes (0..127)")
    p.add_argument("--part", default="0/1", help="k/n: only matches whose sha256 mod n == k")
    p.add_argument("--modes", type=int, nargs="+", help="only these replay-header mode values")
    p.add_argument("--sample-per-mode", type=int, help="take this many matches of every header mode")
    p.add_argument("--limit", type=int, help="convert at most this many missing replays")
    p.add_argument("--timeout", type=float, default=900.0, help="seconds per replay")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--redo-mismatch", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--manifest", default=str(PRO / "manifest.jsonl"), help="manifest.jsonl path")
    p.add_argument("--src-root", default=str(PRO / "src"), help="root folder for manifest 'file' paths")
    p.add_argument("--shards-dir", default=str(SHARDS), help="output directory for shards")
    p.add_argument("--ext-dir", default=str(EXT), help="output directory for V14 ext packets")
    p.add_argument("--runtime-root", default=None, help="base directory holding runtime_headless[_workerN]")
    p.add_argument("--ids-file", default=None, help="newline-separated match ids subset to process")
    p.add_argument("--base-port", type=int, default=17100)
    p.add_argument("--require-v14", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args(argv)

    shards_dir = Path(a.shards_dir)
    ext_dir = Path(a.ext_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)
    rows = [normalize_manifest_row(json.loads(s)) for s in Path(a.manifest).read_text(encoding="utf8").splitlines() if s.strip()]
    if a.ids_file:
        want_ids = {ln.strip() for ln in Path(a.ids_file).read_text(encoding="utf8").splitlines() if ln.strip()}
        rows = [r for r in rows if r["id"] in want_ids]
    if a.summary_only:
        print(json.dumps(write_summary(rows, shards_dir, ext_dir), indent=1))
        return 0
    k, n = (int(x) for x in a.part.split("/"))
    todo = [r for r in rows if int(r["sha256"][:12], 16) % n == k]
    if a.modes:
        todo = [r for r in todo if r["mode"] in a.modes]
    if a.sample_per_mode:
        picked = []
        for m in sorted({r["mode"] for r in todo}):
            grp = [r for r in todo if r["mode"] == m]
            step = max(1, len(grp) // a.sample_per_mode)
            picked += grp[::step][: a.sample_per_mode]
        todo = picked
    last = {} if a.retry_failed else last_attempts(shards_dir)
    if a.redo_mismatch:
        la = last_attempts(shards_dir)
        broken = ("EOFError", "BadZipFile", "OSError", "ValueError", "KeyError")
        redo = [
            r["id"]
            for r in todo
            if la.get(r["id"], {}).get("reason") in ("frame differs from shard", *broken)
            and not (ext_dir / f"{r['id']}.npz").exists()
        ]
        nd = shards_dir / "nondeterministic.txt"
        known = set(nd.read_text().split()) if nd.exists() else set()
        with nd.open("a", encoding="utf8") as fh:
            for mid in redo:
                if mid not in known and la[mid]["reason"] == "frame differs from shard":
                    fh.write(mid + "\n")
                (shards_dir / f"{mid}.npz").unlink(missing_ok=True)
                last.pop(mid, None)
        todo = [r for r in todo if r["id"] in set(redo)]
    skipped = sum(last.get(r["id"], {}).get("status") == "failed" for r in todo)
    todo = [r for r in todo if not (ext_dir / f"{r['id']}.npz").exists() and last.get(r["id"], {}).get("status") != "failed"]
    if a.limit is not None:
        todo = todo[: a.limit]
    log = (shards_dir / "progress.log").open("a", encoding="utf8")
    attempts = (shards_dir / "attempts.jsonl").open("a", encoding="utf8")
    attempts.write("\n")

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"start: {len(todo)} replays on trees {a.workers}, part {a.part} ({skipped} earlier failures skipped)")
    cfg = dict(
        shards_dir=str(shards_dir),
        ext_dir=str(ext_dir),
        src_root=str(a.src_root),
        runtime_root=a.runtime_root,
        require_v14=bool(a.require_v14),
        base_port=int(a.base_port),
    )
    ctx = mp.get_context("spawn")
    slots = ctx.Queue()
    for x in a.workers:
        slots.put(x)
    start = time.monotonic()
    done = ok = bad = frames = 0
    with ProcessPoolExecutor(len(a.workers), mp_context=ctx, initializer=init_worker, initargs=(slots, cfg)) as pool:
        for fut in as_completed([pool.submit(convert, r, a.timeout) for r in todo]):
            r = fut.result()
            done += 1
            if r["status"] != "exists":
                attempts.write(json.dumps(r, ensure_ascii=False) + "\n")
                attempts.flush()
            if r["status"] == "ok":
                ok += 1
                frames += r["frames"]
                say(
                    f"[{done}/{len(todo)}] ok {r['id']} mode {r['mode']} w{r['worker']} {r['frames']} frames "
                    f"{r['score']} {r['seconds']}s shard {r['shard_file'] / r['frames']:.0f} B/f "
                    f"ext {r['ext_file'] / r['frames']:.0f} B/f"
                )
            elif r["status"] == "failed":
                bad += 1
                say(f"[{done}/{len(todo)}] FAILED {r['id']} mode {r['mode']} w{r['worker']}: {r['detail']}")
            if done % 50 == 0 or done == len(todo):
                el = time.monotonic() - start
                say(
                    f"progress {done}/{len(todo)} ok={ok} failed={bad} {frames / max(el, 1e-9):.0f} frames/s "
                    f"elapsed {el / 60:.1f} min eta {el / max(done, 1) * (len(todo) - done) / 60:.1f} min"
                )
    s = write_summary(rows, shards_dir, ext_dir)
    say(
        f"done: run ok={ok} failed={bad}; collection converted={s['converted']}/{s['collection']} "
        f"failed={s['failed']} {s['failed_by_reason']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
