"""Replay the whole human corpus once more with the bridge's extension packets on (SOKU_BRIDGE_EXT=1) and keep them.

For every row of data/replays/manifest.jsonl the raw .rep is replayed in a headless game tree (fast replay, the same
settings that produced data/shards_v3) and every frame packet is compared, byte for byte, with data/shards_v3/<id>.npz
while it arrives. Only when the whole frame stream equals the shard (same packets, same offsets) and exactly one valid
extension packet (kind 6, same seq, decodable with protocol.decode_ext) followed every frame is anything written:

  data/ext_corpus_v1/<id>.npz
    ext          uint8   the extension packets of the match, concatenated; each one complete with its 16 byte
                         wire header (like `wire` in a shard), so packet i = ext[offsets[i]:offsets[i+1]] and
                         protocol.decode_ext(seq, packet[16:]) with seq = protocol.HEADER.unpack_from(packet)[4]
    offsets      <u4     n_frames + 1 entries; packet i belongs to frame i of data/shards_v3/<id>.npz
    n_frames     int     number of frames (= number of extension packets = frames of the shard)
    match_id, rep_sha256, shard_sha256 (sha256 of the shard's wire bytes), wire_version, ext_kind

A replay that fails writes nothing; the reason goes to data/ext_corpus_v1/attempts.jsonl and progress.log. Outputs
that exist are skipped (resumable). data/ext_corpus_v1/summary.json is rewritten at the end of every run from the
files on disk plus the last recorded failure of every replay that is still missing.

  PYTHONPATH=python python scripts/ingest_corpus_ext.py --workers 21 22 23 24            # everything left
  PYTHONPATH=python python scripts/ingest_corpus_ext.py --workers 21 22 23 24 --limit 20 # the first 20 missing
  PYTHONPATH=python python scripts/ingest_corpus_ext.py --summary-only

The trees must already carry a soku_bridge.dll that knows the extension (build/native/soku_bridge.dll); this script
never prepares or modifies a tree beyond a temporary copy of the replay in replay/dataset_v1. Games run at
below-normal priority.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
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
from prepare_headless import tree  # noqa: E402
from soku_ai import protocol as w  # noqa: E402
from soku_ai.worker import owned_game, worker_lock  # noqa: E402

DATA = ROOT / "data"
SHARDS = DATA / "shards_v3"
RAW = DATA / "replays" / "raw"
OUT = DATA / "ext_corpus_v1"
BELOW_NORMAL = 0x4000  # BELOW_NORMAL_PRIORITY_CLASS


class Failed(Exception):
    """A replay whose run does not match its shard (or never completes); `reason` is the summary bucket."""

    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def wait_port_free(port, limit=300.0):
    # a killed child can leave the port in TIME_WAIT; an exclusive bind would then fail inside the game
    deadline = time.monotonic() + limit
    while True:
        try:
            with socket.socket() as probe:
                if os.name == "nt":
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                probe.bind(("127.0.0.1", port))
            return
        except OSError as ex:
            if time.monotonic() > deadline:
                raise Failed("port busy", repr(ex)) from ex
            time.sleep(5)


def run_replay(rep, name, worker, port, want, want_off, timeout):
    """Replay `rep` in tree `worker` with the extension on; compare frames with the shard as they come.
    -> (list of extension packets, game exit code or None)."""
    root = tree(worker)
    target = root / "replay" / "dataset_v1" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rep, target)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SOKU_BRIDGE_") and k != "SOKU_BATCH_REP"}
    env.update(SOKU_BATCH_REP=name, SOKU_BRIDGE_MODE="telemetry_only", SOKU_BRIDGE_PORT=str(port),
               SOKU_BRIDGE_SIDE="0", SOKU_BRIDGE_HEADLESS="1", SOKU_BRIDGE_FAST_REPLAY="1")
    env["SOKU_BRIDGE_EXT"] = "1"  # after the strip above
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
    old_dumps = set(crashes.glob("*.dmp"))
    n = len(want_off) - 1
    exts = []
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
                if mode != 0:
                    raise Failed("not telemetry_only", f"mode={mode}")
                for i in range(n):
                    if time.monotonic() - start > timeout:
                        raise Failed("match deadline", f"frame {i}/{n}")
                    try:
                        kind, seq, body = w.receive(sock)
                    except (TimeoutError, socket.timeout) as ex:
                        raise Failed("stream stalled", f"frame {i}/{n}") from ex
                    except EOFError as ex:
                        raise Failed("stream ended early", f"frame {i}/{n}") from ex
                    if kind != 2:
                        raise Failed("expected frame packet", f"kind {kind} at frame {i}")
                    a, b = int(want_off[i]), int(want_off[i + 1])
                    if b - a != 16 + len(body) or want[a:b] != w.packet(2, seq, body):
                        raise Failed("frame differs from shard", f"first at frame {i}/{n}")
                    try:
                        kind, eseq, ebody = w.receive(sock)
                    except (TimeoutError, socket.timeout, EOFError) as ex:
                        raise Failed("extension packet missing", f"after frame {i}/{n}") from ex
                    if kind != w.EXT_KIND or eseq != seq:
                        raise Failed("extension packet missing", f"kind {kind} seq {eseq} after frame seq {seq}")
                    try:
                        w.decode_ext(eseq, ebody)
                    except ValueError as ex:
                        raise Failed("invalid extension packet", f"frame {i}: {ex}") from ex
                    exts.append(w.packet(w.EXT_KIND, eseq, ebody))
                last = w.decode(seq, body)
                if max(last.p1_wins, last.p2_wins) < 2:   # the shard ended at the match end; so must this run
                    raise Failed("shard does not end at match end")
            try:
                rc = proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.terminate()
        if set(crashes.glob("*.dmp")) - old_dumps:
            raise Failed("game crash dump")
    finally:
        target.unlink(missing_ok=True)
    return exts, rc


_WORKER = None


def init_worker(slots):
    global _WORKER
    _WORKER = slots.get()
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL)


def convert(row, timeout, compress):
    """Runs in a pool process bound to one tree. Never raises: -> result dict."""
    mid = str(int(row["id"]))
    t0 = time.monotonic()
    res = dict(id=mid, worker=_WORKER)
    out = OUT / f"{mid}.npz"
    try:
        if out.exists():
            return dict(res, status="exists")
        rep = RAW / Path(row["file"]).name
        raw = rep.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise Failed("replay sha256 mismatch")
        shard = SHARDS / f"{mid}.npz"
        if not shard.is_file():
            raise Failed("no shard_v3")
        with np.load(shard, allow_pickle=False) as z:
            want = z["wire"].tobytes()
            want_off = z["offsets"].astype(np.int64)
        if len(want_off) < 2 or want_off[0] != 0 or want_off[-1] != len(want):
            raise Failed("bad shard")
        exts, rc = run_replay(rep, f"extcorpus_{mid}.rep", _WORKER, 17100 + _WORKER, want, want_off, timeout)
        n = len(want_off) - 1
        if len(exts) != n:
            raise Failed("extension count", f"{len(exts)} != {n}")
        blob = b"".join(exts)
        offsets = np.cumsum([0] + [len(p) for p in exts], dtype=np.int64)
        if offsets[-1] >= 2**32:
            raise Failed("too large for u4 offsets")
        arrays = dict(ext=np.frombuffer(blob, dtype="u1"), offsets=offsets.astype("<u4"), n_frames=n,
                      match_id=mid, rep_sha256=row["sha256"], shard_sha256=hashlib.sha256(want).hexdigest(),
                      wire_version=w.VERSION, ext_kind=w.EXT_KIND)
        fd, tmp = tempfile.mkstemp(dir=OUT, prefix=f".{mid}.", suffix=".tmp")
        tmp = Path(tmp)
        try:
            with os.fdopen(fd, "wb") as f:
                (np.savez_compressed if compress else np.savez)(f, **arrays)
            os.link(tmp, out)  # atomic publication; never overwrites
        finally:
            tmp.unlink(missing_ok=True)
        return dict(res, status="ok", frames=n, ext_bytes=len(blob), file_bytes=out.stat().st_size,
                    seconds=round(time.monotonic() - t0, 2), game_rc=rc)
    except Failed as ex:
        return dict(res, status="failed", reason=ex.reason, detail=str(ex), seconds=round(time.monotonic() - t0, 2))
    except Exception as ex:  # noqa: BLE001 - one replay must not stop the corpus
        return dict(res, status="failed", reason=type(ex).__name__, detail=repr(ex)[:500],
                    trace=traceback.format_exc()[-1500:], seconds=round(time.monotonic() - t0, 2))


def write_summary(rows):
    ids = [str(int(r["id"])) for r in rows]
    last = {}
    attempts = OUT / "attempts.jsonl"
    if attempts.exists():
        for line in attempts.read_text(encoding="utf8").splitlines():
            if line.strip():
                a = json.loads(line)
                last[a["id"]] = a
    converted, frames, ext_bytes, file_bytes, failed = 0, 0, 0, 0, {}
    for mid in ids:
        p = OUT / f"{mid}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                frames += int(z["n_frames"])
                ext_bytes += int(z["offsets"][-1])
            file_bytes += p.stat().st_size
            converted += 1
        elif mid in last and last[mid]["status"] == "failed":
            failed[mid] = dict(reason=last[mid]["reason"], detail=last[mid].get("detail", ""))
    summary = dict(
        corpus=len(ids), converted=converted, failed=len(failed), not_attempted=len(ids) - converted - len(failed),
        failed_by_reason=dict(Counter(f["reason"] for f in failed.values()).most_common()),
        failures=failed, total_frames=frames, total_ext_bytes_raw=ext_bytes, total_file_bytes=file_bytes,
        verified="every converted file: frame packets byte-identical to data/shards_v3 (wire and offsets), "
                 "exactly one decodable kind-6 packet per frame",
        updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, nargs="+", default=[21, 22, 23, 24], help="headless tree indexes")
    p.add_argument("--limit", type=int, default=None, help="convert at most this many missing replays")
    p.add_argument("--timeout", type=float, default=900.0, help="seconds per replay")
    p.add_argument("--compress", action="store_true", help="np.savez_compressed instead of np.savez")
    p.add_argument("--retry-failed", action="store_true", help="also retry replays whose last attempt failed")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in (DATA / "replays" / "manifest.jsonl").read_text().splitlines() if s.strip()]
    if a.summary_only:
        print(json.dumps({k: v for k, v in write_summary(rows).items() if k != "failures"}, indent=1))
        return 0
    if len(set(a.workers)) != len(a.workers) or any(not 1 <= x < 64 for x in a.workers):
        p.error("distinct worker indexes 1..63 required")
    failed_before = set()
    if (OUT / "attempts.jsonl").exists() and not a.retry_failed:
        last = {}
        for line in (OUT / "attempts.jsonl").read_text(encoding="utf8").splitlines():
            if line.strip():
                r = json.loads(line)
                last[r["id"]] = r["status"]
        failed_before = {k for k, v in last.items() if v == "failed"}
    todo = [r for r in rows if not (OUT / f"{int(r['id'])}.npz").exists() and str(int(r["id"])) not in failed_before]
    todo = todo[:a.limit]
    log = (OUT / "progress.log").open("a", encoding="utf8")
    attempts = (OUT / "attempts.jsonl").open("a", encoding="utf8")

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"start: {len(todo)} replays to convert on trees {a.workers} "
        f"({len(failed_before)} earlier failures skipped, compress={a.compress})")
    ctx = mp.get_context("spawn")
    slots = ctx.Queue()
    for x in a.workers:
        slots.put(x)
    start = time.monotonic()
    done = ok = bad = frames = ext_bytes = file_bytes = 0
    with ProcessPoolExecutor(len(a.workers), mp_context=ctx, initializer=init_worker, initargs=(slots,)) as pool:
        futures = [pool.submit(convert, r, a.timeout, a.compress) for r in todo]
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            if r["status"] != "exists":
                attempts.write(json.dumps(r) + "\n")
                attempts.flush()
            if r["status"] == "ok":
                ok += 1
                frames += r["frames"]
                ext_bytes += r["ext_bytes"]
                file_bytes += r["file_bytes"]
                say(f"[{done}/{len(todo)}] ok {r['id']} w{r['worker']} {r['frames']} frames {r['seconds']}s "
                    f"{r['file_bytes'] / r['frames']:.0f} B/frame")
            elif r["status"] == "failed":
                bad += 1
                say(f"[{done}/{len(todo)}] FAILED {r['id']} w{r['worker']}: {r['detail']}")
            el = time.monotonic() - start
            if done % 20 == 0 or done == len(todo):
                eta = el / done * (len(todo) - done)
                say(f"progress {done}/{len(todo)} ok={ok} failed={bad} frames={frames} "
                    f"{frames / max(el, 1e-9):.0f} frames/s, file {file_bytes / 2**30:.2f} GiB "
                    f"({file_bytes / max(frames, 1):.0f} B/frame, raw {ext_bytes / max(frames, 1):.0f}), "
                    f"elapsed {el / 60:.1f} min, eta {eta / 60:.1f} min")
    s = write_summary(rows)
    say(f"done: run ok={ok} failed={bad}; corpus converted={s['converted']}/{s['corpus']} failed={s['failed']} "
        f"by reason {s['failed_by_reason']} frames={s['total_frames']} files={s['total_file_bytes'] / 2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
