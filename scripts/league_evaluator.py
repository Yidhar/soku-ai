"""Evaluator for the population league's shared evaluation queue (soku_ai.evalq), e.g. on the workstation.

Claims open chunks from gs://soku-league-v13-as2/league/evalq2 (never local_only ones), downloads only the checkpoints
a chunk names (league/<path>, cached; the legacy yardsticks live under league/legacy/), plays the chunk's games on the
local headless trees (SOKU_AI_ROOT, runtime_headless_worker<id>) and uploads the rows. Every process runs at
below-normal priority.

  start:  C:\\Python313\\python.exe D:\\thsoku\\soku-ai-v12\\scripts\\league_evaluator.py --workers 12
  stop:   create the stop file (default <cache>/STOP); unfinished chunks are given back (leases released)

--mode resident (default, 2026-12-12 speed-up): soku_ai.eval_service.GameService - workers / threads resident
processes, `threads` game threads each sharing one batched v13 decider (--infer hub; fused = batch 1), checkpoints
loaded once per process; chunks are claimed in priority order while fewer than --capacity games are queued.
--mode subprocess: the first version (one evaluate_jobs subprocess per chunk, --chunk-workers game workers each);
use it with --queue .../evalq for the first queue version.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import evalq  # noqa: E402
from soku_ai.eval_service import below_normal  # noqa: E402

BELOW_NORMAL = 0x00004000


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queue", default=f"gs://soku-league-v13-as2/league/{evalq.PREFIX_V2}")
    p.add_argument("--league", default="gs://soku-league-v13-as2/league", help="where checkpoints live")
    p.add_argument("--root", default="D:/thsoku/soku-ai", help="SOKU_AI_ROOT: holds runtime_headless_worker<id>")
    p.add_argument("--cache", type=Path, default=Path("D:/thsoku/soku-ai/data/league_eval_cache"))
    p.add_argument("--workers", type=int, default=12, help="game workers in total")
    p.add_argument("--worker-base", type=int, default=1, help="first local tree id")
    p.add_argument("--mode", choices=("resident", "subprocess"), default="resident")
    p.add_argument("--threads", type=int, default=2,
                   help="resident: game threads per process sharing one batched decider (a process is GIL-bound at "
                        "~1 core: 2 keeps most of the batching gain, 4 halves per-game speed)")
    p.add_argument("--infer", choices=("hub", "fused", "eager"), default="hub",
                   help="v13 decisions: hub = batched across a process's games, fused = frozen batch 1, eager = old")
    p.add_argument("--bf16", action="store_true", help="resident: bf16 autocast in the decision graph")
    p.add_argument("--max-wait", type=float, default=0.05, help="hub: longest wait for a fuller batch (s)")
    p.add_argument("--capacity", type=int, default=None, help="resident: max submitted games before pausing claims (default: workers)")
    p.add_argument("--chunk-workers", type=int, default=4, help="subprocess: game workers per chunk subprocess")
    p.add_argument("--lease", type=int, default=300)
    p.add_argument("--poll", type=float, default=10.0)
    p.add_argument("--stop-file", type=Path, default=None)
    p.add_argument("--once", action="store_true", help="exit when the queue is empty")
    return p


def main():
    a = parser().parse_args()
    below_normal()
    a.cache.mkdir(parents=True, exist_ok=True)
    stop = a.stop_file or a.cache / "STOP"
    stop.unlink(missing_ok=True)
    (a.cache / "evaluator.pid").write_text(str(os.getpid()))
    qb, qp = evalq.split_remote(a.queue)
    lb, lp = evalq.split_remote(a.league)
    import threading
    cancel = threading.Event()           # set at stop: in-flight GCS retries give up (never minutes on a dead proxy)
    gq = evalq.GCS(qb, cancel=cancel)
    gl = gq if lb == qb else evalq.GCS(lb, cancel=cancel)
    owner = f"eval@{socket.gethostname()}:{os.getpid()}"
    queue = evalq.Queue(gq, qp, owner, a.lease)
    log = open(a.cache / "evaluator.log", "a", encoding="utf8")
    stats = a.cache / "stats.jsonl"

    say_lock = threading.Lock()

    def say(**kw):
        with say_lock:                   # background claim / renew / upload threads log too
            print(json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), **kw)), file=log, flush=True)
            print(json.dumps(kw), flush=True)

    def local(enc):
        """'league:<rel>' -> cached local file (downloaded once)."""
        if not (isinstance(enc, str) and enc.startswith("league:")):
            return enc
        rel = enc[len("league:"):]
        dst = a.cache / "ckpt" / rel
        if not dst.is_file():
            gl.download(f"{lp}/{rel}", dst)
        return str(dst)

    if a.mode == "resident":
        return resident(a, queue, local, say, stop, stats, owner)
    return subprocess_mode(a, queue, gq, local, say, stop, stats, log, owner)


def resident(a, queue, local, say, stop, stats, owner):
    from soku_ai.eval_service import ChunkRunner, GameService
    wids = list(range(a.worker_base, a.worker_base + a.workers))
    os.environ["SOKU_AI_ROOT"] = a.root
    new_service = lambda: GameService(wids, threads=a.threads, infer=a.infer, bf16=a.bf16, max_wait=a.max_wait,
                                      root=a.root, cwd=a.root)
    svc = new_service()
    runner = ChunkRunner(queue, svc, local, capacity=a.capacity, say=say, stats_file=stats, infer=a.infer)
    say(event="start", owner=owner, mode="resident", processes=len(svc.procs), threads=a.threads, worker_ids=wids,
        infer=a.infer, queue=a.queue, proxy=queue.g.pool.proxy.geturl() if queue.g.pool.proxy else None, renew_s=runner.renew_s)
    # claims, lease renewals (every lease / 3) and uploads run in background threads; this loop only collects games,
    # watches the worker processes and the STOP file, so no network call can hold it
    runner.start(poll=a.poll)
    t_stats = time.time()
    try:
        while not stop.exists():
            try:
                runner.pump()
                if svc.alive() < len(svc.procs):         # a worker process died: its chunks go back, start over
                    say(event="service_restart", alive=svc.alive(), processes=len(svc.procs))
                    runner.fail_all("evaluation process died")
                    svc.close()
                    svc = runner.svc = new_service()
                if a.once and runner.queue_empty and not runner.busy() and svc.backlog == 0:
                    break
                if time.time() - t_stats > 600:
                    t_stats = time.time()
                    say(event="net_stats", **{k: round(v, 1) for k, v in runner.net_stats.items()},
                        gcs=queue.g.stats, tls_connects=queue.g.pool.connects)
            except KeyboardInterrupt:
                raise
            except Exception as exc:                     # noqa: BLE001 - never exit on an error: log and go on
                say(event="loop_error", error=repr(exc)[:300])
                time.sleep(5.0)
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        runner.shutdown()
        svc.close()
        say(event="stop", games=runner.games_done, **{k: round(v, 1) for k, v in runner.net_stats.items()},
            tls_connects=queue.g.pool.connects)


def subprocess_mode(a, queue, gq, local, say, stop, stats, log, owner):
    slots = max(1, a.workers // a.chunk_workers)
    free = [list(range(a.worker_base + k * a.chunk_workers, a.worker_base + (k + 1) * a.chunk_workers))
            for k in range(slots)]
    env = dict(os.environ, SOKU_AI_ROOT=a.root, PYTHONPATH=str(ROOT / "python"))
    work = a.cache / "work"
    work.mkdir(exist_ok=True)
    running = {}
    say(event="start", owner=owner, mode="subprocess", slots=slots, worker_ids=free, queue=a.queue)
    try:
        while not stop.exists():
            for key, run in list(running.items()):
                if run["proc"].poll() is None:
                    if time.time() - run["renewed"] > 60:
                        g = queue.renew(run["lease"], run["gen"])
                        run.update(gen=g or run["gen"], renewed=time.time())
                    continue
                del running[key]
                free.append(run["wids"])
                if run["proc"].returncode:
                    say(event="chunk_failed", chunk=key, rc=run["proc"].returncode)
                    gq.delete(run["lease"])                    # back to the queue
                    continue
                rows = json.loads(run["rf"].read_text(encoding="utf8"))
                back = run["back"]
                rows = [dict(r, target=back.get(r["target"], r["target"])) if r.get("target") else r for r in rows]
                secs = time.time() - run["t"]
                queue.complete(run["ch"], rows, secs)
                with open(stats, "a", encoding="utf8") as f:
                    f.write(json.dumps(dict(t=time.time(), chunk=key, games=len(rows), seconds=round(secs, 1))) + "\n")
                say(event="chunk_done", chunk=key, games=len(rows), seconds=round(secs, 1))
            took = False
            if free:
                for name in queue.open_chunks():
                    key = name.split("/jobs/", 1)[1]
                    if key in running:
                        continue
                    c = queue.claim(name)
                    if not c:
                        continue
                    ch, gen, lease = c
                    try:
                        ck = local(ch["ckpt"])
                        back, jobs = {}, []
                        for j in ch["jobs"]:
                            lp_ = local(j[3]) if j[3] else None
                            if lp_:
                                back[lp_] = j[3]
                            jobs.append(list(j[:3]) + [lp_] + list(j[4:]))
                    except Exception as exc:                   # noqa: BLE001
                        say(event="fetch_failed", chunk=key, error=repr(exc))
                        gq.delete(lease)
                        continue
                    wids = free.pop(0)
                    tag = key.replace("/", "_").replace(".json", "")
                    jf, rf = work / f"{tag}.json", work / f"{tag}_rows.json"
                    jf.write_text(json.dumps(dict(ckpt=ck, jobs=jobs, worker_ids=wids, difficulty=ch["difficulty"],
                                                  seed=ch["seed"], script_com=ch["script_com"],
                                                  infer=ch.get("infer", a.infer))), encoding="utf8")
                    proc = subprocess.Popen([sys.executable, "-c", evalq.EVAL_CODE, str(jf), str(rf)], env=env,
                                            cwd=a.root, stdout=log, stderr=subprocess.STDOUT,
                                            **(dict(creationflags=BELOW_NORMAL) if os.name == "nt" else {}))
                    running[key] = dict(proc=proc, rf=rf, lease=lease, gen=gen, wids=wids, t=time.time(),
                                        renewed=time.time(), ch=ch, back=back)
                    say(event="chunk_start", chunk=key, games=len(jobs), worker_ids=wids)
                    took = True
                    if not free:
                        break
            if a.once and not running and not took:
                break
            time.sleep(2 if took else a.poll)
    except KeyboardInterrupt:
        pass
    finally:
        for key, run in running.items():
            run["proc"].kill()
            gq.delete(run["lease"])
            say(event="released", chunk=key)
        say(event="stop")


if __name__ == "__main__":
    main()
