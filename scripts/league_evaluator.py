"""Evaluator for the population league's shared evaluation queue (soku_ai.evalq), e.g. on the workstation.

Claims open chunks from gs://soku-league-v13-as2/league/evalq (never local_only ones), downloads only the checkpoints
a chunk names (league/<path>, cached), plays the chunk with soku_ai.evaluation.evaluate_jobs on the local headless
trees (SOKU_AI_ROOT, runtime_headless_worker<id>) and uploads the rows. Every process runs at below-normal priority.

  start:  C:\\Python313\\python.exe D:\\thsoku\\soku-ai-v12\\scripts\\league_evaluator.py --workers 12
  stop:   create the stop file (default <cache>/STOP); running chunks are killed and their leases released

One evaluate_jobs subprocess per chunk (--chunk-workers game workers each, from --worker-base on).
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

BELOW_NORMAL = 0x00004000


def below_normal():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:                                    # noqa: BLE001
        if os.name != "nt":
            os.nice(10)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queue", default="gs://soku-league-v13-as2/league/evalq")
    p.add_argument("--league", default="gs://soku-league-v13-as2/league", help="where checkpoints live")
    p.add_argument("--root", default="D:/thsoku/soku-ai", help="SOKU_AI_ROOT: holds runtime_headless_worker<id>")
    p.add_argument("--cache", type=Path, default=Path("D:/thsoku/soku-ai/data/league_eval_cache"))
    p.add_argument("--workers", type=int, default=12, help="game workers in total")
    p.add_argument("--chunk-workers", type=int, default=4, help="game workers per chunk subprocess")
    p.add_argument("--worker-base", type=int, default=1, help="first local tree id")
    p.add_argument("--lease", type=int, default=300)
    p.add_argument("--poll", type=float, default=10.0)
    p.add_argument("--stop-file", type=Path, default=None)
    p.add_argument("--once", action="store_true", help="exit when the queue is empty")
    a = p.parse_args()
    below_normal()
    a.cache.mkdir(parents=True, exist_ok=True)
    stop = a.stop_file or a.cache / "STOP"
    stop.unlink(missing_ok=True)
    (a.cache / "evaluator.pid").write_text(str(os.getpid()))
    qb, qp = evalq.split_remote(a.queue)
    lb, lp = evalq.split_remote(a.league)
    gq = evalq.GCS(qb)
    gl = gq if lb == qb else evalq.GCS(lb)
    owner = f"eval@{socket.gethostname()}:{os.getpid()}"
    queue = evalq.Queue(gq, qp, owner, a.lease)
    slots = max(1, a.workers // a.chunk_workers)
    free = [list(range(a.worker_base + k * a.chunk_workers, a.worker_base + (k + 1) * a.chunk_workers))
            for k in range(slots)]
    env = dict(os.environ, SOKU_AI_ROOT=a.root, PYTHONPATH=str(ROOT / "python"))
    work = a.cache / "work"
    work.mkdir(exist_ok=True)
    log = open(a.cache / "evaluator.log", "a", encoding="utf8")
    stats = a.cache / "stats.jsonl"

    def say(**kw):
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

    running = {}
    say(event="start", owner=owner, slots=slots, worker_ids=free)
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
                                                  seed=ch["seed"], script_com=ch["script_com"])), encoding="utf8")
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
