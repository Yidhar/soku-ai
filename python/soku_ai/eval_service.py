"""Resident evaluation workers for the league's shared evaluation queue (soku_ai.evalq), 2026-12-12 speed-up plan.

Before: every claimed chunk (4 games) started a python process with a ProcessPoolExecutor(4), each worker importing
torch and loading the checkpoints again (0.35 s launch stagger), then exited.

GameService: P worker processes x T game threads, started once and kept. Each thread owns one game worker id
(headless tree runtime_headless_worker<id>, port 17200 + id) and plays ONE BO3 job at a time with
soku_ai.evaluation.eval_worker_jobs - the same job tuple, per-job options and chunk seed a chunk subprocess used, so
rows are produced exactly as before. A process keeps the policies it loaded (eval_fast.NetCache: a checkpoint is
loaded and traced only when its path / size / mtime changes) and its threads share one decider: HubDecider (T > 1,
the v13 decisions of all its games batched per net, i.e. all player 1s = the candidate, all player 2s = one rival)
or FusedDecider (T = 1). Games are handed out one at a time from a shared queue, so a chunk's games spread over all
idle threads and a thread moves straight on to the next chunk's games.

ChunkRunner: the claim loop of one evaluator on a GameService: claims whole chunks while fewer than `capacity`
games are queued or running (default: one per slot; name order = priority, see evalq.new_batch_id), renews leases,
uploads a chunk's rows when its last game is done and
gives a failed chunk back (after `max_fail` local failures it reports the error to the coordinator).
"""
from __future__ import annotations

import json
import os
import queue as _queue
import sys
import threading
import time
import traceback
from pathlib import Path

__all__ = ["GameService", "ChunkRunner", "below_normal"]


def below_normal():
    """This process (and the games it starts) at below-normal priority / nice 10."""
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:                                    # noqa: BLE001
        if os.name != "nt":
            try:
                os.nice(10)
            except OSError:
                pass


# --------------------------------------------------------------------------------------------- worker process
CANCEL_RING = 1 << 14
PERF_GAME_LIMIT = 32                    # bound a single log entry even with a large/custom chunk size


def _serve(inq, outq, wids, cfg, cancel=None):
    """One resident worker process: len(wids) game threads, one decider, one net cache."""
    import inspect
    os.environ.update(cfg.get("env") or {})
    if cfg.get("cwd"):
        os.chdir(cfg["cwd"])
    if cfg.get("below_normal", True):
        below_normal()
    import torch
    torch.set_num_threads(1)
    from . import evaluation
    from .eval_fast import FusedDecider, HubDecider, NetCache
    from .evaluation import eval_worker_jobs
    # Mixed-version workers and test doubles can still skip queued games without a mid-game hook.
    cancel_error = getattr(evaluation, "GameCancelled", ())
    supports_cancel = cancel is not None and cancel_error and "cancel_requested" in inspect.signature(eval_worker_jobs).parameters
    if cfg.get("patch_env"):                             # tests: "module:Class" replaces the headless game
        import importlib
        mod, attr = cfg["patch_env"].split(":")
        evaluation.HeadlessBattleEnv = getattr(importlib.import_module(mod), attr)
    infer = cfg.get("infer", "hub")
    hub = infer == "hub" and len(wids) > 1
    decider = (HubDecider(max_wait=cfg.get("max_wait", 0.05), bf16=cfg.get("bf16", False)) if hub
               else FusedDecider(bf16=cfg.get("bf16", False)))
    nets = NetCache(cfg.get("max_nets", 8))
    pid = os.getpid()

    def thread(wid, rank):
        first = True
        while True:
            item = inq.get()
            if item is None:
                return
            tid, t = item
            picked = time.perf_counter()
            if cancel is not None and cancel[tid % CANCEL_RING] == tid + 1:
                outq.put(("done", tid, False, "cancelled", wid, picked, None))
                continue
            outq.put(("start", tid, pid))
            try:
                decider.register()
                extra = {}
                if supports_cancel:
                    extra["cancel_requested"] = lambda tid=tid: cancel[tid % CANCEL_RING] == tid + 1
                res = eval_worker_jobs(
                    t["ckpt"], wid, [tuple(t["job"])], t.get("difficulty", 3), False, False, t["seed"],
                    stagger_rank=rank if first else 0, script_com=bool(t.get("script_com")),
                    v13_infer=t.get("infer", infer), decider=decider, nets=nets, **extra)
                outq.put(("done", tid, True, res[0][0], wid, picked, time.perf_counter()))
            except cancel_error:
                outq.put(("done", tid, False, "cancelled", wid, picked, time.perf_counter()))
            except BaseException as exc:                 # noqa: BLE001
                traceback.print_exc()
                outq.put(("done", tid, False, f"{type(exc).__name__}: {exc}", wid, picked, time.perf_counter()))
            finally:
                decider.unregister()
            first = False

    threads = [threading.Thread(target=thread, args=(w, k), daemon=True, name=f"game{w}") for k, w in enumerate(wids)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    outq.put(("exit", None, pid))


class GameService:
    """P x T resident game threads over `worker_ids` (see module doc). submit() one game, poll() the finished ones."""

    def __init__(self, worker_ids, threads=4, infer="hub", bf16=False, max_wait=0.05, root=None, cwd=None,
                 below=True, max_nets=8, log=None, patch_env=None):
        import multiprocessing as mp
        self.ctx = mp.get_context("spawn")
        self.wids = [int(w) for w in worker_ids]
        if not self.wids:
            raise ValueError("no worker ids")
        T = max(1, int(threads))
        env = {}
        if root:
            env["SOKU_AI_ROOT"] = str(root)
        cfg = dict(infer=infer, bf16=bool(bf16), max_wait=float(max_wait), env=env, cwd=cwd, below_normal=below,
                   max_nets=max_nets, patch_env=patch_env)
        self.inq, self.outq = self.ctx.Queue(), self.ctx.Queue()
        self.cancelled = self.ctx.Array("q", CANCEL_RING, lock=False)
        self.procs = []
        for k in range(0, len(self.wids), T):
            p = self.ctx.Process(target=_serve, args=(self.inq, self.outq, self.wids[k:k + T], cfg, self.cancelled),
                                 daemon=True)
            p.start()
            self.procs.append(p)
        self.slots = len(self.wids)
        self.started = {}                 # tid -> pid
        self.submitted = set()
        self._submitted_at = {}
        self.last_timings = {}            # only the most recent poll; never attached to game rows
        self.log = log or (lambda **kw: None)

    @property
    def backlog(self):
        return len(self.submitted)

    def submit(self, tid, task):
        """task: dict(ckpt, job, difficulty, seed, script_com, infer)."""
        self.submitted.add(tid)
        self._submitted_at[tid] = time.perf_counter()
        self.inq.put((tid, task))

    def cancel(self, tids):
        """Skip queued games; fast v13 games also check between frames. poll() returns (tid, False, "cancelled")."""
        for tid in tids:
            self.cancelled[tid % CANCEL_RING] = tid + 1

    def poll(self, timeout=0.0):
        """-> [(tid, ok, row or error text)]; last_timings[tid] is optional, local-only telemetry."""
        out = []
        self.last_timings = {}
        deadline = time.time() + timeout
        while True:
            try:
                msg = self.outq.get(timeout=max(0.0, deadline - time.time())) if timeout else self.outq.get_nowait()
            except (_queue.Empty, EOFError, OSError):
                break
            kind, tid = msg[0], msg[1]
            if kind == "start":
                self.started[tid] = msg[2]
            elif kind == "done":
                self.started.pop(tid, None)
                if tid in self.submitted:
                    self.submitted.discard(tid)
                    sent = self._submitted_at.pop(tid, None)
                    if len(msg) >= 7 and sent is not None:
                        # perf_counter uses the same monotonic clock across processes. Don't charge
                        # the worker for time spent waiting for the parent's next poll.
                        wid, picked, finished = msg[4:7]
                        self.last_timings[tid] = dict(worker=wid, queue_s=round(picked - sent, 4),
                                                      run_s=round(finished - picked, 4) if finished is not None else None)
                    out.append((tid, msg[2], msg[3]))
            timeout = 0
        dead = {p.pid for p in self.procs if not p.is_alive()}
        if dead:
            for tid, pid in list(self.started.items()):
                if pid in dead:                          # its process died mid-game: the game failed
                    self.started.pop(tid)
                    self.submitted.discard(tid)
                    self._submitted_at.pop(tid, None)
                    out.append((tid, False, f"evaluation process {pid} died"))
        return out

    def alive(self):
        return sum(p.is_alive() for p in self.procs)

    def close(self, timeout=10.0):
        for _ in range(self.slots):
            self.inq.put(None)
        t0 = time.time()
        for p in self.procs:
            p.join(max(0.1, timeout - (time.time() - t0)))
            if p.is_alive():
                p.terminate()


# ----------------------------------------------------------------------------------------------- claim loop
class ChunkRunner:
    """Claims chunks of an evalq.Queue and plays their games on a GameService (see module doc).

    fetch(enc) -> local path of a chunk's checkpoint reference ('league:<rel>' or a plain path); rows go back with the
    references the chunk named (targets mapped back).

    Two ways to drive it:
      tick()            everything on the caller's thread (the coordinator, which has a fast direct link);
      start() / pump() / shutdown()   background mode (evaluators behind a slow proxy, 2026-12-12): a claimer thread
                        (listing, claims, checkpoint downloads), a renewer thread (every lease renewed after renew_s,
                        default lease / 3, retried every min(5 s, renew_s / 2) until it lands) and an uploader thread (results, failures,
                        lease releases, retried); pump() on the caller's thread only collects finished games and never
                        touches the network, so a stalled call cannot hold the evaluator or its STOP file."""

    def __init__(self, queue, service, fetch, *, accept_local_only=False, capacity=None, renew_s=None, max_fail=2,
                 say=None, stats_file=None, infer="hub"):
        self.q, self.svc, self.fetch = queue, service, fetch
        self.accept_local_only = accept_local_only
        # A claim is atomic: at most one final chunk may cross this refill threshold.
        self.capacity = int(service.slots if capacity is None else capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be positive")
        self.renew_s = float(renew_s if renew_s is not None else max(1.0, getattr(queue, "lease_s", 300) / 3.0))
        self.max_fail = int(max_fail)
        self.say = say or (lambda **kw: None)
        self.stats_file = stats_file
        self.infer = infer
        self.running = {}                 # job name -> chunk state (games playing / queued)
        self.uploading = {}               # job name -> chunk state (all games back, result not uploaded yet)
        self.fails = {}                   # job name -> local failures
        self.cool = {}                    # job name -> retry not before
        self.next_tid = 0
        self.games_done = 0
        self.lock = threading.RLock()
        self.threads = []
        self.stop_ev = None
        self.queue_empty = False          # background: the last listing had nothing open
        self.net_stats = dict(claims=0, claim_s=0.0, renews=0, renew_s=0.0, uploads=0, upload_s=0.0, listings=0,
                              listing_s=0.0, net_errors=0)

    @staticmethod
    def _short(name):
        return name.split("/jobs/", 1)[-1]

    def _timed(self, key, fn, *a, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            self.net_stats[key + "s"] += 1
            self.net_stats[key + "_s"] += time.perf_counter() - t0

    def _claim_more(self, names):
        if self.svc.backlog >= self.capacity:
            return False
        took = False
        for name in names:
            if self.stop_ev is not None and self.stop_ev.is_set():
                break
            if self.svc.backlog >= self.capacity:
                break
            with self.lock:
                if name in self.running or name in self.uploading or self.cool.get(name, 0) > time.time():
                    continue
            c = self._timed("claim", self.q.claim, name, accept_local_only=self.accept_local_only)
            if not c:
                continue
            ch, gen, lease = c
            try:
                ck = self.fetch(ch["ckpt"])
                back, jobs = {}, []
                for j in ch["jobs"]:
                    lp = self.fetch(j[3]) if j[3] else None
                    if lp:
                        back[str(lp)] = j[3]
                    jobs.append(list(j[:3]) + [lp] + list(j[4:]))
            except Exception as exc:                     # noqa: BLE001
                self.say(event="fetch_failed", chunk=name, error=repr(exc))
                self._quiet(self.q.g.delete, lease)
                self.cool[name] = time.time() + 300
                continue
            st = dict(ch=ch, lease=lease, gen=gen, t=time.time(), renewed=time.time(), back=back, rows={}, tids={}, timings={},
                      failed=None, cancelled=False)
            with self.lock:
                for k, j in enumerate(jobs):
                    tid = self.next_tid
                    self.next_tid += 1
                    st["tids"][tid] = k
                    self.svc.submit(tid, dict(ckpt=ck, job=j, difficulty=ch.get("difficulty", 3), seed=ch["seed"],
                                              script_com=ch.get("script_com", False),
                                              infer=ch.get("infer", self.infer)))
                self.running[name] = st
            self.say(event="chunk_start", chunk=self._short(name), games=len(jobs))
            took = True
        return took

    def _quiet(self, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except Exception as exc:                         # noqa: BLE001 - best effort (lease release)
            self.net_stats["net_errors"] += 1
            self.say(event="net_error", call=getattr(fn, "__name__", "?"), error=repr(exc)[:200])
            return None

    @staticmethod
    def _perf(st):
        """One bounded local record per chunk, including work discarded on withdrawal. No policy data."""
        games = []
        for k, job in enumerate(st["ch"]["jobs"]):
            row = st["rows"].get(k, {})
            timing = st["timings"].get(k, {})
            score = row.get("score")
            games.append(dict(k=k, index=job[0], worker=timing.get("worker"),
                              queue_s=timing.get("queue_s"), run_s=timing.get("run_s"),
                              frames=row.get("frames"), score=score, rounds=sum(score) if score else None))
        def values(field):
            return [g[field] for g in games if g[field] is not None]

        return dict(planned=len(games), frames=sum(values("frames")), rounds=sum(values("rounds")),
                    max_queue_s=max(values("queue_s"), default=None), max_run_s=max(values("run_s"), default=None),
                    games=games[:PERF_GAME_LIMIT], omitted=max(0, len(games) - PERF_GAME_LIMIT))

    def _finish(self, name, st, **kw):
        """The network side of a chunk whose games are all back: result / error upload, lease release."""
        if st["cancelled"]:                              # withdrawn / done elsewhere: nothing to upload
            secs = time.time() - st["t"]
            self._quiet(self.q.g.delete, st["lease"], **kw)
            self.say(event="chunk_withdrawn", chunk=self._short(name), games=len(st["rows"]),
                     seconds=round(secs, 1), perf=self._perf(st))
            return
        if st["failed"] is not None:
            n = self.fails[name] = self.fails.get(name, 0) + 1
            self.say(event="chunk_failed", chunk=self._short(name), error=st["failed"], fails=n)
            if n >= self.max_fail:                       # deterministic failure: tell the coordinator
                ch = st["ch"]
                self.q.g.put_json(f"{self.q.p}/results/{ch['batch']}/{ch['chunk']:04d}.json",
                                  dict(owner=self.q.owner, rows=[], error=st["failed"], games=0), **kw)
            self._quiet(self.q.g.delete, st["lease"], **kw)          # back to the queue
            self.cool[name] = time.time() + 30
            return
        back = st["back"]
        rows = [st["rows"][k] for k in sorted(st["rows"])]
        rows = [dict(r, target=back.get(str(r["target"]), r["target"])) if r.get("target") else r for r in rows]
        secs = time.time() - st["t"]
        self._timed("upload", self.q.complete, st["ch"], rows, secs, **kw)
        self._quiet(self.q.g.delete, st["lease"], **kw)
        self.games_done += len(rows)
        # Keep stats.jsonl success-only: existing throughput counters sum its games directly.
        summary = dict(chunk=self._short(name), games=len(rows), seconds=round(secs, 1), perf=self._perf(st))
        if self.stats_file:
            with open(self.stats_file, "a", encoding="utf8") as f:
                f.write(json.dumps(dict(t=time.time(), resident=True, **summary)) + "\n")
        self.say(event="chunk_done", **summary)

    def _collect(self):
        """Finished games -> their chunks (no network). -> chunks whose games are all back."""
        with self.lock:
            done = self.svc.poll()
            timings = getattr(self.svc, "last_timings", {})
            by_tid = {tid: name for name, st in self.running.items() for tid in st["tids"]}
            for tid, ok, val in done:
                name = by_tid.get(tid)
                if name is None:
                    continue
                st = self.running[name]
                k = st["tids"].pop(tid)
                if tid in timings:
                    st["timings"][k] = timings[tid]
                if ok:
                    st["rows"][k] = val
                elif st["failed"] is None and not st["cancelled"]:
                    st["failed"] = val
            out = [(name, st) for name, st in self.running.items() if not st["tids"]]
            for name, _ in out:
                del self.running[name]
            return out

    def _mark_withdrawn(self, names):
        listed = set(names)
        with self.lock:
            for name, st in self.running.items():
                if name not in listed and not st["cancelled"]:     # withdrawn by the coordinator or completed elsewhere
                    st["cancelled"] = True
                    self.svc.cancel(list(st["tids"]))

    # -- synchronous mode (coordinator)
    def tick(self, claim=True):
        """Collect finished games, finish / renew chunks, claim more. -> True when it claimed something."""
        names = self.q.open_chunks()
        # Mark withdrawals before removing already-finished games from running. In particular,
        # a game that completed just before this listing must not revive a withdrawn chunk.
        self._mark_withdrawn(names)
        finished = self._collect()
        for name, st in finished:
            self._finish(name, st)
        for name, st in list(self.running.items()):
            if time.time() - st["renewed"] > self.renew_s:
                g = self.q.renew(st["lease"], st["gen"])
                st.update(gen=g or st["gen"], renewed=time.time())
        return self._claim_more(names) if claim else False

    # -- background mode (scripts/league_evaluator.py)
    def start(self, poll=10.0):
        import queue as _q
        self.stop_ev = threading.Event()
        if getattr(self.q.g, "cancel", None) is None:
            try:
                self.q.g.cancel = threading.Event()
            except AttributeError:
                pass
        self.uploads = _q.Queue()
        self.poll_s = float(poll)
        for fn in (self._claimer, self._renewer, self._uploader):
            t = threading.Thread(target=fn, daemon=True, name=fn.__name__.strip("_"))
            t.start()
            self.threads.append(t)

    def pump(self):
        """Caller's thread, background mode: finished games -> upload queue. No network."""
        for name, st in self._collect():
            with self.lock:
                self.uploading[name] = st
            self.uploads.put((name, st, 0))

    def fail_all(self, reason):
        """Every chunk in play failed (its evaluation process died): their leases go back via the uploader."""
        with self.lock:
            items = list(self.running.items())
            self.running.clear()
            for name, st in items:
                st["tids"].clear()
                st["failed"] = st["failed"] or reason
                self.uploading[name] = st
        for name, st in items:
            self.uploads.put((name, st, 0))

    def _claimer(self):
        """Listing + claims. Any error (a dead proxy, a token that cannot be refreshed, an SSL EOF) only skips this
        round: the next one comes after poll_s, doubling per consecutive failure up to 60 s; games in play and their
        leases are untouched (the renewer keeps trying on its own)."""
        from .evalq import Cancelled
        fails = 0
        while not self.stop_ev.is_set():
            took = False
            try:
                if self.svc.backlog < self.capacity or self.running:
                    names = self._timed("listing", self.q.open_chunks)
                    self._mark_withdrawn(names)
                    self.queue_empty = not names
                    took = self._claim_more(names)
                if fails:
                    self.say(event="net_recovered", after_failures=fails)
                fails = 0
            except Cancelled:
                break
            except Exception as exc:                     # noqa: BLE001 - network: back off, never exit
                fails += 1
                self.net_stats["net_errors"] += 1
                self.say(event="net_error", call="claim_loop", error=repr(exc)[:200], failures=fails)
            wait = 1.0 if took else self.poll_s
            if fails:
                wait = min(60.0, self.poll_s * 2 ** (fails - 1))
            self.stop_ev.wait(wait)

    def _renewer(self):
        from .evalq import Cancelled
        while not self.stop_ev.wait(min(5.0, self.renew_s / 2)):
            with self.lock:
                due = [(n, st) for n, st in list(self.running.items()) + list(self.uploading.items())
                       if time.time() - st["renewed"] > self.renew_s and not st.get("lost")]
            for name, st in due:
                try:
                    g = self._timed("renew", self.q.renew, st["lease"], st["gen"])
                except Cancelled:
                    return
                except Exception as exc:                 # noqa: BLE001 - not renewed: retried in 5 s
                    self.net_stats["net_errors"] += 1
                    self.say(event="net_error", call="renew", chunk=self._short(name), error=repr(exc)[:200])
                    continue
                with self.lock:
                    if g:
                        st.update(gen=g, renewed=time.time())
                    else:
                        st["lost"] = True               # stolen after it expired: we finish it, the result is kept
                        self.say(event="lease_lost", chunk=self._short(name))

    def _uploader(self):
        import queue as _q
        from .evalq import Cancelled
        while True:
            try:
                name, st, tries = self.uploads.get(timeout=0.5)
            except _q.Empty:
                if self.stop_ev.is_set():
                    return
                continue
            try:
                self._finish(name, st)
                with self.lock:
                    self.uploading.pop(name, None)
            except Cancelled:
                self.uploads.put((name, st, tries))      # left for shutdown()'s flush
                return
            except Exception as exc:                     # noqa: BLE001
                self.net_stats["net_errors"] += 1
                self.say(event="net_error", call="upload", chunk=self._short(name), error=repr(exc)[:200],
                         tries=tries + 1)
                if self.stop_ev.wait(min(60.0, 5.0 * (tries + 1))):
                    self.uploads.put((name, st, tries + 1))
                    return
                self.uploads.put((name, st, tries + 1))

    def busy(self):
        with self.lock:
            return bool(self.running or self.uploading)

    def shutdown(self, join_s=40.0, flush_s=60.0):
        """Background mode: stop the threads (in-flight calls are cancelled at their next retry point), then within
        flush_s upload what is finished and give every unfinished chunk back."""
        import queue as _q
        self.stop_ev.set()
        cancel = getattr(self.q.g, "cancel", None)
        if cancel is not None:
            cancel.set()
        t0 = time.time()
        for t in self.threads:
            t.join(max(0.1, join_s - (time.time() - t0)))
        if cancel is not None:
            cancel.clear()
        end = time.time() + flush_s
        while time.time() < end:
            try:
                name, st, _ = self.uploads.get_nowait()
            except _q.Empty:
                break
            left = max(3.0, end - time.time())
            try:
                self._finish(name, st, deadline=left)
            except Exception as exc:                     # noqa: BLE001
                self.say(event="upload_dropped", chunk=self._short(name), error=repr(exc)[:200])
        self.release(deadline=max(3.0, end - time.time()))

    def idle(self):
        return not self.running

    def release(self, **kw):
        """Give every unfinished chunk back (stop)."""
        with self.lock:
            items = list(self.running.items())
            self.running.clear()
        for name, st in items:
            self._quiet(self.q.g.delete, st["lease"], **kw)
            self.say(event="released", chunk=self._short(name))
