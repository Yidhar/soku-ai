"""v13 population league (docs/v13_league_population.md; user decisions 2026-12-12).

AlphaStar-style persistent population, every learner its own train_ppo run resuming its own latest.pt:
  Mains        main_utsuho (--p1-char 18), main_youmu (5), main_universal (the other 18 characters); opponents of
               every character from the pool (PFSP per (opponent, character), v3 anchor quota 0.15, mirror
               opponents thinned by --mirror-keep);
  main exploiters  mx_pressure / mx_zoning / mx_hybrid / mx_special (5 characters each), targets = the newest Utsuho
               and Youmu Main snapshots (each match draws one); frozen into the pool at >= 55 % (40 BO3) and
               restarted from the anchor;
  league exploiters lx_1 / lx_2 (all characters) against the whole pool (PFSP); frozen when they beat a pool sample
               on average, never reset (unless they collapse).
Pool = the v3 anchor + the Mains' snapshots (newest pool_per_lineage per Main) + frozen exploiters: no rule / scripted
AI, no older models (train_ppo refuses them for v13). Styles only through existing knobs (reward profile = taken
weight, KL strength, entropy): no new reward terms.

Shared state: a store directory, optionally mirrored to a same-region bucket (--remote gs://...): config.json,
pool.json, targets.json, control/<learner>.json (coordinator) and published/<learner>.json + snapshots/<learner>/
(each learner). One coordinator (on the coordinator VM) evaluates and decides; any VM can be preempted and resumes
with the same command.

  python scripts/run_v13_league.py init --store /data/league --remote gs://B/league --anchor final_calibrated_v3.pt       --vms 6 [--legacy-pool ... --diag-blocks ...] -- --deck-pool <pro decks> --pool-p1 1 --pool-p2 1 --bf16 auto
  python scripts/run_v13_league.py learner --store /data/league --remote gs://B/league --work /data/work --name X
  python scripts/run_v13_league.py coordinator --store /data/league --remote gs://B/league --work /data/work
  python scripts/run_v13_league.py plan --store /data/league
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = "league_state.json"
ALL_CHARS = tuple(range(20))
# the league store's bucket (asia-south2, same region as the VMs) - the one place it is written down
DEFAULT_REMOTE = "gs://soku-league-v13-as2/league"
ANCHOR_ELO = 1500.0


# ----------------------------------------------------------------------------------------------- Bradley-Terry
def bradley_terry(games, anchor, anchor_elo=ANCHOR_ELO, iters=400, prior=1e-3):
    """Elo ratings from (a, b, score_a) games (score 1 / 0.5 / 0), `anchor` held at anchor_elo. A weak Gaussian
    prior towards the anchor's rating keeps players with all-win / all-loss records finite."""
    players = sorted({p for g in games for p in g[:2]} | {anchor})
    idx = {p: i for i, p in enumerate(players)}
    r = [0.0] * len(players)              # natural-log strength units
    for _ in range(iters):
        grad = [-prior * x for x in r]
        hess = [prior] * len(players)
        for a, b, s in games:
            i, j = idx[a], idx[b]
            p = 1.0 / (1.0 + math.exp(r[j] - r[i]))
            grad[i] += s - p
            grad[j] -= s - p
            w = p * (1 - p)
            hess[i] += w
            hess[j] += w
        step = 0.0
        for k in range(len(players)):
            if players[k] == anchor:
                continue
            d = grad[k] / hess[k]
            r[k] += d
            step = max(step, abs(d))
        r = [x - r[idx[anchor]] for x in r]
        if step < 1e-7:
            break
    scale = 400.0 / math.log(10.0)
    return {p: anchor_elo + scale * r[idx[p]] for p in players}


def wilson_lcb(wins, n, z=1.0):
    if n <= 0:
        return 0.0
    p = wins / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - rad) / den


# ------------------------------------------------------------------------------------------------- side effects
class Runner:
    """The league's side effects: train_ppo runs, evaluation games, the offline diag. Tests swap in a fake.

    Evaluation games (2026-12-12 speed-up): with control/evalq.json enabled they go through the shared queue version 2
    (soku_ai.evalq, prefix evalq2): `submit` publishes a Batch (chunks in priority order, per-group windows for the
    sequential tests), `tick` pumps / polls every active batch and lets the coordinator's own resident evaluator
    (soku_ai.eval_service on its eval worker ids) claim chunks like any other evaluator; `games` is the blocking call.
    Without the queue: one evaluate_jobs subprocess per call, as before."""

    store_root = None                      # the league store's local root (set by the coordinator): path encoding

    def __init__(self, cfg, out):
        self.cfg, self.out = cfg, out
        self._q = None                     # (queue settings, evalq.Queue, GCS) of queue version 2
        self._local = None                 # the coordinator's own ChunkRunner (resident games)
        self.used_keys = set()             # registry keys submitted / adopted since the last reset
        self._ready_frozen = set()
        self._retry_frozen = {}

    def _env(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("SOKU_AI_ROOT", str(Path(self.cfg["data_root"])))
        return env

    def _popen_kw(self):
        kw = dict(env=self._env(), cwd=self.cfg["data_root"])
        if os.name == "nt" and self.cfg.get("below_normal"):
            kw["creationflags"] = 0x00004000          # BELOW_NORMAL_PRIORITY_CLASS
        return kw

    def train(self, args, log):
        """One train_ppo invocation; returns its exit code (2 = early stop on sustained collapse)."""
        # Linux: workers must be spawned once torch has threads (scripts/remote/run_ppo.py)
        launcher = ["-m", "soku_ai.train_ppo"] if os.name == "nt" else [str(ROOT / "scripts/remote/run_ppo.py")]
        cmd = [sys.executable, *launcher, *map(str, args)]
        with open(log, "a", encoding="utf8") as f:
            print(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}", file=f, flush=True)
            return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, **self._popen_kw())

    def evalq_settings(self):
        """control/evalq.json of the league store or None: the shared evaluation queue (soku_ai.evalq) is used while
        it says enabled. Keys: enabled, remote (default gs://<league bucket>/league/evalq2), league (where evaluators
        fetch checkpoints, default DEFAULT_REMOTE), chunk (8), lease_s (300), threads (2 game threads per resident
        process: one process is GIL-bound at ~1 core, 2 games per process keep most of the batching gain), infer (hub | fused | eager), window (16 unfinished games per sequential-test group), local (play
        chunks on the coordinator's own eval workers, default true)."""
        if self.store_root is None:
            return None
        try:
            d = json.loads((Path(self.store_root) / "control" / "evalq.json").read_text())
        except (OSError, ValueError):
            return None
        return d if d.get("enabled") else None

    def is_async(self):
        return self.evalq_settings() is not None

    def games(self, ckpt, jobs, *, script_com=False, difficulty=3):
        """Play BO3 jobs (index, kind, char, rival, opts) -> list of rows (soku_ai.evaluation.evaluate_jobs)."""
        if not jobs:
            return []
        if self.is_async():
            b = self.submit(ckpt, jobs, script_com=script_com, difficulty=difficulty)
            try:
                while not b.ready():
                    self.tick([b])
                    time.sleep(2)
                return b.result()
            finally:
                b.drop()
        tmp = self.out / "_jobs.json"
        res = self.out / "_rows.json"
        qs_infer = (self.cfg.get("eval_infer") or "fused")
        tmp.write_text(json.dumps(dict(ckpt=str(ckpt), jobs=jobs, script_com=script_com, difficulty=difficulty,
                                       workers=self.cfg["eval_workers"], base=self.cfg["eval_worker_base"],
                                       seed=random.randrange(1 << 30), infer=qs_infer)), encoding="utf8")
        code = ("import json,sys; from soku_ai.evaluation import evaluate_jobs; a=json.load(open(sys.argv[1]));"
                "rows=evaluate_jobs(a['ckpt'],[tuple(j) for j in a['jobs']],worker_ids=list(range(a['base'],"
                "a['base']+a['workers'])),difficulty=a['difficulty'],seed=a['seed'],script_com=a['script_com'],"
                "v13_infer=a['infer']);"
                "json.dump(rows,open(sys.argv[2],'w'))")
        with open(self.out / "eval.log", "a", encoding="utf8") as f:
            rc = subprocess.call([sys.executable, "-c", code, str(tmp), str(res)], stdout=f, stderr=subprocess.STDOUT,
                                 **self._popen_kw())
        if rc:
            raise RuntimeError(f"evaluation failed (exit {rc}), see {self.out / 'eval.log'}")
        return json.loads(res.read_text(encoding="utf8"))

    def _enc(self, path):
        """A checkpoint path -> 'league:<rel>' when it lies in the store (any evaluator can fetch it), else None."""
        try:
            rel = Path(path).resolve().relative_to(Path(self.store_root).resolve())
        except ValueError:
            return None
        # Snapshots arrive via the bucket. Frozen copies originate here, though,
        # and may be drawn by an LX before the next host mirror pass.
        if rel.parts[:1] == ("frozen",) and rel not in self._ready_frozen:
            if time.monotonic() < self._retry_frozen.get(rel, 0):
                return None
            try:
                self.publish_file(rel.as_posix())  # size check, synchronous upload if missing
            except (OSError, RuntimeError) as exc:
                # Do not dispatch a known unready model to remote evaluators. When
                # available, the coordinator itself can still play these jobs.
                if self._local is None or not Path(path).is_file():
                    raise
                print(json.dumps(dict(event="frozen_local_only", path=str(rel), error=type(exc).__name__)), flush=True)
                self._retry_frozen[rel] = time.monotonic() + 60
                return None
            self._ready_frozen.add(rel)
        return "league:" + rel.as_posix()

    def _dec(self, s):
        return str(Path(self.store_root) / s[len("league:"):]) if isinstance(s, str) and s.startswith("league:") else s

    # -- shared evaluation queue, version 2
    def queue_client(self):
        """(settings, evalq.Queue, GCS) of the current control/evalq.json; the coordinator's resident evaluator is
        started on first use (eval_workers game workers from eval_worker_base on) and kept for the process."""
        import socket
        sys.path.insert(0, str(ROOT / "python"))
        from soku_ai import evalq
        qs = self.evalq_settings() or {}
        remote = qs.get("remote", DEFAULT_REMOTE.rstrip("/") + "/" + evalq.PREFIX_V2).rstrip("/")
        if remote.endswith("/evalq"):
            # the first queue version's prefix (control/evalq.json written for it): its evaluators ignore per-job
            # script_com and would play a mixed L2 chunk's script games against the built-in COM - never share it
            remote += "2"
        if self._q is None or self._q[0] != remote:
            bucket, prefix = evalq.split_remote(remote)
            g = evalq.GCS(bucket)
            self._q = (remote, evalq.Queue(g, prefix, f"coord@{socket.gethostname()}", int(qs.get("lease_s", 300))), g)
        if self._local is None and qs.get("local", True) and int(self.cfg.get("eval_workers", 0)) > 0:
            from soku_ai.eval_service import ChunkRunner, GameService
            base, n = int(self.cfg["eval_worker_base"]), int(self.cfg["eval_workers"])
            root = str(Path(self.cfg["data_root"]))
            os.environ.setdefault("SOKU_AI_ROOT", root)
            self._svc_kw = dict(threads=int(qs.get("threads", 2)), infer=qs.get("infer", "hub"),
                                bf16=bool(qs.get("bf16", False)), root=root, cwd=root,
                                below=bool(self.cfg.get("below_normal")))
            svc = GameService(range(base, base + n), **self._svc_kw)
            log = self.out / "eval.log"

            def say(**kw):
                with open(log, "a", encoding="utf8") as f:
                    f.write(json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), **kw)) + "\n")
            self._local = ChunkRunner(self._q[1], svc, self._dec, accept_local_only=True, say=say,
                                      stats_file=self.out / "eval_stats.jsonl", infer=qs.get("infer", "hub"))
        return qs, self._q[1], self._q[2]

    def purge_queue(self):
        """Drop every batch of the queue (version 2): stale chunks of a coordinator that was killed mid-pass. The
        coordinator is the queue's only publisher."""
        if not self.is_async():
            return 0
        _, q, g = self.queue_client()
        names = [n for kind in ("jobs", "leases", "results") for n in g.list(f"{q.p}/{kind}/")]
        for n in names:
            g.delete(n)
        return len(names)

    def publish_file(self, rel):
        """Upload a store file (legacy yardsticks) to the league bucket so remote evaluators can fetch it."""
        if not self.is_async():
            return False
        sys.path.insert(0, str(ROOT / "python"))
        from soku_ai import evalq
        qs, _, g = self.queue_client()
        bucket, prefix = evalq.split_remote(qs.get("league", DEFAULT_REMOTE))
        g = g if getattr(g, "bucket", bucket) == bucket else evalq.GCS(bucket)
        return g.upload(f"{prefix}/{rel}", Path(self.store_root) / rel)

    # batch registry (non-destructive restarts, 2026-12-12): {request key: dict(batch, seed0, t, item)}, the
    # coordinator's state["batches"]; a restarted coordinator that asks for the same games again ADOPTS the batch
    # (finished chunks kept, unfinished ones still queued) instead of publishing a new one
    registry = None
    on_registry_change = None
    poll_every = 5.0

    @staticmethod
    def request_key(ckpt, jobs, script_com, difficulty, prio, seq, chunk):
        import hashlib
        test = None
        if seq:
            t = seq[1]
            test = [t.name, t.max_n, sorted(t.acc.items()), sorted(t.rej.items())]
        blob = json.dumps([str(ckpt), [list(j) for j in jobs], bool(script_com), int(difficulty), int(prio), test,
                           int(chunk)], sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:20]

    def _registry_changed(self):
        if self.on_registry_change is not None:
            self.on_registry_change()

    def submit(self, ckpt, jobs, *, script_com=False, difficulty=3, prio=0, seq=None, item=None):
        """Publish jobs as one Batch (see Batch); seq = (group key of a job, soku_ai.seqtest.SeqTest). A batch of the
        same request recorded in the registry (a coordinator restarted mid-pass) is adopted."""
        qs, q, _ = self.queue_client()
        # A change of chunk size is never applied to an existing batch: result
        # filenames, seeds and group boundaries all depend on its original size.
        size = int(qs.get("chunk", 8))
        registry = self.registry or {}
        key = self.request_key(ckpt, jobs, script_com, difficulty, prio, seq, size)
        rec = registry.get(key)
        if not rec and item:
            for old_size in {int(r.get("chunk", 8)) for r in registry.values() if r.get("item") == item} - {size}:
                old_key = self.request_key(ckpt, jobs, script_com, difficulty, prio, seq, old_size)
                if old_key in registry:
                    key, rec, size = old_key, registry[old_key], old_size
                    break
        if rec:
            qs = dict(qs, chunk=size, seed_chunk=rec.get("seed_chunk", size))
        b = Batch(self, q, qs, ckpt, jobs, script_com=script_com, difficulty=difficulty, prio=prio, seq=seq,
                  adopt=rec)
        b.key = key
        if self.registry is not None:
            if rec is None:
                self.registry[key] = dict(batch=b.batch, seed0=b.seed0, t=time.time(), item=item,
                                          chunk=size, seed_chunk=qs.get("seed_chunk", size))
            self.used_keys.add(key)
            self._registry_changed()
        return b

    def drop_item(self, item):
        """An item finished: drop every batch it submitted (kept until now so a restart mid-item adopts them)."""
        if self.registry is None or not self.is_async():
            return
        _, q, _ = self.queue_client()
        for k in [k for k, r in self.registry.items() if r.get("item") == item]:
            try:
                q.drop(self.registry[k]["batch"])
            except Exception:                              # noqa: BLE001 - gc_queue catches leftovers
                pass
            self.registry.pop(k, None)
        self._registry_changed()

    def forget(self, key):
        if self.registry is not None and self.registry.pop(key, None) is not None:
            self._registry_changed()

    def gc_queue(self, keep_keys=()):
        """Drop every queued batch that no kept registry entry names (orphans of a killed pass, requests nobody
        asked for again) and the registry entries not kept. -> objects deleted."""
        if not self.is_async():
            return 0
        _, q, g = self.queue_client()
        reg = self.registry if self.registry is not None else {}
        for k in [k for k in reg if k not in set(keep_keys)]:
            reg.pop(k)
        live = {r["batch"] for r in reg.values()}
        n = 0
        for kind in ("jobs", "leases", "results"):
            for name in g.list(f"{q.p}/{kind}/"):
                if name[len(f"{q.p}/{kind}/"):].split("/", 1)[0] not in live:
                    g.delete(name)
                    n += 1
        self._registry_changed()
        return n

    def tick(self, batches):
        """Local games, then every batch: publish what its windows allow, read new results, close decided groups."""
        for b in batches:
            b.poll(self.poll_every)
            b.pump()
        if self._local is not None:
            self._local.tick()
            svc = self._local.svc
            if svc.alive() < len(svc.procs):             # a worker process died: its chunks go back, new processes
                self._local.release()
                svc.close()
                from soku_ai.eval_service import GameService
                self._local.svc = GameService(svc.wids, **self._svc_kw)

    def diag(self, ckpt):
        """tools/diag_v13.py on the fixed validation blocks -> its final JSON (None without --diag-blocks)."""
        if not self.cfg.get("diag_blocks"):
            return None
        cmd = [sys.executable, str(ROOT / "tools/diag_v13.py"), "--ckpt", str(ckpt), "--blocks", self.cfg["diag_blocks"],
               "--clips", str(self.cfg["diag_clips"]), "--threads", str(self.cfg["diag_threads"])]
        p = subprocess.run(cmd, capture_output=True, text=True, **self._popen_kw())
        with open(self.out / "diag.log", "a", encoding="utf8") as f:
            f.write(p.stdout[-20000:] + p.stderr[-20000:])
        if p.returncode:
            return {"error": f"diag_v13 exit {p.returncode}"}
        return last_json(p.stdout)


class Batch:
    """One evaluation request on the shared queue (version 2). Jobs are split into groups (one group, or one per
    sequential-test key, e.g. per character in a head-to-head), each group into chunks of `chunk` games in job order;
    chunk numbers interleave the groups, so evaluators (which claim in name order) play every group's first games
    first. Each sequential group publishes up to its next possible decision and at most `window` games ahead
    of the contiguous prefix (rounded up to whole chunks). Out-of-order results never open more slots.
    Non-sequential requests are unlimited. Chunk boundaries and seeds are independent of the publish policy.
    result(): rows by index, or with seq {key: dict(rows=the games the test used, decision, n)}."""

    def __init__(self, runner, queue, qs, ckpt, jobs, *, script_com, difficulty, prio, seq, adopt=None):
        sys.path.insert(0, str(ROOT / "python"))
        from soku_ai import evalq
        self.r, self.q = runner, queue
        self.jobs = [list(j) for j in jobs]
        self.seq = seq
        self.key = None
        self.batch = adopt["batch"] if adopt else evalq.new_batch_id(prio)
        size = max(1, int(qs.get("chunk", 8)))
        keys, groups = [], {}
        for pos, j in enumerate(self.jobs):
            k = seq[0](j) if seq else 0
            if k not in groups:
                keys.append(k)
                groups[k] = []
            groups[k].append(pos)
        self.keys = keys
        per = {k: [groups[k][i:i + size] for i in range(0, len(groups[k]), size)] for k in keys}
        # Splitting old chunks (e.g. 8 -> 4) must not change a game's RNG stream. The
        # original round-robin parent ids are exactly the order of their first children,
        # including a partial last round or different numbers of jobs per character.
        seed_chunk = qs.get("seed_chunk")
        split = (seed_chunk // size if type(seed_chunk) is int and seed_chunk > 0 and seed_chunk % size == 0 else 1)
        parents, seed_offsets = {}, []
        self.chunks = []                                    # (key, job positions)
        for r in range(max(len(v) for v in per.values())):
            for k in keys:
                if r < len(per[k]):
                    self.chunks.append((k, per[k][r]))
                    seed_offsets.append(parents.setdefault((r // split, k), len(parents)))
        self.window = max(1, int(qs.get("window", 16))) if seq else None
        enc_ck = runner._enc(ckpt)
        seed0 = self.seed0 = int(adopt["seed0"]) if adopt else random.randrange(1 << 30)
        self.payload = {}
        for ci, (k, pos) in enumerate(self.chunks):
            part = [self.jobs[p] for p in pos]
            enc_jobs = [list(j[:3]) + [runner._enc(j[3]) if j[3] else None] + list(j[4:]) for j in part]
            local_only = enc_ck is None or any(j[3] and e[3] is None for j, e in zip(part, enc_jobs))
            self.payload[ci] = dict(ckpt=enc_ck if not local_only else str(ckpt),
                                    jobs=enc_jobs if not local_only else [list(j) for j in part],
                                    script_com=script_com, difficulty=difficulty, seed=seed0 + seed_offsets[ci],
                                    local_only=local_only, infer=qs.get("infer", "hub"), v=2)
        self.published, self.results, self.closed, self.decisions = set(), {}, set(), {}
        self.withdrawn = set()
        self.t0, self.last_poll = time.time(), 0.0
        self.adopted = bool(adopt)
        if adopt:
            # what the queue still has: published chunks (job files) and finished ones (results); groups decided on
            # those results close again in the first poll, before anything is published
            pre = f"{self.q.p}/jobs/{self.batch}/"
            have = {int(Path(n).stem) for n in self.q.g.list(pre)}
            self.poll(every=0.0)
            self.published = have | set(self.results)
            self.adopted_results = len(self.results)
            for k in list(self.closed):
                self.close(k)                               # withdraw what a decided group still has queued
        self.pump()

    def _group_chunks(self, k):
        return [ci for ci, (kk, _) in enumerate(self.chunks) if kk == k]

    def _publish_limit(self, k):
        """Exclusive game index within a group. Only schedule games known to be needed.

        At look n the final win count is in [wins, wins + n - prefix]. If neither boundary
        is reachable, schedule through that look now instead of waiting for another queue turn.
        The normal eps005 opening is 8 games, not 16. Only decide() may actually stop the test.
        """
        rows = self.group_rows(k)
        prefix = len(rows)
        limit = prefix + self.window
        wins = sum(r["score"][0] == 2 for r in rows)
        test = self.seq[1]
        for n in test.looks:
            if n <= prefix:
                continue
            if n >= limit or n == test.max_n or wins <= test.rej[n] or wins + n - prefix >= test.acc[n]:
                return min(n, limit)
        return limit

    def pump(self):
        for k in self.keys:
            if k in self.closed:
                continue
            limit = self._publish_limit(k) if self.seq else None
            pos = 0
            for ci in self._group_chunks(k):
                # The chunk containing the look must always be playable, even for window < chunk.
                if limit is not None and pos >= limit:
                    break
                if ci not in self.published:
                    self.q.publish_chunk(self.batch, ci, self.payload[ci])
                    self.published.add(ci)
                pos += len(self.chunks[ci][1])

    def poll(self, every=5.0):
        if time.time() - self.last_poll < every:
            return
        self.last_poll = time.time()
        for ci, res in self.q.results(self.batch, skip=set(self.results) | self.withdrawn).items():
            if res.get("error"):
                raise RuntimeError(f"evaluation chunk {self.batch}/{ci} failed: {res['error']}")
            self.results[ci] = [dict(x, target=self.r._dec(x.get("target"))) for x in res["rows"]]
        if self.seq:
            for k in self.keys:
                if k in self.closed:
                    continue
                rows = self.group_rows(k)
                d, n = self.seq[1].decide([1 if r["score"][0] == 2 else 0 for r in rows])
                if d is not None:
                    self.decisions[k] = dict(rows=rows[:n], decision=d, n=n)
                    self.close(k)

    def group_rows(self, k):
        """Rows of group k's contiguous finished chunks from its first one, in job order."""
        rows = []
        for ci in self._group_chunks(k):
            if ci not in self.results:
                break
            got = sorted(self.results[ci], key=lambda r: r["index"])
            rows += got
        return rows

    def close(self, k):
        self.closed.add(k)
        for ci in self._group_chunks(k):
            if ci in self.published and ci not in self.results:
                self.q.withdraw(self.batch, ci)
                self.withdrawn.add(ci)

    def ready(self):
        if self.seq:
            return all(k in self.closed for k in self.keys)
        return len(self.results) == len(self.chunks)

    def result(self):
        if self.seq:
            return {k: self.decisions[k] for k in self.keys}
        return sorted((r for ci in sorted(self.results) for r in self.results[ci]), key=lambda r: r["index"])

    def drop(self):
        try:
            self.q.drop(self.batch)
        except Exception:                                  # noqa: BLE001 - leftovers only cost a listing
            pass
        if self.key is not None:
            self.r.forget(self.key)


def last_json(text):
    dec, i, last = json.JSONDecoder(), 0, None
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            break
        try:
            last, i = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            nl = text.find("\n", i)
            i = len(text) if nl < 0 else nl + 1
    return last


# ------------------------------------------------------------------------------------------------------ metrics
def wr(rows):
    n = len(rows)
    return (sum(r["score"][0] == 2 for r in rows) / n) if n else None


def hp_diff(rows):
    vals = [r.get("avg_hp_diff") for r in rows if r.get("avg_hp_diff") is not None]
    return sum(vals) / len(vals) if vals else None


def l3_metrics(diag):
    if not diag or "new" not in diag:
        return None
    new = diag["new"]
    get = lambda *ks: _dig(new, ks)
    return dict(val_dir_nll=get("reliance", "K0", "normal", "dir_nll"),
                k2_dir_nll=get("reliance", "K2", "normal", "dir_nll"),
                typhoon_blanked_rel=get("accept", "typhoon_blanked_rel"),
                bullet_onset_dP_gg=get("accept", "bullet_onset", "true_threat", "normal", "dP_gg"),
                bullet_onset_flip=get("accept", "bullet_onset", "true_threat", "normal", "dir_flip"),
                anticipatory_dP_back=get("accept", "anticipatory", "true_threat", "normal", "dP_back"),
                crush_follow_model=get("onset", "crush_follow_model"))


def _dig(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def rounds_of(rows):
    """Rounds played in these BO3 rows (the score of each game)."""
    return sum(int(r["score"][0]) + int(r["score"][1]) for r in rows if r.get("score"))


# ratios recomputed from summed counts (telemetry.Metrics.report / _combine_suite_reports definitions)
_L4_RATIOS = {
    "block_vs_hit_ratio": ("self_guard_eps", "defensive_interactions", 5),     # None below 5 interactions
    "self_crushes_per_round": ("self_true_crushes", "rounds_played", 1),
}


def l4_combine(rows):
    """One telemetry report over several BO3 rows (any chunking / ordering): counts summed over all rows, the
    ratios above recomputed from the summed counts, per-frame rates (guard_rate, passive_rate, entropy, top3, ...)
    frame-weighted over the rows that have them. A key missing or None in some rows uses the others; never the first
    row's key set only (2026-12-12: main_utsuho b15 lost block_vs_hit_ratio because its first game had < 5
    defensive interactions)."""
    keys = []
    for r in rows:
        for k, v in r.items():
            if k not in keys and (v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))):
                keys.append(k)
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    comb = {}
    for k in keys:
        vals = [(r[k], r.get("frames")) for r in rows if num(r.get(k))]
        if not vals:
            continue
        if all(isinstance(v, int) for v, _ in vals):
            comb[k] = sum(v for v, _ in vals)                 # counts add up
        else:
            w = [max(1, int(f)) if num(f) else 1 for _, f in vals]
            comb[k] = sum(v * x for (v, _), x in zip(vals, w)) / sum(w)
    for k, (n, d, lo) in _L4_RATIOS.items():
        if n in comb and d in comb:                   # whenever the counts are there
            den = comb[d]
            comb[k] = (comb.get(n, 0) / den) if den >= lo else None
    return comb


def l4_findings(rows, log=None):
    """Hard behaviour floor over this round's evaluation games (soku_ai.telemetry.collapse_findings) on l4_combine.
    A finding about a metric the rows do not carry (missing / None) is never a collapse: it is logged as unknown."""
    try:
        sys.path.insert(0, str(ROOT / "python"))
        from soku_ai.telemetry import collapse_findings
    except Exception as exc:                                      # noqa: BLE001
        return [("ERROR", f"telemetry import: {exc}")]
    if not rows:
        return []
    comb = l4_combine(rows)
    try:
        found = [list(f) for f in collapse_findings(comb, role="main")]
    except Exception as exc:                                      # noqa: BLE001
        return [("ERROR", f"collapse_findings: {exc}")]
    out, unknown = [], []
    for f in found:
        metric = str(f[1]).split("=", 1)[0].strip()
        if " " not in metric and comb.get(metric) is None:
            unknown.append(f)                                     # no data, no verdict
        else:
            out.append(f)
    if unknown:
        (log or (lambda s: print(s, flush=True)))(json.dumps(dict(event="l4_unknown_metric", findings=unknown,
                                                                  games=len(rows))))
    return out


# ------------------------------------------------------------------------------------------- population league
GROUPS = {
    # main-exploiter character groups (docs/v13_league_population.md: pro-corpus play-style stats); style only through
    # the existing knobs (KL strength, entropy, opponents); rewards: minimal_v1 everywhere except mx_hybrid (one t125
    # kept for observation; user decision 2026-12-12 - style emerges from characters and opponents, not taken weight)
    "pressure": dict(chars=[5, 6, 10, 11, 17], reward_profile="minimal_v1", kl_coef=.025, kl_final=.015, entropy=.0005),
    "zoning": dict(chars=[3, 4, 15, 18, 19], reward_profile="minimal_v1", kl_coef=.025, kl_final=.015, entropy=.0005),
    "hybrid": dict(chars=[0, 1, 2, 8, 13], reward_profile="minimal_t125", kl_coef=.025, kl_final=.015, entropy=.001),
    "special": dict(chars=[7, 9, 12, 14, 16], reward_profile="minimal_v1", kl_coef=.02, kl_final=.01, entropy=.001),
}
SPECIALIST = {"main_utsuho": 18, "main_youmu": 5}
UNIVERSAL_CHARS = [c for c in ALL_CHARS if c not in (5, 18)]


def default_learners():
    L = [dict(name="main_utsuho", role="main", chars=[18]),
         dict(name="main_youmu", role="main", chars=[5]),
         dict(name="main_universal", role="main", chars=list(UNIVERSAL_CHARS))]
    for g, spec in GROUPS.items():
        L.append(dict(name=f"mx_{g}", role="main_exploiter", chars=list(spec["chars"]),
                      reward_profile=spec["reward_profile"], kl_coef=spec["kl_coef"], kl_final=spec["kl_final"],
                      entropy=spec["entropy"]))
    L.append(dict(name="lx_1", role="league_exploiter", chars=list(ALL_CHARS), reward_profile="minimal_v1",
                  kl_coef=.03, kl_final=.015, entropy=.0005))
    L.append(dict(name="lx_2", role="league_exploiter", chars=list(ALL_CHARS), reward_profile="minimal_v1",
                  kl_coef=.03, kl_final=.015, entropy=.001))
    return L


PLACEMENTS = {
    # VM -> learners (the coordinator runs on vm1 next to its learner and owns the evaluation workers)
    6: {"vm1": ["main_utsuho"], "vm2": ["main_youmu"], "vm3": ["main_universal"],
        "vm4": ["mx_pressure", "mx_zoning"], "vm5": ["mx_hybrid", "mx_special"], "vm6": ["lx_1", "lx_2"]},
    5: {"vm1": ["main_utsuho"], "vm2": ["main_youmu"], "vm3": ["main_universal", "lx_1"],
        "vm4": ["mx_pressure", "mx_zoning"], "vm5": ["mx_hybrid", "mx_special", "lx_2"]},
    4: {"vm1": ["main_utsuho", "lx_1"], "vm2": ["main_youmu", "lx_2"], "vm3": ["main_universal", "mx_special"],
        "vm4": ["mx_pressure", "mx_zoning", "mx_hybrid"]},
    1: {"vm1": [l["name"] for l in default_learners()]},
}


class Store:
    """The league's shared files: a local directory, mirrored to a bucket (`remote`, e.g. gs://b/league) when given.
    Every file has one writer: pool.json / targets.json / control/* / eval/* / best/* / frozen/* the coordinator,
    published/<name>.json and snapshots/<name>/* that learner."""

    def __init__(self, root, remote=None, tool=("gcloud", "storage")):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.remote = remote.rstrip("/") if remote else None
        self.tool = list(tool)

    def path(self, rel):
        return self.root / rel

    def _run(self, args):
        if self.remote is None:
            return 0
        return subprocess.call(self.tool + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def pull(self, rel, tree=False):
        """Bring `rel` (a file, or a directory with tree=True) from the bucket; missing remote files are fine."""
        if self.remote is None:
            return
        dst = self.path(rel)
        if tree:
            dst.mkdir(parents=True, exist_ok=True)
            self._run(["rsync", "-r", f"{self.remote}/{rel}", str(dst)])
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            self._run(["cp", f"{self.remote}/{rel}", str(dst)])

    def push(self, rel):
        if self.remote is None:
            return
        self._run(["cp", str(self.path(rel)), f"{self.remote}/{rel}"])

    def read_json(self, rel, default=None):
        p = self.path(rel)
        try:
            return json.loads(p.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return default

    def write_json(self, rel, obj, push=True):
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1), encoding="utf8")
        tmp.replace(p)
        if push:
            self.push(rel)

    def put_file(self, src, rel):
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(p)
        self.push(rel)


def write_slim(src, dst):
    """A weights-only copy of a train_ppo checkpoint for the shared pool: config + model_state_dict + a small
    `training` dict (settings, global_steps, updates). `training` stays present so every reader treats it as a PPO
    policy (InferenceSpec / opponent_temperature: T = 1.0); optimizer, PFSP books and RNG states are left out."""
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False)
    tr = ck.get("training") or {}
    slim = dict(config=ck["config"], model_state_dict=ck["model_state_dict"],
                training=dict(settings=tr.get("settings", {}), global_steps=tr.get("global_steps", 0),
                              updates=tr.get("updates", 0), slim=True))
    tmp = Path(str(dst) + ".tmp")
    torch.save(slim, tmp)
    tmp.replace(dst)
    return dst


def learner_spec(cfg, name):
    for l in cfg["learners"]:
        if l["name"] == name:
            return l
    raise KeyError(name)


def entry_chars(e):
    """The characters a pool entry plays as an opponent (None = any)."""
    if e.get("fixed_char") is not None:
        return [e["fixed_char"]]
    return e.get("chars")


def main_generation(e):
    """The Main generation a pool entry belongs to: a Main snapshot (<owner>/g<N>r<R>_b<B>) or a frozen copy of one
    (owner gen<N>_main_*); None for everything else (anchor, exploiters)."""
    if e.get("kind") == "main":
        m = re.match(r"^g(\d+)r\d+_b\d+$", Path(e["path"]).stem)
        return int(m.group(1)) if m else None
    m = re.match(r"^gen(\d+)_main_", e.get("owner") or "")
    return int(m.group(1)) if m else None


def drop_old_main_generations(entries):
    """Leave out the Mains of generations older than the newest Main generation in `entries`."""
    gens = [g for g in map(main_generation, entries) if g is not None]
    if not gens:
        return list(entries)
    newest = max(gens)
    return [e for e in entries if main_generation(e) is None or main_generation(e) >= newest]


def mx_history(targets, pool, prior=(), exclude=()):
    """MX-only sidecar: current-generation specialist rungs, not extra active pool entries.

    Pin the first two approved rungs per lineage even when the active pool rolls over.
    Do not scan the snapshots directory: unevaluated and Gen0 weights are not rungs.
    """
    valid = re.compile(r"^snapshots/(main_utsuho|main_youmu)/g(\d+)r(\d+)_b(\d+)\.pt$").fullmatch
    history = []
    for target in targets:
        cur = valid(target)
        if not cur or int(cur[2]) == 0:
            continue
        owner = cur[1]
        entries = [e["path"] for e in (pool or {}).get("entries", [])
                   if e["kind"] == "main" and e.get("owner") == owner]
        def eligible(path):
            other = valid(path)
            return (other and other[1] == owner and other[2] == cur[2] and path not in exclude and
                    tuple(map(int, other.groups()[2:])) < tuple(map(int, cur.groups()[2:])))
        pinned = [p for p in prior if eligible(p)]
        if pool is not None:  # publisher: pin two, then include current active peers
            pinned = pinned[:2]
        history.extend(dict.fromkeys(pinned + [p for p in entries if eligible(p)]))
    return history


def alpha_enabled(cfg, role):
    return cfg.get("alpha_curriculum", False) is True and role in ("main_exploiter", "league_exploiter")


class Learner:
    """One persistent learner of the population: runs train_ppo block after block (resuming its own latest.pt after a
    preemption), publishes each block's checkpoint, and follows the coordinator's pool / targets / control files."""

    def __init__(self, store, name, work, runner=None, log=print):
        self.store, self.name, self.log = store, name, log
        store.pull("config.json")
        self.cfg = store.read_json("config.json")
        if self.cfg is None:
            raise FileNotFoundError(f"{store.path('config.json')}: run `init` first")
        self.spec = learner_spec(self.cfg, name)
        self.host = next((h for h, ls in self.cfg["placement"].items() if name in ls), None)
        self.work = Path(work) / name
        self.work.mkdir(parents=True, exist_ok=True)
        self.state_path = self.work / "state.json"
        try:
            self.s = json.loads(self.state_path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            self.s = dict(generation=0, restarts=0, block=0, lr_scale=1.0, kl_scale=1.0, collapses=0, errors=0,
                          status="new", milestones=[])
        self.runner = runner or Runner(dict(self.cfg, eval_workers=1, eval_worker_base=0), self.work)

    # -- persistence
    def save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s, indent=1), encoding="utf8")
        tmp.replace(self.state_path)

    def train_stats(self, n=20):
        """Round win rate (pooled) and mean HP difference over the run's last n updates: the coordinator checks an
        exploiter whose training games already beat its targets first."""
        rows = []
        try:
            with open(self.out / "metrics.jsonl", encoding="utf8") as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
        except OSError:
            return None
        # Training priority only: never turn wins vs weak history into "hot MX".
        # The actual freeze test still plays fresh games vs current targets only.
        extra = {}
        if alpha_enabled(self.cfg, self.spec["role"]) and self.spec["role"] == "main_exploiter":
            block_rows = [r for r in rows if "global_steps" in r][-self.cfg["block_updates"]:]
            pairs = [score["latest"] for r in block_rows for score in r.get("mx_bo3", {}).values()]
            total = sum(p[1] for p in pairs)
            wins = sum(p[0] for p in pairs)
            extra = dict(latest_bo3_wins=wins, latest_bo3_games=total, latest_wr=wins/total if total else None)
        rows = [r for r in rows[-n:] if r.get("rounds_played")]
        if not rows:
            return extra or None
        rounds = sum(int(r["rounds_played"]) for r in rows)
        won = sum(float(r.get("round_win_rate") or 0.0) * int(r["rounds_played"]) for r in rows)
        hp = [float(r["avg_hp_diff"]) for r in rows if r.get("avg_hp_diff") is not None]
        return dict(round_wr=won / rounds, hp_diff=sum(hp) / len(hp) if hp else None,
                    rounds=rounds, updates=len(rows), **extra)

    def read_probe(self):
        """The collapse monitor of the block just run (train_ppo probe_block -> <run>/probe.json): a short summary for
        the milestone, and the learner-level `probe_alarm` (published) = its alarms ([] when clean)."""
        try:
            pr = json.loads((self.out / "probe.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            return None
        self.s["probe_alarm"] = pr.get("alarms", [])
        return dict(update=pr.get("update"), alarms=pr.get("alarms", []), policy=(pr.get("policy") or {}).get("all"),
                    anchor=(pr.get("anchor") or {}).get("all"))

    def publish(self):
        self.store.write_json(f"published/{self.name}.json", dict(self.s, name=self.name, role=self.spec["role"],
                                                                  chars=self.spec["chars"], t=time.time()))

    @property
    def out(self):
        return self.work / f"g{self.s['generation']}r{self.s['restarts']}"

    # -- train_ppo arguments
    def slot(self):
        """(workers, worker_base, train_threads) of this learner on its VM (learners of one VM split it)."""
        c = self.cfg
        hs = (c.get("host_slots") or {}).get(self.host)      # VM-local patch: smaller hosts (c3-highcpu-44)
        if hs and len(c["placement"].get(self.host, [])) == 1:
            return int(hs["workers"]), int(hs.get("base", 0)), int(hs["threads"])
        mates = self.cfg["placement"].get(self.host, [self.name])
        k, n = mates.index(self.name), len(mates)
        coord = self.host == c.get("coordinator_host")
        workers = max(1, (c["workers_per_vm"] - (c["eval_workers"] if coord else 0)) // n)
        threads = max(1, c["train_threads"] // n) if n > 1 else c["train_threads"]
        return workers, k * workers * 2, threads

    def args(self, pool, targets, updates, history=()):
        c, sp, s = self.cfg, self.spec, self.s
        workers, base, threads = self.slot()
        latest = self.out / "latest.pt"
        anchor = str(self.store.path(c["anchor_rel"]))
        a = ["--out-dir", self.out, "--updates", updates]
        role = sp["role"]
        alpha = alpha_enabled(c, role)
        if latest.exists():
            a += ["--init-from", latest]
            if alpha:
                a += ["--kl-anchor", anchor]
        else:
            if alpha:
                a += ["--fresh"]
            a += ["--init-from", anchor, "--kl-anchor", anchor, "--snapshot-every", 10 ** 6, "--eval-every", 0,
                  "--opponents", ",".join(map(str, ALL_CHARS))]
            if len(sp["chars"]) == 1:
                a += ["--p1-char", sp["chars"][0]]
            else:
                a += ["--p1-chars", ",".join(map(str, sp["chars"]))]
            a += ["--schedule", "exploiter" if role == "main_exploiter" else "league"]
        # Always pass --no-exploiter-bonus for main_exploiter (Block 1 AND Block 2+ resume):
        # train_ppo defaults --exploiter-bonus=True and does not persist it in DEFAULTS, so omitting
        # it on resume silently added +0.12*dealt/10000 (+21.8% damage weight) without critic warmup.
        if role == "main_exploiter":
            a += ["--no-exploiter-bonus"]
        # role-aware collapse rules (telemetry.turtle_rule; user decision 2026-12-12): a main exploiter stops only for
        # real idling (passive > 0.50), KL explosion, spam or hold collapse - a guard-heavy one that wins is frozen
        # into the pool instead; Mains and league exploiters: guard rate > 0.30, passive > 0.45, pooled crushes
        a += ["--collapse-role", role]
        if alpha:
            a += ["--alpha-exploiter"]
        if role == "main_exploiter":
            a += ["--target", *[str(self.store.path(t)) for t in targets]]
            if alpha:
                a += ["--bc-anchor-frac", 0.0]
                if history:
                    a += ["--mx-history", *[str(self.store.path(t)) for t in history]]
        else:
            hard_frac = 0.0 if alpha else c["pfsp_hard_frac"]  # LX scheme B, unchanged Main
            a += ["--bc-anchor-frac", c["bc_anchor_frac"] if role == "main" else c["lx_anchor_frac"],
                  "--pfsp-hard-frac", hard_frac]
            if pool:
                a += ["--opponent-pool", *[str(self.store.path(e["path"])) for e in pool]]
            if role == "main" and len(sp["chars"]) == 1:
                a += ["--mirror-keep", c["mirror_keep"]]
        kl0 = sp.get("kl_coef", c["kl_coef"]) * s["kl_scale"]
        kl1 = sp.get("kl_final", c["kl_final"]) * s["kl_scale"]
        if alpha:
            kl0, kl1 = ((.03, .015) if role == "league_exploiter" else
                        (.02, .01) if self.name == "mx_special" else (.025, .015))
        a += ["--com-fraction", 0, "--auto-stop", "--auto-stop-mode", "collapse_only",
              "--reward-profile", sp.get("reward_profile", c["reward_profile"]),
              *(["--gamma", sp.get("gamma", c["gamma"])] if c.get("gamma") else []),
              "--workers", workers, "--worker-base", base, "--rollout-steps", c["rollout_steps"],
              "--lr", c["lr"] * s["lr_scale"], "--kl-coef", kl0, "--kl-final", kl1,
              "--entropy-coef", sp.get("entropy", c["entropy"]), "--batch-chunks", c["batch_chunks"],
              "--train-threads", threads, "--actor-nice", c["actor_nice"]]
        return [str(x) for x in a] + list(c["train_args"])

    def pool_for_me(self, pool):
        """Mains / league exploiters: every pool entry whose file is here already (the bucket sync may lag), the
        anchor excluded (it is train_ppo's KL anchor and pool entry anyway). A league exploiter's first
        `lx_warmup_blocks` blocks of a run (config, 0 = off) leave out the Mains of older generations (their snapshots
        and their gen<N>_ frozen copies): a fresh exploiter starts against the newest Mains, not every Main ever.
        train_ppo's PFSP table only grows, so the left-out entries join from the first block after the warm-up."""
        entries = [e for e in pool.get("entries", []) if e["kind"] != "anchor" and self.store.path(e["path"]).is_file()]
        if self.spec["role"] == "league_exploiter" and self.s["block"] < int(self.cfg.get("lx_warmup_blocks", 0)):
            entries = drop_old_main_generations(entries)
        return entries

    def _carry_successor(self, gen):
        """Acknowledge a delayed freeze without overwriting the successor.

        Publish the copy by one directory rename, then commit state. A crash
        between these operations can only reuse a matching completed copy.
        Old directories (including content-addressed PFSP references) stay put.
        """
        import tempfile
        src, dst = self.out, self.work / f"g{gen}r0"
        tag = dict(source=src.name, block=self.s["block"], generation=gen)
        marker = ".carried.json"
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() or not (dst / marker).is_file() or json.loads((dst / marker).read_bytes()) != tag:
                raise RuntimeError(f"unrelated successor directory: {dst}")
        else:
            with tempfile.TemporaryDirectory(prefix=".mx-carry-", dir=self.work) as tmp:
                stage = Path(tmp) / "run"
                stage.mkdir()
                for name in ("latest.pt", "metrics.jsonl", "overrides.json", "best.pt",
                             "probe.json", "probe_anchor.json"):
                    path = src / name
                    if path.is_symlink():
                        raise RuntimeError(f"unexpected symlink: {path}")
                    if path.is_file():
                        shutil.copy2(path, stage / name)
                if self.s["block"] and not (stage / "latest.pt").is_file():
                    raise RuntimeError("cannot carry a nonempty run without its checkpoint")
                (stage / marker).write_text(json.dumps(tag), encoding="utf8")
                stage.rename(dst)
        self.s.update(generation=gen, restarts=0, carried_from=tag)
        self.save()
        self.publish()
        self.log(json.dumps(dict(event="carried_successor", learner=self.name, **tag)))

    # -- one block
    def step(self):
        st = self.store
        for rel in ("pool.json", "targets.json", f"control/{self.name}.json"):
            st.pull(rel)
        st.pull("frozen", tree=True)
        st.pull("snapshots", tree=True)
        ctl = st.read_json(f"control/{self.name}.json", {}) or {}
        handoff = ctl.get("stop") == {"reload": "alpha-20261213-v1"}
        if handoff and alpha_enabled(self.cfg, self.spec["role"]):
            if self.s.get("status") == "stopped":
                self.s.update(status="restarted")
                self.save()
                self.publish()
        elif ctl.get("stop"):
            self.s["status"] = "stopped"
            self.save()
            self.publish()
            return False
        gen = int(ctl.get("generation", 0))
        if alpha_enabled(self.cfg, self.spec["role"]) and gen < self.s["generation"]:
            return "wait"  # a stale control mirror must never reopen a previous generation
        expected = ctl.get("expected")
        if expected is not None and self.spec["role"] in ("main_exploiter", "league_exploiter"):
            current = self.s["generation"]
            if gen < current:
                return "wait"
            if gen > current:
                if (expected["generation"] != current or gen != current + 1
                        or self.s["restarts"] < expected["restarts"]):
                    return "wait"
                if self.s["restarts"] > expected["restarts"]:
                    self._carry_successor(gen)
                    return True
        if gen != self.s["generation"]:
            # the coordinator froze this exploiter: start over from the anchor
            if self.spec["role"] in ("main_exploiter", "league_exploiter"):
                self.new_run_overrides()
            self.s.update(generation=gen, restarts=0, block=0, lr_scale=1.0, kl_scale=1.0, collapses=0, errors=0,
                          status="restarted")
            self.save()
        pool = st.read_json("pool.json", {"entries": []}) or {"entries": []}
        manifest = st.read_json("targets.json", {}) or {}
        targets = [t for t in manifest.get("main_exploiter_targets", []) if st.path(t).is_file()]
        if self.spec["role"] == "main_exploiter" and not targets:
            self.log(json.dumps(dict(learner=self.name, waiting="no Main snapshot to target yet")))
            return "wait"
        history = []
        if alpha_enabled(self.cfg, self.spec["role"]) and self.spec["role"] == "main_exploiter":
            if len(targets) != len(manifest["main_exploiter_targets"]):
                return "wait"  # do not silently change line quotas on a partial mirror
            # The publisher is authoritative when a sidecar is present, even if
            # the local pool.json mirror is still from the previous sync.
            if "mx_history" in manifest:
                rungs = mx_history(targets, None, manifest["mx_history"])
            else:
                rungs = mx_history(targets, pool)
            history = [p for p in rungs if st.path(p).is_file()]
            if len(history) < len(rungs):
                self.log(json.dumps(dict(learner=self.name, mx_missing=len(rungs)-len(history))))
            if self._mx_timeout():
                return True
        rc = self.runner.train(self.args(self.pool_for_me(pool), targets, self.cfg["block_updates"], history),
                               self.work / "train.log")
        latest = self.out / "latest.pt"
        if rc == 2:
            return self._collapse()
        if rc != 0:
            self.s["errors"] += 1
            self.s["status"] = f"train_error rc={rc}"
            self.save()
            self.publish()
            return self.s["errors"] <= self.cfg["max_retries"]
        if not latest.exists():
            return True
        self.s["block"] += 1
        self.s.update(errors=0, collapses=0, status="ok")
        probe = self.read_probe()
        rel = f"snapshots/{self.name}/g{self.s['generation']}r{self.s['restarts']}_b{self.s['block']}.pt"
        # the full checkpoint (optimizer, PFSP books) stays here for rollback; the store gets the weights only
        full = self.work / "milestones" / Path(rel).name
        full.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(latest, full)
        slim = self.work / "milestones" / ("_slim_" + Path(rel).name)
        write_slim(latest, slim)
        st.put_file(slim, rel)
        slim.unlink(missing_ok=True)
        self.s["milestones"].append(dict(path=rel, full=str(full), train=self.train_stats(), probe=probe,
                                         generation=self.s["generation"],
                                         block=self.s["block"]))
        self.s["milestones"] = self.s["milestones"][-200:]
        if self._mx_timeout():
            return True
        self.save()
        self.publish()
        return True

    def _mx_timeout(self):
        """End this run at the cap, without waiting on the eval queue or hardening it.

        r advances locally. Only the coordinator owns generation. A late successful
        check still freezes the candidate but must not reset its successor twice.
        """
        if self.spec["role"] != "main_exploiter" or not alpha_enabled(self.cfg, self.spec["role"]):
            return False
        cap = int(self.cfg.get("mx_max_blocks", 12))
        if cap < 1:
            raise ValueError("mx_max_blocks must be positive")
        if self.s["block"] < cap:
            return False
        m = self.s["milestones"][-1]
        if Path(m["path"]).stem != f'{self.out.name}_b{self.s["block"]}':
            raise ValueError("no matching MX milestone at timeout")
        m["mx_timeout"] = True
        self.s.update(restarts=self.s["restarts"] + 1, block=0, status="restarted",
                      last_timeout=m["path"], lr_scale=1., kl_scale=1., probe_alarm=[])
        self.save()
        self.publish()
        self.log(json.dumps(dict(event="mx_timeout", milestone=m["path"], next_run=self.out.name)))
        return True

    def _collapse(self):
        """Sustained collapse (train_ppo exit 2): a Main rolls back to its last published block at LR x0.5 / KL x1.5
        (two in a row: the learner stops with an alarm); an exploiter starts over from the anchor."""
        self.s["collapses"] += 1
        if self.spec["role"] == "main_exploiter" and (self.out / "latest.pt").exists():
            # its last state before the restart stays a freeze candidate: published as a milestone of this generation
            # (the coordinator checks it against the Mains like any block)
            self.s["block"] += 1
            rel = f"snapshots/{self.name}/g{self.s['generation']}r{self.s['restarts']}_b{self.s['block']}.pt"
            slim = self.work / "milestones" / ("_slim_" + Path(rel).name)
            slim.parent.mkdir(parents=True, exist_ok=True)
            write_slim(self.out / "latest.pt", slim)
            self.store.put_file(slim, rel)
            slim.unlink(missing_ok=True)
            self.s["milestones"].append(dict(path=rel, generation=self.s["generation"], block=self.s["block"],
                                             train=self.train_stats(), pre_collapse=True))
        if self.spec["role"] != "main":
            # an exploiter that collapsed once restarts with a stronger KL and an anchor quota (coordinator policy
            # 2026-12-12: lx_1, mx_zoning, mx_pressure2 turtled); every later train_ppo invocation reads it
            reason = self._collapse_reason()
            if not alpha_enabled(self.cfg, self.spec["role"]) and not (
                    self.spec["role"] == "main_exploiter" and "TURTLE" in reason):
                self.harden()
            if self.spec["role"] in ("main_exploiter", "league_exploiter"):
                self.new_run_overrides()
            self.s.update(restarts=self.s["restarts"] + 1, block=0, status="collapse_restart",
                          last_collapse=reason)
            self.save()
            self.publish()
            return True
        if self.s["collapses"] >= 2:
            self.s["status"] = "ALARM: two collapses in a row"
            self.save()
            self.publish()
            return False
        mine = [m for m in self.s["milestones"] if m["generation"] == self.s["generation"]]
        latest = self.out / "latest.pt"
        full = Path(mine[-1].get("full", "")) if mine else None
        if full is not None and full.is_file():
            shutil.copyfile(full, latest)                # the full local milestone (optimizer state included)
        elif mine:
            self.store.pull(mine[-1]["path"])
            shutil.copyfile(self.store.path(mine[-1]["path"]), latest)
        else:
            shutil.rmtree(self.out, ignore_errors=True)
        self.s["lr_scale"] *= 0.5
        self.s["kl_scale"] *= 1.5
        self.s["status"] = "rolled_back"
        self.save()
        self.publish()
        return True

    COLLAPSE_HARDENING = dict(kl_coef=0.05, kl_final=0.03, bc_anchor_frac=0.15)

    def _collapse_reason(self):
        """The early-stop reason train_ppo wrote for this run (early_stop.json), '' when unknown."""
        try:
            return str(json.loads((self.out / "early_stop.json").read_text(encoding="utf8")).get("reason", ""))
        except (OSError, ValueError):
            return ""

    EXPLOITER_NEW_RUN = dict(gamma=0.997)        # user decision 2026-12-12: from an exploiter's next run on

    def new_run_overrides(self):
        """Exploiter settings that apply from its next run (a restart from the anchor) on: written to its overrides."""
        p = self.work / "overrides.json"
        try:
            ov = json.loads(p.read_text(encoding="utf8"))
        except (OSError, ValueError):
            ov = {}
        ov.update(self.EXPLOITER_NEW_RUN)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(ov), encoding="utf8")
        tmp.replace(p)
        return ov

    def harden(self):
        """Merge COLLAPSE_HARDENING into work/<learner>/overrides.json (train_ppo.apply_overrides)."""
        p = self.work / "overrides.json"
        try:
            ov = json.loads(p.read_text(encoding="utf8"))
        except (OSError, ValueError):
            ov = {}
        ov.update(self.COLLAPSE_HARDENING)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(ov), encoding="utf8")
        tmp.replace(p)
        self.s["hardened"] = True
        return ov

    def run(self, poll=60):
        while True:
            r = self.step()
            if r is False:
                return self.s
            if r == "wait":
                time.sleep(poll)


class Games:
    """A request for BO3 games (one runner.games call). seq = (group key of a job, SeqTest): the result is
    {key: dict(rows, decision, n)} - each group's games in index order up to where its sequential test stopped."""

    def __init__(self, ckpt, jobs, *, script_com=False, difficulty=3, prio=0, seq=None):
        self.ckpt, self.jobs, self.script_com, self.difficulty = ckpt, jobs, script_com, difficulty
        self.prio, self.seq = prio, seq


class Diag:
    """A request for the L3 offline diag of a checkpoint (runner.diag), run alongside the games."""

    def __init__(self, ckpt):
        self.ckpt = ckpt


class Drained(Exception):
    """control/coord.json asked the coordinator to drain: stop, keep the queued batches, persist."""


class Wait:
    """Barrier: continue once every key has been signalled (Coordinator._signal)."""

    def __init__(self, keys):
        self.keys = [keys] if isinstance(keys, str) else list(keys)


def seq_result(games, rows):
    """A seq Games request answered from all its rows (plain runners): each group's test on its games in index
    order, cut where it stopped."""
    key, test = games.seq
    groups = {}
    for j in games.jobs:
        groups.setdefault(key(j), [])
    by_index = {r["index"]: r for r in rows}
    for j in games.jobs:
        if j[0] in by_index:
            groups[key(j)].append(by_index[j[0]])
    out = {}
    for k, rr in groups.items():
        d, n = test.decide([1 if r["score"][0] == 2 else 0 for r in rr])
        if d is None:                                      # fewer rows than the test needs: judge what there is
            d, n = ("accept" if (wr(rr) or 0.0) >= test.acc[test.max_n] / test.max_n else "reject"), len(rr)
        out[k] = dict(rows=rr[:n], decision=d, n=n)
    return out


def trim_active_pool(pool, cfg):
    """Keep admission order, archive evictions atomically with the active entries.

    The three gen0_main_* representatives are frozen Mains, not MX/LX.
    A generation floor only retires ordinary snapshots once a replacement for
    that owner is present; never drop the last specialist from targets.
    """
    main_limit = int(cfg["pool_per_lineage"])
    minimum = int(cfg.get("pool_min_main_generation", 0))
    per_exploiter = int(cfg.get("frozen_per_lineage", 2))
    total_exploiters = int(cfg.get("frozen_total_cap", 14))
    if min(main_limit, per_exploiter, total_exploiters) < 1 or minimum < 0:
        raise ValueError("invalid league pool limits")

    def generation(entry):
        name = entry["path"].rsplit("/", 1)[-1]
        generation, sep, _ = name.partition("r")
        return int(generation[1:]) if sep and generation.startswith("g") and generation[1:].isdigit() else None

    entries = pool["entries"]
    replaced = {e["owner"] for e in entries if e["kind"] == "main"
                and generation(e) is not None and generation(e) >= minimum}
    retired = set(pool.get("retired_frozen", ()))
    kept, removed = [], []
    counts, total = {}, 0
    for e in reversed(entries):
        kind, owner, path = e["kind"], e.get("owner"), e["path"]
        if kind == "main":
            g = generation(e)
            if ((owner in replaced and g is not None and g < minimum)
                    or counts.get(owner, 0) >= main_limit):
                removed.append(path)
                continue
            counts[owner] = counts.get(owner, 0) + 1
        elif kind == "frozen_exploiter" and (owner or "").startswith(("mx_", "lx_")):
            if path in retired or counts.get(owner, 0) >= per_exploiter or total >= total_exploiters:
                retired.add(path)
                removed.append(path)
                continue
            counts[owner] = counts.get(owner, 0) + 1
            total += 1
        kept.append(e)
    if removed:
        pool["entries"] = kept[::-1]
        if retired:
            pool["retired_frozen"] = sorted(retired)
    return removed[::-1]


class Coordinator:
    """Pool / targets / control of the population, and every evaluation: Main milestones (AUTO_EVAL, per character
    best), main exploiters (>= freeze_wr vs their current targets: frozen into the pool, restarted from the anchor),
    league exploiters (beat the pool on average: frozen, not reset).

    Evaluation speed-up (2026-12-12): every evaluation is a generator that yields its requests (Games / Diag / Wait)
    and computes exactly what the serial code did from the answers. On a plain runner the generators run one after
    the other (the old behaviour); on the shared queue (runner.is_async()) a pass starts every queued milestone at once
    and the evaluators work through all their chunks in priority order. Ordering kept from the serial pass: a Main's L1
    jobs are drawn after the previous Main's L1 result is in the pool (Elo rounds in queue order), main exploiters
    after every Main's L1 (their targets), league exploiters after the main exploiters (freezes), and a promotion
    after earlier promotions of the same characters."""

    def __init__(self, store, work, runner=None, log=print):
        self.store, self.log = store, log
        store.pull("config.json")
        self.cfg = store.read_json("config.json")
        self.work = Path(work) / "coordinator"
        self.work.mkdir(parents=True, exist_ok=True)
        self.runner = runner or Runner(self.cfg, self.work)
        if hasattr(self.runner, "store_root"):
            self.runner.store_root = str(store.root)        # shared evaluation queue: store-relative checkpoints
        self.s = store.read_json("coordinator.json") or dict(seen={}, generation={}, best={}, elo_rounds=0,
                                                             frozen=[], unhealthy=[])
        self.rng = random.Random(self.cfg["seed"])
        self.last_gate = None
        self._sig = set()
        self._legacy = None
        self.poll_s = 2.0
        self.s.setdefault("batches", {})
        if hasattr(self.runner, "registry"):
            # in-flight batches per request, saved with coordinator.json the moment they change: a restarted
            # coordinator adopts them (non-destructive restarts)
            self.runner.registry = self.s["batches"]
            self.runner.on_registry_change = self.save

    def save(self):
        self.store.write_json("coordinator.json", self.s)

    # -- pool
    def pool(self):
        return self.store.read_json("pool.json") or dict(entries=[dict(name="anchor", path=self.cfg["anchor_rel"],
                                                                       kind="anchor", chars=None, fixed_char=None)])

    def add_entry(self, pool, **e):
        if e["path"] in pool.get("retired_frozen", ()) or any(x["path"] == e["path"] for x in pool["entries"]):
            return                                   # re-evaluated after a killed pass: already in the pool
        pool["entries"].append(dict(e, added=time.time()))
        trim_active_pool(pool, self.cfg)

    # -- request driver
    def _signal(self, key):
        self._sig.add(key)

    def _memo(self, item, key, fn):
        """The inputs an evaluation drew from the league state (rivals, targets, samples, promotion setup), recorded
        per item the first time and saved with coordinator.json: a task resumed after a restart draws exactly what
        the interrupted one drew, although items of the same pass may have changed the pool / bests meanwhile."""
        box = self.s.setdefault("memo", {}).setdefault(str(item), {})
        if key not in box:
            box[key] = json.loads(json.dumps(fn()))
            self.save()
        return box[key]

    def drain_requested(self):
        """control/coord.json {"drain": true}: finish nothing more, keep every queued batch, persist, stand still
        (ops maintenance; a restart then loses only the games being played). {"drain": true, "exit": true}: exit."""
        d = self.store.read_json("control/coord.json", {}) or {}
        return bool(d.get("drain")), bool(d.get("exit"))

    def _diag(self, ckpt):
        """runner.diag, cached per checkpoint file (path, size, mtime): a restarted pass does not run it twice."""
        import hashlib
        p = Path(ckpt)
        try:
            st = p.stat()
            key = hashlib.sha1(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]
        except OSError:
            return self.runner.diag(ckpt)
        f = self.work / "diag_cache" / f"{key}.json"
        try:
            return json.loads(f.read_text(encoding="utf8"))["diag"]
        except (OSError, ValueError, KeyError):
            pass
        out = self.runner.diag(ckpt)
        if out is not None and not (isinstance(out, dict) and out.get("error")):
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(ckpt=str(ckpt), diag=out)), encoding="utf8")
            tmp.replace(f)
        return out

    def _answer(self, req):
        """Answer one request on the spot (plain runner, or a blocking call on the queue)."""
        if isinstance(req, Games):
            if req.seq and hasattr(self.runner, "submit") and self.runner.is_async():
                b = self.runner.submit(req.ckpt, req.jobs, script_com=req.script_com, difficulty=req.difficulty,
                                       prio=req.prio, seq=req.seq)
                try:
                    while not b.ready():
                        self.runner.tick([b])
                        time.sleep(self.poll_s)
                    return b.result()
                finally:
                    b.drop()
            rows = self.runner.games(req.ckpt, req.jobs, script_com=req.script_com, difficulty=req.difficulty) \
                if req.jobs else []
            return seq_result(req, rows) if req.seq else rows
        if isinstance(req, Diag):
            return self._diag(req.ckpt)
        raise TypeError(req)

    def _sync(self, gen):
        """Run one evaluation generator to its end with blocking answers."""
        val = None
        while True:
            try:
                y = gen.send(val)
            except StopIteration as e:
                return e.value
            if isinstance(y, Wait):
                missing = [k for k in y.keys if k not in self._sig]
                if missing:
                    raise RuntimeError(f"evaluation waits for {missing}, which nothing signals")
                val = None
            elif isinstance(y, list):
                val = [self._answer(r) for r in y]
            else:
                val = self._answer(y)

    def _drive(self, tasks, may_start, refresh=None):
        """Run tasks [(generator, on_done(result))]: one after the other on a plain runner, all at once on the
        shared queue. may_start(k) is asked before task k starts (the pass budget)."""
        tasks = [t if len(t) == 3 else (t[0], t[1], None) for t in tasks]
        if not (hasattr(self.runner, "submit") and self.runner.is_async()):
            for k, (gen, done, _) in enumerate(tasks):
                if not may_start(k):
                    return k
                if self.drain_requested()[0]:
                    raise Drained()
                done(self._sync(gen))
            return len(tasks)
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(2)
        active, started = [], 0
        for k, (gen, done, item) in enumerate(tasks):
            if not may_start(k):
                break
            active.append(dict(gen=gen, done=done, wait=None, reqs=None, handles=None, item=item))
            started += 1

        def submit(r, item):
            if isinstance(r, Games):
                if not r.jobs:
                    return ("now", {} if r.seq else [])
                kw = dict(item=item) if item is not None else {}
                return ("batch", self.runner.submit(r.ckpt, r.jobs, script_com=r.script_com, difficulty=r.difficulty,
                                                    prio=r.prio, seq=r.seq, **kw))
            if isinstance(r, Diag):
                return ("future", pool.submit(self._diag, r.ckpt))
            raise TypeError(r)

        def ready(h):
            return h[0] == "now" or (h[0] == "batch" and h[1].ready()) or (h[0] == "future" and h[1].done())

        def value(h):
            if h[0] == "now":
                return h[1]
            if h[0] == "batch":
                if getattr(h[1], "key", None) is None or self.runner.registry is None:
                    try:
                        return h[1].result()
                    finally:
                        h[1].drop()
                return h[1].result()                 # kept (and adoptable) until its item ends: drop_item
            return h[1].result()

        def advance(t, val):
            try:
                y = t["gen"].send(val)
            except StopIteration as e:
                t["done"](e.value)
                t["finished"] = True
                return
            t["wait"] = t["reqs"] = t["handles"] = None
            if isinstance(y, Wait):
                t["wait"] = y.keys
            else:
                t["reqs"] = y
                t["handles"] = [submit(r, t["item"]) for r in (y if isinstance(y, list) else [y])]

        try:
            for t in active:
                advance(t, None)
            while True:
                moved = True
                while moved:
                    moved = False
                    for t in active:
                        if t.get("finished"):
                            continue
                        if t["wait"] is not None and all(k in self._sig for k in t["wait"]):
                            advance(t, None)
                            moved = True
                        elif t["handles"] is not None and all(ready(h) for h in t["handles"]):
                            vals = [value(h) for h in t["handles"]]
                            advance(t, vals if isinstance(t["reqs"], list) else vals[0])
                            moved = True
                if self.drain_requested()[0]:
                    raise Drained()
                if refresh:
                    extra = refresh()
                    if extra:
                        gen, done, item = extra
                        task = dict(gen=gen, done=done, item=item, wait=None, reqs=None, handles=None)
                        active.append(task)
                        advance(task, None)
                        continue
                live = [t for t in active if not t.get("finished")]
                if not live:
                    break
                batches = [h[1] for t in live for h in (t["handles"] or []) if h[0] == "batch"]
                if not batches and not any(h[0] == "future" for t in live for h in (t["handles"] or [])):
                    raise RuntimeError(f"evaluation deadlock: waiting for {[t['wait'] for t in live]}")
                self.runner.tick(batches)
                time.sleep(self.poll_s)
        except BaseException:
            # the queued batches stay (and in the registry): a restarted coordinator adopts them
            for t in active:
                try:
                    t["gen"].close()
                except Exception:                    # noqa: BLE001
                    pass
            raise
        finally:
            pool.shutdown(wait=False)
        return started

    # -- evaluation helpers
    def _task_rng(self, *parts):
        """The random draws (characters, rival samples) of one evaluation: seeded by the league seed and the
        milestone, so they do not depend on the order in which a pipelined pass runs its tasks."""
        return random.Random("|".join([str(self.cfg["seed"])] + [str(x) for x in parts]))

    def _jobs(self, agent_chars, rivals, n, k_values=(0, 2), rng=None):
        """n BO3 jobs: own character from agent_chars, rival = (path, chars) round robin, K alternating."""
        rng = rng or self.rng
        jobs = []
        for j in range(n):
            path, rchars = rivals[j % len(rivals)]
            tc = rng.choice(rchars) if rchars else rng.choice(ALL_CHARS)
            k = k_values[(j // len(rivals)) % len(k_values)]
            jobs.append([j, "neural", tc, str(self.store.path(path)),
                         dict(p1_char=rng.choice(agent_chars), target_char=tc, p1_k=k, p2_k=k)])
        return jobs

    def legacy_paths(self):
        """The legacy yardsticks (config legacy_pool, evaluation only - never a training pool) as store files under
        legacy/ (copied once, and uploaded to the league bucket when the queue is on), so every evaluator can play
        them and no chunk is local_only."""
        if self._legacy is not None:
            return self._legacy
        out = []
        for p in self.cfg.get("legacy_pool") or []:
            src = Path(p)
            rel = f"legacy/{src.name}"
            dst = self.store.path(rel)
            if src.is_file() and (not dst.is_file() or dst.stat().st_size != src.stat().st_size):
                self.store.put_file(src, rel)
            if not dst.is_file():
                out.append(str(src))                 # neither here nor copied: the coordinator's own path
                continue
            if hasattr(self.runner, "publish_file"):
                try:
                    self.runner.publish_file(rel)
                except Exception as exc:             # noqa: BLE001 - remote evaluators then cannot fetch it
                    self.log(json.dumps(dict(event="legacy_upload_failed", path=rel, error=repr(exc))))
            out.append(str(dst))
        self._legacy = out
        return out

    def _eval_ordinal(self, name, path):
        """0, 1, 2, ... for blocks 1, 2, 3, ... of a milestone path (".._b<block>.pt"): the COM spot check and the
        universal sweep follow the block, so a pass re-run after a restart asks for exactly the same games. Paths
        without a block number fall back to a per-learner counter."""
        m = re.search(r"_b(\d+)\.pt$", str(path or ""))
        if m:
            return int(m.group(1)) - 1
        n = self.s.setdefault("eval_count", {}).get(name, 0)
        self.s["eval_count"][name] = n + 1
        return n

    def _l2_jobs(self, name, char, start, rng=None, m_path=None):
        """L2 jobs of a specialist Main milestone (tags script_k0 / legacy_k0 / script_k2 / legacy_k2 / com), indices
        from `start` on. COM: a l2_com_spot_games (4) spot check every l2_com_every (3) evaluations of the learner
        (the Mains beat Lunatic COM 100 %: a regression guard); l2_com_every 1 + l2_com_spot_games 12 = the old L2."""
        c = self.cfg
        rng = rng or self.rng
        jobs = []

        def add(tag, kind, ch, rival, opts):
            jobs.append([start + len(jobs), kind, ch, rival, dict(opts, tag=tag)])
        legacy = self.legacy_paths() if c.get("legacy_pool") else []
        for k in (0, 2):
            for _ in range(c["l2_script_games"] // 2):
                add(f"script_k{k}", "com", rng.choice(c["script_chars"]), None,
                    dict(p1_char=char, p1_k=k, script_com=True))
            if legacy:
                for j in range(c["l2_legacy_games"] // 2):
                    add(f"legacy_k{k}", "neural", 0, legacy[j % len(legacy)], dict(p1_char=char, p1_k=k))
        n_eval = self._eval_ordinal(name, m_path)
        com = n_eval % max(1, int(c.get("l2_com_every", 3))) == 0
        if com:
            for _ in range(int(c.get("l2_com_spot_games", 4))):
                add("com", "com", rng.choice(c["com_chars"]), None, dict(p1_char=char, difficulty=3))
        return jobs, bool(legacy), com

    @staticmethod
    def _l2_result(by_tag, legacy, com):
        res = {}
        for k in (0, 2):
            rows = [r for r in by_tag.get(f"script_k{k}", []) if not r.get("script_fallback")]
            res[f"script_k{k}"] = dict(n=len(rows), wr=wr(rows), hp_diff=hp_diff(rows))
            if legacy:
                rows = by_tag.get(f"legacy_k{k}", [])
                res[f"legacy_k{k}"] = dict(n=len(rows), wr=wr(rows), hp_diff=hp_diff(rows))
        rows = by_tag.get("com", [])
        res["com"] = dict(n=len(rows), wr=wr(rows), spot_check=True) if com else None
        parts = [v["wr"] for k, v in res.items() if k != "com" and v["wr"] is not None]
        res["l2_score"] = sum(parts) / len(parts) if parts else None
        return res

    def _eval_main_g(self, name, spec, m, pool, prio=0):
        """AUTO_EVAL of a Main milestone: L1 games / Elo vs the anchor, its own last milestones, the other Mains'
        newest and the frozen exploiters; L2 external yardsticks (specialist Mains); L3 diag; L4 collapse
        findings (per character). L1 and L2 are ONE batch (jobs tagged, results split by tag); the L3 diag runs
        alongside."""
        c = self.cfg

        def draw():
            own = [e for e in pool["entries"] if e["kind"] == "main" and e["owner"] == name and e["path"] != m["path"]]
            own = own[-c["l1_past"] - 1:-1]          # unchanged rule, on the pool without this milestone
            others = {}
            for e in pool["entries"]:
                if e["kind"] == "main" and e["owner"] != name:
                    others[e["owner"]] = e
            frozen = [e for e in pool["entries"] if e["kind"] == "frozen_exploiter"][-c["l1_frozen"]:]
            anchor = [e for e in pool["entries"] if e["kind"] == "anchor"]
            return [(e["path"], entry_chars(e), e["name"]) for e in anchor + own + list(others.values()) + frozen]
        rivals = [tuple(r) for r in self._memo(m["path"], "l1_rivals", draw)]
        rng = self._task_rng("main", m["path"])
        jobs = self._jobs(spec["chars"], [r[:2] for r in rivals], c["l1_games"], rng=rng)
        for j in jobs:
            j[4]["tag"] = "l1"
        single = len(spec["chars"]) == 1
        legacy = com = False
        if single:
            l2, legacy, com = self._l2_jobs(name, spec["chars"][0], len(jobs), rng=rng, m_path=m["path"])
            jobs += l2
        tag_of = {j[0]: j[4]["tag"] for j in jobs}
        ck = self.store.path(m["path"])
        reqs = [Games(ck, jobs, prio=prio)]
        if c.get("diag_blocks"):
            reqs.append(Diag(ck))
        ans = yield reqs
        by_tag = {}
        for r in ans[0]:
            by_tag.setdefault(r.get("tag") or tag_of.get(r["index"]), []).append(r)
        rows = by_tag.get("l1", [])
        by_path = {str(self.store.path(p)): nm for p, _, nm in rivals}
        me = Path(m["path"]).stem
        agent = f"{name}/{me}"
        games = self.store.read_json("eval/elo_games.json", []) or []
        old = [g for g in games if g[0] == agent]            # a re-run after a restart replaces its own games
        games = [g for g in games if g[0] != agent]
        if old:
            rnd = old[0][4]
        else:                                                 # above every round on file, saved or not
            rnd = self.s["elo_rounds"] = max([self.s["elo_rounds"]] + [int(g[4]) for g in games if len(g) > 4]) + 1
        for r in rows:
            games.append([agent, by_path.get(str(r["target"]), str(r["target"])), 1.0 if r["score"][0] == 2 else 0.0,
                          int(r.get("p1_char", -1)), rnd])
        self.store.write_json("eval/elo_games.json", games)
        elo = bradley_terry([tuple(g[:3]) for g in games], "anchor")
        per_char = {}
        for ch in spec["chars"]:
            rr = [r for r in rows if r.get("p1_char") == ch]
            if rr:
                # a per-character L4 finding blocks only on >= l4_min_rounds rounds of that character (user decision
                # 2026-12-12: universal b8 was blocked by TURTLE on 5-7 games per character)
                nr = rounds_of(rr)
                enough = nr >= c.get("l4_min_rounds", 20)
                per_char[ch] = dict(n=len(rr), rounds=nr, wr=wr(rr), l4=l4_findings(rr) if enough else [])
                if not enough:
                    per_char[ch]["l4_note"] = "insufficient data"
        res = dict(name=name, milestone=m["path"], agent=agent, elo=elo.get(agent), wr_vs=None, per_char=per_char,
                   l4=l4_findings(rows))
        if single:
            res["l2"] = self._l2_result(by_tag, legacy, com)
        res["l3"] = l3_metrics(ans[1]) if c.get("diag_blocks") else None
        self.store.write_json(f"eval/{name}/{me}.json", res)
        return res

    def eval_main(self, name, spec, m, pool):
        return self._sync(self._eval_main_g(name, spec, m, pool))

    def l2(self, rel, char, name="l2"):
        """The L2 yardsticks alone (blocking)."""
        def g():
            jobs, legacy, com = self._l2_jobs(name, char, 0, m_path=rel)
            rows = yield Games(self.store.path(rel), jobs)
            by_tag = {}
            for r in rows:
                by_tag.setdefault(r.get("tag") or jobs[r["index"]][4]["tag"], []).append(r)
            return self._l2_result(by_tag, legacy, com)
        return self._sync(g())

    def gates(self, spec, ev):
        """Characters of this milestone that pass the hard gates: no overall L4 collapse, L3 not distorted, no
        per-character L4 finding (those need >= l4_min_rounds rounds), L2 within l2_regress_max of the slot's best."""
        c = self.cfg
        if ev["l4"]:
            return [], "L4"
        l3 = ev.get("l3")
        if l3:
            # ABSOLUTE caps against a collapse into non-human movement (uniform 9-way direction NLL = 2.20; user
            # correction 2026-12-12: not a ratio to the anchor, which blocked every Main that got stronger)
            cap, cap2 = c.get("l3_dir_nll_max", 1.05), c.get("l3_k2_dir_nll_max", 1.10)
            if l3.get("val_dir_nll") is None or l3["val_dir_nll"] > cap:
                return [], f"L3 val_dir_nll {l3.get('val_dir_nll')} > {cap}"
            if l3.get("k2_dir_nll") is not None and l3["k2_dir_nll"] > cap2:
                return [], f"L3 k2_dir_nll {l3['k2_dir_nll']} > {cap2}"
            if l3.get("typhoon_blanked_rel") is not None and l3["typhoon_blanked_rel"] > c["l3_typhoon_max"]:
                return [], "L3 typhoon"
        out = []
        for ch in spec["chars"]:
            pc = ev["per_char"].get(ch) or ev["per_char"].get(str(ch))
            if not pc:
                continue                             # no game of this character in the evaluation
            if pc["l4"] and pc.get("rounds", 2.5 * pc.get("n", 0)) >= c.get("l4_min_rounds", 20):
                continue
            best = self.s["best"].get(str(ch)) or {}
            s2, b2 = (ev.get("l2") or {}).get("l2_score"), best.get("l2_score")
            if s2 is not None and b2 is not None and s2 < b2 - c["l2_regress_max"]:
                continue
            out.append(ch)
        return out, None

    def seq_test(self, kind):
        """The sequential test of a head-to-head ("h2h") or exploiter freeze check ("exploiter"): the config's
        screen / total / threshold, design seq_design (exact = the 20 + 20 rule curtailed, identical decisions;
        eps005; old) - soku_ai.seqtest."""
        sys.path.insert(0, str(ROOT / "python"))
        from soku_ai.seqtest import SeqTest
        c = self.cfg
        if kind == "h2h":
            total = c.get("h2h_games", 40)
            return SeqTest.from_rule(screen=min(total, c.get("h2h_screen_games", 20)),
                                     screen_wr=c.get("h2h_screen_wr", 0.5), total=total, thr=c.get("h2h_wr", 0.55),
                                     design=c.get("seq_design", "exact"))
        total = c["exploiter_games"]
        return SeqTest.from_rule(screen=min(total, c.get("exploiter_screen_games", 20)),
                                 screen_wr=c.get("exploiter_screen_wr", 0.5), total=total, thr=c["freeze_wr"],
                                 design=c.get("seq_design", "exact"))

    def _head_to_head_g(self, rel, rivals, prio=0):
        """Mirror BO3 games of milestone `rel` vs each character's current best {char: best path}, K0 / K2
        alternating, all characters in one batch; each character stops on its own sequential test (seq_test("h2h"):
        by default the h2h_screen_games (20) screen at h2h_screen_wr (0.5) then h2h_games (40) at h2h_wr (0.55), stopped
        as soon as that decision is certain). -> {char: (win rate, games)}."""
        test = self.seq_test("h2h")
        rng = self._task_rng("h2h", rel)
        jobs = []
        for ch in rivals:
            for j in self._jobs([ch], [(rivals[ch], [ch])], test.max_n, rng=rng):
                jobs.append([len(jobs)] + j[1:])
        if not jobs:
            return {}
        res = yield Games(self.store.path(rel), jobs, prio=prio, seq=(lambda j: int(j[4]["p1_char"]), test))
        return {ch: (wr(res[ch]["rows"]), len(res[ch]["rows"])) for ch in rivals}

    def head_to_head(self, rel, rivals):
        return self._sync(self._head_to_head_g(rel, rivals))

    def _h2h_chars(self, name, spec, ok, ev, m=None):
        """main_universal (several characters): the head-to-head only for characters whose L1 win rate went up
        against the reference (the L1 record of that character's best, else this learner's previous evaluation),
        and for every gated character on each h2h_full_every-th (3) evaluation of the learner - a periodic sweep.
        Specialist Mains: always."""
        c = self.cfg
        if len(spec["chars"]) == 1:
            return list(ok), "all"
        n = self._eval_ordinal(name, (m or {}).get("path"))
        if n % max(1, int(c.get("h2h_full_every", 3))) == 0:
            return list(ok), "sweep"
        prev = self.s.setdefault("last_eval", {}).get(name)
        prev_ev = self.store.read_json(f"eval/{name}/{Path(prev).stem}.json") if prev else None
        out = []
        for ch in ok:
            pc = ev["per_char"].get(ch) or ev["per_char"].get(str(ch)) or {}
            now = pc.get("wr")
            ref = None
            best = self.s["best"].get(str(ch))
            if best:
                bev = self.store.read_json(f"eval/{best.get('owner', name)}/{Path(best['path']).stem}.json") or {}
                ref = ((bev.get("per_char") or {}).get(str(ch)) or {}).get("wr")
            if ref is None and prev_ev:
                ref = ((prev_ev.get("per_char") or {}).get(str(ch)) or {}).get("wr")
            if ref is None or (now is not None and now > ref):
                out.append(ch)
        return out, "signal"

    def _promote_g(self, name, spec, m, ev, measure_all=False, prio=0, wait=None):
        """Per-character best (user decision 2026-12-12): a milestone that passes the gates replaces a character's
        best only by beating it head to head (sequential test, >= h2h_wr, default 0.55, in mirror games of that
        character) - not by Elo, which inflates early while the pool is small. The first healthy milestone of a
        character becomes its best. measure_all: play the head-to-head for every character even when the gates
        block (re-evaluation report). -> (characters promoted, {char: h2h result})."""
        c = self.cfg
        if wait:
            yield Wait(wait)                         # earlier promotions of these characters first
        def setup():
            ok, why = self.gates(spec, ev)
            if measure_all:
                chars, mode = list(spec["chars"]), "all"
            else:
                chars, mode = self._h2h_chars(name, spec, ok, ev, m)
            rivals = {str(ch): self.s["best"][str(ch)]["path"] for ch in chars
                      if self.s["best"].get(str(ch)) and self.s["best"][str(ch)]["path"] != m["path"]}
            return dict(ok=list(ok), why=why, mode=mode, rivals=rivals)
        su = self._memo(m["path"], "promote_all" if measure_all else "promote", setup)
        ok, why, mode = su["ok"], su["why"], su["mode"]
        rivals = {int(ch): p for ch, p in su["rivals"].items()}
        if not measure_all:
            self.s.setdefault("last_eval", {})[name] = m["path"]
        h2h = (yield from self._head_to_head_g(m["path"], rivals, prio)) if rivals else {}
        out = []
        for ch in ok:
            best = self.s["best"].get(str(ch))
            if best and best["path"] == m["path"]:
                continue
            w, n = h2h.get(ch, (None, 0))
            if best and (w is None or w < c.get("h2h_wr", 0.55)):
                continue
            rec = dict(char=ch, path=m["path"], owner=name, elo=ev["elo"], l2_score=(ev.get("l2") or {}).get("l2_score"),
                       h2h_wr=w, h2h_n=n, replaced=(best or {}).get("path"), t=time.time())
            self.s["best"][str(ch)] = rec
            self.store.write_json(f"best/{ch}.json", rec)
            out.append(ch)
        self.last_gate = why
        self.last_h2h_mode = mode
        return out, {str(ch): dict(wr=w, n=n, vs=rivals[ch]) for ch, (w, n) in h2h.items()}

    def promote(self, name, spec, m, ev, measure_all=False):
        return self._sync(self._promote_g(name, spec, m, ev, measure_all))

    def _reevaluate_g(self, name, rel, pool, prio=0, l1_wait=None, l1_key=None, promo_wait=None):
        """Best selection again for one Main milestone (control/reeval.json): its stored evaluation (or a new one),
        the gates, the head-to-head vs every character's current best (played even where the gates block)."""
        spec = next(sp for sp in self.cfg["learners"] if sp["name"] == name)
        m = dict(path=rel)
        ev = self.store.read_json(f"eval/{name}/{Path(rel).stem}.json")
        if l1_wait:
            yield Wait(l1_wait)
        if ev:
            ev["per_char"] = {int(k): v for k, v in ev["per_char"].items()}
        else:
            ev = yield from self._eval_main_g(name, spec, m, pool, prio)
        if l1_key:
            self._signal(l1_key)
        best, h2h = yield from self._promote_g(name, spec, m, ev, measure_all=True, prio=prio, wait=promo_wait)
        return [dict(event="main_reevaluated", learner=name, milestone=rel, best_for=best, gate=self.last_gate,
                     h2h=h2h)]

    def reevaluate(self, name, rel, pool):
        return self._sync(self._reevaluate_g(name, rel, pool))

    def _check_vs_g(self, rel, chars, rivals, n, prio=0):
        rows = yield Games(self.store.path(rel), self._jobs(chars, rivals, n, rng=self._task_rng("lx", rel)), prio=prio)
        return wr(rows), len(rows)

    def check_vs(self, rel, chars, rivals, n):
        return self._sync(self._check_vs_g(rel, chars, rivals, n))

    def _screened_check_g(self, rel, chars, rivals, prio=0):
        """Main-exploiter freeze check: the exploiter_screen_games (20) screen at exploiter_screen_wr (0.5), then
        exploiter_games (40) judged on all games together - as one sequential test (seq_test("exploiter"), stopped as
        soon as the decision is certain). -> (win rate, games)."""
        test = self.seq_test("exploiter")
        jobs = self._jobs(chars, rivals, test.max_n, rng=self._task_rng("mx", rel))
        res = yield Games(self.store.path(rel), jobs, prio=prio, seq=(lambda j: 0, test))
        rows = res[0]["rows"]
        return wr(rows), len(rows)

    def screened_check(self, rel, chars, rivals):
        return self._sync(self._screened_check_g(rel, chars, rivals))

    # -- one pass
    def reconcile(self):
        """Freezes a killed pass did not persist: unpublished frozen files are recovered unless retired, and a learner's
        generation is at least the one its control file announced (the file is written right after the freeze)."""
        st, pool = self.store, self.pool()
        st.pull("frozen", tree=True)
        st.pull("control", tree=True)
        names = sorted((sp["name"] for sp in self.cfg["learners"]), key=len, reverse=True)
        specs = {sp["name"]: sp for sp in self.cfg["learners"]}
        removed = trim_active_pool(pool, self.cfg)
        have = {e["path"] for e in pool["entries"]} | set(pool.get("retired_frozen", ()))
        fixed = []
        for f in sorted(st.path("frozen").glob("*.pt"), key=lambda f: f.stat().st_mtime):
            rel = f"frozen/{f.name}"
            owner = next((n for n in names if f.stem.startswith(n + "_")), None)
            if rel in have or owner is None:
                continue
            stem = f.stem[len(owner) + 1:]
            self.add_entry(pool, name=f"{owner}/{stem}", path=rel, kind="frozen_exploiter", owner=owner,
                           fixed_char=None, chars=list(specs[owner]["chars"]))
            if rel not in self.s["frozen"]:
                self.s["frozen"].append(rel)
            fixed.append(rel)
        for n in specs:
            g = int((st.read_json(f"control/{n}.json", {}) or {}).get("generation", 0))
            if g > self.s["generation"].get(n, 0):
                self.s["generation"][n] = g
                fixed.append(f"{n}:generation={g}")
        if fixed or removed:
            events = [dict(event="reconciled", items=fixed)] if fixed else []
            if removed:
                events.append(dict(event="pool_pruned", removed=removed, active=len(pool["entries"])))
            self.persist(pool, events)
        return fixed

    def persist(self, pool, events=()):
        """pool.json + targets.json, then coordinator.json, then the event log: after every evaluated item, so a
        restart never loses a freeze or a Main evaluation (each file is replaced atomically)."""
        self._publish_targets(pool)
        self.save()
        if events:
            for ev in events:
                self.log(json.dumps(ev))
            hist = self.store.read_json("eval/events.json", []) or []
            self.store.write_json("eval/events.json", (hist + list(events))[-5000:])

    PRIORITY = {"main": 0, "main_exploiter_hot": 1, "main_exploiter": 2, "league_exploiter": 3}

    def queue(self):
        """The pass's work items, most urgent first: Main milestones (newest per Main), main exploiters whose
        training games already beat the Mains (round win rate >= freeze_wr), other main exploiters, league
        exploiters; oldest first within a class."""
        st, c = self.store, self.cfg
        items, skipped = [], []
        # First upgrade from a coordinator with registry but no persisted pass.
        # A newer publication must not make GC throw away the old in-flight work.
        pinned = {r.get("item") for r in self.s.get("batches", {}).values()}
        for spec in c["learners"]:
            name = spec["name"]
            pub = st.read_json(f"published/{name}.json")
            if not pub:
                continue
            seen = self.s["seen"].get(name)
            new = [m for m in pub.get("milestones", []) if seen is None or m["path"] not in seen]
            if not new:
                continue
            fallback = len(new)-1
            if alpha_enabled(c, spec["role"]) and spec["role"] == "main_exploiter":
                # A 12-block candidate can already have a fresh successor by the
                # time the coordinator sees it. Do not skip it in favour of r+1.
                fallback = next((i for i,x in enumerate(new) if x.get("mx_timeout") and
                                 x["generation"] == self.s["generation"].get(name, 0)), fallback)
            pos = next((i for i,x in enumerate(new) if x["path"] in pinned), fallback)
            m, role = new[pos], spec["role"]
            if not st.path(m["path"]).is_file():
                continue    # host mirror may not have finished the snapshot download
            skipped.append((name, [x["path"] for x in new[:pos]]))
            if role == "main_exploiter":
                if m["generation"] != self.s["generation"].get(name, 0):
                    skipped.append((name, [m["path"]]))     # a block of a generation already frozen / restarted
                    continue
                wr_key = "latest_wr" if alpha_enabled(c, role) else "round_wr"
                if ((m.get("train") or {}).get(wr_key) or 0.0) >= c["freeze_wr"]:
                    role = "main_exploiter_hot"
            items.append((self.PRIORITY[role], pub.get("t", 0), name, spec, m))
        for name, paths in skipped:
            if paths:
                self.mark_seen(name, paths)
        items.sort(key=lambda x: x[:2])
        return items

    def mark_seen(self, name, paths):
        self.s["seen"].setdefault(name, []).extend(paths)
        self.s["seen"][name] = self.s["seen"][name][-400:]

    def _fresh_main(self, skip):
        """A local, side-effect-free scan. Only the selected lineage may advance seen."""
        choices = []
        for spec in self.cfg["learners"]:
            name = spec["name"]
            if spec["role"] != "main" or name in skip:
                continue
            pub = self.store.read_json(f"published/{name}.json") or {}
            seen = set(self.s["seen"].get(name, ()))
            fresh = [m for m in pub.get("milestones", ()) if m["path"] not in seen]
            if fresh and self.store.path(fresh[-1]["path"]).is_file():
                choices.append((pub.get("t", 0), name, spec, fresh))
        return min(choices, default=None)

    def step(self, budget=None):
        """One pass. Every queued milestone (and one control/reeval.json request first) becomes an evaluation task;
        on the shared queue they all run at once (Mains' chunks first), otherwise one after the other; each task's
        result is persisted the moment it ends. Tasks are not started once the pass ran longer than pass_budget_s
        (default 30 min; at least one) - the rest stays unseen for the next pass."""
        st, c = self.store, self.cfg
        budget = c.get("pass_budget_s", 1800) if budget is None else budget
        st.pull("published", tree=True)
        st.pull("snapshots", tree=True)
        t0 = time.time()
        pool = self.pool()
        events = []
        self._sig = set()
        st.pull("control/reeval.json")
        todo = list((st.read_json("control/reeval.json", {}) or {}).get("items", []))
        is_async = hasattr(self.runner, "gc_queue") and self.runner.is_async()
        qs = (self.runner.evalq_settings() or {}) if is_async and hasattr(self.runner, "evalq_settings") else {}
        interval = float(qs.get("main_refresh_s", 0))
        items = []                                   # (name, spec, m or None (reeval), role)
        if todo:                                     # re-evaluation requests: one per pass, before the queue
            it = todo[0]
            spec = next(sp for sp in c["learners"] if sp["name"] == it["name"])
            items.append((it["name"], spec, dict(path=it["milestone"]), "reeval"))
        # Restore the order of unfinished tasks, including work waiting at a barrier.
        # A late Main never retroactively changes an MX's targets or an LX's sample.
        specs = {sp["name"]:sp for sp in c["learners"]}
        plan = self.s.get("admitted", []) if is_async else []
        if plan:
            for name, m in plan:
                spec = specs[name]
                if m["path"] not in self.s["seen"].get(name, ()):
                    items.append((name, spec, dict(m, _alpha=m.get("_alpha", False)), spec["role"]))
        else:
            pinned = {r.get("item") for r in self.s.get("batches", {}).values()}
            for prio, _, name, spec, m in self.queue():
                if spec["role"] in ("main_exploiter", "league_exploiter"):
                    m = dict(m, _alpha=m["path"] not in pinned and alpha_enabled(c, spec["role"]),
                             _lx_prob=c.get("lx_reset_prob", .25))
                items.append((name, spec, m, spec["role"]))
        l1_keys, mx_keys, promo = [], [], []         # barriers (see class doc)
        tasks, left = [], []

        def finish_reeval(ev):
            st.write_json("control/reeval.json", dict(items=todo[1:]))
            self.s.get("memo", {}).pop(todo[0]["milestone"], None)
            if hasattr(self.runner, "drop_item"):
                self.runner.drop_item(f"reeval:{todo[0]['milestone']}")
            self.persist(pool, ev)
            events.extend(ev)

        def add_task(k, name, spec, m, role):
            prio = self.PRIORITY.get("main" if role == "reeval" else role, 0)
            if role in ("reeval", "main"):
                l1_wait = l1_keys[-1] if l1_keys else None
                l1_key = f"l1:{len(l1_keys)}"
                l1_keys.append(l1_key)
                promo_wait = [key for key, chars in promo if set(chars) & set(spec["chars"])]
                pkey = f"promoted:{k}"
                promo.append((pkey, spec["chars"]))
                if role == "reeval":
                    gen = self._with_signal(self._reevaluate_g(name, m["path"], pool, prio, l1_wait, l1_key,
                                                               promo_wait), [l1_key, pkey])
                    tasks.append((gen, finish_reeval, f"reeval:{m['path']}"))
                    return
                gen = self._process_g(name, spec, m, pool, prio, l1_wait=l1_wait, l1_key=l1_key,
                                      promo_wait=promo_wait)
                gen = self._with_signal(gen, [l1_key, pkey])
            elif role == "main_exploiter":
                key = f"mx:{k}"
                mx_keys.append(key)
                gen = self._with_signal(self._process_g(name, spec, m, pool, prio, wait=list(l1_keys)), [key])
            else:
                gen = self._process_g(name, spec, m, pool, prio, wait=list(l1_keys) + list(mx_keys))
            tasks.append((gen, self._finisher(name, m, pool, events), m["path"]))

        for k, item in enumerate(items):
            add_task(k, *item)
        first_q = 1 if todo else 0                   # the re-evaluation request does not count against the budget
        if is_async:
            self.s["admitted"] = [[name,m] for name,_,m,role in items if role != "reeval"]
            self.save()
            # non-destructive restart: batches of items still pending stay queued (adopted when their task asks for
            # the same games again); batches of items that no longer exist and unknown ones are dropped
            pending = {t[2] for t in tasks}
            keep = [k for k, r in self.s["batches"].items() if r.get("item") in pending]
            plain = {str(p).split("reeval:", 1)[-1] for p in pending}
            for it in [it for it in self.s.get("memo", {}) if it not in plain]:
                self.s["memo"].pop(it)                       # items that no longer exist
            n = self.runner.gc_queue(keep)
            self.runner.used_keys = set()
            if n:
                self.log(json.dumps(dict(event="evalq_gc", objects=n, kept=len(keep))))

        def may_start(k):
            if k > first_q and time.time() - t0 > budget:      # at least one queue item per pass
                left.append(items[k][0])
                return False
            return True
        next_scan = time.monotonic() + interval
        caught_up = set(self.s.get("main_catchup", ()))

        def refresh():
            nonlocal next_scan
            if time.monotonic() < next_scan or (l1_keys and l1_keys[-1] not in self._sig):
                return None
            next_scan = time.monotonic() + interval
            # Bound catch-up to one additional milestone per Main per pass, so a
            # constantly busy league will still rotate MX/LX and manual re-evals.
            busy = {n for n, _ in self.s["admitted"]}
            choice = self._fresh_main(busy | caught_up)
            if choice is None:
                return None
            _, name, spec, fresh = choice
            m = fresh[-1]
            self.mark_seen(name, [x["path"] for x in fresh[:-1]])
            self.s["admitted"].append([name,m])
            caught_up.add(name)
            self.s["main_catchup"] = sorted(caught_up)
            self.save()
            add_task(len(tasks), name, spec, m, "main")
            self.log(json.dumps(dict(event="main_insert", milestone=m["path"], t=time.time())))
            return tasks[-1]

        try:
            self._drive(tasks, may_start, refresh if interval > 0 and budget > 0 else None)
        except Drained:
            self.persist(pool)                       # in-flight batches stay in the queue and the registry
            raise
        if is_async:
            self.s.pop("admitted", None)
            self.s.pop("main_catchup", None)
            self.runner.gc_queue(self.runner.used_keys & set(self.s["batches"]))   # leftovers of this pass
        if left:
            events.append(dict(event="pass_budget", left_for_next=left[0]))
            self.log(json.dumps(events[-1]))
        self.persist(pool)
        return events

    def _with_signal(self, gen, keys):
        """Signal `keys` when gen ends (also on an error, so nothing waits forever)."""
        try:
            return (yield from gen)
        finally:
            for k in keys:
                self._signal(k)

    def _finisher(self, name, m, pool, events):
        def done(ev):
            if "admitted" in self.s:
                self.s["admitted"] = [a for a in self.s["admitted"] if a[1]["path"] != m["path"]]
            self.mark_seen(name, [m["path"]])
            self.s.get("memo", {}).pop(m["path"], None)
            if hasattr(self.runner, "drop_item"):
                self.runner.drop_item(m["path"])
            self.persist(pool, ev)
            events.extend(ev)
        return done

    def _process_g(self, name, spec, m, pool, prio=0, wait=None, l1_wait=None, l1_key=None, promo_wait=None):
        """Evaluate one milestone; returns its events (pool / state changed in place, persisted by the caller)."""
        st, c = self.store, self.cfg
        if wait:
            yield Wait(wait)
        gen = self.s["generation"].get(name, 0)
        if spec["role"] == "main":
            if l1_wait:
                yield Wait(l1_wait)
            ev = yield from self._eval_main_g(name, spec, m, pool, prio)
            if ev["l4"]:
                if m["path"] not in self.s["unhealthy"]:
                    self.s["unhealthy"].append(m["path"])
                if l1_key:
                    self._signal(l1_key)
                return [dict(event="main_unhealthy", learner=name, milestone=m["path"], l4=ev["l4"])]
            single = len(spec["chars"]) == 1
            self.add_entry(pool, name=f"{name}/{Path(m['path']).stem}", path=m["path"], kind="main",
                           owner=name, fixed_char=spec["chars"][0] if single else None,
                           chars=None if single else list(spec["chars"]))
            if l1_key:
                self._signal(l1_key)                 # the next Main's L1 / the exploiters' targets see this one
            best, h2h = yield from self._promote_g(name, spec, m, ev, prio=prio, wait=promo_wait)
            return [dict(event="main_milestone", learner=name, milestone=m["path"], elo=ev["elo"], best_for=best,
                         gate=self.last_gate, h2h=h2h, h2h_mode=getattr(self, "last_h2h_mode", None))]
        alpha = m.get("_alpha", alpha_enabled(c, spec["role"]))
        if spec["role"] in ("main_exploiter", "league_exploiter"):
            # A crash can occur between persisting a freeze and finishing its
            # task. Repair only the signal; never re-freeze or increment twice.
            if m.get("generation", gen) < gen:
                ctl = f"control/{name}.json"
                control = st.read_json(ctl) or {}
                if int(control.get("generation", 0)) < gen:
                    if m["generation"] + 1 == gen:
                        self._restart_signal(name, m, gen)
                return []
            if alpha and (m.get("generation", gen) > gen or m.get("pre_collapse")):
                return [dict(event="exploiter_skipped", learner=name, milestone=m["path"])]
        if spec["role"] == "main_exploiter":
            targets = self._memo(m["path"], "targets", lambda: self._targets(pool))
            if not targets:
                return []
            w, n = yield from self._screened_check_g(m["path"], spec["chars"], [(t, None) for t in targets], prio)
            out = [dict(event="exploiter_check", learner=name, milestone=m["path"], wr=w, games=n, train=m.get("train"))]
            if alpha:
                out[0].update(targets=targets, timeout=bool(m.get("mx_timeout")))
            if w is not None and w >= c["freeze_wr"]:
                self._freeze(pool, name, spec, m)
                restart = not self._already_restarted(name, m)
                if restart:
                    self._reset_exploiter(pool, name, gen, m)
                out.append(dict(event="exploiter_frozen", learner=name, milestone=m["path"], wr=w,
                                restart_generation=gen + 1 if restart else None))
            return out
        cand_all = [e for e in pool["entries"] if e.get("owner") != name]
        # Exclude weak BC anchor entries from LX freeze evaluation (fallback only if pool has nothing else),
        # and sample rivals strictly WITHOUT replacement so no weak rival is counted multiple times.
        cand = [e for e in cand_all if e.get("kind") not in ("anchor", "bc", "bc_anchor") and e.get("name") != "anchor"]
        if not cand:
            cand = cand_all
        rng = self._task_rng("lx_sample", m["path"])
        sample = self._memo(m["path"], "lx_sample",
                            lambda: rng.sample(cand, min(c["lx_rivals"], len(cand))))
        w, n = yield from self._check_vs_g(m["path"], spec["chars"], [(e["path"], entry_chars(e)) for e in sample],
                                           c["exploiter_games"], prio)
        out = [dict(event="league_exploiter_check", learner=name, milestone=m["path"], wr=w)]
        if w is not None and w > c["lx_freeze_wr"]:
            # Stable per successful milestone, including retries after a crash.
            prob = float(m.get("_lx_prob", c.get("lx_reset_prob", .25))) if alpha else 0.
            if not 0 <= prob <= 1:
                raise ValueError("lx_reset_prob must be in [0,1]")
            reset = self._task_rng("lx_reset", name, m["path"]).random() < prob and not self._already_restarted(name, m)
            self._freeze(pool, name, spec, m)
            if reset:
                self._reset_exploiter(pool, name, gen, m)
            out.append(dict(event="league_exploiter_frozen", learner=name, milestone=m["path"], wr=w,
                            restart_generation=gen + 1 if reset else None))
        return out

    def _already_restarted(self, name, m):
        pub = self.store.read_json(f"published/{name}.json", {}) or {}
        match = re.fullmatch(r"g(\d+)r(\d+)_b\d+\.pt", Path(m["path"]).name)
        return bool(m.get("mx_timeout") or (match and pub.get("generation") == int(match[1])
                    and pub.get("restarts", 0) > int(match[2])))

    def _restart_signal(self, name, m, new_gen):
        match = re.fullmatch(r"g(\d+)r(\d+)_b\d+\.pt", Path(m["path"]).name)
        if not match or int(match[1]) + 1 != new_gen:
            raise ValueError(f"invalid restart source: {m['path']}")
        rel = f"control/{name}.json"
        ctl = self.store.read_json(rel, {}) or {}
        if int(ctl.get("generation", 0)) < new_gen:
            expected = dict(generation=int(match[1]), restarts=int(match[2]))
            self.store.write_json(rel, dict(ctl, generation=new_gen, expected=expected))

    def _reset_exploiter(self, pool, name, gen, m):
        self.s["generation"][name] = gen + 1
        self.persist(pool)
        self._restart_signal(name, m, gen + 1)

    def process(self, name, spec, m, pool):
        return self._sync(self._process_g(name, spec, m, pool))

    @staticmethod
    def _targets(pool):
        """Main exploiters target the newest healthy Utsuho / Youmu Main snapshots (what targets.json holds)."""
        tg = []
        for owner in SPECIALIST:
            ms = [e for e in pool["entries"] if e["kind"] == "main" and e.get("owner") == owner]
            if ms:
                tg.append(ms[-1]["path"])
        return tg

    def _publish_targets(self, pool):
        targets = self._targets(pool)
        data = dict(main_exploiter_targets=targets, t=time.time())
        if self.cfg.get("alpha_curriculum"):
            prior = (self.store.read_json("targets.json") or {}).get("mx_history")
            if prior is None:
                # On first adoption the four-slot cap may already have evicted b1.
                # Only re-pin snapshots with a successful Main admission on record.
                prior = list(dict.fromkeys(e["milestone"] for e in (self.store.read_json("eval/events.json") or [])
                                           if e.get("event") == "main_milestone" and e.get("milestone")
                                           and self.store.path(e["milestone"]).is_file()))
            data["mx_history"] = mx_history(targets, pool, prior, self.s.get("unhealthy", []))
        self.store.write_json("targets.json", data)
        self.store.write_json("pool.json", pool)

    def _freeze(self, pool, name, spec, m):
        rel = f"frozen/{name}_{Path(m['path']).stem}.pt"
        dest = self.store.path(rel)
        if dest.is_file():
            import hashlib
            def digest(p):
                with p.open("rb") as f:
                    return hashlib.file_digest(f, "sha256").digest()
            if digest(dest) != digest(self.store.path(m["path"])):
                raise RuntimeError(f"refusing to overwrite frozen milestone: {rel}")
        else:
            self.store.put_file(self.store.path(m["path"]), rel)
        self.add_entry(pool, name=f"{name}/{Path(m['path']).stem}", path=rel, kind="frozen_exploiter", owner=name,
                       fixed_char=None, chars=list(spec["chars"]))
        if rel not in self.s["frozen"]:
            self.s["frozen"].append(rel)

    def run(self, poll=120):
        """Passes forever. No queue purge at start: the first pass adopts the batches of its pending items (see
        step). control/coord.json {"drain": true}: the running pass stops within a tick (~2 s; nothing new is
        submitted, the queued batches stay), state is persisted, the coordinator's own chunks are given back, and it
        stands still until the flag is cleared ({"exit": true}: it exits instead)."""
        self.reconcile()
        if self.cfg.get("alpha_curriculum"):
            self._publish_targets(self.pool())
        if self.cfg.get("diag_blocks") and "anchor_l3" not in self.s:
            self.s["anchor_l3"] = l3_metrics(self._diag(self.store.path(self.cfg["anchor_rel"]))) or {}
            self.save()
        drained = False
        while True:
            drain, leave = self.drain_requested()
            if drain:
                if not drained:
                    self._drain_stop()
                    drained = True
                if leave:
                    return
                time.sleep(5)
                continue
            if drained:
                self.log(json.dumps(dict(event="drain_cleared", t=time.time())))
                drained = False
            try:
                self.step()
            except Drained:
                continue
            t_end = time.time() + poll
            while time.time() < t_end and not self.drain_requested()[0]:
                time.sleep(min(5.0, poll))

    def _drain_stop(self):
        local = getattr(self.runner, "_local", None)
        if local is not None:
            try:
                local.release()                      # its unfinished chunks back to the queue at once
            except Exception as exc:                 # noqa: BLE001
                self.log(json.dumps(dict(event="drain_release_error", error=repr(exc))))
        self.save()
        self.log(json.dumps(dict(event="drained", batches=len(self.s.get("batches", {})), t=time.time())))


# --------------------------------------------------------------------------------------------------------- cli
def csv_ints(s):
    return [int(x) for x in s.split(",") if x != ""]


def init_config(a):
    """config.json of a new league (stored once in the store; every learner / the coordinator reads it)."""
    extra = list(a.train_args)
    if a.alpha_curriculum and (a.mx_max_blocks < 1 or not 0 <= a.lx_reset_prob <= 1):
        raise SystemExit("invalid AlphaStar curriculum: cap >= 1, LX reset probability in [0,1]")
    if extra and extra[0] == "--":
        extra = extra[1:]
    for bad in ("--com-fraction", "--script-com", "--prioritize-com", "--schedule", "--out-dir", "--init-from",
                "--batch-chunks", "--train-threads", "--workers", "--worker-base", "--target", "--opponent-pool",
                "--alpha-exploiter", "--mx-history"):
        if bad in extra:
            raise SystemExit(f"{bad} is the league's to set")
    if a.alpha_curriculum:
        for token in extra:
            if token.split("=", 1)[0] in ("--kl-coef", "--kl-final", "--kl-anchor", "--fresh", "--collapse-role"):
                raise SystemExit(f"cannot override the curriculum launch options: {token}")
    placement = PLACEMENTS[a.vms] if a.placement is None else json.loads(Path(a.placement).read_text())
    learners = default_learners()
    names = {l["name"] for l in learners}
    placed = [n for ls in placement.values() for n in ls]
    if sorted(placed) != sorted(names):
        raise SystemExit(f"placement must place every learner once: {sorted(names)}")
    return dict(
        anchor_rel="anchor/" + Path(a.anchor).name, learners=learners, placement=placement,
        alpha_curriculum=a.alpha_curriculum, mx_max_blocks=a.mx_max_blocks, lx_reset_prob=a.lx_reset_prob,
        coordinator_host="vm1", workers_per_vm=a.workers_per_vm, train_threads=a.train_threads,
        eval_workers=a.eval_workers, eval_worker_base=a.eval_worker_base, rollout_steps=a.rollout_steps,
        block_updates=a.block_updates, batch_chunks=a.batch_chunks, actor_nice=a.actor_nice, lr=a.lr,
        kl_coef=a.kl_coef, kl_final=a.kl_final, entropy=a.entropy, reward_profile=a.reward_profile,
        bc_anchor_frac=a.bc_anchor_frac, lx_anchor_frac=a.lx_anchor_frac, pfsp_hard_frac=a.pfsp_hard_frac,
        mirror_keep=a.mirror_keep, pool_per_lineage=a.pool_per_lineage, freeze_wr=a.freeze_wr,
        pool_min_main_generation=a.pool_min_main_generation, frozen_per_lineage=a.frozen_per_lineage,
        frozen_total_cap=a.frozen_total_cap,
        lx_freeze_wr=a.lx_freeze_wr, lx_rivals=a.lx_rivals, exploiter_games=a.exploiter_games, l1_games=a.l1_games,
        l1_past=a.l1_past, l1_frozen=a.l1_frozen, legacy_pool=[str(Path(p).resolve()) for p in a.legacy_pool],
        script_chars=a.script_chars, com_chars=a.com_chars, l2_script_games=a.l2_script_games,
        l2_legacy_games=a.l2_legacy_games, l2_com_games=a.l2_com_games, diag_blocks=a.diag_blocks,
        diag_clips=a.diag_clips, diag_threads=a.diag_threads, l3_dir_nll_max=a.l3_dir_nll_max,
        l3_k2_dir_nll_max=a.l3_k2_dir_nll_max, gamma=a.gamma, seq_design=a.seq_design, h2h_full_every=a.h2h_full_every,
        l2_com_every=a.l2_com_every, l2_com_spot_games=a.l2_com_spot_games,
        l3_typhoon_max=a.l3_typhoon_max, l2_regress_max=a.l2_regress_max, max_retries=a.max_retries,
        data_root=a.data_root, below_normal=bool(a.below_normal), seed=a.seed, train_args=extra)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="write config.json + the anchor into the store (once)")
    i.add_argument("--store", type=Path, required=True)
    i.add_argument("--remote")
    i.add_argument("--anchor", required=True)
    i.add_argument("--vms", type=int, choices=sorted(PLACEMENTS), default=6)
    i.add_argument("--placement", help="JSON file {vm: [learner, ...]} instead of the --vms default")
    i.add_argument("--workers-per-vm", type=int, default=40)
    i.add_argument("--train-threads", type=int, default=8)
    i.add_argument("--eval-workers", type=int, default=8)
    i.add_argument("--eval-worker-base", type=int, default=100)
    i.add_argument("--rollout-steps", type=int, default=1024)
    i.add_argument("--block-updates", type=int, default=50)
    i.add_argument("--batch-chunks", type=int, default=16)
    i.add_argument("--actor-nice", type=int, default=10)
    i.add_argument("--lr", type=float, default=2e-5)
    i.add_argument("--kl-coef", type=float, default=.08)
    i.add_argument("--kl-final", type=float, default=.03)
    i.add_argument("--entropy", type=float, default=.0005)
    i.add_argument("--reward-profile", default="minimal_v1")
    i.add_argument("--bc-anchor-frac", type=float, default=.15)
    i.add_argument("--lx-anchor-frac", type=float, default=.05)
    i.add_argument("--pfsp-hard-frac", type=float, default=.7)
    i.add_argument("--mirror-keep", type=float, default=.25)
    i.add_argument("--pool-per-lineage", type=int, default=4)
    i.add_argument("--alpha-curriculum", action="store_true", help="opt in to MX ladders and LX partial reset")
    i.add_argument("--mx-max-blocks", type=int, default=12)
    i.add_argument("--lx-reset-prob", type=float, default=.25)
    i.add_argument("--pool-min-main-generation", type=int, default=0)
    i.add_argument("--frozen-per-lineage", type=int, default=2)
    i.add_argument("--frozen-total-cap", type=int, default=14)
    i.add_argument("--freeze-wr", type=float, default=.55)
    i.add_argument("--lx-freeze-wr", type=float, default=.5)
    i.add_argument("--lx-rivals", type=int, default=8)
    i.add_argument("--exploiter-games", type=int, default=40)
    i.add_argument("--l1-games", type=int, default=96)
    i.add_argument("--l1-past", type=int, default=3)
    i.add_argument("--l1-frozen", type=int, default=8)
    i.add_argument("--legacy-pool", nargs="*", default=[])
    i.add_argument("--script-chars", type=csv_ints, default=[5, 15, 18])
    i.add_argument("--com-chars", type=csv_ints, default=[15, 6, 1, 4, 18, 2, 5, 0])
    i.add_argument("--l2-script-games", type=int, default=24)
    i.add_argument("--l2-legacy-games", type=int, default=20)
    i.add_argument("--l2-com-games", type=int, default=12)
    i.add_argument("--diag-blocks")
    i.add_argument("--diag-clips", type=int, default=128)
    i.add_argument("--diag-threads", type=int, default=4)
    i.add_argument("--l3-dir-nll-max", type=float, default=1.05, help="absolute cap of the L3 validation direction NLL")
    i.add_argument("--l3-k2-dir-nll-max", type=float, default=1.10, help="absolute cap of the L3 K2 direction NLL")
    i.add_argument("--gamma", type=float, default=0.997, help="discount of every learner (Mains and exploiters)")
    i.add_argument("--seq-design", choices=("exact", "eps005", "old"), default="exact",
                   help="sequential head-to-head / freeze test (soku_ai.seqtest): exact = 20 + 20 decisions, curtailed")
    i.add_argument("--h2h-full-every", type=int, default=3,
                   help="main_universal: head-to-head of every gated character every N-th evaluation, else signal only")
    i.add_argument("--l2-com-every", type=int, default=3, help="L2 Lunatic COM spot check every N-th evaluation")
    i.add_argument("--l2-com-spot-games", type=int, default=4, help="games of that COM spot check")
    i.add_argument("--l3-typhoon-max", type=float, default=-.10)
    i.add_argument("--l2-regress-max", type=float, default=.05)
    i.add_argument("--max-retries", type=int, default=3)
    i.add_argument("--data-root", default=os.environ.get("SOKU_AI_ROOT", "D:/thsoku/soku-ai"))
    i.add_argument("--below-normal", action=argparse.BooleanOptionalAction)
    i.add_argument("--seed", type=int, default=7)
    i.add_argument("train_args", nargs=argparse.REMAINDER, help="after --: extra train_ppo flags for every learner")
    for name in ("learner", "coordinator"):
        q = sub.add_parser(name)
        q.add_argument("--store", type=Path, required=True)
        q.add_argument("--remote")
        q.add_argument("--work", type=Path, required=True)
        if name == "learner":
            q.add_argument("--name", required=True)
        q.add_argument("--poll", type=float, default=60 if name == "learner" else 120)
    sy = sub.add_parser("sync", help="host-side store <-> bucket mirror of one VM (gcloud storage)")
    sy.add_argument("--store", type=Path, required=True)
    sy.add_argument("--remote", default=DEFAULT_REMOTE)
    sy.add_argument("--host", required=True)
    sy.add_argument("--interval", type=float, default=30)
    sy.add_argument("--once", action="store_true")
    pl = sub.add_parser("plan", help="print the VM placement and the launch commands")
    pl.add_argument("--store", type=Path, required=True)
    pl.add_argument("--remote")
    return p


COORD_FILES = ("pool.json", "targets.json", "coordinator.json", "config.json")
COORD_DIRS = ("control", "eval", "best", "frozen", "anchor", "legacy")   # legacy/: evaluation-only yardsticks


def owned(cfg, host):
    """(files, dirs) of the store this VM writes: its learners' published json + snapshot dirs (+ the coordinator's)."""
    ls = cfg["placement"].get(host, [])
    files = [f"published/{n}.json" for n in ls]
    dirs = [f"snapshots/{n}" for n in ls]
    if host == cfg["coordinator_host"]:
        files += list(COORD_FILES)
        dirs += list(COORD_DIRS)
    return files, dirs


def sync_once(store, remote, cfg, host, tool=("gcloud", "storage")):
    """Push what this VM writes, pull what it needs (rsync never deletes; one writer per file). VM-local hotfix 2."""
    run = lambda args: subprocess.call(list(tool) + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    files, dirs = owned(cfg, host)
    root = Path(store)
    coord = host == cfg["coordinator_host"]
    for d in dirs:
        if (root / d).is_dir():
            run(["rsync", "-r", str(root / d), f"{remote}/{d}"])
    for f in files:
        if (root / f).is_file():
            run(["cp", str(root / f), f"{remote}/{f}"])
    for f in COORD_FILES:
        if f not in files:
            tmp = root / (f + ".pull")              # atomic replace, never a missing file
            if run(["cp", f"{remote}/{f}", str(tmp)]) == 0 and tmp.is_file() and tmp.stat().st_size > 0:
                os.replace(tmp, root / f)
    mine = {Path(f).name for f in files}
    for d in ("snapshots", "frozen", "published", "control", "eval", "best", "anchor"):   # (legacy/: never pulled)
        if d in dirs or (not coord and d in ("snapshots", "eval")):
            continue
        (root / d).mkdir(parents=True, exist_ok=True)
        ex = [f"--exclude=^({'|'.join(n.replace('.', '[.]') for n in mine)})$"] if (d == "published" and mine) else []
        ex += [f"--exclude=^{x.split('/', 1)[1]}/" for x in dirs if x.startswith(d + "/")]
        run(["rsync", "-r", *ex, f"{remote}/{d}", str(root / d)])
    if coord:
        return
    own = tuple(x + "/" for x in dirs if x.startswith("snapshots/"))
    need = set()
    for f, key in (("pool.json", None), ("targets.json", "main_exploiter_targets")):
        try:
            d = json.loads((root / f).read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        paths = [e.get("path", "") for e in d.get("entries", [])] if key is None else list(d.get(key, []))
        if key and any(n.startswith("mx_") for n in cfg["placement"].get(host, [])):
            paths += mx_history(paths, None, d.get("mx_history", []))
        need.update(x for x in paths if x.startswith("snapshots/") and not x.startswith(own))
    for rel in sorted(need):
        dst = root / rel
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".pull")
            if run(["cp", f"{remote}/{rel}", str(tmp)]) == 0 and tmp.is_file():
                os.replace(tmp, dst)
    seen_f = root / ".sync_need.json"
    try:
        seen = json.loads(seen_f.read_text(encoding="utf8"))
    except (OSError, ValueError):
        seen = {}
    now = time.time()
    seen.update({rel: now for rel in need})
    for pt in (root / "snapshots").glob("*/*.pt"):
        rel = pt.relative_to(root).as_posix()
        if rel.startswith(own) or rel in need:
            continue
        if now - seen.setdefault(rel, now) > 3 * 3600:
            pt.unlink(missing_ok=True)
            seen.pop(rel, None)
    seen_f.write_text(json.dumps(seen), encoding="utf8")


def plan_text(cfg, store_dir, remote):
    """Per VM: the host-side bucket mirror (with a remote) and the learner / coordinator processes (local store)."""
    lines = []
    for host, ls in cfg["placement"].items():
        lines.append(f"# {host}: {', '.join(ls)}" + ("  (+ coordinator)" if host == cfg["coordinator_host"] else ""))
        if remote:
            lines.append(f"python scripts/run_v13_league.py sync --store {store_dir} --remote {remote} --host {host}")
        for n in ls:
            lines.append(f"python scripts/run_v13_league.py learner --store {store_dir} --work /data/work --name {n}")
        if host == cfg["coordinator_host"]:
            lines.append(f"python scripts/run_v13_league.py coordinator --store {store_dir} --work /data/work")
    return "\n".join(lines)


def main(argv=None):
    a = parser().parse_args(argv)
    st = Store(a.store, a.remote)
    if a.cmd == "init":
        cfg = init_config(a)
        st.put_file(a.anchor, cfg["anchor_rel"])
        st.write_json("config.json", cfg)
        print(plan_text(cfg, a.store, a.remote))
        return 0
    if a.cmd == "plan":
        st.pull("config.json")
        print(plan_text(st.read_json("config.json"), a.store, a.remote))
        return 0
    if a.cmd == "learner":
        st.pull("config.json")
        cfg = st.read_json("config.json")
        st.pull(cfg["anchor_rel"])
        s = Learner(st, a.name, a.work).run(a.poll)
        return 0 if "ALARM" not in str(s.get("status")) else 3
    if a.cmd == "coordinator":
        Coordinator(st, a.work).run(a.poll)
    if a.cmd == "sync":
        cfg = None
        while True:
            if cfg is None:
                subprocess.call(["gcloud", "storage", "cp", f"{a.remote}/config.json", str(a.store / "config.json")],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                cfg = st.read_json("config.json")
            if cfg is not None:
                sync_once(a.store, a.remote, cfg, a.host)
            if a.once:
                return 0
            time.sleep(a.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
