"""Batched v13 actor inference for PPO rollouts (prototype of the PPO-throughput track, 2026-12-12).

Today every rollout worker is one process with one game and one batch-1 forward per decision (learner + model
opponent: two per frame). Here one *actor group* process hosts T samplers (rollout.Sampler, unchanged, one thread
each, thread-local as rollout already supports) and every v13 forward of those T samplers goes through a hub that
runs ONE batched forward per net and tick: encoder + GRU step + fusion + the autoregressive sampling of
PPOAdapterV13.act (same distribution: intent over the valid set, direction / hold at the temperature, Bernoulli
buttons on direct intents, the B-or-C softmax on skill intents, nothing on dashes), Gumbel-max / uniform noise
instead of torch.multinomial.

Nothing in rollout.py / train_ppo.py / ppo_v13.py is edited; `install()` patches, inside the actor-group process:
  rollout.load_policy          -> v13 checkpoints come back as a BatchedNet proxy (shared per path in the process)
  ppo_v13.V13Side.step         -> tags the opponent side's request (its sampling temperature: 1.0 PPO, 0.6 BC)
  HeadlessBattleEnv.reset      -> a sampler thread booting a game does not hold the batch back
and tools/train_ppo_batched.py swaps train_ppo's per-worker ProcessPoolExecutor(1) for VirtualPool slots of the
actor groups (same submit(collect / close_slot / pause_standby / resume_standby) protocol).

Flush rule: a net's pending requests run as one batch as soon as every registered sampler thread is waiting for a
batch or booting a game (env.reset), or when the oldest request has waited max_wait (default 50 ms).
"""
from __future__ import annotations

import os
import threading
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from .model_v12 import SKILL_INTENTS_V12, V12_INTENT_INDICES

_VALID = torch.full((9,), float("-inf"))
_VALID[list(V12_INTENT_INDICES)] = 0.0
_SKILL = torch.zeros(9, dtype=torch.bool)
_SKILL[list(SKILL_INTENTS_V12)] = True
_BITW = (1 << torch.arange(6)).to(torch.float32)


class BatchedStep(torch.nn.Module):
    """One decision for B rows: PPOAdapterV13 encode_actor + actor_step + act, batched. Inputs flat [B, FLAT_DIM]
    (ppo_v13.pack), h [B, d], u [B, 30] uniform noise, temperature [B, 1]. Returns h', (intent, dir, packed, hold)
    and the raw heads at the sampled prefix (dir 9, btn 6, intent 9, hold 4) = PPOAdapterV13.ar_heads."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, flat, h, u, temp):
        net = self.net
        enc = net.encode_actor(flat)
        hn = net.gru(enc[:, :net.gru_in].float(), h)
        feat = net.policy_features(enc, hn)
        g = -torch.log(-torch.log(u.clamp(1e-9, 1 - 1e-7)))
        il = net.intent_logits(feat).float()
        intent = (il + _VALID.to(il.device) + g[:, 0:9]).argmax(-1)
        direct = intent == 0
        dl = net.dir_logits(feat).float()
        d = torch.where(direct, (dl / temp + g[:, 9:18]).argmax(-1), torch.zeros_like(intent))
        bl = net.btn_logits(feat, intent, d).float()
        b_direct = (u[:, 18:24] < torch.sigmoid(bl)).float()
        trig = (bl[:, 1:3] + g[:, 24:26]).argmax(-1)
        b_skill = F.one_hot(trig + 1, 6).float()
        skill = _SKILL.to(intent.device)[intent]
        bits = torch.where(skill[:, None], b_skill, torch.where(direct[:, None], b_direct, torch.zeros_like(b_direct)))
        hl = net.hold_logits(feat, d, bits.to(feat.dtype)).float()
        hold = torch.where(direct, (hl / temp + g[:, 26:30]).argmax(-1), torch.zeros_like(intent))
        packed = (bits * _BITW.to(bits.device)).sum(-1).long()
        return hn, intent, d, packed, hold, dl, bl, il, hl, feat


class _Req:
    __slots__ = ("flat", "h", "temp", "done", "out", "t0")

    def __init__(self, flat, h, temp):
        self.flat, self.h, self.temp = flat, h, temp
        self.done, self.out, self.t0 = False, None, time.perf_counter()


class Hub:
    """Collects the per-thread requests of each net and runs them as batches (see module doc for the flush rule).

    No batcher thread: a waiting sampler thread that finds the flush condition true runs the batches itself. When
    every sampler is waiting nobody else wants the GIL, so the forward does not queue behind feature building for
    the GIL (a separate batcher thread lost ~half its time to GIL hand-offs on the c3 test box)."""

    def __init__(self, max_wait=0.05, bf16=False, threads=1, jit=True):
        self.cv = threading.Condition()
        self.running = 0                 # registered sampler threads executing Python right now
        self.pending = {}                # BatchedNet -> [_Req]
        self.busy = False                # a thread is running batches
        self.max_wait = float(max_wait)
        self.bf16 = bool(bf16)
        self.threads = int(threads)
        self.jit = bool(jit)
        self.gen = torch.Generator().manual_seed(int.from_bytes(os.urandom(4), "little"))
        self.stats = dict(batches=0, rows=0, fwd_s=0.0, wait_s=0.0, timeouts=0, fallback_act=0, max_batch=0)
        self._local = threading.local()

    # -- thread bookkeeping
    def registered(self):
        return getattr(self._local, "reg", False)

    def register(self):
        self._local.reg = True
        with self.cv:
            self.running += 1

    def unregister(self):
        with self.cv:
            self.running -= 1
            self.cv.notify_all()
        self._local.reg = False

    def blocked(self):
        """Context: this registered thread is blocked outside Python (game boot)."""
        hub = self

        class _B:
            def __enter__(self_):
                if hub.registered():
                    with hub.cv:
                        hub.running -= 1
                        hub.cv.notify_all()

            def __exit__(self_, *exc):
                if hub.registered():
                    with hub.cv:
                        hub.running += 1
        return _B()

    # -- requests
    def _due(self):
        """(flush now?, seconds until the oldest request times out); call with cv held."""
        if not self.pending or self.busy:
            return False, None
        if self.running <= 0:
            return True, None
        oldest = min(r.t0 for rs in self.pending.values() for r in rs)
        left = self.max_wait - (time.perf_counter() - oldest)
        if left <= 0:
            self.stats["timeouts"] += 1
            return True, None
        return False, left

    def run(self, bnet, flat, h, temp):
        req = _Req(flat, h, temp)
        reg = self.registered()
        with self.cv:
            self.pending.setdefault(bnet, []).append(req)
            if reg:
                self.running -= 1
            while not req.done:
                due, left = self._due()
                if due:
                    work, self.pending, self.busy = self.pending, {}, True
                    self.cv.release()
                    try:
                        self._run_batches(work)
                    finally:
                        self.cv.acquire()
                        self.busy = False
                        self.cv.notify_all()
                else:
                    self.cv.wait(left if left is not None else (self.max_wait if self.pending else None))
            if reg:
                self.running += 1
        if isinstance(req.out, BaseException):
            raise req.out
        return req.out

    def _run_batches(self, work):
        if self.threads > 1:
            torch.set_num_threads(self.threads)
        try:
            for bnet, reqs in work.items():
                t0 = time.perf_counter()
                try:
                    outs = bnet._forward(reqs, self.gen, self.bf16)
                except BaseException as exc:     # every waiter gets the error
                    traceback.print_exc()
                    outs = [exc] * len(reqs)
                dt = time.perf_counter() - t0
                s = self.stats
                s["batches"] += 1
                s["rows"] += len(reqs)
                s["fwd_s"] += dt
                s["max_batch"] = max(s["max_batch"], len(reqs))
                s["wait_s"] += sum(t0 - r.t0 for r in reqs)
                for r, o in zip(reqs, outs):
                    r.out, r.done = o, True
        finally:
            if self.threads > 1:
                torch.set_num_threads(1)


class _Enc:
    __slots__ = ("flat",)

    def __init__(self, flat):
        self.flat = flat


class _Feat:
    """The head features of one row plus the action already sampled for it at temperature `temp`."""
    __slots__ = ("row", "temp")

    def __init__(self, row, temp):
        self.row, self.temp = row, temp


class _Row:
    __slots__ = ("h", "ego", "heads", "feat", "temp")


class BatchedNet:
    """Stands in for a PPOAdapterV13 in rollout.Sampler: encode_actor is lazy, actor_step submits the row to the hub
    (blocking until its batch ran) and act returns the action sampled in that batch."""

    def __init__(self, net, ck, hub):
        self._net, self._hub = net, hub
        self._step = BatchedStep(net).eval()
        self._opp_temp = 1.0 if "training" in ck else 0.6     # policy.opponent_temperature / InferenceSpec
        self._d = net.cfg["d"]
        self._jit = None                    # traced + frozen BatchedStep (one trace serves every batch size)

    def __getattr__(self, name):            # everything else (feature_version, input_delay, gru, ...) as the net
        return getattr(self._net, name)

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    # -- the PPOAdapterV13 surface rollout / V13Side use
    def encode_actor(self, cols):
        c = cols[0] if isinstance(cols, (list, tuple)) else cols
        return _Enc(c)

    def actor_step(self, enc, elo=None, style=None, h=None, aggression=None, prev_action=None, _temp=1.0):
        if not isinstance(enc, _Enc):
            return self._net.actor_step(enc, elo, style, h, aggression, prev_action)
        flat = enc.flat.numpy() if torch.is_tensor(enc.flat) else np.asarray(enc.flat, np.float32)
        r = self._hub.run(self, flat, h, _temp)
        return r.h, _Feat(r, _temp)

    def act(self, feat, face, temperature=1.0, greedy=False):
        from .policy import direction_world
        if isinstance(feat, _Feat):
            r = feat.row
            if not greedy and float(temperature) == float(feat.temp):
                d, packed, intent, hold = r.ego
                return r.ego, (direction_world(d, face), packed, intent, hold), r.heads
            self._hub.stats["fallback_act"] += 1
            feat = r.feat
        return self._net.act(feat, face, temperature=temperature, greedy=greedy)

    # -- runs in the hub thread
    @torch.no_grad()
    def _forward(self, reqs, gen, bf16):
        B = len(reqs)
        flat_np = np.concatenate([r.flat for r in reqs], 0)
        _maybe_dump(flat_np)
        flat = torch.from_numpy(flat_np)
        z = None
        hs = []
        for r in reqs:
            if r.h is None:
                z = torch.zeros(1, self._d) if z is None else z
                hs.append(z)
            else:
                hs.append(r.h.reshape(1, -1).float())
        h = torch.cat(hs, 0)
        temp = torch.tensor([[r.temp] for r in reqs], dtype=torch.float32)
        u = torch.rand(B, 30, generator=gen)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            if self._jit is None and self._hub.jit:
                try:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        self._jit = torch.jit.freeze(torch.jit.trace(self._step, (flat, h, u, temp),
                                                                     check_trace=False).eval())
                except Exception:
                    traceback.print_exc()
                    self._hub.jit = False
            fn = self._jit if self._jit is not None else self._step
            hn, intent, d, packed, hold, dl, bl, il, hl, feat = fn(flat, h, u, temp)
        hn = hn.float()
        dl, bl, il, hl = dl.float(), bl.float(), il.float(), hl.float()
        rows = torch.stack((d, packed, intent, hold), 1).tolist()
        out = []
        for i in range(B):
            o = _Row()
            o.h = hn[i:i + 1].clone()
            o.ego = tuple(rows[i])
            o.heads = (dl[i:i + 1], bl[i:i + 1], il[i:i + 1], hl[i:i + 1])
            o.feat = feat[i:i + 1].float()
            o.temp = reqs[i].temp
            out.append(o)
        return out


_DUMP = []


def _maybe_dump(flat):
    """SOKU_DUMP_FLAT=<file.npy>: keep the first 2048 real actor rows (for tools/bench_ppo_v13.py forward timing)."""
    path = os.environ.get("SOKU_DUMP_FLAT")
    if not path or _DUMP is None:
        return
    _DUMP.append(flat.copy())
    if sum(len(x) for x in _DUMP) >= 2048:
        np.save(path, np.concatenate(_DUMP)[:2048])
        _DUMP.clear()
        os.environ.pop("SOKU_DUMP_FLAT", None)


# ------------------------------------------------------------------------------------------------- installation
_HUB = None
_NETS = {}
_NETS_LOCK = threading.Lock()


def hub():
    return _HUB


def install(max_wait=0.05, bf16=False, threads=1, jit=True):
    """Patch rollout / ppo_v13 / env inside this (actor-group) process. Idempotent."""
    global _HUB
    if _HUB is not None:
        return _HUB
    from . import env as E
    from . import ppo_v13, rollout
    _HUB = Hub(max_wait=max_wait, bf16=bf16, threads=threads, jit=jit)
    real_load = rollout.load_policy

    def load_policy(path):
        key = str(path)
        with _NETS_LOCK:
            hit = _NETS.get(key)
            if hit is not None:
                return hit
        net, w, ck = real_load(path)
        if getattr(net, "feature_version", 0) >= 13:
            net.requires_grad_(False)
            net = BatchedNet(net, ck, _HUB)
        with _NETS_LOCK:
            if len(_NETS) > 64:              # stale behaviour files / old snapshots
                for k in list(_NETS)[:16]:
                    del _NETS[k]
            _NETS.setdefault(key, (net, w, ck))
            return _NETS[key]

    rollout.load_policy = load_policy

    def side_step(self, env, info, h):
        fa = self.features(env, info)
        enc = self.net.encode_actor([torch.from_numpy(fa)])
        if isinstance(self.net, BatchedNet):
            return self.net.actor_step(enc, h=h, _temp=self.net._opp_temp)
        return self.net.actor_step(enc, h=h)

    ppo_v13.V13Side.step = side_step

    real_step, real_reset = E.HeadlessBattleEnv.step, E.HeadlessBattleEnv.reset

    def reset(self, **kw):
        with _HUB.blocked():
            return real_reset(self, **kw)

    # A thread inside env.step stays 'running': its game frame comes back within a few ms and the batch should
    # wait for it (flushing whenever every thread is blocked in the socket gives batches of 1-2 rows); only a game
    # boot (reset, seconds) takes a thread out of the count. max_wait bounds the wait either way.
    E.HeadlessBattleEnv.reset = reset
    allow_wide_worker_ids()
    return _HUB


def allow_wide_worker_ids(limit=128):
    """HeadlessBattleEnv refuses worker ids >= 64; more than 64 games per machine need ids up to `limit` (port
    17200 + id, tree runtime_headless_worker<id>)."""
    from . import env as E
    real_init = E.HeadlessBattleEnv.__init__
    if getattr(real_init, "_wide", False):
        return

    def __init__(self, *a, worker=0, port=None, **kw):
        if 64 <= worker < limit:
            real_init(self, *a, worker=0, port=17200 + worker if port is None else port, **kw)
            self.worker = worker
        else:
            real_init(self, *a, worker=worker, port=port, **kw)
    __init__._wide = True
    E.HeadlessBattleEnv.__init__ = __init__


# ------------------------------------------------------------------------------------------- actor-group process
def group_main(conns, cfg):
    """Entry of one actor-group process: one thread per slot connection, each owning a rollout.Sampler."""
    import sys
    torch.set_num_threads(1)
    sys.setswitchinterval(cfg.get("switch_interval", 0.0005))   # GIL hand-off latency between sampler threads
    if cfg.get("nice") and hasattr(os, "nice"):
        os.nice(int(cfg["nice"]))      # actors yield to the learner's threads (async sampling fills the idle CPU)
    hub_ = install(max_wait=cfg.get("max_wait", 0.05), bf16=cfg.get("bf16", False), threads=cfg.get("threads", 1),
                   jit=cfg.get("jit", True))

    def slot(conn):
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                return
            if msg is None:
                return
            fn, args = msg
            hub_.register()
            try:
                res = ("ok", fn(*args))
            except BaseException as exc:
                traceback.print_exc()
                try:
                    import pickle
                    pickle.dumps(exc)
                    res = ("err", exc)
                except Exception:
                    res = ("err", RuntimeError(repr(exc)))
            finally:
                hub_.unregister()
            if fn.__name__ == "collect" and cfg.get("stats"):
                s = dict(hub_.stats)
                print(f"[batched-actor] pid={os.getpid()} {s}", file=sys.stderr, flush=True)
            try:
                conn.send(res)
            except (BrokenPipeError, EOFError, OSError):
                return

    threads = [threading.Thread(target=slot, args=(c,), name=f"slot{i}") for i, c in enumerate(conns)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


class VirtualPool:
    """ProcessPoolExecutor(1)-compatible handle of one sampler slot inside an actor-group process."""

    def __init__(self, conn, initializer=None, initargs=()):
        from concurrent.futures import Future
        self._Future = Future
        self.conn = conn
        self.lock = threading.Lock()
        self.queue = []
        self.closed = False
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        if initializer is not None:
            self.submit(initializer, *initargs)

    def _read(self):
        while True:
            try:
                kind, val = self.conn.recv()
            except (EOFError, OSError):
                with self.lock:
                    q, self.queue = self.queue, []
                for f in q:
                    f.set_exception(RuntimeError("actor group process died"))
                return
            with self.lock:
                f = self.queue.pop(0)
            (f.set_result if kind == "ok" else f.set_exception)(val)

    def submit(self, fn, *args):
        f = self._Future()
        with self.lock:
            if self.closed:
                raise RuntimeError("pool closed")
            self.queue.append(f)
            self.conn.send((fn, args))
        return f

    def shutdown(self, wait=True, cancel_futures=False):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        try:
            self.conn.send(None)
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()
        return False


class GroupFactory:
    """Callable used in place of train_ppo.ProcessPoolExecutor: slot k lives in actor group k // group_size."""

    def __init__(self, n_slots, group_size, cfg):
        import multiprocessing as mp
        self.ctx = mp.get_context("spawn")
        self.n, self.gs, self.cfg = int(n_slots), int(group_size), dict(cfg)
        self.k = 0
        self.groups = []
        self.parent_conns = []

    def _start_group(self, first):
        size = min(self.gs, self.n - first)
        pairs = [self.ctx.Pipe() for _ in range(size)]
        p = self.ctx.Process(target=group_main, args=([c for _, c in pairs], self.cfg), daemon=False)
        p.start()
        for _, c in pairs:
            c.close()
        self.groups.append(p)
        self.parent_conns.extend(pc for pc, _ in pairs)

    def __call__(self, max_workers=1, initializer=None, initargs=()):
        k = self.k
        self.k += 1
        if k >= len(self.parent_conns):
            self._start_group(k)
        return VirtualPool(self.parent_conns[k], initializer, initargs)
