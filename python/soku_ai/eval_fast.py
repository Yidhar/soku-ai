"""Fast v13 decisions for evaluation games (soku_ai.evaluation, soku_ai.eval_service; plan of 2026-12-12).

The evaluation ran every v13 decision eagerly in fp32 at batch 1: encode_actor + actor_step + PPOAdapterV13.act, which
also computes the teacher-forced heads (ar_heads) only PPO needs. Here one decision is ONE traced + frozen graph
(batched_actor_v13.BatchedStep: encoder, GRU step, fusion and the autoregressive Gumbel-max / uniform sampling) and,
with a HubDecider, the decisions of every game thread of a process that use the same net run as one batch.

Sampling = PPOAdapterV13.act's distribution: intent over the valid set (no temperature), direction and hold at the
side's temperature, Bernoulli buttons on direct intents, the B-or-C softmax on skill intents, nothing on dashes.
Each decision takes explicit uniforms u [1, 30] from its own per-game, per-side torch.Generator (seeded from the
chunk seed + job index), so a game's actions never depend on which other games share its batch, and the same seed
replays the same actions with either decider.

  FusedDecider   batch 1 per decision (one game thread per process)
  HubDecider     cross-thread batches per net (several game threads per process); flush when every registered
                 thread waits for its decisions (or boots a game), or after max_wait
"""
from __future__ import annotations

import threading
import time
import traceback
import warnings
import weakref
from contextlib import nullcontext

import numpy as np
import torch

__all__ = ["FrozenSteps", "FusedDecider", "HubDecider", "Request", "side_generator", "reference_decision"]


class FrozenSteps:
    """The traced + frozen BatchedStep of each net (per bf16 flag), built once per net object and process."""

    def __init__(self):
        self._steps = weakref.WeakKeyDictionary()
        self._lock = threading.Lock()

    def get(self, net, example, bf16=False):
        per = self._steps.get(net)
        if per is not None and bf16 in per:
            return per[bf16]
        with self._lock:
            per = self._steps.setdefault(net, {})
            if bf16 not in per:
                from .batched_actor_v13 import BatchedStep
                step = BatchedStep(net).eval()
                with torch.no_grad(), warnings.catch_warnings(), \
                        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(bf16)):
                    warnings.simplefilter("ignore")
                    per[bf16] = torch.jit.freeze(torch.jit.trace(step, example, check_trace=False).eval())
            return per[bf16]

    def run(self, net, flat, h, u, temp, bf16=False):
        """flat [B, FLAT_DIM] float32, h [B, d], u [B, 30], temp [B, 1] -> (h', intent, dir, packed, hold, heads...)."""
        step = self.get(net, (flat, h, u, temp), bf16)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(bf16)):
            out = step(flat, h, u, temp)
        return out


STEPS = FrozenSteps()


class NetCache:
    """load_policy with a per-process LRU (key: path, size, mtime): a resident evaluator loads (and traces) a
    checkpoint once, and the game threads playing it share ONE net object, so a HubDecider can batch them."""

    def __init__(self, max_nets=8, loader=None):
        from collections import OrderedDict
        self.max_nets = int(max_nets)
        self.loader = loader
        self.lock = threading.Lock()
        self.items = OrderedDict()
        self.loads = 0

    def __call__(self, path):
        import os
        st = os.stat(path)
        key = (os.path.abspath(str(path)), st.st_size, st.st_mtime_ns)
        with self.lock:
            hit = self.items.get(key)
            if hit is not None:
                self.items.move_to_end(key)
                return hit
            if self.loader is None:
                from .policy import load_policy
                self.loader = load_policy
            net, w, ck = self.loader(str(path))
            if hasattr(net, "requires_grad_"):
                net.requires_grad_(False)
            self.items[key] = (net, w, ck)
            self.loads += 1
            while len(self.items) > self.max_nets:
                self.items.popitem(last=False)
            return self.items[key]


def side_generator(seed, index, side):
    """The uniform stream of one side of one game: deterministic in (chunk seed, job index, side)."""
    return torch.Generator().manual_seed((int(seed) + int(index)) * 2 + int(side))


class Request:
    """One v13 decision: net, packed features [1, FLAT_DIM] (ppo_v13.pack), GRU state (None = round start),
    direction / hold temperature, and the side's uniform generator."""
    __slots__ = ("net", "flat", "h", "temp", "u", "out", "done", "t0")

    def __init__(self, net, flat, h, temp, gen):
        self.net = net
        self.flat = np.ascontiguousarray(flat, np.float32).reshape(1, -1)
        self.h = h
        self.temp = float(temp)
        self.u = torch.rand(1, 30, generator=gen)
        self.out, self.done, self.t0 = None, False, time.perf_counter()


def _stack(reqs):
    d = reqs[0].net.cfg["d"]
    flat = torch.from_numpy(np.concatenate([r.flat for r in reqs], 0))
    h = torch.cat([torch.zeros(1, d) if r.h is None else r.h.reshape(1, -1).float() for r in reqs], 0)
    u = torch.cat([r.u for r in reqs], 0)
    temp = torch.tensor([[r.temp] for r in reqs], dtype=torch.float32)
    return flat, h, u, temp


def _rows(reqs, out):
    hn, intent, d, packed, hold = out[:5]
    hn = hn.float()
    acts = torch.stack((d, packed, intent, hold), 1).tolist()
    return [(hn[i:i + 1].clone(), tuple(int(v) for v in acts[i])) for i in range(len(reqs))]


class FusedDecider:
    """Batch 1 per decision, in the calling thread (one game per process)."""

    def __init__(self, bf16=False, steps=None):
        self.bf16 = bool(bf16)
        self.steps = steps or STEPS
        self.stats = dict(batches=0, rows=0, fwd_s=0.0)

    def blocked(self):
        return nullcontext()

    def register(self):
        pass

    def unregister(self):
        pass

    def decide(self, reqs):
        """-> [(h', ego (dir, packed, intent, hold))] in request order."""
        out = []
        for r in reqs:
            t0 = time.perf_counter()
            res = self.steps.run(r.net, *_stack([r]), bf16=self.bf16)
            out += _rows([r], res)
            self.stats["batches"] += 1
            self.stats["rows"] += 1
            self.stats["fwd_s"] += time.perf_counter() - t0
        return out


class HubDecider:
    """Cross-thread batching (the flush rule of batched_actor_v13.Hub): a thread hands in all decisions of its frame
    (both sides of its game) and waits; a waiting thread that finds every registered thread waiting or booting a game
    (or the oldest request older than max_wait) runs the pending requests as one batch per net."""

    def __init__(self, max_wait=0.05, bf16=False, threads=1, steps=None):
        self.cv = threading.Condition()
        self.running = 0
        self.pending = []
        self.busy = False
        self.max_wait = float(max_wait)
        self.bf16 = bool(bf16)
        self.threads = int(threads)
        self.steps = steps or STEPS
        self._local = threading.local()
        self.stats = dict(batches=0, rows=0, fwd_s=0.0, timeouts=0, max_batch=0)

    def registered(self):
        return getattr(self._local, "reg", False)

    def register(self):
        if self.registered():
            return
        self._local.reg = True
        with self.cv:
            self.running += 1

    def unregister(self):
        if not self.registered():
            return
        self._local.reg = False
        with self.cv:
            self.running -= 1
            self.cv.notify_all()

    def blocked(self):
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

    def _due(self):
        if not self.pending or self.busy:
            return False, None
        if self.running <= 0:
            return True, None
        left = self.max_wait - (time.perf_counter() - min(r.t0 for r in self.pending))
        if left <= 0:
            self.stats["timeouts"] += 1
            return True, None
        return False, left

    def decide(self, reqs):
        reg = self.registered()
        with self.cv:
            self.pending.extend(reqs)
            if reg:
                self.running -= 1
            try:
                while not all(r.done for r in reqs):
                    due, left = self._due()
                    if due:
                        work, self.pending, self.busy = self.pending, [], True
                        self.cv.release()
                        try:
                            self._run(work)
                        finally:
                            self.cv.acquire()
                            self.busy = False
                            self.cv.notify_all()
                    else:
                        self.cv.wait(left if left is not None else self.max_wait)
            finally:
                if reg:
                    self.running += 1
        out = []
        for r in reqs:
            if isinstance(r.out, BaseException):
                raise r.out
            out.append(r.out)
        return out

    def _run(self, work):
        if self.threads > 1:
            torch.set_num_threads(self.threads)
        try:
            groups = {}
            for r in work:
                groups.setdefault(id(r.net), []).append(r)
            for reqs in groups.values():
                t0 = time.perf_counter()
                try:
                    outs = _rows(reqs, self.steps.run(reqs[0].net, *_stack(reqs), bf16=self.bf16))
                except BaseException as exc:      # every waiter of this batch gets the error
                    traceback.print_exc()
                    outs = [exc] * len(reqs)
                s = self.stats
                s["batches"] += 1
                s["rows"] += len(reqs)
                s["fwd_s"] += time.perf_counter() - t0
                s["max_batch"] = max(s["max_batch"], len(reqs))
                for r, o in zip(reqs, outs):
                    r.out, r.done = o, True
        finally:
            if self.threads > 1:
                torch.set_num_threads(1)


@torch.no_grad()
def reference_decision(net, flat, h, u, temp):
    """The eager reference of one decision with given uniforms: encode_actor + actor_step (the old evaluation path)
    and the same Gumbel-max / uniform rules on the eager logits. -> (h', ego, (dir, btn, intent, hold logits))."""
    from .batched_actor_v13 import _BITW, _SKILL, _VALID
    import torch.nn.functional as F
    enc = net.encode_actor([torch.from_numpy(np.ascontiguousarray(flat, np.float32).reshape(1, -1))])
    hn, feat = net.actor_step(enc, h=h)
    g = -torch.log(-torch.log(u.clamp(1e-9, 1 - 1e-7)))
    il = net.intent_logits(feat).float()
    intent = (il + _VALID + g[:, 0:9]).argmax(-1)
    direct = intent == 0
    dl = net.dir_logits(feat).float()
    d = torch.where(direct, (dl / temp + g[:, 9:18]).argmax(-1), torch.zeros_like(intent))
    bl = net.btn_logits(feat, intent, d).float()
    b_direct = (u[:, 18:24] < torch.sigmoid(bl)).float()
    b_skill = F.one_hot((bl[:, 1:3] + g[:, 24:26]).argmax(-1) + 1, 6).float()
    bits = torch.where(_SKILL[intent][:, None], b_skill, torch.where(direct[:, None], b_direct, torch.zeros_like(b_direct)))
    hl = net.hold_logits(feat, d, bits.to(feat.dtype)).float()
    hold = torch.where(direct, (hl / temp + g[:, 26:30]).argmax(-1), torch.zeros_like(intent))
    packed = (bits * _BITW).sum(-1).long()
    return hn, (int(d[0]), int(packed[0]), int(intent[0]), int(hold[0])), (dl, bl, il, hl)
