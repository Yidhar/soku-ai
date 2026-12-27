"""V15 behaviour cloning on the files of bc_data_v15.

Each batch column walks through whole matches of ONE own character in chunks; memories are carried from chunk to
chunk and cleared at a new match. The policy loss is the log-likelihood of the player's whole answer at every
decision, without any re-weighting of rare answers, so the network's own rates stay the player's rates.

  loss = policy + belief * (tactics, position, soon, get-up) + contact * (next contact, chase, swing)

One card:      python -m soku_ai.bc_v15 DATA OUT --device cuda --bf16 --batch 256 --epochs 5
Several cards: python -m torch.distributed.run --standalone --nproc-per-node 5 -m soku_ai.bc_v15 DATA OUT --batch 1280 ..

--batch counts the columns of all cards together, so what is learned does not depend on the number of cards.
OUT/epoch1.pt, epoch2.pt, .. are kept for good; OUT/latest.pt is where --resume goes on, at the very row it stopped.
--init FILE starts a new run from the weights of a finished one (also of v15.net.1) with a fresh optimiser.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import gc
import json
import math
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import queue
import time
import traceback
import warnings

import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F

warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk")
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

from . import bc_data_v15 as D
from . import features_v15 as FV
from . import keys_v15 as KEYS
from . import model_v15 as M

W_BELIEF, W_CONTACT = 0.5, 0.1
TERMS = ("prefix", "finish", "stick", "chord", "hold")
# Rare events count this many times in the loss of the `soon` heads. The same factor is taken off the logit again
# (rare_loss), so what the head gives remains the true probability.
RARE = dict(zip(M.SOON, (1.0, 8.0, 1.0, 200.0, 100.0, 20.0, 500.0)))
_IDX_SLOW_STEP = FV.FLAGS.index("slow_step")
_IDX_KIT_CHANGED = FV.FLAGS.index("kit_changed")
_IDX_ROUND_START = FV.FLAGS.index("round_start")
_NP_TO_TORCH_DTYPE = {
    np.dtype("bool"): torch.bool,
    np.dtype("int8"): torch.int8,
    np.dtype("uint8"): torch.uint8,
    np.dtype("int16"): torch.int16,
    np.dtype("uint16"): torch.uint16,
    np.dtype("int32"): torch.int32,
    np.dtype("int64"): torch.int64,
    np.dtype("float16"): torch.float16,
    np.dtype("float32"): torch.float32,
    np.dtype("float64"): torch.float64,
}
_CONST_CACHE: dict[tuple, tuple] = {}


def _belief_consts(device):
    key = (device.type, device.index)
    got = _CONST_CACHE.get(key)
    if got is None:
        ex = torch.tensor(M.X_EDGES, dtype=torch.float32, device=device)
        ey = torch.tensor(M.Y_EDGES, dtype=torch.float32, device=device)
        w = torch.tensor([RARE[k] for k in M.SOON], dtype=torch.float32, device=device)
        got = (ex, ey, w)
        _CONST_CACHE[key] = got
    return got


# ------------------------------------------------------------------ data
def seats(directory):
    """(training, held-out) seats of one generated directory, or of all generated directories inside this one."""
    lists = sorted([*Path(directory).glob("seats.jsonl"), *Path(directory).glob("*/seats.jsonl")])
    if not lists:
        raise FileNotFoundError(f"no seats.jsonl in {directory}")
    rows = {}
    for f in lists:
        for q in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if "error" not in q:
                rows[q["file"]] = {**q, "path": str(f.parent/q["file"])}
    train, val = [], []
    for q in sorted(rows.values(), key=lambda q: q["file"]):
        (val if D.held_out(q["match"], (q.get("pid"), q.get("foe_pid"))) else train).append(q)
    return train, val


class Column:
    """Goes through its files again and again, in a new order each time. `skip` rows were used by an earlier run."""

    def __init__(self, files, rng, loader, skip=0):
        self.files, self.loader, self.order = files, loader, self._order(files, rng)
        q = next(self.order)
        self.at = int(rng.integers(0, q["rows"]))+skip                     # columns out of step
        while self.at > q["rows"]:                                         # exactly at the end: take() opens the next
            self.at -= q["rows"]
            q = next(self.order)
        self.seat, self.next = self._load(q), self._load(next(self.order))

    @staticmethod
    def _order(files, rng):
        while True:
            yield from [files[i] for i in rng.permutation(len(files))]

    def _load(self, q):
        return self.loader.submit(D.Seat, q["path"])

    def take(self, t):
        """t rows: compact inputs piece by piece, targets, and the rows where another match begins"""
        parts, new, got = [], [], 0
        while got < t:
            seat = self.seat.result()
            if self.at >= seat.n:
                self.seat, self.next, self.at = self.next, self._load(next(self.order)), 0
                new.append(got)
                continue
            a, b = self.at, min(seat.n, self.at+t-got)
            parts.append((seat.compact(a, b), seat.targets(a, b)))
            self.at, got = b, got+b-a
        flag = np.zeros(t, bool)
        if new:
            flag[new] = True
        if len(parts) == 1:
            return [parts[0][0]], parts[0][1], flag
        return [p[0] for p in parts], {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}, flag


def shares(files, batch):
    """{character: columns}, as close to their share of the recorded rows as whole columns allow, at least one each.
    No character counts more than its recordings do."""
    rows = {}
    for q in files:
        rows[q["char"]] = rows.get(q["char"], 0)+q["rows"]
    if batch < len(rows):
        raise ValueError(f"{len(rows)} characters need a batch of at least {len(rows)} columns")
    out = dict.fromkeys(sorted(rows), 1)
    for _ in range(batch-len(rows)):
        out[max(out, key=lambda c: rows[c]/(out[c]+0.5))] += 1
    return out


class Stream:
    """Batches (compact inputs, targets [T, B, ...], new_match [T, B]).

    A column stays with one character, because the residuals are chosen per column. The columns of a character share
    its recordings out among themselves, so each recording comes once before any comes again.

    Process `rank` of `ranks` makes every ranks-th column of the batch. `done` batches were used by an earlier run."""

    def __init__(self, files, batch, t, seed=0, workers=8, ahead=2, pin=False, rank=0, ranks=1, done=0):
        self.pool, self.maker, self.t, self.pin = ThreadPoolExecutor(workers), ThreadPoolExecutor(1), t, pin
        rng = np.random.default_rng(seed)
        plan = []
        for c, n in shares(files, batch).items():
            mine = [q for q in files if q["char"] == c]
            mine = [mine[i] for i in rng.permutation(len(mine))]
            plan += [(mine[i::n] or mine, rng.integers(1 << 62)) for i in range(n)]
        self.columns = [Column(f, np.random.default_rng(s), self.pool, done*t) for f, s in plan[rank::ranks]]
        self._ahead = deque(self.maker.submit(self._make) for _ in range(ahead))       # one maker: the order is fixed

    def arrays(self):
        # Run compact slicing on the maker thread to avoid GIL thrashing; self.pool handles async file I/O.
        got = [c.take(self.t) for c in self.columns]
        return (D.join([g[0] for g in got], self.t),
                {k: np.stack([g[1][k] for g in got], 1) for k in got[0][1]},
                np.stack([g[2] for g in got], 1))

    def _make(self):
        x, y, new = self.arrays()
        ready = lambda v: torch.from_numpy(v).pin_memory() if self.pin else torch.from_numpy(v)                # noqa: E731
        return {k: ready(v) for k, v in x.items()}, {k: ready(v) for k, v in y.items()}, ready(new)

    def __next__(self):
        self._ahead.append(self.maker.submit(self._make))
        return self._ahead.popleft().result()

    def close(self):
        self.maker.shutdown(wait=True, cancel_futures=True)
        self.pool.shutdown(wait=False, cancel_futures=True)


def _pack_flat(x, y, new):
    flat = [*(("x", k, v) for k, v in x.items()), *(("y", k, v) for k, v in y.items()), ("new", "", new)]
    at = []
    off = 0
    for _, _, v in flat:
        at.append(off)
        off += -(-v.nbytes // 64) * 64
    head = [(g, k, v.dtype.str, v.shape, i, v.nbytes) for (g, k, v), i in zip(flat, at)]
    return flat, at, off, head


def _cpu_part_meta(x, new):
    """Tiny CPU summaries of a maker's shard so the main process builds CharPlan with zero GPU syncs."""
    flags = x["flags"]
    chars0 = (x["chars"][0, :, 0].astype(np.int64) - 1).copy()
    return dict(
        chars0=chars0,
        flags=flags[:, :, [_IDX_SLOW_STEP, _IDX_KIT_CHANGED, _IDX_ROUND_START]].copy(),
        new=new.copy(),
    )


def _serve(line, free_q, ahead, *what):
    """One data process: packs its batch into a recycled SharedMemory ring (zero per-batch shm_open/unlink)."""
    import signal
    pool_shm: dict[str, SharedMemory] = {}
    slot_id = 0

    def _cleanup(*_):
        for s in list(pool_shm.values()):
            try:
                s.close()
                s.unlink()
            except OSError:
                pass
        pool_shm.clear()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _cleanup)
    try:
        torch.set_num_threads(1)
        D._low()
        files, batch, t, seed, threads, part, parts, done = what
        stream = Stream(files, batch, t, seed, threads, 0, rank=part, ranks=parts, done=done)
        while True:
            x, y, new = stream.arrays()
            flat, at, total_bytes, head = _pack_flat(x, y, new)
            pmeta = _cpu_part_meta(x, new)
            # Wait for a free recycled shm slot or allocate a new one up to ahead+2 slots
            shm = None
            if len(pool_shm) < ahead + 2:
                try:
                    name = free_q.get_nowait()
                    shm = pool_shm[name]
                except queue.Empty:
                    cap = max(total_bytes, 16 * 1024 * 1024)
                    # Grow headroom by 25% so object-count jitter rarely reallocates
                    cap = -(-int(cap * 1.25) // 4096) * 4096
                    shm = SharedMemory(create=True, size=cap)
                    pool_shm[shm.name] = shm
                    slot_id += 1
            else:
                while shm is None:
                    try:
                        name = free_q.get(timeout=5)
                        shm = pool_shm[name]
                    except queue.Empty:
                        if not mp.parent_process().is_alive():
                            for s in pool_shm.values():
                                s.close()
                                s.unlink()
                            return
            if shm.size < total_bytes:
                old_name = shm.name
                shm.close()
                shm.unlink()
                del pool_shm[old_name]
                cap = -(-int(total_bytes * 1.25) // 4096) * 4096
                shm = SharedMemory(create=True, size=cap)
                pool_shm[shm.name] = shm
            buf = shm.buf
            for (_, _, v), i in zip(flat, at):
                dst = np.ndarray(v.shape, v.dtype, buf, i)
                np.copyto(dst, v)
            note = shm.name, total_bytes, head, pmeta
            while True:
                try:
                    line.put(note, timeout=5)
                    break
                except queue.Full:
                    if not mp.parent_process().is_alive():
                        for s in pool_shm.values():
                            s.close()
                            s.unlink()
                        return
    except Exception:
        line.put(("", 0, traceback.format_exc(), None))
    finally:
        for s in pool_shm.values():
            try:
                s.close()
            except OSError:
                pass


class _PackedBatch:
    """One packed contiguous buffer (CPU or pinned) holding all arrays of one maker's shard."""
    __slots__ = ("buf", "nbytes", "head", "pmeta", "event")

    def __init__(self, buf, nbytes, head, pmeta, event=None):
        self.buf = buf
        self.nbytes = nbytes
        self.head = head
        self.pmeta = pmeta
        self.event = event


class Streams:
    """The batches of Stream from `makers` processes via recycled SharedMemory and single-buffer pinned staging."""

    def __init__(self, files, batch, t, seed, makers, threads=2, ahead=2, pin=False, rank=0, ranks=1, done=0):
        ctx, self.pin, self.stop = mp.get_context("spawn"), pin, False
        self.lines = [ctx.Queue(ahead) for _ in range(makers)]
        self.free_qs = [ctx.Queue(ahead + 4) for _ in range(makers)]
        self.jobs = [ctx.Process(target=_serve, args=(q, fq, ahead, files, batch, t, seed, threads,
                                                      rank + ranks * i, ranks * makers, done),
                                 daemon=True) for i, (q, fq) in enumerate(zip(self.lines, self.free_qs))]
        self._shm_handles: list[dict[str, SharedMemory]] = [{} for _ in range(makers)]
        self._pin_rings: list[deque] = [deque() for _ in range(makers)]
        self._ring_size = ahead + 2
        for q in self.jobs:
            q.start()
        self.taker = ThreadPoolExecutor(1)
        self._ahead = deque(self.taker.submit(self._take) for _ in range(ahead))

    def _get_pin_buf(self, m_idx, nbytes):
        ring = self._pin_rings[m_idx]
        if len(ring) >= self._ring_size:
            buf, ev = ring.popleft()
            if ev is not None:
                ev.synchronize()
            if buf.numel() < nbytes:
                cap = -(-int(nbytes * 1.25) // 4096) * 4096
                buf = torch.empty(cap, dtype=torch.uint8, pin_memory=self.pin)
        else:
            cap = -(-int(nbytes * 1.25) // 4096) * 4096
            buf = torch.empty(cap, dtype=torch.uint8, pin_memory=self.pin)
        ev = torch.cuda.Event() if (self.pin and torch.cuda.is_available()) else None
        return buf, ev

    def _take(self):
        out = []
        for m_idx, (line, fq, job) in enumerate(zip(self.lines, self.free_qs, self.jobs)):
            while True:
                try:
                    name, total_bytes, head, pmeta = line.get(timeout=2)
                    break
                except queue.Empty:
                    if self.stop or not job.is_alive():
                        raise RuntimeError("a data process is gone; out of memory?") from None
            if not name:
                raise RuntimeError(head)
            handles = self._shm_handles[m_idx]
            shm = handles.get(name)
            if shm is None:
                shm = SharedMemory(name=name)
                handles[name] = shm
            elif shm.size < total_bytes:
                shm.close()
                shm = SharedMemory(name=name)
                handles[name] = shm
            buf, ev = self._get_pin_buf(m_idx, total_bytes)
            src = np.frombuffer(shm.buf, dtype=np.uint8, count=total_bytes, offset=0)
            dst = buf[:total_bytes].numpy()
            np.copyto(dst, src)
            del src, dst
            # Recycle shm slot immediately (data already copied into our buffer)
            try:
                fq.put_nowait(name)
            except queue.Full:
                pass
            if self.pin:
                self._pin_rings[m_idx].append((buf, ev))
            out.append(_PackedBatch(buf, total_bytes, head, pmeta, ev))
        return out

    def __next__(self):
        self._ahead.append(self.taker.submit(self._take))
        return self._ahead.popleft().result()

    def close(self):
        """Without this the thread that waits for the next batch would keep the program from ending."""
        self.stop = True
        for q in self.jobs:
            q.terminate()
        for q in self.jobs:
            q.join(timeout=2)
        self.taker.shutdown(wait=True, cancel_futures=True)
        gc.collect()
        for handles in self._shm_handles:
            for shm in handles.values():
                try:
                    shm.close()
                    shm.unlink()
                except OSError:
                    pass
            handles.clear()
        for q in (*self.lines, *self.free_qs):
            try:
                while True:
                    item = q.get(timeout=0.05)
                    name = item[0] if isinstance(item, tuple) else item
                    if name:
                        SharedMemory(name=name).unlink()
            except (queue.Empty, OSError):
                pass


def columns(batch, rank=0, ranks=1, makers=0):
    """The columns of the whole batch that process `rank` holds, in the order in which it holds them."""
    parts = max(1, makers)
    return torch.cat([torch.arange(batch)[rank+ranks*i::ranks*parts] for i in range(parts)])


def _build_meta_from_parts(pmetas, device):
    """Build sync-free CharPlan (including film_at/film_inv and clear/slow summaries) on CPU."""
    chars0 = np.concatenate([p["chars0"] for p in pmetas], axis=0)
    flags = np.concatenate([p["flags"] for p in pmetas], axis=1)     # [T, B, 3]: slow, kit, round_start
    new = np.concatenate([p["new"] for p in pmetas], axis=1)         # [T, B]
    t, b = flags.shape[:2]
    has_new = bool(new.any())
    opp_clear_any = bool((flags[:, :, 2] | new).any()) if has_new else bool(flags[:, :, 2].any())
    slow_max_m = int(flags[:, :, 0].sum(0).max()) if b else 0
    fresh = flags[:, :, 1].copy()
    fresh[0] = True
    if has_new:
        fresh |= new
    rows_bt = fresh.T.reshape(-1)
    at_bt = np.flatnonzero(rows_bt)
    film_at_tb = ((at_bt % t) * b + (at_bt // t)).astype(np.int64)
    film_inv_tb = (np.cumsum(rows_bt) - 1).reshape(b, t).T.reshape(-1).astype(np.int64)
    film_at = torch.from_numpy(film_at_tb).to(device, non_blocking=True)
    film_inv = torch.from_numpy(film_inv_tb).to(device, non_blocking=True)
    return M.make_char_plan(chars0, t, device, has_new=has_new, opp_clear_any=opp_clear_any,
                            slow_max_m=slow_max_m, film_at=film_at, film_inv=film_inv)


def to_device(batch, dev, return_meta=False):
    """-> (compact inputs or a list of them, targets, new_match[, meta]) on dev."""
    dev = torch.device(dev)
    if isinstance(batch, list) and batch and isinstance(batch[0], _PackedBatch):
        xs, ys_parts, news = [], [], []
        pmetas = []
        for pb in batch:
            gpu_buf = pb.buf[:pb.nbytes].to(dev, non_blocking=True)
            if pb.event is not None and dev.type == "cuda":
                pb.event.record(torch.cuda.current_stream(dev))
            got_x, got_y, got_new = {}, {}, None
            for group, k, kind, shape, off, nbytes in pb.head:
                td = _NP_TO_TORCH_DTYPE[np.dtype(kind)]
                t = gpu_buf[off:off + nbytes].view(td).view(shape)
                if group == "x":
                    got_x[k] = t
                elif group == "y":
                    got_y[k] = t
                else:
                    got_new = t
            xs.append(got_x)
            ys_parts.append(got_y)
            news.append(got_new)
            pmetas.append(pb.pmeta)
        y = {k: (ys_parts[0][k] if len(ys_parts) == 1 else torch.cat([q[k] for q in ys_parts], 1)) for k in ys_parts[0]}
        new = news[0] if len(news) == 1 else torch.cat(news, 1)
        if return_meta:
            return xs, y, new, _build_meta_from_parts(pmetas, dev)
        return xs, y, new

    x, y, new = batch
    go = lambda v: v.to(dev, non_blocking=True)                          # noqa: E731
    if isinstance(x, dict):
        out = ({k: go(v) for k, v in x.items()}, {k: go(v) for k, v in y.items()}, go(new))
    else:
        out = ([{k: go(v) for k, v in q.items()} for q in x], {k: torch.cat([go(q) for q in v], 1) for k, v in y.items()},
               torch.cat([go(q) for q in new], 1))
    return (*out, None) if return_meta else out


# ------------------------------------------------------------------ loss
def _allowed(bits, n):
    return (bits.long()[:, None] >> torch.arange(n, device=bits.device)) & 1 > 0


def policy_terms(net, f, char, y):
    """Per decision row (sup only): dict name -> (row numbers, nll, logits, target). f [N, d]."""
    row = torch.nonzero(y["sup"])[:, 0]
    if row.numel() == 0:
        empty_i = row.new_empty(0)
        empty_f = f.new_empty(0, dtype=torch.float32)
        out = {}
        for name, n_cls in (("prefix", M.N_PREFIX), ("finish", M.N_FINISH), ("stick", M.N_STICK),
                            ("chord", M.N_CHORD), ("hold", M.N_HOLD)):
            out[name] = empty_i, empty_f, f.new_empty((0, n_cls), dtype=torch.float32), empty_i
        return row, out
    a = y["answer"][row].long()
    direct = a[:, 1] >= 0
    root, d, b, h = a[:, 0], a[:, 1].clamp(min=0), a[:, 2].clamp(min=0), a[:, 3].clamp(min=0)
    is_prefix = y["root"][row] == 1
    prefix, finish, stick, chord, hold = (q.float() for q in net.answers(f[row], char[row], (~is_prefix).long(), d, b))
    out, bits = {}, y["mask"].to(torch.int32)[row]                      # a GPU cannot index uint16
    for name, logits, on in (("prefix", prefix, is_prefix), ("finish", finish, ~is_prefix)):
        i = torch.nonzero(on)[:, 0]
        lp = logits[i].masked_fill(~_allowed(bits[i], logits.shape[1]), -1e9)
        out[name] = i, F.cross_entropy(lp, root[i], reduction="none"), lp, root[i]
    i = torch.nonzero(direct)[:, 0]
    for name, logits, want in (("stick", stick, d), ("chord", chord, b), ("hold", hold, h)):
        out[name] = i, F.cross_entropy(logits[i], want[i], reduction="none"), logits[i], want[i]
    return row, out


def policy_loss_syncfree(net, f_tb, y_tb, plan: M.CharPlan):
    """Zero-sync policy loss matching policy_terms() mathematically over all [T, B] rows."""
    # Permute to [B, T, ...] contiguous per character matching net._deep_grouped / _out_grouped
    perm = plan.perm
    f_2d = f_tb.index_select(1, perm).transpose(0, 1).reshape(plan.b * plan.t, -1)
    sup = y_tb["sup"].index_select(1, perm).transpose(0, 1).reshape(-1)
    ans = y_tb["answer"].index_select(1, perm).transpose(0, 1).reshape(-1, 4).long()
    rk = y_tb["root"].index_select(1, perm).transpose(0, 1).reshape(-1)
    bits = y_tb["mask"].to(torch.int32).index_select(1, perm).transpose(0, 1).reshape(-1)

    is_pref = sup & (rk == 1)
    is_fin = sup & (rk == 2)
    direct = sup & (ans[:, 1] >= 0)

    root_t = ans[:, 0]
    d_t = ans[:, 1].clamp(min=0)
    b_t = ans[:, 2].clamp(min=0)
    h_t = ans[:, 3].clamp(min=0)
    root_cond = (~(rk == 1)).long()

    prefix, finish, stick, chord, hold = (q.float() for q in net.answers_grouped(f_2d, plan, root_cond, d_t, b_t))
    n = sup.sum().to(torch.float32).clamp(min=1.0)

    parts = {}
    for name, logits, on, k_cls in (("prefix", prefix, is_pref, M.N_PREFIX), ("finish", finish, is_fin, M.N_FINISH)):
        allow = _allowed(bits, k_cls)
        # Ensure masked-out rows have at least bit 0 legal so softmax never produces NaN/inf grads
        allow_safe = allow.clone()
        allow_safe[:, 0] |= ~on
        lp = logits.masked_fill(~allow_safe, -1e9)
        tgt = root_t.clamp(0, k_cls - 1)
        ce = F.cross_entropy(lp, tgt, reduction="none")
        parts["p_" + name] = (ce * on.to(ce.dtype)).sum() / n
    dm = direct.to(torch.float32)
    for name, logits, tgt in (("stick", stick, d_t), ("chord", chord, b_t), ("hold", hold, h_t)):
        ce = F.cross_entropy(logits, tgt, reduction="none")
        parts["p_" + name] = (ce * dm).sum() / n
    return sum(parts.values()), parts


def _mean(v, ok):
    ok = ok.to(v.dtype)
    return (v*ok).sum()/ok.sum().clamp(min=1)


def rare_loss(logits, y, weight):
    """Binary cross-entropy with `weight` on the positives, lowest at the unweighted probability."""
    z = logits+weight.log()
    return weight*y*F.softplus(-z)+(1-y)*F.softplus(z)


def belief_terms(b: M.Belief, y):
    ex, ey, w = _belief_consts(b.tactic.device)
    ok = y["y_future_ok"]
    out = {"tactic": _mean(F.binary_cross_entropy_with_logits(b.tactic.float(), y["y_tactic"].float(), reduction="none").sum(-1), ok)}
    off = y["y_offset"].float()
    for k, (name, logits, edges) in enumerate((("x", b.x, ex), ("y", b.y, ey))):
        want = torch.bucketize(off[..., k].contiguous(), edges)
        out[name] = _mean(F.cross_entropy(logits.float().flatten(0, 1), want.flatten(), reduction="none").view(ok.shape), ok)
    on = y["y_soon_ok"].float()
    out["soon"] = ((rare_loss(b.soon.float(), y["y_soon"].float(), w)*on).sum(0)/on.sum(0).clamp(min=1)).sum()
    out["tech"] = _mean(F.cross_entropy(b.tech.float(), y["y_tech"].long(), reduction="none"), y["y_tech_ok"])
    return out


def contact_terms(aux, f, y):
    when, chase, swing = (q.float() for q in aux(f))
    return {"when": _mean(F.cross_entropy(when, y["y_contact"].long(), reduction="none"), y["y_contact_ok"]),
            "chase": _mean(F.binary_cross_entropy_with_logits(chase, y["y_chase"].float(), reduction="none"), y["y_chase_ok"]),
            "swing": _mean(F.smooth_l1_loss(swing, y["y_swing"].float(), reduction="none"), y["y_swing_ok"])}


def losses(net, aux, compact, y, new, state, meta: M.CharPlan | None = None):
    """-> (total, {name: float tensor}, new state)"""
    if isinstance(compact, dict):
        x = D.expand(compact)
    else:
        x = [D.expand(q) for q in compact]
        x = {k: torch.cat([q[k] for q in x], 1) for k in x[0]}
    use_new = new if (meta is not None and meta.has_new) or (meta is None and bool(new.any())) else None
    f_tb, b, state = net.sequence(x, state, use_new, meta=meta)
    yf = {k: v.flatten(0, 1) for k, v in y.items()}
    f = f_tb.flatten(0, 1)
    if meta is not None:
        policy, parts = policy_loss_syncfree(net, f_tb, y, meta)
    else:
        char = x["chars"][..., 0].flatten()-1
        row, terms = policy_terms(net, f, char, yf)
        n = max(1, len(row))
        parts = {"p_"+k: v[1].sum()/n for k, v in terms.items()}
        policy = sum(parts.values())
    bel, con = belief_terms(b, yf), contact_terms(aux, f, yf)
    total = policy+W_BELIEF*sum(bel.values())/4+W_CONTACT*sum(con.values())
    parts.update({"b_"+k: v for k, v in bel.items()}, **{"c_"+k: v for k, v in con.items()}, policy=policy)
    return total, {k: v.detach() for k, v in parts.items()}, M.State(*(q.detach() for q in state[:3]), None)


# ------------------------------------------------------------------ checks on held-out matches
def auc(y, s):
    y = np.asarray(y, bool)
    n = int(y.sum())
    if not n or n == len(y):
        return float("nan")
    order = np.argsort(s, kind="stable")
    v = np.asarray(s)[order]
    rank = np.empty(len(s))
    lo = np.r_[0, np.flatnonzero(v[1:] != v[:-1])+1]
    hi = np.r_[lo[1:], len(s)]
    rank[order] = np.repeat((lo+hi+1)/2, hi-lo)                            # ties share their mean rank
    return float((rank[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


@torch.no_grad()
def evaluate(net, aux, files, t=1024, team=None, eval_batch=1):
    """Whole held-out seats. Rates are expected counts, i.e. sums of probabilities.

    eval_batch > 1 groups seats of the same character into batched chunks (same exact metrics).
    With a team each card takes a part of the files; all get the result for the whole."""
    net.eval()
    dev = next(net.parameters()).device
    nll, hits, count, each = {}, {}, {}, {}
    want, gives = np.zeros((20, M.N_PREFIX)), np.zeros((20, M.N_PREFIX))
    fin_want, fin_gives = np.zeros(M.N_FINISH), np.zeros(M.N_FINISH)
    turn, held = np.zeros((2, 3)), np.zeros((2, M.N_HOLD))               # a new direction? [time up, event]; how long
    keep = {k: [] for k in ("soon", "soon_y", "soon_ok", "tac", "tac_y", "ok", "dx", "ex", "hb", "hb_y", "near", "me", "foe", "gap", "new")}
    centre = {"x": np.r_[M.X_EDGES[0]-10, np.array(M.X_EDGES)+10.], "y": np.r_[M.Y_EDGES[0]-10, np.array(M.Y_EDGES)+10.]}

    def _record_seat(who, row, terms, keys_seat, bel_cpu, y_cpu, aux_p, has_new_prev):
        nonlocal fin_want, fin_gives, turn, held
        own = each.setdefault(who, [0, 0.0])
        for k, (at, loss, logits, target) in terms.items():
            loss, logits, target = loss.cpu(), logits.cpu(), target.cpu()
            nll[k] = nll.get(k, 0)+float(loss.sum())
            hits[k] = hits.get(k, 0)+int((logits.argmax(-1) == target).sum())
            count[k] = count.get(k, 0)+len(loss)
            own[0] += len(loss)*(k in ("prefix", "finish"))
            own[1] += float(loss.sum())
            if k == "prefix":
                want[who] += np.bincount(target, minlength=M.N_PREFIX)
                gives[who] += logits.softmax(-1).sum(0).numpy()
            if k == "finish":
                fin_want += np.bincount(target, minlength=M.N_FINISH)
                fin_gives += logits.softmax(-1).sum(0).numpy()
            if k == "stick":
                keys = keys_seat[row[at]].cpu()
                now, event = keys[:, KEYS.STICK], keys[:, KEYS.EVENT] > 0.5
                stay = (logits.softmax(-1)*now).sum(-1)
                same = now.gather(1, target[:, None])[:, 0]
                for i, on in enumerate((~event, event)):
                    on = on & (now.sum(-1) > 0)
                    turn[i] += int(on.sum()), float((1-same)[on].sum()), float((1-stay)[on].sum())
            if k == "hold":
                held += np.bincount(target, minlength=M.N_HOLD), logits.softmax(-1).sum(0).numpy()
        median = {}
        for name, logits in (("x", bel_cpu.x), ("y", bel_cpu.y)):
            median[name] = centre[name][(logits.softmax(-1).cumsum(-1) < 0.5).sum(-1).clamp(max=logits.shape[-1]-1).numpy()]
        keep["dx"].append(np.stack((y_cpu["y_offset"][..., 0].numpy(), y_cpu["y_offset"][..., 1].numpy()), -1).astype(np.float32))
        keep["ex"].append(np.stack((median["x"], median["y"]), -1).astype(np.float32))
        for k, v in (("soon", bel_cpu.soon), ("soon_y", y_cpu["y_soon"]), ("soon_ok", y_cpu["y_soon_ok"]), ("tac", bel_cpu.tactic),
                     ("tac_y", y_cpu["y_tactic"]), ("ok", y_cpu["y_future_ok"])):
            keep[k].append(v.numpy())
        c = y_cpu["y_contact"].numpy()
        keep["hb"].append(((aux_p[:, :, 0].sum(1)+1e-9).log()-(aux_p[:, :, 1].sum(1)+1e-9).log()).numpy())
        keep["hb_y"].append(np.where((c < 32) & y_cpu["y_contact_ok"].numpy(), c % 4, 9))
        keep["near"].append(c//4)
        if "y_me" in y_cpu:
            me = y_cpu["y_me"].numpy()
            keep["me"].append(me)
            keep["foe"].append(y_cpu["y_foe"].numpy())
            keep["gap"].append(y_cpu["y_gap"].numpy())
            if has_new_prev is None:
                keep["new"].append((me >= 300) & (me < 310) & np.r_[False, me[:-1] < 50])
            else:
                keep["new"].append((me >= 300) & (me < 310) & np.r_[has_new_prev, me[:-1] < 50])

    mine = files if team is None else files[team.rank::team.n]
    if eval_batch <= 1:
        for q in mine:
            seat, state = D.Seat(q["path"]), None
            for a in range(0, seat.n, t):
                b = min(seat.n, a+t)
                z = {k: torch.from_numpy(np.asarray(v))[:, None].to(dev) for k, v in {**seat.inputs(a, b), **seat.targets(a, b)}.items()}
                x = {k: z[k] for k in (*M.INPUT_FLOATS, *M.INPUT_IDS, "flags")}
                f, bel, state = net.sequence(x, state)
                state = M.State(*state[:3], None)
                y, f = {k: v[:, 0] for k, v in z.items() if k not in x}, f[:, 0]
                char = z["chars"][:, 0, 0]-1
                row, terms = policy_terms(net, f, char, y)
                bel_cpu = M.Belief(*(v.float().cpu() for v in bel))
                y_cpu = {k: v.cpu() for k, v in y.items()}
                p = aux(f)[0].float().softmax(-1)[:, :32].view(-1, 8, 4).cpu()
                _record_seat(q["char"], row, terms, z["keys"][:, 0], bel_cpu, y_cpu, p, None)
    else:
        # Group by character so each batch shares one char per column cleanly
        by_char = {}
        for q in mine:
            by_char.setdefault(q["char"], []).append(q)
        for who in sorted(by_char):
            group_files = by_char[who]
            for gi in range(0, len(group_files), eval_batch):
                chunk_files = group_files[gi:gi + eval_batch]
                loaded = [D.Seat(q["path"]) for q in chunk_files]
                bs = len(loaded)
                max_n = max(s.n for s in loaded)
                state = None
                for a in range(0, max_n, t):
                    b_end = min(max_n, a + t)
                    ln = b_end - a
                    # Build padded [ln, bs, ...] batch using active seats' last chunk when shorter
                    inp_list, tgt_list, valid_lens = [], [], []
                    for s in loaded:
                        if a >= s.n:
                            vlen = 0
                            lo, hi = s.n - 1, s.n
                            inp = s.inputs(lo, hi)
                            tgt = s.targets(lo, hi)
                            inp = {k: np.repeat(v, ln, axis=0) for k, v in inp.items()}
                            tgt = {k: np.repeat(v, ln, axis=0) for k, v in tgt.items()}
                        else:
                            hi = min(s.n, b_end)
                            vlen = hi - a
                            inp = s.inputs(a, hi)
                            tgt = s.targets(a, hi)
                            if vlen < ln:
                                pad = ln - vlen
                                inp = {k: np.concatenate([v, np.repeat(v[-1:], pad, axis=0)], axis=0) for k, v in inp.items()}
                                tgt = {k: np.concatenate([v, np.repeat(v[-1:], pad, axis=0)], axis=0) for k, v in tgt.items()}
                        inp_list.append(inp)
                        tgt_list.append(tgt)
                        valid_lens.append(vlen)
                    x = {k: torch.from_numpy(np.stack([inp[k] for inp in inp_list], axis=1)).to(dev) for k in inp_list[0]}
                    z_y = {k: torch.from_numpy(np.stack([tg[k] for tg in tgt_list], axis=1)).to(dev) for k in tgt_list[0]}
                    plan = M.make_char_plan([who] * bs, ln, dev)
                    f_tb, bel, state = net.sequence(x, state, meta=plan)
                    state = M.State(*state[:3], None)
                    aux_all = aux(f_tb.flatten(0, 1))[0].float().softmax(-1)[:, :32].view(ln, bs, 8, 4).cpu()
                    bel_all = M.Belief(*(v.float().view(ln, bs, *v.shape[1:]).cpu() for v in bel))
                    for j, vlen in enumerate(valid_lens):
                        if vlen == 0:
                            continue
                        fj = f_tb[:vlen, j]
                        yj = {k: v[:vlen, j] for k, v in z_y.items()}
                        cj = x["chars"][:vlen, j, 0] - 1
                        row, terms = policy_terms(net, fj, cj, yj)
                        bel_cpu = M.Belief(*(v[:vlen, j] for v in bel_all))
                        y_cpu = {k: v.cpu() for k, v in yj.items()}
                        _record_seat(who, row, terms, x["keys"][:vlen, j], bel_cpu, y_cpu, aux_all[:vlen, j], None)

    if team is not None and team.n > 1:
        got = team.gather((nll, hits, count, each, want, gives, fin_want, fin_gives, keep, turn, held))
        nll, hits, count = ({k: sum(g[i].get(k, 0) for g in got) for k in TERMS} for i in range(3))
        each = {c: [sum(g[3].get(c, (0, 0.0))[i] for g in got) for i in (0, 1)] for c in set().union(*(g[3] for g in got))}
        want, gives, fin_want, fin_gives, turn, held = (sum(g[i] for g in got) for i in (4, 5, 6, 7, 9, 10))
        keep = {k: [v for g in got for v in g[8][k]] for k in keep}
    k = {n: np.concatenate(v) for n, v in keep.items() if v}
    n = max(1, count["prefix"]+count["finish"])
    out = {"decisions": n, "nll": sum(nll.values())/n, **{"nll_"+q: nll[q]/max(1, count[q]) for q in nll},
           **{"acc_"+q: hits[q]/max(1, count[q]) for q in nll}}
    out["nll_by_char"] = {c: round(v/max(1, m), 3) for c, (m, v) in sorted(each.items())}
    out["prefix_rate"] = {c: {M.X.MOTIONS[i]: [int(want[c, i]), round(float(gives[c, i]), 1)] for i in range(M.N_PREFIX)}
                          for c in sorted(each)}
    out["finish_rate"] = {M.FINISH[i]: [int(fin_want[i]), round(float(fin_gives[i]), 1)] for i in range(M.N_FINISH)}
    # [people, network] share of the questions answered with another direction than the one held
    share = lambda v: [round(float(q/max(1, v[0])), 4) for q in v[1:]]                          # noqa: E731
    out["new_direction"] = {"all": share(turn.sum(0)), "time up": share(turn[0]), "after an event": share(turn[1])}
    out["hold_rate"] = {str(h): [int(held[0, i]), round(float(held[1, i]), 1)] for i, h in enumerate(M.X.HOLDS)}
    ok = k["soon_ok"]
    out["auc_soon"] = {s: round(auc(k["soon_y"][ok[:, i], i], k["soon"][ok[:, i], i]), 3) for i, s in enumerate(M.SOON)}
    if "me" in k:
        out["gates"] = _gates(k)
    out["auc_tactic"] = {h: round(float(np.nanmean([auc(k["tac_y"][k["ok"][:, j], j, c], k["tac"][k["ok"][:, j], j, c])
                                                    for c in range(len(M.TACTICS))])), 3) for j, h in enumerate(M.HORIZONS)}
    for j, h in enumerate(M.HORIZONS):
        i = k["ok"][:, j]
        base, net_ = np.abs(k["dx"][i, j]).mean(0), np.abs(k["dx"][i, j]-k["ex"][i, j]).mean(0)
        out[f"position_{h}"] = dict(extrapolated=[round(float(q), 1) for q in base], network=[round(float(q), 1) for q in net_],
                                    better=[round(float(1-p/q), 3) for p, q in zip(net_, base)])
    net.train()
    return out


def _gates(k):
    """The numbers master spec section 7 sets limits for, on the rows its small-network baselines used."""
    me, foe, gap, ok, s, y = k["me"], k["foe"], k["gap"], k["soon_ok"], k["soon"], k["soon_y"]
    free = (me < 50) | ((me >= 150) & (me <= 166))
    stunned = ((foe >= 50) & (foe <= 114)) | ((foe >= 150) & (foe <= 166))
    calm = (foe < 600) | (foe >= 900)
    out = {}

    def put(name, limit, on, want, score):
        out[name] = dict(auc=round(auc(want[on], score[on]), 3), limit=limit, rows=int(on.sum()), yes=int(want[on].sum()))
    near = free & (gap <= 260) & ok[:, 0]
    put("melee within 8 frames", 0.83, near, y[:, 0], s[:, 0])
    put("low rather than high", 0.84, near & (gap <= 220) & (y[:, 1] ^ y[:, 2]), y[:, 1], s[:, 1]-s[:, 2])
    put("my first melee hits rather than is blocked", 0.75, k["new"] & (gap <= 260) & ~stunned & (k["hb_y"] <= 1) & (k["near"] <= 5),
        k["hb_y"] == 0, k["hb"])
    put("robe while guarding", 0.98, ok[:, 3] & (foe >= 150) & (foe <= 158), y[:, 3], s[:, 3])
    put("attack spell outside a combo", 0.91, ok[:, 4] & calm, y[:, 4], s[:, 4])
    put("other system or skill card", 0.95, ok[:, 5] & calm, y[:, 5], s[:, 5])
    return out


# ------------------------------------------------------------------ training
class Team:
    """The processes torchrun started, one per card. Alone without torchrun."""

    def __init__(self, device):
        self.rank, self.n = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
        self.dev = torch.device(device)
        if self.dev.type == "cuda":
            if self.dev.index is None:
                self.dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
            torch.cuda.set_device(self.dev)
        if self.n > 1:
            dist.init_process_group("nccl" if self.dev.type == "cuda" else "gloo")
            self.talk = dist.new_group(backend="gloo", timeout=timedelta(hours=2))
        self._flat_buf: torch.Tensor | None = None
        self._views: list[torch.Tensor] | None = None

    def average(self, params):
        """Every gradient becomes its mean over the cards using one persistent flat buffer + foreach copies."""
        if self.n == 1:
            return
        if self._flat_buf is None:
            total = sum(p.numel() for p in params)
            self._flat_buf = torch.empty(total, dtype=params[0].dtype, device=params[0].device)
            views = []
            off = 0
            for p in params:
                n = p.numel()
                views.append(self._flat_buf[off:off + n].view_as(p))
                off += n
            self._views = views
        buf = self._flat_buf
        v_list, g_list = [], []
        has_none = False
        for v, p in zip(self._views, params):
            if p.grad is None:
                has_none = True
            else:
                v_list.append(v)
                g_list.append(p.grad)
        if has_none:
            buf.zero_()
        if g_list:
            torch._foreach_copy_(v_list, g_list)
        dist.all_reduce(buf, op=dist.ReduceOp.AVG)
        if g_list:
            torch._foreach_copy_(g_list, v_list)
        if has_none:
            for v, p in zip(self._views, params):
                if p.grad is None:
                    p.grad = v.clone()

    def gather(self, thing):
        """[thing of card 0, thing of card 1, ..] on every card"""
        if self.n == 1:
            return [thing]
        out = [None]*self.n
        dist.all_gather_object(out, thing, group=self.talk)
        return out

    def memories(self, state, mine):
        """The memories of all columns in the order of the whole batch, for the checkpoint. `mine`: columns()."""
        got = self.gather((mine, *(q.float().cpu() for q in state[:3])))
        back = torch.cat([g[0] for g in got]).argsort()
        return [torch.cat([g[i] for g in got])[back] for i in (1, 2, 3)]


def few(files, n):
    """About n seats, the same number of every character."""
    chars = sorted({q["char"] for q in files})
    return [q for c in chars for q in [z for z in files if z["char"] == c][:max(1, n//len(chars))]]


def optimiser(net, aux, lr, decay=0.01):
    named = [*net.named_parameters(), *(("aux."+k, v) for k, v in aux.named_parameters())]
    wide = [p for k, p in named if p.dim() == 2 and not k.startswith(("char.", "act.", "card.", "obj.", "sky."))]
    rest = [p for k, p in named if not any(p is q for q in wide)]
    use_fused = bool(wide) and wide[0].is_cuda and getattr(torch.version, "hip", None) is None
    return torch.optim.AdamW([dict(params=wide, weight_decay=decay), dict(params=rest, weight_decay=0.0)],
                             lr=lr, betas=(0.9, 0.98), fused=use_fused)


def rate(step, steps, warm):
    """Up in a straight line, then a cosine down to a twentieth."""
    return min(1.0, step/warm)*(0.05+0.95*0.5*(1+math.cos(math.pi*min(1.0, step/steps))))


def save(path, net, aux, opt, step, info):
    tmp = Path(path).with_suffix(".tmp")
    torch.save(dict(version=M.VERSION, features=M.FV.SCHEMA, data=D.SCHEMA, config=net.config, net=net.state_dict(),
                    aux=aux.state_dict(), opt=opt.state_dict() if opt else None, step=step, info=info), tmp)
    os.replace(tmp, path)


def upgraded(ck):
    """A v15.net.1 checkpoint as v15.net.2: the held-key layer is new and starts at zero, everything else is the same."""
    if ck["version"] == "v15.net.1":
        ck["net"]["keys_in.weight"] = torch.zeros(ck["net"]["self_in.0.weight"].shape[0], KEYS.SIZE)
        ck["version"] = M.VERSION
    if (ck["version"], ck["features"]) != (M.VERSION, M.FV.SCHEMA):
        raise ValueError("checkpoint of another network or feature version")
    return ck


def load(path):
    ck = upgraded(torch.load(path, map_location="cpu", weights_only=True))
    net = M.ActorV15(**ck["config"])
    net.load_state_dict(ck["net"])
    return net, ck


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--epochs", type=int, default=0, help="times through all recordings; each one is kept as epochN.pt")
    ap.add_argument("--steps", type=int, default=2000, help="instead of --epochs")
    ap.add_argument("--batch", type=int, default=32, help="columns of all cards together")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--train-seats", type=int, default=0)
    ap.add_argument("--val-seats", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=500, help="and at the end of every epoch")
    ap.add_argument("--eval-batch", type=int, default=16, help="seats evaluated together per character")
    ap.add_argument("--save-every", type=int, default=500, help="latest.pt")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--loaders", type=int, default=8, help="threads that read files, in each process that does")
    ap.add_argument("--makers", type=int, default=0, help="processes per card that make the batches; 0: none, for tests")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--compile", action="store_true", help="compile encode/join/belief/contact parts with torch.compile")
    ap.add_argument("--check-finite-every", type=int, default=1, help="check grad norm finiteness every N steps (0=disable)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resume", action="store_true", help="go on from OUT/latest.pt if there is one")
    ap.add_argument("--init", type=Path, help="weights to begin with; only read when the run begins")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    D._low()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    team = Team(a.device)
    dev, first = team.dev, team.rank == 0
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if a.batch % team.n:
        raise SystemExit(f"--batch {a.batch} cannot be shared out among {team.n} cards")
    a.out.mkdir(parents=True, exist_ok=True)
    train, val = seats(a.data)
    if a.train_seats:
        train = few(train, a.train_seats)
    val = few(val, a.val_seats)
    rows = sum(q["rows"] for q in train)
    epoch = max(1, round(rows/(a.batch*a.chunk)))                          # steps
    steps = a.epochs*epoch if a.epochs else a.steps
    plan = dict(batch=a.batch, chunk=a.chunk, steps=steps, seed=a.seed, seats=len(train), rows=rows)
    if a.init:
        plan["init"] = a.init.name
    begun, ck = (a.out/"latest.pt").exists(), None
    if begun and not a.resume:
        raise SystemExit(f"{a.out} already holds a run: add --resume, or use a new directory")
    if begun:
        ck = torch.load(a.out/"latest.pt", map_location="cpu", weights_only=True)
        if ck["version"] != M.VERSION:
            raise SystemExit(f"{a.out} was begun with the network {ck['version']}, this code has {M.VERSION}: use a new directory "
                             "and --init with the last epochN.pt")
        if ck["info"]["plan"] != plan:
            raise SystemExit(f"{a.out} was begun with {ck['info']['plan']}, now it is {plan}: go on with the same, or use a new directory")
    elif a.init:
        ck = upgraded(torch.load(a.init, map_location="cpu", weights_only=True))
    net, aux = M.ActorV15(**(ck["config"] if ck else {})).to(dev), M.ContactAux().to(dev)
    if ck:
        net.load_state_dict(ck["net"])
        aux.load_state_dict(ck["aux"])
    opt, done, state = optimiser(net, aux, a.lr), 0, None
    mine = columns(a.batch, team.rank, team.n, a.makers)
    if begun:
        opt.load_state_dict(ck["opt"])
        done, state = ck["step"], M.State(*(q[mine].to(dev) for q in ck["info"]["memories"]), None)
    if a.compile and dev.type == "cuda":
        net.encode = torch.compile(net.encode, dynamic=False)
        net.join = torch.compile(net.join, dynamic=False)
        net.film = torch.compile(net.film, dynamic=True)
        net.belief = torch.compile(net.belief, dynamic=False)
    where = dict(pin=dev.type == "cuda", rank=team.rank, ranks=team.n, done=done)
    if a.makers:
        stream = Streams(train, a.batch, a.chunk, a.seed, a.makers, a.loaders, **where)
    else:
        stream = Stream(train, a.batch, a.chunk, a.seed, a.loaders, **where)
    log = open(a.out/"log.jsonl", "a", encoding="utf-8") if first else None
    params = [*net.parameters(), *aux.parameters()]

    def say(**q):
        if first:
            print(json.dumps(q), flush=True)
            log.write(json.dumps(q)+"\n")
            log.flush()
    say(train=len(train), val=len(val), rows=rows, cards=team.n, steps_per_epoch=epoch, steps=steps, begin=done,
        args={k: str(v) for k, v in vars(a).items()})
    mean, since, began, waited = {}, 0, time.time(), 0.0
    try:
        for step in range(done+1, steps+1):
            w = time.time()
            x, y, new, meta = to_device(next(stream), dev, return_meta=True)
            waited += time.time()-w
            for g in opt.param_groups:
                g["lr"] = a.lr*rate(step, steps, a.warm)
            with torch.autocast(dev.type, torch.bfloat16, enabled=a.bf16):
                total, parts, state = losses(net, aux, x, y, new, state, meta=meta)
            opt.zero_grad(set_to_none=True)
            total.backward()
            team.average(params)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if a.check_finite_every and (step % a.check_finite_every == 0 or step == steps):
                if not torch.isfinite(norm):
                    raise FloatingPointError(f"step {step}: gradient not finite")
            opt.step()
            for k, v in {**parts, "norm": norm}.items():
                mean[k] = mean.get(k, 0.0)+v
            since += 1
            if step % 50 == 0:                                                 # the losses are those of the first card
                shown, spent = {k: round(float(v)/since, 4) for k, v in mean.items()}, time.time()-began
                say(step=step, epoch=round(step/epoch, 3), rows_per_s=round(a.batch*a.chunk*since/spent), waiting=round(waited/spent, 3),
                    hours_left=round((steps-step)*spent/since/3600, 2),
                    **({"gpu_gb": round(torch.cuda.max_memory_allocated()/2**30, 1)} if dev.type == "cuda" else {}), **shown)
                mean, since, began, waited = {}, 0, time.time(), 0.0
            whole, last = step % epoch == 0, step == steps
            if whole or last or step % a.eval_every == 0:
                t0 = time.time()
                result = evaluate(net, aux, val, team=team, eval_batch=a.eval_batch)
                say(step=step, epoch=round(step/epoch, 3), eval=result)
                if whole and first:
                    save(a.out/f"epoch{step//epoch}.pt", net, aux, opt, step, dict(epoch=step//epoch, nll=result["nll"]))
                began += time.time()-t0
            if whole or last or step % a.save_every == 0:
                memories = team.memories(state, mine)
                if first:
                    save(a.out/"latest.pt", net, aux, opt, step, dict(plan=plan, memories=memories))
    finally:
        stream.close()
    if team.n > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
