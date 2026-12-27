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
import json
import math
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import queue
import time
import traceback

import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F

from . import bc_data_v15 as D
from . import keys_v15 as KEYS
from . import model_v15 as M

W_BELIEF, W_CONTACT = 0.5, 0.1
TERMS = ("prefix", "finish", "stick", "chord", "hold")
# Rare events count this many times in the loss of the `soon` heads. The same factor is taken off the logit again
# (rare_loss), so what the head gives remains the true probability.
RARE = dict(zip(M.SOON, (1.0, 8.0, 1.0, 200.0, 100.0, 20.0, 500.0)))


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
        flag[new] = True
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
        got = list(self.pool.map(lambda c: c.take(self.t), self.columns))
        return D.join([g[0] for g in got], self.t), {k: np.stack([g[1][k] for g in got], 1) for k in got[0][1]}, np.stack([g[2] for g in got], 1)

    def _make(self):
        x, y, new = self.arrays()
        ready = lambda v: torch.from_numpy(v).pin_memory() if self.pin else torch.from_numpy(v)                # noqa: E731
        return {k: ready(v) for k, v in x.items()}, {k: ready(v) for k, v in y.items()}, ready(new)

    def __next__(self):
        self._ahead.append(self.maker.submit(self._make))
        return self._ahead.popleft().result()

    def close(self):
        pass


def _serve(line, ahead, *what):
    """One data process: makes its columns of every batch and hands them over in shared memory."""
    kept = deque()                                                         # Windows frees a block with its last handle
    try:
        torch.set_num_threads(1)
        D._low()
        files, batch, t, seed, threads, part, parts, done = what
        stream = Stream(files, batch, t, seed, threads, 0, rank=part, ranks=parts, done=done)
        while True:
            x, y, new = stream.arrays()
            flat = [*(("x", k, v) for k, v in x.items()), *(("y", k, v) for k, v in y.items()), ("new", "", new)]
            at = np.cumsum([0]+[-(-v.nbytes//64)*64 for _, _, v in flat]).tolist()
            block = SharedMemory(create=True, size=at[-1])
            for (_, _, v), i in zip(flat, at):
                np.ndarray(v.shape, v.dtype, block.buf, i)[...] = v
            kept.append(block)
            if len(kept) > ahead+2:
                kept.popleft().close()
            note = block.name, [(g, k, v.dtype.str, v.shape, i) for (g, k, v), i in zip(flat, at)]
            while True:
                try:
                    line.put(note, timeout=5)
                    break
                except queue.Full:
                    if not mp.parent_process().is_alive():
                        block.unlink()
                        return
    except Exception:
        line.put(("", traceback.format_exc()))


class Streams:
    """The batches of Stream from `makers` processes, as a list of parts that lie side by side.

    Made in the training process they would take the interpreter away from the thread that feeds the GPU."""

    def __init__(self, files, batch, t, seed, makers, threads=2, ahead=2, pin=False, rank=0, ranks=1, done=0):
        ctx, self.pin, self.stop = mp.get_context("spawn"), pin, False
        self.lines = [ctx.Queue(ahead) for _ in range(makers)]
        self.jobs = [ctx.Process(target=_serve, args=(q, ahead, files, batch, t, seed, threads, rank+ranks*i, ranks*makers, done),
                                 daemon=True) for i, q in enumerate(self.lines)]
        for q in self.jobs:
            q.start()
        self.taker = ThreadPoolExecutor(1)
        self._ahead = deque(self.taker.submit(self._take) for _ in range(ahead))

    def _take(self):
        out = []
        for line, job in zip(self.lines, self.jobs):
            while True:
                try:
                    name, head = line.get(timeout=2)
                    break
                except queue.Empty:
                    if self.stop or not job.is_alive():
                        raise RuntimeError("a data process is gone; out of memory?") from None
            if not name:
                raise RuntimeError(head)
            block, got = SharedMemory(name=name), {"x": {}, "y": {}, "new": {}}
            for group, k, kind, shape, i in head:
                v = torch.from_numpy(np.ndarray(shape, kind, block.buf, i))
                got[group][k] = v.pin_memory() if self.pin else v.clone()
            del v
            block.close()
            block.unlink()
            out.append((got["x"], got["y"], got["new"][""]))
        return [q[0] for q in out], {k: [q[1][k] for q in out] for k in out[0][1]}, [q[2] for q in out]

    def __next__(self):
        self._ahead.append(self.taker.submit(self._take))
        return self._ahead.popleft().result()

    def close(self):
        """Without this the thread that waits for the next batch would keep the program from ending."""
        self.stop = True
        for q in self.jobs:
            q.terminate()
        self.taker.shutdown(wait=True, cancel_futures=True)
        for line in self.lines:
            try:
                while True:
                    name, _ = line.get(timeout=0.2)
                    if name:
                        SharedMemory(name=name).unlink()
            except (queue.Empty, OSError):
                pass


def columns(batch, rank=0, ranks=1, makers=0):
    """The columns of the whole batch that process `rank` holds, in the order in which it holds them."""
    parts = max(1, makers)
    return torch.cat([torch.arange(batch)[rank+ranks*i::ranks*parts] for i in range(parts)])


def to_device(batch, dev):
    """-> (compact inputs or a list of them, targets, new_match) on dev; the parts of Streams side by side"""
    x, y, new = batch
    go = lambda v: v.to(dev, non_blocking=True)                          # noqa: E731
    if isinstance(x, dict):
        return {k: go(v) for k, v in x.items()}, {k: go(v) for k, v in y.items()}, go(new)
    return ([{k: go(v) for k, v in q.items()} for q in x], {k: torch.cat([go(q) for q in v], 1) for k, v in y.items()},
            torch.cat([go(q) for q in new], 1))


# ------------------------------------------------------------------ loss
def _allowed(bits, n):
    return (bits.long()[:, None] >> torch.arange(n, device=bits.device)) & 1 > 0


def policy_terms(net, f, char, y):
    """Per decision row (sup only): dict name -> (row numbers, nll). f [N, d]."""
    row = torch.nonzero(y["sup"])[:, 0]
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


def _mean(v, ok):
    ok = ok.to(v.dtype)
    return (v*ok).sum()/ok.sum().clamp(min=1)


def rare_loss(logits, y, weight):
    """Binary cross-entropy with `weight` on the positives, lowest at the unweighted probability."""
    z = logits+weight.log()
    return weight*y*F.softplus(-z)+(1-y)*F.softplus(z)


def belief_terms(b: M.Belief, y):
    ok = y["y_future_ok"]
    out = {"tactic": _mean(F.binary_cross_entropy_with_logits(b.tactic.float(), y["y_tactic"].float(), reduction="none").sum(-1), ok)}
    off = y["y_offset"].float()
    for k, (name, logits, edges) in enumerate((("x", b.x, M.X_EDGES), ("y", b.y, M.Y_EDGES))):
        e = torch.tensor(edges, dtype=torch.float32, device=off.device)
        want = torch.bucketize(off[..., k].contiguous(), e)
        out[name] = _mean(F.cross_entropy(logits.float().flatten(0, 1), want.flatten(), reduction="none").view(ok.shape), ok)
    w = torch.tensor([RARE[k] for k in M.SOON], device=b.soon.device)
    on = y["y_soon_ok"].float()
    out["soon"] = ((rare_loss(b.soon.float(), y["y_soon"].float(), w)*on).sum(0)/on.sum(0).clamp(min=1)).sum()
    out["tech"] = _mean(F.cross_entropy(b.tech.float(), y["y_tech"].long(), reduction="none"), y["y_tech_ok"])
    return out


def contact_terms(aux, f, y):
    when, chase, swing = (q.float() for q in aux(f))
    return {"when": _mean(F.cross_entropy(when, y["y_contact"].long(), reduction="none"), y["y_contact_ok"]),
            "chase": _mean(F.binary_cross_entropy_with_logits(chase, y["y_chase"].float(), reduction="none"), y["y_chase_ok"]),
            "swing": _mean(F.smooth_l1_loss(swing, y["y_swing"].float(), reduction="none"), y["y_swing_ok"])}


def losses(net, aux, compact, y, new, state):
    """-> (total, {name: float tensor}, new state)"""
    if isinstance(compact, dict):
        x = D.expand(compact)
    else:
        x = [D.expand(q) for q in compact]
        x = {k: torch.cat([q[k] for q in x], 1) for k in x[0]}
    f, b, state = net.sequence(x, state, new if bool(new.any()) else None)
    y = {k: v.flatten(0, 1) for k, v in y.items()}
    f = f.flatten(0, 1)
    char = x["chars"][..., 0].flatten()-1
    row, terms = policy_terms(net, f, char, y)
    n = max(1, len(row))
    parts = {"p_"+k: v[1].sum()/n for k, v in terms.items()}
    policy = sum(parts.values())
    bel, con = belief_terms(b, y), contact_terms(aux, f, y)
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
def evaluate(net, aux, files, t=1024, team=None):
    """Whole held-out seats, one after the other. Rates are expected counts, i.e. sums of probabilities.

    With a team each card takes a part of the files; all get the result for the whole."""
    net.eval()
    dev = next(net.parameters()).device
    nll, hits, count, each = {}, {}, {}, {}
    want, gives = np.zeros((20, M.N_PREFIX)), np.zeros((20, M.N_PREFIX))
    fin_want, fin_gives = np.zeros(M.N_FINISH), np.zeros(M.N_FINISH)
    turn, held = np.zeros((2, 3)), np.zeros((2, M.N_HOLD))               # a new direction? [time up, event]; how long
    keep = {k: [] for k in ("soon", "soon_y", "soon_ok", "tac", "tac_y", "ok", "dx", "ex", "hb", "hb_y", "near", "me", "foe", "gap", "new")}
    centre = {"x": np.r_[M.X_EDGES[0]-10, np.array(M.X_EDGES)+10.], "y": np.r_[M.Y_EDGES[0]-10, np.array(M.Y_EDGES)+10.]}
    for q in files if team is None else files[team.rank::team.n]:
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
            who = q["char"]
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
                    keys = z["keys"][:, 0][row[at]].cpu()
                    now, event = keys[:, KEYS.STICK], keys[:, KEYS.EVENT] > 0.5
                    stay = (logits.softmax(-1)*now).sum(-1)
                    same = now.gather(1, target[:, None])[:, 0]
                    for i, on in enumerate((~event, event)):
                        on = on & (now.sum(-1) > 0)
                        turn[i] += int(on.sum()), float((1-same)[on].sum()), float((1-stay)[on].sum())
                if k == "hold":
                    held += np.bincount(target, minlength=M.N_HOLD), logits.softmax(-1).sum(0).numpy()
            bel, y = M.Belief(*(v.float().cpu() for v in bel)), {k: v.cpu() for k, v in y.items()}
            median = {}
            for name, logits in (("x", bel.x), ("y", bel.y)):
                median[name] = centre[name][(logits.softmax(-1).cumsum(-1) < 0.5).sum(-1).clamp(max=logits.shape[-1]-1).numpy()]
            keep["dx"].append(np.stack((y["y_offset"][..., 0].numpy(), y["y_offset"][..., 1].numpy()), -1).astype(np.float32))
            keep["ex"].append(np.stack((median["x"], median["y"]), -1).astype(np.float32))
            for k, v in (("soon", bel.soon), ("soon_y", y["y_soon"]), ("soon_ok", y["y_soon_ok"]), ("tac", bel.tactic),
                         ("tac_y", y["y_tactic"]), ("ok", y["y_future_ok"])):
                keep[k].append(v.numpy())
            p = aux(f)[0].float().softmax(-1)[:, :32].view(-1, 8, 4).cpu()
            c = y["y_contact"].numpy()
            keep["hb"].append(((p[:, :, 0].sum(1)+1e-9).log()-(p[:, :, 1].sum(1)+1e-9).log()).numpy())
            keep["hb_y"].append(np.where((c < 32) & y["y_contact_ok"].numpy(), c % 4, 9))
            keep["near"].append(c//4)
            if "y_me" in y:                                                # files of the first trial lack these
                me = y["y_me"].numpy()
                keep["me"].append(me)
                keep["foe"].append(y["y_foe"].numpy())
                keep["gap"].append(y["y_gap"].numpy())
                keep["new"].append((me >= 300) & (me < 310) & np.r_[False, me[:-1] < 50])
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

    def average(self, params):
        """Every gradient becomes its mean over the cards; where a card has no rows for a weight it counts as zero."""
        if self.n == 1:
            return
        flat = torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten() for p in params])
        dist.all_reduce(flat)
        for p, g in zip(params, (flat/self.n).split([p.numel() for p in params])):
            p.grad = g.view_as(p)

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
    return torch.optim.AdamW([dict(params=wide, weight_decay=decay), dict(params=rest, weight_decay=0.0)], lr=lr, betas=(0.9, 0.98))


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
    ap.add_argument("--save-every", type=int, default=500, help="latest.pt")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--loaders", type=int, default=8, help="threads that read files, in each process that does")
    ap.add_argument("--makers", type=int, default=0, help="processes per card that make the batches; 0: none, for tests")
    ap.add_argument("--bf16", action="store_true")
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
            x, y, new = to_device(next(stream), dev)
            waited += time.time()-w
            for g in opt.param_groups:
                g["lr"] = a.lr*rate(step, steps, a.warm)
            with torch.autocast(dev.type, torch.bfloat16, enabled=a.bf16):
                total, parts, state = losses(net, aux, x, y, new, state)
            opt.zero_grad(set_to_none=True)
            total.backward()
            team.average(params)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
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
                result = evaluate(net, aux, val, team=team)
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
