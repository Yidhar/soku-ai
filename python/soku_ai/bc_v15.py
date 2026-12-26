"""V15 behaviour cloning on the files of bc_data_v15.

Each batch column walks through whole matches of ONE own character in chunks; memories are carried from chunk to
chunk and cleared at a new match. The policy loss is the log-likelihood of the player's whole answer at every
decision, without any re-weighting of rare answers, so the network's own rates stay the player's rates.

  loss = policy + belief * (tactics, position, soon, get-up) + contact * (next contact, chase, swing)
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import bc_data_v15 as D
from . import model_v15 as M

W_BELIEF, W_CONTACT = 0.5, 0.1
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
    def __init__(self, files, rng, loader):
        self.files, self.rng, self.loader, self.queue = files, rng, loader, []
        self.next = self._load()
        self._open(random_start=True)

    def _load(self):
        if not self.queue:
            self.queue = [self.files[i] for i in self.rng.permutation(len(self.files))]
        return self.loader.submit(D.Seat, self.queue.pop()["path"])

    def _open(self, random_start=False):
        self.seat, self.next = self.next.result(), self._load()
        self.at = int(self.rng.integers(0, self.seat.n)) if random_start else 0       # columns out of step

    def take(self, t):
        """t rows: compact inputs piece by piece, targets, and the rows where another match begins"""
        parts, new, got = [], [], 0
        while got < t:
            if self.at >= self.seat.n:
                self._open()
                new.append(got)
            a, b = self.at, min(self.seat.n, self.at+t-got)
            parts.append((self.seat.compact(a, b), self.seat.targets(a, b)))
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
    its recordings out among themselves, so each recording comes once before any comes again."""

    def __init__(self, files, batch, t, seed=0, workers=8, ahead=2, pin=False):
        self.pool, self.maker, self.t, self.pin = ThreadPoolExecutor(workers), ThreadPoolExecutor(1), t, pin
        rng = np.random.default_rng(seed)
        self.columns = []
        for c, n in shares(files, batch).items():
            mine = [q for q in files if q["char"] == c]
            mine = [mine[i] for i in rng.permutation(len(mine))]
            self.columns += [Column(mine[i::n] or mine, np.random.default_rng(rng.integers(1 << 62)), self.pool) for i in range(n)]
        self._ahead = deque(self.maker.submit(self._make) for _ in range(ahead))       # one maker: the order is fixed

    def _make(self):
        got = list(self.pool.map(lambda c: c.take(self.t), self.columns))
        x = D.join([g[0] for g in got], self.t)
        y = {k: np.stack([g[1][k] for g in got], 1) for k in got[0][1]}
        ready = lambda v: torch.from_numpy(v).pin_memory() if self.pin else torch.from_numpy(v)                # noqa: E731
        return {k: ready(v) for k, v in x.items()}, {k: ready(v) for k, v in y.items()}, ready(np.stack([g[2] for g in got], 1))

    def __next__(self):
        self._ahead.append(self.maker.submit(self._make))
        return self._ahead.popleft().result()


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
    out, bits = {}, y["mask"][row].to(torch.int32)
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
    x = D.expand(compact)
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
def evaluate(net, aux, files, t=1024):
    """Whole held-out seats, one after the other. Rates are expected counts, i.e. sums of probabilities."""
    net.eval()
    dev = next(net.parameters()).device
    nll, hits, count, each = {}, {}, {}, {}
    want, gives = np.zeros((20, M.N_PREFIX)), np.zeros((20, M.N_PREFIX))
    fin_want, fin_gives = np.zeros(M.N_FINISH), np.zeros(M.N_FINISH)
    keep = {k: [] for k in ("soon", "soon_y", "soon_ok", "tac", "tac_y", "ok", "dx", "ex", "hb", "hb_y", "near", "me", "foe", "gap", "new")}
    centre = {"x": np.r_[M.X_EDGES[0]-10, np.array(M.X_EDGES)+10.], "y": np.r_[M.Y_EDGES[0]-10, np.array(M.Y_EDGES)+10.]}
    for q in files:
        seat, state = D.Seat(q["path"]), None
        for a in range(0, seat.n, t):
            b = min(seat.n, a+t)
            z = {k: torch.from_numpy(np.asarray(v))[:, None].to(dev) for k, v in {**seat.inputs(a, b), **seat.targets(a, b)}.items()}
            x = {k: z[k] for k in (*M.INPUT_FLOATS, *M.INPUT_IDS, "flags")}
            f, bel, state = net.sequence(x, state)
            state = M.State(*state[:3], None)
            y, f = {k: v[:, 0] for k, v in z.items() if k not in x}, f[:, 0]
            char = z["chars"][:, 0, 0]-1
            _, terms = policy_terms(net, f, char, y)
            who = q["char"]
            own = each.setdefault(who, [0, 0.0])
            for k, (_, loss, logits, target) in terms.items():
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
    k = {n: np.concatenate(v) for n, v in keep.items() if v}
    n = max(1, count["prefix"]+count["finish"])
    out = {"decisions": n, "nll": sum(nll.values())/n, **{"nll_"+q: nll[q]/max(1, count[q]) for q in nll},
           **{"acc_"+q: hits[q]/max(1, count[q]) for q in nll}}
    out["nll_by_char"] = {c: round(v/max(1, m), 3) for c, (m, v) in sorted(each.items())}
    out["prefix_rate"] = {c: {M.X.MOTIONS[i]: [int(want[c, i]), round(float(gives[c, i]), 1)] for i in range(M.N_PREFIX)}
                          for c in sorted(each)}
    out["finish_rate"] = {M.FINISH[i]: [int(fin_want[i]), round(float(fin_gives[i]), 1)] for i in range(M.N_FINISH)}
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
def few(files, n):
    """About n seats, the same number of every character."""
    chars = sorted({q["char"] for q in files})
    return [q for c in chars for q in [z for z in files if z["char"] == c][:max(1, n//len(chars))]]


def optimiser(net, aux, lr, decay=0.01):
    named = [*net.named_parameters(), *(("aux."+k, v) for k, v in aux.named_parameters())]
    wide = [p for k, p in named if p.dim() == 2 and not k.startswith(("char.", "act.", "card.", "obj.", "sky."))]
    rest = [p for k, p in named if not any(p is q for q in wide)]
    return torch.optim.AdamW([dict(params=wide, weight_decay=decay), dict(params=rest, weight_decay=0.0)], lr=lr, betas=(0.9, 0.98))


def save(path, net, aux, opt, step, info):
    tmp = Path(path).with_suffix(".tmp")
    torch.save(dict(version=M.VERSION, features=M.FV.SCHEMA, data=D.SCHEMA, config=net.config, net=net.state_dict(),
                    aux=aux.state_dict(), opt=opt.state_dict() if opt else None, step=step, info=info), tmp)
    os.replace(tmp, path)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["version"], ck["features"]) != (M.VERSION, M.FV.SCHEMA):
        raise ValueError("checkpoint of another network or feature version")
    net = M.ActorV15(**ck["config"])
    net.load_state_dict(ck["net"])
    return net, ck


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--train-seats", type=int, default=0)
    ap.add_argument("--val-seats", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resume", action="store_true", help="go on from OUT/latest.pt; the data order starts anew")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    D._low()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    train, val = seats(a.data)
    if a.train_seats:
        train = few(train, a.train_seats)
    val = few(val, a.val_seats)
    dev, done = torch.device(a.device), 0
    net, aux = M.ActorV15().to(dev), M.ContactAux().to(dev)
    opt = optimiser(net, aux, a.lr)
    if a.resume and (a.out/"latest.pt").exists():
        ck = torch.load(a.out/"latest.pt", map_location=dev, weights_only=True)
        net.load_state_dict(ck["net"])
        aux.load_state_dict(ck["aux"])
        opt.load_state_dict(ck["opt"])
        done = ck["step"]
    stream = Stream(train, a.batch, a.chunk, a.seed+done, pin=dev.type == "cuda")
    state, log = None, open(a.out/"log.jsonl", "a", encoding="utf-8")
    params = [*net.parameters(), *aux.parameters()]

    def say(**q):
        print(json.dumps(q), flush=True)
        log.write(json.dumps(q)+"\n")
        log.flush()
    say(train=len(train), val=len(val), rows=sum(q["rows"] for q in train), args={k: str(v) for k, v in vars(a).items()})
    mean, since, began, waited = {}, 0, time.time(), 0.0
    for step in range(done+1, a.steps+1):
        w = time.time()
        x, y, new = next(stream)
        x, y = ({k: v.to(dev, non_blocking=True) for k, v in q.items()} for q in (x, y))
        waited += time.time()-w
        lr = a.lr*min(1.0, step/a.warm)*(0.05+0.95*0.5*(1+math.cos(math.pi*min(1.0, step/a.steps))))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(dev.type, torch.bfloat16, enabled=a.bf16):
            total, parts, state = losses(net, aux, x, y, new.to(dev), state)
        opt.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"step {step}: gradient not finite")
        opt.step()
        for k, v in {**parts, "norm": norm}.items():
            mean[k] = mean.get(k, 0.0)+v
        since += 1
        if step % 50 == 0:
            spent = time.time()-began
            say(step=step, rows_per_s=round(a.batch*a.chunk*(step-done)/spent), waiting=round(waited/spent, 3),
                **{k: round(float(v)/since, 4) for k, v in mean.items()})
            mean, since = {}, 0
        if step % a.eval_every == 0 or step == a.steps:
            say(step=step, eval=evaluate(net, aux, val))
            save(a.out/"latest.pt", net, aux, opt, step, {})


if __name__ == "__main__":
    main()
