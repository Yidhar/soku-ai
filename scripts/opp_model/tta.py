"""Step 3: round-gap test-time adaptation of the opponent adapter, measured on human replays.

    PYTHONPATH=python python scripts/opp_model/tta.py

For every (match, observer side) unit: adapt ONLY the adapter (FiLM gamma/beta and the output
bias) on the samples of round 1 for S full-batch gradient steps and score round 2 (and: adapt on
rounds 1+2, score round 3).  The optimiser / learning rate is chosen on the held-out `dev`
TRAINING matches, then everything is reported on the BC validation matches.

Controls: wrong opponent (adapt on round 1 of another match), oracle (adapt on the evaluated
round itself), output-bias-only and FiLM-only adaptation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

STEPS = (3, 10, 30, 100)
GRID = [("adam", lr) for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)] + \
       [("sgd", lr) for lr in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]
ORACLE_CONV = (("adam", 0.03), 300)      # "converged" oracle: capacity of the adapter on the evaluated round
MODES = ("film+bias", "bias", "film")
MIN_ROUND = 150          # stored samples a round needs to be adapted on / evaluated
MIN_SUBSET = 10          # samples a unit needs in a subset to enter that subset's per-match mean
N_DONORS = 3             # wrong-opponent donors per unit (metrics averaged over them)
N_BOOT = 2000


def cfg_name(cfg):
    return f"{cfg[0]}:{cfg[1]:g}"


# ----------------------------------------------------------------------------------------------
# adapter
# ----------------------------------------------------------------------------------------------

class Adapter:
    """The adapted parameters on top of the frozen head: logits = (H*(1+gamma)+beta) W^T + bias."""

    def __init__(self, head):
        self.W = head.out.weight.detach().clone()
        self.b0 = head.out.bias.detach().clone()
        self.hidden = self.W.shape[1]

    def init(self):
        return (torch.zeros(self.hidden), torch.zeros(self.hidden), self.b0.clone())

    def logits(self, H, p):
        gamma, beta, bias = p
        return F.linear(H * (1.0 + gamma) + beta, self.W, bias)

    def adapt(self, H, y, cfg, mode, steps=STEPS):
        """Full-batch gradient steps on (H, y); returns {S: params} snapshots along one trajectory."""
        gamma, beta, bias = self.init()
        train = []
        if "film" in mode:
            train += [gamma.requires_grad_(), beta.requires_grad_()]
        if "bias" in mode:
            train += [bias.requires_grad_()]
        kind, lr = cfg
        opt = torch.optim.Adam(train, lr=lr) if kind == "adam" else torch.optim.SGD(train, lr=lr)
        snaps = {}
        for s in range(1, max(steps) + 1):
            loss = F.cross_entropy(self.logits(H, (gamma, beta, bias)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if s in steps:
                snaps[s] = (gamma.detach().clone(), beta.detach().clone(), bias.detach().clone())
        return snaps

    @torch.no_grad()
    def score(self, H, y, masks, p):
        """{subset: (n, nll_sum, hit_sum)} of the adapter `p` on (H, y)."""
        lp = F.log_softmax(self.logits(H, p), 1)
        nll = -lp.gather(1, y[:, None])[:, 0]
        nll = torch.nan_to_num(nll, nan=50.0, posinf=50.0).clamp_max(50.0)     # diverged runs stay finite
        hit = (lp.argmax(1) == y).to(torch.float32)
        return {k: (int(m.sum()), float(nll[m].sum()), float(hit[m].sum())) for k, m in masks.items()}


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------

@torch.no_grad()
def prepare(head, stems, scheme="base"):
    """Per unit and round: hidden activations (everything before the adapter), labels, subset masks."""
    out = []
    for u in C.load_units(stems, scheme=scheme):
        x = torch.from_numpy(u["feat"].astype(np.float32))
        c = torch.full((len(x),), u["opp_char"], dtype=torch.long)
        H = head.hidden(x, c)
        y = torch.from_numpy(u["label"].astype(np.int64))
        masks = {k: torch.from_numpy(v) for k, v in C.subset_masks(u).items()}
        rounds = {}
        for r in sorted(set(u["round"].tolist())):
            sel = torch.from_numpy(u["round"] == r)
            if int(sel.sum()) >= MIN_ROUND:
                rounds[int(r)] = dict(H=H[sel], y=y[sel], masks={k: m[sel] for k, m in masks.items()},
                                      first=int(u["frame"][u["round"] == r][0]),
                                      last=int(u["frame"][u["round"] == r][-1]))
        out.append(dict(stem=u["stem"], side=u["side"], opp_char=u["opp_char"], me_char=u["me_char"],
                        rounds=rounds))
    return out


def load_head(scheme="base"):
    ck = torch.load(C.OUT / f"base{C.suffix(scheme)}.pt", map_location="cpu", weights_only=True)
    head = C.make_head(ck["config"]["feat_dim"], n_classes=ck["config"]["n_classes"])
    head.load_state_dict(ck["state_dict"])
    return head.eval().requires_grad_(False)


def cat_rounds(u, rs):
    return torch.cat([u["rounds"][r]["H"] for r in rs]), torch.cat([u["rounds"][r]["y"] for r in rs])


def pick_donors(units, rng):
    """Wrong-opponent donors: units of OTHER matches with a usable round 1; prefer the same
    (opponent character, observer character), then the same opponent character, then anything."""
    usable = [i for i, u in enumerate(units) if 0 in u["rounds"] and 1 in u["rounds"]]
    donors, tiers = {}, {}
    for i, u in enumerate(units):
        if not (0 in u["rounds"] and 1 in u["rounds"]):
            continue
        other = [j for j in usable if units[j]["stem"] != u["stem"]]
        t1 = [j for j in other if units[j]["opp_char"] == u["opp_char"] and units[j]["me_char"] == u["me_char"]]
        t2 = [j for j in other if units[j]["opp_char"] == u["opp_char"]]
        pool, tier = (t1, "same_matchup") if t1 else (t2, "same_opp_char") if t2 else (other, "any")
        k = min(N_DONORS, len(pool))
        donors[i] = [pool[j] for j in rng.choice(len(pool), size=k, replace=False)]
        tiers[i] = tier
    return donors, tiers


# ----------------------------------------------------------------------------------------------
# aggregation: mean over matches, bootstrap over matches
# ----------------------------------------------------------------------------------------------

def per_match(units, recs, key, subset):
    """{stem: [(n, nll_mean, top1)] over the match's units} for record `key`."""
    out = {}
    for u, r in zip(units, recs):
        if r is None or key not in r:
            continue
        n, s_nll, s_hit = r[key][subset]
        if n < (1 if subset == "all" else MIN_SUBSET):
            continue
        out.setdefault(u["stem"], []).append((n, s_nll, s_hit))
    return out


def _boot(v, idx):
    """mean and percentile CI of per-match values v (nan = missing) under match resampling idx."""
    with np.errstate(invalid="ignore"):
        b = np.nanmean(v[idx], axis=1)
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return dict(mean=float(np.nanmean(v)), lo=float(lo), hi=float(hi))


def _boot_ratio(num, den, idx):
    b = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(num.sum() / max(den.sum(), 1e-9)), lo=float(lo), hi=float(hi))


def compare(units, recs, key_a, key_b, subset, rng):
    """Paired comparison a -> b (a = reference, b = treatment) on one subset.

    macro: per unit mean -> mean over the match's units -> mean over matches (the reported number).
    micro: all samples pooled.  Both with a 95% bootstrap CI over matches.
    gain_nll = a - b (positive = b is better); gain_top1 = b - a.
    """
    A, B = per_match(units, recs, key_a, subset), per_match(units, recs, key_b, subset)
    stems = sorted(set(A) & set(B))
    if not stems:
        return None
    M = len(stems)

    def macro(D, j):
        return np.array([np.mean([t[j] / t[0] for t in D[s]]) for s in stems])

    def sums(D, j):
        return np.array([sum(t[j] for t in D[s]) for s in stems], dtype=np.float64)

    idx = rng.integers(0, M, size=(N_BOOT, M))
    a_nll, b_nll, a_top, b_top = macro(A, 1), macro(B, 1), macro(A, 2), macro(B, 2)
    n = sums(A, 0)
    out = dict(
        n_matches=M, n_samples=int(n.sum()),
        nll_ref=_boot(a_nll, idx), nll=_boot(b_nll, idx), gain_nll=_boot(a_nll - b_nll, idx),
        top1_ref=_boot(a_top, idx), top1=_boot(b_top, idx), gain_top1=_boot(b_top - a_top, idx),
        frac_matches_improved=float(np.mean(b_nll < a_nll)),
        micro=dict(
            nll_ref=_boot_ratio(sums(A, 1), n, idx), nll=_boot_ratio(sums(B, 1), n, idx),
            gain_nll=_boot_ratio(sums(A, 1) - sums(B, 1), n, idx),
            top1_ref=_boot_ratio(sums(A, 2), n, idx), top1=_boot_ratio(sums(B, 2), n, idx),
            gain_top1=_boot_ratio(sums(B, 2) - sums(A, 2), n, idx),
        ),
    )
    return out


# ----------------------------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------------------------

def sweep_unit(ad, u):
    if not (0 in u["rounds"] and 1 in u["rounds"]):
        return None
    r1, r2 = u["rounds"][0], u["rounds"][1]
    rec = {"none": ad.score(r2["H"], r2["y"], r2["masks"], ad.init())}
    for mode in MODES:
        for cfg in GRID:
            for s, p in ad.adapt(r1["H"], r1["y"], cfg, mode).items():
                rec[f"{mode}|{cfg_name(cfg)}|{s}"] = ad.score(r2["H"], r2["y"], r2["masks"], p)
    return rec


_W = {}


def _sweep_stem(args):
    """Pool worker: the sweep records of both observer sides of one match."""
    stem, scheme = args
    if "head" not in _W:
        C.lower_priority()
        torch.set_num_threads(1)
        _W["head"] = load_head(scheme)
        _W["ad"] = Adapter(_W["head"])
    return [(u["stem"], u["side"], sweep_unit(_W["ad"], u)) for u in prepare(_W["head"], [stem], scheme)]


def sweep(units, stems, scheme, workers, log):
    """Dev sweep: post-adaptation round-2 NLL for every (mode, optimiser, lr, S).  Cached on disk."""
    import hashlib
    sfx = C.suffix(scheme)
    key = hashlib.sha1(
        (C.OUT / f"base{sfx}.pt").read_bytes()
        + json.dumps([GRID, STEPS, MODES, MIN_ROUND, sorted(stems)]).encode()
    ).hexdigest()
    cache = C.OUT / f"dev_sweep{sfx}.json"
    if cache.exists():
        c = json.loads(cache.read_text())
        if c["key"] == key:
            log("  dev sweep: using cache")
            return c["recs"]
    t0 = time.time()
    got = {}
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_sweep_stem, [(s, scheme) for s in stems])):
                got.update({(st, sd): r for st, sd, r in res})
                if (i + 1) % 20 == 0:
                    log(f"  dev sweep {i + 1}/{len(stems)} matches ({time.time() - t0:.0f}s)")
    else:
        for i, s in enumerate(stems):
            got.update({(st, sd): r for st, sd, r in _sweep_stem((s, scheme))})
    recs = [got[(u["stem"], u["side"])] for u in units]
    cache.write_text(json.dumps(dict(key=key, recs=recs)))
    return recs


def select(units, recs):
    """Per (mode, S): the grid entry with the lowest mean (over matches) round-2 NLL on dev."""
    table, chosen = {}, {}
    base = per_match(units, recs, "none", "all")
    stems = sorted(base)
    ref = float(np.mean([np.mean([t[1] / t[0] for t in base[s]]) for s in stems]))
    for mode in MODES:
        table[mode], chosen[mode] = {}, {}
        for s in STEPS:
            row = {}
            for cfg in GRID:
                D = per_match(units, recs, f"{mode}|{cfg_name(cfg)}|{s}", "all")
                row[cfg_name(cfg)] = float(np.mean([np.mean([t[1] / t[0] for t in D[k]]) for k in stems]))
            table[mode][str(s)] = row
            best = min(GRID, key=lambda c: row[cfg_name(c)])
            chosen[mode][s] = best
    return ref, table, chosen


def eval_unit(ad, u, chosen):
    """Every condition that only needs this unit's own data.  Returns (records, round-1 adapters)."""
    R = u["rounds"]
    if not (0 in R and 1 in R):
        return None, None

    def per_cfg(H, y, mode):
        by_cfg = {}
        for s in STEPS:
            cfg = chosen[mode][s]
            if cfg not in by_cfg:
                by_cfg[cfg] = ad.adapt(H, y, cfg, mode)
        return {s: by_cfg[chosen[mode][s]][s] for s in STEPS}

    r1, r2 = R[0], R[1]
    ev = lambda p, r=r2: ad.score(r["H"], r["y"], r["masks"], p)   # noqa: E731
    rec = {"none": ev(ad.init())}
    main = per_cfg(r1["H"], r1["y"], "film+bias")
    oracle = per_cfg(r2["H"], r2["y"], "film+bias")
    bias = per_cfg(r1["H"], r1["y"], "bias")
    film = per_cfg(r1["H"], r1["y"], "film")
    oc_cfg, oc_steps = ORACLE_CONV
    rec["oracle_conv"] = ev(ad.adapt(r2["H"], r2["y"], oc_cfg, "film+bias", steps=(oc_steps,))[oc_steps])
    rec["oracle_conv_bias"] = ev(ad.adapt(r2["H"], r2["y"], oc_cfg, "bias", steps=(oc_steps,))[oc_steps])
    for s in STEPS:
        rec[f"adapt|{s}"] = ev(main[s])
        rec[f"oracle|{s}"] = ev(oracle[s])
        rec[f"bias|{s}"] = ev(bias[s])
        rec[f"film|{s}"] = ev(film[s])
    if 2 in R:
        r3 = R[2]
        ev3 = lambda p: ad.score(r3["H"], r3["y"], r3["masks"], p)   # noqa: E731
        rec["r3_none"] = ev3(ad.init())
        H12, y12 = cat_rounds(u, (0, 1))
        a12 = per_cfg(H12, y12, "film+bias")
        a2 = per_cfg(r2["H"], r2["y"], "film+bias")
        o3 = per_cfg(r3["H"], r3["y"], "film+bias")
        for s in STEPS:
            rec[f"r3_adapt12|{s}"] = ev3(a12[s])          # adapt on rounds 1+2
            rec[f"r3_adapt1|{s}"] = ev3(main[s])          # adapt on round 1 only
            rec[f"r3_adapt2|{s}"] = ev3(a2[s])            # adapt on round 2 only
            rec[f"r3_oracle|{s}"] = ev3(o3[s])
    return rec, {s: tuple(t.numpy() for t in main[s]) for s in STEPS}


def _eval_stem(args):
    """Pool worker: eval_unit for both observer sides of one match."""
    stem, scheme, chosen = args
    if "head" not in _W:
        C.lower_priority()
        torch.set_num_threads(1)
        _W["head"] = load_head(scheme)
        _W["ad"] = Adapter(_W["head"])
    return [(u["stem"], u["side"], *eval_unit(_W["ad"], u, chosen)) for u in prepare(_W["head"], [stem], scheme)]


def run_eval(ad, units, stems, chosen, scheme, workers, rng, log):
    """All conditions on the evaluation units with the dev-chosen settings."""
    t0 = time.time()
    got = {}
    jobs = [(s, scheme, chosen) for s in stems]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_eval_stem, jobs)):
                got.update({(st, sd): (r, p) for st, sd, r, p in res})
                if (i + 1) % 40 == 0:
                    log(f"  eval {i + 1}/{len(stems)} matches ({time.time() - t0:.0f}s)")
    else:
        for j in jobs:
            got.update({(st, sd): (r, p) for st, sd, r, p in _eval_stem(j)})
    # wrong opponent: the round-1 adapter of other matches, scored on this unit's round 2
    donors, tiers = pick_donors(units, rng)
    recs = []
    for i, u in enumerate(units):
        rec = got[(u["stem"], u["side"])][0]
        if rec is not None:
            r2 = u["rounds"][1]
            for s in STEPS:
                ws = []
                for j in donors[i]:
                    p = tuple(torch.from_numpy(t) for t in got[(units[j]["stem"], units[j]["side"])][1][s])
                    ws.append(ad.score(r2["H"], r2["y"], r2["masks"], p))
                # average the sufficient statistics over the donors
                rec[f"wrong|{s}"] = {k: (ws[0][k][0], float(np.mean([w[k][1] for w in ws])),
                                         float(np.mean([w[k][2] for w in ws]))) for k in ws[0]}
        recs.append(rec)
    return recs, tiers


def summarise(units, recs, rng):
    out = {"r1_to_r2": {}, "r3": {}}
    out["oracle_converged"] = {
        "film+bias": {sub: compare(units, recs, "none", "oracle_conv", sub, rng) for sub in C.SUBSETS},
        "bias": {sub: compare(units, recs, "none", "oracle_conv_bias", sub, rng) for sub in C.SUBSETS},
    }
    for s in STEPS:
        d = {}
        for cond in ("adapt", "wrong", "oracle", "bias", "film"):
            d[cond] = {sub: compare(units, recs, "none", f"{cond}|{s}", sub, rng) for sub in C.SUBSETS}
        # paired contrasts (positive gain_nll = the second is better than the first)
        d["adapt_vs_wrong"] = {sub: compare(units, recs, f"wrong|{s}", f"adapt|{s}", sub, rng) for sub in C.SUBSETS}
        d["adapt_vs_bias"] = {sub: compare(units, recs, f"bias|{s}", f"adapt|{s}", sub, rng) for sub in C.SUBSETS}
        out["r1_to_r2"][str(s)] = d
        d3 = {}
        for cond in ("r3_adapt12", "r3_adapt1", "r3_adapt2", "r3_oracle"):
            d3[cond] = {sub: compare(units, recs, "r3_none", f"{cond}|{s}", sub, rng) for sub in C.SUBSETS}
        d3["adapt12_vs_adapt1"] = {sub: compare(units, recs, f"r3_adapt1|{s}", f"r3_adapt12|{s}", sub, rng)
                                   for sub in C.SUBSETS}
        out["r3"][str(s)] = d3
    return out


def timing(head, ad, units, chosen):
    """Wall-clock cost of the adaptation on ONE CPU thread (torch.set_num_threads(1) is active)."""
    sizes = sorted(len(u["rounds"][0]["y"]) for u in units if 0 in u["rounds"])
    med, big = sizes[len(sizes) // 2], sizes[-1]
    out = dict(threads=torch.get_num_threads(), round1_samples_median=med, round1_samples_max=big)
    g = torch.Generator().manual_seed(0)
    for name, n in (("median_round", med), ("largest_round", big), ("two_largest_rounds", 2 * big)):
        x = torch.randn(n, head.inp.in_features, generator=g)
        c = torch.zeros(n, dtype=torch.long)
        y = torch.randint(0, ad.W.shape[0], (n,), generator=g)
        t = time.perf_counter()
        for _ in range(20):
            with torch.no_grad():
                H = head.hidden(x, c)
        hidden_ms = (time.perf_counter() - t) / 20 * 1e3
        res = dict(n_samples=n, hidden_precompute_ms=hidden_ms)
        for kind in ("adam", "sgd"):
            cfg = (kind, 0.01)
            ad.adapt(H, y, cfg, "film+bias", steps=(20,))            # warm-up
            t = time.perf_counter()
            ad.adapt(H, y, cfg, "film+bias", steps=(200,))
            res[f"ms_per_step_{kind}_cached_hidden"] = (time.perf_counter() - t) / 200 * 1e3
        # no caching: every step runs the whole head from the stored 256-d backbone features
        gamma = torch.zeros(ad.hidden, requires_grad=True)
        beta = torch.zeros(ad.hidden, requires_grad=True)
        bias = ad.b0.clone().requires_grad_()
        opt = torch.optim.Adam([gamma, beta, bias], lr=0.01)
        t = time.perf_counter()
        for _ in range(100):
            with torch.no_grad():
                Hn = head.hidden(x, c)
            loss = F.cross_entropy(ad.logits(Hn, (gamma, beta, bias)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        res["ms_per_step_adam_from_features"] = (time.perf_counter() - t) / 100 * 1e3
        res["total_ms_by_S"] = {
            str(s): hidden_ms + s * res[f"ms_per_step_{chosen['film+bias'][s][0]}_cached_hidden"] for s in STEPS
        }
        out[name] = res
    return out


def round_gaps(units):
    """Frames between the last stored sample of a round and the first of the next (+HORIZON cut)."""
    gaps = []
    for u in units:
        rs = sorted(u["rounds"])
        for a, b in zip(rs, rs[1:]):
            if b == a + 1:
                gaps.append(u["rounds"][b]["first"] - u["rounds"][a]["last"] - C.HORIZON)
    g = np.array(gaps)
    return dict(n=len(g), median_frames=float(np.median(g)), p05_frames=float(np.percentile(g, 5)),
                min_frames=int(g.min()), median_seconds=float(np.median(g) / 60.0),
                note="non-fought frames between two rounds (KO animation + round intro), 60 fps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scheme", default="base", choices=sorted(C.SCHEMES))
    ap.add_argument("--workers", type=int, default=8, help="processes of the dev sweep (<= 12)")
    a = ap.parse_args()
    if not 1 <= a.workers <= 12:
        raise SystemExit("workers must be in 1..12")
    sfx = C.suffix(a.scheme)
    C.lower_priority()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    logf = open(C.OUT / f"tta{sfx}.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    split = json.loads((C.OUT / "split.json").read_text())
    head = load_head(a.scheme)
    ad = Adapter(head)

    t0 = time.time()
    dev = prepare(head, split["dev"], a.scheme)
    log(f"dev: {len(dev)} units prepared ({time.time() - t0:.0f}s)")
    dev_recs = sweep(dev, split["dev"], a.scheme, a.workers, log)
    dev_ref, table, chosen = select(dev, dev_recs)
    log(f"dev round-2 NLL without adaptation: {dev_ref:.4f}")
    for mode in MODES:
        for s in STEPS:
            row = table[mode][str(s)]
            log(f"  {mode:9s} S={s:3d} chosen {cfg_name(chosen[mode][s]):10s} -> {row[cfg_name(chosen[mode][s])]:.4f}   "
                + " ".join(f"{k}={v:.4f}" for k, v in row.items()))
    rng = np.random.default_rng(a.seed)
    dev_eval, _ = run_eval(ad, dev, split["dev"], chosen, a.scheme, a.workers, np.random.default_rng(a.seed + 1), log)
    dev_summary = summarise(dev, dev_eval, rng)
    del dev_recs

    val = prepare(head, split["val"], a.scheme)
    log(f"val: {len(val)} units prepared ({time.time() - t0:.0f}s)")
    val_recs, tiers = run_eval(ad, val, split["val"], chosen, a.scheme, a.workers, np.random.default_rng(a.seed + 2), log)
    val_summary = summarise(val, val_recs, rng)

    def counts(units):
        r12 = [u for u in units if 0 in u["rounds"] and 1 in u["rounds"]]
        r123 = [u for u in r12 if 2 in u["rounds"]]
        return dict(
            units=len(units), matches=len({u["stem"] for u in units}),
            units_r1_r2=len(r12), matches_r1_r2=len({u["stem"] for u in r12}),
            units_r3=len(r123), matches_r3=len({u["stem"] for u in r123}),
            samples_round1=int(sum(len(u["rounds"][0]["y"]) for u in r12)),
            samples_round2=int(sum(len(u["rounds"][1]["y"]) for u in r12)),
            samples_round3=int(sum(len(u["rounds"][2]["y"]) for u in r123)),
        )

    tier_counts = {}
    for t in tiers.values():
        tier_counts[t] = tier_counts.get(t, 0) + 1
    result = dict(
        setup=dict(
            steps=list(STEPS), grid=[cfg_name(c) for c in GRID], modes=list(MODES),
            oracle_converged=f"{cfg_name(ORACLE_CONV[0])} x {ORACLE_CONV[1]} steps on the evaluated round itself",
            min_round_samples=MIN_ROUND, min_subset_samples=MIN_SUBSET, n_boot=N_BOOT, n_donors=N_DONORS,
            scheme=a.scheme, horizon=C.HORIZON, stride=C.STRIDE, obs_delay=C.OBS_DELAY,
            adapted_params="FiLM gamma, beta (128 each) + output bias (12); full-batch steps from the base adapter",
            dev=counts(dev), val=counts(val), wrong_opponent_donor_tier_val=tier_counts,
            aggregation="per unit -> mean over the match's two observer sides -> mean over matches; "
                        "95% percentile bootstrap over matches; 'micro' pools all samples",
        ),
        lr_selection=dict(
            dev_round2_nll_no_adaptation=dev_ref, dev_round2_nll_after=table,
            chosen={m: {str(s): cfg_name(c) for s, c in v.items()} for m, v in chosen.items()},
        ),
        dev=dev_summary,
        val=val_summary,
        timing=timing(head, ad, val, chosen),
        round_gap=round_gaps(val),
    )
    base = json.loads((C.OUT / f"base_metrics{sfx}.json").read_text())
    result["base"] = {k: base[k] for k in ("sizes", "best_epoch", "config", "classes", "label_freq_val",
                                           "model", "baselines", "val_per_class")}
    (C.OUT / f"results{sfx}.json").write_text(json.dumps(result, indent=1))

    # per-unit records for later analysis
    per_unit = [dict(stem=u["stem"], side=u["side"], opp_char=u["opp_char"], me_char=u["me_char"],
                     rec=r) for u, r in zip(val, val_recs) if r is not None]
    (C.OUT / f"val_per_unit{sfx}.json").write_text(json.dumps(per_unit))

    def fmt(c, k):
        return f"{c[k]['mean']:+.4f} [{c[k]['lo']:+.4f},{c[k]['hi']:+.4f}]" if c else "n/a"

    for s in STEPS:
        d = val_summary["r1_to_r2"][str(s)]
        log(f"S={s} ({cfg_name(chosen['film+bias'][s])})")
        for cond in ("adapt", "wrong", "oracle", "bias", "film", "adapt_vs_wrong", "adapt_vs_bias"):
            for sub in C.SUBSETS:
                c = d[cond][sub]
                if c:
                    log(f"  {cond:15s} {sub:9s} M={c['n_matches']:3d} nll {c['nll_ref']['mean']:.4f}->{c['nll']['mean']:.4f} "
                        f"gain {fmt(c, 'gain_nll')}  top1 {c['top1_ref']['mean']:.4f}->{c['top1']['mean']:.4f} "
                        f"gain {fmt(c, 'gain_top1')}")
    for mode, d in val_summary["oracle_converged"].items():
        for sub in C.SUBSETS:
            c = d[sub]
            log(f"  oracle_converged {mode:9s} {sub:9s} nll {c['nll_ref']['mean']:.4f}->{c['nll']['mean']:.4f} "
                f"gain {fmt(c, 'gain_nll')}  top1 {c['top1_ref']['mean']:.4f}->{c['top1']['mean']:.4f}")
    log(json.dumps(result["timing"], indent=1))
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
