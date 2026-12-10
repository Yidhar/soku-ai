"""SUPPLEMENTARY (not part of the specified experiment): model-free check of how much one round of
an opponent's behaviour says about the next round, using plain counts instead of a gradient-adapted
head.  No backbone features are used.

  A. sample level: the class-transition table P(label | class the delayed view shows), 12 classes.
     baseline = per-opponent-character table of the fit matches; personalised = that table as a
     Dirichlet prior (strength tau) updated with the opponent's round-1 counts.
  B. event level:
     wake-up   - which wake-up option the opponent takes after a knockdown (197 fwd / 198 back / 199 in place)
     postblock - the opponent's action class 12 frames after leaving blockstun
     baseline = per-character choice frequencies; personalised = prior updated with round-1 counts.

tau (and the prior smoothing) are chosen on the held-out dev TRAINING matches; numbers are reported
on the BC validation matches as mean over matches with a bootstrap CI over matches.

    PYTHONPATH=python python scripts/opp_model/habit_counts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import tta as T  # noqa: E402

K = C.N_CLASSES
TAUS_TABLE = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
TAUS_EVENT = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 300.0)
PRIOR_STRENGTH = (10.0, 100.0, 1000.0, 10000.0)        # pseudo-counts of the global table in a per-character table
WAKE = (197, 198, 199)
POSTBLOCK_LAG = 12        # frames after the end of blockstun at which the opponent's class is read


# ----------------------------------------------------------------------------------------------
# per-unit, per-round sufficient statistics
# ----------------------------------------------------------------------------------------------

def unit_stats(u):
    """{round: dict(table samples, wake-up events, post-block events)} of one unit."""
    out = {}
    for r in sorted(set(u["round"].tolist())):
        m = u["round"] == r
        if int(m.sum()) < T.MIN_ROUND:
            continue
        frame, act, cur = u["frame"][m], u["cur_act"][m].astype(np.int64), u["cur"][m].astype(np.int64)
        obs = u["obs"][m].astype(np.int64)
        obs = np.where(obs < 0, K, obs)                       # unknown -> extra row
        lab = u["label"][m].astype(np.int64)
        masks = {k: v[m] for k, v in C.subset_masks(u).items()}
        contiguous = np.zeros(len(frame), dtype=bool)
        contiguous[1:] = (frame[1:] - frame[:-1]) == C.STRIDE
        prev_act = np.concatenate(([-1], act[:-1]))
        prev_cur = np.concatenate(([-1], cur[:-1]))
        is_wake = np.isin(act, WAKE)
        wake_on = contiguous & is_wake & ~np.isin(prev_act, WAKE)
        # post-block: what the opponent is doing POSTBLOCK_LAG frames after blockstun ended
        off = np.flatnonzero(contiguous & (prev_cur == 5) & (cur != 5))
        tgt = off + POSTBLOCK_LAG // C.STRIDE
        ok = tgt < len(frame)
        off, tgt = off[ok], tgt[ok]
        tgt = tgt[(frame[tgt] - frame[off]) == POSTBLOCK_LAG]
        out[int(r)] = dict(
            obs=obs, lab=lab, masks=masks,
            wake=(act[wake_on] - WAKE[0]),                    # 0 fwd, 1 back, 2 in place
            postblock=cur[tgt],
        )
    return out


def table_counts(st):
    n = np.zeros((K + 1, K))
    np.add.at(n, (st["obs"], st["lab"]), 1.0)
    return n


def event_counts(ev, k):
    return np.bincount(ev, minlength=k).astype(np.float64)


def score_table(P, st):
    """{subset: (n, nll_sum, hit_sum)} of table P [K+1, K] on a round's samples."""
    p = P[st["obs"], st["lab"]]
    nll = -np.log(np.maximum(p, 1e-12))
    hit = P[st["obs"]].argmax(1) == st["lab"]
    return {k: (int(m.sum()), float(nll[m].sum()), float(hit[m].sum())) for k, m in st["masks"].items()}


def score_events(p, ev):
    if len(ev) == 0:
        return {"all": (0, 0.0, 0.0)}
    nll = -np.log(np.maximum(p[ev], 1e-12))
    return {"all": (len(ev), float(nll.sum()), float((p.argmax() == ev).sum()))}


def norm(x):
    return x / x.sum(-1, keepdims=True)


# ----------------------------------------------------------------------------------------------

def main():
    C.lower_priority()
    split = json.loads((C.OUT / "split.json").read_text())
    data = {}
    for name in ("fit", "dev", "val"):
        units = C.load_units(split[name], with_feat=False)
        for u in units:
            u["rounds"] = unit_stats(u)
        data[name] = units
        print(name, len(units), "units", flush=True)

    # ---- priors from the fit matches -----------------------------------------------------------
    g_tab = np.ones((K + 1, K))
    c_tab = np.zeros((C.N_CHARS, K + 1, K))
    g_ev = {"wake": np.ones(3), "postblock": np.ones(K)}
    c_ev = {"wake": np.zeros((C.N_CHARS, 3)), "postblock": np.zeros((C.N_CHARS, K))}
    for u in data["fit"]:
        for st in u["rounds"].values():
            n = table_counts(st)
            g_tab += n
            c_tab[u["opp_char"]] += n
            for e in g_ev:
                cnt = event_counts(st[e], len(g_ev[e]))
                g_ev[e] += cnt
                c_ev[e][u["opp_char"]] += cnt
    g_tab = norm(g_tab)
    g_ev = {e: norm(v) for e, v in g_ev.items()}

    def char_table(a0):
        return norm(c_tab + a0 * g_tab[None])

    def char_event(e, a0):
        return norm(c_ev[e] + a0 * g_ev[e][None])

    def post(counts, prior, tau):
        return (counts + tau * prior) / (counts.sum(-1, keepdims=True) + tau)

    def mean_nll(units, recs, key):
        D = T.per_match(units, recs, key, "all")
        return float(np.mean([np.mean([t[1] / t[0] for t in D[s]]) for s in sorted(D)]))

    rng = np.random.default_rng(0)
    result = dict(note="SUPPLEMENTARY model-free check; see the module docstring", table={}, events={})

    # ---- A. transition table -------------------------------------------------------------------
    def table_recs(units, a0, taus, donors=None):
        prior = char_table(a0)
        recs = []
        for i, u in enumerate(units):
            R = u["rounds"]
            if not (0 in R and 1 in R):
                recs.append(None)
                continue
            P0 = prior[u["opp_char"]]
            n1, n2 = table_counts(R[0]), table_counts(R[1])
            rec = {"none": score_table(P0, R[1])}
            for tau in taus:
                rec[f"adapt|{tau:g}"] = score_table(post(n1, P0, tau), R[1])
                rec[f"oracle|{tau:g}"] = score_table(post(n2, P0, tau), R[1])
                if donors is not None:
                    ws = [score_table(post(table_counts(units[j]["rounds"][0]), P0, tau), R[1]) for j in donors[i]]
                    rec[f"wrong|{tau:g}"] = {k: (ws[0][k][0], float(np.mean([w[k][1] for w in ws])),
                                                float(np.mean([w[k][2] for w in ws]))) for k in ws[0]}
            if 2 in R:
                rec["r3_none"] = score_table(P0, R[2])
                for tau in taus:
                    rec[f"r3_adapt12|{tau:g}"] = score_table(post(n1 + n2, P0, tau), R[2])
            recs.append(rec)
        return recs

    dev = data["dev"]
    a0_scores = {a0: mean_nll(dev, table_recs(dev, a0, ()), "none") for a0 in PRIOR_STRENGTH}
    a0 = min(a0_scores, key=a0_scores.get)
    dev_recs = table_recs(dev, a0, TAUS_TABLE)
    tau_scores = {tau: mean_nll(dev, dev_recs, f"adapt|{tau:g}") for tau in TAUS_TABLE}
    tau = min(tau_scores, key=tau_scores.get)
    val = data["val"]
    donors, _ = T.pick_donors(val, np.random.default_rng(2))
    val_recs = table_recs(val, a0, (tau,), donors)
    result["table"] = dict(
        prior_strength=a0, dev_prior_nll=a0_scores, tau=tau, dev_nll_no_adapt=mean_nll(dev, dev_recs, "none"),
        dev_nll_by_tau=tau_scores,
        val={cond: {sub: T.compare(val, val_recs, "none", f"{cond}|{tau:g}", sub, rng) for sub in C.SUBSETS}
             for cond in ("adapt", "wrong", "oracle")},
        val_adapt_vs_wrong={sub: T.compare(val, val_recs, f"wrong|{tau:g}", f"adapt|{tau:g}", sub, rng)
                            for sub in C.SUBSETS},
        val_r3_adapt12={sub: T.compare(val, val_recs, "r3_none", f"r3_adapt12|{tau:g}", sub, rng)
                        for sub in C.SUBSETS},
    )

    # ---- B. events -----------------------------------------------------------------------------
    for e in ("wake", "postblock"):
        k = len(g_ev[e])

        def ev_recs(units, a0e, taus, donors=None):
            prior = char_event(e, a0e)
            recs = []
            for i, u in enumerate(units):
                R = u["rounds"]
                if not (0 in R and 1 in R):
                    recs.append(None)
                    continue
                p0 = prior[u["opp_char"]]
                n1, n2 = event_counts(R[0][e], k), event_counts(R[1][e], k)
                rec = {"none": score_events(p0, R[1][e])}
                for tau in taus:
                    rec[f"adapt|{tau:g}"] = score_events(post(n1, p0, tau), R[1][e])
                    rec[f"oracle|{tau:g}"] = score_events(post(n2, p0, tau), R[1][e])
                    if donors is not None:
                        ws = [score_events(post(event_counts(units[j]["rounds"][0][e], k), p0, tau), R[1][e])
                              for j in donors[i]]
                        rec[f"wrong|{tau:g}"] = {"all": (ws[0]["all"][0], float(np.mean([w["all"][1] for w in ws])),
                                                         float(np.mean([w["all"][2] for w in ws])))}
                if 2 in R:
                    rec["r3_none"] = score_events(p0, R[2][e])
                    for tau in taus:
                        rec[f"r3_adapt12|{tau:g}"] = score_events(post(n1 + n2, p0, tau), R[2][e])
                recs.append(rec)
            return recs

        a0_scores = {a: mean_nll(dev, ev_recs(dev, a, ()), "none") for a in PRIOR_STRENGTH}
        a0e = min(a0_scores, key=a0_scores.get)
        dev_recs = ev_recs(dev, a0e, TAUS_EVENT)
        tau_scores = {t: mean_nll(dev, dev_recs, f"adapt|{t:g}") for t in TAUS_EVENT}
        tau = min(tau_scores, key=tau_scores.get)
        val_recs = ev_recs(val, a0e, (tau,), donors)
        per_round = [len(u["rounds"][r][e]) for u in val for r in u["rounds"]]
        result["events"][e] = dict(
            options=k, prior_strength=a0e, tau=tau, dev_nll_no_adapt=mean_nll(dev, dev_recs, "none"),
            dev_nll_by_tau=tau_scores,
            events_per_round_mean=float(np.mean(per_round)), events_per_round_median=float(np.median(per_round)),
            prior_global=g_ev[e].tolist(),
            val={cond: T.compare(val, val_recs, "none", f"{cond}|{tau:g}", "all", rng)
                 for cond in ("adapt", "wrong", "oracle")},
            val_adapt_vs_wrong=T.compare(val, val_recs, f"wrong|{tau:g}", f"adapt|{tau:g}", "all", rng),
            val_r3_adapt12=T.compare(val, val_recs, "r3_none", f"r3_adapt12|{tau:g}", "all", rng),
        )

    (C.OUT / "results_habit_counts.json").write_text(json.dumps(result, indent=1))

    def line(name, c):
        if not c:
            return f"  {name:28s} n/a"
        mi = c["micro"]
        return (f"  {name:28s} M={c['n_matches']:3d} n={c['n_samples']:7d} macro nll {c['nll_ref']['mean']:.4f}->{c['nll']['mean']:.4f} "
                f"gain {c['gain_nll']['mean']:+.4f} [{c['gain_nll']['lo']:+.4f},{c['gain_nll']['hi']:+.4f}] "
                f"top1 {100 * c['top1_ref']['mean']:.2f}->{100 * c['top1']['mean']:.2f}% | "
                f"micro gain {mi['gain_nll']['mean']:+.4f} [{mi['gain_nll']['lo']:+.4f},{mi['gain_nll']['hi']:+.4f}] "
                f"top1 {100 * mi['top1_ref']['mean']:.2f}->{100 * mi['top1']['mean']:.2f}%")

    t = result["table"]
    print(f"A. transition table: prior strength {t['prior_strength']:g}, tau {t['tau']:g}; dev NLL {t['dev_nll_no_adapt']:.4f} -> "
          + " ".join(f"tau{k:g}={v:.4f}" for k, v in t["dev_nll_by_tau"].items()))
    for cond in ("adapt", "wrong", "oracle"):
        for sub in C.SUBSETS:
            print(line(f"{cond} {sub}", t["val"][cond][sub]))
    for sub in C.SUBSETS:
        print(line(f"adapt_vs_wrong {sub}", t["val_adapt_vs_wrong"][sub]))
    for sub in C.SUBSETS:
        print(line(f"r3_adapt12 {sub}", t["val_r3_adapt12"][sub]))
    for e, d in result["events"].items():
        print(f"B. {e}: {d['options']} options, {d['events_per_round_mean']:.1f} events/round (median {d['events_per_round_median']:.0f}), "
              f"prior strength {d['prior_strength']:g}, tau {d['tau']:g}; dev NLL {d['dev_nll_no_adapt']:.4f} -> "
              + " ".join(f"tau{k:g}={v:.4f}" for k, v in d["dev_nll_by_tau"].items()))
        print("   global prior:", [round(x, 3) for x in d["prior_global"]])
        for cond in ("adapt", "wrong", "oracle"):
            print(line(cond, d["val"][cond]))
        print(line("adapt_vs_wrong", d["val_adapt_vs_wrong"]))
        print(line("r3_adapt12", d["val_r3_adapt12"]))


if __name__ == "__main__":
    main()
