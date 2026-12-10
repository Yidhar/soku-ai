"""Step 2: base opponent-action predictor on the frozen backbone features.

    PYTHONPATH=python python scripts/opp_model/train.py

The ~500 extracted TRAINING matches are split (seeded) into `fit` matches (used for gradient
steps) and `dev` matches (held out: early stopping here, learning-rate selection of the round-gap
adaptation in tta.py).  The BC validation matches are only ever evaluated.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def concat(units):
    n = sum(len(u["label"]) for u in units)
    x = np.empty((n, units[0]["feat"].shape[1]), dtype=np.float16)
    out = {k: np.empty(n, dtype=units[0][k].dtype) for k in ("label", "cur", "obs", "cur_act")}
    out["char"] = np.empty(n, dtype=np.int64)
    i = 0
    for u in units:
        m = len(u["label"])
        x[i:i + m] = u["feat"]
        for k in ("label", "cur", "obs", "cur_act"):
            out[k][i:i + m] = u[k]
        out["char"][i:i + m] = u["opp_char"]
        i += m
    out["feat"] = x
    return out


@torch.no_grad()
def predict_logp(head, d, bs=65536):
    head.eval()
    outs = []
    for i in range(0, len(d["label"]), bs):
        x = torch.from_numpy(d["feat"][i:i + bs].astype(np.float32))
        c = torch.from_numpy(d["char"][i:i + bs])
        outs.append(F.log_softmax(head(x, c), 1))
    return torch.cat(outs).numpy()


NC = C.N_CLASSES          # number of classes of the active label scheme (set in main)


def report(logp, d):
    """NLL / top-1 of log-probabilities on the reported subsets (sample-weighted)."""
    y = d["label"].astype(np.int64)
    nll = -logp[np.arange(len(y)), y]
    hit = logp.argmax(1) == y
    masks = C.subset_masks(d)
    return {
        k: dict(n=int(m.sum()), nll=float(nll[m].mean()) if m.any() else None,
                top1=float(hit[m].mean()) if m.any() else None)
        for k, m in masks.items()
    }


def baselines(fit, d):
    """Trivial predictors, fitted on the fit matches and scored on `d`."""
    y = d["label"].astype(np.int64)
    n = len(y)
    out = {}
    # class prior (label marginal of the fit matches)
    prior = np.bincount(fit["label"], minlength=NC).astype(np.float64) + 1.0
    prior /= prior.sum()
    out["class_prior"] = report(np.broadcast_to(np.log(prior), (n, NC)), d)
    # per-opponent-character class prior
    pc = np.ones((C.N_CHARS, NC))
    np.add.at(pc, (fit["char"], fit["label"].astype(np.int64)), 1.0)
    pc /= pc.sum(1, keepdims=True)
    out["class_prior_per_char"] = report(np.log(pc)[d["char"]], d)
    # "always predict the current class": hard prediction (top-1 only; NLL is infinite), with the
    # opponent's TRUE current class and with the class the 3-frame-delayed view shows.
    for name, key in (("current_class_true", "cur"), ("current_class_observed", "obs")):
        cur = d[key].astype(np.int64)
        hard = np.full((n, NC), -np.inf)
        hard[np.arange(n), np.maximum(cur, 0)] = 0.0
        r = report(hard, d)
        for v in r.values():
            v["nll"] = None
        out[name] = r
    # class-transition table P(label | current class): the calibrated version of "stay in class"
    for name, key in (("transition_table_true", "cur"), ("transition_table_observed", "obs")):
        t = np.ones((NC + 1, NC))
        np.add.at(t, (fit[key].astype(np.int64), fit["label"].astype(np.int64)), 1.0)   # -1 -> last row
        t /= t.sum(1, keepdims=True)
        out[name] = report(np.log(t)[d[key].astype(np.int64)], d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--scheme", default="base", choices=sorted(C.SCHEMES),
                    help="label scheme; 'fine' is the supplementary 15-class variant (separate output files)")
    a = ap.parse_args()
    global NC
    names = C.SCHEMES[a.scheme]
    NC = len(names)
    sfx = C.suffix(a.scheme)
    C.lower_priority()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng_np = np.random.default_rng(a.seed)

    matches = C.load_matches()
    train = sorted(matches["train"])
    random.Random(a.seed).shuffle(train)
    dev_stems, fit_stems = sorted(train[:a.n_dev]), sorted(train[a.n_dev:])
    val_stems = sorted(matches["val"])
    assert not (set(fit_stems) | set(dev_stems)) & set(val_stems)
    sp = C.OUT / "split.json"
    new_split = dict(fit=fit_stems, dev=dev_stems, val=val_stems)
    if sp.exists() and json.loads(sp.read_text()) != new_split:
        raise SystemExit("split.json exists with a different split; refusing to overwrite")
    sp.write_text(json.dumps(new_split))

    t0 = time.time()
    fit = concat(C.load_units(fit_stems, scheme=a.scheme))
    dev = concat(C.load_units(dev_stems, scheme=a.scheme))
    val = concat(C.load_units(val_stems, scheme=a.scheme))
    sizes = {k: dict(matches=len(s), samples=int(len(d["label"])))
             for k, s, d in (("fit", fit_stems, fit), ("dev", dev_stems, dev), ("val", val_stems, val))}
    print(f"loaded in {time.time() - t0:.0f}s: {sizes}", flush=True)

    head = C.make_head(fit["feat"].shape[1], n_classes=NC)
    sub = rng_np.choice(len(fit["label"]), size=min(400_000, len(fit["label"])), replace=False)
    xs = fit["feat"][np.sort(sub)].astype(np.float32)
    head.mu.copy_(torch.from_numpy(xs.mean(0)))
    head.sd.copy_(torch.from_numpy(xs.std(0)).clamp_min(1e-3))
    del xs

    params = [p for p in head.parameters() if p.requires_grad]      # gamma / beta are frozen
    assert all(p is not head.gamma and p is not head.beta for p in params)
    opt = torch.optim.Adam(params, lr=a.lr)
    n = len(fit["label"])
    y_fit = torch.from_numpy(fit["label"].astype(np.int64))
    c_fit = torch.from_numpy(fit["char"])
    best = dict(nll=float("inf"), epoch=-1, state=None)
    history = []
    bad = 0
    for epoch in range(a.max_epochs):
        head.train()
        te = time.time()
        perm = rng_np.permutation(n)
        tot = 0.0
        for i in range(0, n - a.batch + 1, a.batch):
            idx = np.sort(perm[i:i + a.batch])
            x = torch.from_numpy(fit["feat"][idx].astype(np.float32))
            ti = torch.from_numpy(idx)
            loss = F.cross_entropy(head(x, c_fit[ti]), y_fit[ti])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
        tr_nll = tot / (n // a.batch)
        dv = report(predict_logp(head, dev), dev)
        vl = report(predict_logp(head, val), val)
        history.append(dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_nll=tr_nll,
                            dev_nll=dv["all"]["nll"], dev_top1=dv["all"]["top1"],
                            val_nll=vl["all"]["nll"], val_top1=vl["all"]["top1"]))
        print(f"epoch {epoch:2d} lr {opt.param_groups[0]['lr']:.1e} train {tr_nll:.4f} "
              f"dev {dv['all']['nll']:.4f}/{dv['all']['top1']:.4f} "
              f"val {vl['all']['nll']:.4f}/{vl['all']['top1']:.4f} ({time.time() - te:.0f}s)", flush=True)
        if dv["all"]["nll"] < best["nll"] - 1e-4:
            best = dict(nll=dv["all"]["nll"], epoch=epoch,
                        state={k: v.clone() for k, v in head.state_dict().items()})
            bad = 0
        else:
            bad += 1
            if bad >= a.patience:
                if opt.param_groups[0]["lr"] > a.lr * 0.05:
                    # one learning-rate cut from the best state, then stop for good
                    head.load_state_dict(best["state"])
                    for g in opt.param_groups:
                        g["lr"] *= 0.2
                    bad = 0
                else:
                    break
    head.load_state_dict(best["state"])
    assert float(head.gamma.abs().sum()) == 0.0 and float(head.beta.abs().sum()) == 0.0

    result = dict(
        sizes=sizes, best_epoch=best["epoch"], history=history,
        config=dict(lr=a.lr, batch=a.batch, seed=a.seed, hidden=128, feat_dim=int(fit["feat"].shape[1]),
                    scheme=a.scheme, n_classes=NC, horizon=C.HORIZON, stride=C.STRIDE, obs_delay=C.OBS_DELAY, early_stopping="dev NLL"),
        classes=list(names),
        label_freq_val=(np.bincount(val["label"], minlength=NC) / len(val["label"])).tolist(),
        model=dict(dev=report(predict_logp(head, dev), dev), val=report(predict_logp(head, val), val)),
        baselines=dict(dev=baselines(fit, dev), val=baselines(fit, val)),
    )
    # per-class recall on validation, overall and on decision frames
    lp = predict_logp(head, val)
    pred, y = lp.argmax(1), val["label"].astype(np.int64)
    dec = val["label"] != val["cur"]
    result["val_per_class"] = [
        dict(cls=names[k], n=int((y == k).sum()), recall=float((pred[y == k] == k).mean()),
             n_decision=int(((y == k) & dec).sum()),
             recall_decision=float((pred[(y == k) & dec] == k).mean()) if ((y == k) & dec).any() else None)
        for k in range(NC)
    ]
    torch.save(dict(state_dict=head.state_dict(), config=result["config"]), C.OUT / f"base{sfx}.pt")
    (C.OUT / f"base_metrics{sfx}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(dict(model=result["model"]["val"], baselines=result["baselines"]["val"]), indent=1))


if __name__ == "__main__":
    main()
