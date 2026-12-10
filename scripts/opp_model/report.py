"""Print the compact tables of data/opp_model/results[_<scheme>].json.

    python scripts/opp_model/report.py [--scheme fine]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "data" / "opp_model"
SUBSETS = ("all", "decision", "wakeup", "postblock")


def ci(c, k, scale=1.0, nd=4):
    v = c[k]
    return f"{v['mean'] * scale:+.{nd}f} [{v['lo'] * scale:+.{nd}f},{v['hi'] * scale:+.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="base")
    a = ap.parse_args()
    r = json.loads((OUT / ("results.json" if a.scheme == "base" else f"results_{a.scheme}.json")).read_text())
    b = r["base"]
    print("== data ==")
    print("base predictor:", b["sizes"])
    print("adaptation dev:", r["setup"]["dev"])
    print("adaptation val:", r["setup"]["val"])
    print("wrong-opponent donor tiers (val units):", r["setup"]["wrong_opponent_donor_tier_val"])

    print("\n== base predictor on validation (sample-weighted) ==")
    rows = [("head on frozen features", b["model"]["val"])] + list(b["baselines"]["val"].items())
    print(f"{'':28s}" + "".join(f"{s + ' nll/top1':>24s}" for s in SUBSETS))
    for name, d in rows:
        cells = []
        for s in SUBSETS:
            nll = "   inf" if d[s]["nll"] is None else f"{d[s]['nll']:.4f}"
            cells.append(f"{nll} / {100 * d[s]['top1']:5.1f}%".rjust(24))
        print(f"{name:28s}" + "".join(cells))

    print("\n== learning-rate selection on dev (round-2 NLL after adapting on round 1) ==")
    ls = r["lr_selection"]
    print(f"no adaptation: {ls['dev_round2_nll_no_adaptation']:.4f}")
    for mode, t in ls["dev_round2_nll_after"].items():
        for s, row in t.items():
            ch = ls["chosen"][mode][s]
            print(f"  {mode:9s} S={s:>3s} chosen {ch:10s} | " + " ".join(f"{k}={v:.4f}" for k, v in row.items()))

    for title, key, conds in (
        ("adapt on round 1 -> evaluate round 2", "r1_to_r2",
         ("adapt", "wrong", "oracle", "bias", "film", "adapt_vs_wrong", "adapt_vs_bias")),
        ("evaluate round 3", "r3", ("r3_adapt12", "r3_adapt1", "r3_adapt2", "r3_oracle", "adapt12_vs_adapt1")),
    ):
        print(f"\n== validation: {title} (mean over matches, 95% bootstrap CI over matches) ==")
        for s, d in r["val"][key].items():
            print(f"-- S={s} steps, {r['lr_selection']['chosen']['film+bias'][s]} --")
            for cond in conds:
                for sub in SUBSETS:
                    c = d[cond][sub]
                    if not c:
                        continue
                    print(f"  {cond:17s} {sub:9s} M={c['n_matches']:3d} "
                          f"nll {c['nll_ref']['mean']:.4f}->{c['nll']['mean']:.4f} gain {ci(c, 'gain_nll')} | "
                          f"top1 {100 * c['top1_ref']['mean']:.2f}->{100 * c['top1']['mean']:.2f}% "
                          f"gain {ci(c, 'gain_top1', 100, 2)}pt | improved in {100 * c['frac_matches_improved']:.0f}% of matches")

    print(f"\n== validation: converged oracle ({r['setup']['oracle_converged']}) ==")
    for mode, d in r["val"]["oracle_converged"].items():
        for sub in SUBSETS:
            c = d[sub]
            print(f"  {mode:9s} {sub:9s} M={c['n_matches']:3d} nll {c['nll_ref']['mean']:.4f}->{c['nll']['mean']:.4f} "
                  f"gain {ci(c, 'gain_nll')} | top1 {100 * c['top1_ref']['mean']:.2f}->{100 * c['top1']['mean']:.2f}%")

    print("\n== timing (one CPU thread) ==")
    print(json.dumps(r["timing"], indent=1))
    print("round gap:", r["round_gap"])


if __name__ == "__main__":
    main()
