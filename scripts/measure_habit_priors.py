"""Measure the population priors of the v11 opponent-habit block (model.HABIT_PRIORS).

For a seeded random sample of matches from the raw wire cache, take each fighter's habit counters
at the end of the match (true, undelayed stream: `wire_cache.habit_events_from_cache`) and print

* the priors: the mean over player-matches of each per-minute rate / share (a player-match only
  counts towards a share when it has at least one event in the share's denominator), next to the
  values currently hard-coded in `soku_ai.model.HABIT_PRIORS`;
* the spread of the raw per-minute rates, which is what the divisors `model.HABIT_RATE_SCALE` are
  judged against;
* the 5th / 50th / 95th percentile of every one of the 13 features, computed with the constants
  that are hard-coded right now, at the end of round 1 and at the end of the match.

Read-only and light: it mmaps the cache and runs in a few seconds on one core.

    PYTHONPATH=python python scripts/measure_habit_priors.py --matches 300 --seed 11
"""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from soku_ai.model import HABIT_COUNTERS, HABIT_PRIORS, HABIT_RATE_SCALE  # noqa: E402
from soku_ai.wire_cache import (  # noqa: E402
    RawWireCache,
    habit_events_from_cache,
    habit_features_np,
    habit_totals,
)

RATES = ("jump", "airdash", "dash_f", "dash_b", "melee", "bullet", "skill")
FEATURES = ("observed", "jump", "airdash", "air", "dash_f", "dash_b", "melee", "bullet", "skill",
            "block", "wake_roll", "wake_seen", "ab_jump")


def _share(a, b):
    """Mean of a / (a + b) over the rows where a + b > 0, and how many rows that is."""
    ok = (a + b) > 0
    return float((a[ok] / (a[ok] + b[ok])).mean()), int(ok.sum())


def measure(cache_dir, matches, seed):
    cache = RawWireCache(cache_dir, mmap=True)
    picks = random.Random(seed).sample(range(len(cache.shards)), min(matches, len(cache.shards)))
    final, round1 = [], []
    for k in sorted(picks):
        sh = cache.shards[k]
        f0, f1 = int(sh["frame_start"]), int(sh["frame_end"])
        rounds = np.asarray(cache.frame_meta[f0:f1, 6])
        r1_end = int(np.argmax(rounds != rounds[0])) or len(rounds)
        for side in (0, 1):
            ev = habit_events_from_cache(cache, f0, f1, side)
            tot = habit_totals(ev)
            if tot[0] < 600:          # under 10 s of fight: an aborted replay, not a match
                continue
            final.append(tot)
            round1.append(habit_totals(ev[:r1_end]))
    c = np.asarray(final, dtype=np.float64)
    col = {name: c[:, i] for i, name in enumerate(HABIT_COUNTERS)}
    minutes = col["T"] / 3600.0

    priors = {name: float((col[name] / minutes).mean()) for name in RATES}
    priors["air"] = float((col["air"] / col["T"]).mean())
    priors["block"], n_block = _share(col["block"], col["hit"])
    priors["wake"], n_wake = _share(col["wake_roll"], col["wake_stay"])
    priors["abj"], n_abj = _share(col["ab_jump"], col["ab_end"] - col["ab_jump"])
    pooled = {name: float(col[name].sum() / minutes.sum()) for name in RATES}
    pooled["air"] = float(col["air"].sum() / col["T"].sum())
    pooled["block"] = float(col["block"].sum() / (col["block"] + col["hit"]).sum())
    pooled["wake"] = float(col["wake_roll"].sum() / (col["wake_roll"] + col["wake_stay"]).sum())
    pooled["abj"] = float(col["ab_jump"].sum() / col["ab_end"].sum())

    pct = (5, 50, 95, 99)
    rate_spread = {
        name: [round(float(v), 2) for v in np.percentile(col[name] / minutes, pct)] for name in RATES
    }
    feats = {
        when: {
            name: [round(float(v), 3) for v in np.percentile(f[:, i], (5, 50, 95))]
            for i, name in enumerate(FEATURES)
        }
        for when, f in (("end_of_round_1", habit_features_np(np.asarray(round1))),
                        ("end_of_match", habit_features_np(np.asarray(final))))
    }
    return dict(
        matches=len(picks), player_matches=len(final), seed=seed,
        fight_minutes_p5_p50_p95=[round(float(v), 2) for v in np.percentile(minutes, (5, 50, 95))],
        priors={k: round(v, 4) for k, v in priors.items()},
        hard_coded=dict(HABIT_PRIORS),
        pooled={k: round(v, 4) for k, v in pooled.items()},
        share_support=dict(block=n_block, wake=n_wake, abj=n_abj),
        rate_scale=dict(HABIT_RATE_SCALE),
        rate_per_min_p5_p50_p95_p99=rate_spread,
        feature_p5_p50_p95=feats,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", default=str(ROOT / "data" / "cache" / "shards_v3_raw"))
    p.add_argument("--matches", type=int, default=300)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", default=None, help="also write the report to this JSON file")
    a = p.parse_args(argv)
    rep = measure(a.cache_dir, a.matches, a.seed)
    text = json.dumps(rep, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
