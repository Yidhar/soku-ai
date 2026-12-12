"""Sequential win-rate tests for the league coordinator's head-to-head (best selection) and exploiter freeze checks.

The rule before 2026-12-12 ("20 + 20"): play 20 games; stop and fail below 50 %; otherwise play 20 more and pass at
>= 55 % of all 40. A SeqTest looks at the games in job-index order every `look` games (never by finishing order, which
could correlate with the result) and stops at the first look where its boundary table decides:
accept when wins >= acc[n], reject when wins <= rej[n]; at max_n wins >= acc[max_n] passes.

Designs (boundary tables for the 20 + 20 rule's parameters; `oc` computes their exact operating characteristic):
  exact   the old rule, curtailed: it stops as soon as the old rule's decision can no longer change (a lost screen
          already at 12 / 16 games, 22 wins already won, a pass already out of reach). Every sample path gets the
          SAME decision as 20 + 20, so P(pass | p) is identical for every true win rate p; fewer games are played.
  eps005  checks every 4 games from 8 on; P(pass) within 0.005 of the old rule at p = .40 .. .70 (on the worse side
          at most 0.005), ~24 % fewer games on average. Needs the user's OK (it is slightly worse at some p).
  old     no early stop: screen at 20, then 40 (for comparison / rollback).
Why no design is strictly better than 20 + 20 at 40 games maximum: by Neyman-Pearson, no test with <= 40 games has a
better (alpha, power) pair at two win rates than the best fixed-40 test, and 20 + 20 is already within ~1 point of
that frontier; local search over all boundary tables (looks every 4 from 8) found nothing that is <= the old
P(pass) at p in {.40, .45, .50} and >= it at p in {.60, .65, .70} except curtailment (docs/v13_league_population.md,
"Evaluation speed-up").
"""
from __future__ import annotations

import math
from math import comb

# boundary tables keyed by look n: (accept if wins >= acc, reject if wins <= rej); found by an exact-DP local search
# over all tables (looks 8, 12, .., 40) minimising the mean expected games at p = .40 .. .70 under the 0.005 bound
_EPS005 = dict(acc={8: 8, 12: 10, 16: 12, 20: 15, 24: 17, 28: 19, 32: 20, 36: 28, 40: 22},
               rej={8: 1, 12: 3, 16: 6, 20: 9, 24: 5, 28: 0, 32: 15, 36: 17, 40: 21})


class SeqTest:
    """Boundary-table sequential test (see module doc). decide(outcomes) on games in index order (1 = win)."""

    def __init__(self, acc, rej, max_n, name="custom"):
        self.acc, self.rej, self.max_n, self.name = dict(acc), dict(rej), int(max_n), name
        self.looks = sorted(self.acc)
        assert self.looks[-1] == self.max_n and all(self.rej[n] < self.acc[n] for n in self.looks)

    @classmethod
    def from_rule(cls, screen=20, screen_wr=0.5, total=40, thr=0.55, design="exact", look=4, min_n=8):
        """The test of a screen / total rule (head_to_head: h2h_screen_games / h2h_screen_wr / h2h_games / h2h_wr;
        exploiters: exploiter_screen_games / ... / freeze_wr). design: exact | eps005 | old."""
        screen, total = int(screen), int(total)
        need_s = math.ceil(screen_wr * screen - 1e-9) if total > screen else 0
        need_t = math.ceil(thr * total - 1e-9)
        if design == "eps005" and (screen, screen_wr, total, thr) == (20, 0.5, 40, 0.55):
            return cls(_EPS005["acc"], _EPS005["rej"], 40, "eps005")
        if design == "old" or total <= screen:
            acc, rej = {total: need_t}, {total: need_t - 1}
            if total > screen:
                acc[screen], rej[screen] = screen + 1, need_s - 1
            return cls(acc, rej, total, "old")
        acc, rej = {}, {}
        looks = sorted(set(range(min_n if min_n % look == 0 else look, total, look)) | {screen})
        for n in looks:
            a = need_t if n > screen or (n == screen and need_t <= n) else n + 1     # 22 wins: already passed
            a = min(a, n + 1)
            r = need_t - 1 - (total - n)                                         # a pass out of reach
            if n <= screen:
                r = max(r, need_s - 1 - (screen - n))                            # the screen out of reach
            acc[n], rej[n] = a, max(r, -1)
        acc[total], rej[total] = need_t, need_t - 1
        return cls(acc, rej, total, "exact")

    def decide(self, outcomes):
        """-> ('accept' | 'reject' | None, games used). outcomes: 1 / 0 per game in index order (a prefix)."""
        wins = 0
        for n in self.looks:
            if len(outcomes) < n:
                return None, len(outcomes)
            wins = sum(outcomes[:n])
            if wins >= self.acc[n]:
                return "accept", n
            if wins <= self.rej[n]:
                return "reject", n
        return ("accept" if wins >= self.acc[self.max_n] else "reject"), self.max_n

    def oc(self, p):
        """Exact (P(accept), expected games) at true per-game win rate p."""
        dist, n, pa, en = {0: 1.0}, 0, 0.0, 0.0
        for L in self.looks:
            step = L - n
            nd = {}
            for w, pr in dist.items():
                for k in range(step + 1):
                    q = comb(step, k) * p ** k * (1 - p) ** (step - k)
                    nd[w + k] = nd.get(w + k, 0.0) + pr * q
            n, dist = L, {}
            for w, pr in nd.items():
                if w >= self.acc[L]:
                    pa += pr
                    en += pr * L
                elif w <= self.rej[L]:
                    en += pr * L
                else:
                    dist[w] = pr
        return pa, en

    def simulate(self, p, runs=20000, seed=0):
        """Monte Carlo (P(accept), mean games) - the check the exact oc() is compared with."""
        import random
        rng = random.Random(seed)
        acc = games = 0
        for _ in range(runs):
            out = [1 if rng.random() < p else 0 for _ in range(self.max_n)]
            d, n = self.decide(out)
            acc += d == "accept"
            games += n
        return acc / runs, games / runs


def old_rule_decision(outcomes, screen=20, screen_wr=0.5, total=40, thr=0.55):
    """The 20 + 20 rule on a full game record (reference for tests)."""
    s = outcomes[:screen]
    if total > screen and sum(s) / screen < screen_wr:
        return "reject", screen
    return ("accept" if sum(outcomes[:total]) / total >= thr else "reject"), total


def error_table(designs=("old", "exact", "eps005"), ps=(0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70), runs=0):
    """{design: {p: (P(pass), E[games])}} (exact; with runs > 0 also Monte Carlo)."""
    out = {}
    for d in designs:
        t = SeqTest.from_rule(design=d)
        out[d] = {p: t.oc(p) + (t.simulate(p, runs) if runs else ()) for p in ps}
    return out
