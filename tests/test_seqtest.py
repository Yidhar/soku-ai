"""Sequential head-to-head / freeze tests (soku_ai.seqtest): the default design decides every game record exactly
like the 20 + 20 rule (so its error rates are identical at every true win rate) with fewer games; the eps005
design stays within 0.005 of the old P(pass) at p = .40 .. .70; exact OC agrees with Monte Carlo."""
import random

from soku_ai.seqtest import SeqTest, error_table, old_rule_decision

PS = (0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80)


def test_exact_design_decides_every_record_like_20_plus_20():
    t = SeqTest.from_rule()
    rng = random.Random(0)
    for _ in range(20000):
        p = rng.random()
        out = [1 if rng.random() < p else 0 for _ in range(40)]
        d, n = t.decide(out)
        d_old, n_old = old_rule_decision(out)
        assert d == d_old and n <= n_old
        assert t.decide(out[:n]) == (d, n)                    # decided on the prefix it used, in index order
        assert (d == "accept") == (sum(out[:n]) / n >= 0.55)  # consistent with the coordinator's wr >= 0.55
    old = SeqTest.from_rule(design="old")
    for p in PS:
        pa, en = t.oc(p)
        pa_old, en_old = old.oc(p)
        assert abs(pa - pa_old) < 1e-12 and en <= en_old + 1e-12
    assert t.oc(0.65)[1] < 0.9 * old.oc(0.65)[1]


def test_eps005_design_and_monte_carlo():
    old, eps = SeqTest.from_rule(design="old"), SeqTest.from_rule(design="eps005")
    assert eps.name == "eps005" and min(eps.looks) == 8 and all(b - a == 4 for a, b in zip(eps.looks, eps.looks[1:]))
    for p in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        assert abs(eps.oc(p)[0] - old.oc(p)[0]) <= 0.005
    mean = lambda t: sum(t.oc(p)[1] for p in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)) / 7
    assert mean(eps) < 0.8 * mean(old)
    rng = random.Random(1)
    for _ in range(5000):
        out = [rng.randrange(2) for _ in range(40)]
        d, n = eps.decide(out)
        assert (d == "accept") == (sum(out[:n]) / n >= 0.55)
    tab = error_table(runs=20000, ps=(0.45, 0.55, 0.65))
    for d, rows in tab.items():
        for p, (pa, en, pa_mc, en_mc) in rows.items():
            assert abs(pa - pa_mc) < 0.015 and abs(en - en_mc) < 0.4, (d, p)


def test_other_rules_and_partial_records():
    t = SeqTest.from_rule(screen=20, screen_wr=0.5, total=20, thr=0.55)    # no screen stage: one fixed block
    assert t.looks == [20] and t.decide([1] * 11 + [0] * 9) == ("accept", 20)
    t = SeqTest.from_rule()
    assert t.decide([1] * 10) == (None, 10)                                 # not decided yet
    assert t.decide([0] * 12) == ("reject", 12)                             # the screen is out of reach
    assert t.decide([1] * 22 + [0] * 2) == ("accept", 24)                   # 22 wins: the pass is certain
