"""policy_stats: exact, finite KL / entropy where the anchor's fp32 probabilities underflow (user fix 2026-12-12)."""
import torch
import torch.distributions as ds
from soku_ai.policy import _bern_kl_ent, _cat_kl_ent, policy_stats


def _exact_cat(p, q):
    p, q = p.double(), q.double()
    lp, lq = p.log_softmax(-1), q.log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)


def test_categorical_far_underflow_finite_and_gradient_sign():
    p = torch.tensor([[-5.0, 0.0, 0.0]], requires_grad=True)
    q = torch.tensor([[-110.0, 0.0, 0.0]])
    assert torch.isinf(ds.kl_divergence(ds.Categorical(logits=p), ds.Categorical(logits=q))).all()
    kl, ent = _cat_kl_ent(p, q)
    assert torch.isfinite(kl).all() and torch.isfinite(ent).all()
    kl.sum().backward()
    p2 = p.detach().double().requires_grad_(True)
    _exact_cat(p2, q).sum().backward()
    assert torch.allclose(kl.double(), _exact_cat(p.detach(), q), atol=1e-5)
    assert torch.allclose(p.grad.double(), p2.grad, atol=1e-5)
    assert p.grad[0, 0] > 0                    # pushes mass OUT of the class the anchor forbids


def test_extreme_logits_finite():
    for v in (-145.0, 200.0, -200.0):
        p = torch.randn(64, 9)
        q = torch.randn(64, 9)
        q[:, 3] = v
        kl, ent = _cat_kl_ent(p, q)
        assert torch.isfinite(kl).all() and torch.isfinite(ent).all()
        kb, eb = _bern_kl_ent(torch.randn(64, 6), torch.full((64, 6), v))
        assert torch.isfinite(kb).all() and torch.isfinite(eb).all()
    kb, _ = _bern_kl_ent(torch.zeros(4, 6, requires_grad=True), torch.full((4, 6), 16.7))
    assert torch.isfinite(kb).all()


def test_equal_to_torch_where_torch_is_finite():
    p, q = torch.randn(256, 9) * 3, torch.randn(256, 9) * 3
    kl, ent = _cat_kl_ent(p, q)
    P, Q = ds.Categorical(logits=p), ds.Categorical(logits=q)
    assert torch.allclose(kl, ds.kl_divergence(P, Q), atol=1e-5) and torch.allclose(ent, P.entropy(), atol=1e-5)
    pb, qb = torch.randn(256, 6) * 3, torch.randn(256, 6) * 3
    kb, eb = _bern_kl_ent(pb, qb)
    B, C = ds.Bernoulli(logits=pb), ds.Bernoulli(logits=qb)
    assert torch.allclose(kb, ds.kl_divergence(B, C).sum(-1), atol=1e-5)
    assert torch.allclose(eb, B.entropy().sum(-1), atol=1e-5)


def test_masked_frames_contribute_exactly_zero_and_backward_is_finite():
    n = 8
    heads = [torch.randn(n, 9, requires_grad=True), torch.randn(n, 6, requires_grad=True),
             torch.randn(n, 9, requires_grad=True), torch.randn(n, 4, requires_grad=True)]
    prior = [torch.randn(n, 9), torch.full((n, 6), 30.0), torch.randn(n, 9), torch.randn(n, 4)]
    prior[2][:, 8] = -145.0
    prior[0][:, 1] = -200.0
    intent = torch.tensor([0, 1, 2, 6, 7, 8, 0, 3])
    kl, ent = policy_stats(heads, prior, intent=intent, v8_mode=True, hold=torch.zeros(n, dtype=torch.long))
    assert torch.isfinite(kl).all() and torch.isfinite(ent).all()
    off = intent != 0
    assert (kl[off, 0] == 0).all() and (ent[off, 0] == 0).all() and (kl[off, 3] == 0).all()
    other = (intent == 6) | (intent == 7)
    assert (kl[other, 1] == 0).all()
    (kl.sum() - ent.sum()).backward()
    assert all(torch.isfinite(h.grad).all() for h in heads)


def _heads(n, seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(n, 9, generator=g), torch.randn(n, 6, generator=g), torch.randn(n, 9, generator=g),
            torch.randn(n, 4, generator=g)]


def test_rare_action_terms_zero_at_anchor_sign_and_finite():
    from soku_ai.policy import rare_action_terms
    n = 64
    prior = _heads(n, 1)
    intent = torch.tensor([0, 1, 2, 6] * 16)
    scales = dict(card_bits_scale=3.0, skill_scale=2.0, up_scale=2.0)
    extra, rates = rare_action_terms([t.clone() for t in prior], prior, intent, **scales)
    assert torch.allclose(extra, torch.zeros(n), atol=1e-6)
    assert abs(rates["bit5_pi"] - rates["bit5_anchor"]) < 1e-6 and abs(rates["skill_pi"] - rates["skill_anchor"]) < 1e-6
    # a policy that dropped spell bit 5 is pulled back up: d extra / d logit(bit5) < 0
    pol = [t.clone().requires_grad_(True) for t in prior]
    with torch.no_grad():
        pol[1][:, 5] -= 8.0
        pol[2][:, [1, 2, 3, 4, 8]] -= 8.0              # skills collapsed
        pol[0][:, [6, 7, 8]] -= 8.0                    # no jumps
    extra, rates = rare_action_terms(pol, prior, intent, **scales)
    assert rates["bit5_pi"] < rates["bit5_anchor"] and rates["skill_pi"] < rates["skill_anchor"]
    extra.sum().backward()
    assert (pol[1].grad[intent == 0, 5] < 0).all()      # gradient descent raises bit 5 logit
    assert (pol[1].grad[intent != 0, 5] == 0).all()     # masked frames: exactly no card term
    assert (pol[2].grad[:, 1] < 0).all() and (pol[0].grad[intent == 0, 7] < 0).all()
    # log-space: extreme logits stay finite
    ext = [t.clone().requires_grad_(True) for t in prior]
    with torch.no_grad():
        ext[1][:, 5] = -200.0
        ext[2][:, [1, 2, 3, 4, 8]] = -300.0
        ext[0][:, [6, 7, 8]] = 200.0
    pr = [t.clone() for t in prior]
    pr[1][:, 4] = 250.0
    extra, _ = rare_action_terms(ext, pr, intent, **scales)
    extra.sum().backward()
    assert torch.isfinite(extra).all() and all(torch.isfinite(t.grad).all() for t in ext if t.grad is not None)


def test_ppo_update_reports_rare_rates():
    from soku_ai import ppo
    from soku_ai.policy import rare_action_terms
    heads = _heads(8, 3)
    acts = torch.zeros(8, 4, dtype=torch.long)
    rare = dict(card_bits_scale=3.0, skill_scale=2.0, up_scale=2.0)
    from soku_ai.policy import log_prob
    old = log_prob(heads, acts, v8_mode=True).detach()
    out = ppo._policy_terms(heads, [t.clone() for t in heads], acts, old, torch.zeros(8), torch.ones(8, dtype=torch.bool),
                            .2, v8_mode=True, rare=rare)
    assert "rates" in rare and abs(rare["extra"]) < 1e-6 and torch.allclose(out[2], out[1], atol=1e-6)


def test_reverse_kl_zero_at_anchor_pushes_up_and_finite():
    from soku_ai.policy import reverse_kl_terms
    n = 32
    prior = _heads(n, 5)
    intent = torch.tensor([0, 1, 6, 8] * 8)
    ri, rb = reverse_kl_terms([t.clone() for t in prior], prior, intent)
    assert torch.allclose(ri, torch.zeros(n), atol=1e-6) and torch.allclose(rb, torch.zeros(n), atol=1e-6)
    pol = [t.clone() for t in prior]
    pol[2][:, 1] = -200.0                                  # policy wiped out skill intent 1 (anchor keeps it)
    pol[1][:, 5] = -200.0                                  # and the spell bit
    pol = [t.requires_grad_(True) for t in pol]
    ri, rb = reverse_kl_terms(pol, prior, intent)
    (ri.sum() + rb.sum()).backward()
    assert torch.isfinite(ri).all() and torch.isfinite(rb).all()
    assert all(torch.isfinite(t.grad).all() for t in pol if t.grad is not None)
    assert (pol[2].grad[:, 1] < 0).all()                   # descent raises the wiped-out intent
    assert (pol[1].grad[intent == 0, 5] < 0).all() and (pol[1].grad[intent != 0, 5] == 0).all()
    assert (ri > 0).all()
    # the forward KL is nearly blind to it (the reason for the reverse term)
    from soku_ai.policy import _cat_kl_ent, _cat_rkl
    q = torch.tensor([[0.0, -3.0]])
    p = torch.tensor([[0.0, -30.0]])
    assert _cat_kl_ent(p, q)[0] < 0.06 < _cat_rkl(p, q)


def test_policy_terms_reverse_kl_reported_and_zero_at_anchor():
    from soku_ai import ppo
    from soku_ai.policy import log_prob
    heads = _heads(8, 9)
    acts = torch.zeros(8, 4, dtype=torch.long)
    old = log_prob(heads, acts, v8_mode=True).detach()
    out = {}
    r = ppo._policy_terms(heads, [t.clone() for t in heads], acts, old, torch.zeros(8), torch.ones(8, dtype=torch.bool),
                          .2, v8_mode=True, reverse_kl=0.125, rev_out=out)
    assert abs(out["intent"]) < 1e-6 and abs(out["btn"]) < 1e-6 and torch.allclose(r[2], r[1], atol=1e-6)


def test_reverse_kl_split_intent_and_buttons():
    """reverse_kl_intent weighs the intent term separately from the buttons (the loss KL kl_w components)."""
    from soku_ai import ppo
    from soku_ai.policy import log_prob, reverse_kl_terms
    heads = _heads(8, 11)
    prior = _heads(8, 12)
    acts = torch.zeros(8, 4, dtype=torch.long)
    old = log_prob(heads, acts, v8_mode=True).detach()
    act = torch.ones(8, dtype=torch.bool)
    base = ppo._policy_terms(heads, prior, acts, old, torch.zeros(8), act, .2, v8_mode=True)
    out = ppo._policy_terms(heads, prior, acts, old, torch.zeros(8), act, .2, v8_mode=True, reverse_kl=0.125,
                            reverse_kl_intent=0.5)
    ri, rb = reverse_kl_terms(heads, prior, acts[:, 2])
    d = out[2] - base[2]
    assert torch.allclose(d[2], 0.5 * ri.mean(), atol=1e-6) and torch.allclose(d[1], 0.125 * rb.mean(), atol=1e-6)
    assert d[0] == 0 and d[3] == 0
    same = ppo._policy_terms(heads, prior, acts, old, torch.zeros(8), act, .2, v8_mode=True, reverse_kl=0.125)
    assert torch.allclose(same[2][2] - base[2][2], 0.125 * ri.mean(), atol=1e-6)        # unset: as before
