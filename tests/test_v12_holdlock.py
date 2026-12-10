"""v12 hold lock: a decision whose hold the game ignored (stored hold = number of buckets) contributes no hold
log-prob, KL or entropy; everything else is unchanged."""
import torch
from soku_ai.policy import log_prob, policy_stats


def _heads(seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(5, 9, generator=g), torch.randn(5, 6, generator=g), torch.randn(5, 9, generator=g),
            torch.randn(5, 4, generator=g))


def test_locked_hold_has_no_logprob_kl_or_entropy():
    pol, ref = _heads(1), _heads(2)
    act = torch.tensor([[0, 3, 0, 2], [4, 1, 0, 3], [2, 0, 0, 0], [1, 2, 0, 1], [3, 5, 0, 2]])
    locked = act.clone(); locked[:, 3] = 4
    lp_free, lp_lock = log_prob(pol, act, v8_mode=True), log_prob(pol, locked, v8_mode=True)
    hold_lp = pol[3].log_softmax(-1).gather(-1, act[:, 3:4]).squeeze(-1)
    assert torch.allclose(lp_free - hold_lp, lp_lock, atol=1e-6)
    kl_f, ent_f = policy_stats(pol, ref, act[:, 2], v8_mode=True, hold=act[:, 3])
    kl_l, ent_l = policy_stats(pol, ref, act[:, 2], v8_mode=True, hold=locked[:, 3])
    assert torch.all(kl_l[:, 3] == 0) and torch.all(ent_l[:, 3] == 0)
    assert torch.allclose(kl_f[:, :3], kl_l[:, :3]) and torch.all(kl_f[:, 3] > 0)
    # Without a hold argument (older callers) nothing changes.
    kl_n, _ = policy_stats(pol, ref, act[:, 2], v8_mode=True)
    assert torch.allclose(kl_n, kl_f)
