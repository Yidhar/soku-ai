"""Tiny CPU fixtures only; no game or external BC artifacts."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from soku_ai import bc_v14 as B, bc_v14_stream as stream, model_v14 as M


@pytest.fixture
def policy():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net = M.PolicyV14(d=32, ff=64, d_fuse=32, d_slow=16, d_skip=8)
    # Exercise the real sampler, including its per-character calibrated rows.
    net.char_bias_intent[6, M.DIRECT_INTENT] = 100.
    net.char_bias_intent[7, M.USE_CARD_INTENT] = 100.
    net.char_bias_dir[6, 0] = 100.
    return net


def episode(net, name, char=5):
    ep = B.make_synthetic_match_episode(net, match_id=name, n_rounds=2, round_len=150, char=char)
    ep.tg_seq["intent"][:] = M.USE_CARD_INTENT  # teacher intent cannot select this cohort
    ep.tg_seq["prev_dir"][:] = 0
    ep.tg_seq["prev_dir"][::5] = 1
    return ep


def test_both_is_not_an_argmax_escape():
    logits = np.zeros((1000, M.N_DIR))
    logits[:200, 1] = .01
    report = B.validate_dir_change_rate_gate(logits, np.zeros(1000), mode="both")
    assert report["argmax_passed"] and not report["sample_passed"] and not report["passed"]
    assert report["dir_change_rate"] == report["sample_rate"]


@pytest.mark.parametrize("label", [M.DIRECT_INTENT,M.USE_CARD_INTENT])
def test_card_calibration_needs_both_classes(label):
    torch.manual_seed(15)
    net=M.PolicyV14(d=32,ff=64,d_fuse=32,d_slow=16,d_skip=8)
    eps=[]
    for c in (6,11,15,5):
        ep=B.make_synthetic_match_episode(net,match_id=f"card{c}",n_rounds=1,round_len=128,char=c)
        for field in ("sup","cancellable_window_mask","card_ready"):
            ep.tg_seq[field][:]=True
        ep.tg_seq["intent"][:]=label
        if c==5:
            ep.tg_seq["intent"][:]=M.DIRECT_INTENT
            ep.tg_seq["intent"][:4]=M.USE_CARD_INTENT
        eps.append(ep)
    def calibrate(items):
        test=B.MatchStreamBatcher(items,batch_size=len(items),chunk=128,d_fast=net.d,d_slow=net.d_slow,training=False)
        x,y,h,s,_=test.next_batch()
        return B.calibrate_per_char_v14(net,[(x,y,h,s)])
    orig=net.h_intent.lin.bias.detach().clone()
    zero=calibrate(eps[:3])
    assert zero["global_shifts"]["use_card_bias_delta"]==0.
    assert net.h_intent.lin.bias[M.USE_CARD_INTENT]==orig[M.USE_CARD_INTENT]
    assert all(info["card_source"]=="unchanged" for info in zero["per_char"].values())
    mixed=calibrate(eps)
    for c in (6,11,15):
        got=mixed["per_char"][c]
        assert got["card_source"]=="global"
        assert got["use_card_bias_delta"]==mixed["global_shifts"]["use_card_bias_delta"]
        assert net.char_bias_intent[c+1,M.USE_CARD_INTENT]==0.
        assert got["card_positives"] == (128 if label==M.USE_CARD_INTENT else 0)
    assert mixed["per_char"][5]["card_source"]=="per_char"
    assert mixed["per_char"][5]["card_positives"]==4


def test_match_split_independent_of_input_order_and_side(policy):
    episodes = []
    for name in ("a", "b", "c"):
        ep = episode(policy, name + ":s0")
        episodes.extend([ep, replace(ep, side=1, match_id=name + ":s1"), ep])
    cal, test = B.split_postgate_episodes(episodes)
    assert len(cal) == 4 and len(test) == 2
    assert not {e.match_id[:-3] for e in cal} & {e.match_id[:-3] for e in test}
    assert [e.match_id for e in test] == [e.match_id for e in B.split_postgate_episodes(episodes[::-1])[1]]
    with pytest.raises(ValueError, match="overlap"):
        B.post_calibration_gate_v14(policy, [test[0]], [test[1]])


def test_real_sample_only_direct_and_hash_bound(policy, tmp_path):
    cal = episode(policy, "calibration")
    direct = episode(policy, "hold:s0")
    use = episode(policy, "other", char=6)
    use.x_seq["card_slots"][:, 0, -14] = use.x_seq["card_slots"][:, 0, -12] = 1.
    use.x_seq["card_global"][:, 1] = .2
    use.tg_seq["intent"][:] = M.DIRECT_INTENT  # sampled UseCard must not count
    use.tg_seq["sup"][:100] = False
    before_rng = torch.get_rng_state()
    gate = B.post_calibration_gate_v14(policy, [cal], [direct, direct, use], chunk=64)
    assert torch.equal(before_rng, torch.get_rng_state()) and policy.training
    assert gate["passed"] and gate["n"] == 300 and gate["eligible"] == 500
    assert gate["changed"] == 60 and gate["sample_rate"] == .2
    assert gate["holdout_matches"] == 2
    assert B.post_calibration_gate_v14(policy, [cal], [use, direct], chunk=91) == gate
    path = tmp_path / "final_calibrated.pt"
    stream._atomic_save_ckpt(path, policy, config={},
        extra=dict(calibration=dict(global_shifts={}, per_char={}), dir_change_gate=gate))
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert B.require_post_calibration_gate(ck) == gate
    for diff in (dict(changed=62), dict(lo=0.), dict(hi=.55), dict(stage="pre_calibration"),
                 dict(seed=0), dict(temperature=.6), dict(sample_rate=.18), dict(n=True),
                 dict(holdout_matches=0), dict(passed=1), dict(sample_passed=False)):
        with pytest.raises(ValueError):
            B.require_post_calibration_gate(dict(ck, dir_change_gate={**gate, **diff}))
    with pytest.raises(ValueError):
        B.require_post_calibration_gate(dict(ck, dir_change_gate=dict(n=300, passed=True)))
    ck["model"]["char_bias_dir"][6, 0] += 1.
    with pytest.raises(ValueError, match="model state"):
        B.require_post_calibration_gate(ck)


def test_small_artifacts_save_but_never_pass(policy, tmp_path):
    cal = episode(policy, "a")
    short = episode(policy, "b")
    short.tg_seq["sup"][255:] = False
    for held, count in (([], 0), ([short, short], 255)):
        gate = B.post_calibration_gate_v14(policy, [cal], held)
        assert gate["n"] == count and not gate["passed"]
        path = tmp_path / f"tiny_{count}.pt"
        stream._atomic_save_ckpt(path, policy, config={},
            extra=dict(calibration=dict(global_shifts={}, per_char={}), dir_change_gate=gate))
        with pytest.raises(ValueError, match="counts"):
            B.require_post_calibration_gate(torch.load(path, map_location="cpu", weights_only=True))
    short.tg_seq["sup"][255] = True
    gate = B.post_calibration_gate_v14(policy, [cal], [short])
    assert gate["passed"] and gate["n"] == 256
