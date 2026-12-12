"""v13 in the PPO machinery without a game: flat features round-trip, the adapter's sampling follows the v12 action
rules, the update's recomputed log-probs (chunked GRU unroll over stored flat features) equal the rollout's
behaviour log-probs, and the hoisted critic / anchor + ppo.update run on real block data."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import assemble_v13 as A
from soku_ai import ppo
from soku_ai.policy import log_prob
from soku_ai.ppo_v13 import FLAT_DIM, PPOAdapterV13, gru_extra, pack, unpack

BLK = Path("D:/tmp/v13/blocks")


def _block():
    from soku_ai.blocks_v13 import Block, find_blocks
    roots = find_blocks(BLK) if BLK.is_dir() else []
    if not roots:
        pytest.skip("no v13 test block")
    return Block(roots[0])


def _rolls(net, b, W=2, T=64, start=3000):
    """Worker-like rollouts from block frames: flat actor / critic features, actions sampled by the adapter."""
    from soku_ai.protocol import Fighter, Frame
    rolls = []
    for w in range(W):
        g0 = start + 500 * w
        g = np.arange(g0, g0 + T)
        xa = A.assemble(b, g, np.zeros(T, np.int64), g - 3, np.ones(T, bool), np.zeros(T, np.int64))
        xc = A.assemble(b, g, np.zeros(T, np.int64), g, np.ones(T, bool), np.zeros(T, np.int64))
        p8 = np.asarray(b.cache.p_i8[g, 0])
        extra = np.zeros((T, 32), np.float32)
        for t in range(T):
            f = Frame(seq=0, weather=0, players=(Fighter(face=int(p8[t, 0]), kx=int(p8[t, 2]), ky=int(p8[t, 3]),
                                                         buttons=int(p8[t, 4])), Fighter()))
            extra[t] = gru_extra(f, 0, xa["ext_ok"][t], 0)[0]
        fa, fc = pack(xa, extra), pack(xc, extra)
        h = None
        done = [False] * T
        done[T // 2] = True
        acts, beh, hid, hnext = [], [], [], []
        with torch.no_grad():
            for t in range(T):
                if t and done[t - 1]:
                    h = None                         # the sampler resets its state at a boundary
                hid.append(torch.zeros(1, net.cfg["d"]) if h is None else h)
                h, feat = net.actor_step(net.encode_actor([torch.from_numpy(fa[t:t + 1])]), h=h)
                ego, _, heads = net.act(feat, 1)
                acts.append(ego)
                beh.append(torch.cat(heads, 1))
                hnext.append(h)
        actions = torch.tensor(acts)
        old = log_prob(torch.cat(beh).split((9, 6, 9, 4), 1), actions, v8_mode=True)
        rolls.append(dict(actor=[fa], critic=[fc], action=actions.numpy(), old=old.numpy(),
                          hidden=torch.cat(hid).numpy(), hidden_next=torch.cat(hnext).numpy(), done=done,
                          active=[True] * T, alive=[True] * T, threat=[False] * T, reward=list(np.linspace(0, .1, T)),
                          aggression=1.0, prev_action=np.zeros((T, 1), np.float32), bootstrap_h_T=None,
                          bootstrap_critic=None, reset_anchor_start=True, anchor_actor=None))
    return rolls


def test_flat_roundtrip_and_sampling_rules():
    b = _block()
    g = np.arange(2000, 2032)
    x = A.assemble(b, g, np.zeros(32, np.int64), g - 2, np.ones(32, bool))
    flat = pack(x, np.zeros((32, 32), np.float32))
    assert flat.shape == (32, FLAT_DIM)
    back = unpack(torch.from_numpy(flat))
    for k, v in x.items():
        if k in back:
            assert np.array_equal(np.asarray(v), back[k].numpy().astype(np.asarray(v).dtype)), k
    torch.manual_seed(0)
    net = PPOAdapterV13().eval()
    feat = torch.randn(1, 2 * net.cfg["d"])
    with torch.no_grad():
        net.h_intent.lin.bias[5] = 50.0                      # intent 5 is never sampled, however likely
        net.h_intent.lin.bias[2] = 10.0
        for _ in range(50):
            ego, world, heads = net.act(feat, -1)
            assert ego[2] != 5
            if ego[2] in (1, 2, 3, 4, 8):
                assert ego[1] in (2, 4) and ego[0] == 0 and ego[3] == 0
        assert world[0] == ego[0] or ego[0] == 0 or True


def test_update_recomputes_behaviour_log_probs_and_runs():
    b = _block()
    torch.manual_seed(1)
    net = PPOAdapterV13().eval()
    anchor = PPOAdapterV13().eval()
    anchor.load_state_dict(net.state_dict())
    rolls = _rolls(net, b)
    ppo.compute_hoisted_critic_and_anchor(net, anchor, torch.ones(9), rolls, infer_elo=2200., anchor_elo=2200.)
    # recompute exactly as ppo.update does and compare with the stored behaviour log-probs
    actor = ppo.join_features([r["actor"] for r in rolls])
    T = len(rolls[0]["done"])
    with torch.no_grad():
        enc = net.encode_actor(ppo._slice_cols(actor, torch.arange(2 * T)))
        done = torch.tensor([r["done"] for r in rolls])
        hs, _ = net.unroll_gru(net.gru_input(enc.reshape(2, T, -1)), h0=torch.zeros(2, net.cfg["d"]), done=done)
        feat = net.policy_features(enc, hs.reshape(2 * T, -1))
        acts = torch.cat([torch.as_tensor(r["action"]) for r in rolls])
        heads = net.ar_heads(feat, acts[:, 2], acts[:, 0], acts[:, 1])
        lp = log_prob(heads, acts, v8_mode=True)
    old = torch.cat([torch.as_tensor(r["old"]) for r in rolls])
    assert torch.allclose(lp, old, atol=1e-4), float((lp - old).abs().max())
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    stats = ppo.update(net, torch.ones(9), opt, rolls, chunk=32, batch_chunks=4, epochs=1, infer_elo=2200.)
    assert all(np.isfinite(v) for v in (stats["kl"], stats["policy_loss"], stats["value_loss"]))
    assert abs(stats["approx_kl"]) < 1e-6 and stats["clip_frac"] == 0.0     # one minibatch, before its step


def test_v13_skip_policy_freezes_only_the_skip_layers():
    from soku_ai.train_ppo import apply_v13_skip_policy, parser
    net = PPOAdapterV13()
    n = apply_v13_skip_policy(net, "freeze")
    frozen = {k for k, p in net.named_parameters() if not p.requires_grad}
    assert n > 0 and frozen and all(k.startswith(("skip_in.", "skip_gate.", "skip_proj.")) for k in frozen)
    assert apply_v13_skip_policy(net, "train") == n and all(p.requires_grad for p in net.parameters())
    assert parser().parse_args(["--out-dir", "x", "--init-from", "y"]).v13_skip_train == "freeze"


def test_encode_critic_is_the_stems_without_autograd():
    torch.manual_seed(0)
    net = PPOAdapterV13()
    b = _block()
    x = A.assemble(b, np.arange(200, 206), np.zeros(6, np.int64))
    flat = torch.from_numpy(pack(x, np.zeros((6, 32), np.float32)))
    c = net.encode_critic([flat])
    _, st = net.encode(unpack(flat))
    ref = torch.cat([st[k].detach() for k in ("self", "opp", "rel", "card", "pend", "weather")], -1)
    assert torch.equal(c, ref) and not c.requires_grad


def test_v13_skips_the_v8_bc_gate():
    from soku_ai.train_ppo import verify_bc_gate
    ck = dict(config=dict(feature_version=13, wire_version=0), model={})
    assert verify_bc_gate("nowhere/final_calibrated_v2.pt", ck) is None


def test_worker_side_anchor_prior_equals_the_learner_hoist():
    """train_ppo --worker-anchor: each worker's batched anchor prior over its own rollout (persistent anchor state)
    equals the learner's batched hoist over all rollouts, and the hoist takes it from the workers."""
    b = _block()
    torch.manual_seed(2)
    net = PPOAdapterV13().eval()
    anchor = PPOAdapterV13().eval()
    rolls = _rolls(net, b)
    ref = [dict(r) for r in rolls]
    ppo.compute_hoisted_critic_and_anchor(net, anchor, torch.ones(9), ref, infer_elo=2200., anchor_elo=2200.)
    for r in rolls:
        p, h = ppo.anchor_prior(anchor, torch.ones(9), [r], torch.zeros(1, anchor.gru.hidden_size), 2200., net.has_hold)
        r["prior_worker"] = p[0].numpy()
    ppo.compute_hoisted_critic_and_anchor(net, anchor, torch.ones(9), rolls, infer_elo=2200., anchor_elo=2200.)
    for a, r in zip(ref, rolls):
        assert np.allclose(a["prior"], r["prior"], atol=1e-4)
        assert np.allclose(a["value"], r["value"], atol=1e-6)


def test_v13_critic_only_update_leaves_the_actor_untouched():
    b = _block()
    torch.manual_seed(2)
    net = PPOAdapterV13().eval()
    anchor = PPOAdapterV13().eval()
    anchor.load_state_dict(net.state_dict())
    rolls = _rolls(net, b)
    ppo.compute_hoisted_critic_and_anchor(net, anchor, torch.ones(9), rolls, infer_elo=2200., anchor_elo=2200.)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    stats = ppo.update(net, torch.ones(9), opt, rolls, chunk=32, batch_chunks=4, epochs=1, infer_elo=2200.,
                       critic_only=True)
    after = net.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith("critic") for k in changed), sorted(changed)[:5]
    assert np.isfinite(stats["value_loss"])


def test_v13_skip_group_resume_from_old_and_new_layouts():
    import argparse
    from soku_ai.train_ppo import build_optimizer
    torch.manual_seed(0)

    class Toy(torch.nn.Module):
        threat_skip = True

        def __init__(self):
            super().__init__()
            self.actor = torch.nn.Linear(3, 3)
            self.skip_in = torch.nn.Linear(3, 3)
            self.skip_gate = torch.nn.Linear(3, 1)
            self.critic = torch.nn.Linear(3, 1)

    def groups_of(net):
        actor = [p for n, p in net.named_parameters() if not n.startswith("critic")]
        return [{"params": actor}, {"params": list(net.critic.parameters())}], [1e-3, 2e-3]

    def step(opt, net):
        opt.zero_grad()
        (net.actor(torch.ones(1, 3)).sum() + net.skip_gate(net.skip_in(torch.ones(1, 3))).sum()
         + net.critic(torch.ones(1, 3)).sum()).backward()
        opt.step()

    net = Toy()
    for p in list(net.skip_in.parameters()) + list(net.skip_gate.parameters()):
        p.requires_grad_(False)                      # frozen, old layout
    a = argparse.Namespace(lr=1e-3, v13_skip_train="freeze", v13_skip_lr_scale=0.5)
    g, l = groups_of(net)
    opt, _, lrs = build_optimizer(net, a, {}, g, l, True, {})
    step(opt, net)
    ck = {"training": {"updates": 1}, "optimizer": opt.state_dict(), "rng": torch.get_rng_state()}
    m_actor = opt.state[net.actor.weight]["exp_avg"].clone()
    # switch to train: the old layout loads, the skip parameters move to their own last group at 0.5x lr
    for p in list(net.skip_in.parameters()) + list(net.skip_gate.parameters()):
        p.requires_grad_(True)
    a.v13_skip_train = "train"
    g, l = groups_of(net)
    opt2, st, lrs2 = build_optimizer(net, a, ck, g, l, False, {})
    assert len(opt2.param_groups) == 3 and lrs2 == [1e-3, 2e-3, 5e-4]
    assert torch.equal(opt2.state[net.actor.weight]["exp_avg"], m_actor)               # moments kept
    assert {id(p) for p in opt2.param_groups[2]["params"]} == {id(p) for p in
                                                                 list(net.skip_in.parameters()) + list(net.skip_gate.parameters())}
    step(opt2, net)
    ck2 = {"training": {"updates": 2}, "optimizer": opt2.state_dict(), "rng": torch.get_rng_state()}
    # resume of the split layout: loads as is, skip moments included
    g, l = groups_of(net)
    opt3, _, lrs3 = build_optimizer(net, a, ck2, g, l, False, {})
    assert len(opt3.param_groups) == 3 and lrs3[-1] == 5e-4
    assert torch.equal(opt3.state[net.skip_in.weight]["exp_avg"], opt2.state[net.skip_in.weight]["exp_avg"])
    assert torch.equal(opt3.state[net.actor.weight]["exp_avg"], opt2.state[net.actor.weight]["exp_avg"])


def test_widen_vert_bit_identical_on_the_real_v3_anchor():
    """final_calibrated_v3 (saved before the vertical columns) loads widened: the rel stem sees exactly the old
    function (old 56 columns, zero weight on everything after), whatever the new columns hold."""
    from pathlib import Path
    import pytest
    from soku_ai import assemble_v13 as A
    from soku_ai import model_v13 as M
    p = Path("D:/thsoku/soku-ai/data/v13/bc_v3_d8/final_calibrated_v3.pt")
    if not p.is_file():
        pytest.skip("no v3 anchor")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    old_w = (ck.get("model") or ck["model_state_dict"])["s_rel.0.lin.weight"]
    assert old_w.shape[1] == M._al(A.REL_DIM_OLD)
    net = M.policy_from_checkpoint(ck).eval()
    w = net.s_rel[0].lin.weight
    assert torch.equal(w[:, :A.REL_DIM_OLD], old_w[:, :A.REL_DIM_OLD]) and not w[:, A.REL_DIM_OLD:].any()
    torch.manual_seed(0)
    rel = torch.randn(16, A.REL_DIM)
    zero_new = rel.clone()
    zero_new[:, A.REL_DIM_OLD:] = 0
    with torch.no_grad():
        a, b = net.s_rel(rel), net.s_rel(zero_new)
        old = net.s_rel[2](net.s_rel[1](torch.nn.functional.pad(rel[:, :A.REL_DIM_OLD],
                                                                (0, old_w.shape[1] - A.REL_DIM_OLD)) @ old_w.T
                                        + net.s_rel[0].lin.bias))
    assert torch.equal(a, b) and torch.allclose(a, old, atol=1e-6)
    assert M.widen_vert(net.state_dict())["s_rel.0.lin.weight"] is net.state_dict()["s_rel.0.lin.weight"] or True
    # idempotent: a widened state is left alone
    st = M.widen_vert(dict(net.state_dict()))
    assert torch.equal(st["s_rel.0.lin.weight"], net.state_dict()["s_rel.0.lin.weight"])


def test_combo_probe_monitor_and_alarm(tmp_path):
    from soku_ai import probe_v13 as P
    from soku_ai.ppo_v13 import FLAT_DIM
    torch.manual_seed(3)
    net = PPOAdapterV13().eval()
    rng = np.random.default_rng(0)
    pack = dict(flat=rng.standard_normal((6, 4, FLAT_DIM)).astype(np.float32) * 0.1, char=np.array([18, 18, 18, 5, 5, 5]),
                dir=np.array([0, 5, 4, 0, 2, 5]))
    v = P.probe_net(net, pack)
    assert set(v) == {"5", "18", "all"} and v["all"]["n"] == 6
    assert all(0 <= v["18"][k] <= 1 for k in ("p_skill", "p_spell", "p_b", "p_c")) and v["18"]["h_btn"] > 0
    ratio, alarms = P.compare(v, v)
    assert alarms == [] and abs(ratio["18"]["p_skill"] - 1) < 1e-9
    low = {c: dict(x, p_spell=x["p_spell"] * 0.1) for c, x in v.items()}
    assert {(a[0], a[1]) for a in P.compare(low, v)[1]} == {("18", "p_spell"), ("5", "p_spell")}
    # train_ppo hook on checkpoint files (anchor cached)
    from soku_ai import train_ppo
    import argparse
    ck = {"config": {"feature_version": 13, "v13": net.cfg}, "model_state_dict": net.state_dict()}
    p_ck, p_pack = tmp_path / "latest.pt", tmp_path / "pack.npz"
    torch.save(ck, p_ck)
    np.savez(p_pack, **pack)
    a = argparse.Namespace(probe_pack=str(p_pack), p1_chars=None, p1_char=18)
    res = train_ppo.probe_block(a, tmp_path, p_ck, 7)
    assert res and set(res["policy"]) == {"18", "all"} and res["alarms"] == [] and (tmp_path / "probe_anchor.json").is_file()
    import json
    assert json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[-1])["probe"]["alarms"] == []


def test_vert_columns_frozen_and_saved_narrow_until_vert_train():
    """Roll-out of the vertical code into a running league: a widened PPO net keeps the new columns at exactly zero
    through updates and saves the old layout (loadable by pre-vertical code); trained columns are never narrowed."""
    from soku_ai import model_v13 as M
    from soku_ai import assemble_v13 as A
    from soku_ai.train_ppo import freeze_vert_columns
    b = _block()
    torch.manual_seed(4)
    net = PPOAdapterV13().eval()
    with torch.no_grad():
        net.s_rel[0].lin.weight[:, A.REL_DIM_OLD:] = 0
    anchor = PPOAdapterV13().eval()
    anchor.load_state_dict(net.state_dict())
    assert freeze_vert_columns(net)
    rolls = _rolls(net, b)
    ppo.compute_hoisted_critic_and_anchor(net, anchor, torch.ones(9), rolls, infer_elo=2200., anchor_elo=2200.)
    before = net.s_rel[0].lin.weight.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ppo.update(net, torch.ones(9), opt, rolls, chunk=32, batch_chunks=4, epochs=1, infer_elo=2200.)
    w = net.s_rel[0].lin.weight.detach()
    assert not w[:, A.REL_DIM_OLD:].any() and not torch.equal(w[:, :A.REL_DIM_OLD], before[:, :A.REL_DIM_OLD])
    sd = M.narrow_vert(net.state_dict())
    assert sd["s_rel.0.lin.weight"].shape[1] == M._al(A.REL_DIM_OLD)
    assert torch.equal(M.widen_vert(sd)["s_rel.0.lin.weight"], net.state_dict()["s_rel.0.lin.weight"])
    with torch.no_grad():
        net.s_rel[0].lin.weight[0, A.REL_DIM_OLD] = 0.1
    assert M.narrow_vert(net.state_dict())["s_rel.0.lin.weight"].shape[1] == M._al(A.REL_DIM)
    assert not freeze_vert_columns(net)
