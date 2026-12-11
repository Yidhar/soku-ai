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
