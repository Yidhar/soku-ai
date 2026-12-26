"""Comprehensive tests for V14 Actor Config C (model_v14.py) & CTDE Critic / PPOAdapterV14 (ppo_v14.py)."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from soku_ai import model_v14 as M
from soku_ai import ppo_v14 as P


def _rand_actor_inputs(net: M.PolicyV14, batch=2, *, seed=0, n_enemy=12, n_back=16, slow_evt=False, clear_weather=False):
    g = torch.Generator().manual_seed(seed)
    ex = M.dummy_actor_inputs(net, batch=batch, n_enemy=n_enemy, n_back=n_back)
    for k in ("self", "opp", "rel", "card_slots", "card_global", "pend", "weather", "opp_profile", "obj_e", "obj_b", "extra"):
        ex[k] = torch.randn(ex[k].shape, generator=g) * 0.5
    if clear_weather:
        ex["weather"].zero_()
        ex["weather_ids"].fill_(M.WEATHER_NONE_ID)
    else:
        ex["weather_ids"] = torch.randint(1, 22, ex["weather_ids"].shape, generator=g)
    ex["ids"] = torch.stack(
        (
            torch.randint(1, min(100, net.cfg["n_act"]), (batch,), generator=g),
            torch.randint(1, min(100, net.cfg["n_act"]), (batch,), generator=g),
            torch.randint(1, 21, (batch,), generator=g),
            torch.randint(1, 21, (batch,), generator=g),
        ),
        dim=1,
    )
    ex["card_idx"] = torch.randint(0, min(100, net.cfg["n_card"]), (batch, M.N_HAND_SLOTS), generator=g)
    ex["obj_e_act"] = torch.randint(0, min(100, net.cfg["n_obj_act"]), ex["obj_e_act"].shape, generator=g)
    ex["obj_b_act"] = torch.randint(0, min(100, net.cfg["n_obj_act"]), ex["obj_b_act"].shape, generator=g)
    ex["slow_evt"] = torch.full((batch, 1), bool(slow_evt), dtype=torch.bool)
    return ex


def _rand_critic_inputs(critic: P.CriticV14, batch=2, *, seed=7, n_enemy=12, n_back=16):
    g = torch.Generator().manual_seed(seed)
    ex = P.dummy_critic_inputs(critic, batch=batch, n_enemy=n_enemy, n_back=n_back)
    for k in ("self", "opp", "rel", "card_slots", "card_global", "weather", "opp_profile", "priv", "obj_e", "obj_b"):
        ex[k] = torch.randn(ex[k].shape, generator=g) * 0.5
    ex["ids"] = torch.stack(
        (
            torch.randint(1, min(100, critic.cfg["n_act"]), (batch,), generator=g),
            torch.randint(1, min(100, critic.cfg["n_act"]), (batch,), generator=g),
            torch.randint(1, 21, (batch,), generator=g),
            torch.randint(1, 21, (batch,), generator=g),
        ),
        dim=1,
    )
    ex["card_idx"] = torch.randint(0, min(100, critic.cfg["n_card"]), (batch, M.N_HAND_SLOTS), generator=g)
    ex["weather_ids"] = torch.randint(1, 22, ex["weather_ids"].shape, generator=g)
    ex["obj_e_act"] = torch.randint(0, min(100, critic.cfg["n_obj_act"]), ex["obj_e_act"].shape, generator=g)
    ex["obj_b_act"] = torch.randint(0, min(100, critic.cfg["n_obj_act"]), ex["obj_b_act"].shape, generator=g)
    return ex


# ---------------------------------------------------------------------------------------------------------------
# 1. Config C Actor param count, alignment, clean threat skip into ALL 4/6 heads
# ---------------------------------------------------------------------------------------------------------------

def test_config_c_actor_param_count_alignment_and_skip():
    net = M.PolicyV14(aux=True)
    live_step = M.LiveStepV14(net)

    n_live = M.count_parameters(live_step)
    n_train = M.count_parameters(net)
    assert 3_500_000 <= n_live <= 4_200_000, f"Config C live params {n_live} out of [3.5M, 4.2M]"
    assert n_train > n_live
    assert net.cfg["arch"] == "config_c"
    assert net.bg_sa is not None and net.bg_mp_empty is not None
    assert not hasattr(net, "skip_gate") and not hasattr(net, "skip_proj")
    assert not hasattr(net, "critic")
    assert M.unaligned_layers(net) == []
    assert not any(isinstance(m, M.AlignedLinear) for m in live_step.modules())
    # Wave 2 (#159): dynamic N_OBJ_ACT == 892 sync (890=Frozen Frog 1016, 891=Catfish 1020)
    from soku_ai import tables_v14 as T14
    assert T14.N_OBJ_ACT == 892
    assert net.cfg["n_obj_act"] == 892
    assert net.obj_emb.num_embeddings == 892
    assert live_step.actor.obj_emb.num_embeddings == 892

    # Verify bounded skip RMS, 890/891 system trap object embedding grads, & gradient flow from ALL heads into skip_in
    x = _rand_actor_inputs(net, batch=4, seed=11, n_enemy=24, n_back=32, slow_evt=True)
    x["obj_e_act"][:, 0] = 890  # Frozen Frog (1016)
    x["obj_e_act"][:, 1] = 891  # Catfish (1020)
    x["obj_e"] = x["obj_e"] * 20.0  # stress extreme threat inputs
    h_f = torch.zeros(4, net.d)
    h_s = torch.zeros(4, net.d_slow)
    feat, _, _, st = net.forward_step(x, h_f, h_s)
    skip = st["skip"]
    assert skip.shape == (4, M.D_SKIP)
    rms = float(skip.pow(2).mean().sqrt().item())
    assert 0.5 <= rms <= 1.5, f"skip RMS should stay bounded ~1.0 via LN, got {rms}"
    g_obj = torch.autograd.grad(feat.pow(2).sum(), net.obj_emb.weight, retain_graph=True)[0]
    assert float(g_obj[890].abs().sum().item()) > 0.0 and float(g_obj[891].abs().sum().item()) > 0.0

    # Verify EVERY head (intent, dir, chord, use_d, skill_bc, AND hold!) depends on the skip slice
    core = feat[:, :net.d_fuse].detach()
    sk = feat[:, net.d_fuse:].detach().requires_grad_(True)
    f_test = torch.cat((core, sk), -1)
    d_idx = torch.tensor([0, 4, 6, 8], dtype=torch.long)
    c_idx = torch.tensor([0, 3, 5, 11], dtype=torch.long)
    i_idx = torch.tensor([0, 5, 1, 8], dtype=torch.long)
    for name, logits in (
        ("intent", net.intent_logits(f_test)),
        ("dir", net.dir_logits(f_test, i_idx)),
        ("chord", net.chord_logits(f_test, d_idx)),
        ("use_d", net.use_d_logits(f_test, d_idx)),
        ("skill_bc", net.skill_bc_logits(f_test, i_idx)),
        ("hold", net.hold_logits(f_test, d_idx, c_idx)),
    ):
        g_sk = torch.autograd.grad(logits.pow(2).sum(), sk, retain_graph=True)[0]
        assert float(g_sk.abs().max().item()) > 1e-6, f"Head {name!r} does not receive skip gradient!"


# ---------------------------------------------------------------------------------------------------------------
# 2. CriticV14 param count, zero MHA/SwiGLU, independence, lag=0 object & CTDE priv sensitivity
# ---------------------------------------------------------------------------------------------------------------

def test_critic_v14_param_count_zero_mha_and_sensitivity():
    adapter = P.PPOAdapterV14(aux=True)
    critic = adapter.critic
    n_c = M.count_parameters(critic)
    assert 800_000 <= n_c <= 1_300_000, f"CriticV14 params {n_c} out of [0.8M, 1.3M]"
    assert critic.cfg["n_obj_act"] == 892
    assert critic.obj_emb.num_embeddings == 892

    # ZERO MHA and ZERO SwiGLU inside CriticV14
    assert not any(isinstance(m, M.MHA) for m in critic.modules())
    assert not any(isinstance(m, M.SwiGLU) for m in critic.modules())

    # 100% disjoint parameters from Actor
    a_params, c_params = adapter.parameter_groups()
    assert {id(p) for p in a_params}.isdisjoint({id(p) for p in c_params})
    assert len(a_params) + len(c_params) == len(list(adapter.parameters()))

    # Sensitive to obj_e, obj_b, and CTDE priv timers
    critic.eval()
    xc0 = _rand_critic_inputs(critic, batch=2, seed=21, n_enemy=8, n_back=10)
    with torch.no_grad():
        v0, _, _ = critic.step(xc0)
        for key in ("obj_e", "obj_b", "priv"):
            xc1 = {k: v.clone() for k, v in xc0.items()}
            xc1[key] = xc1[key] + 1.5
            v1, _, _ = critic.step(xc1)
            assert float((v1 - v0).abs().max().item()) > 1e-4, f"Critic insensitive to {key!r}"


# ---------------------------------------------------------------------------------------------------------------
# 3. LiveStepV14 strips Critic / h_bullet / aux_* completely
# ---------------------------------------------------------------------------------------------------------------

def test_livestep_strips_critic_bullet_and_aux():
    adapter = P.PPOAdapterV14(aux=True)
    for src in (adapter.actor, adapter):
        live = M.LiveStepV14(src).eval()
        forbidden = ("critic", "h_bullet", "aux", "popart")
        bad_params = [n for n, _ in live.named_parameters() if any(tok in n.lower() for tok in forbidden)]
        bad_mods = [n for n, _ in live.named_modules() if any(tok in n.lower() for tok in forbidden)]
        assert bad_params == [], f"Forbidden params leaked into LiveStepV14: {bad_params}"
        assert bad_mods == [], f"Forbidden modules leaked into LiveStepV14: {bad_mods}"

        tr = M.make_live_step_v14(src)
        g_str = str(tr.graph).lower()
        for tok in forbidden:
            assert tok not in g_str, f"Forbidden op/weight {tok!r} found in traced LiveStepV14 graph!"


# ---------------------------------------------------------------------------------------------------------------
# 4. torch.jit.trace matches eager (< 1e-5) for slow_evt=False (bit-exact h_slow) & slow_evt=True (updates!)
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("flat_input", [False, True])
def test_livestep_trace_matches_eager_slow_evt_modes(flat_input):
    torch.manual_seed(42)
    net = M.PolicyV14(aux=True).eval()
    # Give slow_film non-zero weights so h_slow truly modulates both Query and Fusion!
    with torch.no_grad():
        net.slow_film_q.lin.weight.normal_(std=0.05)
        net.slow_film_fuse.lin.weight.normal_(std=0.05)

    tr = M.make_live_step_v14(net, flat_input=flat_input)
    h_f0 = torch.randn(1, net.d)
    h_s0 = torch.randn(1, net.d_slow)
    temp = torch.tensor(0.8)
    u = torch.rand(1, M.U_DIM_V14)

    for slow_evt in (False, True):
        x = _rand_actor_inputs(net, batch=1, seed=100 + int(slow_evt), n_enemy=16, n_back=20, slow_evt=slow_evt)
        with torch.no_grad():
            feat_e, hf_e, hs_e, _ = net.forward_step(x, h_f0, h_s0)
            act_e = M.gumbel_sample_v14(net, feat_e, u, temp, allow_use_card=M.allow_use_card(x))
            if flat_input:
                flat = torch.from_numpy(P.pack_actor(x))
                act_t, hf_t, hs_t = tr(flat, h_f0, h_s0, temp, u)
            else:
                vals = [x[k] for k in M.LIVE_KEYS_V14]
                act_t, hf_t, hs_t = tr(*vals, h_f0, h_s0, temp, u)

        assert float((hf_e - hf_t).abs().max().item()) < 1e-5
        assert float((hs_e - hs_t).abs().max().item()) < 1e-5
        for ae, at in zip(act_e, act_t):
            assert torch.equal(ae, at)

        if not slow_evt:
            # Bit-exact invariance when slow_evt == False
            assert torch.equal(hs_e, h_s0)
            assert torch.equal(hs_t, h_s0)
        else:
            # Must actually update when slow_evt == True
            assert float((hs_e - h_s0).abs().max().item()) > 1e-4
            assert float((hs_t - h_s0).abs().max().item()) > 1e-4


def test_clear_weather_exact_identity_and_cached_ref():
    net = M.PolicyV14(aux=False).eval()
    x_clear = _rand_actor_inputs(net, batch=3, seed=5, clear_weather=True)
    with torch.no_grad():
        st = net.stems(x_clear)
        fi = net.film_input(st["weather"], x_clear["weather"], x_clear["weather_ids"])
        assert float(fi.abs().max().item()) == 0.0

        ref = net.freeze_weather_ref()
        fi_cached = net.film_input(st["weather"], x_clear["weather"], x_clear["weather_ids"])
        assert float(fi_cached.abs().max().item()) == 0.0

        # Non-clear weather matches uncached vs cached to < 1e-6
        x_w = _rand_actor_inputs(net, batch=3, seed=6, clear_weather=False)
        st_w = net.stems(x_w)
        fi_c = net.film_input(st_w["weather"], x_w["weather"], x_w["weather_ids"])
        net.train(True)  # auto-invalidates cache
        net.eval()
        fi_live = net.film_input(st_w["weather"], x_w["weather"], x_w["weather_ids"])
        assert float((fi_c - fi_live).abs().max().item()) < 1e-6
        assert ref.shape == (1, M.STEMS["weather"])


# ---------------------------------------------------------------------------------------------------------------
# 5. Aux heads (incl. aux_card_legality) train card_emb & empty object pools stay NaN-free
# ---------------------------------------------------------------------------------------------------------------

def test_aux_card_legality_trains_card_emb_and_empty_pools_finite():
    net = M.PolicyV14(aux=True)
    critic = P.CriticV14()
    T, B = 6, 3

    # Build [T, B] chunk with ALL empty object masks to also verify zero NaN gradients on empty pools
    x_step = _rand_actor_inputs(net, batch=T * B, seed=33, n_enemy=0, n_back=0, slow_evt=True)
    x_seq = {k: v.reshape(T, B, *v.shape[1:]) for k, v in x_step.items()}
    feat, hf_T, hs_T, trunk, st = net.forward_chunk(x_seq)

    assert st["card_slots_h"].shape == (T, B, M.N_HAND_SLOTS, M.D_CARD_SLOT_H)
    assert st["enemy"].shape == (T, B, 2 * M.D_EN)
    aux_out = net.aux_logits(feat, slot_h=st["card_slots_h"])
    assert set(aux_out.keys()) == {
        "opp8", "opp15", "risk20", "hp60", "card_legality",
        "combo_continue", "combo_finish", "combo_return", "oki_value", "cancel_branch",
    }
    assert aux_out["card_legality"].shape == (T, B, M.N_HAND_SLOTS, M.N_CARD_LEG)
    b_logits = net.bullet_logits(st["enemy"])
    assert b_logits.shape == (T, B, M.N_BULLET)

    # First check card_legality alone drives card_emb gradient!
    net.zero_grad()
    leg_loss = F.binary_cross_entropy_with_logits(aux_out["card_legality"], torch.ones_like(aux_out["card_legality"]))
    leg_loss.backward(retain_graph=True)
    assert net.card_emb.weight.grad is not None
    assert float(net.card_emb.weight.grad.abs().sum().item()) > 0.0
    assert torch.isfinite(net.card_emb.weight.grad).all()

    # Full backward including all heads + empty pools -> every gradient finite
    net.zero_grad()
    heads = net.ar_heads(feat, torch.zeros(T, B, dtype=torch.long), torch.zeros(T, B, dtype=torch.long),
                         torch.zeros(T, B, dtype=torch.long))
    loss = (
        sum(h.pow(2).mean() for h in heads)
        + b_logits.pow(2).mean()
        + sum(v.pow(2).mean() for v in aux_out.values())
    )
    loss.backward()
    for name, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite actor grad in {name}"

    # Empty pools on CriticV14 -> finite gradients everywhere
    xc_step = _rand_critic_inputs(critic, batch=T * B, seed=34, n_enemy=0, n_back=0)
    xc_seq = {k: v.reshape(T, B, *v.shape[1:]) for k, v in xc_step.items()}
    vd, vn, _, _ = critic.forward_chunk(xc_seq)
    c_loss = vn.pow(2).mean()
    c_loss.backward()
    for name, p in critic.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite critic grad in {name}"


# ---------------------------------------------------------------------------------------------------------------
# 6. Unified Temperature Parity (LiveStepV14 == PPOAdapterV14) & Unambiguous Action Invariants
# ---------------------------------------------------------------------------------------------------------------

def test_unified_temperature_parity_and_action_invariants():
    torch.manual_seed(77)
    adapter = P.PPOAdapterV14(aux=False).eval()
    tr = M.make_live_step_v14(adapter)
    x = _rand_actor_inputs(adapter.actor, batch=1, seed=78, n_enemy=10, n_back=12, slow_evt=True)
    flat = torch.from_numpy(P.pack_actor(x))
    vals = [x[k] for k in M.LIVE_KEYS_V14]
    h_f0 = torch.randn(1, adapter.actor.d)
    h_s0 = torch.randn(1, adapter.actor.d_slow)

    for temp_val in (0.4, 0.7, 1.0, 1.5, 2.2):
        for draw in range(5):
            u = torch.rand(1, M.U_DIM_V14)
            with torch.no_grad():
                act_live, hf_l, hs_l = tr(*vals, h_f0, h_s0, torch.tensor(temp_val), u)
                (ego_p, world_p, heads_p), hf_p, hs_p, feat_p = adapter.step_actor(
                    flat, h_fast=h_f0, h_slow=h_s0, face=-1, temperature=temp_val, rng_u=u
                )
            live_ego = tuple(int(t[0].item()) for t in act_live)
            assert live_ego == ego_p, f"Temp={temp_val} mismatch: live={live_ego} vs ppo={ego_p}"
            assert float((hf_l - hf_p).abs().max().item()) < 1e-5
            assert float((hs_l - hs_p).abs().max().item()) < 1e-5

            # Action space bitmask invariants
            intent, d, chord, use_d, skill_bc, hold, bits = ego_p
            assert 0 <= intent < M.N_INTENT
            if intent == M.DIRECT_INTENT:
                assert (bits & 0x20) == 0, "Direct chord must NEVER set bit5 (UseCard)!"
                assert bits == M.CHORDS_V14[chord]
                assert 0 <= hold < M.N_HOLD
            elif intent == M.USE_CARD_INTENT:
                assert bits in M.USE_D_BITS and (bits & 0x20) == 0x20
                assert hold == 0
            elif intent in M.SKILL_INTENTS:
                assert bits in M.SKILL_BC_BITS
                assert d == 0 and hold == 0
            else:
                assert intent in M.DASH_INTENTS
                assert bits == 0 and d == 0 and hold == 0

    # Distributional check at T=0.55: Gumbel-max matches analytical softmax(logits / T) on intent
    net = adapter.actor
    with torch.no_grad():
        feat_single = feat_p.expand(4000, -1)
        u_mc = torch.rand(4000, M.U_DIM_V14)
        temp_mc = 0.55
        intent_mc, *_ = M.gumbel_sample_v14(net, feat_single, u_mc, temp_mc)
        emp = torch.bincount(intent_mc, minlength=M.N_INTENT).float() / 4000.0
        exact = F.softmax(net.intent_logits(feat_p)[0].float() / temp_mc, dim=-1)
        assert float((emp - exact).abs().max().item()) < 0.03


# ---------------------------------------------------------------------------------------------------------------
# 7. Exact log_prob_v14 normalization (sum = 1.0), policy_stats_v14, and context-gated reverse_kl_v14
# ---------------------------------------------------------------------------------------------------------------

def test_log_prob_v14_exact_normalization_and_kl():
    torch.manual_seed(99)
    net = M.PolicyV14(aux=False).eval()
    x = _rand_actor_inputs(net, batch=1, seed=101, n_enemy=6, n_back=6)
    with torch.no_grad():
        feat, _, _, _ = net.forward_step(x, torch.zeros(1, net.d), torch.zeros(1, net.d_slow))
        # Enumerate ALL 462 unique valid actions in the V14 space!
        actions = []
        # intent=0: 9 dirs x 12 chords x 4 holds = 432
        for d in range(M.N_DIR):
            for c in range(M.N_CHORD):
                for h in range(M.N_HOLD):
                    actions.append((0, d, c, 0, 0, h))
        # intent=5: 9 dirs x 2 use_d = 18
        for d in range(M.N_DIR):
            for u in range(M.N_USE_D):
                actions.append((5, d, 0, u, 0, 0))
        # skills {1,2,3,4,8}: 5 x 2 = 10
        for it in M.SKILL_INTENTS:
            for s in range(M.N_SKILL_BC):
                actions.append((it, 0, 0, 0, s, 0))
        # dashes {6,7}: 2
        for it in M.DASH_INTENTS:
            actions.append((it, 0, 0, 0, 0, 0))

        assert len(actions) == 462
        act_t = torch.tensor(actions, dtype=torch.long)
        f_rep = feat.expand(len(actions), -1)
        heads = net.ar_heads(f_rep, act_t[:, 0], act_t[:, 1], act_t[:, 2])
        lp = P.log_prob_v14(heads, act_t)
        total_prob = float(lp.exp().sum().item())
        assert abs(total_prob - 1.0) < 1e-5, f"Total probability over V14 action space = {total_prob} != 1.0"

        # policy_stats_v14: self-KL == 0, shifted KL >= 0, inactive heads masked to 0
        kl_self, ent_self = P.policy_stats_v14(heads, heads, intent=act_t[:, 0], hold=act_t[:, 5])
        assert kl_self.shape == (462, 6) and ent_self.shape == (462, 6)
        assert float(kl_self.abs().max().item()) < 1e-6
        assert float(ent_self[:, 0].min().item()) > 0.0

        prior = M.V14Heads(*[t + 0.3 * torch.randn_like(t) for t in heads])
        kl_diff, _ = P.policy_stats_v14(heads, prior, intent=act_t[:, 0], hold=act_t[:, 5])
        assert float(kl_diff.min().item()) >= -1e-6
        # On dash intents (6, 7), dir/chord/use_d/skill_bc/hold KL must all be exact 0.0
        dash_rows = (act_t[:, 0] == 6) | (act_t[:, 0] == 7)
        assert float(kl_diff[dash_rows, 1:].abs().max().item()) == 0.0

        # reverse_kl_v14: STRICT ZERO on unready card frames even with huge logit gap!
        B = 8
        p_heads = M.V14Heads(
            intent=torch.zeros(B, M.N_INTENT),
            dir=torch.zeros(B, M.N_DIR),
            chord=torch.zeros(B, M.N_CHORD),
            use_d=torch.zeros(B, M.N_USE_D),
            skill_bc=torch.zeros(B, M.N_SKILL_BC),
            hold=torch.zeros(B, M.N_HOLD),
        )
        q_heads = M.V14Heads(
            intent=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 2.0, 2.0, 0.0]]).expand(B, -1),
            dir=torch.zeros(B, M.N_DIR),
            chord=torch.tensor([[0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).expand(B, -1),
            use_d=torch.tensor([[0.0, 4.0]]).expand(B, -1),
            skill_bc=torch.tensor([[0.0, 3.0]]).expand(B, -1),
            hold=torch.zeros(B, M.N_HOLD),
        )
        intents = torch.tensor([0, 0, 5, 5, 1, 6, 0, 5], dtype=torch.long)
        card_ready = torch.tensor([False, True, False, True, False, False, False, True])
        blockstun_be = torch.tensor([True, False, False, False, False, False, False, False])
        rkl = P.reverse_kl_v14(
            p_heads,
            q_heads,
            intents,
            contexts=dict(card_ready=card_ready, guard_cancel_card=card_ready, blockstun_be=blockstun_be),
        )
        assert float(rkl["use_card"][~card_ready].abs().max().item()) == 0.0
        assert float(rkl["guard_cancel_card"][~card_ready].abs().max().item()) == 0.0
        assert float(rkl["use_card"][card_ready].min().item()) > 1.0
        assert float(rkl["blockstun_d"][0].item()) > 0.5
        assert float(rkl["blockstun_d"][1:].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------------------------------------------
# 8. Strict Physical Separation: pack_actor / pack_critic & CTDE leak rejection
# ---------------------------------------------------------------------------------------------------------------

def test_physical_separation_actor_vs_critic_layouts():
    adapter = P.PPOAdapterV14(aux=False)
    actor_names = {n for n, _, _ in P.ACTOR_FLAT_LAYOUT}
    critic_names = {n for n, _, _ in P.CRITIC_FLAT_LAYOUT}
    assert "priv" not in actor_names and "c_priv" not in actor_names
    assert "priv" in critic_names

    xa = _rand_actor_inputs(adapter.actor, batch=3, seed=55, slow_evt=True)
    fa = P.pack_actor(xa)
    assert fa.shape == (3, P.ACTOR_FLAT_DIM)
    xa_rt = P.unpack_actor(torch.from_numpy(fa))
    for k in xa:
        assert torch.allclose(xa_rt[k].float(), xa[k].float(), atol=1e-6)

    # Attempting to pass CTDE priv / c_priv into pack_actor or PolicyV14 MUST fail fast!
    bad = dict(xa, priv=torch.zeros(3, adapter.critic.cfg["groups"]["priv"]))
    bad_c = dict(xa, c_priv=torch.zeros(3, adapter.critic.cfg["groups"]["priv"]))
    with pytest.raises(ValueError, match="priv"):
        P.pack_actor(bad)
    with pytest.raises(ValueError, match="priv"):
        P.pack_actor(bad_c)
    with pytest.raises(ValueError, match="priv"):
        adapter.actor.stems(bad)
    with pytest.raises(ValueError, match="priv"):
        adapter.actor.stems(bad_c)

    xc = _rand_critic_inputs(adapter.critic, batch=3, seed=56)
    fc = P.pack_critic(xc)
    assert fc.shape == (3, P.CRITIC_FLAT_DIM)
    # Also accept assemble_critic_v14's `'c_priv'` alias cleanly
    xc_alias = {("c_priv" if k == "priv" else k): v for k, v in xc.items()}
    fc_alias = P.pack_critic(xc_alias)
    assert np.array_equal(fc, fc_alias)
    xc_rt = P.unpack_critic(torch.from_numpy(fc))
    for k in xc:
        assert torch.allclose(xc_rt[k].float(), xc[k].float(), atol=1e-6)


def test_dynamic_contract_wiring_with_assemble_tables_and_action():
    """Verify live dynamic wiring to assemble_v14, tables_v14, and v14_action with zero shape drift."""
    from soku_ai import assemble_v14 as A14, tables_v14 as T14, v14_action as ACT

    net = M.PolicyV14(aux=True)
    critic = P.CriticV14()
    for k in ("self", "opp", "rel", "pend", "weather", "opp_profile"):
        assert net.cfg["groups"][k] == A14.GROUP_DIMS[k], f"Actor dim mismatch on {k}"
    assert net.cfg["card_slot_dim"] == A14.CARD_SLOT_DIM
    assert net.cfg["card_global_dim"] == A14.CARD_GLOBAL_DIM
    assert net.cfg["obj_dim"] == A14.OBJ_DIM
    assert net.cfg["e_enemy"] == A14.E_ENEMY
    assert net.cfg["e_back"] == A14.E_BACK
    assert net.cfg["n_act"] == T14.N_ACT
    assert net.cfg["n_card"] == T14.N_CARD
    assert net.cfg["n_obj_act"] == T14.N_OBJ_ACT

    for k in ("self", "opp", "rel", "weather", "opp_profile"):
        assert critic.cfg["groups"][k] == A14.CRITIC_GROUP_DIMS[k], f"Critic dim mismatch on {k}"
    assert critic.cfg["groups"]["priv"] == A14.CRITIC_GROUP_DIMS["priv"]
    assert critic.cfg["card_slot_dim"] == A14.CARD_SLOT_DIM
    assert critic.cfg["obj_dim"] == A14.OBJ_DIM

    assert M.N_INTENT == ACT.N_INTENT
    assert M.CHORDS_V14 == ACT.CHORDS_V14
    assert M.USE_D_BITS == ACT.USE_D_BITS
    assert M.SKILL_BC_BITS == ACT.SKILL_BC_BITS


# ---------------------------------------------------------------------------------------------------------------
# 9. Chunk=128 Dual-Memory Unroll Parity (round_done resets h_fast ONLY; match_done resets both)
# ---------------------------------------------------------------------------------------------------------------

def test_chunk128_actor_and_critic_unroll_parity():
    torch.manual_seed(123)
    adapter = P.PPOAdapterV14(aux=False).eval()
    with torch.no_grad():
        adapter.actor.slow_film_q.lin.weight.normal_(std=0.05)
        adapter.actor.slow_film_fuse.lin.weight.normal_(std=0.05)

    B, T = 2, 128
    xa_flat_list = []
    xc_flat_list = []
    round_done = torch.zeros(B, T, dtype=torch.bool)
    match_done = torch.zeros(B, T, dtype=torch.bool)
    round_done[0, 35] = True    # round boundary only -> h_fast resets, h_slow PERSISTS!
    match_done[1, 80] = True    # match boundary -> BOTH h_fast and h_slow reset!

    for t in range(T):
        ev = (t % 17 == 0)
        xa = _rand_actor_inputs(adapter.actor, batch=B, seed=500 + t, n_enemy=4, n_back=4, slow_evt=ev)
        xa_flat_list.append(torch.from_numpy(P.pack_actor(xa)))
        xc = _rand_critic_inputs(adapter.critic, batch=B, seed=900 + t, n_enemy=4, n_back=4)
        xc_flat_list.append(torch.from_numpy(P.pack_critic(xc)))

    xa_seq = torch.stack(xa_flat_list, dim=1)  # [B, T, D_A]
    xc_seq = torch.stack(xc_flat_list, dim=1)  # [B, T, D_C]
    hf0 = torch.randn(B, adapter.actor.d)
    hs0 = torch.randn(B, adapter.actor.d_slow)
    hc0 = torch.randn(B, adapter.critic.d_c)

    with torch.no_grad():
        feat_seq, hf_T, hs_T, trunk_seq, st = adapter.forward_actor_chunk(
            xa_seq, h_fast0=hf0, h_slow0=hs0, round_done=round_done, match_done=match_done, batch_first=True
        )

        # Reference step-by-step roll
        hf = hf0.clone()
        hs = hs0.clone()
        feats_ref = []
        hs_after_round = None
        hs_before_round = None
        for t in range(T):
            if t > 0:
                if round_done[0, t - 1]:
                    hs_before_round = hs[0].clone()
                f_rst = round_done[:, t - 1] | match_done[:, t - 1]
                m_rst = match_done[:, t - 1]
                hf = hf * (~f_rst).float()[:, None]
                hs = hs * (~m_rst).float()[:, None]
                if round_done[0, t - 1]:
                    hs_after_round = hs[0].clone()
            xt = adapter.unpack_actor(xa_seq[:, t])
            ft, hf, hs, _ = adapter.actor.forward_step(xt, hf, hs)
            feats_ref.append(ft)
        feats_ref = torch.stack(feats_ref, dim=1)

        assert torch.equal(hs_before_round, hs_after_round), "round_done must NOT reset h_slow!"
        assert float((feat_seq - feats_ref).abs().max().item()) < 1e-4
        assert float((hf_T - hf).abs().max().item()) < 1e-4
        assert float((hs_T - hs).abs().max().item()) < 1e-4

        # Standalone unroll_fast_slow matches exact states too
        xa_un = adapter.unpack_actor(xa_seq)
        hf_u, hf_uT, hs_u, hs_uT = adapter.unroll_fast_slow(
            trunk_seq,
            xa_un["extra"],
            st["slow_in"].transpose(0, 1),
            xa_un["slow_evt"],
            hf0,
            hs0,
            round_done=round_done,
            match_done=match_done,
            batch_first=True,
        )
        assert float((hf_uT - hf_T).abs().max().item()) < 1e-5
        assert float((hs_uT - hs_T).abs().max().item()) < 1e-5

        # Critic chunk=128 parity vs step-by-step
        vd_seq, vn_seq, hc_seq, hc_T = adapter.forward_critic_chunk(
            xc_seq, h_c0=hc0, match_done=match_done, round_done=round_done, batch_first=True
        )
        hc = hc0.clone()
        vd_ref = []
        for t in range(T):
            if t > 0:
                hc = hc * (~match_done[:, t - 1]).float()[:, None]
            xct = adapter.unpack_critic(xc_seq[:, t])
            if t > 0:
                xct["round_boundary"] = torch.maximum(xct["round_boundary"], round_done[:, t - 1:t].float())
            vdt, _, hc = adapter.critic.step(xct, h_c=hc)
            vd_ref.append(vdt)
        vd_ref = torch.stack(vd_ref, dim=1)
        assert float((vd_seq - vd_ref).abs().max().item()) < 1e-4
        assert float((hc_T - hc).abs().max().item()) < 1e-4


# ---------------------------------------------------------------------------------------------------------------
# 10. PopArt Exact Output Invariance & Huber / Clipped VF Loss Gradients
# ---------------------------------------------------------------------------------------------------------------

def test_popart_invariance_and_huber_clipped_vf_loss():
    torch.manual_seed(2026)
    critic = P.CriticV14()
    popart = critic.popart
    h = torch.randn(32, critic.d_c)

    # Repeated huge distribution shifts must preserve denormalized predictions immediately after update_stats
    for scale, shift in (
        (torch.tensor([10.0, 50.0]), torch.tensor([-5.0, 20.0])),
        (torch.tensor([500.0, 0.05]), torch.tensor([120.0, -0.3])),
        (torch.tensor([0.2, 1200.0]), torch.tensor([0.0, -300.0])),
    ):
        with torch.no_grad():
            v_before, _ = popart(h)
        targets = torch.randn(256, 2) * scale + shift
        mask = torch.rand(256) > 0.2
        popart.update_stats(targets, mask=mask)
        with torch.no_grad():
            v_after, _ = popart(h)
        assert float((v_before - v_after).abs().max().item()) < 1e-4

    # Huber / clipped VF loss produces clean finite gradients and respects alive mask
    xc = _rand_critic_inputs(critic, batch=8, seed=66, n_enemy=6, n_back=6)
    v_denorm, v_norm, _ = critic.step(xc)
    v_old_norm = v_norm.detach() - 0.5  # trigger clipping branch
    returns = torch.randn(8, 2) * 100.0
    alive = torch.tensor([True, True, True, True, False, False, False, False])

    loss_unclip, _, _ = P.popart_vf_loss(v_norm, returns, popart, v_old_norm=None, mask=alive, clip_eps=0.0)
    loss_clip, l_tac, l_mat = P.popart_vf_loss(v_norm, returns, popart, v_old_norm=v_old_norm, mask=alive, clip_eps=0.2)
    assert float(loss_clip.item()) >= float(loss_unclip.item()) - 1e-6
    assert torch.isfinite(l_tac) and torch.isfinite(l_mat)

    critic.zero_grad()
    loss_clip.backward()
    grad_norm = sum(float(p.grad.abs().sum().item()) for p in critic.parameters() if p.grad is not None)
    assert grad_norm > 0.0 and math.isfinite(grad_norm)


# ---------------------------------------------------------------------------------------------------------------
# 11. Checkpoint Save / Load (arch="config_c")
# ---------------------------------------------------------------------------------------------------------------

def test_v14_checkpoint_save_and_load(tmp_path):
    torch.manual_seed(314)
    adapter = P.PPOAdapterV14(aux=True).eval()
    adapter.critic.popart.update_stats(torch.randn(64, 2) * 25.0 + 7.0)

    ckpt_path = tmp_path / "v14_config_c.pt"
    saved = P.save_v14_checkpoint(ckpt_path, adapter, config=dict(character=5, input_delay=2))
    assert saved["arch"] == "config_c"
    assert saved["config"]["feature_version"] == 14

    loaded_adapter, ck = P.load_v14_checkpoint(ckpt_path, as_adapter=True)
    loaded_adapter.eval()
    assert ck["arch"] == "config_c"

    xa = _rand_actor_inputs(adapter.actor, batch=2, seed=88, slow_evt=True)
    xc = _rand_critic_inputs(adapter.critic, batch=2, seed=89)
    with torch.no_grad():
        f0, hf0, hs0, _ = adapter.actor.forward_step(xa, torch.zeros(2, adapter.actor.d), torch.zeros(2, adapter.actor.d_slow))
        f1, hf1, hs1, _ = loaded_adapter.actor.forward_step(
            xa, torch.zeros(2, adapter.actor.d), torch.zeros(2, adapter.actor.d_slow)
        )
        assert float((f0 - f1).abs().max().item()) == 0.0
        assert float((hf0 - hf1).abs().max().item()) == 0.0
        assert float((hs0 - hs1).abs().max().item()) == 0.0

        v0, _, _ = adapter.critic.step(xc)
        v1, _, _ = loaded_adapter.critic.step(xc)
        assert float((v0 - v1).abs().max().item()) == 0.0
        assert torch.equal(adapter.critic.popart.mu, loaded_adapter.critic.popart.mu)
        assert torch.equal(adapter.critic.popart.sigma, loaded_adapter.critic.popart.sigma)

    # Loading an aux=True checkpoint into aux=False inference PolicyV14 works seamlessly
    actor_live, _ = P.load_v14_checkpoint(ckpt_path, aux=False)
    assert actor_live.aux is None and actor_live.h_bullet is None and actor_live.aux_card_legality is None


def test_p1_6_per_char_bias_buffers_policy_livestep_and_checkpoint(tmp_path):
    """P1-6: Persistent zero-init per-char bias buffers apply cleanly in PolicyV14, LiveStepV14, and PPOAdapterV14."""
    torch.manual_seed(106)
    net = M.PolicyV14(d=64, ff=128, d_fuse=64, d_slow=32, d_skip=32, aux=False).eval()

    # Zero-initialized persistent buffers of exact shape [21, C]
    assert net.char_bias_intent.shape == (21, M.N_INTENT)
    assert net.char_bias_dir.shape == (21, M.N_DIR)
    assert net.char_bias_chord.shape == (21, M.N_CHORD)
    assert float(net.char_bias_intent.abs().max()) == 0.0
    assert float(net.char_bias_dir.abs().max()) == 0.0
    assert float(net.char_bias_chord.abs().max()) == 0.0

    # Set distinct strong biases for char 5 (row 6) vs char 18 (row 19); pad row 0 stays exact 0
    with torch.no_grad():
        net.char_bias_intent[6, M.USE_CARD_INTENT] = 12.0
        net.char_bias_intent[19, M.DIRECT_INTENT] = 12.0
        net.char_bias_dir[6, 3] = 9.0
        net.char_bias_dir[19, 7] = 9.0
        net.char_bias_chord[19, 5] = 10.0

    x = _rand_actor_inputs(net, batch=1, seed=107, n_enemy=4, n_back=4)
    h_f = torch.zeros(1, net.d)
    h_s = torch.zeros(1, net.d_slow)
    with torch.no_grad():
        feat, _, _, _ = net.forward_step(x, h_f, h_s)
        # Pad index 0 -> exact 0 bias (identical to char_idx=None)
        pad_id = torch.tensor([0], dtype=torch.long)
        assert torch.allclose(net.intent_logits(feat, char_idx=pad_id), net.intent_logits(feat), atol=1e-7)
        assert torch.allclose(net.dir_logits(feat, char_idx=pad_id), net.dir_logits(feat), atol=1e-7)
        assert torch.allclose(net.chord_logits(feat, torch.tensor([0]), char_idx=pad_id),
                              net.chord_logits(feat, torch.tensor([0])), atol=1e-7)

        # Row 6 (char 5) vs Row 19 (char 18) shift logits by exact buffer values
        c5_id = torch.tensor([6], dtype=torch.long)
        c18_id = torch.tensor([19], dtype=torch.long)
        assert torch.allclose(
            net.intent_logits(feat, char_idx=c5_id) - net.intent_logits(feat),
            net.char_bias_intent[6:7],
            atol=1e-6,
        )
        assert torch.allclose(
            net.dir_logits(feat, char_idx=c18_id) - net.dir_logits(feat),
            net.char_bias_dir[19:20],
            atol=1e-6,
        )
        assert torch.allclose(
            net.chord_logits(feat, torch.tensor([7]), char_idx=c18_id) - net.chord_logits(feat, torch.tensor([7])),
            net.char_bias_chord[19:20],
            atol=1e-6,
        )

    # Traced LiveStepV14 AND PPOAdapterV14.step_actor must both apply per-char biases identically!
    tr = M.make_live_step_v14(net, greedy=True)
    adapter = P.PPOAdapterV14(actor=net).eval()
    u = torch.full((1, M.U_DIM_V14), 0.5)
    temp = torch.tensor(1.0)
    for row_id, exp_intent, exp_dir, exp_chord in ((6, M.USE_CARD_INTENT, 3, 0), (19, M.DIRECT_INTENT, 7, 5)):
        xi = {k: v.clone() for k, v in x.items()}
        xi["ids"][:, 2] = row_id
        # Test the calibrated preference in a payable hand, not a forbidden action.
        xi["card_slots"][:, 0, -14] = xi["card_slots"][:, 0, -12] = 1
        xi["card_global"][:, 1] = .2
        vals = [xi[k] for k in M.LIVE_KEYS_V14]
        with torch.no_grad():
            act_live, _, _ = tr(*vals, h_f, h_s, temp, u)
            (ego_ppo, _, _), _, _, _ = adapter.step_actor(
                torch.from_numpy(P.pack_actor(xi)), h_fast=h_f, h_slow=h_s, greedy=True, rng_u=u
            )
            feat_e, _, _, _ = net.forward_step(xi, h_f, h_s)
            act_eager = M.gumbel_sample_v14(net, feat_e, u, temp, greedy=True, char_idx=xi["ids"][:, 2],
                                           allow_use_card=M.allow_use_card(xi))
        live_t = tuple(int(t[0].item()) for t in act_live)
        eager_t = tuple(int(t[0].item()) for t in act_eager)
        assert live_t == ego_ppo == eager_t
        assert live_t[0] == exp_intent and live_t[1] == exp_dir and live_t[2] == exp_chord

    # Checkpoint save/load persists per-char buffers (and legacy dict without char_bias_* loads cleanly)
    ck_path = tmp_path / "p1_6_char_bias.pt"
    P.save_v14_checkpoint(ck_path, net)
    loaded, ck = P.load_v14_checkpoint(ck_path, aux=False)
    assert torch.equal(loaded.char_bias_intent, net.char_bias_intent)
    assert torch.equal(loaded.char_bias_dir, net.char_bias_dir)
    assert torch.equal(loaded.char_bias_chord, net.char_bias_chord)

    legacy_ck = dict(ck, model={k: v for k, v in ck["model"].items() if not k.startswith("char_bias_")})
    loaded_leg, _ = P.load_v14_checkpoint(legacy_ck, aux=False, strict=True)
    assert float(loaded_leg.char_bias_intent.abs().max()) == 0.0


# ---------------------------------------------------------------------------------------------------------------
# 12. Single-Thread CPU Latency Benchmark (500 frames, 24 enemy + 32 bg objects)
# ---------------------------------------------------------------------------------------------------------------

def test_single_thread_cpu_livestep_latency_500_frames():
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        net = M.PolicyV14(aux=True).eval()
        ex = _rand_actor_inputs(net, batch=1, seed=777, n_enemy=24, n_back=32, slow_evt=False)
        tr = M.make_live_step_v14(net, ex)
        vals = [ex[k] for k in M.LIVE_KEYS_V14]
        h_f = torch.zeros(1, net.d)
        h_s = torch.zeros(1, net.d_slow)
        temp = torch.tensor(1.0)
        u = torch.full((1, M.U_DIM_V14), 0.5)

        with torch.inference_mode():
            for _ in range(40):
                _, h_f, h_s = tr(*vals, h_f, h_s, temp, u)
            times_ms = []
            for _ in range(500):
                t0 = time.perf_counter()
                _, h_f, h_s = tr(*vals, h_f, h_s, temp, u)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        p50 = float(np.median(times_ms))
        p95 = float(np.percentile(times_ms, 95))

        # Also measure V13 baseline in the same thread/host conditions to decouple CI CPU contention
        from soku_ai import model_v13 as M13, ppo_v13 as P13
        net13 = M13.PolicyV13(aux=True).eval()
        ex13 = P13.unpack(torch.zeros(1, P13.FLAT_DIM))
        ex13["extra"] = torch.zeros(1, M13.EXTRA)
        ex13["obj_e_mask"][:] = True
        ex13["obj_b_mask"][:] = True
        tr13 = M13.make_live_step(net13, ex13)
        vals13 = [ex13[k] for k in M13.LIVE_KEYS]
        h13, u13, t13 = torch.zeros(1, net13.cfg["d"]), torch.full((1, 30), 0.5), torch.tensor(1.0)
        with torch.inference_mode():
            for _ in range(30):
                h13, *_ = tr13(h13, u13, t13, *vals13)
            ts13 = []
            for _ in range(150):
                t0 = time.perf_counter()
                h13, *_ = tr13(h13, u13, t13, *vals13)
                ts13.append((time.perf_counter() - t0) * 1000.0)
        p50_v13 = float(np.median(ts13))
        ratio = p50 / max(p50_v13, 1e-6)
        print(
            f"\n[V14 Config C LiveStepV14 1-thread CPU, 24e+32b, 500f] "
            f"p50={p50:.3f} ms, p95={p95:.3f} ms (V13 p50={p50_v13:.3f} ms, ratio={ratio:.3f}x)"
        )
        # On an idle desktop CPU p50 is ~1.8-1.95ms; under heavy multi-process host load compare relative to V13 too.
        assert p50 < max(2.6, 1.15 * p50_v13), (
            f"1-thread CPU traced LiveStepV14 p50={p50:.3f} ms too slow vs V13 p50={p50_v13:.3f} ms!"
        )
    finally:
        torch.set_num_threads(prev_threads)
