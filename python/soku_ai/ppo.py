"""CPU recurrent KL-PPO. Rows are worker-major; chunks never cross a worker frontier.

Phase 9 (v8) upgrades:
- Fast exact ragged Encoder + fused C++ nn.GRU unroll (splitting only rare <2% mid-chunk done rows).
- Learner-hoisted batched critic V(s_t) + exact post-step bootstrap V(h_T, s_T) (P1 #10)
  + persistent per-worker anchor GRU state anchor_h[W, d] with v8 EGO-conditioned hold logits.
- P0 #3 dead-frame masking on vf loss & explained_variance (`alive` mask).
- v8 ungated enc-skip policy features, EGO-conditioned hold head, exact v8_mode log_prob/KL masking,
  defensive-only `kl_threat_scale` (never applied to opp_is_crushed), and P1 #7 `infer_elo`.
"""
import torch
from torch.nn import functional as F
from .model import INFER_ELO_DEFAULT, SokuActorCritic, human_policy_logits
from .fast_gru import cpu_autocast
from .opp_pred import opp_pred_terms
from .policy import log_prob, policy_stats


def gae(reward, value, done, bootstrap, gamma=.995, lam=.95):
    """[workers,time]; done[t] cuts both bootstrap and the advantage trace."""
    future = bootstrap
    trace = torch.zeros_like(future)
    adv = torch.empty_like(value)
    for t in reversed(range(value.shape[1])):
        alive = (~done[:, t]).to(value.dtype)
        trace = reward[:, t] - value[:, t] + gamma * alive * (future + lam * trace)
        adv[:, t], future = trace, value[:, t]
    return adv, adv + value


def join_features(parts):
    # Worker-side features already collated once. Include the always-visible null object.
    if len(parts[0]) < 6:             # v13: one flat column per frame
        return [torch.cat([torch.as_tensor(p[0]) for p in parts])]
    max_obj = max(p[4].shape[1] for p in parts)
    columns = []
    for j, col in enumerate(zip(*parts)):
        ts = [torch.as_tensor(a) for a in col]
        if j == 4:
            ts = [F.pad(t, (0, 0, 0, max_obj - t.shape[1])) for t in ts]
        elif j == 5:
            ts = [F.pad(t, (0, max_obj + 1 - t.shape[1]), value=True) for t in ts]
        columns.append(torch.cat(ts))
    return columns


def _slice_cols(cols, idx):
    x = [c[idx] for c in cols]
    if len(x) < 6:                    # v13: one flat feature column (ppo_v13.FLAT_LAYOUT), nothing ragged
        return x
    length = max(0, int((~x[5]).sum(1).max()) - 1)
    x[4] = x[4][:, :length]
    x[5] = x[5][:, :length + 1]
    return x


def reset_hidden(h, done):
    return h * (~done).to(h.dtype).unsqueeze(-1)


@torch.no_grad()
def compute_hoisted_critic_and_anchor(
    net,
    anchor,
    aw,
    rolls,
    *,
    anchor_h=None,
    infer_elo=None,
    anchor_elo=None,
    batch_size=1024,
):
    """Batched learner-side computation of critic values, exact V(h_T, s_T) bootstrap,
    and persistent-hidden BC anchor prior logits (replacing per-tick bs=1 worker evals).

    Populates `roll["value"]`, `roll["bootstrap"]`, and `roll["prior"]` in-place on `rolls`,
    and returns the updated persistent `anchor_h` tensor `[W, d_anchor]`.
    """
    if (anchor.feature_version >= 12) != (net.feature_version >= 12):
        raise ValueError("a v12 learner needs a v12 KL anchor (and a v12 anchor a v12 learner): the intent sets differ")
    W = len(rolls)
    T = len(rolls[0]["reward"])
    d_anchor = anchor.gru.hidden_size
    # Runs on whatever device the networks live on (CPU, or a GPU learner); results come back on CPU.
    dev = next(net.parameters()).device
    adev = next(anchor.parameters()).device
    if anchor_h is None:
        anchor_h = torch.zeros((W, d_anchor), dtype=torch.float32)
    else:
        anchor_h = anchor_h.detach().clone().cpu()

    # Reset persistent anchor_h for any worker that started a fresh match on tick 0
    for w_idx, r in enumerate(rolls):
        if r.get("reset_anchor_start", False):
            anchor_h[w_idx].zero_()

    if infer_elo is None:
        infer_elo = INFER_ELO_DEFAULT if net.feature_version >= 8 else 2200.0
    if anchor_elo is None:
        anchor_elo = INFER_ELO_DEFAULT if anchor.feature_version >= 8 else 2200.0

    # 1. Batched Critic V(s_t) using worker's exact post-GRU hidden h_t (`hidden_next`)
    critic_cols = join_features([r["critic"] for r in rolls])
    h_after = torch.stack([torch.as_tensor(r["hidden_next"], dtype=torch.float32) for r in rolls])  # [W, T, d]
    N_tot = W * T
    vals_flat = torch.empty(N_tot, dtype=torch.float32)
    h_after_flat = h_after.reshape(N_tot, -1)
    for s0 in range(0, N_tot, batch_size):
        s1 = min(N_tot, s0 + batch_size)
        ix = slice(s0, s1)
        x_c = [c.to(dev) for c in _slice_cols(critic_cols, ix)]
        c_enc = net.encode_critic(x_c)
        vals_flat[s0:s1] = net.critic_value(h_after_flat[s0:s1].to(dev), c_enc).flatten().cpu()
    vals = vals_flat.reshape(W, T)

    # 1b. Exact terminal bootstrap V(h_T, critic(s_T)) for non-terminal workers (P1 #10)
    boot_workers = []
    boot_critics = []
    boot_hs = []
    for w_idx, r in enumerate(rolls):
        if not r["done"][-1] and r.get("bootstrap_critic") is not None and r.get("bootstrap_h_T") is not None:
            boot_workers.append(w_idx)
            boot_critics.append(r["bootstrap_critic"])
            boot_hs.append(torch.as_tensor(r["bootstrap_h_T"], dtype=torch.float32).reshape(1, -1))
    bootstraps = [0.0] * W
    if boot_workers:
        bc_cols = [c.to(dev) for c in join_features(boot_critics)]
        bc_enc = net.encode_critic(bc_cols)
        bh = torch.cat(boot_hs, dim=0).to(dev)
        b_vals = net.critic_value(bh, bc_enc).flatten().tolist()
        for w_idx, bv in zip(boot_workers, b_vals):
            bootstraps[w_idx] = float(bv)

    # 2. Batched Persistent-Hidden Anchor Prior (handles both same-fv and cross-fv anchors); workers that computed it
    #    themselves (train_ppo --worker-anchor: batched over their own rollout on the actor cores) send "prior"
    if all(r.get("prior_worker") is not None for r in rolls):
        prior_all = torch.stack([torch.as_tensor(r["prior_worker"]) for r in rolls])
        next_anchor_h = anchor_h
    else:
        prior_all, next_anchor_h = anchor_prior(anchor, aw, rolls, anchor_h, anchor_elo, net.has_hold, batch_size)

    for w_idx, r in enumerate(rolls):
        r["value"] = vals[w_idx].tolist()
        r["bootstrap"] = bootstraps[w_idx]
        r["prior"] = prior_all[w_idx].numpy()

    return next_anchor_h.cpu()


@torch.no_grad()
def anchor_prior(anchor, aw, rolls, anchor_h, anchor_elo, net_has_hold, batch_size=1024):
    """The BC anchor's logits along the rollouts' sampled actions with its persistent hidden state: (prior
    [W, T, ...] CPU, next anchor_h [W, d]). Shared by the learner-side hoist and the worker-side variant."""
    W = len(rolls)
    T = len(rolls[0]["reward"])
    N_tot = W * T
    d_anchor = anchor.gru.hidden_size
    adev = next(anchor.parameters()).device
    anchor_h = torch.zeros((W, d_anchor)) if anchor_h is None else anchor_h
    use_sep = "anchor_actor" in rolls[0] and rolls[0]["anchor_actor"] is not None
    anc_cols = join_features([r["anchor_actor"] for r in rolls] if use_sep else [r["actor"] for r in rolls])
    a_enc_flat = None          # encoder width = hidden size for v8..v12; v13's encoder output is wider (+ extra)
    for s0 in range(0, N_tot, batch_size):
        s1 = min(N_tot, s0 + batch_size)
        x_a = [c.to(adev) for c in _slice_cols(anc_cols, slice(s0, s1))]
        e = anchor.encode_actor(x_a)
        if a_enc_flat is None:
            a_enc_flat = torch.empty((N_tot, e.shape[-1]), dtype=torch.float32, device=adev)
        a_enc_flat[s0:s1] = e
    a_enc = a_enc_flat.reshape(W, T, -1)

    done_t = torch.stack([torch.as_tensor(r["done"], dtype=torch.bool) for r in rolls]).to(adev)  # [W, T]
    aggr_t = torch.stack([
        torch.as_tensor(r.get("aggression", 1.0), dtype=torch.float32).reshape(-1).expand(T)
        for r in rolls
    ]).to(adev)  # [W, T]
    pa_t = (
        torch.stack([torch.as_tensor(r["prev_action"], dtype=torch.float32) for r in rolls]).to(adev)
        if anchor.uses_prev_action and "prev_action" in rolls[0] else None
    )
    elo_t = torch.full((W, T), float(anchor_elo), dtype=torch.float32, device=adev)
    style_t = torch.zeros((W, T), dtype=torch.long, device=adev)

    x_seq = anchor.gru_input(a_enc, elo_t, style_t, aggr_t, pa_t)
    ah_seq, ah_last = anchor.unroll_gru(x_seq, h0=anchor_h.to(adev), done=done_t)
    next_anchor_h = ah_last * (~done_t[:, -1]).to(ah_last.dtype).unsqueeze(-1)

    ah_flat = ah_seq.reshape(N_tot, d_anchor)
    pa_flat = pa_t.reshape(N_tot, -1) if pa_t is not None else None
    feat = anchor.policy_features(a_enc_flat, ah_flat)
    actions_flat = torch.stack([torch.as_tensor(r["action"], dtype=torch.long) for r in rolls]).reshape(N_tot, -1).to(adev)

    if anchor.feature_version >= 12:
        # Autoregressive anchor: its conditionals along the learner's sampled action prefix.
        ref_heads = anchor.ar_heads(feat, actions_flat[:, 2], actions_flat[:, 0], actions_flat[:, 1])
    elif anchor.feature_version >= 8:
        raw_heads = anchor.actor_heads(feat, pa_flat)
        ref_hold = anchor.hold_logits(feat, actions_flat[:, 0], actions_flat[:, 1])
        ref_heads = (*raw_heads, ref_hold)
    else:
        ref_heads = anchor.actor_heads(feat, pa_flat)

    ref_h = human_policy_logits(ref_heads, aw)
    if net_has_hold and len(ref_h) == 3:
        ref_h = (*ref_h, torch.zeros((N_tot, 4), dtype=ref_h[0].dtype, device=adev))
    elif not net_has_hold and len(ref_h) == 4:
        ref_h = ref_h[:3]
    prior_all = torch.cat(ref_h, dim=1).reshape(W, T, -1).cpu()

    return prior_all, next_anchor_h.cpu()


def _as_fp32(x):
    """Cast a tensor or a (named) tuple / list of tensors to float32 (bf16 autocast outputs before the loss math)."""
    if isinstance(x, torch.Tensor):
        return x.float()
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*(_as_fp32(t) for t in x))
    if isinstance(x, (tuple, list)):
        return type(x)(_as_fp32(t) for t in x)
    return x


def _rare_action_terms_split(heads, prior, intent, *, card_bits_scale=1.0, skill_scale=0.0, up_scale=0.0,
                             card_ready=None):
    """Per-head rare-action reverse-KL terms: (extra_dir, extra_btn, extra_intent, rates).

    Decouples each rare-action protection term into its own head slot:
      - up_scale        -> direction slot (0)
      - card_bits_scale -> button slot    (1), optionally gated by `card_ready`
      - skill_scale     -> intent slot    (2)
    Never coupled to defensive kl_threat_scale or cross-multiplied by another head's scale.
    """
    from .policy import (
        CARD_BITS,
        UP_DIRS,
        _bern_rkl,
        _bin_kl_logspace,
        _intent_tables,
        _keep,
        _marginal_logs,
    )
    d, b, i, _ = heads
    pd, pb, pi, _ = prior
    valid, _, skills = _intent_tables(i.shape[-1])
    idx = torch.tensor(valid, device=i.device, dtype=torch.long)
    sk = [valid.index(s) for s in skills if s in valid]
    m0 = intent == 0
    m_card = m0 & card_ready if card_ready is not None else m0
    z = torch.zeros(d.shape[0], dtype=torch.float32, device=d.device)

    kl_card = _bern_rkl(b[..., list(CARD_BITS)].float(), pb[..., list(CARD_BITS)].float())
    extra_btn = (card_bits_scale - 1.0) * _keep(m_card, kl_card) if card_bits_scale != 1.0 else z

    ls, lns = _marginal_logs(i.index_select(-1, idx).float(), sk)
    qs, qns = _marginal_logs(pi.index_select(-1, idx).float(), sk)
    extra_intent = skill_scale * _bin_kl_logspace(qs, qns, ls, lns) if skill_scale else z

    lu, lnu = _marginal_logs(d.float(), UP_DIRS)
    qu, qnu = _marginal_logs(pd.float(), UP_DIRS)
    extra_dir = up_scale * _keep(m0, _bin_kl_logspace(qu, qnu, lu, lnu)) if up_scale else z

    with torch.no_grad():
        n0 = m0.float().sum().clamp_min(1.0)
        pb_pi, pb_q = torch.sigmoid(b.float()), torch.sigmoid(pb.float())
        rates = dict(
            bit4_pi=float((pb_pi[..., 4] * m0).sum() / n0), bit4_anchor=float((pb_q[..., 4] * m0).sum() / n0),
            bit5_pi=float((pb_pi[..., 5] * m0).sum() / n0), bit5_anchor=float((pb_q[..., 5] * m0).sum() / n0),
            skill_pi=float(ls.exp().mean()), skill_anchor=float(qs.exp().mean()),
            up_pi=float((lu.exp() * m0).sum() / n0), up_anchor=float((qu.exp() * m0).sum() / n0),
            n=int(d.shape[0]), n_direct=int(m0.sum()),
        )
    return extra_dir, extra_btn, extra_intent, rates


def _policy_terms(heads, ref, actions, old, advantage, active, clip, *, v8_mode=False, threat=None, kl_threat_scale=1.0,
                  rare=None, reverse_kl=0.0, rev_out=None, reverse_kl_intent=None):
    """rare: dict(card_bits_scale, skill_scale, up_scale[, card_ready]) -> per-head rare-action reverse-KL terms
    added to their respective head slots in kl_w (up -> dir[0], card_bits -> btn[1], skill -> intent[2]; never
    threat-coupled). Reported kl_m stays plain forward KL; rates are written back into the dict."""
    # Index BEFORE reductions. No surrogate, entropy or KL for forced macro/hold ticks.
    if not active.any():
        zero = heads[0].sum() * 0
        return zero, zero.expand(4), zero.expand(4), zero.expand(4), zero, zero
    policy = [t[active] for t in heads]
    prior = [t[active] for t in ref]
    act_a = actions[active]
    log_ratio = log_prob(policy, act_a, v8_mode=v8_mode) - old[active]
    ratio = log_ratio.exp()
    a = advantage[active]
    surrogate = -torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
    kl, ent = policy_stats(
        policy, prior,
        intent=act_a[..., 2] if len(heads) == 4 else None,
        v8_mode=v8_mode,
        hold=act_a[..., 3] if v8_mode and len(heads) == 4 else None,
    )
    kl_m = kl.mean(0)
    ent_m = ent.mean(0)
    if threat is not None and kl_threat_scale != 1.0:
        tw = torch.where(threat[active], kl.new_tensor(float(kl_threat_scale)), kl.new_tensor(1.0)).unsqueeze(-1)
        kl_w = (kl * tw).mean(0)
    else:
        kl_w = kl_m
    rk_int = reverse_kl if reverse_kl_intent is None else reverse_kl_intent
    if (reverse_kl or rk_int) and len(heads) == 4:
        # light Jeffreys (2026-12-12): + reverse_kl x KL(anchor || policy) on intent and buttons, in the loss only
        from .policy import reverse_kl_terms
        r_int, r_btn = reverse_kl_terms(policy, prior, act_a[..., 2])
        z = r_int.new_zeros(())
        kl_w = kl_w + torch.stack((z, reverse_kl * r_btn.mean(), rk_int * r_int.mean(), z))
        if rev_out is not None:
            rev_out.update(intent=float(r_int.detach().mean()), btn=float(r_btn.detach().mean()))
    if rare is not None and len(heads) == 4:
        cr = rare.get("card_ready")
        if cr is not None:
            cr = torch.as_tensor(cr, dtype=torch.bool, device=act_a.device)[active]
        extra_dir, extra_btn, extra_intent, rates = _rare_action_terms_split(
            policy, prior, act_a[..., 2],
            card_bits_scale=rare.get("card_bits_scale", 1.0),
            skill_scale=rare.get("skill_scale", 0.0),
            up_scale=rare.get("up_scale", 0.0),
            card_ready=cr,
        )
        kl_w = kl_w + torch.stack((extra_dir.mean(), extra_btn.mean(), extra_intent.mean(), extra_btn.new_zeros(())))
        rare["rates"] = rates
        rare["extra"] = float((extra_dir + extra_btn + extra_intent).detach().mean())
        rare["extra_by_head"] = dict(
            dir=float(extra_dir.detach().mean()),
            btn=float(extra_btn.detach().mean()),
            intent=float(extra_intent.detach().mean()),
        )
    if len(heads) == 3:
        z = kl_m.new_zeros(1)
        kl_m = torch.cat((kl_m, z))
        kl_w = torch.cat((kl_w, z))
        ent_m = torch.cat((ent_m, z))
    return (
        surrogate,
        kl_m,
        kl_w,
        ent_m,
        ((ratio - 1).abs() > clip).float().mean(),
        (log_ratio.expm1() - log_ratio).mean(),
    )


def objective(heads, ref, actions, old, advantage, active, clip, *, v8_mode=False):
    pg, kl, _, ent, _, _ = _policy_terms(heads, ref, actions, old, advantage, active, clip, v8_mode=v8_mode)
    return pg, kl.sum(), ent[:len(heads)]


def parameter_groups(net):
    critic = [*net.critic.parameters(), *net.value.parameters()]
    critic_ids = {id(p) for p in critic}
    return [p for p in net.parameters() if id(p) not in critic_ids], critic


def update(
    net,
    weights,
    opt,
    rolls,
    *,
    chunk=32,
    batch_chunks=8,
    epochs=2,
    kl_coef=.05,
    entropy_coef=.001,
    clip=.2,
    gamma=.995,
    gae_lambda=.95,
    vf_coef=10.,
    kl_btn_scale=1.,
    kl_dir_scale=1.,
    kl_threat_scale=1.,
    rare_kl=None,
    reverse_kl=0.,
    reverse_kl_intent=None,
    entropy_btn_scale=1.,
    critic_only=False,
    infer_elo=None,
    opp_pred_coef=0.,
    bf16=False,
):
    """Encode K*L states via ragged Encoder; unroll via fused C++ nn.GRU (splitting <2% done rows).

    `bf16`: run the networks' forward (and so their backward) under CPU bfloat16 autocast - the big GEMMs drop to
    bf16 (AMX tiles on Sapphire Rapids and later), the GRU unroll goes through fast_gru (one bf16 GEMM for the
    chunk's input projections, fp32 hidden state); every logit / value / prediction is cast back to fp32 before
    log-softmax, ratios, KL, entropy, value loss and advantages, and master weights / AdamW stay fp32.

    `opp_pred_coef` > 0 adds that many times the opponent-prediction cross-entropy (`net.opp_pred` on the
    policy features, labels from the rollout) to the actor-side loss; 0 leaves the update exactly as it was.
    """
    def stack(key):
        return torch.stack([torch.as_tensor(r[key]) for r in rolls])

    values = stack("value").to(torch.float32)
    n, t = values.shape
    aggression = torch.stack([
        torch.as_tensor(r.get("aggression", 1.), dtype=values.dtype).reshape(-1).expand(t)
        for r in rolls
    ]).flatten()
    if t % chunk:
        raise ValueError("rollout-steps must be divisible by chunk")
    done = stack("done").to(torch.bool)
    adv, returns = gae(
        stack("reward").to(values.dtype),
        values,
        done,
        stack("bootstrap").to(values.dtype),
        gamma=gamma,
        lam=gae_lambda,
    )

    # P0 #3: Mask dead post-KO / fade-in frames from vf loss & explained_variance when provided.
    has_alive = "alive" in rolls[0] and rolls[0]["alive"] is not None
    alive_flat = stack("alive").to(torch.bool).flatten() if has_alive else torch.ones(n * t, dtype=torch.bool)
    ev_mask = alive_flat if alive_flat.any() else torch.ones(n * t, dtype=torch.bool)
    ret_ev = returns.flatten()[ev_mask]
    val_ev = values.flatten()[ev_mask]
    ret_var = ret_ev.var(unbiased=False)
    ev = 1 - (ret_ev - val_ev).var(unbiased=False) / ret_var.clamp_min(1e-8)

    active = stack("active").to(torch.bool).flatten()
    a = adv.flatten()[active]
    if a.numel():
        adv = (adv - a.mean()) / (a.std(unbiased=False) + 1e-8)

    threat_flat = (
        stack("threat").to(torch.bool).flatten()
        if ("threat" in rolls[0] and rolls[0]["threat"] is not None) else None
    )

    actor = join_features([r["actor"] for r in rolls])
    critic = join_features([r["critic"] for r in rolls])
    old = stack("old").to(torch.float32).flatten()
    actions = stack("action").to(torch.long).flatten(0, 1)
    ref = stack("prior").to(torch.float32).flatten(0, 1)
    hidden = stack("hidden").to(torch.float32).flatten(0, 1)
    prev_action = (
        stack("prev_action").to(torch.float32).flatten(0, 1)
        if (net.uses_prev_action and "prev_action" in rolls[0]) else None
    )
    done_flat = done.flatten()
    returns_flat = returns.flatten()
    adv_flat = adv.flatten()
    use_opp = opp_pred_coef > 0
    if use_opp:
        if net.opp_pred is None or "opp_pred_label" not in rolls[0]:
            raise ValueError("opp_pred_coef needs a network with the opp_pred head and rollouts with its labels")
        opp_label = stack("opp_pred_label").to(torch.long).flatten()
        opp_cur = stack("opp_pred_cur").to(torch.long).flatten()
        opp_sums = [0.0, 0, 0, 0, 0]  # loss * n, n, hits, n_change, hits_change over all minibatches

    # GAE / explained variance above are cheap and stay on CPU; the minibatch loop runs on the net's device.
    dev = next(net.parameters()).device
    if dev.type != "cpu":
        actor = [c.to(dev) for c in actor]
        critic = [c.to(dev) for c in critic]
        alive_flat, active, aggression = alive_flat.to(dev), active.to(dev), aggression.to(dev)
        old, actions, ref, hidden = old.to(dev), actions.to(dev), ref.to(dev), hidden.to(dev)
        done_flat, returns_flat, adv_flat = done_flat.to(dev), returns_flat.to(dev), adv_flat.to(dev)
        if threat_flat is not None:
            threat_flat = threat_flat.to(dev)
        if prev_action is not None:
            prev_action = prev_action.to(dev)
        if use_opp:
            opp_label, opp_cur = opp_label.to(dev), opp_cur.to(dev)

    actor_params, critic_params = parameter_groups(net)
    stats = []
    policy_stats_sum = torch.zeros(11)
    decisions = 0
    # diagnosis of kl = inf: per intent class, frames where the anchor's probability underflows to 0 and the
    # policy's mass there; the intent the policy sampled on such frames; the anchor's smallest log-prob
    kl_inf = dict(frames=0, cls=torch.zeros(9), mass=torch.zeros(9), sampled=torch.zeros(9), q_logp_min=0.0)
    rare_sum, rare_n = {}, 0        # policy / anchor rare-action rates (rare_kl), frame-weighted over minibatches
    rev_sum = [0.0, 0.0, 0]         # reverse KL(anchor || policy) of intent / buttons
    direct_total = 0.0  # active frames on the direct (intent==0) path, for un-diluted dir/hold stats
    hold_total = 0.0    # of those, frames whose hold was a choice (v12: not under the hold lock)
    has_hold = net.has_hold
    is_v8 = (net.feature_version >= 8)
    is_v12 = (net.feature_version >= 12)
    ref_splits = (9, 6, 9, 4) if is_v12 else ((9, 6, 8, 4) if has_hold else (9, 6, 8))
    eff_elo = float(infer_elo) if infer_elo is not None else (INFER_ELO_DEFAULT if is_v8 else 2200.0)
    # Respect monkeypatched `net.policy_encoded` in legacy tests; otherwise use fused nn.GRU.
    patched_pe = ("policy_encoded" in net.__dict__) or (
        getattr(type(net), "policy_encoded", SokuActorCritic.policy_encoded) is not SokuActorCritic.policy_encoded)

    for _ in range(epochs):
        for starts in torch.randperm(n * t // chunk).split(batch_chunks):
            ix = (starts[:, None] * chunk + torch.arange(chunk)).to(dev)
            flat = ix.flatten()
            k = ix.size(0)
            mask = active[flat]
            count = int(mask.sum())
            train_policy = not critic_only and count > 0
            # Like the policy terms, the auxiliary head is only measured (never trained) while critic_only.
            train_opp = use_opp and not critic_only and bool((opp_label[flat] >= 0).any())
            if count and has_hold:
                a_m = actions[flat][mask]
                direct_total += float((a_m[:, 2] == 0).sum())
                hold_total += float(((a_m[:, 2] == 0) & (a_m[:, 3] < 4)).sum())
            elif count:
                direct_total += count
            with torch.set_grad_enabled(train_policy or train_opp), cpu_autocast(bf16):
                enc_flat = net.encode_actor(_slice_cols(actor, flat))
                enc = enc_flat.reshape(k, chunk, -1)
                h0 = hidden[ix[:, 0]]
                elo_k = torch.full((k,), eff_elo, device=dev)
                style_k = torch.zeros(k, dtype=torch.long, device=dev)
                ag_seq = aggression[ix]
                pa_seq = prev_action[ix] if prev_action is not None else None
                done_seq = done_flat[ix]

                if patched_pe:
                    h = h0
                    seq = []
                    for j in range(chunk):
                        if j:
                            h = reset_hidden(h, done_seq[:, j - 1])
                        if pa_seq is not None:
                            _, h = net.policy_encoded(enc[:, j], elo_k, style_k, h, ag_seq[:, j], pa_seq[:, j])
                        else:
                            _, h = net.policy_encoded(enc[:, j], elo_k, style_k, h, ag_seq[:, j])
                        seq.append(h)
                    h_flat = torch.stack(seq, dim=1).flatten(0, 1)
                else:
                    x_seq = net.gru_input(enc, elo_k, style_k, ag_seq, pa_seq)
                    h_seq, _ = net.unroll_gru(x_seq, h0=h0, done=done_seq)
                    h_flat = h_seq.reshape(k * chunk, -1)

                feat = net.policy_features(enc_flat, h_flat)
                pa_flat = prev_action[flat] if prev_action is not None else None
                act_flat = actions[flat]
                if is_v12:
                    # Autoregressive heads, teacher-forced on the stored action: their log-prob / KL / entropy
                    # are the per-step conditionals along the sampled path (see policy.act).
                    raw_heads = net.ar_heads(feat, act_flat[:, 2], act_flat[:, 0], act_flat[:, 1])
                elif is_v8:
                    h_log = net.hold_logits(feat, act_flat[:, 0], act_flat[:, 1])
                    raw_heads = (*net.actor_heads(feat, pa_flat), h_log)
                else:
                    raw_heads = net.actor_heads(feat, pa_flat)
                opp_logits = net.opp_pred(feat) if use_opp else None
            # Loss math in fp32 (logits cast back before log-softmax / ratios / KL / entropy).
            with torch.set_grad_enabled(train_policy or train_opp):
                if bf16:
                    raw_heads = _as_fp32(raw_heads)
                heads = human_policy_logits(raw_heads, weights)
                pg, kl, kl_w, ent, cf, ak = _policy_terms(
                    heads,
                    ref[flat].split(ref_splits, -1),
                    act_flat,
                    old[flat],
                    adv_flat[flat],
                    mask,
                    clip,
                    v8_mode=is_v8,
                    threat=threat_flat[flat] if threat_flat is not None else None,
                    kl_threat_scale=kl_threat_scale,
                    rare=(rare_mb := dict(rare_kl)) if (rare_kl and train_policy and (is_v8 or is_v12)) else None,
                    reverse_kl=reverse_kl if train_policy else 0.0, rev_out=(rev_mb := {}),
                    reverse_kl_intent=(reverse_kl_intent if train_policy else 0.0) if reverse_kl_intent is not None else None,
                )
                if rev_mb:
                    rev_sum[0] += rev_mb["intent"] * count
                    rev_sum[1] += rev_mb["btn"] * count
                    rev_sum[2] += count
                if rare_kl and train_policy and (is_v8 or is_v12) and "rates" in rare_mb:
                    r_, w_ = rare_mb["rates"], rare_mb["rates"]["n"]
                    for k_, v_ in r_.items():
                        if k_ not in ("n", "n_direct"):
                            wk = r_["n_direct"] if k_.split("_")[0] in ("bit4", "bit5", "up") else w_
                            rare_sum[k_] = rare_sum.get(k_, 0.0) + v_ * wk
                            rare_sum["w_" + k_] = rare_sum.get("w_" + k_, 0.0) + wk
                    rare_sum["extra"] = rare_sum.get("extra", 0.0) + rare_mb["extra"] * w_
                    rare_n += w_
                if use_opp:
                    # Same features as the policy heads, not detached: the task shapes the actor backbone.
                    opp_loss, *opp_counts = opp_pred_terms(_as_fp32(opp_logits), opp_label[flat], opp_cur[flat])
                    opp_sums[0] += opp_loss.item() * opp_counts[0]
                    for j, c in enumerate(opp_counts, 1):
                        opp_sums[j] += c

            if train_policy and (is_v8 or is_v12):
                with torch.no_grad():
                    from .policy import _intent_tables
                    vi = torch.tensor(_intent_tables(heads[2].shape[-1])[0], dtype=torch.long)
                    p_i = torch.softmax(heads[2].float().index_select(-1, vi), -1)
                    q_lp = torch.log_softmax(ref[flat].split(ref_splits, -1)[2].float().index_select(-1, vi), -1)
                    bad = (q_lp.exp() == 0) & (p_i > 0)
                    rows_bad = bad.any(-1) & mask
                    if rows_bad.any():
                        kl_inf["frames"] += int(rows_bad.sum())
                        kl_inf["cls"].index_add_(0, vi, bad[rows_bad].float().sum(0))
                        kl_inf["mass"].index_add_(0, vi, (p_i * bad)[rows_bad].sum(0))
                        kl_inf["sampled"].index_add_(0, act_flat[rows_bad][:, 2].clamp(0, 8),
                                                     torch.ones(int(rows_bad.sum())))
                        kl_inf["q_logp_min"] = min(kl_inf["q_logp_min"], float(q_lp[rows_bad].min()))
            # The value uses recurrent context but must never train the policy GRU.
            with cpu_autocast(bf16):
                c_enc = net.encode_critic(_slice_cols(critic, flat))
                v = net.critic_value(h_flat.detach(), c_enc).flatten()
            v = v.float()
            v_mask = alive_flat[flat]
            if v_mask.any():
                vf = .5 * (v[v_mask] - returns_flat[flat][v_mask]).square().mean()
            else:
                vf = v.sum() * 0.0
            loss = vf_coef * vf
            if train_policy:
                ent_weighted = ent[0] + entropy_btn_scale * ent[1] + ent[2] + ent[3]
                kl_weighted = kl_dir_scale * kl_w[0] + kl_btn_scale * kl_w[1] + kl_w[2] + kl_w[3]
                loss = loss + pg + kl_coef * kl_weighted - entropy_coef * ent_weighted
            if train_opp:
                loss = loss + opp_pred_coef * opp_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            an = torch.nn.utils.clip_grad_norm_(actor_params, .5, error_if_nonfinite=True)
            cn = torch.nn.utils.clip_grad_norm_(critic_params, .5, error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack((vf, an, cn, torch.hypot(an, cn))).detach())
            policy_stats_sum += count * torch.stack((pg, *kl, *ent, cf, ak)).detach().cpu()
            decisions += count

    pg, kd, kb, ki, kh, ed, eb, ei, eh, cf, ak = (policy_stats_sum / max(1, decisions)).tolist()
    # policy_stats masks dir/hold terms to intent==0 frames; the loss correctly averages over all
    # active frames, but the reported per-head stats must be per direct frame, otherwise they fall
    # whenever skill/dash intents get more common and trip HOLD_COLLAPSE / gate thresholds.
    if has_hold and direct_total > 0 and decisions > 0:
        scale = decisions / direct_total
        h_scale = decisions / hold_total if hold_total > 0 else scale
        kh, eh = kh * h_scale, eh * h_scale
        if is_v8:  # v8 also masks the direction head; legacy v6/v7 masks hold only
            kd, ed = kd * scale, ed * scale
    vf, an, cn, norm = torch.stack(stats).mean(0).tolist()
    threat_frac = float(threat_flat[active].float().mean()) if (threat_flat is not None and active.any()) else 0.0
    opp_report = {}
    if use_opp:
        opp_report = dict(
            opp_pred_loss=opp_sums[0] / max(1, opp_sums[1]),
            opp_pred_acc=opp_sums[2] / max(1, opp_sums[1]),
            # top-1 on the frames whose label differs from what the opponent is doing now
            opp_pred_acc_change=opp_sums[4] / max(1, opp_sums[3]),
            opp_pred_n=int((opp_label >= 0).sum()),
        )
    return dict(
        policy_loss=pg,
        value_loss=vf,
        kl=kd + kb + ki + kh,
        kl_dir=kd,
        kl_btn=kb,
        kl_intent=ki,
        **{f"rare_{k}": v / max(1e-9, rare_sum["w_" + k]) for k, v in rare_sum.items()
           if not k.startswith("w_") and k != "extra"},
        **({"rare_kl_extra": rare_sum["extra"] / rare_n} if rare_n else {}),
        **({"rev_kl_intent": rev_sum[0] / rev_sum[2], "rev_kl_btn": rev_sum[1] / rev_sum[2]} if rev_sum[2] else {}),
        kl_inf_frames=kl_inf["frames"],
        kl_inf_intent_cls=[int(x) for x in kl_inf["cls"]],
        kl_inf_intent_mass=[round(float(x), 4) for x in kl_inf["mass"]],
        kl_inf_sampled_intent=[int(x) for x in kl_inf["sampled"]],
        kl_inf_q_logp_min=kl_inf["q_logp_min"],
        kl_hold=kh,
        entropy_dir=ed,
        entropy_btn=eb,
        entropy_intent=ei,
        entropy_hold=eh,
        clip_frac=cf,
        approx_kl=ak,
        actor_grad_norm=an,
        critic_grad_norm=cn,
        grad_norm=norm,
        critic_only=critic_only,
        explained_variance=float(ev),
        return_std=float(ret_var.sqrt()),
        value_std=float(val_ev.std(unbiased=False)),
        active_decision_rate=float(active.float().mean()),
        alive_frame_rate=float(alive_flat.float().mean()),
        threat_active_rate=threat_frac,
        **opp_report,
    )
