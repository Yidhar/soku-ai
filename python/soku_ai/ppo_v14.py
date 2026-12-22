"""V14 Independent Lag=0 Asymmetric CTDE Critic, PopArt/Huber VF Loss, and PPOAdapterV14.

Strict Architectural & Fairness Guarantees:
  1. Complete Physical Separation of Actor vs Critic Tensors:
     - `ACTOR_FLAT_LAYOUT` / `pack_actor` / `unpack_actor`: strictly fair Actor observations ONLY
       (explicitly rejects `'priv'` / `'c_priv'` CTDE keys!).
     - `CRITIC_FLAT_LAYOUT` / `pack_critic` / `unpack_critic`: lag=0 Critic observations including
       unmasked Mountain Vapor hands, unmasked Aurora weather, lag=0 object pools, and CTDE-only `'priv'`
       timers (`melee/grab/proj invul`, `superarmor_damage_taken`, `skill_cancel`, `river_mist`, `spell_stop`).
  2. Completely Independent `CriticV14` (~1.0M params, 0.0 ms live cost):
     - ZERO shared weights with `PolicyV14`, NEVER reads delayed Actor `h_fast`, NEVER included in `LiveStepV14`.
     - Own lag=0 embeddings & base stems (`c_self`, `c_opp`, `c_rel`, `c_card`, `c_weather`, `c_opp_profile`, `c_priv`).
     - Lightweight Object Pools (`obj_e` + `obj_b`): 1-layer `Linear -> LN -> SiLU` + masked MeanPool + masked MaxPool
       (ZERO MHA, ZERO SwiGLU to maximize Xeon CPU learner throughput!).
     - Own lag=0 `GRU(d_c = 256)` persistent across rounds (reset on `match_done`, fed explicit `round_boundary`
       indicator so `V_mat` carries cross-round BO3 context).
     - Dual-horizon value heads `(V_tac, V_mat)` with exact output-preserving `PopArtHead` + Huber/clipped VF loss.
  3. Exact V14 PPO Policy Math & Unified Temperature Sampling:
     - `log_prob_v14`: exact 1-to-1 probability across all 9 intents (`intent=5 UseCard` exclusive bit5,
       `intent=0 Direct` 12-way Sp-free chord + hold, skills `{1,2,3,4,8}` B/C, dashes `{6,7}`).
     - `policy_stats_v14`: exact finite log-space forward KL and per-head entropies (`[intent, dir, chord, use_d, skill_bc, hold]`).
     - `reverse_kl_v14`: context-gated reverse KL with strict ZERO on unready card frames.
     - `act_v14` / `PPOAdapterV14.act`: shares exact `gumbel_sample_v14` temperature scaling with `LiveStepV14`.
     - `unroll_fast_slow`: fast chunk unrolling up to `chunk = 128` (`round_done` resets `h_fast` only;
       `match_done` resets both `h_fast` and `h_slow`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model_v14 as M
from .neural_layers import AlignedLinear, gru_sequence, stem
from .model_v14 import (
    ARCH_NAME,
    CHORDS_V14,
    DIRECT_INTENT,
    FEATURE_VERSION,
    N_CHORD,
    N_DIR,
    N_HAND_SLOTS,
    N_HOLD,
    N_INTENT,
    N_SKILL_BC,
    N_USE_D,
    SKILL_INTENTS,
    U_DIM_V14,
    USE_CARD_INTENT,
    CardSlotMLP,
    PolicyV14,
    V14Heads,
    _masked_maxpool,
    gumbel_sample_v14,
    load_table_sizes,
    slow_gru_sequence,
)

# ---- Critic architecture constants (~1.0M params, ZERO MHA, ZERO SwiGLU) --------------------------------------

D_C = 256
C_EMB = dict(act=8, char=8, obj_act=8, card=8, w_active=8, w_disp=8)
C_STEMS = dict(self=128, opp=128, rel=64, card=64, weather=64, opp_profile=32, priv=64)
C_OBJ_E = 128
C_OBJ_B = 96
DEFAULT_PRIV_DIM = 26

# Chord indices in CHORDS_V14 that contain the D button (bit3 = 0x08): used for blockstun BE reverse KL.
D_CHORD_INDICES = tuple(i for i, bits in enumerate(CHORDS_V14) if (bits & 0x08) != 0)
DASH_INTENTS = M.DASH_INTENTS


def get_critic_dims(overrides=None):
    """Resolve V14 lag=0 CTDE Critic dimensions dynamically from assemble_v14 & tables_v14 (with spec fallbacks)."""
    ad = M.get_actor_dims()
    groups = dict(
        self=ad["groups"]["self"],
        opp=ad["groups"]["opp"],
        rel=ad["groups"]["rel"],
        weather=ad["groups"]["weather"],
        opp_profile=ad["opp_profile_dim"],
        priv=DEFAULT_PRIV_DIM,
    )
    card_slot_dim = ad["card_slot_dim"]
    card_global_dim = ad["card_global_dim"]
    obj_dim = ad["obj_dim"]
    e_enemy = ad["e_enemy"]
    e_back = ad["e_back"]
    try:
        from . import assemble_v14 as A14
        cgd = getattr(A14, "CRITIC_GROUP_DIMS", None)
        if cgd is not None:
            for k in ("self", "opp", "rel", "weather", "opp_profile"):
                if k in cgd:
                    groups[k] = int(cgd[k])
            if "priv" in cgd:
                groups["priv"] = int(cgd["priv"])
            elif "c_priv" in cgd:
                groups["priv"] = int(cgd["c_priv"])
        card_slot_dim = int(getattr(A14, "CRITIC_CARD_SLOT_DIM", getattr(A14, "CARD_SLOT_DIM", card_slot_dim)))
        card_global_dim = int(getattr(A14, "CRITIC_CARD_GLOBAL_DIM", getattr(A14, "CARD_GLOBAL_DIM", card_global_dim)))
        obj_dim = int(getattr(A14, "CRITIC_OBJ_DIM", getattr(A14, "OBJ_DIM", obj_dim)))
        e_enemy = int(getattr(A14, "E_ENEMY", e_enemy))
        e_back = int(getattr(A14, "E_BACK", e_back))
    except Exception:
        pass
    n_act, n_card, n_obj_act = load_table_sizes()
    out = dict(
        groups=groups,
        card_slot_dim=card_slot_dim,
        card_global_dim=card_global_dim,
        opp_profile_dim=groups["opp_profile"],
        obj_dim=obj_dim,
        e_enemy=e_enemy,
        e_back=e_back,
        n_act=n_act,
        n_card=n_card,
        n_obj_act=n_obj_act,
    )
    if overrides:
        if "groups" in overrides:
            g_ov = dict(out["groups"])
            for k, v in overrides["groups"].items():
                key = "priv" if k == "c_priv" else k
                g_ov[key] = int(v)
            out["groups"] = g_ov
        for k, v in overrides.items():
            if k != "groups":
                out[k] = int(v)
        if "opp_profile_dim" in overrides:
            out["groups"]["opp_profile"] = int(overrides["opp_profile_dim"])
        elif "groups" in overrides and "opp_profile" in overrides["groups"]:
            out["opp_profile_dim"] = int(overrides["groups"]["opp_profile"])
    return out


# ---- Strictly Separated Flat Layouts: ACTOR_FLAT_LAYOUT vs CRITIC_FLAT_LAYOUT ---------------------------------

def _layout_dim(layout):
    total = 0
    for _, shape, _ in layout:
        p = 1
        for s in shape:
            p *= int(s)
        total += p
    return int(total)


def build_actor_layout(cfg_or_dims=None):
    """Build (ACTOR_FLAT_LAYOUT, ACTOR_FLAT_DIM) — strictly actor-fair tensors ONLY (ZERO CTDE fields)."""
    dm = cfg_or_dims if cfg_or_dims is not None else M.get_actor_dims()
    g = dm["groups"]
    layout = (
        ("self", (int(g["self"]),), "f"),
        ("opp", (int(g["opp"]),), "f"),
        ("rel", (int(g["rel"]),), "f"),
        ("card_slots", (N_HAND_SLOTS, int(dm["card_slot_dim"])), "f"),
        ("card_global", (int(dm["card_global_dim"]),), "f"),
        ("pend", (int(g["pend"]),), "f"),
        ("weather", (int(g["weather"]),), "f"),
        ("opp_profile", (int(dm["opp_profile_dim"]),), "f"),
        ("ids", (4,), "i"),
        ("card_idx", (N_HAND_SLOTS,), "i"),
        ("weather_ids", (2,), "i"),
        ("obj_e", (int(dm["e_enemy"]), int(dm["obj_dim"])), "f"),
        ("obj_e_act", (int(dm["e_enemy"]),), "i"),
        ("obj_e_mask", (int(dm["e_enemy"]),), "b"),
        ("obj_b", (int(dm["e_back"]), int(dm["obj_dim"])), "f"),
        ("obj_b_act", (int(dm["e_back"]),), "i"),
        ("obj_b_mask", (int(dm["e_back"]),), "b"),
        ("extra", (int(dm.get("extra", M.EXTRA)),), "f"),
        ("slow_evt", (1,), "b"),
    )
    return layout, _layout_dim(layout)


def build_critic_layout(cfg_or_dims=None):
    """Build (CRITIC_FLAT_LAYOUT, CRITIC_FLAT_DIM) — lag=0 CTDE critic tensors including `'priv'`."""
    dm = cfg_or_dims if cfg_or_dims is not None else get_critic_dims()
    g = dm["groups"]
    layout = (
        ("self", (int(g["self"]),), "f"),
        ("opp", (int(g["opp"]),), "f"),
        ("rel", (int(g["rel"]),), "f"),
        ("card_slots", (N_HAND_SLOTS, int(dm["card_slot_dim"])), "f"),
        ("card_global", (int(dm["card_global_dim"]),), "f"),
        ("weather", (int(g["weather"]),), "f"),
        ("opp_profile", (int(dm["opp_profile_dim"]),), "f"),
        ("priv", (int(g["priv"]),), "f"),
        ("ids", (4,), "i"),
        ("card_idx", (N_HAND_SLOTS,), "i"),
        ("weather_ids", (2,), "i"),
        ("obj_e", (int(dm["e_enemy"]), int(dm["obj_dim"])), "f"),
        ("obj_e_act", (int(dm["e_enemy"]),), "i"),
        ("obj_e_mask", (int(dm["e_enemy"]),), "b"),
        ("obj_b", (int(dm["e_back"]), int(dm["obj_dim"])), "f"),
        ("obj_b_act", (int(dm["e_back"]),), "i"),
        ("obj_b_mask", (int(dm["e_back"]),), "b"),
        ("round_boundary", (1,), "f"),
    )
    return layout, _layout_dim(layout)


ACTOR_FLAT_LAYOUT, ACTOR_FLAT_DIM = build_actor_layout()
CRITIC_FLAT_LAYOUT, CRITIC_FLAT_DIM = build_critic_layout()


def _to_np_2d(v, batch_n):
    if torch.is_tensor(v):
        arr = v.detach().cpu().numpy()
    else:
        arr = np.asarray(v)
    return arr.reshape(batch_n, -1).astype(np.float32)


def pack_actor(x, extra=None, slow_evt=None, *, layout=None):
    """Pack actor-fair observation dict into float32 [N, ACTOR_FLAT_DIM].

    Strictly rejects any CTDE-only `'priv'` / `'c_priv'` key to enforce physical actor/critic separation.
    """
    if "priv" in x or "c_priv" in x:
        raise ValueError("CTDE-only 'priv'/'c_priv' field must NEVER enter pack_actor!")
    lay = ACTOR_FLAT_LAYOUT if layout is None else layout
    batch_n = int(np.asarray(x["self"].detach().cpu() if torch.is_tensor(x["self"]) else x["self"]).shape[0])
    parts = []
    for name, shape, _ in lay:
        if name == "extra" and extra is not None:
            v = extra
        elif name == "slow_evt" and slow_evt is not None:
            v = slow_evt
        elif name == "slow_evt" and name not in x:
            v = np.zeros((batch_n, 1), dtype=np.float32)
        else:
            v = x[name]
        arr = _to_np_2d(v, batch_n)
        expected = int(np.prod(shape))
        if arr.shape[1] != expected:
            raise ValueError(f"pack_actor key {name!r}: expected {expected} cols, got {arr.shape[1]}")
        parts.append(arr)
    return np.concatenate(parts, axis=1)


def unpack_actor(flat, *, layout=None):
    """Unpack float tensor [..., ACTOR_FLAT_DIM] -> actor-fair input dict (supports [N, D] or [B, T, D])."""
    lay = ACTOR_FLAT_LAYOUT if layout is None else layout
    t = torch.as_tensor(flat)
    lead = t.shape[:-1]
    out = {}
    o = 0
    for name, shape, kind in lay:
        n = int(np.prod(shape))
        v = t[..., o:o + n].reshape(*lead, *shape)
        o += n
        if kind == "i":
            v = torch.round(v.float()).long()
        elif kind == "b":
            v = v > 0.5
        out[name] = v
    return out


def pack_critic(x_c, round_boundary=None, *, layout=None):
    """Pack lag=0 CTDE critic observation dict into float32 [N, CRITIC_FLAT_DIM]."""
    lay = CRITIC_FLAT_LAYOUT if layout is None else layout
    batch_n = int(np.asarray(x_c["self"].detach().cpu() if torch.is_tensor(x_c["self"]) else x_c["self"]).shape[0])
    parts = []
    for name, shape, _ in lay:
        if name == "priv":
            v = x_c["priv"] if "priv" in x_c else x_c["c_priv"]
        elif name == "round_boundary":
            if round_boundary is not None:
                v = round_boundary
            elif "round_boundary" in x_c:
                v = x_c["round_boundary"]
            else:
                v = np.zeros((batch_n, 1), dtype=np.float32)
        else:
            v = x_c[name]
        arr = _to_np_2d(v, batch_n)
        expected = int(np.prod(shape))
        if arr.shape[1] != expected:
            raise ValueError(f"pack_critic key {name!r}: expected {expected} cols, got {arr.shape[1]}")
        parts.append(arr)
    return np.concatenate(parts, axis=1)


def unpack_critic(flat, *, layout=None):
    """Unpack float tensor [..., CRITIC_FLAT_DIM] -> lag=0 CTDE critic dict (supports [N, D] or [B, T, D])."""
    lay = CRITIC_FLAT_LAYOUT if layout is None else layout
    t = torch.as_tensor(flat)
    lead = t.shape[:-1]
    out = {}
    o = 0
    for name, shape, kind in lay:
        n = int(np.prod(shape))
        v = t[..., o:o + n].reshape(*lead, *shape)
        o += n
        if kind == "i":
            v = torch.round(v.float()).long()
        elif kind == "b":
            v = v > 0.5
        out[name] = v
    return out


# ---- PopArt Normalizer & Huber/Clipped Value Loss -------------------------------------------------------------

class PopArtHead(nn.Module):
    """Output-preserving adaptive value normalization (PopArt) for dual-horizon (V_tac, V_mat).

    Maintains running mean `mu` and std `sigma` (via second moment `nu`), and rescales `(W, b)`
    on every `update_stats` call so denormalized predictions `sigma * (W h + b) + mu` stay IDENTICAL
    before and immediately after stat updates.
    """

    def __init__(self, in_features, n_heads=2, *, beta=1e-2, min_std=1e-3, max_std=1e4):
        super().__init__()
        self.in_features = int(in_features)
        self.n_heads = int(n_heads)
        self.beta = float(beta)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.linear = nn.Linear(self.in_features, self.n_heads)
        self.register_buffer("mu", torch.zeros(self.n_heads, dtype=torch.float32))
        self.register_buffer("sigma", torch.ones(self.n_heads, dtype=torch.float32))
        self.register_buffer("nu", torch.ones(self.n_heads, dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.long))

    def forward(self, h):
        """Return (v_denorm [..., n_heads], v_norm [..., n_heads])."""
        v_norm = self.linear(h).float()
        v_denorm = v_norm * self.sigma + self.mu
        return v_denorm, v_norm

    def normalize(self, targets):
        return (targets.float() - self.mu) / self.sigma

    def denormalize(self, v_norm):
        return v_norm.float() * self.sigma + self.mu

    @torch.no_grad()
    def update_stats(self, targets, mask=None):
        """Update running (mu, sigma) from raw targets [..., n_heads] and preserve denormalized outputs."""
        y = targets.detach().reshape(-1, self.n_heads)
        if mask is not None:
            m = mask.detach().reshape(-1).to(torch.bool)
            if not bool(m.any()):
                return
            y = y[m]
        if y.numel() == 0:
            return

        y64 = y.to(torch.float64)
        batch_mean = y64.mean(dim=0)
        batch_sq = (y64 * y64).mean(dim=0)

        old_mu = self.mu.to(torch.float64)
        old_sigma = self.sigma.to(torch.float64)
        old_nu = self.nu.to(torch.float64)

        step = int(self.step_count.item()) + 1
        eff_beta = max(self.beta, 1.0 / step)

        new_mu = (1.0 - eff_beta) * old_mu + eff_beta * batch_mean
        new_nu = (1.0 - eff_beta) * old_nu + eff_beta * batch_sq
        new_var = (new_nu - new_mu * new_mu).clamp(min=self.min_std ** 2)
        new_sigma = torch.sqrt(new_var).clamp(min=self.min_std, max=self.max_std)

        # Output-preserving weight & bias rescale:
        #   new_sigma * (W_new h + b_new) + new_mu == old_sigma * (W_old h + b_old) + old_mu
        scale = (old_sigma / new_sigma).to(self.linear.weight.dtype)
        old_w = self.linear.weight.data
        old_b = self.linear.bias.data.to(torch.float64)
        new_b = ((old_sigma * old_b + old_mu - new_mu) / new_sigma).to(self.linear.bias.dtype)

        self.linear.weight.data.copy_(old_w * scale[:, None])
        self.linear.bias.data.copy_(new_b)
        self.mu.copy_(new_mu.to(self.mu.dtype))
        self.sigma.copy_(new_sigma.to(self.sigma.dtype))
        self.nu.copy_(new_nu.to(self.nu.dtype))
        self.step_count.fill_(step)


def popart_vf_loss(
    v_norm,
    returns,
    popart: PopArtHead,
    *,
    v_old_norm=None,
    mask=None,
    clip_eps=0.2,
    huber_delta=1.0,
    w_tac=0.7,
    w_mat=0.3,
):
    """Dual-horizon PopArt-normalized Huber / clipped value loss.

    Args:
      v_norm:      [..., 2] current normalized predictions (v_tac_norm, v_mat_norm)
      returns:     [..., 2] raw target returns (ret_tac, ret_mat)
      popart:      PopArtHead owning current (mu, sigma)
      v_old_norm:  optional [..., 2] old normalized predictions for PPO value clipping
      mask:        optional [...] boolean alive mask
      clip_eps:    value clipping range in normalized units (<= 0 disables clipping)
      huber_delta: Huber delta in normalized units
      w_tac, w_mat: horizon weights

    Returns:
      (total_loss, loss_tac, loss_mat)
    """
    v_n = v_norm.float()
    target_n = popart.normalize(returns).detach()
    l_unclipped = F.huber_loss(v_n, target_n, reduction="none", delta=float(huber_delta))
    if v_old_norm is not None and clip_eps is not None and float(clip_eps) > 0.0:
        v_old = v_old_norm.detach().float()
        v_clip = v_old + (v_n - v_old).clamp(-float(clip_eps), float(clip_eps))
        l_clipped = F.huber_loss(v_clip, target_n, reduction="none", delta=float(huber_delta))
        elem = torch.maximum(l_unclipped, l_clipped)
    else:
        elem = l_unclipped

    if mask is not None:
        m = mask.to(elem.dtype).unsqueeze(-1)
        denom = m.sum().clamp_min(1.0)
        loss_tac = (elem[..., 0:1] * m).sum() / denom
        loss_mat = (elem[..., 1:2] * m).sum() / denom
    else:
        loss_tac = elem[..., 0].mean()
        loss_mat = elem[..., 1].mean()

    total = float(w_tac) * loss_tac + float(w_mat) * loss_mat
    return total, loss_tac, loss_mat


# ---- Independent Lag=0 CTDE Critic (CriticV14) ----------------------------------------------------------------

def _masked_meanpool(tokens, mask, empty_vec):
    """Finite-safe masked mean-pool over dim=1."""
    m = mask.to(tokens.dtype).unsqueeze(-1)
    cnt = m.sum(1)
    has = cnt > 0
    mean = (tokens * m).sum(1) / cnt.clamp(min=1.0)
    return torch.where(has, mean, empty_vec.to(mean.dtype).expand_as(mean))


class CriticV14(nn.Module):
    """Completely independent lag=0 Asymmetric CTDE Critic (~1.0M params, 0.0 ms live cost).

    - Own lag=0 embeddings & base stems (`c_self`, `c_opp`, `c_rel`, `c_card`, `c_weather`, `c_opp_profile`, `c_priv`).
    - Lightweight object pools (`obj_e` + `obj_b`): 1-layer Linear -> LN -> SiLU + masked MeanPool + masked MaxPool
      (ZERO MHA, ZERO SwiGLU).
    - Own lag=0 `GRU(d_c = 256)` carrying cross-round BO3 context (reset on `match_done`, plus explicit
      `round_boundary` indicator so `V_mat` sees cross-round transitions).
    - Dual-horizon `(V_tac, V_mat)` PopArt heads.
    """

    def __init__(self, d_c=D_C, dims=None, *, popart_beta=1e-2):
        super().__init__()
        dm = get_critic_dims(dims)
        g = dm["groups"]
        self.d_c = int(d_c)
        self.cfg = dict(
            version=FEATURE_VERSION,
            d_c=self.d_c,
            groups=dict(g),
            card_slot_dim=int(dm["card_slot_dim"]),
            card_global_dim=int(dm["card_global_dim"]),
            opp_profile_dim=int(dm["opp_profile_dim"]),
            obj_dim=int(dm["obj_dim"]),
            e_enemy=int(dm["e_enemy"]),
            e_back=int(dm["e_back"]),
            n_act=int(dm["n_act"]),
            n_card=int(dm["n_card"]),
            n_obj_act=int(dm["n_obj_act"]),
            popart_beta=float(popart_beta),
        )

        # Own embeddings (independent from Actor)
        self.act_emb = nn.Embedding(dm["n_act"], C_EMB["act"], padding_idx=0)
        self.char_emb = nn.Embedding(21, C_EMB["char"], padding_idx=0)
        self.obj_emb = nn.Embedding(dm["n_obj_act"], C_EMB["obj_act"], padding_idx=0)
        self.card_emb = nn.Embedding(dm["n_card"], C_EMB["card"], padding_idx=0)
        self.wa_emb = nn.Embedding(24, C_EMB["w_active"], padding_idx=0)
        self.wd_emb = nn.Embedding(24, C_EMB["w_disp"], padding_idx=0)

        # Own lag=0 base stems + CTDE privileged stem
        self.c_self = stem(g["self"] + C_EMB["act"] + C_EMB["char"], C_STEMS["self"])
        self.c_opp = stem(g["opp"] + C_EMB["act"] + C_EMB["char"], C_STEMS["opp"])
        self.c_rel = stem(g["rel"], C_STEMS["rel"])
        self.c_card = CardSlotMLP(
            dm["card_slot_dim"], C_EMB["card"], dm["card_global_dim"], d_slot=32, d_out=C_STEMS["card"]
        )
        self.c_weather = stem(g["weather"] + C_EMB["w_active"] + C_EMB["w_disp"], C_STEMS["weather"])
        self.c_opp_profile = stem(dm["opp_profile_dim"], C_STEMS["opp_profile"])
        self.c_priv = stem(g["priv"], C_STEMS["priv"])

        # Lightweight Object Pools (ZERO MHA, ZERO SwiGLU!)
        self.c_en_in = stem(dm["obj_dim"] + C_EMB["obj_act"], C_OBJ_E)
        self.en_mean_empty = nn.Parameter(torch.zeros(C_OBJ_E))
        self.en_max_empty = nn.Parameter(torch.zeros(C_OBJ_E))
        self.ln_en_mean = nn.LayerNorm(C_OBJ_E)
        self.ln_en_max = nn.LayerNorm(C_OBJ_E)

        self.c_bg_in = stem(dm["obj_dim"] + C_EMB["obj_act"], C_OBJ_B)
        self.bg_mean_empty = nn.Parameter(torch.zeros(C_OBJ_B))
        self.bg_max_empty = nn.Parameter(torch.zeros(C_OBJ_B))
        self.ln_bg_mean = nn.LayerNorm(C_OBJ_B)
        self.ln_bg_max = nn.LayerNorm(C_OBJ_B)

        # Projection + Own Lag=0 GRU(256) + Dual-Horizon Value MLP + PopArt
        in_dim = sum(C_STEMS.values()) + 2 * C_OBJ_E + 2 * C_OBJ_B   # 992 (multiple of 32)
        self.c_proj = stem(in_dim, self.d_c)
        self.c_gru = nn.GRUCell(self.d_c + 1, self.d_c)              # +1 = explicit round_boundary indicator
        self.c_head = nn.Sequential(
            AlignedLinear(2 * self.d_c, self.d_c),
            nn.LayerNorm(self.d_c),
            nn.SiLU(),
            AlignedLinear(self.d_c, self.d_c),
            nn.LayerNorm(self.d_c),
            nn.SiLU(),
        )
        self.popart = PopArtHead(self.d_c, n_heads=2, beta=popart_beta)

    def _enemy_pair(self, raw, actions, mask, query=None):
        x = self.c_en_in(torch.cat((raw, self.obj_emb(actions)), -1))
        return _masked_meanpool(x, mask, self.en_mean_empty), _masked_maxpool(x, mask, self.en_max_empty)

    def _background_pair(self, raw, actions, mask, query=None):
        x = self.c_bg_in(torch.cat((raw, self.obj_emb(actions)), -1))
        return _masked_meanpool(x, mask, self.bg_mean_empty), _masked_maxpool(x, mask, self.bg_max_empty)

    def encode_obs(self, x_c, *, bucket_cpu=False):
        """Encode flattened lag=0 CTDE dict [N, ...] -> c_enc [N, d_c]."""
        ids = x_c["ids"]
        s_self = self.c_self(torch.cat((x_c["self"], self.act_emb(ids[:, 0]), self.char_emb(ids[:, 2])), -1))
        s_opp = self.c_opp(torch.cat((x_c["opp"], self.act_emb(ids[:, 1]), self.char_emb(ids[:, 3])), -1))
        s_rel = self.c_rel(x_c["rel"])
        s_card, _ = self.c_card(x_c["card_slots"], self.card_emb(x_c["card_idx"]), x_c["card_global"])
        sw = torch.cat(
            (x_c["weather"], self.wa_emb(x_c["weather_ids"][:, 0]), self.wd_emb(x_c["weather_ids"][:, 1])), -1
        )
        s_w = self.c_weather(sw)
        s_op = self.c_opp_profile(x_c["opp_profile"])
        priv = x_c["priv"] if "priv" in x_c else x_c["c_priv"]
        s_priv = self.c_priv(priv)

        # Lightweight enemy & background Mean + Max pools (ZERO MHA)
        if bucket_cpu:
            from .v14_pool_cpu import pool_pair
            e_mean, e_max = pool_pair(self._enemy_pair, x_c["obj_e"], x_c["obj_e_act"], x_c["obj_e_mask"])
            b_mean, b_max = pool_pair(self._background_pair, x_c["obj_b"], x_c["obj_b_act"], x_c["obj_b_mask"])
        else:
            e_mean, e_max = self._enemy_pair(x_c["obj_e"], x_c["obj_e_act"], x_c["obj_e_mask"])
            b_mean, b_max = self._background_pair(x_c["obj_b"], x_c["obj_b_act"], x_c["obj_b_mask"])
        e_mean, e_max = self.ln_en_mean(e_mean), self.ln_en_max(e_max)
        b_mean, b_max = self.ln_bg_mean(b_mean), self.ln_bg_max(b_max)

        cat = torch.cat((s_self, s_opp, s_rel, s_card, s_w, s_op, s_priv, e_mean, e_max, b_mean, b_max), -1)
        return self.c_proj(cat)

    def values_from_hidden(self, c_enc, h_c):
        """Given c_enc [..., d_c] and h_c [..., d_c], return (v_denorm [..., 2], v_norm [..., 2])."""
        feat = self.c_head(torch.cat((h_c.to(c_enc.dtype), c_enc), -1))
        return self.popart(feat)

    def step(self, x_c, h_c=None):
        """Single-step lag=0 critic forward [B, ...] -> (v_denorm [B, 2], v_norm [B, 2], h_c_next [B, d_c])."""
        B = x_c["self"].shape[0]
        dev = x_c["self"].device
        if h_c is None:
            h_c = torch.zeros(B, self.d_c, dtype=torch.float32, device=dev)
        c_enc = self.encode_obs(x_c)
        rb = x_c.get("round_boundary")
        if rb is None:
            rb = c_enc.new_zeros((B, 1))
        else:
            rb = rb.reshape(B, 1).to(c_enc.dtype)
        h_next = self.c_gru(torch.cat((c_enc, rb), -1).float(), h_c.float())
        v_denorm, v_norm = self.values_from_hidden(c_enc, h_next)
        return v_denorm, v_norm, h_next

    def forward_chunk(
        self,
        x_c,
        h_c0=None,
        *,
        match_resets=None,
        round_resets=None,
        match_done=None,
        round_done=None,
        batch_first=False,
        cuts=None,
        bucket_cpu=False,
        amp_encoder=False,
    ):
        """Sequence critic forward over chunk [T, B, ...] (or [B, T, ...] when `batch_first=True`).

        Reset semantics:
          - `match_resets` [T, B] (or [B, T] if batch_first): True at step t zeroes `h_c` BEFORE step t.
          - `match_done`   [T, B] (or [B, T] if batch_first): True at step t zeroes `h_c` BEFORE step t + 1.
          - `round_resets` / `round_done`: by default sets the `round_boundary` indicator pulse (NOT hard zeroing
            `h_c`) so `V_mat` retains cross-round BO3 state while cleanly seeing round transitions!
        Returns `(v_denorm [..., 2], v_norm [..., 2], h_c_seq [..., d_c], h_c_T [B, d_c])`.
        """
        if batch_first:
            B, Tn = x_c["self"].shape[:2]
            x_tb = {k: v.transpose(0, 1).contiguous() for k, v in x_c.items()}
            mr = match_resets.transpose(0, 1) if match_resets is not None else None
            rr = round_resets.transpose(0, 1) if round_resets is not None else None
            md = match_done.transpose(0, 1) if match_done is not None else None
            rd = round_done.transpose(0, 1) if round_done is not None else None
        else:
            Tn, B = x_c["self"].shape[:2]
            x_tb = x_c
            mr, rr, md, rd = match_resets, round_resets, match_done, round_done

        dev = x_tb["self"].device
        if h_c0 is None:
            h_c0 = torch.zeros(B, self.d_c, dtype=torch.float32, device=dev)

        flat = {k: v.reshape(Tn * B, *v.shape[2:]) for k, v in x_tb.items()}
        if amp_encoder:
            if dev.type!="cpu":
                raise ValueError("CPU autocast requires CPU observations")
            from .fast_gru import cpu_autocast
            # No casting of recurrence, value heads, old-policy replay, ratios,
            # GAE, KL or optimizer. Do not span an Adam step with the cache.
            with cpu_autocast(True):
                encoded=self.encode_obs(flat, bucket_cpu=bucket_cpu)
            c_enc=encoded.float().view(Tn, B, self.d_c)
        else:
            c_enc = self.encode_obs(flat, bucket_cpu=bucket_cpu).view(Tn, B, self.d_c)

        # Build match_resets [T, B] from match_done if given
        resets = mr.to(torch.bool) if mr is not None else None
        if md is not None:
            r_from_d = torch.zeros(Tn, B, dtype=torch.bool, device=dev)
            if Tn > 1:
                r_from_d[1:] = md[:-1].to(torch.bool)
            resets = r_from_d if resets is None else (resets | r_from_d)

        # Explicit round_boundary pulse [T, B, 1] (combines input feature + round_resets/round_done)
        rb = x_tb.get("round_boundary")
        if rb is None:
            rb_t = torch.zeros(Tn, B, 1, dtype=c_enc.dtype, device=dev)
        else:
            rb_t = rb.reshape(Tn, B, 1).to(c_enc.dtype)
        if rr is not None:
            rb_t = torch.maximum(rb_t, rr.to(c_enc.dtype).unsqueeze(-1))
        if rd is not None and Tn > 1:
            r_pulse = torch.zeros(Tn, B, 1, dtype=c_enc.dtype, device=dev)
            r_pulse[1:] = rd[:-1].to(c_enc.dtype).unsqueeze(-1)
            rb_t = torch.maximum(rb_t, r_pulse)

        gin = torch.cat((c_enc, rb_t), -1)
        h_seq, h_T = gru_sequence(
            gin,
            h_c0.float(),
            self.c_gru.weight_ih,
            self.c_gru.weight_hh,
            self.c_gru.bias_ih,
            self.c_gru.bias_hh,
            resets=resets,
            cuts=cuts,
        )
        v_denorm, v_norm = self.values_from_hidden(c_enc, h_seq)
        if batch_first:
            return v_denorm.transpose(0, 1), v_norm.transpose(0, 1), h_seq.transpose(0, 1), h_T
        return v_denorm, v_norm, h_seq, h_T


def dummy_critic_inputs(critic: CriticV14, batch=1, *, device="cpu", dtype=torch.float32, n_enemy=None, n_back=None):
    """Build valid zero/synthetic lag=0 CTDE critic input dict matching `critic.cfg`."""
    cfg = critic.cfg
    g = cfg["groups"]
    ee = cfg["e_enemy"]
    eb = cfg["e_back"]
    dev = torch.device(device)
    obj_e_mask = torch.zeros(batch, ee, dtype=torch.bool, device=dev)
    obj_b_mask = torch.zeros(batch, eb, dtype=torch.bool, device=dev)
    if n_enemy is not None and n_enemy > 0:
        obj_e_mask[:, :min(ee, int(n_enemy))] = True
    if n_back is not None and n_back > 0:
        obj_b_mask[:, :min(eb, int(n_back))] = True
    return dict(
        self=torch.zeros(batch, g["self"], dtype=dtype, device=dev),
        opp=torch.zeros(batch, g["opp"], dtype=dtype, device=dev),
        rel=torch.zeros(batch, g["rel"], dtype=dtype, device=dev),
        card_slots=torch.zeros(batch, N_HAND_SLOTS, cfg["card_slot_dim"], dtype=dtype, device=dev),
        card_global=torch.zeros(batch, cfg["card_global_dim"], dtype=dtype, device=dev),
        weather=torch.zeros(batch, g["weather"], dtype=dtype, device=dev),
        opp_profile=torch.zeros(batch, cfg["opp_profile_dim"], dtype=dtype, device=dev),
        priv=torch.zeros(batch, g["priv"], dtype=dtype, device=dev),
        ids=torch.zeros(batch, 4, dtype=torch.long, device=dev),
        card_idx=torch.zeros(batch, N_HAND_SLOTS, dtype=torch.long, device=dev),
        weather_ids=torch.full((batch, 2), M.WEATHER_NONE_ID, dtype=torch.long, device=dev),
        obj_e=torch.zeros(batch, ee, cfg["obj_dim"], dtype=dtype, device=dev),
        obj_e_act=torch.zeros(batch, ee, dtype=torch.long, device=dev),
        obj_e_mask=obj_e_mask,
        obj_b=torch.zeros(batch, eb, cfg["obj_dim"], dtype=dtype, device=dev),
        obj_b_act=torch.zeros(batch, eb, dtype=torch.long, device=dev),
        obj_b_mask=obj_b_mask,
        round_boundary=torch.zeros(batch, 1, dtype=dtype, device=dev),
    )


# ---- Exact V14 Policy Distributions: log_prob_v14, policy_stats_v14, reverse_kl_v14, act_v14 ------------------

def _keep(m, x):
    return torch.where(m, x, torch.zeros_like(x))


def _skill_mask_v14(intent):
    return (intent == 1) | (intent == 2) | (intent == 3) | (intent == 4) | (intent == 8)


def _kl_terms(logp, logq):
    # Shared masked actions have zero mass. Sanitize BEFORE multiplying:
    # torch.where around 0 * (-inf - -inf) still poisons the backward pass.
    excluded = torch.isneginf(logp)
    return logp.exp() * (logp.masked_fill(excluded, 0.) - logq.masked_fill(excluded, 0.))


def _cat_kl_ent(p_logits, q_logits):
    lp = F.log_softmax(p_logits.float(), -1)
    lq = F.log_softmax(q_logits.float(), -1)
    return _kl_terms(lp, lq).sum(-1), -(lp.exp() * lp.masked_fill(torch.isneginf(lp), 0.)).sum(-1)


def _cat_rkl(p_logits, q_logits):
    lp = F.log_softmax(p_logits.float(), -1)
    lq = F.log_softmax(q_logits.float(), -1)
    return _kl_terms(lq, lp).sum(-1)


def _marginal_logs(logits, cls):
    lsm = F.log_softmax(logits.float(), -1)
    m = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    m[list(cls)] = True
    neg = torch.finfo(lsm.dtype).min
    return (
        torch.logsumexp(lsm.masked_fill(~m, neg), -1),
        torch.logsumexp(lsm.masked_fill(m, neg), -1),
    )


def _bin_kl_logspace(lp, lnp, lq, lnq):
    return _kl_terms(lp, lq) + _kl_terms(lnp, lnq)


def _as_heads(h):
    if isinstance(h, V14Heads):
        return h
    return V14Heads(*h)


def _unpack_action_fields(action):
    """Accept tensor [..., 6] = (intent, dir, chord, use_d, skill_bc, hold), 6-tuple, or dict."""
    if isinstance(action, dict):
        return (
            action["intent"].long(),
            action["dir"].long(),
            action["chord"].long(),
            action["use_d"].long(),
            action["skill_bc"].long(),
            action["hold"].long(),
        )
    if torch.is_tensor(action):
        a = action.long()
        return a[..., 0], a[..., 1], a[..., 2], a[..., 3], a[..., 4], a[..., 5]
    return tuple(torch.as_tensor(v, dtype=torch.long) for v in action[:6])


def log_prob_v14(heads, action):
    """Exact log P(action | heads) for the unambiguous 1-to-1 V14 action space.

    `heads`: V14Heads(intent[9], dir[9], chord[12], use_d[2], skill_bc[2], hold[4])
    `action`: [..., 6] int64 `(intent, dir, chord, use_d, skill_bc, hold)` (or dict / 6-tuple).
    Sums to exactly 1.0 over all valid actions!
    """
    h = _as_heads(heads)
    intent, d, chord, use_d, skill_bc, hold = _unpack_action_fields(action)

    is_direct = intent == DIRECT_INTENT
    is_card = intent == USE_CARD_INTENT
    is_skill = _skill_mask_v14(intent)
    needs_dir = is_direct | is_card
    m_hold = is_direct & (hold >= 0) & (hold < N_HOLD)

    lp_intent = F.log_softmax(h.intent.float(), -1).gather(-1, intent.clamp(0, N_INTENT - 1)[..., None]).squeeze(-1)
    lp_dir = _keep(
        needs_dir,
        F.log_softmax(h.dir.float(), -1).gather(-1, d.clamp(0, N_DIR - 1)[..., None]).squeeze(-1),
    )
    lp_chord = _keep(
        is_direct,
        F.log_softmax(h.chord.float(), -1).gather(-1, chord.clamp(0, N_CHORD - 1)[..., None]).squeeze(-1),
    )
    lp_use_d = _keep(
        is_card,
        F.log_softmax(h.use_d.float(), -1).gather(-1, use_d.clamp(0, N_USE_D - 1)[..., None]).squeeze(-1),
    )
    lp_skill = _keep(
        is_skill,
        F.log_softmax(h.skill_bc.float(), -1).gather(-1, skill_bc.clamp(0, N_SKILL_BC - 1)[..., None]).squeeze(-1),
    )
    lp_hold = _keep(
        m_hold,
        F.log_softmax(h.hold.float(), -1).gather(-1, hold.clamp(0, N_HOLD - 1)[..., None]).squeeze(-1),
    )
    return lp_intent + lp_dir + lp_chord + lp_use_d + lp_skill + lp_hold


HEAD_NAMES_V14 = ("intent", "dir", "chord", "use_d", "skill_bc", "hold")


def policy_stats_v14(heads, prior, intent=None, hold=None):
    """Exact forward KL(policy || prior) and entropy H(policy) per head in nats.

    Returns `(kl [..., 6], ent [..., 6])` ordered as `(intent, dir, chord, use_d, skill_bc, hold)`.
    When `intent` is provided, inactive heads on each decision are cleanly masked to exact 0.0.
    """
    h = _as_heads(heads)
    p = _as_heads(prior)

    kl_i, ent_i = _cat_kl_ent(h.intent, p.intent)
    kl_d, ent_d = _cat_kl_ent(h.dir, p.dir)
    kl_c, ent_c = _cat_kl_ent(h.chord, p.chord)
    kl_u, ent_u = _cat_kl_ent(h.use_d, p.use_d)
    kl_s, ent_s = _cat_kl_ent(h.skill_bc, p.skill_bc)
    kl_h, ent_h = _cat_kl_ent(h.hold, p.hold)

    if intent is not None:
        it = intent.long()
        is_direct = it == DIRECT_INTENT
        is_card = it == USE_CARD_INTENT
        is_skill = _skill_mask_v14(it)
        needs_dir = is_direct | is_card
        m_hold = is_direct if hold is None else (is_direct & (hold >= 0) & (hold < N_HOLD))

        kl_d, ent_d = _keep(needs_dir, kl_d), _keep(needs_dir, ent_d)
        kl_c, ent_c = _keep(is_direct, kl_c), _keep(is_direct, ent_c)
        kl_u, ent_u = _keep(is_card, kl_u), _keep(is_card, ent_u)
        kl_s, ent_s = _keep(is_skill, kl_s), _keep(is_skill, ent_s)
        kl_h, ent_h = _keep(m_hold, kl_h), _keep(m_hold, ent_h)

    kl = torch.stack((kl_i, kl_d, kl_c, kl_u, kl_s, kl_h), -1)
    ent = torch.stack((ent_i, ent_d, ent_c, ent_u, ent_s, ent_h), -1)
    return kl, ent


def reverse_kl_v14(heads, prior, intent, *, contexts=None):
    """Exact finite context-gated reverse KL `KL(prior || policy)` terms for `smdp_ppo_v14.py`.

    Guarantees STRICT ZERO reverse KL on unready card frames (`card_ready == False`) and completely decouples
    card windows, blockstun BE (`D` chords), dashes (`66/44`), and skills (`1..4, 8`).

    `contexts`: optional dict of boolean tensors `[...]`:
      - `card_ready`:           any legal affordable card window (master gate for UseCard rev-KL!)
      - `neutral_card`:         legal neutral card window
      - `guard_cancel_card`:    legal blockstun (`150..166`) guard-cancel card window
      - `wakeup_reversal_card`: legal wakeup reversal card window
      - `hitstop_cancel_card`:  legal combo hitstop-cancel card window
      - `blockstun_be`:         blockstun (`150..166`) frame for Border Escape (`D`) protection
      - `dash`:                 optional mask for dash (`66/44`) rev-KL (defaults to all frames)
      - `skill`:                optional mask for skill (`1..4, 8`) rev-KL (defaults to all frames)

    Returns dict of per-frame float32 tensors:
      `per_head_rkl [..., 6]`, `use_card`, `neutral_card`, `guard_cancel_card`, `wakeup_reversal_card`,
      `hitstop_cancel_card`, `blockstun_d`, `dash`, `skill`.
    """
    h = _as_heads(heads)
    p = _as_heads(prior)
    it = intent.long()
    ctx = contexts or {}

    is_direct = it == DIRECT_INTENT
    is_card = it == USE_CARD_INTENT
    is_skill = _skill_mask_v14(it)
    needs_dir = is_direct | is_card

    # Per-head categorical reverse KL (active-masked like policy_stats_v14)
    r_i = _cat_rkl(h.intent, p.intent)
    r_d = _keep(needs_dir, _cat_rkl(h.dir, p.dir))
    r_c = _keep(is_direct, _cat_rkl(h.chord, p.chord))
    r_u = _keep(is_card, _cat_rkl(h.use_d, p.use_d))
    r_s = _keep(is_skill, _cat_rkl(h.skill_bc, p.skill_bc))
    r_h = _keep(is_direct, _cat_rkl(h.hold, p.hold))
    per_head_rkl = torch.stack((r_i, r_d, r_c, r_u, r_s, r_h), -1)

    # 1. UseCard (intent == 5) binary marginal rev-KL + use_d head rev-KL, STRICTLY zero when not card_ready!
    lc_pi, lnc_pi = _marginal_logs(h.intent, (USE_CARD_INTENT,))
    lc_q, lnc_q = _marginal_logs(p.intent, (USE_CARD_INTENT,))
    r_card_raw = _bin_kl_logspace(lc_q, lnc_q, lc_pi, lnc_pi) + r_u

    sub_keys = ("neutral_card", "guard_cancel_card", "wakeup_reversal_card", "hitstop_cancel_card")
    if "card_ready" in ctx and ctx["card_ready"] is not None:
        card_ready = ctx["card_ready"].to(torch.bool)
    elif any(ctx.get(k) is not None for k in sub_keys):
        card_ready = torch.zeros_like(it, dtype=torch.bool)
        for k in sub_keys:
            if ctx.get(k) is not None:
                card_ready = card_ready | ctx[k].to(torch.bool)
    else:
        # Fail-safe fairness/regularization guardrail: if caller did not mark card_ready, ZERO card rev-KL!
        card_ready = torch.zeros_like(it, dtype=torch.bool)

    use_card = _keep(card_ready, r_card_raw)
    out = dict(per_head_rkl=per_head_rkl, use_card=use_card)
    for k in sub_keys:
        if ctx.get(k) is not None:
            out[k] = _keep(card_ready & ctx[k].to(torch.bool), r_card_raw)
        else:
            out[k] = torch.zeros_like(r_card_raw)

    # 2. Blockstun Border Escape (D-containing chord on intent == 0 in blockstun)
    ld_pi, lnd_pi = _marginal_logs(h.chord, D_CHORD_INDICES)
    ld_q, lnd_q = _marginal_logs(p.chord, D_CHORD_INDICES)
    r_d_raw = _keep(is_direct, _bin_kl_logspace(ld_q, lnd_q, ld_pi, lnd_pi))
    if ctx.get("blockstun_be") is not None:
        out["blockstun_d"] = _keep(ctx["blockstun_be"].to(torch.bool), r_d_raw)
    else:
        out["blockstun_d"] = torch.zeros_like(r_d_raw)

    # 3. Air/ground dashes (intent in {6, 7})
    ldash_pi, lndash_pi = _marginal_logs(h.intent, DASH_INTENTS)
    ldash_q, lndash_q = _marginal_logs(p.intent, DASH_INTENTS)
    r_dash_raw = _bin_kl_logspace(ldash_q, lndash_q, ldash_pi, lndash_pi)
    if ctx.get("dash") is not None:
        out["dash"] = _keep(ctx["dash"].to(torch.bool), r_dash_raw)
    else:
        out["dash"] = r_dash_raw

    # 4. Skills (intent in {1, 2, 3, 4, 8}) + B/C trigger
    lsk_pi, lnsk_pi = _marginal_logs(h.intent, SKILL_INTENTS)
    lsk_q, lnsk_q = _marginal_logs(p.intent, SKILL_INTENTS)
    r_sk_raw = _bin_kl_logspace(lsk_q, lnsk_q, lsk_pi, lnsk_pi) + r_s
    if ctx.get("skill") is not None:
        out["skill"] = _keep(ctx["skill"].to(torch.bool), r_sk_raw)
    else:
        out["skill"] = r_sk_raw

    return out


@torch.no_grad()
def act_v14(
    actor: PolicyV14,
    feat,
    face=1,
    *,
    temperature=1.0,
    greedy=False,
    rng_u=None,
    generator=None,
    char_idx=None,
    allow_use_card=None,
):
    """Unified temperature-scaled V14 sampling matching LiveStepV14 identically.

    Args:
      actor:       PolicyV14 (or PPOAdapterV14)
      feat:        [1, 384] or [B, 384] head features (fuse_out + skip)
      face:        int (+1 or -1) for batch=1 world-direction conversion
      temperature: float > 0 (applied identically across all 6 categorical heads)
      greedy:      bool (argmax when True)
      rng_u:       optional [B, U_DIM_V14] uniform draws (for deterministic parity checks with LiveStepV14)
      char_idx:    optional [B] int64 character embedding index (`ids[:, 2]`, 0=pad, 1..20=chars 0..19)

    Returns:
      - If B == 1: `(ego_tuple, world_tuple, heads)` where
          `ego_tuple   = (intent, d, chord, use_d, skill_bc, hold, bits)` (all Python ints)
          `world_tuple = (direction_world(d, face), bits, intent, hold)` (env/Macro compatible!)
          `heads       = V14Heads` evaluated at the sampled prefix
      - If B > 1: `(action_tuple_of_tensors, heads)`
    """
    from .env import direction_world

    net = actor.actor if hasattr(actor, "actor") and isinstance(actor.actor, PolicyV14) else actor
    B = feat.shape[0]
    if rng_u is None:
        rng_u = torch.rand(B, U_DIM_V14, dtype=torch.float32, device=feat.device, generator=generator)
    temp = torch.as_tensor(float(temperature), dtype=torch.float32, device=feat.device)
    intent, d, chord, use_d, skill_bc, hold, bits = gumbel_sample_v14(
        net, feat, rng_u, temp, greedy=greedy, char_idx=char_idx, allow_use_card=allow_use_card
    )
    heads = net.ar_heads(feat, intent, d, chord, char_idx=char_idx, allow_use_card=allow_use_card)
    if B == 1:
        i_v = int(intent[0].item())
        d_v = int(d[0].item())
        c_v = int(chord[0].item())
        u_v = int(use_d[0].item())
        s_v = int(skill_bc[0].item())
        h_v = int(hold[0].item())
        b_v = int(bits[0].item())
        ego = (i_v, d_v, c_v, u_v, s_v, h_v, b_v)
        world = (direction_world(d_v, int(face)), b_v, i_v, h_v)
        return ego, world, heads
    return (intent, d, chord, use_d, skill_bc, hold, bits), heads


# ---- PPOAdapterV14 --------------------------------------------------------------------------------------------

def network_variant(module):
    from .tables_v14 import checkpoint_variant
    meta = {"feature_variant": getattr(module, "feature_variant", "v14.0")}
    if hasattr(module, "tables_v14_sha256"):
        meta["tables_v14_sha256"] = module.tables_v14_sha256
    return checkpoint_variant(meta)


def bind_variant(module, variant):
    from .tables_v14 import tables_sha256_for_variant
    if hasattr(module, "feature_variant") and network_variant(module) != variant:
        raise ValueError("V14 network feature_variant mismatch")
    module.feature_variant = variant
    module.tables_v14_sha256 = tables_sha256_for_variant(variant)
    return module


def require_same_variant(*modules):
    variants = {network_variant(m) for m in modules if m is not None}
    if len(variants) != 1:
        raise ValueError("V14 actor/critic/anchor feature_variant mismatch")
    return next(iter(variants))


class PPOAdapterV14(nn.Module):
    """V14 PPO Actor + Independent Lag=0 CTDE Critic Adapter.

    Holds `self.actor: PolicyV14` and `self.critic: CriticV14` with ZERO shared parameters and strict physical
    separation of Actor (`ACTOR_FLAT_LAYOUT`) and CTDE Critic (`CRITIC_FLAT_LAYOUT`) tensors.
    """

    feature_version = FEATURE_VERSION
    has_hold = True
    uses_prev_action = False

    def __init__(
        self,
        actor: PolicyV14 | None = None,
        critic: CriticV14 | None = None,
        *,
        d=M.D,
        ff=M.FF,
        d_fuse=M.D_FUSE,
        d_slow=M.D_SLOW,
        d_skip=M.D_SKIP,
        bg_sa=True,
        aux=False,
        d_c=D_C,
        actor_dims=None,
        critic_dims=None,
        input_delay=0,
        knowledge=None,
    ):
        super().__init__()
        self.actor = actor if actor is not None else PolicyV14(
            d=d, ff=ff, d_fuse=d_fuse, d_slow=d_slow, d_skip=d_skip, bg_sa=bg_sa, aux=aux, dims=actor_dims
        )
        self.critic = critic if critic is not None else CriticV14(d_c=d_c, dims=critic_dims)
        if critic is None:
            bind_variant(self.critic, network_variant(self.actor))
        bind_variant(self, require_same_variant(self.actor, self.critic))
        self.input_delay = int(input_delay)
        self.knowledge = knowledge
        self.actor_layout, self.actor_flat_dim = build_actor_layout(self.actor.cfg)
        self.critic_layout, self.critic_flat_dim = build_critic_layout(self.critic.cfg)

    @property
    def cfg(self):
        return self.actor.cfg

    def parameter_groups(self):
        """Return (actor_params, critic_params) — guaranteed 100% disjoint."""
        return list(self.actor.parameters()), list(self.critic.parameters())

    def pack_actor(self, x, extra=None, slow_evt=None):
        return pack_actor(x, extra=extra, slow_evt=slow_evt, layout=self.actor_layout)

    def unpack_actor(self, flat):
        return unpack_actor(flat, layout=self.actor_layout)

    def pack_critic(self, x_c, round_boundary=None):
        return pack_critic(x_c, round_boundary=round_boundary, layout=self.critic_layout)

    def unpack_critic(self, flat):
        return unpack_critic(flat, layout=self.critic_layout)

    # ---- Fast + Slow Dual Memory Unroll ----

    def unroll_fast_slow(
        self,
        trunk_seq,
        extra_seq,
        slow_in_seq,
        slow_evt_seq,
        h_fast0=None,
        h_slow0=None,
        round_done=None,
        match_done=None,
        *,
        batch_first=True,
        cuts=None,
    ):
        """Fast vectorized dual-memory unroll over chunks up to `chunk = 128`.

        Reset semantics (`done` style, matching PPO):
          - `round_done[..., t] == True` resets `h_fast` BEFORE step `t + 1` (does NOT reset `h_slow`!).
          - `match_done[..., t] == True` resets BOTH `h_fast` and `h_slow` BEFORE step `t + 1`!

        Args:
          trunk_seq:    [B, T, d] (or [T, B, d] if batch_first=False)
          extra_seq:    [B, T, EXTRA]
          slow_in_seq:  [B, T, d_slow]
          slow_evt_seq: [B, T] or [B, T, 1] bool/float
          h_fast0:      [B, d] or None
          h_slow0:      [B, d_slow] or None
          round_done:   optional [B, T] bool
          match_done:   optional [B, T] bool

        Returns:
          (h_fast_seq, h_fast_T, h_slow_seq, h_slow_T)
        """
        if batch_first:
            B, Tn, _ = trunk_seq.shape
            tr_tb = trunk_seq.transpose(0, 1)
            ex_tb = extra_seq.transpose(0, 1)
            si_tb = slow_in_seq.transpose(0, 1)
            se_tb = slow_evt_seq.transpose(0, 1)
            rd_tb = round_done.transpose(0, 1) if round_done is not None else None
            md_tb = match_done.transpose(0, 1) if match_done is not None else None
        else:
            Tn, B, _ = trunk_seq.shape
            tr_tb, ex_tb, si_tb, se_tb = trunk_seq, extra_seq, slow_in_seq, slow_evt_seq
            rd_tb, md_tb = round_done, match_done

        dev = trunk_seq.device
        if h_fast0 is None:
            h_fast0 = torch.zeros(B, self.actor.d, dtype=torch.float32, device=dev)
        if h_slow0 is None:
            h_slow0 = torch.zeros(B, self.actor.d_slow, dtype=torch.float32, device=dev)

        match_resets = None
        if md_tb is not None:
            match_resets = torch.zeros(Tn, B, dtype=torch.bool, device=dev)
            if Tn > 1:
                match_resets[1:] = md_tb[:-1].to(torch.bool)

        fast_resets = None
        if rd_tb is not None or md_tb is not None:
            fast_resets = torch.zeros(Tn, B, dtype=torch.bool, device=dev)
            if Tn > 1:
                if rd_tb is not None:
                    fast_resets[1:] |= rd_tb[:-1].to(torch.bool)
                if md_tb is not None:
                    fast_resets[1:] |= md_tb[:-1].to(torch.bool)

        gin = torch.cat((tr_tb, ex_tb.to(tr_tb.dtype)), -1)
        h_fast_tb, h_fast_T = gru_sequence(
            gin,
            h_fast0.float(),
            self.actor.gru_fast.weight_ih,
            self.actor.gru_fast.weight_hh,
            self.actor.gru_fast.bias_ih,
            self.actor.gru_fast.bias_hh,
            resets=fast_resets,
            cuts=cuts,
        )
        h_slow_tb, h_slow_T = slow_gru_sequence(
            si_tb,
            se_tb,
            h_slow0.float(),
            self.actor.gru_slow.weight_ih,
            self.actor.gru_slow.weight_hh,
            self.actor.gru_slow.bias_ih,
            self.actor.gru_slow.bias_hh,
            match_resets=match_resets,
        )
        if batch_first:
            return h_fast_tb.transpose(0, 1), h_fast_T, h_slow_tb.transpose(0, 1), h_slow_T
        return h_fast_tb, h_fast_T, h_slow_tb, h_slow_T

    # ---- Full Differentiable Actor & Critic Chunk Forwards ----

    def forward_actor_chunk(
        self,
        actor_flat_seq,
        h_fast0=None,
        h_slow0=None,
        *,
        round_done=None,
        match_done=None,
        batch_first=True,
        h_drop=None,
        cuts=None,
        bucket_cpu=False,
    ):
        """Full differentiable V14 Actor chunk forward from flat `[B, T, ACTOR_FLAT_DIM]` (or `[T, B, ...]`).

        Gradients flow through stems, slow_in_proj, gru_slow, slow_film_q, PE/PB attention, SwiGLU trunk,
        gru_fast, fusion, slow_film_fuse, and skip cleanly.
        """
        if isinstance(actor_flat_seq, dict):
            x_in = actor_flat_seq
            if batch_first:
                x = {k: v.transpose(0, 1).contiguous() for k, v in x_in.items()}
                rd = round_done.transpose(0, 1) if round_done is not None else None
                md = match_done.transpose(0, 1) if match_done is not None else None
            else:
                x = x_in
                rd, md = round_done, match_done
            Tn, B = x["self"].shape[:2]
            dev = x["self"].device
        else:
            t = torch.as_tensor(actor_flat_seq)
            if batch_first:
                t = t.transpose(0, 1).contiguous()
                rd = round_done.transpose(0, 1) if round_done is not None else None
                md = match_done.transpose(0, 1) if match_done is not None else None
            else:
                rd, md = round_done, match_done
            Tn, B = t.shape[:2]
            dev = t.device
            x = self.unpack_actor(t)

        round_resets = None
        if rd is not None:
            round_resets = torch.zeros(Tn, B, dtype=torch.bool, device=dev)
            if Tn > 1:
                round_resets[1:] = rd[:-1].to(torch.bool)
        match_resets = None
        if md is not None:
            match_resets = torch.zeros(Tn, B, dtype=torch.bool, device=dev)
            if Tn > 1:
                match_resets[1:] = md[:-1].to(torch.bool)

        feat, h_fT, h_sT, trunk, st = self.actor.forward_chunk(
            x,
            h_fast0=h_fast0,
            h_slow0=h_slow0,
            round_resets=round_resets,
            match_resets=match_resets,
            h_drop=h_drop,
            cuts=cuts,
            bucket_cpu=bucket_cpu,
        )
        if batch_first:
            return feat.transpose(0, 1), h_fT, h_sT, trunk.transpose(0, 1), st
        return feat, h_fT, h_sT, trunk, st

    def forward_critic_chunk(
        self,
        critic_flat_seq,
        h_c0=None,
        *,
        match_done=None,
        round_done=None,
        batch_first=True,
        cuts=None,
        bucket_cpu=False,
        amp_encoder=False,
    ):
        """Full differentiable independent lag=0 CTDE Critic chunk forward from `[B, T, CRITIC_FLAT_DIM]` or dict."""
        x_c = critic_flat_seq if isinstance(critic_flat_seq, dict) else self.unpack_critic(
            torch.as_tensor(critic_flat_seq)
        )
        return self.critic.forward_chunk(
            x_c,
            h_c0=h_c0,
            match_done=match_done,
            round_done=round_done,
            batch_first=batch_first,
            cuts=cuts,
            bucket_cpu=bucket_cpu,
            amp_encoder=amp_encoder,
        )

    # ---- Heads & Single-Step Helpers ----

    def ar_heads(self, feat, intent, d, chord, char_idx=None, *, allow_use_card=None):
        return self.actor.ar_heads(feat, intent, d, chord, char_idx=char_idx, allow_use_card=allow_use_card)

    def act(self, feat, face=1, *, temperature=1.0, greedy=False, rng_u=None, generator=None, char_idx=None, allow_use_card=None):
        return act_v14(
            self.actor,
            feat,
            face=face,
            temperature=temperature,
            greedy=greedy,
            rng_u=rng_u,
            generator=generator,
            char_idx=char_idx,
            allow_use_card=allow_use_card,
        )

    @torch.no_grad()
    def step_actor(self, actor_flat, h_fast=None, h_slow=None, face=1, *, temperature=1.0, greedy=False, rng_u=None):
        """Single actor step from flat [B, ACTOR_FLAT_DIM] -> (ego_or_batch, world_or_heads, ..., h_fast', h_slow')."""
        x = self.unpack_actor(torch.as_tensor(actor_flat))
        B = x["self"].shape[0]
        dev = x["self"].device
        if h_fast is None:
            h_fast = torch.zeros(B, self.actor.d, dtype=torch.float32, device=dev)
        if h_slow is None:
            h_slow = torch.zeros(B, self.actor.d_slow, dtype=torch.float32, device=dev)
        feat, h_f, h_s, _ = self.actor.forward_step(x, h_fast, h_slow)
        res = self.act(
            feat, face=face, temperature=temperature, greedy=greedy, rng_u=rng_u, char_idx=x["ids"][:, 2],
            allow_use_card=M.allow_use_card(x)
        )
        return res, h_f, h_s, feat

    def step_critic(self, critic_flat, h_c=None):
        """Single lag=0 CTDE critic step from flat [B, CRITIC_FLAT_DIM] -> (v_denorm, v_norm, h_c_next)."""
        x_c = self.unpack_critic(torch.as_tensor(critic_flat))
        return self.critic.step(x_c, h_c=h_c)


# ---- Checkpointing (arch="config_c" metadata) -----------------------------------------------------------------

def save_v14_checkpoint(path, actor, critic=None, *, config=None, extra=None):
    """Save V14 checkpoint with explicit `arch="config_c"` metadata (accepts PolicyV14 or PPOAdapterV14)."""
    if isinstance(actor, PPOAdapterV14):
        if critic is None:
            critic = actor.critic
        actor = actor.actor

    from .tables_v14 import checkpoint_variant, tables_sha256_for_variant
    cfg_out = dict(config or {})
    variant = require_same_variant(actor, critic)
    cfg_out.setdefault("feature_variant", variant)
    cfg_out.setdefault("tables_v14_sha256", tables_sha256_for_variant(variant))
    if checkpoint_variant(cfg_out) != variant or extra and "config" in extra:
        raise ValueError("cannot relabel V14 checkpoint semantics")
    cfg_out.setdefault("feature_version", FEATURE_VERSION)
    cfg_out.setdefault("arch", actor.cfg.get("arch", ARCH_NAME))
    cfg_out["v14"] = dict(actor.cfg)
    if critic is not None:
        cfg_out["critic_v14"] = dict(critic.cfg)

    payload = dict(
        version=FEATURE_VERSION,
        arch=actor.cfg.get("arch", ARCH_NAME),
        config=cfg_out,
        model=actor.state_dict(),
    )
    if critic is not None:
        payload["critic"] = critic.state_dict()
    if extra:
        payload.update(extra)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, p)
    return payload


def _policy_from_v14_cfg(v14_cfg, *, aux=None):
    c = dict(v14_cfg)
    dims = dict(
        groups=dict(c["groups"]),
        card_slot_dim=c["card_slot_dim"],
        card_global_dim=c["card_global_dim"],
        opp_profile_dim=c["opp_profile_dim"],
        obj_dim=c["obj_dim"],
        e_enemy=c["e_enemy"],
        e_back=c["e_back"],
        extra=c.get("extra", M.EXTRA),
        n_act=c["n_act"],
        n_card=c["n_card"],
        n_obj_act=c["n_obj_act"],
    )
    use_aux = bool(c.get("aux", True)) if aux is None else bool(aux)
    return PolicyV14(
        d=int(c.get("d", M.D)),
        ff=int(c.get("ff", M.FF)),
        d_fuse=int(c.get("d_fuse", M.D_FUSE)),
        d_slow=int(c.get("d_slow", M.D_SLOW)),
        d_skip=int(c.get("d_skip", M.D_SKIP)),
        bg_sa=bool(c.get("bg_sa", True)),
        aux=use_aux,
        film_rel=bool(c.get("film_rel", True)),
        dims=dims,
    )


def _critic_from_v14_cfg(c_cfg):
    c = dict(c_cfg)
    dims = dict(
        groups=dict(c["groups"]),
        card_slot_dim=c["card_slot_dim"],
        card_global_dim=c["card_global_dim"],
        opp_profile_dim=c["opp_profile_dim"],
        obj_dim=c["obj_dim"],
        e_enemy=c["e_enemy"],
        e_back=c["e_back"],
        n_act=c["n_act"],
        n_card=c["n_card"],
        n_obj_act=c["n_obj_act"],
    )
    return CriticV14(d_c=int(c.get("d_c", D_C)), dims=dims, popart_beta=float(c.get("popart_beta", 1e-2)))


def load_v14_checkpoint(
    path_or_ck,
    *,
    map_location="cpu",
    load_critic=False,
    aux=None,
    as_adapter=False,
    strict=True,
):
    """Load V14 checkpoint saved by `save_v14_checkpoint`.

    - `as_adapter=True`: returns `(PPOAdapterV14, ck)` (loading critic weights when present, or fresh CriticV14).
    - `load_critic=True` (and `as_adapter=False`): returns `(PolicyV14, CriticV14 | None, ck)`.
    - Default (`load_critic=False, as_adapter=False`): returns `(PolicyV14, ck)`.
    """
    ck = path_or_ck if isinstance(path_or_ck, dict) else torch.load(
        path_or_ck, map_location=map_location, weights_only=True
    )
    cfg = ck.get("config") or {}
    from .tables_v14 import checkpoint_variant
    variant = checkpoint_variant(cfg)
    v14_cfg = cfg.get("v14") or ck.get("v14")
    if v14_cfg is None:
        raise ValueError("checkpoint is missing config['v14'] metadata")

    actor = _policy_from_v14_cfg(v14_cfg, aux=aux)
    state = dict(ck.get("model") or ck.get("model_state_dict"))
    if aux is False:
        # Filter out training-only aux weights when loading into an aux=False actor
        state = {
            k: v for k, v in state.items()
            if not (k.startswith("aux.") or k.startswith("h_bullet.") or k.startswith("aux_card_"))
        }
    for cb_key in ("char_bias_intent", "char_bias_dir", "char_bias_chord"):
        if cb_key not in state:
            state[cb_key] = getattr(actor, cb_key).clone()
    actor.load_state_dict(state, strict=strict)
    bind_variant(actor, variant)

    critic = None
    if load_critic or as_adapter:
        c_cfg = cfg.get("critic_v14")
        if c_cfg is not None:
            critic = _critic_from_v14_cfg(c_cfg)
            if "critic" in ck and ck["critic"] is not None:
                critic.load_state_dict(ck["critic"], strict=strict)
        elif as_adapter:
            critic = CriticV14()

    if critic is not None:
        bind_variant(critic, variant)
    if as_adapter:
        adapter = PPOAdapterV14(
            actor=actor,
            critic=critic,
            input_delay=int(cfg.get("input_delay", 0)),
            knowledge=cfg.get("knowledge_version"),
        )
        return adapter, ck
    if load_critic:
        return actor, critic, ck
    return actor, ck
