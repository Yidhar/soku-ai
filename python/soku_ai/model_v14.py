"""V14 Actor Backbone — Config C (v14_architecture_spec.md).

Architecture summary (Config C: ~3.82M live params, ~1.94 ms p50 1-thread CPU traced LiveStepV14):
  Widths       D = 320, FF = 640, D_FUSE = 320, D_EN = 160, D_ATT = 128, D_BG = 128,
               D_SLOW = 64, D_SKIP = 64, EXTRA = 32 (all AlignedLinear dims multiples of 32 for AMX/bf16).
  Stems        Self(128), Opp(128), Rel(64), Pend(32), Weather(64), OppProfile(48 -> 32),
               CardSlotMLP: shared Linear(CARD_SLOT_DIM + emb_card -> 32) -> LN -> SiLU -> Linear(32 -> 32)
               over all 10 hand slots (5 mine + 5 opp), pooled as
               [my0 (32), mean(my1..4) (32), op0 (32), mean(op1..4) (32), card_global (16)] -> 64.
  Weather      Relative Weather FiLM (clear weather = exact identity); weather_ref cached in LiveStepV14
               (zero redundant stem evaluation per live frame).
  Dual Memory  - h_slow (d_slow = 64): match-persistent (reset ONLY on match_done), branchless event-gated
                 GRU(slow_in, h_slow) via torch.where(evt, h_cand, h_slow), zero-initialized LN-FiLM into
                 both Query and Fusion.
               - h_fast (d = 320): 60Hz tactical GRU(320 + EXTRA -> 320), reset on round_done.
  Objects      - Enemy PE (24 tokens): -> 160 -> 1-layer SA (128, 4h) -> CA from Query (128, 4h, masked)
                 + masked MaxPool with learned ca_empty / mp_empty, both LayerNorm'd.
               - Background PB (32 tokens, Config C = bgMP + bgSA): -> 128 -> 1-layer SA (128, 2h)
                 -> CA from Query (128, 2h, masked) + masked MaxPool with learned bg_empty / bg_mp_empty,
                 both LayerNorm'd.
  Threat Skip  Clean bounded skip = LN(skip_in(cat(LN(enemy_ca), LN(enemy_mp)))) of dim D_SKIP = 64.
               ZERO exploding skip_gate/skip_proj, ZERO frozen h_bullet in live forward!
               Fed directly into ALL action heads (intent, dir, chord, use_d, skill_bc, AND hold).
  Trunk        cat(query, enemy_ca, enemy_mp, back_ca, back_mp) -> Linear(896 -> 320) -> 2x pre-LN SwiGLU(320, 640)
               with relative Weather FiLM.
  Fusion       cat(h_fast, trunk) -> Linear(640 -> 320) -> pre-LN residual MLP(320) + h_slow LN-FiLM.
  Action Heads Unambiguous 1-to-1 categorical heads (all reading cat(fuse_out [320], skip [64]) = 384):
               - h_intent(9):   0=Direct, 1..4/8=Skill, 5=UseCard (bit5 exclusive!), 6=66, 7=44
               - h_dir(9):      active on intent=0 and intent=5 (conditioned on is_use_card)
               - h_chord(12):   Sp-free chords for intent=0 (conditioned on feat, dir)
               - h_use_d(2):    {Sp (0x20), D+Sp (0x28)} for intent=5 (conditioned on feat, dir)
               - h_skill_bc(2): {B (0x02), C (0x04)} for skill intents (conditioned on feat, intent)
               - h_hold(4):     {1,2,3,4} frames for intent=0 (conditioned on feat, dir, chord; incl. skip!)
  Aux Heads    Training-only (aux=True, COMPLETELY STRIPPED in LiveStepV14):
               h_bullet(4), aux_opp8(12), aux_opp15(12), aux_risk20(3), aux_hp60(1), aux_card_legality(10 x 3).
  LiveStepV14  torch.jit.trace + freeze ready, zero Critic / h_bullet / aux_* parameters, cached weather_ref,
               unified categorical temperature scaling shared identically with PPOAdapterV14.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .neural_layers import AlignedLinear, SwiGLU, _al, _onehot, extra_lag, film_mod, gru_sequence, stem

# ---- Architecture constants (Config C) ------------------------------------------------------------------------

FEATURE_VERSION = 14
ARCH_NAME = "config_c"

ALIGN = 32
D = 320
FF = 640
D_FUSE = 320
D_EN = 160
D_ATT = 128
D_BG = 128
D_SLOW = 64
D_SKIP = 64
EXTRA = 32

EXTRA_K0 = 16
EXTRA_LAG = 25
EXTRA_LAG_HI = 26
LAG_SCALE = 8.0
K_MAX = 8

N_HAND_SLOTS = 10      # 5 mine (0..4) + 5 opponent (5..9)
N_MY_SLOTS = 5
D_CARD_SLOT_H = 32

STEMS = dict(self=128, opp=128, rel=64, card=64, pend=32, opp_profile=32, weather=64)
QUERY_STEMS = ("self", "opp", "rel", "card", "pend", "opp_profile")
EMB = dict(act=16, char=16, obj_act=12, card=8, w_active=16, w_disp=12)

AUX = dict(
    opp8=12, opp15=12, risk20=3, hp60=1,
    combo_continue=2, combo_finish=5, combo_return=1, oki_value=2, cancel_branch=9,
)
N_BULLET = 4
N_CARD_LEG = 3         # per-slot binary logits: (affordable, legal_now, used_target)

WEATHER_NONE_ID = 22   # SokuLib 21 Clear + 1

# The action ABI must be present. Never guess a head layout on import failure.
from .v14_action import (
    N_INTENT, N_DIR, N_CHORD, N_USE_D, N_SKILL_BC, N_HOLD, DIRECT_INTENT,
    USE_CARD_INTENT, SKILL_INTENTS, DASH_INTENTS, CHORDS_V14, USE_D_BITS, SKILL_BC_BITS,
)

# Total uniform draws needed for Gumbel-max sampling across all 6 categorical heads:
# intent(9) + dir(9) + chord(12) + use_d(2) + skill_bc(2) + hold(4) = 38.
U_DIM_V14 = N_INTENT + N_DIR + N_CHORD + N_USE_D + N_SKILL_BC + N_HOLD


def allow_use_card(x):
    """Economic legality only, from the exact actor observation (step or sequence).

    The five own slots keep slot_valid under Mountain Vapor. The affordable
    column already accounts for visible Cloudy, EXT cost and the free coin.
    Never use usable_now, action, hitstop, or a hidden/critic-only weather ID.
    """
    from .assemble_v14 import CARD_STATIC_DIM, pend_slot_col
    own = x["card_slots"][..., :N_MY_SLOTS, :]
    valid = own[..., CARD_STATIC_DIM] > .5
    affordable = own[..., 0, CARD_STATIC_DIM + 2] > .5
    vapor = own[..., 0, -2] > .5  # mv_masked, NOT usable_now
    # Unused/hidden slots are zero in both assemblers. K4..8 follow the
    # extended K one-hot, so a fixed stride over the whole block is wrong.
    cols = [pend_slot_col(j) + 9 + 4 for j in range(K_MAX)]
    cycling = (x["pend"][..., cols] > .5).any(dim=-1)
    return valid.any(dim=-1) & (affordable | vapor | cycling)


def mask_use_card(logits, allowed):
    """Apply before temperature/Gumbel; feature-only BC callers retain raw logits."""
    if allowed is None:
        return logits
    card = logits[..., USE_CARD_INTENT].masked_fill(~allowed, -torch.inf)
    return torch.cat((logits[..., :USE_CARD_INTENT], card.unsqueeze(-1),
                      logits[..., USE_CARD_INTENT + 1:]), -1)


def load_table_sizes():
    """A missing or damaged V14 table must stop loading, never select a previous ABI."""
    from . import tables_v14 as T14
    return int(T14.N_ACT), int(T14.N_CARD), int(T14.N_OBJ_ACT)


def get_actor_dims(overrides=None):
    """Read the V14 observation contract directly; never fall back to guessed sizes."""
    from . import assemble_v14 as A14
    n_act, n_card, n_obj_act = load_table_sizes()
    groups = {k: int(A14.GROUP_DIMS[k]) for k in ("self", "opp", "rel", "pend", "weather", "opp_profile")}
    out = dict(
        groups=groups,
        card_slot_dim=int(A14.CARD_SLOT_DIM),
        card_global_dim=int(A14.CARD_GLOBAL_DIM),
        opp_profile_dim=int(A14.OPP_PROFILE_DIM),
        obj_dim=int(A14.OBJ_DIM),
        e_enemy=int(A14.E_ENEMY),
        e_back=int(A14.E_BACK),
        extra=int(A14.EXTRA),
        n_act=n_act,
        n_card=n_card,
        n_obj_act=n_obj_act,
    )
    if overrides:
        if "groups" in overrides:
            g_ov = dict(out["groups"])
            g_ov.update({k: int(v) for k, v in overrides["groups"].items()})
            out["groups"] = g_ov
        for k, v in overrides.items():
            if k != "groups":
                out[k] = int(v)
        if "opp_profile_dim" in overrides:
            out["groups"]["opp_profile"] = int(overrides["opp_profile_dim"])
        elif "groups" in overrides and "opp_profile" in overrides["groups"]:
            out["opp_profile_dim"] = int(overrides["groups"]["opp_profile"])
    return out


# ---- Building blocks ------------------------------------------------------------------------------------------

class V14Heads(NamedTuple):
    """Autoregressive V14 head logits."""
    intent: torch.Tensor     # [..., 9]
    dir: torch.Tensor        # [..., 9]
    chord: torch.Tensor      # [..., 12]
    use_d: torch.Tensor      # [..., 2]
    skill_bc: torch.Tensor   # [..., 2]
    hold: torch.Tensor       # [..., 4]


class MHA(nn.Module):
    """Multi-head attention over a boolean key mask (True = real token).
    Supports fused QKV projection for self-attention (`self_attn=True`) to cut CPU matmul dispatch overhead.
    Rows with no real tokens return exact zeros (finite backward everywhere).
    """

    def __init__(self, d_q, d_kv, d_att, heads, d_out, *, self_attn=False):
        super().__init__()
        self.h = int(heads)
        self.dh = int(d_att) // self.h
        self.self_attn = bool(self_attn)
        if self.self_attn:
            assert d_q == d_kv
            self.qkv = AlignedLinear(d_q, 3 * d_att)
        else:
            self.q = AlignedLinear(d_q, d_att)
            self.kv = AlignedLinear(d_kv, 2 * d_att)
        self.o = AlignedLinear(d_att, d_out)

    def forward(self, q, kv, mask):
        B, L, _ = kv.shape
        Lq = q.shape[1]
        if self.self_attn:
            qkv = self.qkv(q).view(B, L, 3, self.h, self.dh)
            qh = qkv[:, :, 0].transpose(1, 2).contiguous()
            k = qkv[:, :, 1].transpose(1, 2).contiguous()
            v = qkv[:, :, 2].transpose(1, 2).contiguous()
        else:
            qh = self.q(q).view(B, Lq, self.h, self.dh).transpose(1, 2).contiguous()
            kv_p = self.kv(kv).view(B, L, 2, self.h, self.dh)
            k = kv_p[:, :, 0].transpose(1, 2).contiguous()
            v = kv_p[:, :, 1].transpose(1, 2).contiguous()
        any_ = mask.any(1)
        m = mask | ~any_[:, None]
        att = F.scaled_dot_product_attention(qh, k, v, attn_mask=m[:, None, None, :])
        out = self.o(att.transpose(1, 2).reshape(B, Lq, -1))
        return out * any_[:, None, None].to(out.dtype)


class CardSlotMLP(nn.Module):
    """Shared per-slot MLP over all 10 hand slots (5 mine + 5 opp) + structured pooling into 64 dims.

    Per-slot input: cat(card_slots [N, 10, slot_dim], card_emb [N, 10, emb_dim])
                    -> Linear -> LN -> SiLU -> Linear(32 -> 32).
    Pooled vector:  [my0 (32), mean(my1..4) (32), op0 (32), mean(op1..4) (32), card_global (16)] = 144
                    -> Linear(144 -> 64) -> LN -> SiLU.
    """

    def __init__(self, slot_dim, emb_dim, global_dim, d_slot=D_CARD_SLOT_H, d_out=STEMS["card"]):
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.emb_dim = int(emb_dim)
        self.global_dim = int(global_dim)
        self.d_slot = int(d_slot)
        self.d_out = int(d_out)
        self.slot_mlp = nn.Sequential(
            AlignedLinear(self.slot_dim + self.emb_dim, self.d_slot),
            nn.LayerNorm(self.d_slot),
            nn.SiLU(),
            AlignedLinear(self.d_slot, self.d_slot),
        )
        self.pool_proj = stem(4 * self.d_slot + self.global_dim, self.d_out)

    def forward(self, card_slots, card_embs, card_global):
        slot_h = self.slot_mlp(torch.cat((card_slots, card_embs), -1))     # [N, 10, 32]
        my0 = slot_h[:, 0]
        my_rest = slot_h[:, 1:5].mean(1)
        op0 = slot_h[:, 5]
        op_rest = slot_h[:, 6:10].mean(1)
        pooled = torch.cat((my0, my_rest, op0, op_rest, card_global), -1)  # [N, 4*32 + global_dim]
        return self.pool_proj(pooled), slot_h


def _masked_maxpool(tokens, mask, empty_vec):
    """Finite-safe masked max-pool over dim=1 (avoids 0 * -inf NaN gradients when a row is all-empty)."""
    has = mask.any(1)
    # Post-LN / post-SiLU tokens are O(1); -1e4 is strictly below any real value and finite in fp32 & bf16.
    mp = tokens.masked_fill(~mask[..., None], -1e4).amax(1)
    return torch.where(has[:, None], mp, empty_vec.to(mp.dtype).expand_as(mp))


def slow_gru_sequence(slow_in, slow_evt, h0, weight_ih, weight_hh, bias_ih, bias_hh, match_resets=None):
    """Branchless event-gated slow GRU unroll over a chunk [T, B, D_SLOW].

    Input projection is hoisted into a single [T*B, D_SLOW] GEMM.
    At step t:
      - If match_resets is provided and match_resets[t, b] is True, h[b] is zeroed BEFORE step t.
      - h_cand = GRUCell(slow_in[t], h)
      - h = where(slow_evt[t], h_cand, h)
    Returns (h_seq [T, B, H], h_T [B, H]) in fp32.
    """
    Tn, B, _ = slow_in.shape
    H = h0.shape[-1]
    h = h0.float()
    if Tn == 0:
        return slow_in.new_zeros((0, B, H), dtype=torch.float32), h
    w_ih = weight_ih.float()
    w_hh = weight_hh.float()
    b_ih = bias_ih.float()
    b_hh = bias_hh.float()
    gi = F.linear(slow_in.reshape(Tn * B, -1).float(), w_ih, b_ih).view(Tn, B, 3 * H)
    evt = (slow_evt.reshape(Tn, B).float() > 0.5).unsqueeze(-1)
    outs = []
    for t in range(Tn):
        if match_resets is not None:
            h = h * (~match_resets[t]).to(h.dtype).unsqueeze(-1)
        gh = F.linear(h, w_hh, b_hh)
        i_r, i_z, i_n = gi[t].chunk(3, -1)
        h_r, h_z, h_n = gh.chunk(3, -1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h_cand = n + z * (h - n)
        h = torch.where(evt[t], h_cand, h)
        outs.append(h)
    return torch.stack(outs, 0), h


# ---- Actor Backbone: PolicyV14 (Config C) ---------------------------------------------------------------------

class PolicyV14(nn.Module):
    """V14 Actor Backbone (Config C: d=320, ff=640, d_fuse=320, bgMP+bgSA, CardSlotMLP, h_fast+h_slow).

    Strictly fair actor inputs ONLY — rejects any CTDE-only `'priv'` key immediately.
    Contains ZERO critic parameters (CriticV14 is an independent module in ppo_v14.py).
    Training-only aux heads (`aux`, `h_bullet`, `aux_card_feat`, `aux_card_legality`) are omitted when `aux=False`
    and stripped completely inside `LiveStepV14`.
    """

    feature_version = FEATURE_VERSION

    def __init__(
        self,
        d=D,
        ff=FF,
        d_fuse=D_FUSE,
        d_slow=D_SLOW,
        d_skip=D_SKIP,
        bg_sa=True,
        aux=True,
        film_rel=True,
        dims=None,
    ):
        super().__init__()
        dm = get_actor_dims(dims)
        g = dm["groups"]
        self.d = int(d)
        self.ff = int(ff)
        self.d_fuse = int(d_fuse)
        self.d_slow = int(d_slow)
        self.d_skip = int(d_skip)
        self.f_dim = self.d_fuse
        self.head_dim = self.d_fuse + self.d_skip
        self.bg_sa_enabled = bool(bg_sa)
        self.film_rel = bool(film_rel)
        self.extra_dim = int(dm["extra"])
        self.gru_in = self.d + self.extra_dim

        self.cfg = dict(
            version=FEATURE_VERSION,
            arch=ARCH_NAME if bg_sa else "config_b",
            d=self.d,
            ff=self.ff,
            d_fuse=self.d_fuse,
            d_en=D_EN,
            d_att=D_ATT,
            d_bg=D_BG,
            d_slow=self.d_slow,
            d_skip=self.d_skip,
            extra=self.extra_dim,
            bg_sa=self.bg_sa_enabled,
            aux=bool(aux),
            film_rel=self.film_rel,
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
        )

        # ---- Embeddings (padding_idx = 0) ----
        self.act_emb = nn.Embedding(dm["n_act"], EMB["act"], padding_idx=0)
        self.char_emb = nn.Embedding(21, EMB["char"], padding_idx=0)
        self.obj_emb = nn.Embedding(dm["n_obj_act"], EMB["obj_act"], padding_idx=0)
        self.card_emb = nn.Embedding(dm["n_card"], EMB["card"], padding_idx=0)
        self.wa_emb = nn.Embedding(24, EMB["w_active"], padding_idx=0)
        self.wd_emb = nn.Embedding(24, EMB["w_disp"], padding_idx=0)

        # ---- Base Stems ----
        self.s_self = stem(g["self"] + EMB["act"] + EMB["char"], STEMS["self"])
        self.s_opp = stem(g["opp"] + EMB["act"] + EMB["char"], STEMS["opp"])
        self.s_rel = stem(g["rel"], STEMS["rel"])
        self.s_card = CardSlotMLP(
            dm["card_slot_dim"], EMB["card"], dm["card_global_dim"], d_slot=D_CARD_SLOT_H, d_out=STEMS["card"]
        )
        self.s_pend = stem(g["pend"], STEMS["pend"])
        self.s_opp_profile = stem(dm["opp_profile_dim"], STEMS["opp_profile"])
        self.s_weather = stem(g["weather"] + EMB["w_active"] + EMB["w_disp"], STEMS["weather"])

        # ---- Query & Weather FiLM ----
        q_in = sum(STEMS[k] for k in QUERY_STEMS)
        self.query = nn.Sequential(AlignedLinear(q_in, self.d), nn.LayerNorm(self.d), nn.SiLU())
        self.film = AlignedLinear(STEMS["weather"], 3 * 2 * self.d, bias=not self.film_rel)
        nn.init.zeros_(self.film.lin.weight)
        if self.film.lin.bias is not None:
            nn.init.zeros_(self.film.lin.bias)

        # ---- Slow Memory (match-persistent, branchless event-gated, zero-init LN-FiLM) ----
        self.slow_in_proj = stem(self.d + STEMS["opp_profile"], self.d_slow)
        self.gru_slow = nn.GRUCell(self.d_slow, self.d_slow)
        self.slow_ln = nn.LayerNorm(self.d_slow)
        self.slow_film_q = AlignedLinear(self.d_slow, 2 * self.d)
        self.slow_film_fuse = AlignedLinear(self.d_slow, 2 * self.d_fuse)
        for mod in (self.slow_film_q, self.slow_film_fuse):
            nn.init.zeros_(mod.lin.weight)
            nn.init.zeros_(mod.lin.bias)

        # ---- Object Encoders: Enemy PE (SA + CA + MP) & Background PB (Config C: SA + CA + MP) ----
        self.en_in = stem(dm["obj_dim"] + EMB["obj_act"], D_EN)
        self.en_sa = MHA(D_EN, D_EN, D_ATT, 4, D_EN, self_attn=True)
        self.en_sa_norm = nn.LayerNorm(D_EN)
        self.en_ca = MHA(self.d, D_EN, D_ATT, 4, D_EN, self_attn=False)
        self.ca_empty = nn.Parameter(torch.zeros(D_EN))
        self.mp_empty = nn.Parameter(torch.zeros(D_EN))

        self.bg_in = stem(dm["obj_dim"] + EMB["obj_act"], D_BG)
        if self.bg_sa_enabled:
            self.bg_sa = MHA(D_BG, D_BG, D_ATT, 2, D_BG, self_attn=True)
            self.bg_sa_norm = nn.LayerNorm(D_BG)
        else:
            self.bg_sa = None
            self.bg_sa_norm = None
        self.bg_ca = MHA(self.d, D_BG, D_ATT, 2, D_BG, self_attn=False)
        self.bg_empty = nn.Parameter(torch.zeros(D_BG))
        self.bg_mp_empty = nn.Parameter(torch.zeros(D_BG))

        self.ln_ca = nn.LayerNorm(D_EN)
        self.ln_mp = nn.LayerNorm(D_EN)
        self.ln_bc = nn.LayerNorm(D_BG)
        self.ln_bmp = nn.LayerNorm(D_BG)

        # ---- Clean Threat Skip (bounded LN(skip_in(cat(LN(ca), LN(mp)))) -> ALL action heads) ----
        self.skip_in = AlignedLinear(2 * D_EN, self.d_skip)
        self.skip_ln = nn.LayerNorm(self.d_skip)

        # ---- Trunk (2x pre-LN SwiGLU with relative Weather FiLM) ----
        self.trunk_in = AlignedLinear(self.d + 2 * D_EN + 2 * D_BG, self.d)
        self.blocks = nn.ModuleList([SwiGLU(self.d, self.ff) for _ in range(2)])

        # ---- Fast Tactical GRU (round-reset, 60Hz) & Fusion (D_FUSE = 320) ----
        self.gru_fast = nn.GRUCell(self.gru_in, self.d)
        self.fuse_in = AlignedLinear(2 * self.d, self.d_fuse)
        self.fuse_norm = nn.LayerNorm(self.d_fuse)
        self.fuse = nn.Sequential(
            AlignedLinear(self.d_fuse, self.d_fuse),
            nn.SiLU(),
            AlignedLinear(self.d_fuse, self.d_fuse),
        )

        # ---- Unambiguous V14 Action Heads (all reading feat = cat(core [320], skip [64]) = 384) ----
        f = self.head_dim
        self.h_intent = AlignedLinear(f, N_INTENT)
        self.h_dir = AlignedLinear(f + 1, N_DIR)     # +1 = is_use_card indicator (intent == 5)
        self.h_chord = nn.Sequential(
            AlignedLinear(f + N_DIR, 128),
            nn.SiLU(),
            AlignedLinear(128, N_CHORD),
        )
        self.h_use_d = nn.Sequential(
            AlignedLinear(f + N_DIR, 64),
            nn.SiLU(),
            AlignedLinear(64, N_USE_D),
        )
        self.h_skill_bc = nn.Sequential(
            AlignedLinear(f + N_INTENT, 64),
            nn.SiLU(),
            AlignedLinear(64, N_SKILL_BC),
        )
        self.h_hold = nn.Sequential(
            AlignedLinear(f + N_DIR + N_CHORD, 128),
            nn.SiLU(),
            AlignedLinear(128, N_HOLD),
        )

        # Action bitmask LUTs (non-persistent buffers for trace-safe branchless bit conversion)
        self.register_buffer("_chord_lut", torch.tensor(CHORDS_V14, dtype=torch.long), persistent=False)
        self.register_buffer("_use_d_lut", torch.tensor(USE_D_BITS, dtype=torch.long), persistent=False)
        self.register_buffer("_skill_bc_lut", torch.tensor(SKILL_BC_BITS, dtype=torch.long), persistent=False)

        # Persistent per-character calibration bias buffers (P1-6):
        # Indexed by `ids[:, 2]` (0 = pad -> strictly 0 bias; 1..20 = chars 0..19).
        self.register_buffer("char_bias_intent", torch.zeros(21, N_INTENT, dtype=torch.float32))
        self.register_buffer("char_bias_dir", torch.zeros(21, N_DIR, dtype=torch.float32))
        self.register_buffer("char_bias_chord", torch.zeros(21, N_CHORD, dtype=torch.float32))

        # Optional cached weather_ref buffer (activated explicitly via freeze_weather_ref / LiveStepV14)
        self.register_buffer("_weather_ref_buf", torch.empty(0), persistent=False)
        self._weather_ref_cached = False

        # ---- Training-Only Auxiliary Heads (stripped completely in LiveStepV14) ----
        if aux:
            self.aux = nn.ModuleDict({
                k: nn.Sequential(AlignedLinear(self.d_fuse, 128), nn.SiLU(), AlignedLinear(128, n))
                for k, n in AUX.items()
            })
            self.h_bullet = nn.Sequential(
                AlignedLinear(2 * D_EN, 128),
                nn.SiLU(),
                AlignedLinear(128, N_BULLET),
            )
            self.aux_card_feat = AlignedLinear(self.d_fuse, 32)
            self.aux_card_legality = nn.Sequential(
                AlignedLinear(D_CARD_SLOT_H + 32, 64),
                nn.SiLU(),
                AlignedLinear(64, N_CARD_LEG),
            )
        else:
            self.aux = None
            self.h_bullet = None
            self.aux_card_feat = None
            self.aux_card_legality = None

    def train(self, mode: bool = True):
        if mode:
            self._weather_ref_cached = False
        return super().train(mode)

    # ---- Weather Reference Caching ----

    def compute_weather_ref(self, like):
        """s_weather of the clear reference (all-zero weather vector, both ids WEATHER_NONE_ID) [1, 64]."""
        ids = torch.full((1,), WEATHER_NONE_ID, dtype=torch.long, device=like.device)
        z = torch.zeros(1, self.cfg["groups"]["weather"], dtype=like.dtype, device=like.device)
        return self.s_weather(torch.cat((z, self.wa_emb(ids).to(like.dtype), self.wd_emb(ids).to(like.dtype)), -1))

    @torch.no_grad()
    def freeze_weather_ref(self, device=None, dtype=torch.float32):
        """Precompute and cache clear-weather stem output for inference (auto-invalidated on .train(True))."""
        dev = device if device is not None else next(self.parameters()).device
        like = torch.empty(1, device=dev, dtype=dtype)
        ref = self.compute_weather_ref(like).detach().clone()
        self._weather_ref_buf = ref
        self._weather_ref_cached = True
        return ref

    def film_input(self, sw, weather=None, weather_ids=None, weather_ref=None):
        """Relative weather FiLM input: s_weather(w) - s_weather(clear), exact 0 on clear frames."""
        if not self.film_rel:
            return sw
        if weather_ref is not None:
            ref = weather_ref.to(dtype=sw.dtype, device=sw.device)
        elif self._weather_ref_cached and self._weather_ref_buf.numel() > 0:
            ref = self._weather_ref_buf.to(dtype=sw.dtype, device=sw.device)
        else:
            ref = self.compute_weather_ref(sw).to(sw.dtype)
        d = sw - ref
        if weather is not None and weather_ids is not None:
            clear = (weather == 0).all(-1) & (weather_ids == WEATHER_NONE_ID).all(-1)
            d = d.masked_fill(clear[:, None], 0.0)
        return d

    # ---- Stems & Dual-Memory Encoding ----

    def stems(self, x):
        """Compute actor-fair base stems. Rejects any CTDE `'priv'` / `'c_priv'` key immediately."""
        if "priv" in x or "c_priv" in x:
            raise ValueError("CTDE-only 'priv'/'c_priv' tensor must NEVER enter PolicyV14 actor inputs!")
        ids = x["ids"]
        sa = torch.cat((x["self"], self.act_emb(ids[:, 0]), self.char_emb(ids[:, 2])), -1)
        so = torch.cat((x["opp"], self.act_emb(ids[:, 1]), self.char_emb(ids[:, 3])), -1)
        sc, slot_h = self.s_card(x["card_slots"], self.card_emb(x["card_idx"]), x["card_global"])
        sw = torch.cat((x["weather"], self.wa_emb(x["weather_ids"][:, 0]), self.wd_emb(x["weather_ids"][:, 1])), -1)
        return dict(
            self=self.s_self(sa),
            opp=self.s_opp(so),
            rel=self.s_rel(x["rel"]),
            card=sc,
            card_slots_h=slot_h,
            pend=self.s_pend(x["pend"]),
            opp_profile=self.s_opp_profile(x["opp_profile"]),
            weather=self.s_weather(sw),
        )

    def query_and_slow_input(self, st):
        """Return (q_base [N, d], slow_in [N, d_slow]) before slow-memory & weather FiLM."""
        q_base = self.query(torch.cat([st[k] for k in QUERY_STEMS], -1))
        slow_in = self.slow_in_proj(torch.cat((q_base, st["opp_profile"]), -1))
        return q_base, slow_in

    def step_slow(self, slow_in, h_slow, slow_evt):
        """100% branchless single-step slow memory update for live & trace."""
        evt = (slow_evt.reshape(-1, 1).float() > 0.5)
        h_s = h_slow.float()
        h_cand = self.gru_slow(slow_in.float(), h_s)
        return torch.where(evt, h_cand, h_s)

    def _pool_enemy(self, raw, action, em, q):
        et = self.en_in(torch.cat((raw, self.obj_emb(action)), -1))
        et = self.en_sa_norm(et + self.en_sa(et, et, em))
        ca = self.en_ca(q[:, None], et, em)[:, 0]
        ca = torch.where(em.any(1)[:, None], ca, self.ca_empty.to(ca.dtype).expand_as(ca))
        return ca, _masked_maxpool(et, em, self.mp_empty)

    def _pool_background(self, raw, action, bm, q):
        bt = self.bg_in(torch.cat((raw, self.obj_emb(action)), -1))
        if self.bg_sa is not None:
            bt = self.bg_sa_norm(bt + self.bg_sa(bt, bt, bm))
        bc = self.bg_ca(q[:, None], bt, bm)[:, 0]
        bc = torch.where(bm.any(1)[:, None], bc, self.bg_empty.to(bc.dtype).expand_as(bc))
        return bc, _masked_maxpool(bt, bm, self.bg_mp_empty)

    def encode_from_stems(self, x, st, q_base, h_slow, *, weather_ref=None, bucket_cpu=False):
        """Run Weather FiLM + Slow LN-FiLM -> Enemy PE + Background PB -> Clean Skip -> Trunk."""
        film = self.film(
            self.film_input(st["weather"], x["weather"], x["weather_ids"], weather_ref=weather_ref)
        ).view(-1, 3, 2, self.d)

        sq_g, sq_b = self.slow_film_q(self.slow_ln(h_slow.to(q_base.dtype))).chunk(2, -1)
        q = film_mod(q_base, sq_g, sq_b)
        q = film_mod(q, film[:, 0, 0], film[:, 0, 1])

        # CPU PPO may group frames by object occupancy. No recurrence, card
        # masks, attention inputs or reductions are shared across frames.
        if bucket_cpu:
            from .v14_pool_cpu import pool_pair
            ca, mp = pool_pair(self._pool_enemy, x["obj_e"], x["obj_e_act"], x["obj_e_mask"], q)
            bc, bmp = pool_pair(self._pool_background, x["obj_b"], x["obj_b_act"], x["obj_b_mask"], q)
        else:
            ca, mp = self._pool_enemy(x["obj_e"], x["obj_e_act"], x["obj_e_mask"], q)
            bc, bmp = self._pool_background(x["obj_b"], x["obj_b_act"], x["obj_b_mask"], q)
        ca = self.ln_ca(ca)
        mp = self.ln_mp(mp)
        bc = self.ln_bc(bc)
        bmp = self.ln_bmp(bmp)

        # Clean Threat Skip: LN(skip_in(cat(LN(ca), LN(mp)))) — ZERO skip_gate/skip_proj, ZERO h_bullet!
        enemy = torch.cat((ca, mp), -1)
        skip = self.skip_ln(self.skip_in(enemy))

        # Trunk: 2x pre-LN SwiGLU with relative Weather FiLM
        h = self.trunk_in(torch.cat((q, ca, mp, bc, bmp), -1))
        for i, blk in enumerate(self.blocks):
            if getattr(self,"_cpu_projected",False):
                # Scope AMX to two wide GEMMs per block, never to the GRUs,
                # calibration, probability heads, residual arithmetic or Adam.
                # No autocast region outlives a projection (or an optimizer step).
                from .fast_gru import cpu_autocast
                norm=blk.norm(h.float())
                with cpu_autocast(True):
                    projected=blk.w12(norm)
                a,b=projected.float().chunk(2,-1)
                hidden=F.silu(a)*b
                with cpu_autocast(True):
                    projection=blk.w3(hidden)
                block=h+projection.float()
            else:
                block=blk(h)
            h = film_mod(block, film[:, i + 1, 0], film[:, i + 1, 1])

        st["enemy"] = enemy
        st["skip"] = skip
        return h, st

    def fuse_features(self, h_fast, trunk, h_slow, skip):
        """Fusion (D_FUSE = 320) + h_slow LN-FiLM + skip concat -> feat [..., D_FUSE + D_SKIP = 384]."""
        z = self.fuse_in(torch.cat((h_fast.to(trunk.dtype), trunk), -1))
        z = z + self.fuse(self.fuse_norm(z))
        sf_g, sf_b = self.slow_film_fuse(self.slow_ln(h_slow.to(z.dtype))).chunk(2, -1)
        core = film_mod(z, sf_g, sf_b)
        sk = skip.reshape(*core.shape[:-1], self.d_skip).to(core.dtype)
        return torch.cat((core, sk), -1)

    def advance_memory(self, x, h_fast, h_slow, *, weather_ref=None):
        """Always advance both recurrent states, including every locked macro frame."""
        st = self.stems(x)
        q_base, slow_in = self.query_and_slow_input(st)
        h_slow_next = self.step_slow(slow_in, h_slow, x["slow_evt"])
        trunk, st = self.encode_from_stems(x, st, q_base, h_slow_next, weather_ref=weather_ref)
        gin = torch.cat((trunk, x["extra"].to(trunk.dtype)), -1)
        h_fast_next = self.gru_fast(gin.float(), h_fast.float())
        return trunk, h_fast_next, h_slow_next, st

    def forward_step(self, x, h_fast, h_slow, *, weather_ref=None):
        """Single-step forward [B, ...]: returns (feat [B, 384], h_fast_next [B, 320], h_slow_next [B, 64], st)."""
        trunk,h_fast_next,h_slow_next,st=self.advance_memory(x,h_fast,h_slow,weather_ref=weather_ref)
        feat = self.fuse_features(h_fast_next, trunk, h_slow_next, st["skip"])
        return feat, h_fast_next, h_slow_next, st

    def forward_chunk(
        self,
        x,
        h_fast0=None,
        h_slow0=None,
        *,
        round_resets=None,
        match_resets=None,
        h_drop=None,
        cuts=None,
        bucket_cpu=False,
    ):
        """Sequence forward over chunk [T, B, ...].

        round_resets: optional bool [T, B] — True at t zeroes h_fast BEFORE step t (h_slow persists!).
        match_resets: optional bool [T, B] — True at t zeroes BOTH h_fast and h_slow BEFORE step t.
        h_drop:       optional bool [B]    — zeroes h_fast entering fusion (BC dropout regularization).
        cuts:         optional host ints of fast reset positions (CUDA cuDNN segment cuts).

        Returns (feat [T, B, 384], h_fast_T [B, 320], h_slow_T [B, 64], trunk [T, B, 320], st).
        """
        Tn, B = x["self"].shape[:2]
        dev = x["self"].device
        if h_fast0 is None:
            h_fast0 = torch.zeros(B, self.d, dtype=torch.float32, device=dev)
        if h_slow0 is None:
            h_slow0 = torch.zeros(B, self.d_slow, dtype=torch.float32, device=dev)

        flat = {k: v.reshape(Tn * B, *v.shape[2:]) for k, v in x.items()}
        st = self.stems(flat)
        q_base, slow_in_flat = self.query_and_slow_input(st)
        slow_in = slow_in_flat.view(Tn, B, self.d_slow)

        slow_evt = x["slow_evt"]
        scan=slow_gru_sequence
        if getattr(self,"_cpu_sparse",False):
            from .v14_sparse_cpu import event_gru
            scan=event_gru
        h_slow_seq, h_slow_T = scan(
            slow_in,
            slow_evt,
            h_slow0.float(),
            self.gru_slow.weight_ih,
            self.gru_slow.weight_hh,
            self.gru_slow.bias_ih,
            self.gru_slow.bias_hh,
            match_resets=match_resets,
        )

        trunk_flat, st = self.encode_from_stems(flat, st, q_base, h_slow_seq.reshape(Tn * B, self.d_slow),
                                               bucket_cpu=bucket_cpu)
        trunk = trunk_flat.view(Tn, B, self.d)
        gin = torch.cat((trunk, x["extra"].to(trunk.dtype)), -1)

        if round_resets is not None and match_resets is not None:
            fast_resets = round_resets | match_resets
        elif match_resets is not None:
            fast_resets = match_resets
        else:
            fast_resets = round_resets

        h_fast_seq, h_fast_T = gru_sequence(
            gin,
            h_fast0.float(),
            self.gru_fast.weight_ih,
            self.gru_fast.weight_hh,
            self.gru_fast.bias_ih,
            self.gru_fast.bias_hh,
            resets=fast_resets,
            cuts=cuts,
        )

        hh = h_fast_seq
        if h_drop is not None:
            hh = h_fast_seq * (~h_drop).to(h_fast_seq.dtype)[None, :, None]
        st["enemy"] = st["enemy"].view(Tn, B, -1)
        st["skip"] = st["skip"].view(Tn, B, self.d_skip)
        st["card_slots_h"] = st["card_slots_h"].view(Tn, B, N_HAND_SLOTS, D_CARD_SLOT_H)
        feat = self.fuse_features(hh, trunk, h_slow_seq, st["skip"])
        st["h_slow_seq"] = h_slow_seq
        st["h_fast_seq"] = h_fast_seq
        st["slow_in"] = slow_in
        return feat, h_fast_T, h_slow_T, trunk, st

    # ---- Action Heads (ALL conditioned on skip via feat = cat(core [320], skip [64])) ----

    @staticmethod
    def _char_bias(buf: torch.Tensor, char_idx, like: torch.Tensor) -> torch.Tensor:
        cid = char_idx.long().clamp(0, buf.shape[0] - 1)
        return F.embedding(cid, buf).to(like.dtype)

    def intent_logits(self, feat, char_idx=None):
        out = self.h_intent(feat)
        if char_idx is not None:
            out = out + self._char_bias(self.char_bias_intent, char_idx, out)
        return out

    def dir_logits(self, feat, intent=None, char_idx=None):
        if intent is None:
            is_card = feat.new_zeros((*feat.shape[:-1], 1))
        else:
            is_card = (intent == USE_CARD_INTENT).to(feat.dtype).unsqueeze(-1)
        out = self.h_dir(torch.cat((feat, is_card), -1))
        if char_idx is not None:
            out = out + self._char_bias(self.char_bias_dir, char_idx, out)
        return out

    def chord_logits(self, feat, d, char_idx=None):
        out = self.h_chord(torch.cat((feat, _onehot(d, N_DIR, feat.dtype)), -1))
        if char_idx is not None:
            out = out + self._char_bias(self.char_bias_chord, char_idx, out)
        return out

    def use_d_logits(self, feat, d):
        return self.h_use_d(torch.cat((feat, _onehot(d, N_DIR, feat.dtype)), -1))

    def skill_bc_logits(self, feat, intent):
        return self.h_skill_bc(torch.cat((feat, _onehot(intent, N_INTENT, feat.dtype)), -1))

    def hold_logits(self, feat, d, chord):
        return self.h_hold(torch.cat((feat, _onehot(d, N_DIR, feat.dtype), _onehot(chord, N_CHORD, feat.dtype)), -1))

    def ar_heads(self, feat, intent, d, chord, char_idx=None, *, allow_use_card=None):
        """Teacher-forced V14Heads(intent, dir, chord, use_d, skill_bc, hold) along stored action prefix."""
        intent_l = intent.long()
        d_l = d.long()
        chord_l = chord.long()
        needs_dir = (intent_l == DIRECT_INTENT) | (intent_l == USE_CARD_INTENT)
        d_eff = torch.where(needs_dir, d_l.clamp(0, N_DIR - 1), torch.zeros_like(d_l))
        c_eff = torch.where(intent_l == DIRECT_INTENT, chord_l.clamp(0, N_CHORD - 1), torch.zeros_like(chord_l))
        return V14Heads(
            intent=mask_use_card(self.intent_logits(feat, char_idx=char_idx), allow_use_card),
            dir=self.dir_logits(feat, intent_l, char_idx=char_idx),
            chord=self.chord_logits(feat, d_eff, char_idx=char_idx),
            use_d=self.use_d_logits(feat, d_eff),
            skill_bc=self.skill_bc_logits(feat, intent_l),
            hold=self.hold_logits(feat, d_eff, c_eff),
        )

    # ---- Training-Only Auxiliary Heads ----

    def bullet_logits(self, enemy):
        if self.h_bullet is None:
            raise RuntimeError("h_bullet is disabled (aux=False)")
        return self.h_bullet(enemy)

    def card_legality_logits(self, slot_h, feat=None):
        """Per-slot card legality/affordability/use logits [..., 10, 3] (training-only)."""
        if self.aux_card_legality is None:
            raise RuntimeError("aux_card_legality is disabled (aux=False)")
        if feat is None:
            ctx = slot_h.new_zeros((*slot_h.shape[:-2], 1, 32)).expand(*slot_h.shape[:-1], 32)
        else:
            core = feat[..., :self.d_fuse]
            ctx = self.aux_card_feat(core).reshape(*slot_h.shape[:-2], 1, 32).expand(*slot_h.shape[:-1], 32)
        return self.aux_card_legality(torch.cat((slot_h, ctx.to(slot_h.dtype)), -1))

    def aux_logits(self, feat, slot_h=None):
        """Training-only aux head outputs (opp8, opp15, risk20, hp60, and optional card_legality)."""
        if self.aux is None:
            return {}
        core = feat[..., :self.d_fuse]
        out = {k: m(core) for k, m in self.aux.items()}
        if slot_h is not None and self.aux_card_legality is not None:
            out["card_legality"] = self.card_legality_logits(slot_h, feat)
        return out

    # ---- Unified Sampling ----

    @torch.no_grad()
    def sample(self, feat, temperature=1.0, *, greedy=False, rng_u=None, generator=None, char_idx=None, allow_use_card=None):
        """Sample V14 action using the unified temperature-scaled categorical sampler shared with LiveStepV14."""
        if rng_u is None:
            rng_u = torch.rand(feat.shape[0], U_DIM_V14, device=feat.device, generator=generator)
        temp = torch.as_tensor(float(temperature), dtype=torch.float32, device=feat.device)
        return gumbel_sample_v14(self, feat, rng_u, temp, greedy=greedy, char_idx=char_idx, allow_use_card=allow_use_card)


# ---- Unified Temperature-Scaled Categorical Sampling ----------------------------------------------------------

def gumbel_sample_v14(net, feat, rng_u, temperature, *, greedy=False, char_idx=None, return_heads=False, allow_use_card=None):
    """Unified temperature-scaled categorical sampling shared by PolicyV14, LiveStepV14, and PPOAdapterV14.

    Every single head (intent, dir, chord, use_d, skill_bc, hold) is categorical and scaled identically by
    `logits / temperature` (no Bernoulli mismatch!).

    Args:
      net:         PolicyV14 or LiveActorCoreV14
      feat:        [B, D_FUSE + D_SKIP]
      rng_u:       [B, U_DIM_V14=38] uniform random draws in (0, 1)
      temperature: scalar tensor or float > 0 (ignored when greedy=True)
      greedy:      bool (Python static flag; argmax without Gumbel noise when True)
      char_idx:    optional [B] int64 character embedding index (`ids[:, 2]`, 0=pad, 1..20=chars 0..19)

    Returns 7-tuple of int64 [B] tensors:
      (intent, d, chord, use_d, skill_bc, hold, bits)
    where `bits` is the exact 6-bit button bitmask:
      - intent=0:         CHORDS_V14[chord] (bit5 NEVER set)
      - intent=5:         USE_D_BITS[use_d] ({0x20, 0x28}, bit5 ALWAYS set)
      - intent in skills: SKILL_BC_BITS[skill_bc] ({0x02, 0x04})
      - intent in 6,7:    0
    """
    il = mask_use_card(net.intent_logits(feat, char_idx=char_idx).float(), allow_use_card)
    if greedy:
        intent = il.argmax(-1)
        dl = net.dir_logits(feat, intent, char_idx=char_idx).float()
        d_raw = dl.argmax(-1)
        cl = net.chord_logits(feat, d_raw, char_idx=char_idx).float()
        chord_raw = cl.argmax(-1)
        ul = net.use_d_logits(feat, d_raw).float()
        use_d_raw = ul.argmax(-1)
        sl = net.skill_bc_logits(feat, intent).float()
        skill_bc_raw = sl.argmax(-1)
        hl = net.hold_logits(feat, d_raw, chord_raw).float()
        hold_raw = hl.argmax(-1)
    else:
        g = -torch.log(-torch.log(rng_u.float().clamp(1e-7, 1.0 - 1e-7)))
        inv_t = 1.0 / torch.as_tensor(temperature, dtype=torch.float32, device=feat.device).clamp(min=1e-4)

        o = 0
        il = il * inv_t
        intent = (il + g[:, o:o + N_INTENT]).argmax(-1)
        o += N_INTENT

        dl = net.dir_logits(feat, intent, char_idx=char_idx).float() * inv_t
        d_raw = (dl + g[:, o:o + N_DIR]).argmax(-1)
        o += N_DIR

        # A training sampler may reuse the *unscaled* conditional logits. For
        # unused fields use exactly the canonical ar_heads prefix. Changing an
        # unused direction never changes an emitted key.
        if return_heads:
            if greedy or not isinstance(temperature,(int,float)) or temperature!=1.:
                raise ValueError("training head reuse requires temperature 1")
            d_raw=torch.where((intent==DIRECT_INTENT)|(intent==USE_CARD_INTENT),d_raw,torch.zeros_like(d_raw))
        cl = net.chord_logits(feat, d_raw, char_idx=char_idx).float() * inv_t
        chord_raw = (cl + g[:, o:o + N_CHORD]).argmax(-1)
        o += N_CHORD

        ul = net.use_d_logits(feat, d_raw).float() * inv_t
        use_d_raw = (ul + g[:, o:o + N_USE_D]).argmax(-1)
        o += N_USE_D

        sl = net.skill_bc_logits(feat, intent).float() * inv_t
        skill_bc_raw = (sl + g[:, o:o + N_SKILL_BC]).argmax(-1)
        o += N_SKILL_BC

        if return_heads:
            chord_raw=torch.where(intent==DIRECT_INTENT,chord_raw,torch.zeros_like(chord_raw))
        hl = net.hold_logits(feat, d_raw, chord_raw).float() * inv_t
        hold_raw = (hl + g[:, o:o + N_HOLD]).argmax(-1)

    is_direct = intent == DIRECT_INTENT
    is_card = intent == USE_CARD_INTENT
    is_skill = (intent == 1) | (intent == 2) | (intent == 3) | (intent == 4) | (intent == 8)
    needs_dir = is_direct | is_card

    z = torch.zeros_like(intent)
    d = torch.where(needs_dir, d_raw, z)
    chord = torch.where(is_direct, chord_raw, z)
    use_d = torch.where(is_card, use_d_raw, z)
    skill_bc = torch.where(is_skill, skill_bc_raw, z)
    hold = torch.where(is_direct, hold_raw, z)

    bits_direct = net._chord_lut[chord]
    bits_card = net._use_d_lut[use_d]
    bits_skill = net._skill_bc_lut[skill_bc]
    bits = torch.where(is_direct, bits_direct, torch.where(is_card, bits_card, torch.where(is_skill, bits_skill, z)))
    if return_heads:
        if greedy:
            raise ValueError("training heads require sampled actions")
        return (intent,d,chord,use_d,skill_bc,hold,bits),V14Heads(il,dl,cl,ul,sl,hl)
    return intent, d, chord, use_d, skill_bc, hold, bits


# ---- Stripped Live Inference Wrapper (LiveStepV14) ------------------------------------------------------------

LIVE_KEYS_V14 = (
    "self", "opp", "rel", "card_slots", "card_global", "pend", "weather", "opp_profile",
    "ids", "card_idx", "weather_ids",
    "obj_e", "obj_e_act", "obj_e_mask",
    "obj_b", "obj_b_act", "obj_b_mask",
    "extra", "slow_evt",
)

# Explicit whitelist of live inference submodules/parameters (guarantees ZERO Critic / h_bullet / aux_* in LiveStepV14).
_LIVE_SUBMODULES = (
    "act_emb", "char_emb", "obj_emb", "card_emb", "wa_emb", "wd_emb",
    "s_self", "s_opp", "s_rel", "s_card", "s_pend", "s_opp_profile", "s_weather",
    "query", "film",
    "slow_in_proj", "gru_slow", "slow_ln", "slow_film_q", "slow_film_fuse",
    "en_in", "en_sa", "en_sa_norm", "en_ca",
    "bg_in", "bg_sa", "bg_sa_norm", "bg_ca",
    "ln_ca", "ln_mp", "ln_bc", "ln_bmp",
    "skip_in", "skip_ln",
    "trunk_in", "blocks",
    "gru_fast", "fuse_in", "fuse_norm", "fuse",
    "h_intent", "h_dir", "h_chord", "h_use_d", "h_skill_bc", "h_hold",
)
_LIVE_PARAMS = ("ca_empty", "mp_empty", "bg_empty", "bg_mp_empty")


def _compact_linear(mod: nn.Module) -> nn.Module:
    """Recursively convert AlignedLinear -> exact unpadded nn.Linear for batch-1 CPU fp32 LiveStepV14.

    Padded input columns always multiply 0.0 and padded output rows are always sliced off, so this
    transformation is 100% mathematically identical while eliminating all runtime F.pad & slice ops.
    """
    import copy

    def _to_linear(ch: AlignedLinear) -> nn.Linear:
        lin = nn.Linear(ch.n_in, ch.n_out, bias=(ch.lin.bias is not None))
        with torch.no_grad():
            lin.weight.copy_(ch.lin.weight[:ch.n_out, :ch.n_in])
            if ch.lin.bias is not None:
                lin.bias.copy_(ch.lin.bias[:ch.n_out])
        return lin

    if isinstance(mod, AlignedLinear):
        return _to_linear(mod)

    c = copy.deepcopy(mod)

    def _replace(m):
        for name, ch in list(m.named_children()):
            if isinstance(ch, AlignedLinear):
                setattr(m, name, _to_linear(ch))
            else:
                _replace(ch)

    _replace(c)
    return c


class _LiveActorCoreV14(nn.Module):
    """Inference-only view of PolicyV14 holding ONLY compacted live actor submodules + cached weather_ref buffer.

    - Contains ZERO Critic, ZERO h_bullet, ZERO aux, and ZERO aux_card_legality parameters.
    - Strips dead zero-padding from AlignedLinear layers (eliminating runtime F.pad/slice ops on CPU).
    - Fuses all 6 action head `feat` projections into ONE GEMM + exact weight-column lookups (bit-identical math).
    """

    def __init__(self, net: PolicyV14):
        super().__init__()
        if not isinstance(net, PolicyV14) and hasattr(net, "actor") and isinstance(net.actor, PolicyV14):
            net = net.actor
        self.d = net.d
        self.d_fuse = net.d_fuse
        self.d_slow = net.d_slow
        self.d_skip = net.d_skip
        self.head_dim = net.head_dim
        self.film_rel = net.film_rel
        self.cfg = dict(net.cfg, aux=False)

        _HEAD_NAMES = {"h_intent", "h_dir", "h_chord", "h_use_d", "h_skill_bc", "h_hold", "slow_film_q", "slow_film_fuse"}
        for name in _LIVE_SUBMODULES:
            if name in _HEAD_NAMES:
                continue
            mod = getattr(net, name, None)
            if mod is not None:
                setattr(self, name, _compact_linear(mod))
            else:
                setattr(self, name, None)
        for name in _LIVE_PARAMS:
            setattr(self, name, nn.Parameter(getattr(net, name).detach().clone()))

        # Fuse slow_film_q (64 -> 2*d) and slow_film_fuse (64 -> 2*d_fuse) into 1 GEMM (computed once from slow_ln(h_slow))
        with torch.no_grad():
            sfq_w = net.slow_film_q.lin.weight[:2 * self.d, :self.d_slow]
            sfq_b = net.slow_film_q.lin.bias[:2 * self.d]
            sff_w = net.slow_film_fuse.lin.weight[:2 * self.d_fuse, :self.d_slow]
            sff_b = net.slow_film_fuse.lin.bias[:2 * self.d_fuse]
            self.slow_film_both = nn.Linear(self.d_slow, 2 * self.d + 2 * self.d_fuse, bias=True)
            self.slow_film_both.weight.copy_(torch.cat((sfq_w, sff_w), dim=0))
            self.slow_film_both.bias.copy_(torch.cat((sfq_b, sff_b), dim=0))

        # Fuse all 6 head first-layer feat projections [head_dim -> 9+9+128+64+64+128 = 402] into 1 GEMM!
        f = self.head_dim
        with torch.no_grad():
            wi = net.h_intent.lin.weight[:N_INTENT, :f]
            bi = net.h_intent.lin.bias[:N_INTENT]

            wd_all = net.h_dir.lin.weight[:N_DIR, :f + 1]
            wd_f, wd_card = wd_all[:, :f], wd_all[:, f]
            bd = net.h_dir.lin.bias[:N_DIR]

            wc0 = net.h_chord[0].lin.weight[:128, :f + N_DIR]
            wc_f, wc_d = wc0[:, :f], wc0[:, f:f + N_DIR]
            bc0 = net.h_chord[0].lin.bias[:128]

            wu0 = net.h_use_d[0].lin.weight[:64, :f + N_DIR]
            wu_f, wu_d = wu0[:, :f], wu0[:, f:f + N_DIR]
            bu0 = net.h_use_d[0].lin.bias[:64]

            ws0 = net.h_skill_bc[0].lin.weight[:64, :f + N_INTENT]
            ws_f, ws_i = ws0[:, :f], ws0[:, f:f + N_INTENT]
            bs0 = net.h_skill_bc[0].lin.bias[:64]

            wh0 = net.h_hold[0].lin.weight[:128, :f + N_DIR + N_CHORD]
            wh_f, wh_d, wh_c = wh0[:, :f], wh0[:, f:f + N_DIR], wh0[:, f + N_DIR:f + N_DIR + N_CHORD]
            bh0 = net.h_hold[0].lin.bias[:128]

            total_out = N_INTENT + N_DIR + 128 + 64 + 64 + 128
            self.heads_feat = nn.Linear(f, total_out, bias=True)
            self.heads_feat.weight.copy_(torch.cat((wi, wd_f, wc_f, wu_f, ws_f, wh_f), dim=0))
            self.heads_feat.bias.copy_(torch.cat((bi, bd, bc0, bu0, bs0, bh0), dim=0))

            # Exact lookup tables for one-hot conditioned columns (transpose to [n_cls, hid] for F.embedding)
            self.h_dir_card_w = nn.Parameter(wd_card.clone())
            self.h_chord_d_w = nn.Parameter(wc_d.t().contiguous().clone())
            self.h_use_d_d_w = nn.Parameter(wu_d.t().contiguous().clone())
            self.h_skill_i_w = nn.Parameter(ws_i.t().contiguous().clone())
            self.h_hold_d_w = nn.Parameter(wh_d.t().contiguous().clone())
            self.h_hold_c_w = nn.Parameter(wh_c.t().contiguous().clone())

            # Second layers of each head MLP (unpadded exact nn.Linear)
            self.h_chord_out = _compact_linear(net.h_chord[2])
            self.h_use_d_out = _compact_linear(net.h_use_d[2])
            self.h_skill_bc_out = _compact_linear(net.h_skill_bc[2])
            self.h_hold_out = _compact_linear(net.h_hold[2])

        self.register_buffer("_chord_lut", net._chord_lut.clone(), persistent=False)
        self.register_buffer("_use_d_lut", net._use_d_lut.clone(), persistent=False)
        self.register_buffer("_skill_bc_lut", net._skill_bc_lut.clone(), persistent=False)

        # Fused per-character calibration bias table [21, 9+9+12=30] for single-lookup live overhead (~0.001ms)
        with torch.no_grad():
            cb_i = net.char_bias_intent.detach().float().clone()
            cb_d = net.char_bias_dir.detach().float().clone()
            cb_c = net.char_bias_chord.detach().float().clone()
            cb_i[0].zero_()
            cb_d[0].zero_()
            cb_c[0].zero_()
            cb_all = torch.cat((cb_i, cb_d, cb_c), dim=-1).contiguous()
        self.register_buffer("char_bias_all", cb_all, persistent=False)

        with torch.no_grad():
            like = next(net.parameters())
            wref = net.compute_weather_ref(like).detach().clone()
        self.register_buffer("weather_ref_buf", wref, persistent=False)

    def sample_fused(self, feat, rng_u, temperature, *, greedy=False, char_idx=None, allow_use_card=None):
        """Fused 1-GEMM head evaluation + unified temperature-scaled categorical sampling (exact match to gumbel_sample_v14)."""
        packed = self.heads_feat(feat)
        il, dl_base, hc_base, hu_base, hs_base, hh_base = packed.split(
            (N_INTENT, N_DIR, 128, 64, 64, 128), dim=-1
        )
        if char_idx is not None:
            cb = F.embedding(char_idx.long().clamp(0, 20), self.char_bias_all).to(il.dtype)
            cb_i, cb_d, cb_c = cb.split((N_INTENT, N_DIR, N_CHORD), dim=-1)
            il = il + cb_i
            dl_base = dl_base + cb_d
        else:
            cb_c = None

        il = mask_use_card(il, allow_use_card)
        if greedy:
            intent = il.float().argmax(-1)
            is_card = intent == USE_CARD_INTENT
            dl = dl_base + is_card.to(dl_base.dtype).unsqueeze(-1) * self.h_dir_card_w
            d_raw = dl.float().argmax(-1)
            cl = self.h_chord_out(F.silu(hc_base + F.embedding(d_raw, self.h_chord_d_w)))
            if cb_c is not None:
                cl = cl + cb_c
            chord_raw = cl.float().argmax(-1)
            ul = self.h_use_d_out(F.silu(hu_base + F.embedding(d_raw, self.h_use_d_d_w)))
            use_d_raw = ul.float().argmax(-1)
            sl = self.h_skill_bc_out(F.silu(hs_base + F.embedding(intent, self.h_skill_i_w)))
            skill_bc_raw = sl.float().argmax(-1)
            hl = self.h_hold_out(
                F.silu(hh_base + F.embedding(d_raw, self.h_hold_d_w) + F.embedding(chord_raw, self.h_hold_c_w))
            )
            hold_raw = hl.float().argmax(-1)
        else:
            g = -torch.log(-torch.log(rng_u.float().clamp(1e-7, 1.0 - 1e-7)))
            inv_t = 1.0 / temperature.float().clamp(min=1e-4)

            o = 0
            intent = (il.float() * inv_t + g[:, o:o + N_INTENT]).argmax(-1)
            o += N_INTENT

            is_card = intent == USE_CARD_INTENT
            dl = dl_base + is_card.to(dl_base.dtype).unsqueeze(-1) * self.h_dir_card_w
            d_raw = (dl.float() * inv_t + g[:, o:o + N_DIR]).argmax(-1)
            o += N_DIR

            cl = self.h_chord_out(F.silu(hc_base + F.embedding(d_raw, self.h_chord_d_w)))
            if cb_c is not None:
                cl = cl + cb_c
            chord_raw = (cl.float() * inv_t + g[:, o:o + N_CHORD]).argmax(-1)
            o += N_CHORD

            ul = self.h_use_d_out(F.silu(hu_base + F.embedding(d_raw, self.h_use_d_d_w)))
            use_d_raw = (ul.float() * inv_t + g[:, o:o + N_USE_D]).argmax(-1)
            o += N_USE_D

            sl = self.h_skill_bc_out(F.silu(hs_base + F.embedding(intent, self.h_skill_i_w)))
            skill_bc_raw = (sl.float() * inv_t + g[:, o:o + N_SKILL_BC]).argmax(-1)
            o += N_SKILL_BC

            hl = self.h_hold_out(
                F.silu(hh_base + F.embedding(d_raw, self.h_hold_d_w) + F.embedding(chord_raw, self.h_hold_c_w))
            )
            hold_raw = (hl.float() * inv_t + g[:, o:o + N_HOLD]).argmax(-1)

        is_direct = intent == DIRECT_INTENT
        is_card_m = intent == USE_CARD_INTENT
        is_skill = (intent == 1) | (intent == 2) | (intent == 3) | (intent == 4) | (intent == 8)
        needs_dir = is_direct | is_card_m

        z = torch.zeros_like(intent)
        d = torch.where(needs_dir, d_raw, z)
        chord = torch.where(is_direct, chord_raw, z)
        use_d = torch.where(is_card_m, use_d_raw, z)
        skill_bc = torch.where(is_skill, skill_bc_raw, z)
        hold = torch.where(is_direct, hold_raw, z)

        bits = torch.where(
            is_direct,
            self._chord_lut[chord],
            torch.where(is_card_m, self._use_d_lut[use_d], torch.where(is_skill, self._skill_bc_lut[skill_bc], z)),
        )
        return intent, d, chord, use_d, skill_bc, hold, bits

    def forward_feat(self, x, h_fast, h_slow):
        ids = x["ids"]
        s_self = self.s_self(torch.cat((x["self"], self.act_emb(ids[:, 0]), self.char_emb(ids[:, 2])), -1))
        s_opp = self.s_opp(torch.cat((x["opp"], self.act_emb(ids[:, 1]), self.char_emb(ids[:, 3])), -1))
        s_rel = self.s_rel(x["rel"])
        s_card, _ = self.s_card(x["card_slots"], self.card_emb(x["card_idx"]), x["card_global"])
        s_pend = self.s_pend(x["pend"])
        s_op = self.s_opp_profile(x["opp_profile"])
        sw = self.s_weather(
            torch.cat((x["weather"], self.wa_emb(x["weather_ids"][:, 0]), self.wd_emb(x["weather_ids"][:, 1])), -1)
        )

        q_base = self.query(torch.cat((s_self, s_opp, s_rel, s_card, s_pend, s_op), -1))
        slow_in = self.slow_in_proj(torch.cat((q_base, s_op), -1))

        # Branchless event-gated slow memory update
        evt = x["slow_evt"].reshape(-1, 1).float() > 0.5
        h_s = h_slow.float()
        h_cand = self.gru_slow(slow_in.float(), h_s)
        h_slow_next = torch.where(evt, h_cand, h_s)

        # Cached relative Weather FiLM (ZERO redundant s_weather evaluation!)
        if self.film_rel:
            w_diff = sw - self.weather_ref_buf.to(sw.dtype)
            clear = (x["weather"] == 0).all(-1) & (x["weather_ids"] == WEATHER_NONE_ID).all(-1)
            w_diff = w_diff.masked_fill(clear[:, None], 0.0)
        else:
            w_diff = sw
        film = self.film(w_diff).view(-1, 3, 2, self.d)

        # Single LN + fused slow FiLM for both Query and Fusion
        sf_all = self.slow_film_both(self.slow_ln(h_slow_next.to(q_base.dtype)))
        sq_g, sq_b, sf_g, sf_b = sf_all.split((self.d, self.d, self.d_fuse, self.d_fuse), dim=-1)
        q = film_mod(q_base, sq_g, sq_b)
        q = film_mod(q, film[:, 0, 0], film[:, 0, 1])

        # Enemy PE (SA + CA + MP)
        em = x["obj_e_mask"]
        et = self.en_in(torch.cat((x["obj_e"], self.obj_emb(x["obj_e_act"])), -1))
        et = self.en_sa_norm(et + self.en_sa(et, et, em))
        has_e = em.any(1)
        ca = self.en_ca(q[:, None], et, em)[:, 0]
        ca = torch.where(has_e[:, None], ca, self.ca_empty.to(ca.dtype))
        mp = _masked_maxpool(et, em, self.mp_empty)
        ca = self.ln_ca(ca)
        mp = self.ln_mp(mp)

        # Background PB (Config C: SA + CA + MP)
        bm = x["obj_b_mask"]
        bt = self.bg_in(torch.cat((x["obj_b"], self.obj_emb(x["obj_b_act"])), -1))
        if self.bg_sa is not None:
            bt = self.bg_sa_norm(bt + self.bg_sa(bt, bt, bm))
        has_b = bm.any(1)
        bc = self.bg_ca(q[:, None], bt, bm)[:, 0]
        bc = torch.where(has_b[:, None], bc, self.bg_empty.to(bc.dtype))
        bmp = _masked_maxpool(bt, bm, self.bg_mp_empty)
        bc = self.ln_bc(bc)
        bmp = self.ln_bmp(bmp)

        skip = self.skip_ln(self.skip_in(torch.cat((ca, mp), -1)))

        h = self.trunk_in(torch.cat((q, ca, mp, bc, bmp), -1))
        for i, blk in enumerate(self.blocks):
            h = film_mod(blk(h), film[:, i + 1, 0], film[:, i + 1, 1])

        h_fast_next = self.gru_fast(torch.cat((h, x["extra"].to(h.dtype)), -1).float(), h_fast.float())

        z = self.fuse_in(torch.cat((h_fast_next.to(h.dtype), h), -1))
        z = z + self.fuse(self.fuse_norm(z))
        core = film_mod(z, sf_g, sf_b)
        feat = torch.cat((core, skip.to(core.dtype)), -1)
        return feat, h_fast_next, h_slow_next


class LiveStepV14(nn.Module):
    """Single-graph trace/freeze-ready live decision module for V14 Config C.

    - Strips ALL training-only aux heads (`aux`, `h_bullet`, `aux_card_legality`) and Critic completely.
    - Uses cached `weather_ref_buf` (no double `s_weather` evaluation).
    - 100% branchless slow memory update (`torch.where`).
    - Unified temperature-scaled categorical sampling (`gumbel_sample_v14`).

    Forward signature:
      - `flat_input=False` (default): `(*vals_in_LIVE_KEYS_V14_order, h_fast, h_slow, temperature, rng_u)`
      - `flat_input=True`:            `(flat_actor, h_fast, h_slow, temperature, rng_u)`
    Returns:
      `(action_tuple, h_fast_next, h_slow_next)`
      where `action_tuple = (intent, d, chord, use_d, skill_bc, hold, bits)`.
    """

    def __init__(self, net: PolicyV14, *, flat_input=False, greedy=False):
        super().__init__()
        self.actor = _LiveActorCoreV14(net)
        self.flat_input = bool(flat_input)
        self.greedy = bool(greedy)
        if self.flat_input:
            from .ppo_v14 import build_actor_layout
            self._layout, self._flat_dim = build_actor_layout(net.cfg)
        else:
            self._layout, self._flat_dim = None, 0

    def _unpack_flat(self, flat):
        out = {}
        o = 0
        B = flat.shape[0]
        for name, shape, kind in self._layout:
            n = 1
            for s in shape:
                n *= s
            v = flat[:, o:o + n].reshape(B, *shape)
            o += n
            if kind == "i":
                v = torch.round(v.float()).long()
            elif kind == "b":
                v = v > 0.5
            out[name] = v
        return out

    def forward(self, *args):
        if self.flat_input:
            flat, h_fast, h_slow, temperature, rng_u = args
            x = self._unpack_flat(flat)
        else:
            vals = args[:-4]
            h_fast, h_slow, temperature, rng_u = args[-4:]
            x = dict(zip(LIVE_KEYS_V14, vals))
        feat, h_fast_next, h_slow_next = self.actor.forward_feat(x, h_fast, h_slow)
        action = self.actor.sample_fused(feat, rng_u, temperature, greedy=self.greedy,
                                         char_idx=x["ids"][:, 2], allow_use_card=allow_use_card(x))
        return action, h_fast_next, h_slow_next


def dummy_actor_inputs(net: PolicyV14, batch=1, *, device="cpu", dtype=torch.float32, n_enemy=None, n_back=None):
    """Build valid zero/synthetic actor input dict matching `net.cfg` (for tracing, warming, or testing)."""
    cfg = net.cfg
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
        pend=torch.zeros(batch, g["pend"], dtype=dtype, device=dev),
        weather=torch.zeros(batch, g["weather"], dtype=dtype, device=dev),
        opp_profile=torch.zeros(batch, cfg["opp_profile_dim"], dtype=dtype, device=dev),
        ids=torch.zeros(batch, 4, dtype=torch.long, device=dev),
        card_idx=torch.zeros(batch, N_HAND_SLOTS, dtype=torch.long, device=dev),
        weather_ids=torch.full((batch, 2), WEATHER_NONE_ID, dtype=torch.long, device=dev),
        obj_e=torch.zeros(batch, ee, cfg["obj_dim"], dtype=dtype, device=dev),
        obj_e_act=torch.zeros(batch, ee, dtype=torch.long, device=dev),
        obj_e_mask=obj_e_mask,
        obj_b=torch.zeros(batch, eb, cfg["obj_dim"], dtype=dtype, device=dev),
        obj_b_act=torch.zeros(batch, eb, dtype=torch.long, device=dev),
        obj_b_mask=obj_b_mask,
        extra=torch.zeros(batch, cfg["extra"], dtype=dtype, device=dev),
        slow_evt=torch.zeros(batch, 1, dtype=torch.bool, device=dev),
    )


def make_live_step_v14(net: PolicyV14, example=None, *, flat_input=False, greedy=False, freeze=True):
    """Trace (and optionally freeze) `LiveStepV14` for batch-1 live execution."""
    import warnings

    if not isinstance(net, PolicyV14) and hasattr(net, "actor") and isinstance(net.actor, PolicyV14):
        net = net.actor
    step = LiveStepV14(net, flat_input=flat_input, greedy=greedy).eval()
    dev = next(net.parameters()).device
    h_fast = torch.zeros(1, net.d, dtype=torch.float32, device=dev)
    h_slow = torch.zeros(1, net.d_slow, dtype=torch.float32, device=dev)
    temp = torch.tensor(1.0, dtype=torch.float32, device=dev)
    rng_u = torch.full((1, U_DIM_V14), 0.5, dtype=torch.float32, device=dev)

    if flat_input:
        if example is None:
            ex_args = (torch.zeros(1, step._flat_dim, dtype=torch.float32, device=dev), h_fast, h_slow, temp, rng_u)
        else:
            ex_args = (example, h_fast, h_slow, temp, rng_u)
    else:
        ex = dummy_actor_inputs(net, batch=1, device=dev) if example is None else example
        vals = [ex[k] for k in LIVE_KEYS_V14]
        ex_args = (*vals, h_fast, h_slow, temp, rng_u)

    with warnings.catch_warnings(), torch.inference_mode():
        warnings.simplefilter("ignore")
        tr = torch.jit.trace(step, ex_args, check_trace=False)
        if freeze:
            tr = torch.jit.freeze(tr.eval())
        return tr


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def unaligned_layers(model: nn.Module):
    """Return (name, in, out) of nn.Linear layers whose features are not multiples of 32."""
    return [
        (n, m.in_features, m.out_features)
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and (m.in_features % ALIGN or m.out_features % ALIGN)
    ]
