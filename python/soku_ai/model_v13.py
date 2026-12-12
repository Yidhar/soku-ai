"""v13 policy network (docs/v13_architecture_spec.md), trained from scratch; inputs from assemble_v13.

  stems     Self / Opp / Rel / Card / Pending / Weather: each Linear -> LayerNorm -> SiLU (widths STEMS)
  self/opp  v13.1: without the keyhold0..7 columns of FIGHTER_COLS (copycat cue; see PolicyV13)
  query     cat(stems w/o weather) -> Linear -> LN -> SiLU (d = 320), weather FiLM (v13.1: relative to clear)
  enemy     threat pool tokens -> 160 -> 1-layer self-attention (128, 4 heads) -> cross-attention from the query
            (128, 4 heads, softmax over real tokens only, output gated by has_threat; no null slot) and a masked
            max-pool with a learned empty vector (mp_empty)
  back      background pool tokens -> 128 -> cross-attention (128, 2 heads), learned empty vector
  trunk     cat(query, enemy_ca, enemy_mp, back_ca) -> Linear(768 -> 320) -> 2 x pre-LN SwiGLU (ff 640), each
            followed by the weather FiLM (h * (1 + 0.1 tanh(g)) + 0.1 tanh(b), zero-initialised: identity at start)
  GRU       GRU(320 + 32 -> 320) over the chunk; input projection hoisted (fast_gru.gru_sequence)
  fusion    cat(h, trunk) = 640 -> pre-LN residual MLP (640)
  heads     intent(9) -> direction(9, intent 0 only) -> buttons MLP(feat, intent, dir; 6 Bernoulli) ->
            hold MLP(feat, dir, buttons; 4); BC-only aux heads: opponent action class +8f / +15f (12 each),
            risk +20f (take hit, guard crushed, deal hit), hp difference +60f
  critic    separate light encoder (d_c = 256) over cat(stem outputs) + GRU state, value head (PPO only)
Every Linear has in / out features that are multiples of 32 (AlignedLinear pads inputs with zeros and slices padded
outputs), for AMX / tensor-core bf16 tiles. Embedding tables (tables_v13) all have padding_idx = 0.
"""
import math

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tables_v13 as T
from .assemble_v13 import FIGHTER_COLS, GROUP_DIMS, OBJ_DIM
from .assemble_v13 import K_MAX, PEND_DIM as PEND_DIM_NEW, PEND_DIM_OLD as PEND_DIM_OLD_

ALIGN = 32
D = 320
FF = 640
D_EN = 160
D_ATT = 128
D_BG = 128
D_C = 256
EXTRA = 32
# GRU extra input columns: 0-8 executed ego direction, 9-14 its buttons, 15 ext packet flag, 16 + K own input delay
# K one-hot (K 0..8: 16-24; v13.0-v13.2 used 16-19), 25 observation lag L / 8, 26 [L > 4] (delay-8; zero in older
# models' data), 27-31 unused (zero weights). extra_vector() builds it.
EXTRA_K0 = 16
EXTRA_LAG = 25
EXTRA_LAG_HI = 26
LAG_SCALE = 8.0
STEMS = dict(self=128, opp=128, rel=64, card=64, pend=32, weather=64)
EMB = dict(act=16, char=16, obj_act=12, card=8, w_active=16, w_disp=12)
N_INTENT, N_DIR, N_BTN, N_HOLD = 9, 9, 6, 4
AUX = dict(opp8=12, opp15=12, risk20=3, hp60=1)
N_BULLET = 4            # enemy-object contact with my hurt box in {1-5, 6-12, 13-20} frames, or none within 20
WEATHER_NONE_ID = 22    # assemble_v13 weather_ids of "no active weather" / "nothing forecast" (SokuLib 21 Clear + 1)
KEYHOLD_IDX = tuple(i for i, n in enumerate(FIGHTER_COLS) if n.startswith("keyhold"))   # same index in self / opp
# architecture switches (v13.1 = the defaults); checkpoints saved before the switches existed are v13.0
ARCH = dict(keyhold=False, film_rel=True, bullet_aux=True, threat_skip=True)
ARCH_LEGACY = dict(keyhold=True, film_rel=False, bullet_aux=False, threat_skip=False)
D_SKIP = 64                 # threat skip: projection of cat(LN(ca), LN(mp)); + the 4 bullet-head probabilities
SKIP_IN = D_SKIP + 4
SKIP_HEADS = ("intent", "dir", "btn")


def extra_lag(lag):
    """(L / 8, [L > 4]) of observation lag L: the explicit lag inputs of the GRU extra (delay-8)."""
    lag = np.asarray(lag, np.float32)
    return lag / LAG_SCALE, (lag > 4).astype(np.float32)


def widen_delay8(state, d):
    """State dict of a v13.0-v13.2 policy -> the delay-8 layout, computing exactly the same function on old-range
    inputs: s_pend's input grows from 49 to 129 columns (the old ones first, new ones zero), and the GRU input weights
    of the extra columns 20-31 (never non-zero in v13.0-v13.2 data, but not zero after AdamW) are set to zero so the
    new K one-hot 4..8 and lag inputs start without effect. Idempotent."""
    out = dict(state)
    w = out["s_pend.0.lin.weight"]
    need = _al(PEND_DIM_NEW)
    if w.shape[1] >= need:
        return out              # already the delay-8 layout (its extra columns may be trained: left alone)
    nw = torch.zeros(w.shape[0], need, dtype=w.dtype)
    nw[:, :PEND_DIM_OLD_] = w[:, :PEND_DIM_OLD_]
    out["s_pend.0.lin.weight"] = nw
    wi = out["gru.weight_ih"].clone()
    wi[:, d + EXTRA_K0 + 4:d + EXTRA] = 0.0
    out["gru.weight_ih"] = wi
    return out


def widen_vert(state):
    """State dict of a policy from before the vertical-aim columns (assemble_v13.VERT_COLS appended to the rel group)
    -> the current layout, computing exactly the same function: the rel stem's first layer grows to the aligned new
    width with every column from REL_DIM_OLD on zero (the new inputs, and the old alignment padding which only ever
    saw zeros). Idempotent (a layer that already has the width is left alone, trained or not)."""
    from .assemble_v13 import REL_DIM, REL_DIM_OLD
    out = dict(state)
    k = "s_rel.0.lin.weight"
    w = out.get(k)
    need = _al(REL_DIM)
    if w is None or w.shape[1] >= need:
        return out
    nw = torch.zeros(w.shape[0], need, dtype=w.dtype)
    nw[:, :REL_DIM_OLD] = w[:, :REL_DIM_OLD]
    out[k] = nw
    return out


def narrow_vert(state):
    """Inverse of widen_vert while the vertical columns are still all zero: the rel stem's first layer back to the
    pre-vertical width, so code from before the columns can load the checkpoint (the league during the roll-out of the
    code). Returns the state unchanged when any vertical weight is non-zero (it has been trained)."""
    from .assemble_v13 import REL_DIM, REL_DIM_OLD
    k = "s_rel.0.lin.weight"
    w = state.get(k)
    if w is None or w.shape[1] != _al(REL_DIM) or bool(w[:, REL_DIM_OLD:].any()):
        return state
    out = dict(state)
    out[k] = w[:, :_al(REL_DIM_OLD)].clone()
    return out


def arch_from_cfg(cfg):
    """PolicyV13 keyword arguments of a saved cfg (net.cfg / config['v13']); missing switches = the v13.0 model."""
    cfg = cfg or {}
    out = dict(d=int(cfg.get("d", D)), ff=int(cfg.get("ff", FF)), aux=bool(cfg.get("aux", True)))
    out.update({k: bool(cfg.get(k, v)) for k, v in ARCH_LEGACY.items()})
    return out


def policy_from_checkpoint(ck, cls=None, **extra):
    """PolicyV13 (or subclass `cls`) built with the checkpoint's architecture and loaded with its weights."""
    cfg = (ck.get("config") or {}).get("v13") or ck.get("cfg") or {}
    net = (cls or PolicyV13)(**arch_from_cfg(cfg), **extra)
    state = ck.get("model") or ck["model_state_dict"]
    if not cfg.get("delay8"):
        # saved before delay-8 (K 0..3, lag 2..4 implicit): widened on load, same outputs on the old input range
        state = widen_delay8(state, net.cfg["d"])
    # saved before the vertical-aim columns: widened on load (zero columns), same outputs
    state = widen_vert(state)
    net.load_state_dict(state)
    return net
SKILL_INTENTS = (1, 2, 3, 4, 8)
INVALID_INTENT = 5


def _al(n):
    return int(math.ceil(n / ALIGN) * ALIGN)


class AlignedLinear(nn.Module):
    """Linear whose in / out features are padded to multiples of 32 (zero input columns, sliced outputs)."""

    def __init__(self, n_in, n_out, bias=True):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out
        self.lin = nn.Linear(_al(n_in), _al(n_out), bias=bias)

    def forward(self, x):
        if x.shape[-1] != self.lin.in_features:
            x = F.pad(x, (0, self.lin.in_features - x.shape[-1]))
        y = self.lin(x)
        return y if self.n_out == y.shape[-1] else y[..., :self.n_out]


def stem(n_in, n_out):
    return nn.Sequential(AlignedLinear(n_in, n_out), nn.LayerNorm(n_out), nn.SiLU())


class SwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.w12 = AlignedLinear(d, 2 * ff)
        self.w3 = AlignedLinear(ff, d)

    def forward(self, x):
        a, b = self.w12(self.norm(x)).chunk(2, -1)
        return x + self.w3(F.silu(a) * b)


class MHA(nn.Module):
    """Multi-head attention over a key mask (True = real token); rows without any real key return zeros."""

    def __init__(self, d_q, d_kv, d_att, heads, d_out):
        super().__init__()
        self.h, self.dh = heads, d_att // heads
        self.q = AlignedLinear(d_q, d_att)
        self.kv = AlignedLinear(d_kv, 2 * d_att)
        self.o = AlignedLinear(d_att, d_out)

    def forward(self, q, kv, mask):
        B, L, _ = kv.shape
        Lq = q.shape[1]
        # q / k / v made contiguous ([B, h, L, dh] each): k and v come out of one interleaved projection, and under
        # torch.compile the memory-efficient attention backward's meta kernel predicts gradient strides that the CUDA
        # kernel does not produce for such views (assert_size_stride failed at batch 1024, H200 2026-12-11). Same values.
        qh = self.q(q).view(B, Lq, self.h, self.dh).transpose(1, 2).contiguous()
        k, v = self.kv(kv).view(B, L, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        k, v = k.contiguous(), v.contiguous()
        any_ = mask.any(1)
        m = mask | ~any_[:, None]          # a row without tokens attends to its (zero) padding, output masked below
        att = F.scaled_dot_product_attention(qh, k, v, attn_mask=m[:, None, None, :])
        out = self.o(att.transpose(1, 2).reshape(B, Lq, -1))
        return out * any_[:, None, None].to(out.dtype)


def _onehot(idx, n, dtype):
    """F.one_hot without its index-range check (a device -> host sync on CUDA); same values for indices in range."""
    return (idx[..., None] == torch.arange(n, device=idx.device)).to(dtype)


def gru_fused_segments(x, h0, weight_ih, weight_hh, bias_ih, bias_hh, resets=None, cuts=None):
    """The same recurrence through the fused (cuDNN on CUDA) GRU kernel: the chunk is cut at every step where some
    row resets, and each piece runs as one fused call with the reset rows' state zeroed before it. Weights are fp32
    parameters; under CUDA autocast the kernel runs in the autocast dtype, the returned state is fp32.
    cuts: the reset steps as host ints (a superset is fine: a cut where no row resets changes nothing) - given, no
    device -> host sync is needed to find them (bc_v13 samples them on the host)."""
    Tn = x.shape[0]
    if cuts is not None:
        cuts = [0] + [int(t) for t in cuts if 0 < int(t) < Tn]
    else:
        cuts = [0]
        if resets is not None:
            cuts += [int(t) for t in torch.nonzero(resets.any(1)).flatten().tolist() if t > 0]
    cuts = sorted(set(cuts)) + [Tn]
    h = h0.float()
    outs = []
    params = [weight_ih, weight_hh, bias_ih, bias_hh]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if resets is not None:
            h = h * (~resets[a]).to(h.dtype)[:, None]
        xin = x[a:b]
        hx = h.to(xin.dtype)[None]
        # args: has_biases, num_layers, dropout, train (must be True when gradients flow: cuDNN refuses a backward
        # of an inference-mode RNN), bidirectional, batch_first
        out, hn = torch._VF.gru(xin, hx, [p.to(xin.dtype) for p in params], True, 1, 0.0, torch.is_grad_enabled(),
                                False, False)
        outs.append(out.float())
        h = hn[0].float()
    return torch.cat(outs), h


def gru_sequence(x, h0, weight_ih, weight_hh, bias_ih, bias_hh, resets=None, cuts=None):
    """GRU over a chunk with the input projection hoisted: x [T, B, in] -> outputs [T, B, H], hT [B, H].
    Same numerics as stepping nn.GRUCell (gate order r, z, n). resets: bool [T, B] -> h is zeroed before step t.
    CUDA: the fused kernel (gru_fused_segments); CPU: fast_gru (one big input GEMM, bf16 recurrence under autocast)."""
    if x.is_cuda:
        return gru_fused_segments(x, h0, weight_ih, weight_hh, bias_ih, bias_hh, resets, cuts)
    try:
        from .fast_gru import gru_sequence as fast
        return fast(x, h0, weight_ih, weight_hh, bias_ih, bias_hh, resets)
    except ImportError:
        pass
    Tn, B, _ = x.shape
    H = h0.shape[-1]
    gi = (x.reshape(Tn * B, -1) @ weight_ih.t() + bias_ih).view(Tn, B, 3 * H)
    h = h0
    out = []
    for t in range(Tn):
        if resets is not None:
            h = h * (~resets[t]).to(h.dtype)[:, None]
        gh = h @ weight_hh.t() + bias_hh
        i_r, i_z, i_n = gi[t].chunk(3, -1)
        h_r, h_z, h_n = gh.chunk(3, -1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h = (1 - z) * n + z * h
        out.append(h)
    return torch.stack(out), h


def film_mod(h, gamma, beta):
    """Weather FiLM: h * (1 + tanh(gamma)) + beta (zero-initialised projection: identity at the start; the scale can
    reach (0, 2), the shift is free - not capped at 10% like the first version)."""
    return h * (1 + torch.tanh(gamma)) + beta


class PolicyV13(nn.Module):
    """keyhold: the self / opponent blocks keep FIGHTER_COLS keyhold0..7 (v13.0); False drops them before the stems
    (the previous executed key reaches the GRU through `extra` and the recurrent state carries how long it is held).
    film_rel: FiLM of s_weather(w) - s_weather(clear reference) without bias (clear weather = identity exactly), else
    the v13.0 FiLM of s_weather(w) with bias. bullet_aux: aux head on the enemy threat pool output cat(ca, mp) only:
    time until an enemy object attack box touches my hurt box (N_BULLET classes).
    threat_skip (v13.2): separate LayerNorms on the enemy cross-attention (ca), the enemy max-pool (mp) and the
    background cross-attention (bc) before the trunk; the bullet head reads cat(LN(ca), LN(mp)); a gated skip
    x = cat(proj64(cat(LN(ca), LN(mp))), stopgrad softmax(bullet logits)) is added straight into the intent /
    direction / button head inputs (head_in = f + sigmoid(G x) * P x, per head), bypassing the trunk and the GRU.
    The skip vector travels as a tail of the head features: feat = cat(fusion output [2d], x [SKIP_IN])."""

    def __init__(self, d=D, ff=FF, aux=True, keyhold=ARCH["keyhold"], film_rel=ARCH["film_rel"],
                 bullet_aux=ARCH["bullet_aux"], threat_skip=ARCH["threat_skip"]):
        super().__init__()
        g = GROUP_DIMS
        if threat_skip and not bullet_aux:
            raise ValueError("threat_skip needs the bullet head")
        self.cfg = dict(d=d, ff=ff, aux=aux, groups=dict(g), version=13, keyhold=bool(keyhold),
                        film_rel=bool(film_rel), bullet_aux=bool(bullet_aux), threat_skip=bool(threat_skip),
                        delay8=True, vert=True)
        self.f_dim = 2 * d
        self.keyhold, self.film_rel = bool(keyhold), bool(film_rel)
        n_kh = 0 if keyhold else len(KEYHOLD_IDX)
        keep = [i for i in range(g["self"]) if keyhold or i not in KEYHOLD_IDX]
        keep_o = [i for i in range(g["opp"]) if keyhold or i not in KEYHOLD_IDX]
        self.register_buffer("self_keep", torch.tensor(keep, dtype=torch.long), persistent=False)
        self.register_buffer("opp_keep", torch.tensor(keep_o, dtype=torch.long), persistent=False)
        self.act_emb = nn.Embedding(T.N_ACT, EMB["act"], padding_idx=0)
        self.char_emb = nn.Embedding(21, EMB["char"], padding_idx=0)
        self.obj_emb = nn.Embedding(T.N_OBJ_ACT, EMB["obj_act"], padding_idx=0)
        self.card_emb = nn.Embedding(T.N_CARD, EMB["card"], padding_idx=0)
        self.wa_emb = nn.Embedding(24, EMB["w_active"], padding_idx=0)
        self.wd_emb = nn.Embedding(24, EMB["w_disp"], padding_idx=0)
        self.s_self = stem(g["self"] - n_kh + EMB["act"] + EMB["char"], STEMS["self"])
        self.s_opp = stem(g["opp"] - n_kh + EMB["act"] + EMB["char"], STEMS["opp"])
        self.s_rel = stem(g["rel"], STEMS["rel"])
        self.s_card = stem(g["card"] + 10 * EMB["card"], STEMS["card"])
        self.s_pend = stem(g["pend"], STEMS["pend"])
        self.s_weather = stem(g["weather"] + EMB["w_active"] + EMB["w_disp"], STEMS["weather"])
        q_in = sum(v for k, v in STEMS.items() if k != "weather")
        self.query = nn.Sequential(AlignedLinear(q_in, d), nn.LayerNorm(d), nn.SiLU())
        self.film = AlignedLinear(STEMS["weather"], 3 * 2 * d, bias=not film_rel)
        nn.init.zeros_(self.film.lin.weight)
        if self.film.lin.bias is not None:
            nn.init.zeros_(self.film.lin.bias)
        self.en_in = stem(OBJ_DIM + EMB["obj_act"], D_EN)
        self.en_sa = MHA(D_EN, D_EN, D_ATT, 4, D_EN)
        self.en_sa_norm = nn.LayerNorm(D_EN)
        self.en_ca = MHA(d, D_EN, D_ATT, 4, D_EN)
        self.mp_empty = nn.Parameter(torch.zeros(D_EN))
        self.ca_empty = nn.Parameter(torch.zeros(D_EN))
        self.bg_in = stem(OBJ_DIM + EMB["obj_act"], D_BG)
        self.bg_ca = MHA(d, D_BG, D_ATT, 2, D_BG)
        self.bg_empty = nn.Parameter(torch.zeros(D_BG))
        self.trunk_in = AlignedLinear(d + 2 * D_EN + D_BG, d)
        self.blocks = nn.ModuleList([SwiGLU(d, ff) for _ in range(2)])
        self.gru_in = d + EXTRA
        self.gru = nn.GRUCell(self.gru_in, d)
        self.fuse_norm = nn.LayerNorm(2 * d)
        self.fuse = nn.Sequential(AlignedLinear(2 * d, 2 * d), nn.SiLU(), AlignedLinear(2 * d, 2 * d))
        f = 2 * d
        self.h_intent = AlignedLinear(f, N_INTENT)
        self.h_dir = AlignedLinear(f, N_DIR)
        self.h_btn = nn.Sequential(AlignedLinear(f + N_INTENT + N_DIR, 160), nn.SiLU(), AlignedLinear(160, N_BTN))
        self.h_hold = nn.Sequential(AlignedLinear(f + N_DIR + N_BTN, 160), nn.SiLU(), AlignedLinear(160, N_HOLD))
        self.aux = nn.ModuleDict({k: nn.Sequential(AlignedLinear(f, 128), nn.SiLU(), AlignedLinear(128, n))
                                  for k, n in AUX.items()}) if aux else None
        self.h_bullet = nn.Sequential(AlignedLinear(2 * D_EN, 128), nn.SiLU(), AlignedLinear(128, N_BULLET))             if bullet_aux else None
        self.threat_skip = bool(threat_skip)
        if threat_skip:
            self.ln_ca, self.ln_mp, self.ln_bc = nn.LayerNorm(D_EN), nn.LayerNorm(D_EN), nn.LayerNorm(D_BG)
            self.skip_in = AlignedLinear(2 * D_EN, D_SKIP)
            # active from the start: gates ~0.5 (zero bias, small weights), small non-zero projections
            self.skip_gate = nn.ModuleDict({k: AlignedLinear(SKIP_IN, f) for k in SKIP_HEADS})
            self.skip_proj = nn.ModuleDict({k: AlignedLinear(SKIP_IN, f) for k in SKIP_HEADS})
            for k in SKIP_HEADS:
                nn.init.normal_(self.skip_gate[k].lin.weight, std=0.01)
                nn.init.zeros_(self.skip_gate[k].lin.bias)
                nn.init.normal_(self.skip_proj[k].lin.weight, std=0.02)
                nn.init.zeros_(self.skip_proj[k].lin.bias)
        self.critic = nn.Sequential(AlignedLinear(sum(STEMS.values()) + d, D_C), nn.SiLU(),
                                    AlignedLinear(D_C, D_C), nn.SiLU(), AlignedLinear(D_C, 1))

    # ---- encoder ----
    def stems(self, x):
        """The six base stems (self, opp, rel, card, pend, weather) of inputs x - all the light critic reads."""
        ids = x["ids"]
        xs, xo = x["self"], x["opp"]
        if not self.keyhold:
            xs, xo = xs.index_select(-1, self.self_keep), xo.index_select(-1, self.opp_keep)
        sa = torch.cat((xs, self.act_emb(ids[:, 0]), self.char_emb(ids[:, 2])), -1)
        so = torch.cat((xo, self.act_emb(ids[:, 1]), self.char_emb(ids[:, 3])), -1)
        sc = torch.cat((x["card"], self.card_emb(x["card_idx"]).flatten(1)), -1)
        sw = torch.cat((x["weather"], self.wa_emb(x["weather_ids"][:, 0]), self.wd_emb(x["weather_ids"][:, 1])), -1)
        return dict(self=self.s_self(sa), opp=self.s_opp(so), rel=self.s_rel(x["rel"]), card=self.s_card(sc),
                    pend=self.s_pend(x["pend"]), weather=self.s_weather(sw))

    def encode(self, x):
        """x: dict of tensors [N, ...] (assemble_v13 keys, plus 'extra' [N, EXTRA]). Returns (trunk [N, d], stems)."""
        st = self.stems(x)
        q = self.query(torch.cat([st[k] for k in STEMS if k != "weather"], -1))
        film = self.film(self.film_input(st["weather"], x["weather"], x["weather_ids"])).view(-1, 3, 2, q.shape[-1])

        def mod(h, i):
            return film_mod(h, film[:, i, 0], film[:, i, 1])
        q = mod(q, 0)
        em = x["obj_e_mask"]
        et = self.en_in(torch.cat((x["obj_e"], self.obj_emb(x["obj_e_act"])), -1))
        et = self.en_sa_norm(et + self.en_sa(et, et, em))
        has = em.any(1)
        ca = self.en_ca(q[:, None], et, em)[:, 0]
        ca = torch.where(has[:, None], ca, self.ca_empty.to(ca.dtype).expand_as(ca))
        mp = et.masked_fill(~em[..., None], float("-inf")).amax(1)
        mp = torch.where(has[:, None], mp, self.mp_empty.to(mp.dtype).expand_as(mp))
        bm = x["obj_b_mask"]
        bt = self.bg_in(torch.cat((x["obj_b"], self.obj_emb(x["obj_b_act"])), -1))
        bc = self.bg_ca(q[:, None], bt, bm)[:, 0]
        bc = torch.where(bm.any(1)[:, None], bc, self.bg_empty.to(bc.dtype).expand_as(bc))
        if self.threat_skip:
            ca, mp, bc = self.ln_ca(ca), self.ln_mp(mp), self.ln_bc(bc)
        h = self.trunk_in(torch.cat((q, ca, mp, bc), -1))
        for i, blk in enumerate(self.blocks):
            h = mod(blk(h), i + 1)
        st["enemy"] = torch.cat((ca, mp), -1)       # the enemy threat pool output (bullet aux head input)
        if self.threat_skip:
            pb = F.softmax(self.bullet_logits(st["enemy"]).float(), -1).detach().to(st["enemy"].dtype)
            st["skip"] = torch.cat((self.skip_in(st["enemy"]), pb), -1)
        return h, st

    def attach_skip(self, core, st):
        """Head features: the fusion output with the threat skip vector as its tail (threat_skip models)."""
        if not self.threat_skip:
            return core
        sk = st["skip"]
        return torch.cat((core, sk.reshape(*core.shape[:-1], sk.shape[-1]).to(core.dtype)), -1)

    def head_in(self, f, k):
        """Input of head k from head features f: the fusion part plus the gated threat skip (when f has the tail)."""
        core = f[..., :self.f_dim]
        if not self.threat_skip or f.shape[-1] == self.f_dim:
            return core
        x = f[..., self.f_dim:]
        return core + torch.sigmoid(self.skip_gate[k](x)) * self.skip_proj[k](x)

    def skip_gate_mean(self, f):
        """{head: mean sigmoid gate per row} of head features f (diagnostics)."""
        x = f[..., self.f_dim:]
        return {k: torch.sigmoid(self.skip_gate[k](x)).mean(-1) for k in SKIP_HEADS}

    def weather_ref(self, like):
        """s_weather of the clear reference (no active weather, nothing forecast, both ids WEATHER_NONE_ID) [1, 64]."""
        ids = torch.full((1,), WEATHER_NONE_ID, dtype=torch.long, device=like.device)
        z = torch.zeros(1, self.cfg["groups"]["weather"], dtype=like.dtype, device=like.device)
        return self.s_weather(torch.cat((z, self.wa_emb(ids).to(like.dtype), self.wd_emb(ids).to(like.dtype)), -1))

    def film_input(self, sw, weather=None, weather_ids=None):
        """FiLM input: s_weather(w) - s_weather(clear reference) (film_rel). Rows whose weather input IS the clear
        reference (all-zero weather block, both ids WEATHER_NONE_ID) get exactly 0, so clear weather is an exact
        identity on every backend (the stem of a frame and of the reference can round differently, ~1e-7)."""
        if not self.film_rel:
            return sw
        d = sw - self.weather_ref(sw).to(sw.dtype)
        if weather is not None and weather_ids is not None:
            clear = (weather == 0).all(-1) & (weather_ids == WEATHER_NONE_ID).all(-1)
            d = d.masked_fill(clear[:, None], 0.0)
        return d

    def bullet_logits(self, enemy):
        return self.h_bullet(enemy)

    def forward_chunk(self, x, h0, resets=None, h_drop=None, cuts=None):
        """x: tensors [T, B, ...]; returns (feat [T, B, 2d], hT, trunk [T, B, d], stems). h_drop: bool [B] ->
        that row's recurrent input to the fusion is zeroed (h_dropout regularisation). cuts: host ints of the reset
        steps (see gru_fused_segments)."""
        Tn, B = x["self"].shape[:2]
        flat = {k: v.reshape(Tn * B, *v.shape[2:]) for k, v in x.items()}
        trunk, st = self.encode(flat)
        trunk = trunk.view(Tn, B, -1)
        gin = torch.cat((trunk, x["extra"]), -1)
        # weights go in as the fp32 parameters: fast_gru / the fused kernel handle autocast themselves
        hs, hT = gru_sequence(gin, h0.float(), self.gru.weight_ih, self.gru.weight_hh, self.gru.bias_ih,
                              self.gru.bias_hh, resets, cuts)
        hh = hs
        if h_drop is not None:
            hh = hs * (~h_drop).to(hs.dtype)[None, :, None]
        z = torch.cat((hh, trunk), -1)
        feat = self.attach_skip(z + self.fuse(self.fuse_norm(z)), st)
        return feat, hT, trunk, st

    # ---- heads ----
    def intent_logits(self, f):
        return self.h_intent(self.head_in(f, "intent"))

    def dir_logits(self, f):
        return self.h_dir(self.head_in(f, "dir"))

    def btn_logits(self, f, intent, d):
        h = self.head_in(f, "btn")
        return self.h_btn(torch.cat((h, _onehot(intent, N_INTENT, h.dtype), _onehot(d, N_DIR, h.dtype)), -1))

    def hold_logits(self, f, d, b):
        f = f[..., :self.f_dim]
        return self.h_hold(torch.cat((f, _onehot(d, N_DIR, f.dtype), b.to(f.dtype)), -1))

    def aux_logits(self, f):
        f = f[..., :self.f_dim]
        return {k: m(f) for k, m in self.aux.items()} if self.aux is not None else {}

    def value(self, st, h):
        """Critic on detached actor features: training the value never moves the actor's encoder (BC does not
        train the critic at all; whether PPO's critic gets its own d_c = 256 encoder is still open)."""
        return self.critic(torch.cat([st[k].detach() for k in STEMS] + [h.detach()], -1))[..., 0]

    @torch.no_grad()
    def sample(self, f, temperature=1.0, generator=None):
        """Autoregressive action (intent, dir, buttons bits [6], hold idx) for features f [N, 2d]."""
        il = self.intent_logits(f).float() / temperature
        il[:, INVALID_INTENT] = float("-inf")          # intent 5 is not in the action set (labels / PPO)
        intent = torch.multinomial(F.softmax(il, -1), 1, generator=generator)[:, 0]
        d = torch.multinomial(F.softmax(self.dir_logits(f).float() / temperature, -1), 1, generator=generator)[:, 0]
        d = torch.where(intent == 0, d, torch.zeros_like(d))
        bl = self.btn_logits(f, intent, d).float()
        b = torch.bernoulli(torch.sigmoid(bl), generator=generator)
        # skill motions (as trained and as the macro executes them): exactly one trigger, B or C
        skill = torch.isin(intent, torch.tensor(SKILL_INTENTS, device=intent.device))
        trig = torch.multinomial(F.softmax(bl[:, 1:3] / temperature, -1), 1, generator=generator)[:, 0]
        tb = torch.zeros_like(b)
        tb[torch.arange(len(b)), 1 + trig] = 1.0
        other = (intent != 0) & ~skill          # dashes / card intents: the macro sends no buttons of the head
        b = torch.where(skill[:, None], tb, torch.where(other[:, None], torch.zeros_like(b), b))
        hl = self.hold_logits(f, d, b).float() / temperature
        hold = torch.multinomial(F.softmax(hl, -1), 1, generator=generator)[:, 0]
        return intent, d, b, hold


def unaligned_layers(model):
    """(name, in, out) of nn.Linear layers whose features are not multiples of 32 (should be empty except the
    GRU, which is reported separately)."""
    return [(n, m.in_features, m.out_features) for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and (m.in_features % ALIGN or m.out_features % ALIGN)]


LIVE_KEYS = ("self", "opp", "rel", "card", "pend", "weather", "ids", "card_idx", "weather_ids", "obj_e", "obj_e_act",
             "obj_e_mask", "obj_b", "obj_b_act", "obj_b_mask", "extra")


class LiveStep(nn.Module):
    """One live decision as a single graph: encoder, GRU step, fusion and the autoregressive heads, sampled from the
    uniform noise `u` [N, 4 + 9 + 9 + 6 + 4] passed in (Gumbel-max for the categorical heads, u < sigmoid for the
    buttons), so it can be traced / frozen. Same distribution as PolicyV13.sample (incl. the B-or-C rule of skill
    intents and no buttons on the other non-direct intents)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, h, u, temperature, *vals):
        net = self.net
        x = dict(zip(LIVE_KEYS, vals))
        trunk, st = net.encode(x)
        hn = net.gru(torch.cat((trunk, x["extra"]), -1), h)
        z = torch.cat((hn, trunk), -1)
        f = net.attach_skip(z + net.fuse(net.fuse_norm(z)), st)     # the threat skip bypasses the GRU, as in BC
        intent, d, b, hold = gumbel_sample(net, f, u, temperature)
        return hn, intent, d, b, hold


def gumbel_sample(net, f, u, temperature):
    """LiveStep's sampling from head features f (incl. the threat-skip tail) and uniform noise u [N, 30]."""
    g = -torch.log(-torch.log(u.clamp(1e-9, 1 - 1e-7)))
    il = net.intent_logits(f) / temperature
    il = il + torch.where(torch.arange(9) == INVALID_INTENT, -1e9, 0.0).to(il.dtype)
    intent = (il + g[:, 0:9]).argmax(-1)
    dl = net.dir_logits(f) / temperature
    d = torch.where(intent == 0, (dl + g[:, 9:18]).argmax(-1), torch.zeros_like(intent))
    bl = net.btn_logits(f, intent, d)
    b = (u[:, 18:24] < torch.sigmoid(bl)).to(f.dtype)
    skill = (intent == 1) | (intent == 2) | (intent == 3) | (intent == 4) | (intent == 8)
    trig = (bl[:, 1:3] / temperature + g[:, 24:26]).argmax(-1)
    tb = F.one_hot(trig + 1, N_BTN).to(f.dtype)
    other = (intent != 0) & ~skill
    b = torch.where(skill[:, None], tb, torch.where(other[:, None], torch.zeros_like(b), b))
    hl = net.hold_logits(f, d, b) / temperature
    hold = (hl + g[:, 26:30]).argmax(-1)
    return intent, d, b, hold


def make_live_step(net, example):
    """Traced + frozen LiveStep for one sample (batch 1) built from an example input dict (LIVE_KEYS)."""
    import warnings
    step = LiveStep(net).eval()
    h = torch.zeros(1, net.cfg["d"])
    u = torch.rand(1, 30)
    tmp = torch.tensor(1.0)
    vals = [example[k] for k in LIVE_KEYS]
    with warnings.catch_warnings(), torch.inference_mode():
        warnings.simplefilter("ignore")
        tr = torch.jit.trace(step, (h, u, tmp, *vals), check_trace=False)
        return torch.jit.freeze(tr.eval())
