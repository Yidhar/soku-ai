"""v13 in the PPO machinery (rollout.py / ppo.py / train_ppo.py): PolicyV13 with the columnar SokuActorCritic API.

Rollouts store one flat float32 vector per frame (FLAT_LAYOUT: every assemble_v13 / LiveV13 output plus the GRU
`extra` input; integer ids are exact as floats), a single feature column, so ppo.join_features / _slice_cols /
the hoisted critic + anchor code work unchanged. The heads keep the v12 contract the v8-mode log_prob /
policy_stats score: (direction 9, buttons 6, intent 9, hold 4) logits teacher-forced on the stored action:
intent over the valid set (intent 5 never), direction / Bernoulli buttons / hold on direct decisions (intent 0),
a B-or-C softmax on skill intents (1-4, 8), nothing on dash intents - exactly what `act` samples.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import assemble_v13 as A
from . import model_v13 as M
from .model_v12 import SKILL_INTENTS_V12, V12_INTENT_INDICES

FEATURE_VERSION = 13
_G = A.GROUP_DIMS
FLAT_LAYOUT = (
    ("self", (_G["self"],), "f"), ("opp", (_G["opp"],), "f"), ("rel", (_G["rel"],), "f"), ("card", (_G["card"],), "f"),
    ("pend", (_G["pend"],), "f"), ("weather", (_G["weather"],), "f"), ("ids", (4,), "i"), ("card_idx", (10,), "i"),
    ("weather_ids", (2,), "i"), ("obj_e", (A.E_ENEMY, A.OBJ_DIM), "f"), ("obj_e_act", (A.E_ENEMY,), "i"),
    ("obj_e_mask", (A.E_ENEMY,), "b"), ("obj_b", (A.E_BACK, A.OBJ_DIM), "f"), ("obj_b_act", (A.E_BACK,), "i"),
    ("obj_b_mask", (A.E_BACK,), "b"), ("extra", (M.EXTRA,), "f"))
FLAT_DIM = int(sum(np.prod(s) for _, s, _ in FLAT_LAYOUT))


def eff_lag(buf):
    """The observation lag a v13 player sees in an env.Delay: its lag, or fewer frames right after a round start
    (the opponent then is the round's first frame, as in BC: g - g_opp)."""
    return min(int(buf.lag), len(buf.history) - 1)


def gru_extra(frame, side, ext_ok, K, lag=0):
    """The GRU's extra input: the key that executed into this frame (ego), the packet flag, K one-hot, the
    observation lag inputs (model_v13 EXTRA_* columns)."""
    p = frame.players[side]
    d0, b0 = A.ego_key(p.kx, p.ky, p.buttons & 0xFF, p.face)
    e = np.zeros((1, M.EXTRA), np.float32)
    e[0, int(d0)] = 1.0
    e[0, 9:15] = b0
    e[0, 15] = float(ext_ok)
    e[0, M.EXTRA_K0 + int(K)] = 1.0
    e[0, M.EXTRA_LAG], e[0, M.EXTRA_LAG_HI] = M.extra_lag(lag)
    return e


def pack(x, extra):
    """assemble_v13 / LiveV13 output dict (N rows) + extra [N, EXTRA] -> float32 [N, FLAT_DIM]."""
    parts = []
    for name, shape, _ in FLAT_LAYOUT:
        v = extra if name == "extra" else x[name]
        v = np.asarray(v)
        parts.append(v.reshape(v.shape[0], -1).astype(np.float32))
    return np.concatenate(parts, 1)


def unpack(flat):
    """float [N, FLAT_DIM] tensor -> dict of model inputs (ints rounded back, masks as bool)."""
    out, o = {}, 0
    N = flat.shape[0]
    for name, shape, kind in FLAT_LAYOUT:
        n = int(np.prod(shape))
        v = flat[:, o:o + n].reshape(N, *shape)
        o += n
        if kind == "i":
            v = torch.round(v.float()).long()
        elif kind == "b":
            v = v > 0.5
        out[name] = v
    return out


def _col(cols):
    c = cols[0] if isinstance(cols, (list, tuple)) else cols
    return torch.as_tensor(c)


class PPOAdapterV13(M.PolicyV13):
    """PolicyV13 + the SokuActorCritic surface PPO uses. State dict = PolicyV13's (no extra parameters)."""

    feature_version = FEATURE_VERSION
    has_hold = True
    uses_prev_action = False
    opp_pred = None

    def __init__(self, d=M.D, aux=True, input_delay=0, knowledge=None, **arch):
        super().__init__(d=d, aux=aux, **arch)
        self.input_delay = int(input_delay)
        self.knowledge = knowledge
        self._value_stub = nn.Module()     # ppo.parameter_groups: critic = net.critic + net.value (no parameters)

    @property
    def value(self):
        return self._value_stub

    # ---- actor ----
    def encode_actor(self, cols):
        """cat(trunk, extra) = the GRU input, then (threat_skip models) the threat skip vector, which bypasses the
        GRU and goes straight to the heads (policy_features), exactly like PolicyV13.forward_chunk."""
        x = unpack(_col(cols))
        trunk, st = self.encode(x)
        parts = [trunk, x["extra"].to(trunk.dtype)]
        if self.threat_skip:
            parts.append(st["skip"].to(trunk.dtype))
        return torch.cat(parts, -1)

    def gru_input(self, enc, elo=None, style=None, aggression=None, prev_action=None):
        return enc[..., :self.gru_in]

    def actor_step(self, enc, elo=None, style=None, h=None, aggression=None, prev_action=None):
        if h is None:
            h = torch.zeros(enc.shape[0], self.cfg["d"], dtype=torch.float32, device=enc.device)
        h = self.gru(enc[..., :self.gru_in].float(), h.float())
        return h, self.policy_features(enc, h)

    def unroll_gru(self, x_seq, h0=None, done=None):
        """x_seq [k, T, in], done [k, T] (done[:, j-1] resets before step j) -> (h_seq [k, T, H], h_T)."""
        k, T, _ = x_seq.shape
        h0 = torch.zeros(k, self.cfg["d"], device=x_seq.device) if h0 is None else h0
        resets = None
        if done is not None:
            resets = torch.zeros(T, k, dtype=torch.bool, device=x_seq.device)
            resets[1:] = done[:, :-1].t()
        hs, hT = M.gru_sequence(x_seq.transpose(0, 1), h0.float(), self.gru.weight_ih, self.gru.weight_hh,
                                self.gru.bias_ih, self.gru.bias_hh, resets)
        return hs.transpose(0, 1), hT

    def policy_features(self, enc, h):
        trunk = enc[..., :self.cfg["d"]]
        z = torch.cat((h.to(trunk.dtype), trunk), -1)
        core = z + self.fuse(self.fuse_norm(z))
        if self.threat_skip:
            core = torch.cat((core, enc[..., self.gru_in:].to(core.dtype)), -1)
        return core

    def ar_heads(self, feat, intent, direction, packed):
        """(direction, buttons, intent, hold) logits teacher-forced on the action (intent, direction, buttons)."""
        intent = intent.long()
        direction = torch.where(intent == 0, direction.long(), torch.zeros_like(direction.long()))
        bits = ((packed.long()[..., None] >> torch.arange(6, device=feat.device)) & 1).to(feat.dtype)
        return (self.dir_logits(feat), self.btn_logits(feat, intent, direction), self.intent_logits(feat),
                self.hold_logits(feat, direction, bits))

    # ---- critic (light, on detached actor stems; see PolicyV13.value) ----
    def encode_critic(self, cols):
        """The detached base stems the light critic reads: only those six stems, without autograd (the full encoder
        with its attention pools, SwiGLU blocks and FiLM was computed and thrown away before: ~40% of an update)."""
        x = unpack(_col(cols))
        with torch.no_grad():
            st = self.stems(x)
        return torch.cat([st[k] for k in M.STEMS], -1)

    def critic_value(self, h, c_enc):
        return self.critic(torch.cat((c_enc.detach().float(), h.detach().float()), -1))

    # ---- sampling (same rules as model_v12 / policy._act_v12) ----
    @torch.no_grad()
    def act(self, feat, face, temperature=1.0, greedy=False):
        """-> (ego (dir, buttons, intent, hold), world, raw heads (d, b, i, hold) at the sampled prefix)."""
        from .policy import direction_world
        il = self.intent_logits(feat).float()
        valid = torch.tensor(V12_INTENT_INDICES, device=feat.device)
        iv = il.index_select(-1, valid)
        c = int(iv.argmax(-1)) if greedy else int(torch.multinomial(F.softmax(iv, -1), 1))
        intent = int(V12_INTENT_INDICES[c])
        dl = self.dir_logits(feat).float()
        if intent == 0:
            d = int(dl.argmax(-1)) if greedy else int(torch.multinomial(F.softmax(dl / temperature, -1), 1))
        else:
            d = 0
        it = torch.tensor([intent], device=feat.device)
        dt = torch.tensor([d], device=feat.device)
        bl = self.btn_logits(feat, it, dt).float()
        if intent == 0:
            bits = (bl[0] >= 0).tolist() if greedy else torch.bernoulli(torch.sigmoid(bl[0])).tolist()
            packed = int(sum(int(v) << j for j, v in enumerate(bits)))
        elif intent in SKILL_INTENTS_V12:
            t = int(bl[0, 1:3].argmax()) if greedy else int(torch.multinomial(F.softmax(bl[0, 1:3], -1), 1))
            packed = 2 if t == 0 else 4
        else:
            packed = 0
        heads = self.ar_heads(feat, it, dt, torch.tensor([packed], device=feat.device))
        if intent == 0:
            hl = heads[3].float()
            hold = int(hl.argmax(-1)) if greedy else int(torch.multinomial(F.softmax(hl / temperature, -1), 1))
        else:
            hold = 0
        ego = (d, packed, intent, hold)
        return ego, (direction_world(d, face), packed, intent, hold), heads


def adapter_from_checkpoint(ck):
    cfg = ck["config"]
    net = M.policy_from_checkpoint(ck, cls=PPOAdapterV13, input_delay=int(cfg.get("input_delay", 0)),
                                   knowledge=cfg.get("knowledge_version"))
    return net.eval()


_FUSED = None


def fused_act(net, flat, h, face, temperature=1.0):
    """encode_actor + actor_step + act of one decision in ONE traced + frozen call (batched_actor_v13.BatchedStep,
    traced once per net object): same distribution as PPOAdapterV13.act (intent over the valid set without
    temperature, direction / hold at `temperature`, Bernoulli buttons on direct intents, the B-or-C softmax on skill
    intents) by Gumbel-max / uniform noise, and the same raw heads at the sampled prefix (ar_heads).
    flat: float32 [1, FLAT_DIM] numpy (ppo_v13.pack). -> (h', ego, world, heads)."""
    global _FUSED
    import weakref
    from .policy import direction_world
    if _FUSED is None:
        _FUSED = weakref.WeakKeyDictionary()
    x = torch.from_numpy(np.ascontiguousarray(flat, np.float32))
    h = torch.zeros(1, net.cfg["d"]) if h is None else h.reshape(1, -1).float()
    temp = torch.tensor([[float(temperature)]])
    step = _FUSED.get(net)
    if step is None:
        import warnings
        from .batched_actor_v13 import BatchedStep
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            step = torch.jit.freeze(torch.jit.trace(BatchedStep(net).eval(), (x, h, torch.rand(1, 30), temp),
                                                    check_trace=False).eval())
        _FUSED[net] = step
    with torch.no_grad():
        hn, intent, d, packed, hold, dl, bl, il, hl, _ = step(x, h, torch.rand(1, 30), temp)
    ego = (int(d[0]), int(packed[0]), int(intent[0]), int(hold[0]))
    world = (direction_world(ego[0], face), ego[1], ego[2], ego[3])
    return hn, ego, world, (dl, bl, il, hl)


def current_input_delay(env, side, default=0):
    """This frame's own-input delay K of `side` in a headless env (it may change within a round); envs without
    the notion (test doubles) give `default`, the net's configured K."""
    fn = getattr(env, "input_delay_now", None)
    return int(fn(side)) if fn is not None else int(default)


class V13Side:
    """The live feature state of one v13 player in a headless env (either side): its own LiveV13, fed the TRUE
    frame and packet once per simulated frame, features under this side's observation delay (env.buffers[side]
    lag) and its K pending keys, exactly like rollout / evaluation do for player 1 and run_agent does live."""

    def __init__(self, net, side):
        self.net, self.side = net, side
        self.lv, self.seq = None, None
        self.K = int(getattr(net, "input_delay", 0) or 0)

    def features(self, env, info):
        from .live_v13 import LiveV13
        buf = env.buffers[self.side]
        f = info["critic"]
        if self.lv is None:
            self.lv = LiveV13(getattr(self.net, "knowledge", None))
        if f.seq != self.seq:
            if len(buf.history) == 1:
                self.lv.new_segment()
            self.lv.push(f, info.get("ext_now"))
            self.seq = f.seq
        K = current_input_delay(env, self.side, self.K)
        pend = tuple(env.pending_keys(self.side))[:K] if K else ()
        x = self.lv.features(self.side, buf.lag, K, pend)
        return pack(x, gru_extra(f, self.side, x["ext_ok"][0], K, eff_lag(buf)))

    def step(self, env, info, h):
        """-> (h, feat) of this frame's decision."""
        fa = self.features(env, info)
        enc = self.net.encode_actor([torch.from_numpy(fa)])
        return self.net.actor_step(enc, h=h)

    def step_act(self, env, info, h, face, temperature=1.0):
        """step + net.act in one traced call (fused_act) -> (h, ego, world)."""
        hn, ego, world, _ = fused_act(self.net, self.features(env, info), h, face, temperature)
        return hn, ego, world
