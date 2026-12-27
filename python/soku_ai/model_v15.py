"""V15 actor: opponent belief stream, policy trunk, structured action heads.

  opponent stream   what is visible at tau -> GRU 192 -> belief about now, +8, +16 and the next 8 / 16 frames
  policy stream     my body now + relation + belief + tokens -> 3 FiLM SwiGLU blocks 384 -> GRU 384
  slow memory       GRU 128, moves only on slow_step rows, lives for the whole match
  heads             prefix | finish (wait B C drop) | stick | chord | hold, asked exactly as Plan.ask() asks

One set of functions serves both uses:
  sequence(x, state)  training, x [T, B, ...], three recurrences unrolled one after another
  step(x, state)      live, x [1, ...], returns a NEW state; states are never changed in place, so LiveV15 may keep
                      64 of them for rollback
What is cleared when: h_opp and h_fast before a row with round_start; h_slow only by a new match (state=None).

The belief numbers that go back into the policy are detached: they are trained by their own labels only, so a
policy gradient cannot bend them. h_opp itself is not detached.

Everything after the trunk's input layer (class Policy) has one residual per own character: rank 32 on the wide
matrices, full rank on the heads, zero at birth. merged(c) gives a network with them folded in, so live play pays
nothing. In training a batch column must hold one own character throughout; opponents may change with new_match.

Columns that exist in the live game but not in recordings (features_v15.NATIVE_ONLY) start with zero weights.
BC never sees them move, so a BC network behaves the same whether they are filled or not.

What I am holding (keys_v15) came with v15.net.2. It enters through a layer of its own that starts at zero, so a
v15.net.1 checkpoint (upgraded() in bc_v15) gives the same numbers as before until that layer is trained.
"""
from __future__ import annotations

import copy
from typing import NamedTuple

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

from . import features_v15 as FV
from . import keys_v15 as KEYS
from . import v15_action as X
from .fast_gru import gru_sequence

VERSION = "v15.net.2"

# ------------------------------------------------------------------ belief labels (made in the BC data step)
HORIZONS = (0, 8, 16)                       # frames after t; the input shows the opponent at tau = t-10..14
TACTICS = (                                 # not exclusive: what the opponent does at t+h
    "ground_free", "air_free", "dash_fwd", "dash_back", "air_dash", "flight", "guard_stand", "guard_crouch",
    "guard_air", "stunned", "down", "tech", "melee", "melee_low", "melee_high", "shot", "skill", "spell", "system",
    "grab_or_unblockable", "be_in", "be_out", "grazing", "toward_me",
)
SOON = ("melee_8", "melee_low_8", "melee_high_8",                    # starts within 8 frames
        "hagoromo_16", "attack_spell_16", "system_or_skill_16", "wakeup_invul_16")   # card played within 16
TECH = ("none", "180", "181", "197", "198", "199")                   # which way they get up within 16 frames
X_EDGES = tuple(range(-390, 391, 20))       # their x minus the extrapolated one, in my facing frame, stage units
Y_EDGES = tuple(range(-290, 291, 20))
N_X, N_Y = len(X_EDGES)+1, len(Y_EDGES)+1

ROOT_NAMES = ("prefix", "finish")
N_PREFIX, N_FINISH = len(X.MOTIONS), 4
N_STICK, N_CHORD, N_HOLD = len(X.STICKS), len(X.CHORDS), len(X.HOLDS)
FINISH = (X.WAIT, "B", "C", X.DROP)

SHAPES = {**FV.SHAPES, "keys": (KEYS.SIZE,)}
INPUT_FLOATS = tuple(SHAPES)
INPUT_IDS = tuple(FV.N_IDS)
INPUT_FLAGS = ("slow_step", "kit_changed", "round_start")
_FLAG = {n: FV.FLAGS.index(n) for n in INPUT_FLAGS}


def _weights(cell):
    return cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh


def unroll(x, h0, w, clear=None, fused=None):
    """nn.GRUCell with the weights w over [T, B, in]; clear [T, B]: the memory is zeroed before that row. -> ([T, B, H], last)

    On a GPU (fused) every column is cut at its clear rows and the pieces run side by side as columns of their own,
    so the one-call kernel is always used. On the CPU fast_gru is quicker. Both give the same numbers.
    """
    if not (x.is_cuda if fused is None else fused):
        return gru_sequence(x, h0, *w, clear)
    with torch.autocast(x.device.type, enabled=False):
        x, h0, w, (t, b, _) = x.float(), h0.float(), [q.float() for q in w], x.shape
        train = torch.is_grad_enabled()                                   # the GPU kernel has a backward only then
        run = lambda x, h: torch._VF.gru(x, h[None].contiguous(), w, True, 1, 0.0, train, False, False)[0]      # noqa: E731
        if clear is None or not bool(clear.any()):
            out = run(x, h0)
            return out, out[-1]
        h0 = h0*(~clear[0])[:, None]
        piece = torch.cat((torch.zeros_like(clear[:1]), clear[1:])).cumsum(0)                 # per column 0, 1, ..
        many = piece[-1]+1
        first = many.cumsum(0)-many
        col = first+piece
        row = torch.arange(t, device=x.device)[:, None].expand(t, b)
        n = int(many.sum())
        begin = torch.full((n,), t, device=x.device).scatter_reduce(0, col.flatten(), row.flatten(), "amin")
        at = row-begin[col]
        wide = x.new_zeros(t, n, x.shape[-1]).index_put((at, col), x)
        out = run(wide, h0.new_zeros(n, h0.shape[-1]).index_put((first,), h0))[at, col]
        return out, out[-1]


class _SideBySide(torch.autograd.Function):
    """The recurrent part of G GRUs with weights of their own, K columns each, in one loop over T.

    gi [T, G, K, 3H] input projections, h0 [G, K, H], w [G, 3H, H], b [3H], keep [T, G, K, 1]. Gates in torch's order
    r, z, n. The backward is written out: the loop carries only dh, the weights get theirs in one product after it."""

    @staticmethod
    def forward(ctx, gi, h0, w, b, keep):
        size, wt, h, kept = h0.shape[-1], w.transpose(1, 2), h0, []
        b = b.expand(h0.shape[1], -1)
        for i, k in zip(gi.unbind(0), keep.unbind(0)):
            hp = h*k
            g = torch.baddbmm(b, hp, wt)
            gn = g[..., 2*size:]
            rz = torch.sigmoid(i[..., :2*size]+g[..., :2*size])
            n = torch.tanh(torch.addcmul(i[..., 2*size:], rz[..., :size], gn))
            h = torch.lerp(n, hp, rz[..., size:])
            kept.append((hp, rz, n, gn, h))
        hp, rz, n, gn, out = (torch.stack(q) for q in zip(*kept))
        ctx.save_for_backward(hp, rz, n, gn, w, keep)
        return out

    @staticmethod
    def backward(ctx, d_out):
        hp, rz, n, gn, w, keep = ctx.saved_tensors
        size = hp.shape[-1]
        r, z = rz[..., :size], rz[..., size:]
        to_n, to_z, to_r = (1-z)*(1-n*n), (hp-n)*z*(1-z), gn*r*(1-r)       # what dh is multiplied with
        carry, d_gi = torch.zeros_like(hp[0]), []
        rows = [q.unbind(0) for q in (d_out, to_n, to_z, to_r, r, z, keep)]
        for d, tn, tz, tr, r1, z1, k in reversed(list(zip(*rows))):
            dh = carry+d
            dn = dh*tn
            di = torch.cat((dn*tr, dh*tz, dn), -1)
            dg = torch.cat((di[..., :2*size], dn*r1), -1)
            carry = torch.baddbmm(dh*z1, dg, w)*k
            d_gi.append(di)
        d_gi = torch.stack(d_gi[::-1])
        d_g = torch.cat((d_gi[..., :2*size], d_gi[..., 2*size:]*r), -1)
        flat = lambda q: q.transpose(0, 1).flatten(1, 2)                 # noqa: E731  [G, T*K, ..]
        return d_gi, carry, flat(d_g).transpose(1, 2) @ flat(hp), d_g.sum((0, 1, 2)), None


def unroll_many(x, h0, weights, clear, together=None):
    """unroll() for several characters, each with weights of its own; every argument is a list, one entry a character.

    On a GPU a loop over T costs the same for one character as for twenty, so there many of them run side by side."""
    if not (x[0].is_cuda and len(x) > 4 if together is None else together):
        return zip(*(unroll(*q[:2], q[2], q[3]) for q in zip(x, h0, weights, clear)))
    with torch.autocast(x[0].device.type, enabled=False):
        gi = torch.cat([F.linear(q.float(), w[0], w[2]) for q, w in zip(x, weights)], 1)
        many = [q.shape[1] for q in x]
        g, k = len(x), max(many)
        at = torch.cat([torch.arange(n)+i*k for i, n in enumerate(many)]).to(gi.device)
        wide = lambda q: q.new_zeros(*q.shape[:-2], g*k, q.shape[-1]).index_copy(-2, at, q).unflatten(-2, (g, k))      # noqa: E731
        out = _SideBySide.apply(wide(gi), wide(torch.cat(h0).float()), torch.stack([w[1] for w in weights]), weights[0][3],
                                wide((~torch.cat(clear, 1))[..., None].float()))
        out = out.flatten(1, 2).index_select(1, at).split(many, 1)
        return out, [q[-1] for q in out]


class State(NamedTuple):
    opp: torch.Tensor
    fast: torch.Tensor
    slow: torch.Tensor
    film: torch.Tensor | None               # cached until kit_changed; live only


class Belief(NamedTuple):
    tactic: torch.Tensor                    # [N, 3, TACTICS] logits, sigmoid
    x: torch.Tensor                         # [N, 3, N_X] logits, softmax
    y: torch.Tensor
    soon: torch.Tensor                      # [N, SOON] logits, sigmoid
    tech: torch.Tensor                      # [N, TECH] logits, softmax


def _stem(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.SiLU())


class Block(nn.Module):
    """Pre-norm SwiGLU, FiLM on the normalised input."""

    def __init__(self, d, ff):
        super().__init__()
        self.norm, self.w12, self.w3 = nn.LayerNorm(d), nn.Linear(d, 2*ff), nn.Linear(ff, d)

    def forward(self, h, gamma, beta):
        u, v = self.w12(self.norm(h)*(1+gamma)+beta).chunk(2, -1)
        return h+self.w3(F.silu(u)*v)


class Attend(nn.Module):
    """Attention over a few tokens and one learned empty token, so that a row without tokens is no special case."""

    def __init__(self, d_q, d, heads=4):
        super().__init__()
        self.h, self.q, self.kv, self.o = heads, nn.Linear(d_q, d), nn.Linear(d, 2*d), nn.Linear(d, d)
        self.none = nn.Parameter(torch.zeros(d))

    def forward(self, q, t, mask):
        n, k, d = t.shape
        t = torch.cat((t, self.none.expand(n, 1, d)), 1)
        mask = F.pad(mask, (0, 1), value=True)
        m = q.shape[1]
        kv = self.kv(t).view(n, k+1, 2, self.h, d//self.h)
        a = F.scaled_dot_product_attention(self.q(q).view(n, m, self.h, d//self.h).transpose(1, 2),
                                           kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2),
                                           attn_mask=mask[:, None, None])
        return self.o(a.transpose(1, 2).reshape(n, m, d))


class Tokens(nn.Module):
    """Object rows -> tokens; pooled later, once the query is known."""

    def __init__(self, raw, d_emb, d, mix):
        super().__init__()
        self.inp = _stem(raw+d_emb, d)
        self.mix = Attend(d, d) if mix else None

    def forward(self, raw, emb):
        mask = raw[..., 0] > 0.5
        t = self.inp(torch.cat((raw, emb), -1))*mask[..., None]
        if self.mix is not None:
            t = (t+self.mix(t, t, mask))*mask[..., None]
        return t, mask, t.amax(1)


class Policy(nn.Module):
    """The part that differs between my characters."""

    def __init__(self, d, ff, blocks, d_slow):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, ff) for _ in range(blocks))
        self.gru = nn.GRUCell(d, d)
        self.fuse = _stem(2*d+d_slow, d)
        # heads; the first answer decides which of the others are asked
        self.prefix, self.finish = nn.Linear(d, N_PREFIX), nn.Linear(d, N_FINISH)
        self.stick = nn.Linear(d+2, N_STICK)
        self.chord = nn.Sequential(nn.Linear(d+N_STICK, 128), nn.SiLU(), nn.Linear(128, N_CHORD))
        self.hold = nn.Sequential(nn.Linear(d+N_STICK+N_CHORD, 64), nn.SiLU(), nn.Linear(64, N_HOLD))
        with torch.no_grad():
            for m in (self.prefix, self.finish, self.stick, self.chord[2], self.hold[2]):
                m.weight.mul_(0.1)
                m.bias.zero_()

    def forward(self, what, *args):
        return getattr(self, what)(*args)

    def deep(self, z, film):
        for i, block in enumerate(self.blocks):
            z = block(z, film[:, i, 0], film[:, i, 1])
        return z

    def out(self, h_fast, z, h_slow):
        return self.fuse(torch.cat((h_fast, z, h_slow), -1))

    def head_stick(self, f, root):
        """root: 0 after `none`, 1 after `drop`."""
        return self.stick(torch.cat((f, F.one_hot(root, 2).to(f)), -1))

    def head_chord(self, f, stick):
        return self.chord(torch.cat((f, F.one_hot(stick, N_STICK).to(f)), -1))

    def head_hold(self, f, stick, chord):
        return self.hold(torch.cat((f, F.one_hot(stick, N_STICK).to(f), F.one_hot(chord, N_CHORD).to(f)), -1))

    def answers(self, f, root, stick, chord):
        """All heads with the later ones conditioned on given answers (training)."""
        return (self.prefix(f), self.finish(f), self.head_stick(f, root), self.head_chord(f, stick),
                self.head_hold(f, stick, chord))


USES = {"deep": "blocks", "out": "fuse", "answers": ("prefix", "finish", "stick", "chord", "hold")}       # weights by method


class Residual(nn.Module):
    """One character's additions to the matrices of a Policy: name -> low-rank pair or full matrix."""

    def __init__(self, policy, rank):
        super().__init__()
        self.names, self.low, self.full = [], nn.ParameterDict(), nn.ParameterDict()
        for name, p in policy.named_parameters():
            if p.dim() != 2:
                continue
            key = name.replace(".", "/")
            self.names.append(name)
            if name.startswith(("blocks", "gru", "fuse")):
                self.low[key+"/a"] = nn.Parameter(torch.randn(rank, p.shape[1])*0.02)
                self.low[key+"/b"] = nn.Parameter(torch.zeros(p.shape[0], rank))
            else:
                self.full[key] = nn.Parameter(torch.zeros_like(p))

    def delta(self, name):
        key = name.replace(".", "/")
        return self.full[key] if key in self.full else self.low[key+"/b"] @ self.low[key+"/a"]


class ActorV15(nn.Module):
    def __init__(self, d=384, ff=512, blocks=3, d_opp=192, d_slow=128, d_belief=64, own=tuple(range(20)), rank=32):
        super().__init__()
        self.config = dict(d=d, ff=ff, blocks=blocks, d_opp=d_opp, d_slow=d_slow, d_belief=d_belief, own=tuple(own), rank=rank)
        self.d, self.d_opp, self.d_slow = d, d_opp, d_slow
        s, n = {k: v[-1] for k, v in FV.SHAPES.items()}, FV.N_IDS
        self.char, self.act = nn.Embedding(n["chars"], 32), nn.Embedding(n["acts"], 64)
        self.card, self.obj = nn.Embedding(n["card_id"], 32), nn.Embedding(n["obj_e_id"], 24)
        self.sky = nn.Embedding(n["weather_id"], 16)
        for e in (self.char, self.act, self.card, self.obj, self.sky):
            nn.init.normal_(e.weight, std=0.1)
        self.i_cap = FV.SHAPES["install"][0]
        # shared encoders
        self.card_in = _stem(s["cards"]+32, 64)
        self.enemy = Tokens(s["obj_e"], 24, 96, True)
        self.own = Tokens(s["obj_b"], 24, 48, False)
        self.install_in = _stem(s["install"]+24*n_rows("install_id"), 96)
        self.sky_in = _stem(s["weather"]+32, 48)
        self.rel_in = _stem(s["rel"]+s["guard"], 128)
        # opponent stream: their body, front card, objects, relation, and what I am doing (are they in guard stun, am I open)
        self.opp_in = _stem(s["opp"]+64+32+32+64+96+128+48+64, 256)
        self.opp_gru = nn.GRUCell(256, d_opp)
        self.b_tactic = nn.Linear(d_opp, len(HORIZONS)*len(TACTICS))
        self.b_x, self.b_y = nn.Linear(d_opp, len(HORIZONS)*N_X), nn.Linear(d_opp, len(HORIZONS)*N_Y)
        self.b_soon, self.b_tech = nn.Linear(d_opp, len(SOON)), nn.Linear(d_opp, len(TECH))
        self.b_out = _stem(len(HORIZONS)*(len(TACTICS)+N_X+N_Y)+len(SOON)+len(TECH), d_belief)
        # policy stream
        self.self_in = _stem(s["self"]+s["prefix"]+64+32+32, 256)
        self.keys_in = nn.Linear(KEYS.SIZE, 256, bias=False)
        nn.init.zeros_(self.keys_in.weight)
        d_q = 256+128+d_opp
        self.enemy_at, self.own_at = Attend(d_q, 96), Attend(d_q, 48)
        self.trunk = nn.Linear(d_q+d_belief+4*64+2*96+2*48+96+48, d)
        self.film_in = nn.Sequential(nn.Linear(s["kit"]+s["profile"]+2*32+2*16+2*32, 256), nn.SiLU(),
                                     nn.Linear(256, 2*d*blocks))
        nn.init.zeros_(self.film_in[2].weight)
        nn.init.zeros_(self.film_in[2].bias)
        self.slow_gru = nn.GRUCell(256+d_opp, d_slow)
        self.policy = Policy(d, ff, blocks, d_slow)
        self.residual = nn.ModuleDict({str(c): Residual(self.policy, rank) for c in own})
        with torch.no_grad():
            self.self_in[0].weight[:, list(FV.NATIVE_ONLY.get("self", ()))] = 0.0
            self.opp_in[0].weight[:, list(FV.NATIVE_ONLY.get("opp", ()))] = 0.0

    # ---------------------------------------------------------- pieces; every x is [N, ...]
    def film(self, x):
        """[N, blocks, 2, d]. Reads features_v15.SLOW_INPUTS and nothing else."""
        z = torch.cat((x["kit"], x["profile"], self.char(x["chars"]).flatten(1), self.sky(x["weather_id"]).flatten(1),
                       self.card(x["spell_id"]).flatten(1)), -1)
        return self.film_in(z).view(-1, len(self.policy.blocks), 2, self.d)

    def encode(self, x):
        """All that needs no memory."""
        c, a = self.char(x["chars"]), self.act(x["acts"])
        spell = self.card(x["spell_id"])
        cards = self.card_in(torch.cat((x["cards"], self.card(x["card_id"])), -1))
        cards = cards*(x["cards"].abs().amax(-1, keepdim=True) > 0)
        rel = self.rel_in(torch.cat((x["rel"], x["guard"]), -1))
        sky = self.sky_in(torch.cat((x["weather"], self.sky(x["weather_id"]).flatten(1)), -1))
        enemy, e_mask, e_max = self.enemy(x["obj_e"], self.obj(x["obj_e_id"]))
        own, o_mask, o_max = self.own(x["obj_b"], self.obj(x["obj_b_id"]))
        me = self.self_in(torch.cat((x["self"], x["prefix"], a[:, 0], c[:, 0], spell[:, 0]), -1))+self.keys_in(x["keys"])
        opp = self.opp_in(torch.cat((x["opp"], a[:, 1], c[:, 1], spell[:, 1], cards[:, 5], e_max, rel, sky, a[:, 0]), -1))
        installs = self.install_in(torch.cat((x["install"], self.obj(x["install_id"]).flatten(1)), -1))
        pool = torch.cat((cards[:, 0], cards[:, 5], cards[:, :5].amax(1), cards[:, 5:].amax(1), e_max, o_max, installs, sky), -1)
        return dict(me=me, opp=opp, rel=rel, pool=pool, enemy=enemy, e_mask=e_mask, own=own, o_mask=o_mask)

    def belief(self, h_opp):
        n, k = h_opp.shape[0], len(HORIZONS)
        return Belief(self.b_tactic(h_opp).view(n, k, -1), self.b_x(h_opp).view(n, k, -1), self.b_y(h_opp).view(n, k, -1),
                      self.b_soon(h_opp), self.b_tech(h_opp))

    def join(self, e, h_opp, b: Belief):
        """What the policy starts from."""
        with torch.no_grad():
            told = torch.cat((b.tactic.sigmoid().flatten(1), b.x.softmax(-1).flatten(1), b.y.softmax(-1).flatten(1),
                              b.soon.sigmoid(), b.tech.softmax(-1)), -1)
        q = torch.cat((e["me"], e["rel"], h_opp), -1)
        return self.trunk(torch.cat((q, self.b_out(told), e["pool"], self.enemy_at(q[:, None], e["enemy"], e["e_mask"])[:, 0],
                                     self.own_at(q[:, None], e["own"], e["o_mask"])[:, 0]), -1))

    # ---------------------------------------------------------- characters
    def _as(self, char, what, *args):
        """Policy method `what` with that character's residuals. Without residuals (merged) the plain weights."""
        if not self.residual:
            return self.policy(what, *args)
        own, base = self.residual[str(char)], dict(self.policy.named_parameters())
        return functional_call(self.policy, {n: base[n]+own.delta(n) for n in own.names if n.startswith(USES[what])}, (what, *args))

    def _gru(self, char):
        w = _weights(self.policy.gru)
        if not self.residual:
            return w
        own = self.residual[str(char)]
        return w[0]+own.delta("gru.weight_ih"), w[1]+own.delta("gru.weight_hh"), *w[2:]

    def answers(self, f, char, root, stick, chord):
        """Head logits for decision rows f [N, d]; char [N] as the game numbers them.

        Order: prefix, finish, stick, chord, hold."""
        out = None
        for c in _present(char):
            i = torch.nonzero(char == c)[:, 0]
            part = self._as(c, "answers", f[i], root[i], stick[i], chord[i])
            if out is None:
                out = [q.new_zeros(len(f), q.shape[-1]) for q in part]
            out = [o.index_copy(0, i, q) for o, q in zip(out, part)]
        return out

    @torch.no_grad()
    def merged(self, char):
        """A copy that plays one character, residuals folded in."""
        net = copy.deepcopy(self)
        own, base = net.residual[str(char)], dict(net.policy.named_parameters())
        for n in own.names:
            base[n] += own.delta(n)
        net.residual = nn.ModuleDict()
        return net.eval()

    # ---------------------------------------------------------- live
    def initial(self, n=1):
        p = self.trunk.weight
        return State(p.new_zeros(n, self.d_opp), p.new_zeros(n, self.d), p.new_zeros(n, self.d_slow), None)

    def step(self, x, state: State | None):
        """One frame of ONE match with a merged network -> (features for the heads, belief, new state)."""
        if self.residual:
            raise RuntimeError("merged(character) first")
        s = state if state is not None else self.initial()
        slow_step, kit_changed, round_start = (bool(x["flags"][0, _FLAG[n]]) for n in INPUT_FLAGS)
        h_opp, h_fast = (torch.zeros_like(s.opp), torch.zeros_like(s.fast)) if round_start else (s.opp, s.fast)
        film = self.film(x) if s.film is None or kit_changed else s.film
        e = self.encode(x)
        h_opp = self.opp_gru(e["opp"], h_opp)
        b = self.belief(h_opp)
        z = self.policy.deep(self.join(e, h_opp, b), film)
        h_slow = self.slow_gru(torch.cat((e["me"], h_opp), -1), s.slow) if slow_step else s.slow
        h_fast = self.policy.gru(z, h_fast)
        return self.policy.fuse(torch.cat((h_fast, z, h_slow), -1)), b, State(h_opp, h_fast, h_slow, film)

    # ---------------------------------------------------------- training
    def sequence(self, x, state: State | None = None, new_match=None):
        """x: [T, B, ...] -> (features [T, B, d], Belief with leading T*B, final State). Same numbers as step().

        new_match [T, B] bool: rows where another match begins; all three memories are cleared before them.
        """
        t, b = x["flags"].shape[:2]
        x = {k: v.flatten(0, 1) for k, v in x.items()}
        flag = lambda n: x["flags"][:, _FLAG[n]].bool().view(t, b)       # noqa: E731
        clear = flag("round_start")
        if new_match is not None:
            clear = clear | new_match
        s = state if state is not None else self.initial(b)
        # FiLM inputs change only on kit_changed rows: compute those once and hand the result on.
        fresh = flag("kit_changed").clone()
        fresh[0] = True
        if new_match is not None:
            fresh |= new_match
        rows = fresh.T.reshape(-1)                                        # match after match
        at = torch.nonzero(rows)[:, 0]
        film = self.film({k: x[k][(at % t)*b+at // t] for k in FV.SLOW_INPUTS})
        film = film[(rows.cumsum(0)-1).view(b, t).T.reshape(-1)]
        e = self.encode(x)
        h_opp, last_opp = unroll(e["opp"].view(t, b, -1), s.opp, _weights(self.opp_gru), clear)
        h_opp = h_opp.flatten(0, 1)
        belief = self.belief(h_opp)
        z = self.join(e, h_opp, belief)
        h_slow, last_slow = _gated(torch.cat((e["me"], h_opp), -1).view(t, b, -1), flag("slow_step"), s.slow, self.slow_gru,
                                   new_match)
        z, film = z.view(t, b, -1), film.view(t, b, *film.shape[1:])
        char = x["chars"].view(t, b, 2)[0, :, 0]-1                       # the feature is the game's number + 1
        who = _present(char)
        groups = [torch.nonzero(char == c)[:, 0] for c in who]
        deep = [self._as(c, "deep", z[:, i].flatten(0, 1), film[:, i].flatten(0, 1)).view(t, len(i), -1) for c, i in zip(who, groups)]
        h_fast, last_fast = unroll_many(deep, [s.fast[i] for i in groups], [self._gru(c) for c in who], [clear[:, i] for i in groups])
        feat = [self._as(c, "out", h, q, h_slow[:, i]) for c, h, q, i in zip(who, h_fast, deep, groups)]
        back = torch.cat(groups).argsort()
        return torch.cat(feat, 1)[:, back], belief, State(last_opp, torch.cat(last_fast)[back], last_slow, None)


class ContactAux(nn.Module):
    """Training only: when the next contact within 32 frames comes and how it ends. Never fed back, never run live."""
    BANDS, OUTCOMES = 8, ("i_hit", "i_am_blocked", "i_am_hit", "i_block")

    def __init__(self, d=384):
        super().__init__()
        self.when = nn.Linear(d, self.BANDS*len(self.OUTCOMES)+1)          # last class: none within 32 frames
        self.chase = nn.Linear(d, 1)                                       # does a hit lead to another hit
        self.swing = nn.Linear(d, 1)                                       # net damage of the exchange / 1000

    def forward(self, f):
        return self.when(f), self.chase(f)[..., 0], self.swing(f)[..., 0]


def _present(char):
    return sorted(set(char.tolist()))


def n_rows(key):
    return len(FV.INT_BLOCKS[key])


def _gated(x, on, h, cell, new_match, fused=None):
    """GRU that moves only where `on`; the rows in between repeat its last state. Only the moving rows are unrolled."""
    t, b, _ = x.shape
    m = int(on.sum(0).max())
    order = on.cumsum(0)                                                  # how many steps were made up to here
    gone = clear = None
    if new_match is not None:
        row = torch.arange(1, t+1, device=x.device)[:, None]
        stepped, cleared = (row*on).cummax(0)[0], (row*new_match).cummax(0)[0]
        gone = cleared > stepped                                          # cleared and not moved since
        clear = on & (cleared > torch.cat((torch.zeros_like(stepped[:1]), stepped[:-1])))
    out = h[None]
    if m:
        slot = torch.where(on, order-1, m)                                # row m collects the rows that stand still
        pack = lambda v: v.new_zeros(m+1, *v.shape[1:]).scatter(0, slot if v.dim() == 2 else slot[..., None].expand_as(v), v)[:m]   # noqa: E731
        out = torch.cat((out, unroll(pack(x), h, _weights(cell), None if clear is None else pack(clear), fused)[0]))
    seq = out.gather(0, order[..., None].expand(t, b, h.shape[-1]))
    if gone is not None:
        seq = seq*(~gone)[..., None]
    return seq, seq[-1]


# ------------------------------------------------------------------ inputs
def tensors(features):
    """features_v15 output of one frame -> tensors with a leading 1. Copies: the arrays are reused every frame."""
    out = {}
    for k in INPUT_FLOATS:
        out[k] = torch.from_numpy(features[k].astype("float32", copy=True)).unsqueeze(0)
    for k in INPUT_IDS:
        out[k] = torch.from_numpy(features[k].astype("int64", copy=True)).unsqueeze(0)
    out["flags"] = torch.tensor([[bool(q) for q in features["flags"]]])
    return out


def parameters(module):
    return sum(p.numel() for p in module.parameters())
