"""V15 in a live match: LiveV15 around ActorV15, one key per frame.

  pilot = PilotV15(LiveNet(net, char), side);  key = pilot(frame, ext)
  pilot.rollback(corrected_packets)       keys already sent stay as they were, only the memory is rebuilt

Heads are asked in the order Plan.ask() gives, never on a forced tick, and always under the plan's mask.

The network runs as traced and frozen graphs (LiveNet). Everything that branches in ActorV15.step() branches
here in Python instead: clearing at a round start, the cached FiLM, whether the slow memory moves.
"""
from __future__ import annotations

import math
import warnings

import torch
from torch import nn

from . import model_v15 as M
from . import v15_action as X
from .live_v15 import LiveV15

ROOTS = {"prefix": X.MOTIONS, "finish": M.FINISH}
_NEEDS_KEYS = (X.NONE, X.DROP)


def _pick(logits, allowed, rng, temperature):
    """Index into logits; rng None is greedy. Plain Python: one row of at most 14 numbers."""
    row = logits[0].tolist()
    ks = range(len(row)) if allowed is None else allowed
    if rng is None:
        return max(ks, key=row.__getitem__)
    top = max(row[k] for k in ks)
    w = [math.exp((row[k]-top)/temperature) for k in ks]
    u, last = rng.random()*sum(w), None
    for k, p in zip(ks, w):
        last, u = k, u-p
        if u < 0:
            break
    return last


def decide(net, out, plan, rng=None, temperature=1.0):
    """out: first item of LiveNet.step() -> answers for Executor.step()"""
    if plan.root is None:
        return ()
    f, prefix, finish, sticks = out
    names = ROOTS[plan.root.name]
    k = _pick(prefix if plan.root.name == "prefix" else finish, [names.index(c) for c in plan.root.choices], rng, temperature)
    if names[k] not in _NEEDS_KEYS:
        return (names[k],)
    one = lambda i: torch.tensor([i])                                       # noqa: E731
    d = _pick(sticks[int(names[k] == X.DROP)][None], None, rng, temperature)
    c = _pick(net.head_chord(f, one(d)), None, rng, temperature)
    h = _pick(net.head_hold(f, one(d), one(c)), None, rng, temperature)
    return names[k], X.STICKS[d], X.CHORDS[c], X.HOLDS[h]


_CORE = tuple(k for k in M.INPUT_FLOATS+M.INPUT_IDS if k not in ("kit", "profile"))


class _Core(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, h_opp, h_fast, film, *xs):
        net = self.net
        e = net.encode(dict(zip(_CORE, xs)))
        h_opp = net.opp_gru(e["opp"], h_opp)
        b = net.belief(h_opp)
        z = net.policy.deep(net.join(e, h_opp, b), film)
        return (h_opp, net.policy.gru(z, h_fast), z, e["me"], *b)


class _Film(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, *xs):
        return self.net.film(dict(zip(M.FV.SLOW_INPUTS, xs)))


class _Slow(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, me, h_opp, h_slow):
        return self.net.slow_gru(torch.cat((me, h_opp), -1), h_slow)


class _Fuse(nn.Module):
    """Also both first questions and the stick after either of them: cheaper than three more calls."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, h_fast, z, h_slow):
        net = self.net.policy
        f = net.fuse(torch.cat((h_fast, z, h_slow), -1))
        both = net.head_stick(f.expand(2, -1), torch.arange(2))
        return f, net.prefix(f), net.finish(f), both


class _Head(nn.Module):
    def __init__(self, net, name):
        super().__init__()
        self.net, self.name = net, name

    def forward(self, f, *ks):
        return getattr(self.net.policy, self.name)(f, *ks)


class LiveNet:
    """Frozen copy of an ActorV15 for one character; same numbers as ActorV15.merged(char).step()."""

    def __init__(self, net: M.ActorV15, char):
        net = net.merged(char)
        self.char = char
        self.net = net
        x = {k: torch.zeros((1, *M.FV.SHAPES[k])) for k in M.INPUT_FLOATS}
        x.update({k: torch.zeros((1, len(M.FV.INT_BLOCKS[k])), dtype=torch.long) for k in M.INPUT_IDS})
        for k in ("obj_e", "obj_b"):
            x[k][:, :3, 0] = 1.0
        s = net.initial()
        self._film = self._freeze(_Film(net), *(x[k] for k in M.FV.SLOW_INPUTS))
        with torch.inference_mode():
            film = self._film(*(x[k] for k in M.FV.SLOW_INPUTS))
        self._core = self._freeze(_Core(net), s.opp, s.fast, film, *(x[k] for k in _CORE))
        self._slow = self._freeze(_Slow(net), torch.zeros(1, 256), s.opp, s.slow)
        self._fuse = self._freeze(_Fuse(net), s.fast, s.fast, s.slow)
        k = torch.zeros(1, dtype=torch.long)
        self._chord = self._freeze(_Head(net, "head_chord"), s.fast, k)
        self._hold = self._freeze(_Head(net, "head_hold"), s.fast, k, k)
        self.zero = net.initial()
        with torch.inference_mode():
            for _ in range(4):
                self.head_hold(*self.step({**x, "flags": torch.ones(1, 4, dtype=torch.bool)}, None)[0][:1], k, k)

    @staticmethod
    def _freeze(module, *example):
        with warnings.catch_warnings(), torch.inference_mode():
            warnings.simplefilter("ignore")
            return torch.jit.freeze(torch.jit.trace(module.eval(), example, check_trace=False).eval())

    def initial(self):
        return self.zero

    def step(self, x, state):
        """-> ((features, prefix logits, finish logits, stick logits [2]), belief, new state)"""
        s = self.zero if state is None else state
        slow_step, kit_changed, round_start = (bool(x["flags"][0, M._FLAG[n]]) for n in M.INPUT_FLAGS)
        h_opp, h_fast = (self.zero.opp, self.zero.fast) if round_start else (s.opp, s.fast)
        film = self._film(*(x[k] for k in M.FV.SLOW_INPUTS)) if s.film is None or kit_changed else s.film
        h_opp, h_fast, z, me, *b = self._core(h_opp, h_fast, film, *(x[k] for k in _CORE))
        h_slow = self._slow(me, h_opp, s.slow) if slow_step else s.slow
        return self._fuse(h_fast, z, h_slow), M.Belief(*b), M.State(h_opp, h_fast, h_slow, film)

    def head_chord(self, f, stick):
        return self._chord(f, stick)

    def head_hold(self, f, stick, chord):
        return self._hold(f, stick, chord)


class PilotV15:
    def __init__(self, net, side, *, greedy=False, temperature=1.0, **live):
        self.net = net
        self.greedy, self.temperature = greedy, temperature
        self.live = LiveV15(side, **live)

    def reset(self, d_react=12, **kw):
        self.live.reset(d_react, **kw)

    def _run(self, tick):
        return self.net.step(M.tensors(tick.features), tick.hidden)

    def think(self, tick):
        with torch.inference_mode():
            return self._run(tick)[2]

    def __call__(self, frame, ext):
        if frame.players[self.live.side].character != self.net.char:
            raise ValueError("this network was merged for another character")
        tick = self.live.observe(frame, ext)
        with torch.inference_mode():
            f, self.belief, hidden = self._run(tick)
            answers = decide(self.net, f, tick.plan, None if self.greedy else self.live.rng(), self.temperature)
        return self.live.act(answers, hidden)

    def rollback(self, packets):
        self.live.rollback(packets, self.think)
