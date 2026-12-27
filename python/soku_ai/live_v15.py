"""One seat of a live V15 match: perception, executor, features, hidden state, 64 ticks of history.

Per tick:  tick = live.observe(frame, ext);  key = live.act(answers, new_hidden)
Rollback:  live.rollback(corrected_packets, think)   between two ticks, before the next observe.

A rollback restores every part to the state before the first corrected tick and
walks forward again. Keys that already went to the game are replayed from
history, never decided again; `think` only rebuilds the recurrent state.

What is cleared when
  new round   nothing here. The views change by themselves; features drop
              spells and per-round trackers and raise the round_start flag, by
              which the network owner clears its fast state. The opponent
              profile and the slow memory stay.
  new match   reset(): everything, including profile, slow memory and the
              reaction delay that is drawn per match.
  attaching in the middle of a fight
              only on a frame where can_start() holds. A contact already under
              way has no visible beginning, so my own state would be unknown.
Netplay rooms with a non-zero input delay are not supported yet: local_delay
is accepted only as 0. Such a room needs the sending adapter of spec 2.3, which
predicts my own body forward and leaves tau alone.
"""
from __future__ import annotations

from collections import deque
import random
from typing import NamedTuple

from .features_v15 import FeaturesV15
from .keys_v15 import PAST, row
from .perception_v15 import HISTORY, ActorView, PerceptionV15
from .v15_action import ZERO, Executor, Plan, replay_labels


class Tick(NamedTuple):
    t: int
    features: dict
    plan: Plan
    hidden: object
    view: ActorView       # what the features were made of; for logs, never for the network


def _features(f, v, plan, history):
    out = f.step(v, plan)
    out["keys"] = row(history, plan.now.face, plan.edges)
    return out


def can_start(frame, side):
    return frame.match_state != 2 or frame.players[side].action < 50


class LiveV15:
    def __init__(self, side, d_react=12, *, seed=None, hidden=None, sample_seed=0, control_stages=(), local_delay=0):
        if local_delay:
            raise NotImplementedError("rooms with an input delay need the sending adapter")
        self.side, self.control_stages = side, control_stages
        self.features = FeaturesV15(side)
        self.reset(d_react, seed=seed, hidden=hidden, sample_seed=sample_seed)

    def reset(self, d_react=12, *, seed=None, hidden=None, sample_seed=0):
        """A new match."""
        self.perception = PerceptionV15(self.side, d_react, seed=seed)
        self.executor = Executor(control_stages=self.control_stages)
        self.features.reset()
        self.hidden, self.sample_seed = hidden, sample_seed
        self._before = deque(maxlen=HISTORY)       # hidden state each tick started from
        self._open, self._blank = None, True

    def _see(self, frame, ext):
        mine = self.executor.state.last            # the key that produced this frame
        sent = (mine, ZERO) if not self.side else (ZERO, mine)
        v = self.executor.inputs(self.perception.step(frame, ext, sent=sent))
        plan = self.executor.plan(v)
        return Tick(v["t"], _features(self.features, v, plan, self.executor.state.history), plan, self.hidden, v)

    def observe(self, frame, ext) -> Tick:
        if self._open is not None:
            raise RuntimeError("the previous tick has no key yet")
        if self._blank and not can_start(frame, self.side):
            raise ValueError("start on a frame where can_start() holds")
        self._open = self._see(frame, ext)
        self._blank = False
        return self._open

    def rng(self):
        """Random numbers of the open tick. The position is the tick itself, so nothing has to be stored."""
        return random.Random((self.sample_seed << 32) | self._open.t)

    def act(self, answers=(), hidden=None):
        """Returns the world key triple to send."""
        tick, self._open = self._open, None
        if tick is None:
            raise RuntimeError("observe first")
        step = self.executor.step(tick.view, answers)
        self._before.append(self.hidden)
        self.hidden = hidden
        return step.key

    def rollback(self, packets, think=None):
        """packets: the corrected (frame, ext) of the last len(packets) ticks, oldest first."""
        n = len(packets)
        if self._open is not None:
            raise RuntimeError("roll back between ticks, not inside one")
        if not 1 <= n <= len(self._before):
            raise ValueError("rollback outside retained history")
        receipts = self.executor.rewind(n)
        self.perception.rewind(n)
        self.features.rewind(n)
        for _ in range(n):
            self.hidden = self._before.pop()
        if think is None and self.hidden is not None:
            raise ValueError("a recurrent caller has to pass think")
        for (frame, ext), receipt in zip(packets, receipts):
            tick = self._see(frame, ext)
            self.executor.replay_sent(tick.view, receipt)
            self._before.append(self.hidden)
            if think is not None:
                self.hidden = think(tick)

    def snapshot(self):
        """Everything needed to continue elsewhere, all immutable."""
        if self._open is not None:
            raise RuntimeError("snapshot between ticks")
        return (self.perception.snapshot(), self.executor.snapshot(), self.features.snapshot(), self.hidden,
                self.sample_seed)

    def restore(self, state):
        p, e, f, self.hidden, self.sample_seed = state
        self.perception.restore(p)
        self.executor.restore(e)
        self.features.restore(f)
        self._before.clear()
        self._open, self._blank = None, False


def offline(packets, side, labels, *, delay=12, control_stages=()):
    """Training rows of a labelled recording: (features, view, plan, step), the same code as live."""
    f, history = FeaturesV15(side), deque(maxlen=PAST)
    for v, plan, step in replay_labels(packets, side, labels, delay=delay, control_stages=control_stages):
        yield _features(f, v, plan, history), v, plan, step
        history.append(step.key)
