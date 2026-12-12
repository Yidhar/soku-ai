"""v13 delay-8 processes (docs/v13_delay_netplay_proposal.md, approved 2026-12-12): the observation lag L and the
own input delay K that BC windows, PPO rollouts and evaluation draw, one generator for all of them.

Observation lag (opponent staleness, live: L = max(F - C, 2), F - C = giuroll speculative frames + 1)
  "walk"  the v13.0-v13.2 env.Delay random walk: target redrawn in [2, 4] every 15-30 frames, +-1 per frame;
  "net"   netplay-like: a base level b ~ NET_BASE (redrawn rarely), +-1 jitter inside [2, b + 1], and bursts (late
          packets): +1 per tick for 2-7 ticks up to LAG_CAP, held 0-8 ticks, then one jump back to the base (the
          rollback). L can grow by at most 1 per tick (the confirmed frame never moves back) and drop by any amount.
  "mix"   per segment / window: walk or net with probability 1/2 each.
Own input delay K (giuroll local delay)
  per match (window) K0 ~ K_WEIGHTS (0..8); rare +-1 steps (the user's +/- keys) with giuroll's semantics:
  +1 = the last executed key is held one more frame, -1 = two frames are simulated in one tick (the player misses
  one observation, nothing is dropped). In BC windows the change probability is raised (P_KCHANGE_WINDOW) so the
  transition is learned at all; PPO / evaluation use P_KSTEP_FRAME per frame.
"""
import random

import numpy as np

LAG_MIN = 2
LAG_CAP = 9
WALK = (4, 2)                         # (delay, delay_min) of the v13.0-v13.2 walk
NET_BASE = ((2, 0.55), (3, 0.33), (4, 0.10), (5, 0.02))   # fitted to live spec+1: 2 52%, 3 38%, 4 8%
P_JITTER = 0.08
P_REBASE = 1.0 / 600
P_BURST = 1.0 / 240
BURST_CLIMB = (2, 7)
BURST_HOLD = (0, 8)
K_MAX = 8
K_WEIGHTS = np.array([0.40, 0.10, 0.30, 0.10, 0.02, 0.02, 0.02, 0.02, 0.02])
P_KCHANGE_WINDOW = 0.15
P_KSTEP_FRAME = 1.0 / 3600
PROCESS_NAMES = ("walk", "net", "mix")


def _draw_base(rng, n):
    vals = np.array([v for v, _ in NET_BASE])
    p = np.array([q for _, q in NET_BASE])
    return vals[rng.choice(len(vals), n, p=p / p.sum())]


def net_lags(rng, B, T, warm=96):
    """int [B, T] netplay-like lags (vectorized over B), the last T ticks of warm + T steps from a base start."""
    base = _draw_base(rng, B)
    L = base.copy()
    climb = np.zeros(B, np.int64)
    hold = np.full(B, -1, np.int64)
    out = np.empty((B, T), np.int64)
    for t in range(warm + T):
        u = rng.random((B, 5))
        # rare re-draw of the base level (a different connection quality)
        reb = u[:, 0] < P_REBASE
        if reb.any():
            base = np.where(reb, _draw_base(rng, B), base)
        bursting = climb > 0
        holding = (~bursting) & (hold >= 0)
        free = ~bursting & ~holding
        # bursts: +1 per tick while climbing, then hold, then drop to the base in one tick
        L = np.where(bursting, np.minimum(L + 1, LAG_CAP), L)
        climb = np.where(bursting, climb - 1, climb)
        ended = bursting & (climb == 0)
        hold = np.where(ended, rng.integers(BURST_HOLD[0], BURST_HOLD[1] + 1, B), hold)
        drop = holding & (hold == 0)
        L = np.where(drop, base, L)
        hold = np.where(holding, hold - 1, hold)
        start = free & (u[:, 1] < P_BURST)
        climb = np.where(start, rng.integers(BURST_CLIMB[0], BURST_CLIMB[1] + 1, B), climb)
        # otherwise: towards the base (+1 per tick up, any drop down), else +-1 jitter inside [2, base + 1]
        calm = free & ~start
        up = calm & (L < base)
        L = np.where(up, L + 1, L)
        down = calm & (L > base + 1)
        L = np.where(down, base, L)
        jit = calm & ~up & ~down & (u[:, 2] < P_JITTER)
        step = np.where(u[:, 3] < 0.5, -1, 1)
        L = np.where(jit, np.clip(L + step, LAG_MIN, base + 1), L)
        if t >= warm:
            out[:, t - warm] = L
    return out


def walk_lags(rng, B, T, warm=64):
    """int [B, T] lags of the v13.0-v13.2 walk (env.Delay(4, min 2)) - same law, numpy generator."""
    n, lo = WALK
    L = rng.integers(lo, n + 1, B)
    target = L.copy()
    rem = rng.integers(15, 31, B)
    out = np.empty((B, T), np.int64)
    for t in range(warm + T):
        z = rem == 0
        target = np.where(z, rng.integers(lo, n + 1, B), target)
        rem = np.where(z, rng.integers(15, 31, B), rem) - 1
        L = L + (target > L) - (target < L)
        if t >= warm:
            out[:, t - warm] = L
    return out


def k_schedule(rng, B, T, p_change=P_KCHANGE_WINDOW):
    """BC windows of T decisions: (K [B, T], obs_offset [B, T]). K0 ~ K_WEIGHTS; with p_change one +-1 step at a
    random decision c in [1, T): +1 (hold) keeps observations consecutive, -1 (two frames in one tick) skips one
    observation frame from c on. Label frame of decision i = obs_offset + K (consecutive across a -1, +2 across a +1:
    the held frame is no decision's target)."""
    K0 = rng.choice(K_MAX + 1, B, p=K_WEIGHTS / K_WEIGHTS.sum())
    ch = rng.random(B) < p_change
    c = rng.integers(1, max(T, 2), B)
    d = np.where(rng.random(B) < 0.5, -1, 1)
    d = np.where(K0 == 0, 1, np.where(K0 == K_MAX, -1, d))
    d = np.where(ch, d, 0)
    i = np.arange(T)[None, :]
    after = i >= c[:, None]
    K = K0[:, None] + d[:, None] * after
    off = i + ((d[:, None] == -1) & after)
    return K.astype(np.int64), off.astype(np.int64)


def window_processes(rng, B, T, p_net=0.5, p_kchange=P_KCHANGE_WINDOW):
    """Per-window delay-8 draws for BC: dict(K, off [B, T], net bool [B], lag [B, T] (net windows; walk windows use
    the label store's stored walk, lag -1))."""
    K, off = k_schedule(rng, B, T, p_kchange)
    net = rng.random(B) < p_net
    lag = np.full((B, T), -1, np.int64)
    if net.any():
        lag[net] = net_lags(rng, int(net.sum()), T)
    return dict(K=K, off=off, net=net, lag=lag)


def pending_targets(K, off):
    """For decision i of a window: the label-frame offsets (relative to the window start) whose executed keys sit in
    the pending queue, oldest first: decisions i - K_i .. i - 1 target frame u_j + 1 (u_j = off_j + K_j; before the
    window K and the one-frame-per-decision pace are extended backwards). int [B, T, K_MAX], valid where q < K_i."""
    B, T = K.shape
    u = off + K                                                    # [B, T]
    q = np.arange(K_MAX)[None, None, :]
    j = np.arange(T)[None, :, None] - K[:, :, None] + q            # decision index of slot q
    u0 = u[:, :1, None]
    uj = np.where(j >= 0, np.take_along_axis(u[:, :, None].repeat(K_MAX, 2), np.clip(j, 0, T - 1), 1), u0 + j)
    return uj + 1


class NetLag:
    """Scalar netplay-like lag process (the law of net_lags, one tick per next()); env.Delay's "net" mode."""

    def __init__(self, seed=None, warm=96):
        self.rng = np.random.default_rng(seed if seed is not None else random.getrandbits(63))
        self.base = int(_draw_base(self.rng, 1)[0])
        self.L, self.climb, self.hold = self.base, 0, -1
        for _ in range(warm):
            self.next()

    def next(self):
        r = self.rng
        u = r.random(5)
        if u[0] < P_REBASE:
            self.base = int(_draw_base(r, 1)[0])
        if self.climb > 0:
            self.L = min(self.L + 1, LAG_CAP)
            self.climb -= 1
            if self.climb == 0:
                self.hold = int(r.integers(BURST_HOLD[0], BURST_HOLD[1] + 1))
        elif self.hold >= 0:
            if self.hold == 0:
                self.L = self.base
            self.hold -= 1
        elif u[1] < P_BURST:
            self.climb = int(r.integers(BURST_CLIMB[0], BURST_CLIMB[1] + 1))
        elif self.L < self.base:
            self.L += 1
        elif self.L > self.base + 1:
            self.L = self.base
        elif u[2] < P_JITTER:
            self.L = int(np.clip(self.L + (-1 if u[3] < 0.5 else 1), LAG_MIN, self.base + 1))
        return self.L


class KProcess:
    """Per-frame own input delay process for a headless env side: K0 ~ K_WEIGHTS at the match start, then +-1 steps
    with probability p_step per frame (clamped to 0..K_MAX). step() -> change (-1, 0, +1) for this frame."""

    def __init__(self, seed=None, p_step=P_KSTEP_FRAME, weights=K_WEIGHTS):
        self.rng = np.random.default_rng(seed if seed is not None else random.getrandbits(63))
        self.p_step = float(p_step)
        w = np.asarray(weights, np.float64)
        self.K = int(self.rng.choice(len(w), p=w / w.sum()))

    def step(self):
        if self.rng.random() >= self.p_step:
            return 0
        d = -1 if self.rng.random() < 0.5 else 1
        if self.K + d < 0 or self.K + d > K_MAX:
            d = -d
        self.K += d
        return d
