"""v13 behaviour cloning from training blocks (blocks_v13), resumable on preemptible machines.

  python -m soku_ai.bc_v13 --blocks D:/.../blocks --out data/v13/bc_smoke [--steps N] [--batch 512 --chunk 64]

Samples: a window of `chunk` consecutive frames of one player inside a playable segment of a match. Per window:
  * observation delay: the env.Delay random walk (delay 4, min 2: never 0) for the whole segment, seeded by
    (match, side, segment) -> g_opp / ready per frame; hold chunking interrupts follow the same delayed view
    (wire_cache.prepare_v8_segment), so labels and inputs agree;
  * input delay K ~ {2: 50%, 0: 40%, 1: 5%, 3: 5%}: the observation is frame t, the pending slots hold the world keys
    recorded at frames t+1 .. t+K (= what env.InputDelay / run_agent's `decided` queue holds at decision time: the
    last K decisions, executing next), and every target is the K = 0 target of frame t+K (the decision made at t
    executes K frames later). tests/test_v13_bc.py proves this against env.InputDelay on a real match;
  * ext dropout: 5% of windows see no extension packets;
  * targets (K = 0 labels of wire_cache.label_intents_from_cache(with_421) + train_bc.split_hold_runs_v8): intent at
    decision frames, direction / buttons on direct (intent 0) decisions, B/C trigger on skill macros, hold with the
    right-censored survival NLL; aux (true frames): opponent action class at +8 / +15, take-hit / guard-crushed /
    deal-hit within 20 frames, hp difference change over 60 frames, bullet: first contact of an enemy object attack
    box with my hurt box in 1-5 / 6-12 / 13-20 frames or none (assemble_v13.enemy_object_contact; head on the
    enemy threat pool output only);
  * v13.2 anti-copycat / rarity (training windows only; validation and calibration windows keep the data
    distribution and clean inputs): continuous copycat spans (geometric, mean 12 frames, coverage 27.5%) inside
    which the GRU extra's previous executed key is zero and, at K > 0, every pending key slot too (the K one-hot
    stays); windows oversampled by the applied weather of their middle frame (typhoon / sun shower / diamond dust /
    cloudy 3x, other active weathers 1.75x) times 2.5x when they contain a true enemy-object contact within 12
    frames while the opponent's body is not attacking, capped at 4x; h_zero .20; onsets = direction change or a new
    button press (releases excluded), optionally weighted in the direction loss only (default 1.0).
Training: AdamW(6e-4, wd 1e-2, betas .9/.95), linear warm-up 2000 steps, cosine to 3e-5, grad clip 1.0, bf16
autocast (losses fp32), h_dropout .25, pos_weight 2.75 on change-card / spell bits on legal frames, no mirror.
Calibration (exact: fixed point for the intent biases, bisection for the card bits) runs on natural clean windows. The data order is a pure function of (seed, step): a resumed run continues with exactly the batch it would
have seen. Checkpoints every --save-minutes (atomic) and at the end; --resume picks up latest.pt.
"""
import argparse
import hashlib
import json
import math
import os
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import assemble_v13 as A
from . import delay_v13
from .neural_layers import GRU_EXTRA_WIDTH
from .blocks_v13 import BlockSet, find_blocks

HOLD_DURATIONS = (1, 2, 3, 4)
K_CHOICES = np.array([2, 0, 1, 3])
K_PROBS = np.array([0.50, 0.40, 0.05, 0.05])
BTN_CHANGE, BTN_SPELL = 4, 5
AUX_W = dict(opp8=0.03, opp15=0.03, risk20=0.03, hp60=0.01, bullet=0.1)
BULLET_EDGES = (5, 12, 20)          # bullet classes: first enemy-object contact in 1-5 / 6-12 / 13-20 frames, 3 = none
# weather oversampling of training windows (applied weather at the window's middle frame): the mechanic weathers
# typhoon 13 / sun shower 8 / diamond dust 15 / cloudy 2 x WEATHER_HI, every other active weather x WEATHER_OTHER
WEATHER_HI_IDS = (13, 8, 15, 2)
WEATHER_HI, WEATHER_OTHER = 3.0, 1.75
# v13.2 copycat corruption: continuous spans (geometric length, mean COPYCAT_SPAN frames, stationary coverage
# COPYCAT_COVER) inside which the GRU extra's previous executed key and, at K > 0, every pending key slot are zero
COPYCAT_COVER, COPYCAT_SPAN = 0.275, 12.0
H_ZERO = 0.20
# h_zero reset positions (data stream v2, 2026-12-11): "shared" = all reset windows of a step reset at one cut
# c ~ U[chunk/8, chunk - chunk/8] drawn per step on the host (the GRU then runs as 2 fused segments instead of ~50,
# with no device -> host sync to find them); "grid" = c from {chunk/4, chunk/2, 3 chunk/4} (3 shapes: CUDA graphs);
# "independent" = the v13.0-v13.2 stream (each window its own position ~ U[1, chunk)).
RESET_CUTS = ("shared", "grid", "independent")
RESET_CUT = "shared"


def step_reset_cut(mode, chunk, seed, step):
    """The shared reset step of a training step (host int), or None for mode "independent"."""
    if mode == "independent":
        return None
    r = np.random.default_rng([int(seed), int(step), 0x5E7])
    if mode == "grid":
        return int((chunk // 4) * (1 + r.integers(0, 3)))
    lo = max(1, chunk // 8)
    return int(r.integers(lo, chunk - lo + 1))
ONSET_W = 1.0                 # optional: weight of direction-change frames in the direction loss only
POS_WEIGHT = 2.75             # change-card / spell positives on legal frames
BULLET_OVERSAMPLE = 2.5       # windows with a true enemy-object contact within 12 f, opponent body not attacking
OVERSAMPLE_CAP = 4.0          # weather x bullet window weight cap


def bullet_classes(contact, ok, horizon=BULLET_EDGES[-1]):
    """int64 [L]: class of the first contact at t+1 .. t+horizon (0..2 by BULLET_EDGES, 3 = none within the horizon),
    -1 when unknown (the horizon leaves the segment, or a frame before the first contact has no packet)."""
    L = len(contact)
    INF = 1 << 30
    t = np.arange(L)
    first = lambda m: np.r_[np.minimum.accumulate(np.where(m, t, INF)[::-1])[::-1], INF]    # first frame >= j
    nxt = first(np.asarray(contact, bool))
    bad = first(~np.asarray(ok, bool))
    d = nxt[t + 1] - t
    db = bad[t + 1] - t
    cls = np.searchsorted(np.asarray(BULLET_EDGES), d, side="left")      # d in 1..5 -> 0, 6..12 -> 1, 13..20 -> 2
    out = np.where(d <= horizon, cls, 3)
    known = np.where(d <= horizon, db > d, (t + horizon < L) & (db > horizon))
    return np.where(known, out, -1).astype(np.int64)


def air_combo_q(block, g, side):
    """bool per frame g of `side`: an air-combo hit frame - the opponent in hit stun (action 50..96), either fighter
    off the ground, |dx| < 260 (the v4 acceptance slice without its decision-frame condition)."""
    c = block.cache
    opp = 1 - side
    oa = np.asarray(c.p_u16[g, opp, 0], np.int64)
    my, oy = np.asarray(c.p_f32[g, side, 1]), np.asarray(c.p_f32[g, opp, 1])
    dx = np.abs(np.asarray(c.p_f32[g, side, 0], np.float64) - np.asarray(c.p_f32[g, opp, 0], np.float64))
    return (oa >= 50) & (oa <= 96) & ((my > 0) | (oy > 0)) & (dx < 260)


def weather_weight(applied, hi=WEATHER_HI, other=WEATHER_OTHER):
    """Sampling weight per frame from the applied weather (frame_meta[:, 0])."""
    applied = np.asarray(applied, np.int64)
    active = (applied >= 0) & (applied < 21)
    return np.where(np.isin(applied, WEATHER_HI_IDS), hi, np.where(active, other, 1.0))


def _h(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


# ---- index ----------------------------------------------------------------------------------------------------

class Index:
    """Playable segments (block, match, side, seg_s, seg_e in local frames) with sampling weights; train / val by match."""

    def __init__(self, bs: BlockSet, chunk, val_frac=0.05, seed=0, player_cap=300, min_len=None,
                 weather_w=(WEATHER_HI, WEATHER_OTHER), copycat=(COPYCAT_COVER, COPYCAT_SPAN), h_zero=H_ZERO,
                 ext_drop=0.05, bullet_w=BULLET_OVERSAMPLE, cap=OVERSAMPLE_CAP, reset_cut=RESET_CUT, delay8=None,
                 air_w=None):
        """Training-window knobs (validation windows ignore them): weather_w = (hi, other) oversampling of the
        window's middle-frame weather (None: off), bullet_w = oversampling of windows with a true enemy-object
        contact within 12 frames while the opponent's body is not attacking (None / 1: off), the product capped at
        `cap`; copycat = (coverage, mean span) of the copycat corruption spans (None: off), h_zero = share of
        windows with a GRU state reset at a random step, ext_drop = share of windows without extension packets."""
        from .wire_cache import playable_segments_from_cache
        self.bs = bs
        self.chunk = chunk
        self.seed = seed
        self.weather_w = tuple(weather_w) if weather_w else None
        self.bullet_w = float(bullet_w) if bullet_w and bullet_w != 1 else None
        # air_w: oversampling of windows with an air-combo hit frame (air_combo_q; v4 follow-up, None / 1: off)
        self.air_w = float(air_w) if air_w and air_w != 1 else None
        self.cap = float(cap)
        self.copycat = tuple(copycat) if copycat else None
        self.h_zero, self.ext_drop = float(h_zero), float(ext_drop)
        if reset_cut not in RESET_CUTS:
            raise ValueError(f"reset_cut {reset_cut!r}: one of {RESET_CUTS}")
        self.reset_cut = reset_cut
        # delay8 = (share of netplay-lag windows, share of windows with a K step) or None: training windows draw the
        # delay-8 processes (delay_v13.window_processes: K 0..8 per decision, walk / netplay lag); None = v13.2
        self.delay8 = tuple(delay8) if delay8 else None
        need = (min_len or chunk + (A.K_MAX + 4 if self.delay8 else A.K_MAX_OLD + 2))
        rows = []
        pid_count = {}
        for k, m in bs.matches():
            for s in (0, 1):
                pid = int(m.get(f"p{s + 1}_pid", 0) or 0)
                if pid:
                    pid_count[pid] = pid_count.get(pid, 0) + 1
        for k, m in bs.matches():
            b = bs.blocks[k]
            f0, f1 = m["frame_start"], m["frame_end"]
            val = (_h(seed, m["stem"]) % 10000) < val_frac * 10000
            for ss, se in playable_segments_from_cache(b.cache, f0, f1):
                if se - ss < need:
                    continue
                for s in (0, 1):
                    pid = int(m.get(f"p{s + 1}_pid", 0) or 0)
                    w = 1.0 if not pid else min(1.0, player_cap / pid_count[pid])
                    rows.append((k, m["stem"], f0, f1, s, ss, se, w, val))
        if rows and not any(r[8] for r in rows):      # tiny sets: hold out the last match
            last = rows[-1][1]
            rows = [r[:8] + (r[1] == last,) for r in rows]
        self.rows = rows
        self.train = [i for i, r in enumerate(rows) if not r[8]]
        self.val = [i for i, r in enumerate(rows) if r[8]]
        self.need = need
        L = np.asarray([r[6] - r[5] - need for r in rows], np.float64)
        if (self.weather_w or self.bullet_w or self.air_w) and rows:
            L = np.asarray([self._start_weights(i).sum() if not rows[i][8] else L[i] for i in range(len(rows))])
        W = np.asarray([r[7] for r in rows])
        self.p_train = L[self.train] * W[self.train]
        self.p_train /= self.p_train.sum()

    def _bullet_q(self, ri):
        """bool [L] over the row's segment frames: true enemy-object contact within 12 frames (bullet label 0 / 1)
        while the opponent's body is not attacking (true frames). From the label store when built, else computed."""
        memo = self.__dict__.setdefault("_bq_memo", {})
        if ri in memo:
            return memo[ri]
        k, stem, f0, f1, s, ss, se, w, v = self.rows[ri]
        block = self.bs.blocks[k]
        g0, g1 = f0 + ss, f0 + se
        st = label_store(block, self.seed)
        if st is not None:
            y = np.asarray(st["bullet"][g0:g1, s], np.int64)
        else:
            y = bullet_classes(A.enemy_object_contact(block, np.arange(g0, g1), s), np.asarray(block.x.ok[g0:g1], bool))
        oact = np.asarray(block.cache.p_u16[g0:g1, 1 - s, 0], np.int64)
        q = (y >= 0) & (y <= 1) & ~((oact >= 300) & (oact < 700))
        if len(memo) >= 8192:
            memo.pop(next(iter(memo)))
        memo[ri] = q
        return q

    def _start_weights(self, ri):
        """Sampling weight of every valid window start of row ri (weather of the middle frame x bullet contact
        anywhere in the window, capped)."""
        k, stem, f0, f1, s, ss, se, w, v = self.rows[ri]
        n = se - ss - self.need + 1
        wt = np.ones(n)
        if self.weather_w:
            a = f0 + ss + self.chunk // 2
            wt *= weather_weight(np.asarray(self.bs.blocks[k].cache.frame_meta[a:a + n, 0]), *self.weather_w)
        if self.bullet_w:
            cs = np.r_[0, np.cumsum(self._bullet_q(ri))]
            hit = cs[np.arange(n) + self.chunk] - cs[np.arange(n)] > 0
            wt *= np.where(hit, self.bullet_w, 1.0)
        if self.air_w:
            block = self.bs.blocks[k]
            q = air_combo_q(block, np.arange(f0 + ss, f0 + se), s)
            cs = np.r_[0, np.cumsum(q)]
            hit = cs[np.arange(n) + self.chunk] - cs[np.arange(n)] > 0
            wt *= np.where(hit, self.air_w, 1.0)
        return np.minimum(wt, self.cap)

    def _pick_start(self, ri, rng):
        k, stem, f0, f1, s, ss, se, w, v = self.rows[ri]
        if not (self.weather_w or self.bullet_w or self.air_w):
            return ss + int(rng.integers(0, se - ss - self.need + 1))
        cs = np.cumsum(self._start_weights(ri))
        j = int(np.searchsorted(cs, rng.random() * cs[-1], side="right"))
        return ss + min(j, len(cs) - 1)

    def windows(self, step, B, chunk, seed, val=False, cluster=0):
        """B windows (row index, local start, K, ext_drop, h_zero_at, copycat_seed) of a step, a pure function of
        its arguments and the Index knobs. Validation windows: uniform starts, no ext drop / h reset / copycat
        corruption (copycat_seed -1).
        cluster > 0: the batch draws from at most `cluster` blocks (chosen by their sampling mass) so a worker
        touches few memory-mapped blocks per batch."""
        rng = np.random.default_rng([seed, step, int(val)])
        pool = self.val if val else self.train
        if val:
            pick = rng.integers(0, len(pool), B)
        elif cluster:
            blk = np.asarray([self.rows[i][0] for i in self.train])
            mass = np.bincount(blk, weights=self.p_train)
            chosen = rng.choice(len(mass), min(cluster, int((mass > 0).sum())), replace=False, p=mass / mass.sum())
            p = np.where(np.isin(blk, chosen), self.p_train, 0.0)
            pick = rng.choice(len(pool), B, p=p / p.sum())
        else:
            pick = rng.choice(len(pool), B, p=self.p_train)
        out = []
        cut = step_reset_cut(self.reset_cut, chunk, seed, step) if not val else None
        for j in range(B):
            ri = pool[pick[j]]
            k, stem, f0, f1, s, ss, se, w, v = self.rows[ri]
            start = ss + int(rng.integers(0, se - ss - self.need + 1)) if val else self._pick_start(ri, rng)
            K = int(rng.choice(K_CHOICES, p=K_PROBS))
            drop = bool(rng.random() < self.ext_drop) and not val
            hz = int(rng.integers(1, chunk)) if (rng.random() < self.h_zero and not val) else -1
            if hz >= 0 and cut is not None:
                hz = cut                    # every reset window of the step shares the step's cut (other draws unchanged)
            cs = int(rng.integers(0, 1 << 31)) if (self.copycat and not val) else -1
            out.append((ri, start, K, drop, hz, cs))
        if self.delay8 and not val:
            # drawn after (and independently of) the v13.2 draws above, so those stay what they were
            dp = delay_v13.window_processes(np.random.default_rng([seed, step, 8]), B, chunk, *self.delay8)
            out = [w[:2] + (int(dp["K"][j, 0]),) + w[3:] + (dict(K=dp["K"][j], off=dp["off"][j], net=bool(dp["net"][j]),
                                                                  lag=dp["lag"][j]),) for j, w in enumerate(out)]
        return out


# ---- per-segment labels ---------------------------------------------------------------------------------------

class SegmentLabels:
    """K = 0 labels / delayed-view indices of one (match, side, segment); arrays indexed by local t in [0, L)."""

    def __init__(self, block, f0, f1, side, ss, se, seed):
        from .train_bc import split_hold_runs_v8
        from .wire_cache import _label_intents_from_cache, prepare_v8_segment
        c = block.cache
        g0, g1 = f0 + ss, f0 + se
        # not the memoised label_intents_from_cache: its per-cache memo keeps every match's labels (grows with the
        # block); the LabelCache below bounds what is kept
        lbl = _label_intents_from_cache(c, f0, f1, side, retire_spell_intent=True, with_421=True)
        seg = prepare_v8_segment(c, g0, g1, side, 4, 2, f"{seed}:{f0}:{side}:{ss}")
        p8 = np.asarray(c.p_i8[g0:g1 + 1, side])
        face, kx, ky, btns = p8[:, 0], p8[:, 2], p8[:, 3], p8[:, 4].astype(np.int64) & 0xFF
        sup, h_sup, hold_y, cmin = split_hold_runs_v8(kx.tolist(), ky.tolist(), btns.tolist(), face.tolist(), lbl,
                                                      ss, se, np.asarray(seg["intr"]).tolist(), HOLD_DURATIONS,
                                                      base_off=ss)
        L = se - ss
        self.L = L
        self.g_me, self.g_opp, self.ready = seg["g_me"], seg["g_opp"], np.asarray(seg["ready"], bool)
        self.sup = np.asarray(sup, bool)
        self.h_sup = np.asarray(h_sup, bool)
        self.hold_y = np.asarray(hold_y, np.int64)
        self.cmin = np.asarray(cmin, np.int64)
        self.iy = np.asarray([lbl[ss + t][0] for t in range(L)], np.int64)
        self.trig = np.asarray([lbl[ss + t][1] for t in range(L)], np.int64)
        d, b = A.ego_key(kx[1:], ky[1:], btns[1:], face[:-1])        # key executing at t -> t+1, ego at t
        self.dir, self.bits = d, b
        self.kx, self.ky, self.btns, self.face = kx, ky, btns, face   # frames ss .. se (L + 1)
        # legal frames for the change-card / spell bits (hand at t); Cloudy (applied weather 2) takes one off spell
        # cards costing more than 1 (the game keeps the base cost in memory, so it is applied here)
        from . import tables_v13 as T
        cards = np.asarray(c.p_cards[g0:g1, side], np.int64)
        n = (cards < T.NO_CARD).sum(1)
        ci = T.card_index(np.asarray(c.p_i8[g0:g1, side, 1], np.int64)[:, None], cards)
        cost = T.CARD_COST[ci[:, 0]]
        cloudy = (np.asarray(c.frame_meta[g0:g1, 0], np.int64) == 2) & (cards[:, 0] >= 200) & (cost > 1)
        cost = np.where(cloudy, cost - 1, cost)
        self.legal_change = n >= 2
        self.legal_spell = (cards[:, 0] < T.NO_CARD) & (cost <= n)
        # aux targets on true frames, inside this playable segment only (a round end must not leak into the
        # targets of the previous round); only the segment's slice of the block is read
        from .opp_pred import action_class
        opp = 1 - side
        act_o = np.asarray(c.p_u16[g0:g1, opp, 0], np.int64)
        act_m = np.asarray(c.p_u16[g0:g1, side, 0], np.int64)
        hp = np.asarray(c.p_i16[g0:g1, :, 0], np.int64)
        lut = np.asarray([action_class(a) for a in range(1024)], np.int64)
        i = np.arange(L)

        def at(off):
            j = i + off
            ok = j < L
            return np.minimum(j, L - 1), ok
        j8, ok8 = at(8)
        j15, ok15 = at(15)
        self.opp8 = np.where(ok8, lut[np.clip(act_o[j8], 0, 1023)], -1)
        self.opp15 = np.where(ok15, lut[np.clip(act_o[j15], 0, 1023)], -1)
        risk = np.zeros((L, 3), np.float32)
        for k in range(1, 21):
            jk, okk = at(k)
            risk[:, 0] = np.maximum(risk[:, 0], (hp[jk, side] < hp[i, side]) & okk)
            risk[:, 1] = np.maximum(risk[:, 1], np.isin(act_m[jk], (143, 145)) & okk)
            risk[:, 2] = np.maximum(risk[:, 2], (hp[jk, opp] < hp[i, opp]) & okk)
        self.risk = risk
        self.risk_ok = at(20)[1]
        j60, ok60 = at(60)
        diff = hp[:, side] - hp[:, opp]
        self.hp60 = np.where(ok60, (diff[j60] - diff) / 10000.0, 0.0).astype(np.float32)
        self.hp60_ok = ok60
        # bullet aux: time until an enemy object touches my hurt box (segment-bounded, packet frames only)
        g = np.arange(g0, g1)
        self.bullet = bullet_classes(A.enemy_object_contact(block, g, side), np.asarray(block.x.ok[g0:g1], bool))


# ---- precomputed labels (tools/build_labels_v13.py) ---------------------------------------------------------------
# One pass per block and training seed writes every SegmentLabels field of every playable segment, both sides, as
# per-frame arrays [F, 2, ...] next to the block; SegmentLabels then is a memmap slice. The hold targets depend on
# the seeded observation-delay walk (interrupts are seen through the delayed view), hence one store per seed.
LABELS_VERSION = "labels_v13.2"        # .2: + bullet (enemy-object contact class)
LABEL_FIELDS = (("seg_start", "<i4"), ("back", "<i2"), ("ready", "?"), ("sup", "?"), ("h_sup", "?"),
                ("hold_y", "i1"), ("cmin", "i1"), ("iy", "i1"), ("trig", "i1"), ("dir", "i1"), ("bits", "u1"),
                ("legal_change", "?"), ("legal_spell", "?"), ("opp8", "i1"), ("opp15", "i1"), ("risk", "u1"),
                ("risk_ok", "?"), ("hp60", "<f4"), ("hp60_ok", "?"), ("bullet", "i1"))


def labels_dir(block_root, seed):
    return Path(block_root) / f"labels_v13_seed{int(seed)}"


def label_store(block, seed):
    """Memory-mapped precomputed labels of a block for this seed, or None (not built / other version)."""
    key = ("_labels", int(seed))
    if key not in block.__dict__:
        d = labels_dir(block.root, seed)
        st = None
        meta = d / "labels.json"
        if meta.is_file():
            info = json.loads(meta.read_text(encoding="utf-8"))
            if info.get("version") == LABELS_VERSION and int(info.get("seed")) == int(seed) and info.get("complete"):
                st = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n, _ in LABEL_FIELDS}
        block.__dict__[key] = st
    return block.__dict__[key]


class StoredSegmentLabels:
    """SegmentLabels of one (match, side, segment) read from the precomputed store (same attributes and values)."""

    def __init__(self, block, f0, f1, side, ss, se, st):
        c = block.cache
        g0, g1 = f0 + ss, f0 + se
        sl = (slice(g0, g1), side)
        if not (np.asarray(st["seg_start"][sl]) == g0).all():
            raise ValueError(f"precomputed labels do not cover segment {g0}:{g1} side {side}")
        L = se - ss
        self.L = L
        self.g_me = np.arange(g0, g1, dtype=np.int64)
        self.g_opp = self.g_me - np.asarray(st["back"][sl], np.int64)
        self.ready = np.asarray(st["ready"][sl], bool)
        for n in ("sup", "h_sup", "legal_change", "legal_spell", "risk_ok", "hp60_ok"):
            setattr(self, n, np.asarray(st[n][sl], bool))
        for n in ("hold_y", "cmin", "iy", "trig", "dir", "opp8", "opp15", "bullet"):
            setattr(self, n, np.asarray(st[n][sl], np.int64))
        self.bits = ((np.asarray(st["bits"][sl], np.int64)[:, None] >> np.arange(6)) & 1).astype(np.float32)
        self.risk = ((np.asarray(st["risk"][sl], np.int64)[:, None] >> np.arange(3)) & 1).astype(np.float32)
        self.hp60 = np.asarray(st["hp60"][sl], np.float32)
        p8 = np.asarray(c.p_i8[g0:g1 + 1, side])
        self.face, self.kx, self.ky, self.btns = p8[:, 0], p8[:, 2], p8[:, 3], p8[:, 4].astype(np.int64) & 0xFF


def segment_label_arrays(lab, g0):
    """The stored per-frame values of a computed SegmentLabels (inverse of StoredSegmentLabels)."""
    L = lab.L
    pack = lambda b: (b.astype(np.int64) << np.arange(b.shape[1])).sum(1)
    return dict(seg_start=np.full(L, g0), back=lab.g_me - lab.g_opp, ready=lab.ready, sup=lab.sup, h_sup=lab.h_sup,
                hold_y=lab.hold_y, cmin=lab.cmin, iy=lab.iy, trig=lab.trig, dir=lab.dir,
                bits=pack(np.rint(lab.bits)), legal_change=lab.legal_change, legal_spell=lab.legal_spell,
                opp8=lab.opp8, opp15=lab.opp15, risk=pack(np.rint(lab.risk)), risk_ok=lab.risk_ok, hp60=lab.hp60,
                hp60_ok=lab.hp60_ok, bullet=lab.bullet)


class LabelCache:
    def __init__(self, bs, idx, seed, cap=512, use_store=True):
        self.bs, self.idx, self.seed, self.cap = bs, idx, seed, cap
        self.use_store = use_store
        self.memo = {}

    def get(self, ri):
        lab = self.memo.get(ri)
        if lab is None:
            k, stem, f0, f1, s, ss, se, w, v = self.idx.rows[ri]
            block = self.bs.blocks[k]
            st = label_store(block, self.seed) if self.use_store else None
            lab = (StoredSegmentLabels(block, f0, f1, s, ss, se, st) if st is not None
                   else SegmentLabels(block, f0, f1, s, ss, se, self.seed))
            if len(self.memo) >= self.cap:
                self.memo.pop(next(iter(self.memo)))
            self.memo[ri] = lab
        return lab


# One batch = one contiguous uint8 buffer holding every input / target array (views, filled in place): a loader
# worker hands over a single tensor (one shared-memory handle instead of ~35) and nothing is stacked or copied twice.
_G = A.GROUP_DIMS
X_LAYOUT = (("self", "<f4", (_G["self"],)), ("opp", "<f4", (_G["opp"],)), ("rel", "<f4", (_G["rel"],)),
            ("card", "<f4", (_G["card"],)), ("pend", "<f4", (_G["pend"],)), ("weather", "<f4", (_G["weather"],)),
            ("ids", "<i8", (4,)), ("card_idx", "<i8", (10,)), ("weather_ids", "<i8", (2,)),
            ("obj_e", "<f4", (A.E_ENEMY, A.OBJ_DIM)), ("obj_e_act", "<i8", (A.E_ENEMY,)), ("obj_e_mask", "?", (A.E_ENEMY,)),
            ("obj_b", "<f4", (A.E_BACK, A.OBJ_DIM)), ("obj_b_act", "<i8", (A.E_BACK,)), ("obj_b_mask", "?", (A.E_BACK,)),
            ("ext_ok", "<f4", ()), ("extra", "<f4", (GRU_EXTRA_WIDTH,)))
T_LAYOUT = (("sup", "?", ()), ("h_sup", "?", ()), ("iy", "<i8", ()), ("trig", "<i8", ()), ("dir", "<i8", ()),
            ("bits", "<f4", (6,)), ("hold_y", "<i8", ()), ("cmin", "<i8", ()), ("legal_change", "?", ()),
            ("legal_spell", "?", ()), ("opp8", "<i8", ()), ("opp15", "<i8", ()), ("risk", "<f4", (3,)),
            ("risk_ok", "?", ()), ("hp60", "<f4", ()), ("hp60_ok", "?", ()), ("K", "<i8", ()), ("reset", "?", ()),
            ("onset", "?", ()), ("bullet", "<i8", ()), ("dchange", "?", ()))


def _layout(Tn, B):
    out, o = [], 0
    for part, lay in (("x", X_LAYOUT), ("t", T_LAYOUT)):
        for name, dt, tail in lay:
            dt = np.dtype(dt)
            o = (o + 7) // 8 * 8
            n = int(np.prod((Tn, B) + tail)) * dt.itemsize
            out.append((part, name, dt, (Tn, B) + tail, o))
            o += n
    return out, o


def batch_views(buf, Tn, B):
    """(x, tg) dicts of views into a batch buffer (uint8 numpy array or tensor)."""
    if isinstance(buf, torch.Tensor):
        buf = buf.numpy()
    lay, _ = _layout(Tn, B)
    x, tg = {}, {}
    for part, name, dt, shape, o in lay:
        v = buf[o:o + int(np.prod(shape)) * dt.itemsize].view(dt).reshape(shape)
        (x if part == "x" else tg)[name] = v
    return x, tg


def alloc_batch(Tn, B):
    _, size = _layout(Tn, B)
    buf = np.zeros(size, np.uint8)
    return buf, batch_views(buf, Tn, B)


def as_batch(item):
    """A StepData item (buffer, T, B) or an (x, tg) pair -> (x, tg)."""
    if len(item) == 3 and not isinstance(item[0], dict):
        return batch_views(item[0], int(item[1]), int(item[2]))
    return item


def build_batch(bs, idx, labels, wins, chunk, buf_out=None):
    """Inputs [T, B, ...] and targets [T, B, ...] (numpy views of one buffer) of windows from Index.windows.
    buf_out: a list that receives the underlying buffer."""
    from . import model_v13 as M
    Tn, B = chunk, len(wins)
    per_block = {}
    for j, w in enumerate(wins):
        per_block.setdefault(idx.rows[w[0]][0], []).append(j)
    buf, (x, tg) = alloc_batch(Tn, B)
    if buf_out is not None:
        buf_out.append(buf)

    def put(name, j, arr):
        tg[name][:, j] = arr
    ar = np.arange(Tn)
    spans = []
    for k, js in per_block.items():
        block = bs.blocks[k]
        G, S, GO, RD, KK, PD, DR, OP = [], [], [], [], [], [], [], []
        for j in js:
            ri, start, K, drop, hz = wins[j][:5]
            cseed = wins[j][5] if len(wins[j]) > 5 else -1
            dp = wins[j][6] if len(wins[j]) > 6 else None        # delay-8 processes of this window (or None)
            lab = labels.get(ri)
            ss = idx.rows[ri][5]
            t0 = start - ss
            if dp is None:
                Kt = np.full(Tn, K)
                t = np.arange(t0, t0 + Tn)                        # local observation frames
                pt = t[:, None] + 1 + np.arange(A.K_MAX)[None, :] # world keys recorded at t+1 .. t+K
            else:
                Kt = np.asarray(dp["K"], np.int64)
                t = t0 + np.asarray(dp["off"], np.int64)          # observation frames (a -1 step skips one)
                pt = t0 + delay_v13.pending_targets(Kt[None], np.asarray(dp["off"])[None])[0]
            u = t + Kt                                            # K = 0 label frames of these decisions
            if dp is not None and dp["net"]:
                # netplay-like lag: the opponent of frame t is the segment frame t - L (warm-up: the first frame)
                Lt = np.asarray(dp["lag"], np.int64)
                go = lab.g_me[t] - np.minimum(Lt, t)
                rd = t >= Lt
            else:
                go, rd = lab.g_opp[t], lab.ready[t]
            G.append(lab.g_me[t]); GO.append(go); RD.append(rd)
            OP.append(np.asarray(go) - 1 >= lab.g_me[0])          # vertical extrapolation: previous opp frame in segment
            S.append(np.full(Tn, idx.rows[ri][4])); KK.append(Kt); DR.append(np.full(Tn, drop))
            pk = np.zeros((Tn, A.K_MAX, 3), np.int64)
            for q in range(A.K_MAX):
                on = Kt > q
                if not on.any():
                    continue
                f = np.where(on, pt[:, q], t)
                pk[:, q] = np.where(on[:, None], np.stack((lab.kx[f], lab.ky[f], lab.btns[f]), 1), 0)
            PD.append(pk)
            back = lab.g_me[t] - go                               # the opponent's age in frames (explicit lag input)
            sup = lab.sup[u]
            put("sup", j, sup)
            put("h_sup", j, lab.h_sup[u] & sup)
            put("iy", j, lab.iy[u])
            put("trig", j, lab.trig[u])
            # the decision made at t executes at t+K; live (env.Macro) turns its ego direction into world keys with
            # the facing at t, so the ego target is the executed world key seen with face[t]
            d_t, b_t = A.ego_key(lab.kx[u + 1], lab.ky[u + 1], lab.btns[u + 1], lab.face[t])
            put("dir", j, d_t)
            put("bits", j, b_t)
            put("hold_y", j, lab.hold_y[u])
            put("cmin", j, lab.cmin[u])
            put("legal_change", j, lab.legal_change[u])
            put("legal_spell", j, lab.legal_spell[u])
            put("opp8", j, lab.opp8[t])
            put("opp15", j, lab.opp15[t])
            put("risk", j, lab.risk[t])
            put("risk_ok", j, lab.risk_ok[t])
            put("hp60", j, lab.hp60[t])
            put("hp60_ok", j, lab.hp60_ok[t])
            put("bullet", j, lab.bullet[t])
            put("K", j, Kt)
            if hz >= 0:
                tg["reset"][hz, j] = True
            # onset vs the previous decision (the key executing into the label frame u): a direction change or a
            # new button press (0 -> 1); releases do not count
            d_u, b_u = A.ego_key(lab.kx[u], lab.ky[u], lab.btns[u], lab.face[t])
            put("dchange", j, d_t != d_u)
            put("onset", j, (d_t != d_u) | ((b_t > 0.5) & (b_u < 0.5)).any(1))
            if cseed >= 0:
                spans.append((j, copycat_spans(Tn, idx.copycat, cseed), Kt))
            # GRU extra input: the key that executed into frame t (ego), ext flag, K one-hot
            dprev, bprev = A.ego_key(lab.kx[t], lab.ky[t], lab.btns[t], lab.face[t])
            ex = x["extra"][:, j]
            on = dprev >= 0                                       # zeroed frames: no direction one-hot at all
            ex[ar[on], dprev[on]] = 1.0
            ex[:, 9:15] = bprev
            ex[ar, M.EXTRA_K0 + Kt] = 1.0
            ex[:, M.EXTRA_LAG], ex[:, M.EXTRA_LAG_HI] = M.extra_lag(back)
        G, S, GO, RD, OP = (np.stack(v, 1).reshape(-1) for v in (G, S, GO, RD, OP))
        KK, DR = np.stack(KK, 1).reshape(-1), np.stack(DR, 1).reshape(-1)
        PD = np.stack(PD, 1).reshape(-1, A.K_MAX, 3)
        xb = A.assemble(block, G, S, GO, RD, KK, PD, DR, opp_prev_ok=OP)
        whole = len(js) == B
        for kk, v in xb.items():
            if whole:
                x[kk][...] = v.reshape(Tn, B, *v.shape[1:])
            else:
                x[kk][:, js] = v.reshape(Tn, len(js), *v.shape[1:])
    x["extra"][..., 15] = x["ext_ok"]
    for j, m, Kt in spans:           # copycat corruption (after assembly filled the pending slots)
        x["extra"][m, j, :15] = 0.0
        mk = m & (np.broadcast_to(Kt, m.shape) > 0)
        if mk.any():                     # every pending key slot; the K one-hot stays
            pj = x["pend"][:, j]
            pj[np.ix_(mk, A.PEND_SLOT_MASK)] = 0.0
    return x, tg


def copycat_spans(Tn, cfg, cseed):
    """bool [Tn]: frames of a window inside copycat corruption spans. A stationary alternating renewal process
    (spans geometric with mean `span`, gaps geometric with mean span * (1 - cover) / cover), so spans can start
    before the window and the expected coverage is `cover` on every frame."""
    cover, span = cfg
    rng = np.random.default_rng([int(cseed), 0x5BA9])
    gap = span * (1.0 - cover) / cover
    m = np.zeros(Tn, bool)
    on = rng.random() < cover
    t = 0
    while t < Tn:
        n = int(rng.geometric(1.0 / (span if on else gap)))
        if on:
            m[t:t + n] = True
        t += n
        on = not on
    return m


# ---- loss -----------------------------------------------------------------------------------------------------

def hold_nll(hl, hy, cmin):
    log_p = F.log_softmax(hl, -1)
    nll = -log_p.gather(1, hy[:, None])[:, 0]
    for c_val in (2, 3):
        cm = cmin == c_val
        if cm.any():
            ge = [j for j, d in enumerate(HOLD_DURATIONS) if d >= c_val]
            nll = torch.where(cm, -torch.logsumexp(log_p[:, ge], -1), nll)
    return nll


def _wmean(v, w):
    return (v * w).sum() / w.sum().clamp_min(1e-6)


def compute_loss_dynamic(net, x, tg, h_drop=None, pos_weight=POS_WEIGHT, stats=None, onset_w=1.0, cuts=None):
    """The v13.0-v13.2 loss with boolean indexing (heads on the selected rows; a head with no rows is skipped) and
    the evaluation statistics. Reference of compute_loss (equal losses) and the path evaluate / calibrate use."""
    Tn, B = tg["sup"].shape
    h0 = torch.zeros(B, net.cfg["d"], device=x["self"].device)
    feat, hT, trunk, st = net.forward_chunk(x, h0, resets=tg["reset"], h_drop=h_drop, cuts=cuts)
    f = feat.reshape(Tn * B, -1)
    t = {k: v.reshape(Tn * B, *v.shape[2:]) for k, v in tg.items()}
    sup = t["sup"]
    out = {}
    ow = 1.0 + (float(onset_w) - 1.0) * t["dchange"].float() if ("dchange" in t and onset_w != 1.0)         else torch.ones_like(sup, dtype=torch.float32)
    il = net.intent_logits(f[sup]).float()
    out["intent"] = F.cross_entropy(il, t["iy"][sup]) if sup.any() else il.sum() * 0
    direct = sup & (t["iy"] == 0)
    fd = f[direct]
    dl = net.dir_logits(fd).float()
    out["dir"] = _wmean(F.cross_entropy(dl, t["dir"][direct], reduction="none"), ow[direct]) if direct.any()         else dl.sum() * 0
    bl = net.btn_logits(fd, t["iy"][direct], t["dir"][direct]).float()
    y = t["bits"][direct]
    pw = torch.ones_like(bl)
    pw[:, BTN_CHANGE] = torch.where(t["legal_change"][direct], pos_weight, 1.0)
    pw[:, BTN_SPELL] = torch.where(t["legal_spell"][direct], pos_weight, 1.0)
    out["btn"] = (F.binary_cross_entropy_with_logits(bl, y, reduction="none") * torch.where(y > 0.5, pw, 1.0)).mean()         if direct.any() else bl.sum() * 0
    skill = sup & torch.isin(t["iy"], torch.tensor([1, 2, 3, 4, 8], device=sup.device))
    if skill.any():
        sb = net.btn_logits(f[skill], t["iy"][skill], torch.zeros_like(t["iy"][skill])).float()
        out["trig"] = F.cross_entropy(sb[:, 1:3], ((t["trig"][skill] & 4) != 0).long())
    hs = t["h_sup"] & direct
    if hs.any():
        hl = net.hold_logits(f[hs], t["dir"][hs], t["bits"][hs]).float()
        out["hold"] = hold_nll(hl, t["hold_y"][hs], t["cmin"][hs]).mean()
    aux = net.aux_logits(f)
    if aux:
        a8, a15 = t["opp8"] >= 0, t["opp15"] >= 0
        out["opp8"] = F.cross_entropy(aux["opp8"][a8].float(), t["opp8"][a8]) if a8.any() else f.sum() * 0
        out["opp15"] = F.cross_entropy(aux["opp15"][a15].float(), t["opp15"][a15]) if a15.any() else f.sum() * 0
        r = t["risk_ok"]
        out["risk20"] = F.binary_cross_entropy_with_logits(aux["risk20"][r].float(), t["risk"][r]) if r.any() else f.sum() * 0
        hp = t["hp60_ok"]
        out["hp60"] = F.smooth_l1_loss(aux["hp60"][hp, 0].float() * 0.25, t["hp60"][hp]) if hp.any() else f.sum() * 0
    bm = None
    if getattr(net, "h_bullet", None) is not None and "bullet" in t:
        bm = t["bullet"] >= 0
        bul = net.bullet_logits(st["enemy"][bm]).float()
        out["bullet"] = F.cross_entropy(bul, t["bullet"][bm]) if bm.any() else bul.sum() * 0
    total = sum(v for k, v in out.items() if k not in AUX_W) + sum(AUX_W[k] * out[k] for k in AUX_W if k in out)
    if stats is not None:
        with torch.no_grad():
            stats["n_sup"] = stats.get("n_sup", 0) + int(sup.sum())
            if direct.any():
                p = torch.sigmoid(bl) > 0.5
                for name, bit in (("change", BTN_CHANGE), ("spell", BTN_SPELL)):
                    tp = (p[:, bit] & (y[:, bit] > 0.5)).sum().item()
                    stats[f"{name}_tp"] = stats.get(f"{name}_tp", 0) + tp
                    stats[f"{name}_fp"] = stats.get(f"{name}_fp", 0) + (p[:, bit] & (y[:, bit] <= 0.5)).sum().item()
                    stats[f"{name}_fn"] = stats.get(f"{name}_fn", 0) + ((~p[:, bit]) & (y[:, bit] > 0.5)).sum().item()
                stats["dir_ok"] = stats.get("dir_ok", 0) + (dl.argmax(-1) == t["dir"][direct]).sum().item()
                stats["n_direct"] = stats.get("n_direct", 0) + int(direct.sum())
            if sup.any():
                stats["intent_ok"] = stats.get("intent_ok", 0) + (il.argmax(-1) == t["iy"][sup]).sum().item()
            if aux and r.any():
                stats.setdefault("risk_p", []).append(torch.sigmoid(aux["risk20"][r][:, 0].float()).cpu())
                stats.setdefault("risk_y", []).append(t["risk"][r][:, 0].cpu())
            if direct.any() and "dchange" in t:
                on = t["dchange"][direct]
                stats["onset_dir_ok"] = stats.get("onset_dir_ok", 0) + (dl.argmax(-1) == t["dir"][direct])[on].sum().item()
                stats["n_onset"] = stats.get("n_onset", 0) + int(on.sum())
            if bm is not None and bm.any():
                stats.setdefault("bullet_p", []).append(F.softmax(bul, -1).cpu())
                stats.setdefault("bullet_y", []).append(t["bullet"][bm].cpu())
    return total, {k: float(v.detach()) for k, v in out.items()}


def _msum(v, m):
    """Masked mean: sum(v * m) / max(sum(m), 1) (0 for an empty mask; no device -> host sync)."""
    return (v * m).sum() / m.sum().clamp_min(1.0)


def hold_nll_static(hl, hy, cmin):
    log_p = F.log_softmax(hl, -1)
    nll = -log_p.gather(1, hy[:, None])[:, 0]
    for c_val in (2, 3):
        ge = [j for j, d in enumerate(HOLD_DURATIONS) if d >= c_val]
        nll = torch.where(cmin == c_val, -torch.logsumexp(log_p[:, ge], -1), nll)
    return nll


def compute_loss(net, x, tg, h_drop=None, pos_weight=POS_WEIGHT, stats=None, onset_w=1.0, cuts=None, as_float=True):
    """Training loss with static shapes and no device -> host syncs: every head runs on all T * B rows and each loss
    is a float-mask weighted mean (equal to compute_loss_dynamic to float rounding; a head without rows gives 0).
    onset_w: weight of direction-change frames in the direction loss only. cuts: host ints of the GRU reset steps
    (forward_chunk). stats != None (evaluation): the dynamic reference path, which also collects the statistics.
    as_float=False: the parts stay detached device tensors (read them back when logging)."""
    from . import model_v13 as M
    if stats is not None:
        return compute_loss_dynamic(net, x, tg, h_drop, pos_weight, stats, onset_w, cuts)
    Tn, B = tg["sup"].shape
    h0 = torch.zeros(B, net.cfg["d"], device=x["self"].device)
    feat, hT, trunk, st = net.forward_chunk(x, h0, resets=tg["reset"], h_drop=h_drop, cuts=cuts)
    f = feat.reshape(Tn * B, -1)
    t = {k: v.reshape(Tn * B, *v.shape[2:]) for k, v in tg.items()}
    sup = t["sup"]
    iy = t["iy"]
    iyc = iy.clamp(0, M.N_INTENT - 1)
    dirc = t["dir"].clamp(0, M.N_DIR - 1)
    out = {}
    supf = sup.float()
    out["intent"] = _msum(F.cross_entropy(net.intent_logits(f).float(), iyc, reduction="none"), supf)
    direct = sup & (iy == 0)
    df = direct.float()
    ow = df * (1.0 + (float(onset_w) - 1.0) * t["dchange"].float()) if ("dchange" in t and onset_w != 1.0) else df
    dl = net.dir_logits(f).float()
    out["dir"] = (F.cross_entropy(dl, dirc, reduction="none") * ow).sum() / ow.sum().clamp_min(1e-6)
    bl = net.btn_logits(f, iyc, dirc).float()
    y = t["bits"]
    pw = torch.ones_like(bl)
    pw[:, BTN_CHANGE] = torch.where(t["legal_change"], pos_weight, 1.0)
    pw[:, BTN_SPELL] = torch.where(t["legal_spell"], pos_weight, 1.0)
    bce = F.binary_cross_entropy_with_logits(bl, y, reduction="none") * torch.where(y > 0.5, pw, 1.0)
    out["btn"] = (bce * df[:, None]).sum() / (df.sum() * bl.shape[1]).clamp_min(1.0)
    skill = torch.zeros_like(sup)
    for v in M.SKILL_INTENTS:                    # no host -> device tensor per step (torch.tensor(...) synced)
        skill = skill | (iy == v)
    skill = sup & skill
    sb = net.btn_logits(f, iyc, torch.zeros_like(iyc)).float()
    out["trig"] = _msum(F.cross_entropy(sb[:, 1:3], ((t["trig"] & 4) != 0).long(), reduction="none"), skill.float())
    hs = (t["h_sup"] & direct).float()
    hl = net.hold_logits(f, dirc, y).float()
    out["hold"] = _msum(hold_nll_static(hl, t["hold_y"].clamp(0, len(HOLD_DURATIONS) - 1), t["cmin"]), hs)
    aux = net.aux_logits(f)
    if aux:
        for k in ("opp8", "opp15"):
            m = (t[k] >= 0).float()
            out[k] = _msum(F.cross_entropy(aux[k].float(), t[k], ignore_index=-1, reduction="none"), m)
        r = t["risk_ok"].float()
        out["risk20"] = (F.binary_cross_entropy_with_logits(aux["risk20"].float(), t["risk"], reduction="none")
                         * r[:, None]).sum() / (r.sum() * 3).clamp_min(1.0)
        hp = t["hp60_ok"].float()
        out["hp60"] = _msum(F.smooth_l1_loss(aux["hp60"][:, 0].float() * 0.25, t["hp60"], reduction="none"), hp)
    if getattr(net, "h_bullet", None) is not None and "bullet" in t:
        bm = (t["bullet"] >= 0).float()
        out["bullet"] = _msum(F.cross_entropy(net.bullet_logits(st["enemy"]).float(), t["bullet"], ignore_index=-1,
                                              reduction="none"), bm)
    total = sum(v for k, v in out.items() if k not in AUX_W) + sum(AUX_W[k] * out[k] for k in AUX_W if k in out)
    parts = {k: v.detach() for k, v in out.items()}
    return total, ({k: float(v) for k, v in parts.items()} if as_float else parts)


def to_torch(d, device):
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in d.items()}


# ---- data loader ----------------------------------------------------------------------------------------------

NATURAL = dict(weather_w=None, bullet_w=None, copycat=None, h_zero=0.0, ext_drop=0.0, air_w=None)


class StepData(torch.utils.data.Dataset):
    """Map-style dataset: item `step` = the batch of that step (pure function of seed and step)."""

    def __init__(self, roots, chunk, batch, seed, val=False, val_frac=0.05, player_cap=300, cluster=0, sampling=None):
        """sampling: Index knobs (weather_w, bullet_w, cap, copycat, h_zero, ext_drop); NATURAL = the plain data
        distribution with clean inputs."""
        self.roots, self.chunk, self.batch, self.seed, self.val = roots, chunk, batch, seed, val
        self.cluster = cluster
        self.sampling = dict(sampling or {})
        self.val_frac, self.player_cap = val_frac, player_cap
        self._st = None

    def _state(self):
        if self._st is None:
            bs = BlockSet(self.roots)
            idx = Index(bs, self.chunk, self.val_frac, self.seed, self.player_cap, **self.sampling)
            self._st = (bs, idx, LabelCache(bs, idx, self.seed))
        return self._st

    def __len__(self):
        return 1 << 40

    def get(self, step):
        """(x, tg) numpy dicts of a step."""
        return as_batch(self[step])

    def __getitem__(self, step):
        """(buffer uint8 [n], T, B): one contiguous array per batch (see batch_views)."""
        bs, idx, lc = self._state()
        wins = idx.windows(int(step), self.batch, self.chunk, self.seed, self.val, cluster=self.cluster)
        out = []
        build_batch(bs, idx, lc, wins, self.chunk, buf_out=out)
        return out[0], self.chunk, len(wins)


# ---- training -------------------------------------------------------------------------------------------------

def lr_at(step, total, base=6e-4, final=3e-5, warm=2000):
    if step < warm:
        return base * (step + 1) / warm
    p = min(1.0, (step - warm) / max(1, total - warm))
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * p))


def save(path, net, opt, step, args, extra=None):
    tmp = Path(str(path) + ".tmp")
    from .game_knowledge import KNOWLEDGE_VERSION
    from .protocol import VERSION as WIRE_VERSION
    d8 = getattr(args, "delay8", None)
    # delay-8 models (trained with the netplay lag process, L up to delay_v13.LAG_CAP, and K 0..8) say so: env.Delay /
    # live use delay_process "mix" with delay = LAG_CAP; v13.2 models keep the walk (4, min 2)
    lag_cfg = dict(delay=delay_v13.LAG_CAP, delay_min=delay_v13.LAG_MIN, delay_process="mix") if d8 else dict(delay=4, delay_min=2)
    config = dict(feature_version=13, wire_version=WIRE_VERSION, **lag_cfg, input_delay=0,
                  knowledge_version=KNOWLEDGE_VERSION, infer_elo=2200.0, character=None,
                  v13={k: v for k, v in net.cfg.items() if k != "groups"}, groups=net.cfg.get("groups"))
    torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), step=step, args=vars(args), cfg=net.cfg,
                    config=config, torch_rng=torch.get_rng_state(), **(extra or {})), tmp)
    os.replace(tmp, path)


def vertical_slice(rel):
    """bool [T, B]: |dy| > 60 px or the opponent off the ground (assemble_v13 VERT_COLS of the rel group)."""
    i_ady = A.REL_DIM_OLD + A.VERT_COLS.index("v_ady")
    i_air = A.REL_DIM_OLD + A.VERT_COLS.index("v_opp_air")
    return (rel[..., i_ady] > 60.0 / A.VERT_SCALE) | (rel[..., i_air] > 0.5)


def evaluate(net, data, steps, device, amp_dtype):
    net.eval()
    stats, losses = {}, []
    with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        for s in steps:
            x, tg = as_batch(data[s])
            x, tg = to_torch(x, device), to_torch(tg, device)
            _, parts = compute_loss(net, x, tg, pos_weight=1.0, stats=stats)      # true (unweighted) NLL
            # vertical slice (v4 acceptance): frames with |dy| > 60 px or the opponent off the ground
            vm = vertical_slice(x["rel"])
            if bool(vm.any()):
                _, vp = compute_loss(net, x, dict(tg, sup=tg["sup"] & vm, h_sup=tg["h_sup"] & vm), pos_weight=1.0)
                parts = dict(parts, **{f"vslice_{k}": vp[k] for k in ("intent", "dir", "btn", "trig", "hold") if k in vp})
                parts["vslice_frac"] = float(vm.float().mean())
            losses.append(parts)
    net.train()
    res = {k: float(np.mean([p[k] for p in losses if k in p])) for k in losses[0]}
    for name in ("change", "spell"):
        tp, fp, fn = (stats.get(f"{name}_{q}", 0) for q in ("tp", "fp", "fn"))
        res[f"{name}_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
    res["dir_acc"] = stats.get("dir_ok", 0) / max(1, stats.get("n_direct", 0))
    res["intent_acc"] = stats.get("intent_ok", 0) / max(1, stats.get("n_sup", 0))
    if stats.get("risk_p"):
        res["risk_take_hit_auc"] = auc(torch.cat(stats["risk_p"]).numpy(), torch.cat(stats["risk_y"]).numpy())
    res.update(extra_metrics(stats))
    return res


def extra_metrics(stats):
    """onset direction accuracy and bullet-head metrics (accuracy, AUC of 'contact within 12 frames') of stats."""
    from . import model_v13 as M
    res = {}
    if stats.get("n_onset"):
        res["onset_dir_acc"] = stats["onset_dir_ok"] / stats["n_onset"]
    if stats.get("bullet_p"):
        p, y = torch.cat(stats["bullet_p"]).numpy(), torch.cat(stats["bullet_y"]).numpy()
        res["bullet_acc"] = float((p.argmax(-1) == y).mean())
        res["bullet_le12_auc"] = auc(p[:, :2].sum(-1), (y <= 1).astype(np.float32))
        res["bullet_rate"] = [round(float((y == c).mean()), 4) for c in range(M.N_BULLET)]
    return res


def solve_bias(z, target, lo=-20.0, hi=20.0, iters=60):
    """d with mean(sigmoid(z + d)) == target (bisection; the mean is increasing in d)."""
    z = z.double()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if torch.sigmoid(z + mid).mean().item() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_intent_shift(logits, freq, iters=200, valid=None):
    """Per-class logit shift s with mean(softmax(logits + s)) == freq (fixed point of s += log(freq / mean p)).
    valid: bool [C] classes to calibrate (default: freq > 0). The others (e.g. the retired intent 5, which never
    appears in the labels and is masked when sampling) are left out of the softmax while solving - as the live
    policy masks them - and get shift 0: chasing a zero (or Laplace-smoothed ~1/N) frequency would push their bias
    up without bound (+29 on the full run)."""
    lg = logits.double()
    f = freq.double()
    valid = (f > 0) if valid is None else torch.as_tensor(valid, dtype=torch.bool)
    s = torch.zeros(lg.shape[-1], dtype=torch.float64)
    masked = torch.where(valid, 0.0, float("-inf")).to(torch.float64)
    ref = int(torch.nonzero(valid)[0])
    fv = torch.where(valid, f, 1.0)
    for _ in range(iters):
        p = F.softmax(lg + s + masked, -1).mean(0)
        s = torch.where(valid, s + torch.log(fv / p.clamp_min(1e-12)), 0.0)
        s = torch.where(valid, s - s[ref], 0.0)
    return s.float()


@torch.no_grad()
def calibrate(net, data, steps, device="cpu"):
    """Post-training bias calibration on clean natural windows: intent head biases so the mean predicted intent
    distribution at decision frames equals the human frequencies, and the change-card / spell bit biases so the mean
    predicted probability on their legal direct frames equals the human rate - both solved exactly (fixed point /
    bisection), not the first-order log-ratio, which over-shifts rare skewed heads (Jensen). Returns the shifts."""
    from . import model_v13 as M
    net.eval()
    l_int, y_int, zb, yb = [], [], {BTN_CHANGE: [], BTN_SPELL: []}, {BTN_CHANGE: [], BTN_SPELL: []}
    for s in steps:
        x, tg = as_batch(data[s])
        x, tg = to_torch(x, device), to_torch(tg, device)
        Tn, B = tg["sup"].shape
        f, _, _, _ = net.forward_chunk(x, torch.zeros(B, net.cfg["d"], device=device))
        f = f.reshape(Tn * B, -1)
        t = {k: v.reshape(Tn * B, *v.shape[2:]) for k, v in tg.items()}
        sup = t["sup"]
        l_int.append(net.intent_logits(f[sup]).float().cpu()); y_int.append(t["iy"][sup].cpu())
        direct = sup & (t["iy"] == 0)
        bl = net.btn_logits(f[direct], t["iy"][direct], t["dir"][direct]).float().cpu()
        for bit, legal in ((BTN_CHANGE, t["legal_change"][direct]), (BTN_SPELL, t["legal_spell"][direct])):
            zb[bit].append(bl[legal.cpu(), bit]); yb[bit].append(t["bits"][direct][legal, bit].cpu())
    cnt = torch.bincount(torch.cat(y_int), minlength=M.N_INTENT).float()
    valid = cnt > 0                                     # never-labelled classes (intent 5) are not calibrated
    valid[M.INVALID_INTENT] = False
    freq = torch.where(valid, cnt / cnt[valid].sum(), 0.0)
    shift_i = solve_intent_shift(torch.cat(l_int), freq, valid=valid)
    net.h_intent.lin.bias[:M.N_INTENT] += shift_i.to(net.h_intent.lin.bias.device, net.h_intent.lin.bias.dtype)
    shifts = dict(intent=shift_i.tolist())
    for bit in (BTN_CHANGE, BTN_SPELL):
        z, ym = torch.cat(zb[bit]), torch.cat(yb[bit]).mean().item()
        pm = torch.sigmoid(z).mean().item()
        d = solve_bias(z, min(max(ym, 1e-6), 1 - 1e-6)) if len(z) else 0.0
        net.h_btn[-1].lin.bias[bit] += d
        shifts[f"bit{bit}"] = dict(human=ym, model=pm, shift=d,
                                   model_after=torch.sigmoid(z.double() + d).mean().item() if len(z) else None)
    net.train()
    return shifts


def average_precision(p, y):
    o = np.argsort(-np.asarray(p))
    yy = np.asarray(y, np.float64)[o]
    tp = np.cumsum(yy)
    return float((tp / np.arange(1, len(yy) + 1) * yy).sum() / max(yy.sum(), 1.0))


def best_f1(p, y):
    """(best F1 over thresholds, its threshold)."""
    p = np.asarray(p)
    o = np.argsort(-p)
    yy = np.asarray(y, np.float64)[o]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    f1 = 2 * tp / np.maximum(2 * tp + fp + (yy.sum() - tp), 1)
    i = int(f1.argmax()) if len(f1) else 0
    return (float(f1[i]), float(p[o][i])) if len(f1) else (0.0, 0.5)


def event_f1(P, Y, L, thr, tol=3):
    """Event-level F1 of a rare press on [T, B] arrays (prob, human bit, mask of legal decision frames): a predicted
    press (p > thr) counts when a human press of the same window lies within +-tol frames (each human press matched
    once) - a press a frame early or late is the same decision."""
    tp_p = n_p = n_h = tp_h = 0
    for b in range(P.shape[1]):
        pred = np.nonzero(L[:, b] & (P[:, b] > thr))[0]
        hum = np.nonzero(L[:, b] & (Y[:, b] > 0.5))[0]
        n_p += len(pred)
        n_h += len(hum)
        used = set()
        for t in pred:
            c = [h for h in hum if abs(h - t) <= tol and h not in used]
            if c:
                used.add(c[0])
                tp_p += 1
        tp_h += len(used)
    prec, rec = tp_p / max(n_p, 1), tp_h / max(n_h, 1)
    return 2 * prec * rec / max(prec + rec, 1e-9)


@torch.no_grad()
def card_bit_metrics(net, x, tg):
    """change-card / spell bits on their legal direct decision frames: positives, human vs mean model rate (what
    Bernoulli sampling presses per legal frame), AUC, AP, F1 at 0.5, best-threshold F1, event F1 (+-3 frames)."""
    xt, tt = to_torch(x, "cpu"), to_torch(tg, "cpu")
    Tn, B = tt["sup"].shape
    f, _, _, _ = net.forward_chunk(xt, torch.zeros(B, net.cfg["d"]), cuts=[])
    f = f.reshape(Tn * B, -1)
    d = tt["dir"].reshape(-1)
    pb = torch.sigmoid(net.btn_logits(f, torch.zeros_like(d), d).float()).reshape(Tn, B, -1).numpy()
    direct = tg["sup"] & (tg["iy"] == 0)
    out = {}
    for name, bit, leg in (("change", BTN_CHANGE, tg["legal_change"]), ("spell", BTN_SPELL, tg["legal_spell"])):
        m = direct & leg
        p, y = pb[..., bit][m], tg["bits"][..., bit][m]
        f1b, thr = best_f1(p, y)
        out[name] = dict(positives=int(y.sum()), human_rate=round(float(y.mean()), 5) if len(y) else None,
                         model_rate=round(float(p.mean()), 5) if len(p) else None,
                         auc=round(auc(p, y), 4) if len(p) else None, ap=round(average_precision(p, y), 4),
                         f1_at_0_5=round(float(2 * ((p > .5) & (y > .5)).sum() / max(1, (p > .5).sum() + y.sum())), 4),
                         best_f1=round(f1b, 4), best_thr=round(thr, 4),
                         event_f1=round(event_f1(pb[..., bit], tg["bits"][..., bit], m, thr), 4))
    return out


def auc(p, y):
    y = y > 0.5
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(p)
    r = np.empty(len(p)); r[order] = np.arange(1, len(p) + 1)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


SDPA_CHOICES = ("auto", "no-cudnn", "all", "math", "efficient")


def sdpa_context(choice, device, batch=512):
    """Attention backend restriction for the whole run (model_v13 calls F.scaled_dot_product_attention with a key
    mask): 'no-cudnn' (default on CUDA) = flash / memory-efficient / math, never cuDNN attention (its masked graph
    failed at batch 1024 on the H200, 2026-12-11); 'all' = PyTorch's choice."""
    import contextlib
    if choice == "auto":
        # batch >= 1024 under compile: the memory-efficient backward's fake kernel predicts gradient strides the
        # CUDA kernel does not produce (assert_size_stride, H200); the attention here is tiny (<= 32 keys), so the
        # math backend costs little
        choice = "math" if batch >= 1024 else "no-cudnn"
    if choice == "all" or torch.device(device).type != "cuda":
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    backs = dict(math=[SDPBackend.MATH], efficient=[SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
    return sdpa_kernel(backs.get(choice, [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]))


def maybe_compile(net, choice, device, scope="encoder", mode="default"):
    """--compile (default: on for CUDA): torch.compile of the encoder (dynamic shapes; scope "encoder"), or nothing
    here for scope "loss" (make_loss_fn compiles the whole forward + loss). Inductor builds C extensions, so the
    Python headers must be installed; fail with a clear message instead of a compiler error."""
    on = (torch.device(device).type == "cuda") if choice is None else bool(choice)
    if not on:
        return False
    import sysconfig
    inc = Path(sysconfig.get_paths().get("include", ""))
    if not (inc / "Python.h").is_file():
        raise RuntimeError(f"--compile needs the Python development headers ({inc}/Python.h is missing): install them "
                           f"(Ubuntu: sudo apt-get install -y python3-dev, or python3.X-dev for this interpreter) "
                           f"or run with --no-compile")
    if scope == "encoder":
        net.encode = torch.compile(net.encode, dynamic=True, mode=None if mode == "default" else mode)
    return True


def make_loss_fn(net, a, device):
    """(x, tg, h_drop, cuts) -> (loss, parts as device tensors) under autocast; --compile-scope loss compiles the
    whole forward + loss (mode --compile-mode; "reduce-overhead" = CUDA graphs, one per reset-cut shape)."""
    from .fast_gru import resolve_bf16
    amp_dtype = torch.bfloat16 if resolve_bf16(a.bf16, feature_version=13, device=a.device) else None

    def fn(x, tg, h_drop, cuts):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            return compute_loss(net, x, tg, h_drop=h_drop, pos_weight=a.pos_weight, onset_w=a.onset_weight,
                                cuts=cuts, as_float=False)
    if getattr(a, "compile_scope", "encoder") == "loss" and getattr(a, "_compiled_scope", None) == "loss":
        import torch._dynamo.config as dcfg
        dcfg.cache_size_limit = max(dcfg.cache_size_limit, 64)     # one graph per reset-cut shape (grid: 3 + none)
        cfn = torch.compile(fn, mode=None if a.compile_mode == "default" else a.compile_mode, dynamic=False)
        graphs = a.compile_mode == "reduce-overhead"

        def run(x, tg, h_drop, cuts):
            # CUDA graphs reuse their output memory on the next replay: mark the step, and clone the logged parts
            # (they are kept for --log-every steps); the loss is consumed by backward before the next replay
            if graphs:
                torch.compiler.cudagraph_mark_step_begin()
            loss, parts = cfn(x, tg, h_drop, tuple(cuts) if cuts is not None else None)
            return loss, {k: v.clone() for k, v in parts.items()}
        return run
    return fn


def train(a):
    with sdpa_context(a.sdpa, a.device, a.batch):
        return _train(a)


def _train(a):
    from . import model_v13 as M
    if a.share_fs and os.name != "nt":
        # many shared tensors per second: file-backed sharing avoids the fd passing / resource-sharer round trips
        torch.multiprocessing.set_sharing_strategy("file_system")
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    from .fast_gru import resolve_bf16
    amp_dtype = torch.bfloat16 if resolve_bf16(a.bf16, feature_version=13, device=a.device) else None
    roots = find_blocks(a.blocks)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    init = None
    if getattr(a, "init_from", None) and not (a.resume and (out / "latest.pt").is_file()):
        # fine-tune: the weights (widened to the delay-8 layout when older) and architecture of a checkpoint; a fresh
        # optimizer and LR schedule
        init = torch.load(a.init_from, map_location="cpu", weights_only=False)
        net = M.policy_from_checkpoint(init).to(device)
        print(json.dumps(dict(init_from=str(a.init_from), arch={k: v for k, v in net.cfg.items() if k != "groups"})),
              flush=True)
    else:
        net = M.PolicyV13(d=a.d, keyhold=a.keyhold, film_rel=a.film_rel, bullet_aux=a.bullet_w > 0,
                          threat_skip=a.threat_skip and a.bullet_w > 0).to(device)
    # --lr-mult prefix=x,...: parameters whose name starts with a prefix train at x times the schedule's lr (v4: the
    # rel stem with the new vertical columns, the threat skip and the action heads at 10x)
    mults = [(k, float(v)) for k, v in (kv.split("=") for kv in (a.lr_mult or "").split(",") if kv)]
    mult_of = lambda n: next((v for k, v in mults if n.startswith(k)), 1.0)
    groups = {}
    for n, p in net.named_parameters():
        dec = p.dim() >= 2 and "emb" not in n
        groups.setdefault((dec, mult_of(n)), []).append(p)
    fused = a.fused_adam and device.type == "cuda"
    opt = torch.optim.AdamW([dict(params=ps, weight_decay=a.wd if dec else 0.0, mult=m)
                             for (dec, m), ps in sorted(groups.items(), key=lambda kv: (not kv[0][0], kv[0][1]))],
                            lr=a.lr, betas=(0.9, 0.95), **(dict(fused=True) if fused else {}))
    if mults:
        print(json.dumps(dict(lr_mult={f"{m}": sum(p.numel() for (d, mm), ps in groups.items() if mm == m for p in ps)
                                       for m in sorted({m for _, m in groups})})), flush=True)
    step = 0
    latest = out / "latest.pt"
    if a.resume and latest.is_file():
        ck = torch.load(latest, map_location=device, weights_only=False)
        net.load_state_dict(M.widen_vert(ck["model"])); opt.load_state_dict(ck["opt"]); step = int(ck["step"])
        torch.set_rng_state(ck["torch_rng"].cpu())   # loaded with map_location=device; the CPU generator needs a CPU tensor
        print(json.dumps(dict(resumed=step)), flush=True)
    AUX_W["bullet"] = a.bullet_w
    compiled = maybe_compile(net, a.compile, a.device, a.compile_scope, a.compile_mode)
    a._compiled_scope = a.compile_scope if compiled else None
    if compiled and a.compile_mode == "reduce-overhead" and a.compile_scope == "loss" and a.reset_cut == "shared":
        print(json.dumps(dict(note="reduce-overhead captures one CUDA graph per reset cut: use --reset-cut grid "
                                   "(3 cuts) instead of shared (49)")), flush=True)
    print(json.dumps(dict(compile=compiled, compile_scope=a.compile_scope, compile_mode=a.compile_mode,
                          reset_cut=a.reset_cut, sdpa=a.sdpa if device.type == "cuda" else "cpu")), flush=True)
    sampling = dict(weather_w=(a.weather_hi, a.weather_other) if a.weather_hi > 0 else None,
                    bullet_w=a.bullet_oversample, cap=a.oversample_cap, air_w=a.air_oversample,
                    copycat=(a.copycat_cover, a.copycat_span) if a.copycat_cover > 0 else None,
                    h_zero=a.h_zero, ext_drop=a.ext_drop, reset_cut=a.reset_cut,
                    delay8=tuple(a.delay8) if a.delay8 else None)
    vdata = StepData(roots, a.chunk, a.val_batch, a.seed, val=True, sampling=NATURAL)   # no training-weight scan
    if a.pipeline == "gpu":
        # device-resident columns + batched on-device assembly (gpu_pipe_v13); validation / calibration stay on the
        # CPU StepData, so their metrics are unchanged
        from .gpu_pipe_v13 import GpuData
        if a.keyhold:
            raise ValueError("--pipeline gpu does not load p_keys: keyhold models train with --pipeline cpu")
    if a.pipeline == "gpu" and a.pipe_proc:
        from .gpu_pipe_v13 import ProcPipe
        gdata = ProcPipe(roots, a.chunk, a.batch, a.seed, device, sampling, step, a.steps, slots=a.gpu_slots or None,
                         rotate_every=a.rotate_every, stage_threads=a.stage_threads or None)
        print(json.dumps(dict(pipeline="gpu", pipe_proc=True, **gdata.info)), flush=True)
        loader = iter(gdata)
    elif a.pipeline == "gpu":
        gdata = GpuData(roots, a.chunk, a.batch, a.seed, device, sampling, slots=a.gpu_slots or None,
                        rotate_every=a.rotate_every, start_step=step, stage_threads=a.stage_threads or None,
                        verbose=True)
        print(json.dumps(dict(pipeline="gpu", resident_blocks=len(gdata.slot_of_block), blocks=len(gdata.bs.blocks),
                              rotate_every=gdata.rotate_every, rotation=gdata.r, load_seconds=gdata.load_seconds,
                              slot_gib=round(gdata.slot_gib, 1), setup=gdata.setup, stage=gdata.stage_log)), flush=True)
        from .gpu_pipe_v13 import StreamPrefetch
        loader = iter(StreamPrefetch(gdata, step, a.steps))       # batch s + 1 builds on a side stream during step s
    else:
        data = StepData(roots, a.chunk, a.batch, a.seed, cluster=a.cluster_blocks, sampling=sampling)
        sampler = range(step, a.steps)
        loader = torch.utils.data.DataLoader(data, batch_size=None, sampler=sampler, num_workers=a.workers,
                                             persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers else None,
                                             pin_memory=device.type == "cuda")
    t_save = time.time()
    t0 = time.time()
    log = (out / "metrics.jsonl").open("a", encoding="utf8")
    loss_fn = make_loss_fn(net, a, device)
    acc = []                                  # (loss, grad norm, parts) device tensors of the steps since the last log
    hpin = torch.empty(a.batch, dtype=torch.bool, pin_memory=device.type == "cuda")
    for item in loader:
        if a.pipeline == "gpu":
            x, tg, cuts = item
        else:
            x, tg = as_batch(item)
            cuts = np.nonzero(np.asarray(tg["reset"]).any(1))[0].tolist()       # host side: no device sync later
            x, tg = to_torch(x, device), to_torch(tg, device)
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step, a.steps, a.lr, a.lr_final, a.warmup) * gp.get("mult", 1.0)
        B = tg["sup"].shape[1]
        g = torch.Generator().manual_seed(_h(a.seed, "hdrop", step))
        hm = torch.rand(B, generator=g) < a.h_dropout                     # same draws as before, copied without a sync
        if hpin.shape[0] != B:
            hpin = torch.empty(B, dtype=torch.bool, pin_memory=device.type == "cuda")
        hpin.copy_(hm)
        h_drop = hpin.to(device, non_blocking=True)
        loss, parts = loss_fn(x, tg, h_drop, cuts)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if a.lr_mult_vert != 1.0:
            w_rel = net.s_rel[0].lin.weight
            v_before = w_rel.detach()[:, A.REL_DIM_OLD:A.REL_DIM].clone()
        opt.step()
        if a.lr_mult_vert != 1.0:
            with torch.no_grad():                      # per-column lr: the vertical columns move lr_mult_vert x as far
                cur = w_rel[:, A.REL_DIM_OLD:A.REL_DIM]
                cur.copy_(v_before + a.lr_mult_vert * (cur - v_before))
        step += 1
        acc.append((loss.detach().clone(), gn.detach(), parts))
        if step % a.log_every == 0 or step == a.steps or (a.val_every and step % a.val_every == 0):
            # one device -> host read per log window: means over the window (gn: mean and max)
            keys = sorted(set().union(*[p.keys() for _, _, p in acc]))
            vals = torch.stack([torch.stack([l, g_] + [p[k] if k in p else torch.zeros_like(l) for k in keys])
                                for l, g_, p in acc]).float().cpu().numpy()
            dt = time.time() - t0
            row = dict(step=step, steps=len(acc), loss=float(vals[:, 0].mean()), gn=round(float(vals[:, 1].mean()), 3),
                       gn_max=round(float(vals[:, 1].max()), 3), lr=opt.param_groups[0]["lr"],
                       sec=round(dt / len(acc), 4), **{k: round(float(vals[:, 2 + i].mean()), 4) for i, k in enumerate(keys)})
            if a.pipeline == "gpu":
                row.update(rotation=gdata.r, pipe_wait_s=round(gdata.wait_seconds, 1),   # cumulative prefetch waits
                           rotation_s=round(getattr(gdata, "rotation_seconds", 0.0), 1))   # all rotation time (incl. waits)
                if a.pipe_proc:
                    row["batch_wait_s"] = round(gdata.pipe_wait_seconds, 1)     # trainer waiting for the producer
            acc = []
            t0 = time.time()
            print(json.dumps(row), flush=True)
            if a.val_every and (step % a.val_every == 0 or step == a.steps):
                row["val"] = evaluate(net, vdata, range(a.val_steps), device, amp_dtype)
                print(json.dumps(dict(step=step, val=row["val"])), flush=True)
                t0 = time.time()
            log.write(json.dumps(row) + "\n"); log.flush()
        if time.time() - t_save > a.save_minutes * 60 or step == a.steps:
            save(latest, net, opt, step, a)
            t_save = time.time()
        if a.milestone_every and step % a.milestone_every == 0:
            save(out / f"ckpt_{step:06d}.pt", net, opt, step, a)          # kept: latest.pt is overwritten
        if step >= a.steps:
            break
    save(out / "final.pt", net, opt, step, a)
    if a.calibrate_steps:
        cdata = StepData(roots, a.chunk, a.val_batch, a.seed + 1, sampling=NATURAL)     # live-like inputs, natural mix
        shifts = calibrate(net, cdata, range(10 ** 9, 10 ** 9 + a.calibrate_steps), device)
        save(out / "final_calibrated.pt", net, opt, step, a, dict(calibration=shifts))
        print(json.dumps(dict(calibration=shifts)), flush=True)
    return net


def parser():
    from . import model_v13 as M
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", required=True)
    p.add_argument("--init-from", help="fine-tune: start from this checkpoint's weights (fresh optimizer / schedule; "
                                       "a pre-delay-8 checkpoint is widened exactly)")
    p.add_argument("--delay8", type=lambda v: tuple(float(x) for x in v.split(",")), default=None,
                   metavar="NET,KSTEP",
                   help="training windows draw the delay-8 processes: share of netplay-lag windows (the rest keep the "
                        "v13.2 walk) and share of windows with a +-1 K step; K 0..8 per decision (e.g. 0.5,0.15)")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--val-batch", type=int, default=64)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--d", type=int, default=320)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--lr-final", type=float, default=3e-5)
    p.add_argument("--lr-mult", default=None,
                   help="prefix=x,...: parameter-name prefixes trained at x times the lr (e.g. s_rel.=10,skip_=10,h_=10)")
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--h-dropout", type=float, default=0.25)
    p.add_argument("--h-zero", type=float, default=H_ZERO, help="share of windows with a GRU state reset inside")
    p.add_argument("--ext-drop", type=float, default=0.05)
    p.add_argument("--copycat-cover", type=float, default=COPYCAT_COVER,
                   help="share of frames inside copycat spans (extra[:15] and every pending key slot zeroed; 0: off)")
    p.add_argument("--copycat-span", type=float, default=COPYCAT_SPAN, help="mean copycat span length (frames)")
    p.add_argument("--onset-weight", type=float, default=ONSET_W,
                   help="direction-loss weight of direction-change frames (1: none; never on buttons / intent / hold)")
    p.add_argument("--air-oversample", type=float, default=1.0,
                   help="oversampling of windows with an air-combo hit frame (air_combo_q; 1 = off)")
    p.add_argument("--lr-mult-vert", type=float, default=1.0,
                   help="extra lr factor for the vertical-aim input columns only (s_rel first layer, VERT_COLS): their "
                        "per-step change is scaled by this after every optimizer step (on top of --lr-mult)")
    p.add_argument("--bullet-oversample", type=float, default=BULLET_OVERSAMPLE,
                   help="windows with a true enemy-object contact within 12 f, opponent body not attacking (1: off)")
    p.add_argument("--oversample-cap", type=float, default=OVERSAMPLE_CAP, help="cap of the weather x bullet weight")
    p.add_argument("--weather-hi", type=float, default=WEATHER_HI,
                   help="window oversampling of typhoon / sun shower / diamond dust / cloudy (0: no oversampling)")
    p.add_argument("--weather-other", type=float, default=WEATHER_OTHER, help="... of the other active weathers")
    p.add_argument("--bullet-w", type=float, default=AUX_W["bullet"], help="bullet aux loss weight (0: no head)")
    p.add_argument("--keyhold", action=argparse.BooleanOptionalAction, default=M.ARCH["keyhold"])
    p.add_argument("--film-rel", action=argparse.BooleanOptionalAction, default=M.ARCH["film_rel"])
    p.add_argument("--threat-skip", action=argparse.BooleanOptionalAction, default=M.ARCH["threat_skip"])
    p.add_argument("--pos-weight", type=float, default=POS_WEIGHT)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--bf16", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--save-minutes", type=float, default=10.0)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-steps", type=int, default=8)
    p.add_argument("--log-every", type=int, default=20,
                   help="steps per metrics row (means over the window; the only per-window device -> host read)")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--calibrate-steps", type=int, default=50)
    p.add_argument("--cluster-blocks", type=int, default=0, help="blocks per batch (0: any)")
    p.add_argument("--pipeline", choices=("cpu", "gpu"), default="cpu",
                   help="training batches: CPU loader workers (default) or the device-resident pipeline (gpu_pipe_v13; "
                        "needs the objfeat stores of tools/build_objfeat_v13.py)")
    p.add_argument("--gpu-slots", type=int, default=0, help="--pipeline gpu: resident blocks (0: all)")
    p.add_argument("--rotate-every", type=int, default=125,
                   help="--pipeline gpu with fewer slots than blocks: swap one resident block every N steps")
    p.add_argument("--milestone-every", type=int, default=30000, help="keep ckpt_<step>.pt every N steps (0: off)")
    p.add_argument("--stage-threads", type=int, default=0, help="--pipeline gpu: parallel block reads (0: 2 x cores, max 32)")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                   help="torch.compile the encoder (default: on for CUDA; needs the Python headers)")
    p.add_argument("--compile-scope", choices=("encoder", "loss"), default="encoder",
                   help="what --compile compiles: the encoder (default) or the whole forward + loss")
    p.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
                   default="default", help="torch.compile mode (reduce-overhead = CUDA graphs)")
    p.add_argument("--reset-cut", choices=RESET_CUTS, default=RESET_CUT,
                   help="h_zero reset positions: shared (one per step, stream v2), grid (from 3), independent (v13.2)")
    p.add_argument("--sdpa", choices=SDPA_CHOICES, default="auto",
                   help="attention backends on CUDA (default: everything but cuDNN attention)")
    p.add_argument("--fused-adam", action=argparse.BooleanOptionalAction, default=True, help="fused AdamW on CUDA")
    p.add_argument("--pipe-proc", action=argparse.BooleanOptionalAction, default=False,
                   help="--pipeline gpu: run the pipeline (incl. block staging) in its own process (CUDA IPC ring)")
    p.add_argument("--share-fs", action=argparse.BooleanOptionalAction, default=True,
                   help="torch.multiprocessing sharing strategy file_system (Linux)")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
