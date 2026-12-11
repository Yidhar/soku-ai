"""Match-disjoint recurrent behavior cloning of executed direction, buttons, intents, and hold durations."""
import math
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .cards import CARD_VOCAB_SIZE
from .replay_ingest import load, metadata
from .env import (
    Delay,
    DIR,
    HOLD_DURATIONS,
    HOLD_DURATIONS_V8,
    MOTIONS,
    flip_observation,
    is_active_match_state,
    should_interrupt,
    validate_delay,
)
from . import protocol as wire
from .model import (
    ActionHistory,
    FEATURE_VERSION,
    FEATURE_VERSION_V8,
    FrameTracker,
    INFER_ELO_DEFAULT,
    PREV_ACTION_DIM,
    SokuActorCritic,
    V8_FAMILY,
    device,
    features,
    human_policy_logits,
    upgrade_v4_to_v5,
    upgrade_v4_to_v6,
    upgrade_v8_family,
    upgrade_v8_to_v9,
)
from .policy import V8_INTENT_INDICES, _V8_INTENT_TO_COMPACT
from .model_v12 import HOLD_LOCK_PX_DEFAULT, V12_INTENT_INDICES, V12_INTENT_TO_COMPACT, ar_dbi
from .wire_cache import (
    DEFAULT_CACHE_DIR,
    IntentLabels,
    MACRO_MAX_SPAN,
    MACRO_MAX_TRIGGER_GAP,
    label_intents_engine,
    RawWireCache,
    extract_v8_batch,
    habit_nominal_lag,
    habit_segment_from_cache,
    human_aggression_from_cache,
    label_intents_from_cache,
    load_raw_cache,
    playable_segments_from_cache,
    prepare_v8_segment,
    skill_state_from_cache,
    split_shard_ids,
)

# Precomputed (ekx + 1, ky + 1) -> DIR index lookup table for vectorized target extraction.
_DIR_LUT = np.zeros((3, 3), dtype=np.int64)
for _d_idx, (_dx, _dy) in enumerate(DIR):
    _DIR_LUT[_dx + 1, _dy + 1] = _d_idx


def playable(f, g):
    return (
        g.seq == f.seq + 1
        and f.current_round == g.current_round
        and (f.p1_wins, f.p2_wins) == (g.p1_wins, g.p2_wins)
        and all(p.hp > 0 for p in f.players)
        and is_active_match_state(f)
        and is_active_match_state(g)
    )


def decompose_hold(length, hold_durations=HOLD_DURATIONS):
    """Greedy lossless decomposition of a constant-input run length into hold duration indices."""
    order = sorted(enumerate(hold_durations), key=lambda kv: kv[1], reverse=True)
    out = []
    rem = int(length)
    while rem > 0:
        for idx, dur in order:
            if rem >= dur:
                out.append(idx)
                rem -= dur
                break
    return out


def split_hold_runs(frames, side, labels, start, end, *, hold_durations=HOLD_DURATIONS):
    """For contiguous playable frames [start, end), mark chunk starts and exact greedy hold targets."""
    n = end - start
    sup = [False] * n
    h_sup = [False] * n
    hold_y = [0] * n
    t = start
    while t < end:
        intent, _ = labels[t]
        if intent != 0:
            sup[t - start] = True
            h_sup[t - start] = False
            step = min(len(MOTIONS[intent]), end - t) if intent in MOTIONS else 1
            t += step
        else:
            p0 = frames[t].players[side]
            q0 = frames[t + 1].players[side]
            key0 = (q0.kx, q0.ky, q0.buttons)
            face0 = p0.face
            u = t + 1
            while u < end:
                if labels[u][0] != 0:
                    break
                pu = frames[u].players[side]
                qu = frames[u + 1].players[side]
                if (qu.kx, qu.ky, qu.buttons) != key0 or pu.face != face0:
                    break
                u += 1
            cur = t
            for h_idx in decompose_hold(u - t, hold_durations):
                sup[cur - start] = True
                h_sup[cur - start] = True
                hold_y[cur - start] = h_idx
                cur += hold_durations[h_idx]
            t = u
    return sup, h_sup, hold_y


def split_hold_runs_v8(
    kx,
    ky,
    btns,
    face,
    labels,
    start,
    end,
    intr,
    hold_durations=HOLD_DURATIONS_V8,
    *,
    base_off=0,
):
    """Phase 9 (v8) interrupt-aware hold chunking with exact right-censored survival NLL targets (#12).

    `kx, ky, btns, face` are indexed by `t - base_off` for `t in [start, end]` (length >= end - base_off + 1).
    `labels` is indexed by `t` for `t in [start, end)`.
    `intr` is indexed by `t - start` for `t in [start, end)` (`intr[0]` is False).

    Returns `(sup, h_sup, hold_y, censor_min)` of length `end - start`:
      - Exact uncensored chunk (`k_intr is None`): `h_sup=True, hold_y=idx, censor_min=0`.
      - Interrupted strictly inside chunk (`cur < k_intr < k_end <= u`, `L_obs = k_intr - cur`):
          * `L_obs == 1`: `h_sup=False, hold_y=0, censor_min=0` (exact 0 loss since sum_{D>=1} P = 1).
          * `L_obs >= 2`: `h_sup=True, hold_y=idx_of(L_obs), censor_min=L_obs` (survival NLL -log sum_{D>=L_obs} P).
        Always marks `k_intr` as the next `sup=True` decision frame.
    """
    n = end - start
    sup = [False] * n
    h_sup = [False] * n
    hold_y = [0] * n
    censor_min = [0] * n
    dur_to_idx = {int(d): idx for idx, d in enumerate(hold_durations)}
    max_d = int(max(hold_durations))

    pre_skip = getattr(labels, "pre_skip", None) or {}
    t = start
    while t < end:
        skip_to = pre_skip.get(t)
        if skip_to is not None and skip_to > t:
            t = min(skip_to, end)  # early part of a human motion: not a decision of either kind
            continue
        intent, _ = labels[t]
        if intent != 0:
            off = t - start
            sup[off] = True
            h_sup[off] = False
            step = len(MOTIONS[intent]) if intent in MOTIONS else 1
            # Skip the human's whole motion up to the native action onset: the macro executes it, and
            # supervising those frames as "direct" teaches the heads to re-press the trigger afterwards.
            m_end = getattr(labels, "macro_end", {}).get(t)
            if m_end is not None:
                step = max(step, int(m_end) - t)
            t += min(step, end - t)
        else:
            ti = t - base_off
            kx0 = int(kx[ti + 1])
            ky0 = int(ky[ti + 1])
            b0 = int(btns[ti + 1])
            f0 = int(face[ti])
            u = t + 1
            while u < end:
                if labels[u][0] != 0 or u in pre_skip:
                    break
                ui = u - base_off
                if (
                    int(kx[ui + 1]) != kx0
                    or int(ky[ui + 1]) != ky0
                    or int(btns[ui + 1]) != b0
                    or int(face[ui]) != f0
                ):
                    break
                u += 1

            cur = t
            while cur < u:
                k_end = min(cur + max_d, u)
                k_intr = None
                for k in range(cur + 1, k_end):
                    if intr[k - start]:
                        k_intr = k
                        break
                off = cur - start
                if k_intr is not None:
                    l_obs = k_intr - cur
                    sup[off] = True
                    if l_obs == 1:
                        h_sup[off] = False
                        hold_y[off] = 0
                        censor_min[off] = 0
                    else:
                        h_sup[off] = True
                        hold_y[off] = dur_to_idx.get(l_obs, 0)
                        censor_min[off] = l_obs
                    cur = k_intr
                else:
                    dur = k_end - cur
                    h_idx = dur_to_idx.get(dur)
                    if h_idx is None:
                        h_idx = decompose_hold(dur, hold_durations)[0]
                    sup[off] = True
                    h_sup[off] = True
                    hold_y[off] = h_idx
                    censor_min[off] = 0
                    cur += int(hold_durations[h_idx])
            t = u
    return sup, h_sup, hold_y, censor_min


def label_intents(frames, side, *, retire_spell_intent=False):
    """Indexed by decision frame, not executed frame. Never look ahead in actor inputs.
    Match three direction *edges* within 15 frames, then require a native action
    onset within 5 frames of the last edge. Action ranges: SokuLib Action.hpp.
    Return the observed skill trigger too: the runtime macro emits it on beat 3.

    v8+ (`retire_spell_intent=True`) uses the engine-outcome labeller instead of the stick-path
    heuristic: see `wire_cache.label_intents_engine`.
    """
    if retire_spell_intent:
        if len(frames) <= 1:
            return IntentLabels([(0, 0)] * len(frames))
        ps = [f.players[side] for f in frames]
        return label_intents_engine(
            [p.action for p in ps], [p.kx for p in ps], [p.ky for p in ps], [p.face for p in ps],
            [p.buttons & 0xFF for p in ps], ps[0].character,
            [playable(frames[i - 1], frames[i]) for i in range(1, len(frames))],
        )
    result = IntentLabels([(0, 0)] * len(frames))
    edges = deque(maxlen=5)
    candidates = {}
    # A real stick rolling from 6 to 2 traverses 3 (or neutral). Reimu's
    # recorded 560-series DP often ends in 6 and overlaps a literal 236.
    variants = {k: (v,) for k, v in MOTIONS.items()}
    variants[2] += ((5, 3, 2, 3), (5, 0, 2, 3))
    for i in range(1, len(frames)):
        prev, f = frames[i - 1 : i + 1]
        a, b = prev.players[side], f.players[side]
        if not playable(prev, f) or a.face != b.face:
            edges.clear()
            candidates.clear()
            continue
        if (a.kx, a.ky) != (b.kx, b.ky):
            edges.append((i, DIR.index((b.kx * a.face, b.ky))))
            dirs = tuple(d for _, d in edges)
            for intent, patterns in variants.items():
                for pat in patterns:
                    if dirs[-len(pat) :] == pat and i - edges[-len(pat)][0] <= MACRO_MAX_SPAN:
                        candidates[intent] = (edges[-len(pat)][0] - 1, i)
        if not retire_spell_intent and (b.buttons & 32 and not a.buttons & 32):
            result[i - 1] = (5, b.buttons)
            candidates.clear()
        if a.action == b.action:
            continue
        # Native Reimu's 540-series is reverse-DP (421), not in this
        # action space. Don't turn its trailing 214 into a false BC label.
        reimu_skill = {0: 1, 1: 3, 3: 2}.get((b.action - 500) // 20)
        for intent in (2, 1, 3, 4, 6, 7):
            if intent not in candidates:
                continue
            start, end = candidates[intent]
            if i - end > MACRO_MAX_TRIGGER_GAP:
                continue
            trig_mask = 6 if (retire_spell_intent and intent <= 4) else 7
            trigger = next(
                (frames[t].players[side].buttons & trig_mask for t in range(i, end - 1, -1)
                 if frames[t].players[side].buttons & trig_mask),
                0,
            )
            skill = (
                intent <= 4
                and 500 <= b.action < 600
                and trigger
                and (b.character != 0 or intent == 4 or intent == reimu_skill)
            )
            dash = b.action in ({6: (200, 202, 206), 7: (201, 203, 207)}.get(intent, ()))
            if skill or dash:
                result[start] = (intent, trigger if skill else 0)
                result.macro_end[start] = i
                edges.clear()
                candidates.clear()
                break
    return result


def split(path, character, seed, *, val_fraction=0.20, global_val_split=False, cache_dir=None):
    """Match-disjoint (train_rows, val_rows) split.

    When `global_val_split=True` (Phase 9 v8), holds out the global `character=-1`
    validation split (`split_shard_ids(..., val_fraction, seed, character=-1)`) so that
    specialist fine-tuning (`character >= 0`) NEVER leaks matches from `raw_val_probes.npz`.
    """
    path = Path(path)
    entries = None
    if cache_dir is not None:
        rc = cache_dir if isinstance(cache_dir, RawWireCache) else load_raw_cache(cache_dir)
        entries = [(Path(e["path"]), e) for e in rc.shards]
    if entries is None:
        files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
        entries = [(f, metadata(f)) for f in files]

    groups = {}
    for f, m in entries:
        sides = [i for i in range(2) if character in (-1, int(m[f"p{i+1}_char"]))]
        if sides and int(m["wire_version"]) != wire.VERSION:
            raise ValueError(
                f"{f}: wire v{m['wire_version']}, expected v{wire.VERSION}; re-extract the original replay"
            )
        if sides:
            groups.setdefault(str(m["match_id"]), []).append((f, m, sides))
    ids = sorted(groups, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).digest())
    if not ids:
        raise ValueError("no matching training matches")

    if global_val_split:
        cd = cache_dir.root if isinstance(cache_dir, RawWireCache) else cache_dir
        _, global_val_ids = split_shard_ids(
            path, val_fraction=val_fraction, seed=seed, character=-1, cache_dir=cd
        )
        global_val_set = set(global_val_ids)
        val_keys = [k for k in ids if k in global_val_set]
        train_keys = [k for k in ids if k not in global_val_set]
        if not train_keys:
            # Tiny synthetic dataset where all matches landed in global_val (e.g. 1-2 matches).
            if len(ids) > 1:
                v = max(1, round(len(ids) * float(val_fraction)))
                v = min(v, len(ids) - 1)
                train_keys, val_keys = ids[v:], ids[:v]
            else:
                train_keys, val_keys = list(ids), []
        elif not val_keys and len(train_keys) > 1:
            # Specialist has zero matches in global_val: hold out 1 match strictly inside train_keys
            # while guaranteeing train_keys stays 100% disjoint from global_val_set.
            val_keys, train_keys = train_keys[:1], train_keys[1:]
        return [[row for k in keys for row in groups[k]] for keys in (train_keys, val_keys)]

    v = max(1, round(len(ids) * float(val_fraction))) if (len(ids) > 1 and val_fraction > 0.0) else 0
    if len(ids) > 1 and v >= len(ids):
        v = len(ids) - 1
    return [[row for k in keys for row in groups[k]] for keys in (ids[v:], ids[:v])]


def collate(samples):
    numeric, a, c, w, objects = zip(*samples)
    lengths = [o.size(1) for o in objects]
    if max(lengths) == 0:
        obj_dim = objects[0].size(2)
        padded = torch.zeros((len(samples), 0, obj_dim), dtype=objects[0].dtype, device=objects[0].device)
        mask = torch.zeros((len(samples), 1), dtype=torch.bool, device=objects[0].device)
    else:
        padded = torch.nn.utils.rnn.pad_sequence([o[0] for o in objects], batch_first=True)
        lens = torch.tensor(lengths, device=padded.device)
        mask = torch.arange(padded.size(1) + 1, device=padded.device)[None, :] > lens[:, None]
    return (*(torch.cat(col) for col in (numeric, a, c, w)), padded, mask)


def windows(length, budget, chunk, seed):
    """Stratify contiguous clips across a match; never splice their histories."""
    if budget is None or length <= budget:
        return [(0, length)]
    count = min(8, max(1, budget // chunk))
    rng = random.Random(seed)
    spans = []
    for k in range(count):
        lo = k * length // count
        hi = (k + 1) * length // count
        size = (k + 1) * budget // count - k * budget // count
        start = rng.randint(lo, hi - size)
        spans.append((start, start + size))
    return spans


def human_aggression(frames, side):
    """Match-level style label (never a per-frame action feature).

    Give equal weight to time in melee range and A's share of attack inputs;
    with no attacks the latter has a neutral prior.
    """
    count = close = melee = shots = 0
    for f, g in zip(frames, frames[1:]):
        if not playable(f, g):
            continue
        count += 1
        close += abs(f.players[0].x - f.players[1].x) < 250
        buttons = g.players[side].buttons
        melee += bool(buttons & 1)
        shots += bool(buttons & 6)
    proximity = close / count if count else 0.5
    melee_share = (melee + 1) / (melee + shots + 2)
    return 0.6 + 0.4 * (proximity + melee_share)


def _playable_segments(frames, start, end):
    """Split [start, end) into maximal contiguous playable segments."""
    segs = []
    i = start
    while i < end:
        while i < end and not playable(frames[i], frames[i + 1]):
            i += 1
        s = i
        while i < end and playable(frames[i], frames[i + 1]):
            i += 1
        if i > s:
            segs.append((s, i))
    return segs


def _preload(rows, cache, workers=8):
    if cache is None:
        return
    todo = []
    seen = set()
    for path, _, _ in rows:
        if path not in cache and path not in seen:
            seen.add(path)
            todo.append(path)
    if not todo:
        return
    if len(todo) <= 2 or workers <= 1:
        for p in todo:
            cache[p] = load(p)[0]
        return
    with ThreadPoolExecutor(max_workers=min(workers, len(todo))) as ex:
        for p, frames in zip(todo, ex.map(lambda q: load(q)[0], todo)):
            cache[p] = frames


def _v8_state_weight_from_numeric(num_t: torch.Tensor) -> torch.Tensor:
    """Exact Bayes-unbiased state-only importance weight w(s_t) from v8 numeric[N, 134]:
    opp_is_crushed=5.0, under_threat=2.0, combo_or_hitstop=1.5, neutral=1.0.
    Matches `wire_cache.extract_v8_batch` bit-for-bit.
    """
    is_opp_crushed = num_t[:, 68] > 0.5
    under_threat = (
        (num_t[:, 97] > 0.5)
        | (num_t[:, 98] > 0.35)
        | (num_t[:, 83] > 0.5)
        | (num_t[:, 84] > 0.5)
    )
    combo_hs = (num_t[:, 93] > 0.5) | (num_t[:, 128] > 0.5) | (num_t[:, 65] > 0.5)
    return torch.where(
        is_opp_crushed,
        num_t.new_full((num_t.shape[0],), 5.0),
        torch.where(
            under_threat,
            num_t.new_full((num_t.shape[0],), 2.0),
            torch.where(
                combo_hs,
                num_t.new_full((num_t.shape[0],), 1.5),
                num_t.new_full((num_t.shape[0],), 1.0),
            ),
        ),
    )


def _v8_hold_nll(hl: torch.Tensor, hy: torch.Tensor, cmin: torch.Tensor, hold_durations=HOLD_DURATIONS_V8) -> torch.Tensor:
    """Exact CE (cmin == 0) + right-censored survival NLL -log sum_{D_j >= cmin} P(j) (cmin in {2, 3})."""
    log_p = F.log_softmax(hl, dim=-1)
    nll = -log_p.gather(1, hy.unsqueeze(1)).squeeze(1)
    for c_val in (2, 3):
        cm = cmin == c_val
        if cm.any():
            ge_idx = [j for j, d_v in enumerate(hold_durations) if int(d_v) >= c_val]
            nll = torch.where(cm, -torch.logsumexp(log_p[:, ge_idx], dim=-1), nll)
    return nll


def _v8_step_and_accumulate(
    *,
    net,
    opt,
    dev,
    feat_flat,
    d_all,
    b_all,
    i_all,
    sup_mask,
    h_mask,
    y_all,
    raw_bits_all,
    prev_bits_all,
    iy_all,
    trig_all,
    hy_all,
    cmin_all,
    sw_all,
    dir_chg_all,
    btn_on_all,
    weights,
    v8_idx_t,
    v8_map_t,
    hold_durs_t,
    acc,
    bf16=False,
    grad_sync=None,
):
    """Shared masked v8 loss + backward + rich diagnostic accumulation for both cached and in-memory paths."""
    if not sup_mask.any():
        if opt is not None and grad_sync is not None:
            # Data-parallel ranks step in lockstep. A rank whose batch holds no supervised frame still has to
            # join the gradient exchange (it contributes zeros) and apply the shared update; if it skipped the
            # step, its next collective call would meet the other ranks' gradient exchange and gloo aborts the
            # process (exit 0xC0000409, nothing logged), and its weights would drift from theirs.
            opt.zero_grad(set_to_none=True)
            grad_sync(net)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            acc["updates"] += 1
        return

    # Cast logits to fp32 for exact logsumexp / CE / BCE numerical stability
    d = d_all[sup_mask].float()
    b = b_all[sup_mask].float()
    logits = i_all[sup_mask].float()
    y = y_all[sup_mask]
    raw_bits = raw_bits_all[sup_mask].float()
    prev_bits = prev_bits_all[sup_mask]
    iy = iy_all[sup_mask]
    trig = trig_all[sup_mask]
    sw = sw_all[sup_mask].float()
    d_chg = dir_chg_all[sup_mask]
    b_on = btn_on_all[sup_mask]

    # 1. 7-way v8 intent CE over V8_INTENT_INDICES=(0,1,2,3,4,6,7), population-normalized iw * state_w
    logits_v8 = logits.index_select(1, v8_idx_t)
    iy_compact = v8_map_t[iy.clamp(0, v8_map_t.shape[0] - 1)]
    iw = weights[iy]
    intent_ce = F.cross_entropy(logits_v8, iy_compact, reduction="none")
    sw_sum = sw.sum().clamp_min(1e-6)
    intent_loss = (intent_ce * iw * sw).sum() / sw_sum

    # 2. Direction CE masked strictly to direct frames (iy == 0)
    m_dir = iy == 0
    m_sk = (iy >= 1) & (iy <= 4)
    if logits.shape[1] == 9:
        m_sk = m_sk | (iy == 8)          # v12: 421 is a skill motion with a B/C trigger
    if m_dir.any():
        dir_ce = F.cross_entropy(d[m_dir], y[m_dir], reduction="none")
        sw_d = sw[m_dir]
        dir_loss = (dir_ce * sw_d).sum() / sw_d.sum().clamp_min(1e-6)
    else:
        dir_ce = None
        dir_loss = d.sum() * 0.0

    # 3. Buttons: 6-bit Bernoulli NLL (sum) on iy == 0; 2-way Categorical CE on b[:, 1:3] for skill iy in 1..4;
    #    masked out on dashes (iy in 6, 7).
    btn_num = b.new_tensor(0.0)
    btn_den = b.new_tensor(0.0)
    b_direct_vec = None
    b_skill_vec = None
    if m_dir.any():
        b_direct_vec = F.binary_cross_entropy_with_logits(b[m_dir], raw_bits[m_dir], reduction="none").sum(1)
        btn_num = btn_num + (b_direct_vec * sw[m_dir]).sum()
        btn_den = btn_den + sw[m_dir].sum()
    if m_sk.any():
        trig_y = ((trig[m_sk] & 4) != 0).long()
        b_skill_vec = F.cross_entropy(b[m_sk, 1:3], trig_y, reduction="none")
        btn_num = btn_num + (b_skill_vec * sw[m_sk]).sum()
        btn_den = btn_den + sw[m_sk].sum()
    btn_loss = (btn_num / btn_den.clamp_min(1e-6)) if (m_dir.any() or m_sk.any()) else (b.sum() * 0.0)

    # 4. EGO-conditioned hold head on h_mask (exact CE + right-censored survival NLL)
    hl = None
    hold_nll_vec = None
    if h_mask.any():
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            hl = net.hold_logits(feat_flat[h_mask], y_all[h_mask], raw_bits_all[h_mask])
        hl = hl.float()
        hy = hy_all[h_mask]
        cmin = cmin_all[h_mask]
        sw_h = sw_all[h_mask].float()
        hold_nll_vec = _v8_hold_nll(hl, hy, cmin, HOLD_DURATIONS_V8)
        hold_loss = (hold_nll_vec * sw_h).sum() / sw_h.sum().clamp_min(1e-6)
    else:
        hold_loss = d.sum() * 0.0

    loss = dir_loss + btn_loss + intent_loss + hold_loss
    if opt is not None:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_sync is not None:
            grad_sync(net)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    # --- Diagnostics (detached, zero grad overhead) ---
    with torch.no_grad():
        n_sup = int(len(iy))
        acc["loss_sum"] += float(loss.item()) * n_sup
        acc["n"] += n_sup
        acc["updates"] += 1
        acc["label_hist"].update(iy.tolist())

        # Debiased human intent logits for accurate val precision/recall & unweighted NLL
        _, _, i_deb = human_policy_logits((d, b, logits), weights)
        i_deb_v8 = i_deb.index_select(1, v8_idx_t)
        intent_unw_ce = F.cross_entropy(i_deb_v8, iy_compact, reduction="none")
        acc["unw_intent_sum"] += float(intent_unw_ce.sum().item())
        acc["unw_intent_n"] += n_sup

        # Calibration of the macro head as a sampler: expected macro count per class under the
        # debiased human distribution, and the probability it gives the true macro on labelled frames.
        # (argmax recall is ~0 by construction for a class that is right on <1% of decisions.)
        p_int = i_deb_v8.softmax(1)
        p_sum = p_int.sum(0).tolist()
        for c_i, v8_i in enumerate(v8_idx_t.tolist()):
            acc["int_p_sum"][v8_i] += p_sum[c_i]
        pos_m = iy != 0
        if pos_m.any():
            acc["int_true_p_sum"] += float(p_int[pos_m].gather(1, iy_compact[pos_m].unsqueeze(1)).sum().item())

        pred_c = i_deb_v8.argmax(1)
        pred_i = v8_idx_t[pred_c]
        acc["pred_positive"] += int((pred_i != 0).sum().item())
        ok_i = pred_i == iy
        acc["intent_ok"] += int(ok_i.sum().item())
        acc["positive_ok"] += int((ok_i & (iy != 0)).sum().item())
        acc["positive_n"] += int((iy != 0).sum().item())

        # Critical subset (state_w > 1.0)
        crit_sup = sw > 1.0
        if crit_sup.any():
            acc["crit_intent_sum"] += float(intent_unw_ce[crit_sup].sum().item())
            acc["crit_intent_n"] += int(crit_sup.sum().item())

        if m_dir.any():
            n_dir = int(m_dir.sum().item())
            acc["unw_dir_sum"] += float(dir_ce.sum().item())
            acc["unw_dir_n"] += n_dir
            acc["unw_btn_sum"] += float(b_direct_vec.sum().item())
            acc["unw_btn_n"] += n_dir
            crit_d = sw[m_dir] > 1.0
            if crit_d.any():
                acc["crit_dir_sum"] += float(dir_ce[crit_d].sum().item())
                acc["crit_dir_n"] += int(crit_d.sum().item())
                acc["crit_btn_sum"] += float(b_direct_vec[crit_d].sum().item())
                acc["crit_btn_n"] += int(crit_d.sum().item())

            d_m = d[m_dir]
            y_m = y[m_dir]
            b_m = b[m_dir]
            tb_m = raw_bits[m_dir] > 0.5
            pb_m = prev_bits[m_dir]
            dc_m = d_chg[m_dir]
            bo_m = b_on[m_dir]

            # Change-frame NLL: the copycat-proof selection signal (frames where the human changes input)
            if dc_m.any():
                acc["chg_dir_sum"] += float(dir_ce[dc_m].sum().item())
                acc["chg_dir_n"] += int(dc_m.sum().item())
            b_chg = bo_m.any(1)
            if b_chg.any():
                acc["chg_btn_sum"] += float(b_direct_vec[b_chg].sum().item())
                acc["chg_btn_n"] += int(b_chg.sum().item())

            pred_d = d_m.argmax(1)
            bp_m = b_m.sigmoid()
            pred_b = b_m > 0.0
            acc["dir_ok"] += int((pred_d == y_m).sum().item())
            acc["dir_n"] += n_dir
            acc["od_ok"] += int(((pred_d == y_m) & dc_m).sum().item())
            acc["od_n"] += int(dc_m.sum().item())

            acc["bit_ok"] += int((pred_b == tb_m).sum().item())
            acc["btn_tp"] += int((pred_b & tb_m).sum().item())
            acc["btn_pp"] += int(pred_b.sum().item())
            acc["btn_pos"] += int(tb_m.sum().item())
            acc["ob_hit"] += int((pred_b & bo_m).sum().item())
            acc["ob_n"] += int(bo_m.sum().item())
            acc["btn_p50_hits"] += int((bp_m[:, :4] >= 0.5).any(1).sum().item())
            acc["btn_p50_n"] += n_dir
            acc["cc_tp"] += int((pred_b[:, 4] & tb_m[:, 4]).sum().item())
            acc["cc_pp"] += int(pred_b[:, 4].sum().item())
            acc["cc_pos"] += int(tb_m[:, 4].sum().item())
            acc["sp_tp"] += int((pred_b[:, 5] & tb_m[:, 5]).sum().item())
            acc["sp_pp"] += int(pred_b[:, 5].sum().item())
            acc["sp_pos"] += int(tb_m[:, 5].sum().item())

            # Exact audit_bc.py-aligned button onset calibration over eligible (~prev_btn) bits
            elig = ~pb_m
            y_on = tb_m & elig
            p05 = (bp_m >= 0.5) & elig
            p03 = (bp_m >= 0.30) & elig
            acc["ob_tp05"] += int((p05 & y_on).sum().item())
            acc["ob_pp05"] += int(p05.sum().item())
            acc["ob_tp03"] += int((p03 & y_on).sum().item())
            acc["ob_pp03"] += int(p03.sum().item())
            acc["ob_elig_pos"] += int(y_on.sum().item())
            acc["ob_soft_tp"] += float((bp_m * y_on.float()).sum().item())
            acc["ob_soft_pp"] += float((bp_m * elig.float()).sum().item())

        if m_sk.any():
            n_sk = int(m_sk.sum().item())
            acc["unw_btn_sum"] += float(b_skill_vec.sum().item())
            acc["unw_btn_n"] += n_sk
            crit_sk = sw[m_sk] > 1.0
            if crit_sk.any():
                acc["crit_btn_sum"] += float(b_skill_vec[crit_sk].sum().item())
                acc["crit_btn_n"] += int(crit_sk.sum().item())

        if hl is not None:
            n_h = int(len(hy))
            acc["hold_nll_sum"] += float(hold_nll_vec.sum().item())
            acc["hold_total_n"] += n_h
            crit_h = sw_h > 1.0
            if crit_h.any():
                acc["crit_hold_sum"] += float(hold_nll_vec[crit_h].sum().item())
                acc["crit_hold_n"] += int(crit_h.sum().item())
            log_p = F.log_softmax(hl, dim=-1)
            probs = log_p.exp()
            acc["hold_max_p_sum"] += float(probs.max(dim=1).values.sum().item())
            acc["hold_ent_sum"] += float((-(probs * log_p).sum(dim=1)).sum().item())
            exp_dur = (probs * hold_durs_t).sum(dim=1)
            any_btn = raw_bits_all[h_mask].sum(dim=1) > 0.5
            if any_btn.any():
                acc["hold_ebtn_sum"] += float(exp_dur[any_btn].sum().item())
                acc["hold_ebtn_n"] += int(any_btn.sum().item())
            no_btn = ~any_btn
            if no_btn.any():
                acc["hold_enobtn_sum"] += float(exp_dur[no_btn].sum().item())
                acc["hold_enobtn_n"] += int(no_btn.sum().item())
            acc["hold_censor_n"] += int((cmin > 0).sum().item())
            exact_m = cmin == 0
            hp = hl.argmax(1)
            if exact_m.any():
                hy_ex = hy[exact_m]
                hp_ex = hp[exact_m]
                acc["hold_ok"] += int((hp_ex == hy_ex).sum().item())
                acc["hold_exact_n"] += int(exact_m.sum().item())
                for k in range(4):
                    acc["hold_true_hist"][k] += int((hy_ex == k).sum().item())
            for k in range(4):
                acc["hold_pred_hist"][k] += int((hp == k).sum().item())


def _new_v8_acc(n_int=8):
    return dict(
        loss_sum=0.0, n=0, updates=0, label_hist=Counter(),
        unw_dir_sum=0.0, unw_dir_n=0, unw_btn_sum=0.0, unw_btn_n=0,
        unw_intent_sum=0.0, unw_intent_n=0,
        crit_dir_sum=0.0, crit_dir_n=0, crit_btn_sum=0.0, crit_btn_n=0,
        crit_intent_sum=0.0, crit_intent_n=0, crit_hold_sum=0.0, crit_hold_n=0,
        intent_ok=0, positive_ok=0, positive_n=0, pred_positive=0,
        dir_ok=0, dir_n=0, od_ok=0, od_n=0,
        chg_dir_sum=0.0, chg_dir_n=0, chg_btn_sum=0.0, chg_btn_n=0,
        int_p_sum=[0.0] * n_int, int_true_p_sum=0.0,
        bit_ok=0, btn_tp=0, btn_pp=0, btn_pos=0, ob_hit=0, ob_n=0,
        btn_p50_hits=0, btn_p50_n=0,
        cc_tp=0, cc_pp=0, cc_pos=0, sp_tp=0, sp_pp=0, sp_pos=0,
        ob_tp05=0, ob_pp05=0, ob_tp03=0, ob_pp03=0, ob_elig_pos=0,
        ob_soft_tp=0.0, ob_soft_pp=0.0,
        hold_nll_sum=0.0, hold_total_n=0, hold_ok=0, hold_exact_n=0,
        hold_censor_n=0, hold_max_p_sum=0.0, hold_ent_sum=0.0,
        hold_ebtn_sum=0.0, hold_ebtn_n=0, hold_enobtn_sum=0.0, hold_enobtn_n=0,
        hold_true_hist=[0, 0, 0, 0], hold_pred_hist=[0, 0, 0, 0],
    )


def _finalize_v8_metrics(acc):
    n = acc["n"]
    if not n:
        return None
    dir_n = max(1, acc["dir_n"])
    prec = acc["btn_tp"] / acc["btn_pp"] if acc["btn_pp"] else 0.0
    rec = acc["btn_tp"] / acc["btn_pos"] if acc["btn_pos"] else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    def _f1(tp, pp, pos):
        p = tp / pp if pp else 0.0
        r = tp / pos if pos else 0.0
        return 2 * p * r / (p + r) if (p + r) else 0.0

    unw_dir = acc["unw_dir_sum"] / max(1, acc["unw_dir_n"])
    unw_btn = acc["unw_btn_sum"] / max(1, acc["unw_btn_n"])
    unw_int = acc["unw_intent_sum"] / max(1, acc["unw_intent_n"])
    hold_nll = acc["hold_nll_sum"] / max(1, acc["hold_total_n"])
    unweighted_loss = unw_dir + unw_btn + unw_int + (hold_nll if acc["hold_total_n"] else 0.0)
    chg_dir = acc["chg_dir_sum"] / acc["chg_dir_n"] if acc["chg_dir_n"] else None
    chg_btn = acc["chg_btn_sum"] / acc["chg_btn_n"] if acc["chg_btn_n"] else None
    # Selection loss: direction/button NLL only on frames where the human CHANGES input (+ intent & hold),
    # so a model that just keeps the previous input cannot win checkpoint selection.
    change_loss = (
        (chg_dir if chg_dir is not None else unw_dir)
        + (chg_btn if chg_btn is not None else unw_btn)
        + unw_int
        + (hold_nll if acc["hold_total_n"] else 0.0)
    )

    crit_loss = (
        (acc["crit_dir_sum"] / max(1, acc["crit_dir_n"]) if acc["crit_dir_n"] else 0.0)
        + (acc["crit_btn_sum"] / max(1, acc["crit_btn_n"]) if acc["crit_btn_n"] else 0.0)
        + (acc["crit_intent_sum"] / max(1, acc["crit_intent_n"]) if acc["crit_intent_n"] else 0.0)
        + (acc["crit_hold_sum"] / max(1, acc["crit_hold_n"]) if acc["crit_hold_n"] else 0.0)
    )

    dir_acc = acc["dir_ok"] / dir_n
    onset_dir_acc = acc["od_ok"] / acc["od_n"] if acc["od_n"] else 0.0
    mean_hp = sum(c * d for c, d in zip(acc["hold_pred_hist"], HOLD_DURATIONS_V8)) / max(1, acc["hold_total_n"])
    e_btn = acc["hold_ebtn_sum"] / acc["hold_ebtn_n"] if acc["hold_ebtn_n"] else None
    e_nobtn = acc["hold_enobtn_sum"] / acc["hold_enobtn_n"] if acc["hold_enobtn_n"] else None

    soft_denom = acc["ob_soft_pp"] + acc["ob_elig_pos"]
    soft_f1 = (2.0 * acc["ob_soft_tp"] / soft_denom) if soft_denom > 0 else 0.0
    rate_ratio = (acc["ob_soft_pp"] / acc["ob_elig_pos"]) if acc["ob_elig_pos"] > 0 else 1.0

    return dict(
        intent_label_hist=[acc["label_hist"][i] for i in range(len(acc["int_p_sum"]))],
        intent_acc=acc["intent_ok"] / n,
        intent_positive_recall=acc["positive_ok"] / acc["positive_n"] if acc["positive_n"] else None,
        intent_positives=acc["positive_n"],
        intent_predicted_positive=acc["pred_positive"],
        intent_positive_precision=acc["positive_ok"] / acc["pred_positive"] if acc["pred_positive"] else None,
        intent_expected=[round(v, 2) for v in acc["int_p_sum"]],
        intent_rate_ratio=(sum(acc["int_p_sum"][1:]) / acc["positive_n"]) if acc["positive_n"] else None,
        intent_true_mean_p=(acc["int_true_p_sum"] / acc["positive_n"]) if acc["positive_n"] else None,
        intent_base_rate=acc["positive_n"] / n,
        loss=acc["loss_sum"] / n,
        unweighted_loss=unweighted_loss,
        change_loss=change_loss,
        change_dir_nll=chg_dir,
        change_btn_nll=chg_btn,
        crit_loss=crit_loss,
        direction_acc=dir_acc,
        onset_dir_acc=onset_dir_acc,
        onset_dir_ratio=onset_dir_acc / max(dir_acc, 1e-6),
        button_bit_acc=acc["bit_ok"] / (6 * dir_n),
        button_prec=prec,
        button_rec=rec,
        button_f1=f1,
        change_card_f1=_f1(acc["cc_tp"], acc["cc_pp"], acc["cc_pos"]),
        spell_btn_f1=_f1(acc["sp_tp"], acc["sp_pp"], acc["sp_pos"]),
        onset_btn_rec=acc["ob_hit"] / acc["ob_n"] if acc["ob_n"] else 0.0,
        onset_btn_f1_05=_f1(acc["ob_tp05"], acc["ob_pp05"], acc["ob_elig_pos"]),
        onset_btn_f1_03=_f1(acc["ob_tp03"], acc["ob_pp03"], acc["ob_elig_pos"]),
        soft_onset_btn_f1=soft_f1,
        onset_btn_rate_ratio=rate_ratio,
        btn_p50_rate=acc["btn_p50_hits"] / max(1, acc["btn_p50_n"]),
        hold_acc=acc["hold_ok"] / max(1, acc["hold_exact_n"]),
        hold_nll=hold_nll,
        hold_true_hist=acc["hold_true_hist"],
        hold_pred_hist=acc["hold_pred_hist"],
        mean_hold_pred=mean_hp,
        hold_mean_prob_max_bucket=acc["hold_max_p_sum"] / max(1, acc["hold_total_n"]),
        hold_entropy=acc["hold_ent_sum"] / max(1, acc["hold_total_n"]),
        hold_e_btn=e_btn,
        hold_e_nobtn=e_nobtn,
        hold_censor_count=acc["hold_censor_n"],
        samples=n,
        updates=acc["updates"],
    )


def _ddp_average_grads(net):
    """Average gradients across ranks. Params whose grad is None on EVERY rank stay None (AdamW then
    skips them, as in single-process training); a param used on some ranks only gets zeros elsewhere."""
    import torch.distributed as dist
    world = dist.get_world_size()
    params = [p for p in net.parameters() if p.requires_grad]
    has = torch.tensor([p.grad is not None for p in params], dtype=torch.uint8)
    dist.all_reduce(has, op=dist.ReduceOp.MAX)
    live = [p for p, h in zip(params, has.tolist()) if h]
    if not live:
        return
    flat = torch.cat([
        (p.grad.detach().float() if p.grad is not None else torch.zeros(p.numel(), dtype=torch.float32)).reshape(-1)
        for p in live
    ])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= world
    off = 0
    for p in live:
        n = p.numel()
        g = flat[off:off + n].view_as(p).to(p.dtype)
        if p.grad is None:
            p.grad = g.clone()
        else:
            p.grad.copy_(g)
        off += n


def _ddp_reduce_acc(acc):
    """Sum every counter of a v8 metrics accumulator across ranks (in place)."""
    import torch.distributed as dist
    keys = sorted(k for k, v in acc.items() if isinstance(v, (int, float)) and not isinstance(v, bool))
    vec = torch.tensor([float(acc[k]) for k in keys], dtype=torch.float64)
    ips = torch.tensor(acc["int_p_sum"], dtype=torch.float64)
    dist.all_reduce(ips, op=dist.ReduceOp.SUM)
    acc["int_p_sum"] = ips.tolist()
    lh = torch.tensor([float(acc["label_hist"][i]) for i in range(len(acc["int_p_sum"]))], dtype=torch.float64)
    th = torch.tensor(acc["hold_true_hist"], dtype=torch.float64)
    ph = torch.tensor(acc["hold_pred_hist"], dtype=torch.float64)
    for t in (vec, lh, th, ph):
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    for k, v in zip(keys, vec.tolist()):
        acc[k] = int(round(v)) if isinstance(acc[k], int) else v
    acc["label_hist"] = Counter({i: int(round(v)) for i, v in enumerate(lh.tolist()) if v})
    acc["hold_true_hist"] = [int(round(v)) for v in th.tolist()]
    acc["hold_pred_hist"] = [int(round(v)) for v in ph.tolist()]
    acc["updates"] = int(round(vec[keys.index("updates")].item() / dist.get_world_size()))


class _prefetched:
    """Run a batch generator in a daemon thread, `depth` items ahead. Exceptions re-raise in the
    consumer; `close()` stops the producer (used on max_updates early exit)."""

    _END = object()

    def __init__(self, gen, depth=2):
        import queue
        import threading
        self._q = queue.Queue(maxsize=max(1, int(depth)))
        self._stop = threading.Event()
        self._gen = gen
        self._t = threading.Thread(target=self._run, name="bc-prefetch", daemon=True)
        self._t.start()

    def _put(self, item):
        import queue
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        try:
            for item in self._gen:
                if not self._put(item):
                    return
            self._put(self._END)
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            self._put(("__prefetch_error__", exc))

    def __iter__(self):
        return self

    def __next__(self):
        item = self._q.get()
        if item is self._END:
            raise StopIteration
        if isinstance(item, tuple) and len(item) == 2 and item[0] == "__prefetch_error__":
            raise item[1]
        return item

    def close(self):
        import queue
        self._stop.set()
        while True:  # drain so a blocked producer can observe the stop flag
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._t.join(timeout=10)
        try:
            self._gen.close()
        except (RuntimeError, ValueError):
            pass


def _run_epoch_v8_cached(
    rows,
    net,
    dev,
    chunk,
    opt,
    max_updates,
    frames_per_match,
    seed,
    raw_cache: RawWireCache,
    use_mirror,
    weights,
    delay_frames,
    delay_min,
    batch_size,
    h_dropout,
    h_zero_prob,
    bf16,
    prefetch=True,
    ddp=None,
    ext_sidecar=None,
    hold_lock_px=HOLD_LOCK_PX_DEFAULT,
):
    """High-throughput vectorized Phase 9 (v8) BC epoch over lossless RawWireCache (zero .npz I/O).
    v12 (net.feature_version 12): observation delay as env.Delay (delay_frames / delay_min, per-segment lag trace;
    opponent parts read at the lagged frame), autoregressive heads teacher-forced on the true intent / direction /
    buttons, 421 labels, v12 habit + extension features (`ext_sidecar`: wire_cache_v12.ExtSidecar or None),
    and the hold lock as forced decision frames (every locked frame and the frame after it decide anew).
    With `prefetch`, batch assembly runs one/two batches ahead in a background thread; the produced
    batches and their order are identical to the serial path, so results are bit-identical."""
    net.train(opt is not None)
    if not rows:
        return None

    is_v12 = net.feature_version >= 12
    if is_v12:
        from .wire_cache_v12 import (
            extract_v12_batch, habit12_delayed_segment, habit12_segment_from_cache, hold_lock_from_cache,
        )
        v12_delayed = bool(delay_frames)   # each segment is a fresh env.Delay (prepare_v8_segment's lag trace)
    acc = _new_v8_acc(9 if is_v12 else 8)
    v8_idx_t = torch.tensor(V12_INTENT_INDICES if is_v12 else V8_INTENT_INDICES, device=dev, dtype=torch.long)
    v8_map_t = torch.tensor(V12_INTENT_TO_COMPACT if is_v12 else _V8_INTENT_TO_COMPACT, device=dev, dtype=torch.long)
    hold_durs_t = torch.tensor(HOLD_DURATIONS_V8, device=dev, dtype=torch.float32)
    # v12 features are ego-centric and this loop never flips a stream: a "mirror" copy would be the same stream
    # again (2x the work for nothing), so v12 trains each stream once.
    mirror_modes = (False, True) if (use_mirror and not is_v12) else (False,)
    use_skill = net.feature_version >= 10
    use_habit = net.feature_version == 11
    habit_lag = habit_nominal_lag(delay_frames, delay_min)
    eff_h_drop = float(h_dropout) if opt is not None else 0.0
    eff_h_zero = float(h_zero_prob) if opt is not None else 0.0

    streams = []
    for path, m, sides in rows:
        entry = raw_cache.shard_for(path)
        f_start = int(entry["frame_start"])
        f_end = int(entry["frame_end"])
        T = int(entry["num_frames"])
        if T <= 1:
            continue
        labels = {s: label_intents_from_cache(raw_cache, f_start, f_end, s, retire_spell_intent=True, with_421=is_v12)
                  for s in sides}
        aggrs = {s: human_aggression_from_cache(raw_cache, f_start, f_end, s) for s in sides}
        skills = (
            {s: skill_state_from_cache(raw_cache, f_start, f_end, s) for s in (0, 1)} if use_skill else None
        )
        spans = windows(T - 1, frames_per_match, chunk, f"{seed}:{m['match_id']}")
        for w_start, w_end in spans:
            segs = playable_segments_from_cache(raw_cache, f_start + w_start, f_start + w_end + 1)
            for s_rel, e_rel in segs:
                seg_s = w_start + s_rel
                seg_e = w_start + e_rel
                for s in sides:
                    elo_v = float(m[f"p{s+1}_elo"])
                    ag_v = aggrs[s]
                    d_seed = f"{seed}:{m['match_id']}:{s}:{seg_s}"
                    sk_pair = (skills[s], skills[1 - s]) if use_skill else None
                    for _mir in mirror_modes:
                        streams.append((f_start, f_end, s, elo_v, ag_v, labels[s], seg_s, seg_e, d_seed, sk_pair))

    if opt is not None and batch_size > 1:
        random.Random(seed + 999).shuffle(streams)
    if ddp is not None:
        rank, world = ddp
        streams = streams[rank::world]  # identical shuffle on every rank -> disjoint partitions
    if not streams and ddp is None:
        return None

    B = max(1, min(max(1, int(batch_size)), len(streams)))
    it = iter(streams)
    slots = [None] * B
    cursors = [0] * B
    h = torch.zeros((B, net.gru.hidden_size), device=dev)
    style_b = torch.zeros(B, dtype=torch.long, device=dev)
    bit_shifts = np.arange(6, dtype=np.uint8)

    def _prepare_slot(spec):
        f_start, f_end, s, elo_v, ag_v, lbls, seg_s, seg_e, d_seed, sk_pair = spec
        g0 = f_start + seg_s
        g1 = f_start + seg_e
        seg_data = prepare_v8_segment(raw_cache, g0, g1, s, delay_frames, delay_min, d_seed)
        skill_seg = None
        if sk_pair is not None:
            # me: undelayed; opponent: what the delayed view has revealed (state at its source frame)
            skill_seg = np.concatenate(
                (sk_pair[0][seg_data["g_me"] - f_start], sk_pair[1][seg_data["g_opp"] - f_start]), axis=1
            )
        # v11: the opponent's habit counters as the live tracker holds them on this delayed view,
        # on top of everything it did earlier in the match (so a clip from round 2 starts informed).
        habit_seg = (
            habit_segment_from_cache(raw_cache, f_start, f_end, s, seg_data, habit_lag) if use_habit else None
        )
        intr = np.asarray(seg_data["intr"])
        if is_v12:
            habit_seg = (habit12_delayed_segment(raw_cache, f_start, s, seg_data) if v12_delayed
                         else habit12_segment_from_cache(raw_cache, f_start, f_end, s, seg_data["g_me"]))
            # Hold lock: the policy decides on every locked frame and on the frame after one (env.Macro); the
            # lock reads the (delayed) view, as live.
            lock = hold_lock_from_cache(raw_cache, seg_data["g_me"], s, hold_lock_px,
                                        g_opp=seg_data["g_opp"], ready=seg_data["ready"])
            forced = lock.copy()
            forced[1:] |= lock[:-1]
            intr = intr | forced
        p_sl = np.asarray(raw_cache.p_i8[g0 : g1 + 1, s])  # one RAM copy; avoid per-element memmap access
        face = p_sl[:, 0]
        kx = p_sl[:, 2]
        ky = p_sl[:, 3]
        btns = p_sl[:, 4].astype(np.uint8)

        sup, h_sup, hold_y, cmin = split_hold_runs_v8(
            kx.tolist(), ky.tolist(), btns.tolist(), face.tolist(), lbls, seg_s, seg_e,
            intr.tolist(), HOLD_DURATIONS_V8, base_off=seg_s,
        )
        if is_v12:
            # On a locked frame the game holds the key for one frame whatever the model says, and the human's
            # run there is cut by the forced decision: no hold target (it would teach 'hold 1' near the opponent).
            h_sup = [bool(h) and not bool(lock[k]) for k, h in enumerate(h_sup)]
        ego = np.where(face[:-1] >= 0, 1, -1)
        ekx = np.clip(kx[1:].astype(np.int32) * ego, -1, 1)
        eky = np.clip(ky[1:].astype(np.int32), -1, 1)
        d_idx = _DIR_LUT[ekx + 1, eky + 1]
        dir_chg = (kx[1:] != kx[:-1]) | (ky[1:] != ky[:-1])
        prev_b = btns[:-1]
        tgt_b = btns[1:]
        raw_bits = ((tgt_b[:, None] >> bit_shifts) & 1).astype(np.float32)
        prev_bits = ((prev_b[:, None] >> bit_shifts) & 1).astype(np.bool_)
        btn_on = (((tgt_b & (~prev_b))[:, None] >> bit_shifts) & 1).astype(np.bool_)
        iy = np.fromiter((lbls[t][0] for t in range(seg_s, seg_e)), dtype=np.int64, count=seg_e - seg_s)
        trig = np.fromiter((lbls[t][1] for t in range(seg_s, seg_e)), dtype=np.int64, count=seg_e - seg_s)

        return dict(
            side=s,
            elo=elo_v,
            ag=ag_v,
            length=seg_e - seg_s,
            g_me=seg_data["g_me"],
            g_opp=seg_data["g_opp"],
            ready=seg_data["ready"],
            tracker=seg_data["tracker"],
            skill=skill_seg,
            habit=habit_seg,
            d_idx=d_idx,
            raw_bits=raw_bits,
            prev_bits=prev_bits,
            btn_on=btn_on,
            dir_chg=dir_chg,
            iy=iy,
            trig=trig,
            sup=np.asarray(sup, dtype=np.bool_),
            h_sup=np.asarray(h_sup, dtype=np.bool_),
            hold_y=np.asarray(hold_y, dtype=np.int64),
            cmin=np.asarray(cmin, dtype=np.int64),
        )

    def refill(b):
        spec = next(it, None)
        if spec is None:
            slots[b] = None
            cursors[b] = 0
            return False
        slots[b] = _prepare_slot(spec)
        cursors[b] = 0
        # GRU state is reset by the consumer (batch["reset"]); never touch `h` here (producer thread).
        return True

    for b in range(B):
        refill(b)

    def _batches():
        """Assemble [B, L] numpy/tensor batches. Pure data work (no autograd), so it can run in a
        background thread; `reset` lists slots that received a fresh segment before this batch."""
        reset = []
        while any(s is not None for s in slots):
            max_rem = max((s["length"] - cursors[b]) for b, s in enumerate(slots) if s is not None)
            L = min(chunk, max_rem)
            if L <= 0:
                return
            N = B * L

            g_me_b = np.zeros(N, dtype=np.int64)
            g_opp_b = np.zeros(N, dtype=np.int64)
            ready_b = np.zeros(N, dtype=np.bool_)
            sides_b = np.zeros(N, dtype=np.int64)
            tracker_b = np.zeros((N, 12), dtype=np.float32)
            skill_b = np.zeros((N, 10), dtype=np.uint8) if use_skill else None
            habit_b = (
                np.zeros((N, 50), dtype=np.float32) if is_v12
                else (np.zeros((N, 15), dtype=np.int32) if use_habit else None)
            )

            y_b = np.zeros(N, dtype=np.int64)
            raw_bits_b = np.zeros((N, 6), dtype=np.float32)
            prev_bits_b = np.zeros((N, 6), dtype=np.bool_)
            btn_on_b = np.zeros((N, 6), dtype=np.bool_)
            dir_chg_b = np.zeros(N, dtype=np.bool_)
            iy_b = np.zeros(N, dtype=np.int64)
            trig_b = np.zeros(N, dtype=np.int64)
            sup_b = np.zeros(N, dtype=np.bool_)
            h_sup_b = np.zeros(N, dtype=np.bool_)
            hy_b = np.zeros(N, dtype=np.int64)
            cmin_b = np.zeros(N, dtype=np.int64)

            elo_list = []
            ag_list = []
            done_slots = []
            for b in range(B):
                seg = slots[b]
                base = b * L
                if seg is None:
                    elo_list.append(1500.0)
                    ag_list.append(1.0)
                    continue
                elo_list.append(seg["elo"])
                ag_list.append(seg["ag"])
                cur = cursors[b]
                take = min(L, seg["length"] - cur)
                end_c = cur + take
                sl_dst = slice(base, base + take)
                sl_src = slice(cur, end_c)

                g_me_b[sl_dst] = seg["g_me"][sl_src]
                g_opp_b[sl_dst] = seg["g_opp"][sl_src]
                ready_b[sl_dst] = seg["ready"][sl_src]
                sides_b[sl_dst] = seg["side"]
                tracker_b[sl_dst] = seg["tracker"][sl_src]
                if use_skill:
                    skill_b[sl_dst] = seg["skill"][sl_src]
                if habit_b is not None:
                    habit_b[sl_dst] = seg["habit"][sl_src]

                y_b[sl_dst] = seg["d_idx"][sl_src]
                raw_bits_b[sl_dst] = seg["raw_bits"][sl_src]
                prev_bits_b[sl_dst] = seg["prev_bits"][sl_src]
                btn_on_b[sl_dst] = seg["btn_on"][sl_src]
                dir_chg_b[sl_dst] = seg["dir_chg"][sl_src]
                iy_b[sl_dst] = seg["iy"][sl_src]
                trig_b[sl_dst] = seg["trig"][sl_src]
                sup_b[sl_dst] = seg["sup"][sl_src]
                h_sup_b[sl_dst] = seg["h_sup"][sl_src]
                hy_b[sl_dst] = seg["hold_y"][sl_src]
                cmin_b[sl_dst] = seg["cmin"][sl_src]

                if take < L:
                    pad_sl = slice(base + take, base + L)
                    last_i = end_c - 1
                    g_me_b[pad_sl] = seg["g_me"][last_i]
                    g_opp_b[pad_sl] = seg["g_opp"][last_i]
                    ready_b[pad_sl] = seg["ready"][last_i]
                    sides_b[pad_sl] = seg["side"]
                    tracker_b[pad_sl] = seg["tracker"][last_i]
                    if use_skill:
                        skill_b[pad_sl] = seg["skill"][last_i]
                    if habit_b is not None:
                        habit_b[pad_sl] = seg["habit"][last_i]

                cursors[b] = end_c
                if end_c >= seg["length"]:
                    done_slots.append(b)

            if is_v12:
                feats = extract_v12_batch(raw_cache, g_me_b, sides_b, tracker_b, skill_b, habit_b, ext_sidecar,
                                          net.input_delay, knowledge_version=net.knowledge,
                                          g_opp=g_opp_b, ready=ready_b)
            else:
                feats = extract_v8_batch(
                    raw_cache, g_me_b, g_opp_b, ready_b, sides_b, tracker_b,
                    v9=(net.feature_version >= 9), skill=skill_b, habit=habit_b,
                )
            yield dict(
                L=L, N=N, reset=reset, feats=feats, elo=elo_list, ag=ag_list,
                y=y_b, raw_bits=raw_bits_b, prev_bits=prev_bits_b, iy=iy_b, trig=trig_b, hy=hy_b,
                cmin=cmin_b, dir_chg=dir_chg_b, btn_on=btn_on_b, sup=sup_b, h_sup=h_sup_b,
            )
            # Refill finished slots for the NEXT batch; the consumer zeroes their GRU state.
            reset = [b for b in done_slots if refill(b)]

    if prefetch:
        batch_iter = _prefetched(_batches(), depth=2)
    else:
        batch_iter = _batches()

    ddp_train = ddp is not None and opt is not None
    grad_sync = _ddp_average_grads if ddp_train else None
    try:
        while True:
            bt = next(batch_iter, None)
            if ddp_train:
                # Every rank must run the same number of synchronized steps: stop as soon as any
                # rank runs dry (drops at most a few tail batches of a balanced shuffled partition).
                import torch.distributed as dist
                flag = torch.tensor([0 if bt is None else 1], dtype=torch.int32)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                if int(flag.item()) == 0:
                    break
            elif bt is None:
                break
            for b in bt["reset"]:
                h[b].zero_()
            L, N = bt["L"], bt["N"]
            num_t, act_t, card_t, wth_t, obj_f, obj_bi, sw_t = bt["feats"]
            if dev.type != "cpu":
                num_t = num_t.to(dev); act_t = act_t.to(dev); card_t = card_t.to(dev)
                wth_t = wth_t.to(dev); obj_f = obj_f.to(dev); obj_bi = obj_bi.to(dev); sw_t = sw_t.to(dev)

            elo_t = torch.tensor(bt["elo"], device=dev, dtype=torch.float32)
            ag_t = torch.tensor(bt["ag"], device=dev, dtype=torch.float32)
            sup_mask = torch.from_numpy(bt["sup"]).to(dev)
            h_mask = torch.from_numpy(bt["h_sup"]).to(dev)

            with torch.set_grad_enabled(opt is not None):
                with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    enc = net.encode_actor_ragged(num_t, act_t, card_t, wth_t, obj_f, obj_bi).reshape(B, L, -1)
                    x_seq = net.gru_input(enc, elo_t, style_b, ag_t)
                    h_seq, h_last = net.unroll_gru(x_seq, h)
                    feat = net.policy_features(enc, h_seq, h_dropout=eff_h_drop, h_zero_prob=eff_h_zero)
                    feat_flat = feat.reshape(N, -1)
                    y_all = torch.from_numpy(bt["y"]).to(dev)
                    if is_v12:
                        # Teacher forcing: the true intent, and the direction the macro would send with it.
                        iy_t = torch.from_numpy(bt["iy"]).to(dev)
                        d_all, b_all, i_all = ar_dbi(net, feat_flat, iy_t, torch.where(iy_t == 0, y_all, 0))
                    else:
                        d_all, b_all, i_all = net.actor_heads(feat_flat)

                _v8_step_and_accumulate(
                    net=net, opt=opt, dev=dev,
                    feat_flat=feat_flat, d_all=d_all, b_all=b_all, i_all=i_all,
                    sup_mask=sup_mask, h_mask=h_mask,
                    y_all=y_all,
                    raw_bits_all=torch.from_numpy(bt["raw_bits"]).to(dev),
                    prev_bits_all=torch.from_numpy(bt["prev_bits"]).to(dev),
                    iy_all=torch.from_numpy(bt["iy"]).to(dev),
                    trig_all=torch.from_numpy(bt["trig"]).to(dev),
                    hy_all=torch.from_numpy(bt["hy"]).to(dev),
                    cmin_all=torch.from_numpy(bt["cmin"]).to(dev),
                    sw_all=sw_t,
                    dir_chg_all=torch.from_numpy(bt["dir_chg"]).to(dev),
                    btn_on_all=torch.from_numpy(bt["btn_on"]).to(dev),
                    weights=weights, v8_idx_t=v8_idx_t, v8_map_t=v8_map_t, hold_durs_t=hold_durs_t,
                    acc=acc, bf16=bf16, grad_sync=grad_sync,
                )
                h = h_last.float().detach()

            if max_updates and acc["updates"] >= max_updates:
                break
    finally:
        close = getattr(batch_iter, "close", None)
        if close is not None:
            close()

    if ddp is not None:
        _ddp_reduce_acc(acc)

    return _finalize_v8_metrics(acc)


def run_epoch(
    rows,
    net,
    dev,
    chunk,
    opt,
    max_updates=None,
    frames_per_match=None,
    seed=0,
    cache=None,
    use_mirror=True,
    intent_weights=None,
    delay_frames=14,
    delay_min=None,
    prev_action_dropout=0.2,
    batch_size=1,
    *,
    raw_cache=None,
    h_dropout=0.0,
    h_zero_prob=0.0,
    bf16=False,
    ddp=None,
    ext_sidecar=None,
    hold_lock_px=HOLD_LOCK_PX_DEFAULT,
):
    is_v8 = net.feature_version >= 8
    n_int = 9 if net.feature_version >= 12 else 8
    weights = torch.tensor(intent_weights or ([1] + [16] * (n_int - 1)), device=dev, dtype=torch.float32)

    if is_v8 and raw_cache is not None:
        extra = dict(ext_sidecar=ext_sidecar, hold_lock_px=hold_lock_px) if net.feature_version >= 12 else {}
        return _run_epoch_v8_cached(
            rows, net, dev, chunk, opt, max_updates, frames_per_match, seed,
            raw_cache, use_mirror, weights, delay_frames, delay_min, batch_size,
            h_dropout, h_zero_prob, bf16, ddp=ddp, **extra,
        )
    if ddp is not None:
        raise ValueError("--ddp-procs requires the v8/v9 raw-cache BC path")
    if net.feature_version >= 10:
        # The in-memory path rebuilds trackers per round segment and would lose the match-level
        # state (equipped skills, v11 opponent habits); only the raw-cache path computes it from the
        # whole match.
        raise ValueError("v10+ BC requires the raw wire cache (build it with python -m soku_ai.wire_cache)")

    net.train(opt is not None)
    if not rows:
        return None

    label_hist = Counter()
    hold_true_hist = [0, 0, 0, 0]
    hold_pred_hist = [0, 0, 0, 0]
    hold_ok = hold_n = btn_p50_hits = btn_p50_n = 0
    cc_tp = cc_pp = cc_pos = sp_tp = sp_pp = sp_pos = 0
    intent_ok = positive_ok = positive_n = pred_positive = 0
    # loss_sum, dir_ok, bit_ok, n, updates, tp, pred_pos, true_pos, onset_dir_ok, onset_dir_n, onset_btn_hit, onset_btn_n
    totals = [0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    v8_acc = _new_v8_acc() if is_v8 else None
    v8_idx_t = torch.tensor(V8_INTENT_INDICES, device=dev, dtype=torch.long) if is_v8 else None
    v8_map_t = torch.tensor(_V8_INTENT_TO_COMPACT, device=dev, dtype=torch.long) if is_v8 else None
    hold_durs_t = torch.tensor(HOLD_DURATIONS_V8, device=dev, dtype=torch.float32) if is_v8 else None
    eff_h_drop = float(h_dropout) if (is_v8 and opt is not None) else 0.0
    eff_h_zero = float(h_zero_prob) if (is_v8 and opt is not None) else 0.0

    mirror_modes = (False, True) if use_mirror else (False,)
    pa_rng = random.Random(seed + 1337)
    uses_pa = net.feature_version in (5, 7)
    has_cont = net.feature_version == 5
    is_hold = net.feature_version in (6, 7)
    use_aggr = net.feature_version >= 4

    # Process large uncached datasets in bounded memory groups (e.g. 128 matches -> ~5 GB peak RAM).
    group_size = len(rows) if (cache is not None or len(rows) <= 128) else max(128, int(batch_size) * 2)
    for g_idx in range(0, len(rows), group_size):
        group_rows = rows[g_idx : g_idx + group_size]
        local_cache = cache if cache is not None else {}
        _preload(group_rows, local_cache)
        streams = []
        for path, m, sides in group_rows:
            frames = local_cache[path]
            labels = {s: label_intents(frames, s, retire_spell_intent=is_v8) for s in sides}
            aggrs = {s: human_aggression(frames, s) for s in sides} if use_aggr else {}
            spans = windows(len(frames) - 1, frames_per_match, chunk, f"{seed}:{m['match_id']}")
            for w_start, w_end in spans:
                segs = _playable_segments(frames, w_start, w_end)
                for seg_s, seg_e in segs:
                    for s in sides:
                        if is_hold:
                            sup, h_sup, hold_y = split_hold_runs(frames, s, labels[s], seg_s, seg_e)
                        else:
                            sup = h_sup = hold_y = None
                        elo_v = float(m[f"p{s+1}_elo"])
                        ag_v = aggrs.get(s, 1.0)
                        for mirror in mirror_modes:
                            streams.append((
                                frames, s, mirror, elo_v, ag_v, labels[s], seg_s, seg_e,
                                sup, h_sup, hold_y, f"{seed}:{m['match_id']}:{s}:{seg_s}",
                            ))
        if not streams:
            continue
        if opt is not None and batch_size > 1:
            random.Random(seed + 999 + g_idx).shuffle(streams)

        B = min(max(1, int(batch_size)), len(streams))
        it = iter(streams)
        slots = [None] * B
        cursors = [0] * B
        delays = [None] * B
        hists = [None] * B
        v8_slot_meta = [None] * B
        h = torch.zeros((B, net.gru.hidden_size), device=dev)

        def refill(b):
            seg = next(it, None)
            slots[b] = seg
            if seg is None:
                delays[b] = None
                hists[b] = None
                v8_slot_meta[b] = None
                cursors[b] = 0
                return False
            cursors[b] = seg[6]
            h[b].zero_()
            if is_v8:
                frames_s, s_i, mir_s, _, _, lbls_s, s_start, s_end, _, _, _, d_seed = seg
                dl = Delay(delay_frames, s_i, delay_min, d_seed, expose_opp_cards=True)
                tr = FrameTracker()
                views = []
                intr = [False] * (s_end - s_start)
                prev_v = None
                for k_off, t_idx in enumerate(range(s_start, s_end)):
                    cur_f = flip_observation(frames_s[t_idx]) if mir_s else frames_s[t_idx]
                    v = dl.push(cur_f)
                    views.append(v)
                    if prev_v is not None:
                        intr[k_off] = should_interrupt(prev_v, v, s_i)
                    prev_v = v
                kx_l = [frames_s[t].players[s_i].kx for t in range(s_start, s_end + 1)]
                ky_l = [frames_s[t].players[s_i].ky for t in range(s_start, s_end + 1)]
                bt_l = [frames_s[t].players[s_i].buttons for t in range(s_start, s_end + 1)]
                fc_l = [frames_s[t].players[s_i].face for t in range(s_start, s_end + 1)]
                sup_v8, hsup_v8, hy_v8, cmin_v8 = split_hold_runs_v8(
                    kx_l, ky_l, bt_l, fc_l, lbls_s, s_start, s_end, intr, HOLD_DURATIONS_V8, base_off=s_start
                )
                v8_slot_meta[b] = (views, tr, sup_v8, hsup_v8, hy_v8, cmin_v8)
                delays[b] = None
                hists[b] = None
            else:
                delays[b] = Delay(delay_frames, seg[1], delay_min, seg[11])
                hists[b] = ActionHistory() if uses_pa else None
                v8_slot_meta[b] = None
            return True

        for b in range(B):
            refill(b)

        style_b = torch.zeros(B, dtype=torch.long, device=dev)
        while any(s is not None for s in slots):
            max_rem = max((s[7] - cursors[b]) for b, s in enumerate(slots) if s is not None)
            L = min(chunk, max_rem)
            if L <= 0:
                break
            feats = []
            pas = []
            ds = []
            bs = []
            raw_bs = []
            prev_bs = []
            ys = []
            trigs = []
            dw = []
            bw = []
            dir_chg = []
            btn_on = []
            valids = []
            sups = []
            h_sups = []
            hys = []
            cmins = []
            elo_list = []
            ag_list = []
            done_slots = []
            dummy_feat = None

            for b in range(B):
                seg = slots[b]
                if seg is None:
                    elo_list.append(1500.0)
                    ag_list.append(1.0)
                    for _ in range(L):
                        feats.append(None)
                        if uses_pa:
                            pas.append(torch.zeros((1, PREV_ACTION_DIM), device=dev))
                        ds.append(0)
                        bs.append([0] * 6)
                        raw_bs.append([0] * 6)
                        prev_bs.append([False] * 6)
                        ys.append(0)
                        trigs.append(0)
                        dw.append(1.0)
                        bw.append(1.0)
                        dir_chg.append(False)
                        btn_on.append([False] * 6)
                        valids.append(False)
                        sups.append(False)
                        h_sups.append(False)
                        hys.append(0)
                        cmins.append(0)
                    continue
                frames, s, mirror, elo_v, ag_v, lbls, seg_s, seg_e, sup_arr, hsup_arr, hy_arr, _ = seg
                elo_list.append(elo_v)
                ag_list.append(ag_v)
                cur = cursors[b]
                dl = delays[b]
                hist = hists[b]
                v8_m = v8_slot_meta[b]
                last_feat = None
                for j in range(L):
                    if cur < seg_e:
                        f, g = frames[cur], frames[cur + 1]
                        if is_v8:
                            views_s, tr_s, sup_v8, hsup_v8, hy_v8, cmin_v8 = v8_m
                            off = cur - seg_s
                            v = views_s[off]
                            tr_s.update(v, s)
                            ft = features(v, s, dev, net.feature_version, tracker=tr_s)
                        else:
                            cur_f = flip_observation(f) if mirror else f
                            ft = features(dl.push(cur_f), s, dev, net.feature_version)
                        feats.append(ft)
                        last_feat = ft
                        if dummy_feat is None:
                            dummy_feat = ft
                        prev_p = f.players[s]
                        target = g.players[s]
                        ego = 1 if prev_p.face >= 0 else -1
                        d_idx = DIR.index((target.kx * ego, target.ky))
                        if uses_pa:
                            if opt is not None and prev_action_dropout > 0 and pa_rng.random() < prev_action_dropout:
                                pas.append(torch.zeros((1, PREV_ACTION_DIM), device=dev))
                            else:
                                pas.append(hist.vector().to(dev))
                            hist.update(d_idx, target.buttons)
                        ds.append(d_idx)
                        intent, trigger = lbls[cur]
                        ys.append(intent)
                        trigs.append(trigger)
                        btn_target = trigger if 1 <= intent <= 4 else target.buttons
                        raw_bs.append([(target.buttons >> k) & 1 for k in range(6)])
                        prev_bs.append([bool((prev_p.buttons >> k) & 1) for k in range(6)])
                        bs.append([(btn_target >> k) & 1 for k in range(6)])
                        d_changed = (target.kx, target.ky) != (prev_p.kx, prev_p.ky)
                        b_onset = (target.buttons & ~prev_p.buttons) != 0
                        b_changed = target.buttons != prev_p.buttons
                        if is_hold or is_v8:
                            dw.append(1.0)
                            bw.append(1.0)
                        elif has_cont:
                            dw.append(2.0 if d_changed else 1.0)
                            bw.append(2.5 if b_onset else (1.5 if b_changed else 1.0))
                        else:
                            dw.append(4.0 if d_changed else 1.0)
                            bw.append(5.0 if b_onset else (2.5 if b_changed else 1.0))
                        dir_chg.append(d_changed)
                        btn_on.append([bool(((target.buttons & ~prev_p.buttons) >> k) & 1) for k in range(6)])
                        valids.append(True)
                        if is_v8:
                            off = cur - seg_s
                            sups.append(sup_v8[off])
                            h_sups.append(hsup_v8[off])
                            hys.append(hy_v8[off])
                            cmins.append(cmin_v8[off])
                        elif is_hold:
                            off = cur - seg_s
                            sups.append(sup_arr[off])
                            h_sups.append(hsup_arr[off])
                            hys.append(hy_arr[off])
                            cmins.append(0)
                        else:
                            sups.append(True)
                            h_sups.append(False)
                            hys.append(0)
                            cmins.append(0)
                        cur += 1
                    else:
                        feats.append(last_feat)
                        if uses_pa:
                            pas.append(torch.zeros((1, PREV_ACTION_DIM), device=dev))
                        ds.append(0)
                        bs.append([0] * 6)
                        raw_bs.append([0] * 6)
                        prev_bs.append([False] * 6)
                        ys.append(0)
                        trigs.append(0)
                        dw.append(1.0)
                        bw.append(1.0)
                        dir_chg.append(False)
                        btn_on.append([False] * 6)
                        valids.append(False)
                        sups.append(False)
                        h_sups.append(False)
                        hys.append(0)
                        cmins.append(0)
                cursors[b] = cur
                if cur >= seg_e:
                    done_slots.append(b)

            if dummy_feat is None:
                break
            feats = [dummy_feat if x is None else x for x in feats]
            elo_t = torch.tensor(elo_list, device=dev, dtype=torch.float32)
            ag_t = torch.tensor(ag_list, device=dev, dtype=torch.float32) if use_aggr else None
            sup_mask = torch.tensor([v and sp for v, sp in zip(valids, sups)], device=dev, dtype=torch.bool)
            h_mask = torch.tensor([v and hp for v, hp in zip(valids, h_sups)], device=dev, dtype=torch.bool)
            collated = collate(feats)

            with torch.set_grad_enabled(opt is not None):
                with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=bf16 and is_v8):
                    enc = net.actor(collated).reshape(B, L, -1)
                    pa_seq = torch.cat(pas).reshape(B, L, PREV_ACTION_DIM) if uses_pa else None
                    x_seq = net.gru_input(enc, elo_t, style_b, ag_t, pa_seq)
                    h_seq, h_last = net.unroll_gru(x_seq, h)
                    feat = net.policy_features(enc, h_seq, h_dropout=eff_h_drop, h_zero_prob=eff_h_zero)
                    feat_flat = feat.reshape(B * L, -1)
                    if is_v8:
                        d_all, b_all, i_all = net.actor_heads(feat_flat)
                    else:
                        d_all = net.direction(feat_flat)
                        b_all = net.buttons(feat_flat)
                        i_all = net.intent(feat_flat)
                        if has_cont:
                            delta = net.action_continuity(pa_seq.reshape(B * L, PREV_ACTION_DIM))
                            d_all = d_all + delta[:, :9]
                            b_all = b_all + delta[:, 9:]
                        hold_all = net.hold(feat_flat) if is_hold else None

                if is_v8:
                    sw_all = _v8_state_weight_from_numeric(collated[0])
                    _v8_step_and_accumulate(
                        net=net, opt=opt, dev=dev,
                        feat_flat=feat_flat, d_all=d_all, b_all=b_all, i_all=i_all,
                        sup_mask=sup_mask, h_mask=h_mask,
                        y_all=torch.tensor(ds, device=dev, dtype=torch.long),
                        raw_bits_all=torch.tensor(raw_bs, device=dev, dtype=torch.float32),
                        prev_bits_all=torch.tensor(prev_bs, device=dev, dtype=torch.bool),
                        iy_all=torch.tensor(ys, device=dev, dtype=torch.long),
                        trig_all=torch.tensor(trigs, device=dev, dtype=torch.long),
                        hy_all=torch.tensor(hys, device=dev, dtype=torch.long),
                        cmin_all=torch.tensor(cmins, device=dev, dtype=torch.long),
                        sw_all=sw_all,
                        dir_chg_all=torch.tensor(dir_chg, device=dev, dtype=torch.bool),
                        btn_on_all=torch.tensor(btn_on, device=dev, dtype=torch.bool),
                        weights=weights, v8_idx_t=v8_idx_t, v8_map_t=v8_map_t, hold_durs_t=hold_durs_t,
                        acc=v8_acc, bf16=bf16,
                    )
                elif sup_mask.any():
                    d = d_all[sup_mask]
                    b = b_all[sup_mask]
                    logits = i_all[sup_mask]
                    y = torch.tensor(ds, device=dev)[sup_mask]
                    bits = torch.tensor(bs, device=dev, dtype=b.dtype)[sup_mask]
                    w_d = torch.tensor(dw, device=dev, dtype=d.dtype)[sup_mask]
                    w_b = torch.tensor(bw, device=dev, dtype=b.dtype)[sup_mask]
                    iy = torch.tensor(ys, device=dev)[sup_mask]
                    dir_loss = (F.cross_entropy(d, y, reduction="none") * w_d).sum() / w_d.sum()
                    btn_bce = F.binary_cross_entropy_with_logits(b, bits, reduction="none")
                    btn_per = btn_bce.sum(1) if is_hold else btn_bce.mean(1)
                    btn_loss = (btn_per * w_b).sum() / w_b.sum()
                    iw = weights[iy]
                    # A per-clip normalized denominator suppresses rare positives even
                    # when nominal class weights are high. Normalize over the population.
                    intent_loss = (F.cross_entropy(logits, iy, reduction="none") * iw).mean()
                    loss = dir_loss + btn_loss + intent_loss
                    if is_hold and h_mask.any():
                        hl = hold_all[h_mask]
                        hy = torch.tensor(hys, device=dev)[h_mask]
                        loss = loss + F.cross_entropy(hl, hy)
                        hp = hl.argmax(1)
                        hold_ok += (hp == hy).sum().item()
                        hold_n += len(hy)
                        for k in range(4):
                            hold_true_hist[k] += (hy == k).sum().item()
                            hold_pred_hist[k] += (hp == k).sum().item()
                    if opt:
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                        opt.step()

                    # Metrics over supervised decision frames
                    label_hist.update(iy.tolist())
                    predicted = logits.argmax(1)
                    pred_positive += (predicted != 0).sum().item()
                    ok = predicted == iy
                    intent_ok += ok.sum().item()
                    positive_ok += (ok & (iy != 0)).sum().item()
                    positive_n += (iy != 0).sum().item()
                    pred_d = d.argmax(1)
                    pred_b = b > 0
                    true_b = torch.tensor(raw_bs, device=dev, dtype=torch.bool)[sup_mask]
                    d_mask = torch.tensor(dir_chg, device=dev, dtype=torch.bool)[sup_mask]
                    b_on_mask = torch.tensor(btn_on, device=dev, dtype=torch.bool)[sup_mask]
                    btn_p50_hits += (b[:, :4].sigmoid() >= 0.5).any(1).sum().item()
                    btn_p50_n += len(y)
                    cc_tp += (pred_b[:, 4] & true_b[:, 4]).sum().item()
                    cc_pp += pred_b[:, 4].sum().item()
                    cc_pos += true_b[:, 4].sum().item()
                    sp_tp += (pred_b[:, 5] & true_b[:, 5]).sum().item()
                    sp_pp += pred_b[:, 5].sum().item()
                    sp_pos += true_b[:, 5].sum().item()
                    totals[0] += loss.item() * len(y)
                    totals[1] += (pred_d == y).sum().item()
                    totals[2] += (pred_b == true_b).sum().item()
                    totals[3] += len(y)
                    totals[4] += 1
                    totals[5] += (pred_b & true_b).sum().item()
                    totals[6] += pred_b.sum().item()
                    totals[7] += true_b.sum().item()
                    totals[8] += ((pred_d == y) & d_mask).sum().item()
                    totals[9] += d_mask.sum().item()
                    totals[10] += (pred_b & b_on_mask).sum().item()
                    totals[11] += b_on_mask.sum().item()
                h = h_last.float().detach()

            for b in done_slots:
                refill(b)
            cur_updates = v8_acc["updates"] if is_v8 else totals[4]
            if max_updates and cur_updates >= max_updates:
                break
        if cache is None:
            local_cache.clear()
        cur_updates = v8_acc["updates"] if is_v8 else totals[4]
        if max_updates and cur_updates >= max_updates:
            break

    if is_v8:
        return _finalize_v8_metrics(v8_acc)

    loss, dirs, bits, n, updates, tp, pp, tpos, od_ok, od_n, ob_hit, ob_n = totals
    if not n:
        return None
    prec = tp / pp if pp else 0.0
    rec = tp / tpos if tpos else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    def _bit_f1(btp, bpp, bpos):
        p = btp / bpp if bpp else 0.0
        r = btp / bpos if bpos else 0.0
        return 2 * p * r / (p + r) if (p + r) else 0.0

    res = dict(
        intent_label_hist=[label_hist[i] for i in range(8)],
        intent_acc=intent_ok / n,
        intent_positive_recall=positive_ok / positive_n if positive_n else None,
        intent_positives=positive_n,
        intent_predicted_positive=pred_positive,
        intent_positive_precision=positive_ok / pred_positive if pred_positive else None,
        loss=loss / n,
        direction_acc=dirs / n,
        onset_dir_acc=od_ok / od_n if od_n else 0.0,
        button_bit_acc=bits / (6 * n),
        button_prec=prec,
        button_rec=rec,
        button_f1=f1,
        change_card_f1=_bit_f1(cc_tp, cc_pp, cc_pos),
        spell_btn_f1=_bit_f1(sp_tp, sp_pp, sp_pos),
        onset_btn_rec=ob_hit / ob_n if ob_n else 0.0,
        btn_p50_rate=btn_p50_hits / max(1, btn_p50_n),
        samples=n,
        updates=updates,
    )
    if is_hold:
        mean_hp = sum(c * d for c, d in zip(hold_pred_hist, HOLD_DURATIONS)) / max(1, hold_n)
        res.update(
            hold_acc=hold_ok / max(1, hold_n),
            hold_true_hist=hold_true_hist,
            hold_pred_hist=hold_pred_hist,
            mean_hold_pred=mean_hp,
        )
    return res


def _resolve_raw_cache(path: Path, cache_dir, feature_version: int) -> RawWireCache | None:
    if feature_version < 8:
        return None
    if cache_dir == "":
        return None
    if cache_dir is not None:
        return load_raw_cache(cache_dir, mmap=True)
    # Auto-detect matching raw cache beside shards_dir (e.g. data/shards_v3 -> data/cache/shards_v3_raw)
    if path.is_dir():
        cand = path.parent / "cache" / f"{path.name}_raw"
        if (cand / "manifest.json").is_file():
            rc = load_raw_cache(cand, mmap=True)
            files = sorted(path.glob("*.npz"))
            if len(rc.shards) == len(files) and all(f.stem in rc.by_path for f in files):
                return rc
    return None


def _compute_intent_weights(
    train_rows,
    feature_version,
    *,
    cache=None,
    raw_cache: RawWireCache | None = None,
    delay=14,
    delay_min=None,
    seed=7,
):
    counts = Counter()
    is_v8 = feature_version >= 8
    is_v12 = feature_version >= 12
    if is_v8 and raw_cache is not None:
        for path, m, sides in train_rows:
            entry = raw_cache.shard_for(path)
            f_start = int(entry["frame_start"])
            f_end = int(entry["frame_end"])
            segs = playable_segments_from_cache(raw_cache, f_start, f_end)
            for side in sides:
                lbls = label_intents_from_cache(raw_cache, f_start, f_end, side, retire_spell_intent=True,
                                                with_421=is_v12)
                for seg_s, seg_e in segs:
                    g0, g1 = f_start + seg_s, f_start + seg_e
                    seg_d = prepare_v8_segment(
                        raw_cache, g0, g1, side, delay, delay_min, f"{seed}:{m['match_id']}:{side}:{seg_s}"
                    )
                    p_sl = raw_cache.p_i8[g0 : g1 + 1, side]
                    sup, _, _, _ = split_hold_runs_v8(
                        p_sl[:, 2], p_sl[:, 3], p_sl[:, 4].astype(np.uint8), p_sl[:, 0],
                        lbls, seg_s, seg_e, seg_d["intr"], HOLD_DURATIONS_V8, base_off=seg_s,
                    )
                    counts.update(lbls[seg_s + off][0] for off, is_s in enumerate(sup) if is_s)
    else:
        for g_idx in range(0, len(train_rows), 64):
            grp = train_rows[g_idx : g_idx + 64]
            lc = cache if cache is not None else {}
            _preload(grp, lc)
            for file, m, sides in grp:
                frames = lc[file]
                for side in sides:
                    lbls = label_intents(frames, side, retire_spell_intent=is_v8)
                    if is_v8:
                        for seg_s, seg_e in _playable_segments(frames, 0, len(frames) - 1):
                            dl = Delay(delay, side, delay_min, f"{seed}:{m['match_id']}:{side}:{seg_s}", expose_opp_cards=True)
                            intr = [False] * (seg_e - seg_s)
                            prev_v = None
                            for k_off, t_idx in enumerate(range(seg_s, seg_e)):
                                v = dl.push(frames[t_idx])
                                if prev_v is not None:
                                    intr[k_off] = should_interrupt(prev_v, v, side)
                                prev_v = v
                            kx_l = [frames[t].players[side].kx for t in range(seg_s, seg_e + 1)]
                            ky_l = [frames[t].players[side].ky for t in range(seg_s, seg_e + 1)]
                            bt_l = [frames[t].players[side].buttons for t in range(seg_s, seg_e + 1)]
                            fc_l = [frames[t].players[side].face for t in range(seg_s, seg_e + 1)]
                            sup, _, _, _ = split_hold_runs_v8(
                                kx_l, ky_l, bt_l, fc_l, lbls, seg_s, seg_e, intr, HOLD_DURATIONS_V8, base_off=seg_s
                            )
                            counts.update(lbls[seg_s + off][0] for off, is_s in enumerate(sup) if is_s)
                    elif feature_version in (6, 7):
                        for seg_s, seg_e in _playable_segments(frames, 0, len(frames) - 1):
                            sup, _, _ = split_hold_runs(frames, side, lbls, seg_s, seg_e)
                            counts.update(lbls[seg_s + off][0] for off, is_s in enumerate(sup) if is_s)
                    else:
                        counts.update(k for k, _ in lbls)
            if cache is None:
                lc.clear()

    if is_v8:
        # P0 #4: retire intent=5, require min_count>=10, cap positive weight <= 50.0
        idx = V12_INTENT_INDICES if is_v12 else V8_INTENT_INDICES
        pos_classes = tuple(k for k in idx if k != 0)
        present = sum(counts[k] >= 10 for k in pos_classes)
        raw_w = [1.0] * len(_V8_INTENT_TO_COMPACT if not is_v12 else V12_INTENT_TO_COMPACT)
        for k in pos_classes:
            if counts[k] >= 10:
                raw_w[k] = min(50.0, counts[0] / max(1, present * counts[k]))
            else:
                raw_w[k] = 1.0
        tot = sum(counts[k] for k in idx)
        mean = sum(counts[k] * raw_w[k] for k in idx) / max(1, tot)
        return [raw_w[k] / mean if k in idx else 1.0 for k in range(len(raw_w))]

    present = sum(counts[k] > 0 for k in range(1, 8))
    weights = [1.0] + [
        min(4000.0, counts[0] / max(1, present * counts[k])) if counts[k] else 1.0
        for k in range(1, 8)
    ]
    # Keep expected auxiliary loss scale ~1, independent of clip composition.
    mean = sum(counts[k] * weights[k] for k in range(8)) / max(1, sum(counts.values()))
    return [v / mean for v in weights]


def calibrate_intent_bias(net, rows, run, *, passes=4, min_count=30):
    """Shift `net.intent.bias` so the expected macro count per class matches the human count.

    Class-weighted CE followed by subtracting log(weight) is only calibrated for a perfect posterior;
    with partial timing discrimination it under-produces macros (measured ~0.5x). A per-class bias
    shift fixes the rate without touching what the head has learned about WHEN. `run(rows)` must
    evaluate the net without gradients and return v8 metrics (label hist + intent_expected).
    Returns a report dict with the ratios before/after.
    """
    report = dict(passes=0, before=None, after=None, classes={})
    for it in range(max(1, int(passes)) + 1):
        m = run(rows)
        if not m:
            break
        hist, exp = m["intent_label_hist"], m["intent_expected"]
        indices = V12_INTENT_INDICES if len(hist) == 9 else V8_INTENT_INDICES
        ratios = {k: (exp[k] / hist[k]) for k in indices if k != 0 and hist[k] >= min_count}
        if it == 0:
            report["before"] = {str(k): round(v, 3) for k, v in ratios.items()}
        report["after"] = {str(k): round(v, 3) for k, v in ratios.items()}
        report["classes"] = {str(k): int(hist[k]) for k in ratios}
        if it == passes or not ratios or all(abs(math.log(max(r, 1e-9))) < 0.03 for r in ratios.values()):
            break
        with torch.no_grad():
            for k, r in ratios.items():
                net.intent.bias[k] -= math.log(max(r, 1e-6))
        report["passes"] = it + 1
    return report


def train(
    path,
    steps=None,
    out=None,
    seed=7,
    *,
    epochs=1,
    chunk=32,
    character=-1,
    frames_per_match=None,
    d=64,
    lr=3e-4,
    init_from=None,
    threads=1,
    cosine=True,
    no_mirror=False,
    balance_intents=False,
    holdout_character=None,
    allow_transfer_overlap=False,
    delay=14,
    delay_min=None,
    feature_version=FEATURE_VERSION,
    upgrade_v5=False,
    upgrade_v6=False,
    prev_action_dropout=0.2,
    batch_size=1,
    val_fraction=None,
    split_seed=None,
    cache_dir=None,
    h_dropout=None,
    h_zero_prob=None,
    bf16=False,
    select_metric="blend",
    ddp_procs=1,
    calibrate_intent=True,
    d_ext=64,
    hold_lock_px=HOLD_LOCK_PX_DEFAULT,
    ext_cache=None,
    _ddp=None,
):
    """`ddp_procs > 1` spawns that many CPU processes (gloo) that split the match streams and average
    gradients every step; each uses `threads` intra-op threads and `batch_size` streams, so the
    effective batch is ddp_procs * batch_size. Only rank 0 prints and writes the checkpoint."""
    if int(ddp_procs) > 1 and _ddp is None:
        return _spawn_ddp(dict(locals()))
    rank = _ddp[0] if _ddp is not None else 0
    validate_delay(delay, delay_min)
    if epochs < 1 or chunk < 1 or batch_size < 1 or (steps is not None and steps < 1):
        raise ValueError("positive epochs/chunk/batch_size/steps required")
    if frames_per_match is not None and frames_per_match < chunk:
        raise ValueError("clip budget must cover at least one chunk")
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(threads)))

    is_v8 = feature_version >= 8
    eff_val_fraction = (0.10 if is_v8 else 0.20) if val_fraction is None else float(val_fraction)
    eff_split_seed = (42 if is_v8 else seed) if split_seed is None else int(split_seed)
    eff_h_dropout = (0.30 if is_v8 else 0.0) if h_dropout is None else float(h_dropout)
    eff_h_zero_prob = (0.15 if is_v8 else 0.0) if h_zero_prob is None else float(h_zero_prob)

    raw_cache = _resolve_raw_cache(Path(path), cache_dir, feature_version)
    is_v12 = feature_version >= 12
    ext_sidecar = None
    if is_v12:
        if raw_cache is None:
            raise ValueError("v12 BC requires the raw wire cache (--cache-dir)")
        # Observation delay as in training / netplay (env.Delay): the opponent part of every view (fighter, enemy
        # objects, its packet part, its knowledge rows, the habits it shows) is that of its lagged source frame.
        if delay_min is None:
            delay_min = delay
        from .wire_cache_v12 import ExtSidecar
        ext_root = Path(ext_cache) if ext_cache else raw_cache.root.parent / "ext_v12"
        ext_sidecar = ExtSidecar(ext_root, raw_cache)
        if rank == 0:
            print(f"v12 extension sidecar {ext_root}: {len(ext_sidecar)} matches with extension data "
                  f"(the rest train with the 'missing' flag)", flush=True)

    def _call_split(ch):
        if not is_v8 and val_fraction is None and raw_cache is None:
            return split(path, ch, eff_split_seed)
        return split(
            path,
            ch,
            eff_split_seed,
            val_fraction=eff_val_fraction,
            global_val_split=is_v8,
            cache_dir=raw_cache,
        )

    train_rows, val_rows = _call_split(character)
    if holdout_character is not None:
        if character != -1:
            raise ValueError("holdout-character is for all-roster pretraining")
        _, target_val = _call_split(holdout_character)
        held = {str(m["match_id"]) for _, m, _ in target_val}
        if not held:
            raise ValueError("no target validation matches")
        train_rows = [r for r in train_rows + val_rows if str(r[1]["match_id"]) not in held]
        val_rows = target_val

    dev = device()
    ck = None
    overlap = set()
    if init_from:
        from .model_v12 import ensure_v12_rev
        ck = ensure_v12_rev(torch.load(init_from, map_location=dev, weights_only=True))
        overlap = set(ck.get("stats", {}).get("train_ids", [])) & {str(m["match_id"]) for _, m, _ in val_rows}
        if overlap and not allow_transfer_overlap:
            raise ValueError(f"init checkpoint saw held-out matches: {sorted(overlap)}")
        if overlap:
            print(f"Validation is not independent: pretrained on {len(overlap)} validation matches.", flush=True)
        if upgrade_v6 and feature_version == 6 and ck["config"].get("feature_version") == 4:
            ck = upgrade_v4_to_v6(ck)
        elif upgrade_v5 and feature_version == 5 and ck["config"].get("feature_version") == 4:
            ck = upgrade_v4_to_v5(ck)
        elif feature_version in V8_FAMILY and ck["config"].get("feature_version") in V8_FAMILY \
                and ck["config"]["feature_version"] < feature_version:
            # Warm start from an older v8-family BC: new dims start with zero input weights.
            ck = {**ck, **upgrade_v8_family(ck, feature_version)}
        elif is_v12 and ck["config"].get("feature_version") in V8_FAMILY:
            # Warm start v12 from a v8..v11 model: function-preserving upgrade at width d.
            from .model_v12 import upgrade_to_v12
            ck = {**ck, **upgrade_to_v12(ck, d=int(ck["config"]["d"]) + int(d_ext), hold_lock_px=hold_lock_px)}
            ck.pop("training", None)
        elif is_v12 and ck["config"].get("feature_version") == 12:
            # A v12 model with older inputs gains the object activation / game knowledge inputs (zero weights).
            from .model_v12 import upgrade_v12_knowledge
            ck = upgrade_v12_knowledge(ck)
        if ck["config"].get("wire_version") != wire.VERSION or ck["config"].get("feature_version", 1) != feature_version:
            raise ValueError("init checkpoint feature_version mismatch")
        d = int(ck["config"]["d"])
        if is_v12:
            from .model import net_from_checkpoint
            net = net_from_checkpoint(ck).to(dev)
        else:
            net = SokuActorCritic(d=d, feature_version=feature_version).to(dev)
        sd = ck["model_state_dict"]
        if feature_version == 5 and "action_continuity.weight" not in sd:
            sd = {**sd, "action_continuity.weight": torch.zeros_like(net.action_continuity.weight)}
        net.load_state_dict(sd)
    elif is_v12:
        from .model_v12 import new_v12_inputs
        net = SokuActorCritic(d=d, feature_version=12,
                              v12=dict(d_ext=d_ext, input_delay=0, hold_lock_px=hold_lock_px, ext=True,
                                       **new_v12_inputs())).to(dev)
    else:
        net = SokuActorCritic(d=d, feature_version=feature_version).to(dev)
    if _ddp is not None:
        import torch.distributed as dist
        for t in net.state_dict().values():  # identical start on every rank
            dist.broadcast(t, src=0)
        torch.manual_seed(seed * 1009 + rank)  # distinct dropout masks per rank

    cache = None if raw_cache is not None else ({} if (character != -1 or len(train_rows) + len(val_rows) <= 120) else None)
    weights = [1.0] + [16.0] * (8 if is_v12 else 7)
    if is_v8:
        weights[5] = 1.0
    if balance_intents:
        weights = _compute_intent_weights(
            train_rows, feature_version, cache=cache, raw_cache=raw_cache,
            delay=delay, delay_min=delay_min, seed=seed,
        )

    # P0 #4: Re-shift pretrained intent.bias when transferring to new class weights so step 0 has zero prior shock.
    if init_from and is_v8:
        old_w = ck.get("config", {}).get("intent_loss_weights")
        if old_w is not None and len(old_w) == len(weights):
            old_wt = torch.tensor(old_w, device=dev, dtype=net.intent.bias.dtype).clamp_min(1e-6)
            new_wt = torch.tensor(weights, device=dev, dtype=net.intent.bias.dtype).clamp_min(1e-6)
            delta_b = new_wt.log() - old_wt.log()
            delta_b[5] = 0.0
            with torch.no_grad():
                net.intent.bias.add_(delta_b)

    if feature_version == 5 and upgrade_v5:
        cont_ids = {id(net.action_continuity.weight)}
        main_p = [p for p in net.parameters() if id(p) not in cont_ids]
        opt = torch.optim.AdamW(
            [{"params": main_p, "lr": lr}, {"params": [net.action_continuity.weight], "lr": min(3e-3, lr * 10)}],
            weight_decay=1e-4,
        )
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1) if (cosine and epochs > 1) else None

    config = dict(
        d=d, delay=delay, delay_min=delay_min, character=character, seed=seed, chunk=chunk, epochs=epochs,
        wire_version=wire.VERSION, feature_version=feature_version, ego_dir=True,
        frames_per_match=frames_per_match, lr=lr, holdout_character=holdout_character,
        init_from=str(init_from) if init_from else None,
    )
    if feature_version in (6, 7):
        config["has_hold"] = True
        config["hold_durations"] = list(HOLD_DURATIONS)
        config["btn_loss_reduction"] = "sum"
    if feature_version == 7:
        config["uses_prev_action"] = True
        config["card_vocab_size"] = CARD_VOCAB_SIZE
        config["prev_action_dropout"] = prev_action_dropout
    if is_v8:
        train_elos = [float(m[f"p{s+1}_elo"]) for _, m, sides in train_rows for s in sides]
        p90_elo = float(np.percentile(train_elos, 90)) if train_elos else INFER_ELO_DEFAULT
        infer_elo = round(min(2100.0, max(1000.0, p90_elo)), 1)
        config.update(
            has_hold=True,
            hold_durations=list(HOLD_DURATIONS_V8),
            btn_loss_reduction="sum",
            uses_prev_action=False,
            has_enc_skip=True,
            expose_opp_cards=True,
            interruptible=True,
            v8_mode=True,
            retire_spell_intent=True,
            card_vocab_size=CARD_VOCAB_SIZE,
            infer_elo=infer_elo,
            h_dropout=eff_h_dropout,
            h_zero_prob=eff_h_zero_prob,
            val_fraction=eff_val_fraction,
            split_seed=eff_split_seed,
        )
    config["intent_loss_weights"] = weights
    if is_v12:
        config["delay"] = int(delay)
        config["delay_min"] = int(delay_min)
        config["input_delay"] = 0
        config["v12"] = dict(d_ext=int(net.d_ext), input_delay=0, hold_lock_px=hold_lock_px, ext=True,
                             obj_dim=int(net.obj_dim), knowledge=net.knowledge, rev=int(net.v12_rev),
                             hold_lock=bool(net.v12_cfg.get("hold_lock", True)))
        config["labels_421"] = True
        if init_from and ck is not None:
            for k in ("upgraded_to_v12", "upgraded_from_feature_version", "upgraded_from_d", "opp_pred",
                      "upgraded_v12_inputs_from"):
                if ck["config"].get(k) is not None:
                    config[k] = ck["config"][k]

    losses = []
    best_score = float("inf")
    stats = {
        split_name: sorted({str(m["match_id"]) for _, m, _ in rows})
        for split_name, rows in (("train_ids", train_rows), ("val_ids", val_rows))
    }
    if init_from:
        if allow_transfer_overlap:
            stats["finetune_train_ids"] = stats["train_ids"]
            stats["transfer_overlap_ids"] = sorted(overlap)
        stats["train_ids"] = sorted(set(stats["train_ids"]) | set(ck.get("stats", {}).get("train_ids", [])))

    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(train_rows)
        options = dict(
            cache=cache,
            use_mirror=not no_mirror,
            intent_weights=weights,
            delay_frames=delay,
            delay_min=delay_min,
            prev_action_dropout=prev_action_dropout,
            batch_size=batch_size,
            raw_cache=raw_cache,
            h_dropout=eff_h_dropout,
            h_zero_prob=eff_h_zero_prob,
            bf16=bf16,
            ddp=_ddp,
        )
        if is_v12:
            options.update(ext_sidecar=ext_sidecar, hold_lock_px=hold_lock_px)
        tr = run_epoch(train_rows, net, dev, chunk, opt, steps, frames_per_match, seed + epoch, **options)
        if not tr:
            raise ValueError("no contiguous training transitions")
        val = run_epoch(val_rows, net, dev, chunk, None, frames_per_match=frames_per_match, seed=seed, **options)
        cur_lr = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step()
        if is_v8:
            ref = val if val is not None else tr
            # "blend" (default): change-frame NLL keeps copy-the-last-input models from winning, the
            # all-frame loss has ~10x the samples and stops a small validation set from picking a
            # lucky epoch (on a 22-match set change_loss alone swings +-0.1 between epochs).
            score = (
                ref["change_loss"] + ref["unweighted_loss"] if select_metric == "blend"
                else ref["change_loss"] if select_metric == "change"
                else ref["unweighted_loss"]
            )
        else:
            score = val["loss"] if val is not None else tr["loss"]
        is_best = score <= best_score
        if is_best:
            best_score = score
        if rank == 0:
            print(f"epoch {epoch+1}/{epochs} lr={cur_lr:.2e} best={is_best} train={tr} val={val}", flush=True)
        losses.append(tr["loss"])
        if out and is_best and rank == 0:
            torch.save(
                dict(
                    model_state_dict=net.state_dict(),
                    config=config,
                    val_metrics=val,
                    train_metrics=tr,
                    stats=stats,
                    epoch=epoch + 1,
                ),
                out,
            )

    if is_v8 and out and rank == 0 and calibrate_intent and raw_cache is not None and Path(out).is_file():
        # Calibrate the saved best epoch's macro rates on a fixed slice of TRAIN matches (never val).
        best_ck = torch.load(out, map_location=dev, weights_only=True)
        net.load_state_dict(best_ck["model_state_dict"])
        cal_rows = sorted(train_rows, key=lambda r: str(r[1]["match_id"]))[:150]
        eval_opts = dict(options, ddp=None)
        if _ddp is not None:
            torch.set_num_threads(min(16, max(1, int(threads)) * _ddp[1]))  # other ranks are done

        def _eval(rows):
            return run_epoch(rows, net, dev, chunk, None, frames_per_match=frames_per_match, seed=seed, **eval_opts)

        rep_cal = calibrate_intent_bias(net, cal_rows, _eval, passes=3)
        best_ck["model_state_dict"] = net.state_dict()
        best_ck["intent_calibration"] = rep_cal
        best_ck["val_metrics"] = _eval(val_rows) if val_rows else best_ck.get("val_metrics")
        torch.save(best_ck, out)
        vm = best_ck["val_metrics"] or {}
        print(f"intent calibration: {rep_cal} val intent_rate_ratio={vm.get('intent_rate_ratio')} "
              f"val intent_true_mean_p={vm.get('intent_true_mean_p')}", flush=True)
    return losses


def _ddp_worker(rank, kwargs, world, port):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        kwargs = dict(kwargs, ddp_procs=1, _ddp=(rank, world))
        train(**kwargs)
    finally:
        dist.destroy_process_group()


def _spawn_ddp(kwargs):
    import socket
    import torch.multiprocessing as mp
    world = int(kwargs.pop("ddp_procs"))
    kwargs.pop("_ddp", None)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_ddp_worker, args=(kwargs, world, port), nprocs=world, join=True)
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--steps", type=int)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=1, help="concurrent match streams per step (e.g. 32 or 64 on multicore CPU)")
    p.add_argument("--frames-per-match", type=int, help="stratified clip budget per match per epoch; default: all frames")
    p.add_argument("--character", type=int, default=-1)
    p.add_argument("--out", default="bc.pt")
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--delay", type=int, default=14)
    p.add_argument("--delay-min", type=int)
    p.add_argument("--feature-version", type=int, choices=(3, 4, 5, 6, 7, 8, 9, 10, 11, 12), default=FEATURE_VERSION)
    p.add_argument("--d-ext", type=int, default=64, help="v12: width of the extension stream (d = core + ext)")
    p.add_argument("--hold-lock-px", type=float, default=HOLD_LOCK_PX_DEFAULT,
                   help="v12: decide every frame closer than this (and in combos)")
    p.add_argument("--ext-cache", help="v12: extension sidecar dir (default: <raw cache>/../ext_v12)")
    p.add_argument("--upgrade-v5", action="store_true", help="warm-start v5 BC from a v4 checkpoint")
    p.add_argument("--upgrade-v6", action="store_true", help="warm-start v6 hold BC from a v4 checkpoint")
    p.add_argument("--prev-action-dropout", type=float, default=0.2, help="drop prev_action during v5/v7 BC training to prevent copy collapse")
    p.add_argument("--init-from", help="optional pretrained checkpoint to fine-tune from")
    p.add_argument("--allow-transfer-overlap", action="store_true", help="allow pretraining exposure to validation matches; metrics are not held-out")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--holdout-character", type=int, help="reserve the downstream character split before any multi-roster pretraining")
    p.add_argument("--balance-intents", action="store_true", help="equal aggregate training mass for direct and supported macro classes")
    p.add_argument("--no-mirror", action="store_true", help="skip redundant mirror duplicate (features are already ego-equivariant)")
    p.add_argument("--val-fraction", type=float, default=None, help="validation holdout fraction (default: 0.10 for v8, 0.20 for legacy)")
    p.add_argument("--split-seed", type=int, default=None, help="deterministic train/val split seed (default: 42 for v8 matching raw_val_probes.npz)")
    p.add_argument("--cache-dir", default=None, help="path to raw Wire-v3 cache dir (auto-detected for v8; pass '' to disable)")
    p.add_argument("--h-dropout", type=float, default=None, help="BC-only inverted dropout on GRU h_branch for v8 (default: 0.30)")
    p.add_argument("--h-zero-prob", type=float, default=None, help="BC-only whole-h_branch drop prob for v8 (default: 0.15)")
    p.add_argument("--bf16", action="store_true", help="enable CPU bfloat16 autocast for v8 forward/backward (fp32 loss & AdamW)")
    p.add_argument("--ddp-procs", type=int, default=1,
                   help="CPU data-parallel processes (gloo); each uses --threads and --batch-size")
    p.add_argument("--calibrate-intent", action=argparse.BooleanOptionalAction, default=True,
                   help="after training, shift the macro head bias so expected macro rates match the human rates")
    p.add_argument("--select-metric", choices=("blend", "change", "unweighted"), default="blend",
                   help="v8+ best-epoch criterion: change-frame NLL + all-frame loss (default), or either alone")
    train(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    main()
