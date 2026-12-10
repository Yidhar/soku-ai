"""Feature / model version 12.

What changes against the v8 family (v8..v11 keep their code paths untouched; everything here is gated on 12):

Observations (numeric[N12], see NUM_NUMERIC_V12 / v12_numeric_layout()):
  [0:164)    the v10 numeric block (v8 geometry/physics/flags/cards/timing, v9 state dims, v10 skill variants),
             bit-identical to `features(..., version=10)`; the old `character/32` scalar stays in it so that an
             upgraded v10 model sees exactly what it saw before (its new character embedding starts at zero).
  [164:214)  v12 opponent habits (replaces v11's whole-match averages): exponentially decayed event rates with
             time constants of 600 and 3600 fight frames (10 s / 60 s), bias corrected, plus how much history
             each average has, plus the last 4 wake-up choices (roll forward / roll back / in place) and the
             last 4 after-block choices (attack / jump / wait / dash) as one-hot sequences. Match-level state:
             it survives round resets and is cleared on a new match, like the v10 skills.
  [214:255)  extension-packet block (protocol.Ext, kind 6): 1 "missing" flag, then 20 dims per player (me, then
             the opponent masked by opp_known): card gauge / cards / front card cost and readiness, skill level
             per slot, attack / defence / speed power, time stop, combo rate / limit, special timers, hitstop,
             frame of the motion. All zero with the flag set when the game sends no extension packet.
  [255:255+15K) the model's own pending inputs (decided, not yet executed) when the checkpoint has
             input_delay = K > 0: per slot (oldest first) the ego direction one-hot and the 6 button bits.
  [then +120) game knowledge (game_knowledge.py, `knowledge_block`; fixed values from the game's pattern files):
             action descriptor (32) of my action, of the opponent's action (zero when not visible), then the
             sequence-position block (28) of me and of the opponent: frames until the next attack box, until
             the current attack box ends, until the sequence ends, flag bits of the current pose.
Actions tensor `a`: [my action, opponent action, my character, opponent character] (two columns more than v8);
objects: 34 dims = the 18 v8 dims + hashed object action id, hashed image id (both carried as floats and
embedded in the encoder), ext-present flag, frame of the object's motion, attack / hurt box counts ([18, 24)),
3 "activation" statistics from object_activation_v2.json (keyed by owner character and current object action,
`object_activation`): p_hit, dormant, eta ([24, 27)), 4 game-knowledge dims (pose resolved, frames until the
sequence's attack box, attack box ahead, waiting state = looping sequence without an attack box; [27, 31)) and
3 per-object trigger-rule dims (object_triggers.py: armed, trigger_eta, trigger_kind; [31, 34)) from the
disassembled update code of each object kind, evaluated against both fighters' state on the frame. All of
[18, 34) come from `object_token_ext` (vectorized; the cache path runs the same function on the sidecar's raw
values and the raw cache's fighter / object state).
Features always carry the 120 knowledge dims and 34 object dims; an encoder reads what its checkpoint has:
config["v12"]["obj_dim"] (24 for checkpoints made before these inputs) and config["v12"]["knowledge"] (the
game_knowledge.KNOWLEDGE_VERSION, None before), so older v12 checkpoints see exactly what they saw before;
`upgrade_v12_knowledge` gives them the new inputs through zero weights.

Network (d = d_core + d_ext; default 192 = 128 + 64):
  * Encoder = the v8 encoder at width d_core ("core", same parameter names, so v8-family weights drop in) with
    every new input column entering through zero-initialisable weights, next to an "ext" stream of width d_ext:
    (object tokens enter through obj.0 (core) and tok_ext.0 (ext stream); the game-knowledge numeric tail is
    the last input block of query.0 (core) and q_ext.0 (ext stream), after the learned embeddings)
    its own query MLP, per-object tokens, a multi-head cross-attention from that query to the object tokens
    and a max-pool over the enemy's live bullets, concatenated and projected. Output cat(core, ext) [d].
  * Character embedding nn.Embedding(20, 16) per fighter, input to the query, and FiLM of each fighter's action
    embedding with its own character vector: act * (1 + gamma(c)) + beta(c), gamma/beta zero-initialised.
  * GRUCell(d + 10, d) as before (pending inputs ride in the numeric block).
  * Fusion: x = cat(h, enc) [2d]; y = x + SiLU(LayerNorm(Linear(x))).
  * Autoregressive heads on y: intent (9 classes: v8's 8 + 421 as intent 8) -> direction | intent ->
    buttons | (intent, direction) -> hold | (direction, buttons). The conditioning inputs are one-hots
    concatenated to y. Teacher-forced logits for a given action: `SokuActorCritic.ar_heads`.

Upgrade (`upgrade_to_v12`): a v10/v11 checkpoint becomes a v12 checkpoint with the same policy (up to float
rounding): copied core weights, zero weights wherever a new input enters an old unit, ext stream / new GRU
units / new hold and value units with zero outgoing weights, fusion LayerNorm gain 0 (the block is the
identity), intent 421 with a very negative bias.
"""
from itertools import chain
import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import model as M
from .cards import CARD_VOCAB_SIZE

FEATURE_VERSION_V12 = 12
D_EXT_DEFAULT = 64
HOLD_LOCK_PX_DEFAULT = None   # 2026-12-10: the 220 px close-range rule is off (it halved wins vs the scripted AI); combos still per frame
NUM_INTENTS_V12 = 9
INTENT_421 = 8
V12_INTENT_INDICES = (0, 1, 2, 3, 4, 6, 7, 8)
V12_INTENT_TO_COMPACT = (0, 1, 2, 3, 4, 0, 5, 6, 7)
SKILL_INTENTS_V12 = (1, 2, 3, 4, 8)
INTENT_421_BIAS = -10.0      # upgrade: p(421) starts ~e-10 relative, BC moves it in a few hundred steps

NUM_BASE_V12 = M.NUM_NUMERIC_V10          # 164
HABIT12_DIM = 50
EXT_PLAYER_DIM = 20
EXT_DIM = 1 + 2 * EXT_PLAYER_DIM          # 41
PENDING_SLOT_DIM = 15
NUM_NUMERIC_V12 = NUM_BASE_V12 + HABIT12_DIM + EXT_DIM   # 255 (+ 15 * input_delay)
H12_START = NUM_BASE_V12
EXT_START = NUM_BASE_V12 + HABIT12_DIM
PENDING_START = NUM_NUMERIC_V12
OBJ_DIM_V12 = 34                # object token width of new checkpoints (and of the features)
OBJ_DIM_V12_LEGACY = 24         # checkpoints whose config has no v12.obj_dim
OBJ_EXT_DIM = 6                 # ext-derived dims of `ext_object_features`
OBJ_ACT_DIM = 3                 # activation dims of `object_activation`            -> token dims [24, 27)
OBJ_KN_START = 27               # game-knowledge dims (game_knowledge.OBJ_KN_NAMES)  -> token dims [27, 31)
OBJ_TRIG_START = 31             # per-object trigger dims (object_triggers.TRIGGER_NAMES) -> token dims [31, 34)
OBJ_HASH = 4096


def num_numeric_v12(input_delay=0):
    return NUM_NUMERIC_V12 + PENDING_SLOT_DIM * int(input_delay)


# ------------------------------------------------------------------------------------------------
# v12 opponent habits: decayed rates + recent wake-up / after-block choices
# ------------------------------------------------------------------------------------------------

HABIT12_TAUS = (600.0, 3600.0)
HABIT12_DECAYS = tuple(math.exp(-1.0 / t) for t in HABIT12_TAUS)
# Onset counters of the v11 block (model.HABIT_COUNTERS indices) whose rates are averaged, then `air`.
HABIT12_ONSETS = (M.H_JUMP, M.H_AIRDASH, M.H_DASH_F, M.H_DASH_B, M.H_MELEE, M.H_BULLET, M.H_SKILL, M.H_BLOCK, M.H_HIT)
# Per-minute divisors (v11's, plus block / hit).
HABIT12_SCALE = (8.0, 20.0, 20.0, 2.5, 40.0, 30.0, 15.0, 30.0, 20.0)
HABIT12_N = len(HABIT12_ONSETS) + 1       # + air
AB_ATTACK, AB_JUMP, AB_WAIT, AB_DASH = range(4)
WAKE_FWD, WAKE_BACK, WAKE_STAY = range(3)
_EMPTY4 = (-1, -1, -1, -1)
# (ema per tau x counter, weight per tau, wake choices newest first, after-block choices newest first, window age)
NO_HABIT12 = M.NO_HABIT12
assert NO_HABIT12 == ((0.0,) * (len(HABIT12_TAUS) * HABIT12_N), (0.0,) * len(HABIT12_TAUS), _EMPTY4, _EMPTY4, -1)
_NO_COUNTS = (0,) * len(M.HABIT_COUNTERS)


def _ab_class(act):
    if act in (6, 7, 8):
        return AB_JUMP
    if 200 <= act <= 203:
        return AB_DASH
    if 300 <= act < 700:
        return AB_ATTACK
    return None


def habit12_step(state, prev_act, act, y, fight):
    """Advance the v12 habit state by one observed frame of the opponent (pure). `fight`: match_state == 2
    and the opponent visible; other frames change nothing but close an open after-block window.
    Used by the live tracker and, frame by frame, by the cache path (`habit12_segment_from_cache`), so both
    agree exactly."""
    ema, ws, wake, ab, ab_age = state
    if not fight:
        return state if ab_age == -1 else (ema, ws, wake, ab, -1)
    inc, _ = M.habit_step(_NO_COUNTS, -1, prev_act, act, y)
    ev = [inc[k] for k in HABIT12_ONSETS]
    ev.append(inc[M.H_AIR])
    n = HABIT12_N
    new_ema = []
    for k, dk in enumerate(HABIT12_DECAYS):
        base = ema[k * n:(k + 1) * n]
        new_ema.extend(base[j] * dk + ev[j] for j in range(n))
    ws = tuple(w * dk + 1.0 for w, dk in zip(ws, HABIT12_DECAYS))
    onset = prev_act is not None and act != prev_act
    if onset and prev_act in (97, 98) and act in (197, 198, 199):
        wake = (act - 197,) + wake[:3]
    if ab_age >= 0:
        ab_age += 1
    if onset and 150 <= prev_act <= 166 and not 150 <= act <= 166:
        if ab_age >= 0:
            ab = (AB_WAIT,) + ab[:3]          # blocked again before choosing anything
        ab_age = 0
    if ab_age >= 0:
        cls = _ab_class(act) if onset else None
        if cls is not None:
            ab = (cls,) + ab[:3]
            ab_age = -1
        elif ab_age >= M.HABIT_AB_WINDOW:
            ab = (AB_WAIT,) + ab[:3]
            ab_age = -1
    return (tuple(new_ema), ws, wake, ab, ab_age)


def habit12_features(state):
    """The 50 v12 habit features of a `habit12_step` state."""
    ema, ws, wake, ab, _ = state
    n = HABIT12_N
    out = []
    for k, dk in enumerate(HABIT12_DECAYS):
        w = ws[k] if ws[k] > 1.0 else 1.0
        for j, sc in enumerate(HABIT12_SCALE):
            v = ema[k * n + j] / w * 3600.0 / sc
            out.append(v if v < M.HABIT_FEATURE_MAX else M.HABIT_FEATURE_MAX)
        v = ema[k * n + n - 1] / w
        out.append(v if v < 1.0 else 1.0)
    for k, dk in enumerate(HABIT12_DECAYS):
        out.append(ws[k] * (1.0 - dk))
    for c in wake:
        out.extend((float(c == 0), float(c == 1), float(c == 2)))
    for c in ab:
        out.extend((float(c == 0), float(c == 1), float(c == 2), float(c == 3)))
    return out


# ------------------------------------------------------------------------------------------------
# Extension packet features
# ------------------------------------------------------------------------------------------------

def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def ext_player_features(p, character):
    """20 dims of one fighter's protocol.ExtFighter."""
    from .skill_table import SKILL_SLOT_MOTION
    n_slots = len(SKILL_SLOT_MOTION.get(int(character), ())) or 4
    cost = p.card_cost[0] if p.card_cost else 65535
    out = [
        _c(p.card_gauge / 500.0, 0.0, 1.5),
        _c(p.card_count / 5.0, 0.0, 1.0),
        0.0 if cost == 65535 else _c(cost / 5.0, 0.0, 1.0),
        float(cost != 65535 and cost <= p.card_count),
    ]
    lv = p.skills
    for slot in range(5):
        best = 0
        for var in range(3):
            sid = var * n_slots + slot
            if slot < n_slots and sid < len(lv) and lv[sid] != 0xFF and lv[sid] > best:
                best = lv[sid]
        out.append(_c(best / 4.0, 0.0, 1.5))
    def fin(v, d=1.0):
        return v if math.isfinite(v) else d
    out += [
        _c(fin(p.attack_power) - 1.0, -1.0, 2.0),
        _c(fin(p.defense_power) - 1.0, -1.0, 2.0),
        _c(fin(p.speed_power) - 1.0, -1.0, 2.0),
        float(p.time_stop > 0),
        _c(p.time_stop / 120.0, 0.0, 1.0),
        _c(fin(p.combo_rate), 0.0, 2.0),
        _c(p.combo_limit / 100.0, 0.0, 2.0),
        _c(p.sor_timer / 600.0, 0.0, 1.5),
        _c(p.heal_timer / 600.0, 0.0, 1.5),
        _c(p.hitstop / 30.0, 0.0, 2.0),
        _c(p.frame / 60.0, 0.0, 2.0),
    ]
    return out


def ext_block(frame, side, ext, opp_known):
    """41 dims: missing flag, my 20, the opponent's 20 (masked by opp_known)."""
    if ext is None:
        return [1.0] + [0.0] * (2 * EXT_PLAYER_DIM)
    me = ext_player_features(ext.players[side], frame.players[side].character)
    op = ext_player_features(ext.players[1 - side], frame.players[1 - side].character)
    return [0.0] + me + [v * opp_known for v in op]


def obj_hash(kind, character, value):
    mul = 1009 if kind == 0 else 2003
    return 1 + (int(character) * mul + int(value)) % (OBJ_HASH - 1)


def ext_object_features(eo, owner_char):
    """6 dims of an ExtObject matched to a frame object (zeros: not matched / no extension packet)."""
    if eo is None:
        return [0.0] * 6
    return [
        float(obj_hash(0, owner_char, eo.action)),
        float(obj_hash(1, owner_char, eo.image & 0xFFFF)),
        1.0,
        _c(eo.frame / 60.0, 0.0, 2.0),
        _c(eo.n_attack / 5.0, 0.0, 1.0),
        _c(eo.n_hurt / 5.0, 0.0, 1.0),
    ]


# Object activation: does this kind of object become dangerous later, and when? The table
# (object_activation_v2.json, package data; built from the human extension corpus) is keyed by the owner's
# character and the object's CURRENT action; a "segment" is one object staying in one action. Per key: p_hit
# (share of segments that get an attack box), countdown_ok (share of activations whose ExtObject.frame rose by 0
# or 1 per frame before the first attack box), frame_at_hit_p10/p50/p90 (ExtObject.frame on that first frame).
ACTIVATION_TABLE_FILE = "object_activation_v2.json"
ACTIVATION_MIN_SEGMENTS = 30          # keys with fewer segments are not shipped (they count as unknown)
ACTIVATION_DORMANT_P = 0.5            # dormant: p_hit at least this ...
ACTIVATION_COUNTDOWN_OK = 0.9         # eta: only for kinds whose frame counter counts up this reliably
ACTIVATION_ETA_FRAMES = 60.0          # eta unit (1 = one second) ...
ACTIVATION_ETA_MAX = 2.0              # ... and clamp


class ActivationTable(NamedTuple):
    keys: np.ndarray        # int64, sorted: owner_char * 65536 + action
    p_hit: np.ndarray       # float64
    p50: np.ndarray         # float64, 0 where the key never hit
    p90: np.ndarray         # float64, -inf where the key never hit (no object of it is ever dormant)
    countdown: np.ndarray   # bool: has p50 and countdown_ok >= ACTIVATION_COUNTDOWN_OK
    global_p_hit: float     # p_hit of an unknown key: hit segments / segments over the whole (unfiltered) table


def _act_key(owner_char, action):
    return np.asarray(owner_char, dtype=np.int64) * 65536 + np.asarray(action, dtype=np.int64)


def load_activation_table(path=None) -> ActivationTable:
    import json
    from pathlib import Path
    p = Path(path) if path is not None else Path(__file__).with_name(ACTIVATION_TABLE_FILE)
    with open(p, encoding="utf-8") as fh:
        raw = json.load(fh)
    tab = raw["table"]
    rows = []
    for k, e in tab.items():
        ch, ac = (int(x) for x in k.split("|"))
        rows.append((int(_act_key(ch, ac)), e))
    rows.sort(key=lambda r: r[0])
    gp = raw.get("global_p_hit")
    if gp is None:
        n = sum(int(e["segments"]) for e in tab.values())
        gp = sum(int(e["hit_segments"]) for e in tab.values()) / max(n, 1)
    keys = np.asarray([r[0] for r in rows], dtype=np.int64)
    p_hit = np.asarray([float(r[1]["p_hit"]) for r in rows], dtype=np.float64)
    p50 = np.asarray([float(r[1].get("frame_at_hit_p50") or 0.0) for r in rows], dtype=np.float64)
    p90 = np.asarray([float(r[1]["frame_at_hit_p90"]) if r[1].get("frame_at_hit_p90") is not None else -np.inf
                      for r in rows], dtype=np.float64)
    cd = np.asarray([r[1].get("frame_at_hit_p50") is not None
                     and float(r[1].get("countdown_ok") or 0.0) >= ACTIVATION_COUNTDOWN_OK for r in rows],
                    dtype=np.bool_)
    return ActivationTable(keys, p_hit, p50, p90, cd, float(gp))


_ACTIVATION_TABLE = None


def activation_table() -> ActivationTable:
    """The shipped table, loaded once per process."""
    global _ACTIVATION_TABLE
    if _ACTIVATION_TABLE is None:
        _ACTIVATION_TABLE = load_activation_table()
    return _ACTIVATION_TABLE


def object_activation(matched, owner_char, action, frame, n_attack, table=None):
    """float32 [E, 3] activation dims of E objects (the one implementation for the live and the cache path):
      p_hit    the key's p_hit; an unknown key -> the table's global hit share; no matched ExtObject -> 0
      dormant  1 if the object has no attack box now, its key has p_hit >= 0.5, and its frame < frame_at_hit_p90
      eta      if dormant and its key counts down (has frame_at_hit_p50, countdown_ok >= 0.9):
               clamp((frame_at_hit_p50 - frame) / 60, 0, 2); else 0
    Inputs are per-object arrays (or lists): matched (bool), owner character, ExtObject.action / frame /
    n_attack (anything for unmatched objects)."""
    t = activation_table() if table is None else table
    m = np.asarray(matched, dtype=np.bool_).reshape(-1)
    E = m.shape[0]
    if E == 0:
        return np.zeros((0, OBJ_ACT_DIM), dtype=np.float32)
    key = _act_key(owner_char, action).reshape(-1)
    fr = np.asarray(frame, dtype=np.int64).reshape(-1).astype(np.float64)
    na = np.asarray(n_attack, dtype=np.int64).reshape(-1)
    if len(t.keys):
        idx = np.minimum(np.searchsorted(t.keys, key), len(t.keys) - 1)
        known = m & (t.keys[idx] == key)
    else:
        idx = np.zeros(E, dtype=np.int64)
        known = np.zeros(E, dtype=np.bool_)
        t = t._replace(p_hit=np.zeros(1), p50=np.zeros(1), p90=np.full(1, -np.inf), countdown=np.zeros(1, np.bool_))
    p_key = t.p_hit[idx]
    p = np.where(known, p_key, np.where(m, t.global_p_hit, 0.0))
    dormant = known & (na == 0) & (p_key >= ACTIVATION_DORMANT_P) & (fr < t.p90[idx])
    eta = np.where(dormant & t.countdown[idx],
                   np.clip((t.p50[idx] - fr) / ACTIVATION_ETA_FRAMES, 0.0, ACTIVATION_ETA_MAX), 0.0)
    return np.stack((np.clip(p, 0.0, 1.0), dormant.astype(np.float64), eta), 1).astype(np.float32)


# Raw per-object values every ext-derived token dim is computed from (`object_token_ext`); the cache sidecar
# stores exactly these (uint32), so the live and the cache path run the same vectorized code on the same ints.
OBJ_RAW_COLS = ("matched", "owner_char", "action", "image", "frame", "n_attack", "n_hurt", "fflags", "aflags")
NO_OBJ_RAW = (0,) * len(OBJ_RAW_COLS)
OBJ_TOKEN_EXT_DIM = OBJ_DIM_V12 - 18      # 16: token dims [18, 34)


def object_raw_rows(objects, matched, chars, skip=None):
    """OBJ_RAW_COLS rows of `objects` (protocol.Object) with their matched ExtObjects (None: no match);
    objects for which `skip(o)` is true are left out."""
    return [(1, chars[o.owner], eo.action, eo.image & 0xFFFF, eo.frame, eo.n_attack, eo.n_hurt, eo.frame_flags,
             eo.attack_flags) if eo is not None else NO_OBJ_RAW
            for o, eo in zip(objects, matched) if skip is None or not skip(o)]


def match_ext_raw(objects, ext, chars):
    """`object_raw_rows(objects, match_ext_objects(objects, ext), chars, M.is_sentinel_object)` in one pass (the
    live hot path; same matching rule, then sentinel objects are left out). `ext` must not be None."""
    queues = [[o for o in ext.objects[s] if o.active] for s in (0, 1)]
    ptr = [0, 0]
    out = []
    append = out.append
    for o in objects:
        s = int(o.owner)
        eo = None
        if s == 0 or s == 1:
            q = queues[s]
            p = ptr[s]
            for j in range(p, min(len(q), p + 8)):
                c = q[j]
                if c.x == o.x and c.y == o.y:
                    eo = c
                    ptr[s] = j + 1
                    break
        if o.w == 0 and o.h == 0 and (abs(o.x) > 3000.0 or abs(o.y) > 3000.0):     # M.is_sentinel_object
            continue
        append(NO_OBJ_RAW if eo is None else (1, chars[s], eo.action, eo.image & 0xFFFF, eo.frame, eo.n_attack,
                                               eo.n_hurt, eo.frame_flags, eo.attack_flags))
    return out


def object_token_ext(raw, table=None, ctx=None):
    """float32 [E, 16]: token dims [18, 34) of E objects from their OBJ_RAW_COLS rows, vectorized:
      [18, 24) `ext_object_features` (hashed action / image ids, ext flag, frame, attack / hurt box counts)
      [24, 27) `object_activation` (p_hit, dormant, eta)
      [27, 31) game_knowledge.GameKnowledge.objects (resolved, until_attack, attack_ahead, waiting)
      [31, 34) object_triggers.TriggerRules.evaluate_ctx (armed, trigger_eta, trigger_kind); needs `ctx`
    Unmatched rows are zero (no extension packet / no matching extension object). `ctx` = (F, Fxy, io, iop, oxy):
    the fighter context rows (object_triggers.fighter_ctx_live / fighter_ctx_arrays), per object the row of its
    owner and of the owner's opponent, and its position; or a function (rows, need_pos) -> that tuple, called
    only when a rule needs it (the live path); None: the trigger dims stay zero."""
    from .game_knowledge import OBJ_KN_DIM, knowledge
    nc = len(OBJ_RAW_COLS)
    if isinstance(raw, list):
        r = np.fromiter(chain.from_iterable(raw), dtype=np.int64, count=nc * len(raw)).reshape(-1, nc)
    else:
        r = np.asarray(raw, dtype=np.int64).reshape(-1, nc)
    E = r.shape[0]
    out = np.zeros((E, OBJ_TOKEN_EXT_DIM), dtype=np.float32)
    m = r[:, 0] != 0
    if not m.any():                       # no extension packet (or nothing matched): all zero
        return out
    ch, act, img, fr, na, nh = r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5], r[:, 6]
    ext6 = np.stack((
        1 + (ch * 1009 + act) % (OBJ_HASH - 1),
        1 + (ch * 2003 + img) % (OBJ_HASH - 1),
        np.ones(E),
        np.clip(fr / 60.0, 0.0, 2.0),
        np.clip(na / 5.0, 0.0, 1.0),
        np.clip(nh / 5.0, 0.0, 1.0),
    ), 1)
    out[:, :OBJ_EXT_DIM] = np.where(m[:, None], ext6, 0.0)
    a0 = OBJ_EXT_DIM
    out[:, a0:a0 + OBJ_ACT_DIM] = object_activation(m, ch, act, fr, na, table)
    k0 = a0 + OBJ_ACT_DIM
    out[:, k0:k0 + OBJ_KN_DIM] = knowledge().objects(m, ch, act, img, fr, r[:, 7], r[:, 8])
    if ctx is not None:
        from .object_triggers import trigger_rules
        out[:, k0 + OBJ_KN_DIM:] = trigger_rules().evaluate_ctx(r, ctx)
    return out


def live_object_tokens(frame, ext, triggers=True):
    """float32 [E, 16]: token dims [18, 34) of the frame's (non-sentinel) objects with the extension packet `ext`
    (not None): match, raw rows, then `object_token_ext` with the trigger context of this frame (triggers=False:
    without it, the trigger dims stay zero; for measuring their cost)."""
    chars = (frame.players[0].character, frame.players[1].character)
    raw = match_ext_raw(frame.objects, ext, chars)
    if not triggers or not raw:
        return object_token_ext(raw)

    def ctx(r, need_pos):
        # called only when a rule needs the fighters: the owner side of each object from its owner's character
        # (the frame's object list when both play the same character, or when positions are needed)
        from .object_triggers import fighter_ctx_live
        F, Fxy = fighter_ctx_live(frame, ext)
        if need_pos or chars[0] == chars[1]:
            pos = [(1 if o.owner == 1 else 0, o.x, o.y) for o in frame.objects
                   if not (o.w == 0 and o.h == 0 and (abs(o.x) > 3000.0 or abs(o.y) > 3000.0))]
            pa = np.fromiter(chain.from_iterable(pos), dtype=np.float64, count=3 * len(pos)).reshape(-1, 3)
            io = pa[:, 0].astype(np.int64)
            return F, Fxy, io, 1 - io, pa[:, 1:]
        io = (r[:, 1] == chars[1]).astype(np.int64)
        return F, Fxy, io, 1 - io, None

    return object_token_ext(raw, ctx=ctx)


def match_ext_objects(objects, ext):
    """ExtObject (or None) for each of `objects` (protocol.Object, any order of owners): the bridge writes each
    player's active objects in list order to the frame, so per owner the k-th frame object is the k-th active
    extension object; position equality is checked, and an object that does not match (a delayed view's old
    object, a capped list) gets None."""
    if ext is None:
        return [None] * len(objects)
    queues = [[o for o in ext.objects[s] if o.active] for s in (0, 1)]
    ptr = [0, 0]
    out = []
    for o in objects:
        s = int(o.owner)
        if s not in (0, 1):
            out.append(None)
            continue
        q = queues[s]
        hit = None
        for j in range(ptr[s], min(len(q), ptr[s] + 8)):
            if q[j].x == o.x and q[j].y == o.y:
                hit = j
                break
        if hit is None:
            out.append(None)
        else:
            out.append(q[hit])
            ptr[s] = hit + 1
    return out


def pending_block(pending, face, input_delay):
    """15 dims per pending slot: ego direction one-hot (9) and button bits (6) of the world keys queued for
    execution, oldest first; missing slots are zero."""
    out = []
    ego = 1 if face >= 0 else -1
    keys = list(pending or ())[:input_delay]
    for k in range(input_delay):
        if k < len(keys):
            kx, ky, b = keys[k]
            d = M._EGO_DIR_MAP.get((int(kx) * ego, int(ky)), 0)
            out.extend(float(j == d) for j in range(9))
            out.extend(float((int(b) >> j) & 1) for j in range(6))
        else:
            out.extend([0.0] * PENDING_SLOT_DIM)
    return out


def knowledge_block(frame, side, ext):
    """float32 [KN_NUMERIC_DIM = 120], the numeric block tail of the game knowledge (game_knowledge.py):
    A (action descriptors, 32 each) of me and of the opponent (zero when not visible), then B (sequence position,
    28 each) of me (position from the frame's `sub`) and of the opponent (position from the extension packet's
    motion frame counter when there is one, else the start of its pose: the fair view hides the opponent's
    `sub`; zero when not visible)."""
    from .game_knowledge import N_ACTIONS, NA, knowledge
    kn = knowledge()
    me, opp = frame.players[side], frame.players[1 - side]
    am = kn.action_matrix
    a_me = am[min(max(me.character, 0), 19) * N_ACTIONS + min(max(me.action, 0), N_ACTIONS - 1)]
    a_op = am[min(max(opp.character, 0), 19) * N_ACTIONS + min(max(opp.action, 0), N_ACTIONS - 1)] \
        if opp.face != 0 else np.zeros(NA, dtype=np.float32)
    ef = ext.players[1 - side].frame if ext is not None else 0
    b = kn.fighter_rows((
        (True, me.character, me.action, me.sequence, me.pose, me.sub, True, 0, False),
        (opp.face != 0, opp.character, opp.action, opp.sequence, opp.pose, 0, False, ef, ext is not None),
    )).reshape(-1)
    return np.concatenate((a_me, a_op, b))


def features_v12(frame, side, dev, tracker=None, ext=None, pending=None, input_delay=0):
    """Live v12 features (see the module docstring). `ext`: the protocol.Ext of the same frame, or None.
    `pending`: the world keys sent but not yet executed (only with input_delay > 0). The numeric block ends with
    the KN_NUMERIC_DIM game-knowledge dims (after the pending inputs); encoders without knowledge ignore them."""
    numeric, a, c, w, objects = M._features_v8(frame, side, dev, tracker=tracker, v9=True, v10=True, v11=False)
    me, opp = frame.players[side], frame.players[1 - side]
    opp_known = 1.0 if opp.face != 0 else 0.0
    if tracker is None:
        h12 = NO_HABIT12
    elif isinstance(tracker, M.FrameTrackerSnapshot):
        h12 = tracker.habit12
    else:
        h12 = tracker.habit12
    extra = habit12_features(h12) + ext_block(frame, side, ext, opp_known)
    if input_delay:
        extra += pending_block(pending, me.face, input_delay)
    kb = torch.from_numpy(knowledge_block(frame, side, ext)).to(numeric.device).unsqueeze(0)
    numeric = torch.cat((numeric, torch.tensor(extra, dtype=torch.float32, device=numeric.device).unsqueeze(0), kb), 1)
    # Match on the full list (as the cache sidecar does), then keep what _features_v8 kept.
    if ext is None:
        otok = torch.zeros((1, objects.shape[1], OBJ_TOKEN_EXT_DIM), dtype=torch.float32, device=objects.device)
    else:
        otok = torch.from_numpy(live_object_tokens(frame, ext)).to(objects.device).unsqueeze(0)
    objects = torch.cat((objects, otok), 2)
    a = torch.tensor(
        [[me.action, opp.action if opp_known > 0.0 else 0, me.character, opp.character if opp_known > 0.0 else 0]],
        dtype=torch.long, device=a.device,
    )
    return numeric, a, c, w, objects


# ------------------------------------------------------------------------------------------------
# Hold lock (decide every frame in combos and at close range)
# ------------------------------------------------------------------------------------------------

def hold_lock_on(view, side, close_px):
    """True when a v12 model decides every frame: the opponent (as the view shows it) is in hitstun or guard
    crush, or the fighters are closer than `close_px` (Euclidean, pixels). None disables the distance rule."""
    o = view.players[1 - side]
    if o.face == 0:
        return False
    if M.is_hitstun_v9(o.action) or M.is_crushed(o.action):
        return True
    if close_px is None:
        return False
    me = view.players[side]
    return math.hypot(o.x - me.x, o.y - me.y) < float(close_px)


# ------------------------------------------------------------------------------------------------
# Network
# ------------------------------------------------------------------------------------------------

class ARHeads(NamedTuple):
    """What `actor_heads` returns for v12: the fused head input and the (raw) intent logits. Direction,
    buttons and hold depend on what is sampled before them: see `SokuActorCritic.ar_heads` / policy.act."""
    x: torch.Tensor
    i: torch.Tensor


def _attn_ragged(attn, q_in, null_vec, tok, bidx, B):
    """Single-query multi-head attention of each row's query over [null, that row's tokens] (ragged).
    Returns the per-head mix [B, H, Dh] before out_proj (the arithmetic of model.Encoder.forward_ragged)."""
    D = q_in.shape[-1]
    H = attn.num_heads
    Dh = D // H
    scale = Dh ** -0.5
    Wq, Wk, Wv = attn.in_proj_weight.chunk(3, dim=0)
    bq, bk, bv = attn.in_proj_bias.chunk(3, dim=0)
    Q = F.linear(q_in, Wq, bq).view(B, H, Dh)
    K_null = F.linear(null_vec, Wk, bk).view(1, H, Dh)
    V_null = F.linear(null_vec, Wv, bv).view(1, H, Dh)
    E = tok.shape[0]
    s_null = (Q * K_null).sum(-1) * scale
    if E == 0:
        return (s_null - s_null).unsqueeze(-1) + V_null.expand(B, H, Dh)
    K = F.linear(tok, Wk, bk).view(E, H, Dh)
    V = F.linear(tok, Wv, bv).view(E, H, Dh)
    s_obj = (Q[bidx] * K).sum(-1) * scale
    m = s_null.detach().clone()
    m.scatter_reduce_(0, bidx.unsqueeze(1).expand(E, H), s_obj.detach(), reduce="amax", include_self=True)
    w_null = (s_null - m).exp()
    w_obj = (s_obj - m[bidx]).exp()
    denom = w_null.clone()
    denom.index_add_(0, bidx, w_obj)
    out = w_null.unsqueeze(-1) * V_null
    out = out.index_add(0, bidx, w_obj.unsqueeze(-1) * V)
    return out / denom.unsqueeze(-1)


def _attn_single(attn, q_in, kv):
    """bs=1 twin of `_attn_ragged`: q_in [1, D], kv [1 + M, D] (null first). Returns [1, H, Dh]."""
    D = q_in.shape[-1]
    H = attn.num_heads
    Dh = D // H
    Wq, Wk, Wv = attn.in_proj_weight.chunk(3, dim=0)
    bq, bk, bv = attn.in_proj_bias.chunk(3, dim=0)
    Q = F.linear(q_in, Wq, bq).view(H, 1, Dh)
    K = F.linear(kv, Wk, bk).view(-1, H, Dh).transpose(0, 1)
    V = F.linear(kv, Wv, bv).view(-1, H, Dh).transpose(0, 1)
    w = (torch.bmm(Q, K.transpose(1, 2)) * Dh ** -0.5).softmax(-1)
    return torch.bmm(w, V).transpose(0, 1)


class EncoderV12(nn.Module):
    def __init__(self, d, d_ext=D_EXT_DEFAULT, n_numeric=NUM_NUMERIC_V12, obj_dim=OBJ_DIM_V12, knowledge=None):
        super().__init__()
        if not 0 < d_ext < d or (d - d_ext) % 4 or d_ext % 2:
            raise ValueError("v12 needs 0 < d_ext < d, d - d_ext divisible by 4, d_ext even")
        if not OBJ_DIM_V12_LEGACY <= obj_dim <= OBJ_DIM_V12:
            raise ValueError(f"v12 object tokens are {OBJ_DIM_V12_LEGACY}..{OBJ_DIM_V12} wide, not {obj_dim}")
        dc, de = d - d_ext, d_ext
        self.d, self.dc, self.de = d, dc, de
        self.feature_version = FEATURE_VERSION_V12
        self.n_numeric = int(n_numeric)
        self.act = nn.Embedding(2049, 16)
        self.card_vocab = CARD_VOCAB_SIZE
        self.card = nn.Embedding(CARD_VOCAB_SIZE, 4)
        self.weather = nn.Embedding(32, 4)
        self.char = nn.Embedding(20, 16)
        self.film = nn.Linear(16, 32)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.obj_act = nn.Embedding(OBJ_HASH, 8)
        self.obj_img = nn.Embedding(OBJ_HASH, 8)
        # game knowledge (game_knowledge.py): the fixed (not learned) KN_NUMERIC_DIM tail of the numeric block
        # (action descriptors of both fighters, their sequence positions) enters the query layers as their last
        # input columns, after the learned action / card / weather / character embeddings.
        self.knowledge = knowledge
        self.kb_dim = 0
        if knowledge:
            from .game_knowledge import KN_NUMERIC_DIM, KNOWLEDGE_VERSION
            if knowledge != KNOWLEDGE_VERSION:
                raise ValueError(f"checkpoint wants game knowledge {knowledge!r}, this code ships {KNOWLEDGE_VERSION!r}")
            self.kb_dim = KN_NUMERIC_DIM
        self.q_in_dim = self.n_numeric + 32 + 40 + 8 + 32 + self.kb_dim
        self.obj_dim = int(obj_dim)
        # token input: 18 v8 dims, 2 x 8 hash embeddings, then the dims 20..obj_dim (4 ext, 3 activation,
        # 4 knowledge, 3 reserved trigger dims)
        self.o_in_dim = 18 + 16 + (self.obj_dim - 20)
        # core: the v8 encoder at width dc
        self.query = nn.Sequential(
            nn.Linear(self.q_in_dim, dc), nn.LayerNorm(dc), nn.SiLU(),
            nn.Linear(dc, dc), nn.LayerNorm(dc), nn.SiLU(),
        )
        self.obj = nn.Sequential(nn.Linear(self.o_in_dim, dc), nn.LayerNorm(dc), nn.SiLU(), nn.Linear(dc, dc))
        self.null = nn.Parameter(torch.zeros(1, 1, dc))
        self.attn = nn.MultiheadAttention(dc, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(dc)
        self.ffn = nn.Sequential(nn.Linear(dc, dc * 2), nn.SiLU(), nn.Linear(dc * 2, dc))
        self.norm2 = nn.LayerNorm(dc)
        # ext stream: own query, object tokens, cross-attention + enemy-bullet max-pool
        self.q_ext = nn.Sequential(nn.Linear(self.q_in_dim, de), nn.LayerNorm(de), nn.SiLU())
        self.tok_ext = nn.Sequential(nn.Linear(self.o_in_dim, de), nn.LayerNorm(de), nn.SiLU())
        if self.obj_dim > OBJ_TRIG_START:
            # the trigger dims enter at zero (as in upgraded checkpoints): a new net is the same function with
            # and without them until training moves these weights
            with torch.no_grad():
                c0 = 18 + 16 + OBJ_TRIG_START - 20
                self.obj[0].weight[:, c0:].zero_()
                self.tok_ext[0].weight[:, c0:].zero_()
        self.null_ext = nn.Parameter(torch.zeros(1, de))
        self.xattn = nn.MultiheadAttention(de, 2, batch_first=True)
        self.ext_out = nn.Sequential(nn.Linear(3 * de, de), nn.LayerNorm(de), nn.SiLU())

    def _query_input(self, numeric, a, c, w):
        ae = self.act(a[:, :2].clamp(0, 2048))                       # [B, 2, 16]
        ce = self.char(a[:, 2:4].clamp(0, 19))                       # [B, 2, 16]
        known = numeric[:, :1].unsqueeze(-1)                         # opp_known
        ce = torch.cat((ce[:, :1], ce[:, 1:] * known), 1)
        gamma, beta = self.film(ce).chunk(2, -1)
        ae = ae * (1 + gamma) + beta
        parts = [
            numeric[:, :self.n_numeric],
            ae.flatten(1),
            self.card(c.clamp(0, self.card_vocab - 1)).flatten(1),
            self.weather(w.clamp(0, 31)).flatten(1),
            ce.flatten(1),
        ]
        if self.kb_dim:
            kb = numeric[:, self.n_numeric:self.n_numeric + self.kb_dim]
            if kb.shape[1] < self.kb_dim:
                kb = torch.cat((kb, kb.new_zeros((kb.shape[0], self.kb_dim - kb.shape[1]))), 1)
            parts.append(kb)
        return torch.cat(parts, 1)

    def _obj_input(self, o):
        """The token input of objects `o` [..., >= 24]: an encoder reads the first `obj_dim` dims (features carry
        34; a 24-wide checkpoint ignores the activation / knowledge / trigger dims; narrower input reads as zeros)."""
        ida = o[..., 18].round().long().clamp(0, OBJ_HASH - 1)
        idi = o[..., 19].round().long().clamp(0, OBJ_HASH - 1)
        rest = o[..., 20:self.obj_dim]
        if rest.shape[-1] < self.obj_dim - 20:
            rest = torch.cat((rest, rest.new_zeros(rest.shape[:-1] + (self.obj_dim - 20 - rest.shape[-1],))), -1)
        return torch.cat((o[..., :18], self.obj_act(ida), self.obj_img(idi), rest), -1)

    def _finish_core(self, qc, att_heads):
        att = self.attn.out_proj(att_heads.reshape(qc.shape[0], self.dc))
        x = self.norm1(qc + att)
        return self.norm2(x + self.ffn(x))

    def forward_ragged(self, numeric, a, c, w, obj_flat, obj_batch_idx):
        B = numeric.shape[0]
        qin = self._query_input(numeric, a, c, w)
        qc = self.query(qin)
        oin = self._obj_input(obj_flat)
        if obj_flat.shape[0]:
            core_tok = self.obj(oin)
        else:
            core_tok = qc.new_zeros((0, self.dc))
        core_heads = _attn_ragged(self.attn, qc, self.null.squeeze(0), core_tok, obj_batch_idx, B)
        if obj_flat.shape[0] == 0 and torch.is_grad_enabled():
            core_heads = core_heads + self.obj(oin).sum() * 0.0
        core = self._finish_core(qc, core_heads)
        qe = self.q_ext(qin)
        te = self.tok_ext(oin)
        xa = self.xattn.out_proj(_attn_ragged(self.xattn, qe, self.null_ext, te, obj_batch_idx, B).reshape(B, self.de))
        enemy = (obj_flat[:, 8] < 0.5) & (obj_flat[:, 9] > 0.5)
        mp = qe.new_zeros((B, self.de))
        if bool(enemy.any()):
            idx = obj_batch_idx[enemy].unsqueeze(1).expand(-1, self.de)
            mp = mp.scatter_reduce(0, idx, te[enemy], reduce="amax", include_self=False)
        ext = self.ext_out(torch.cat((qe, xa, mp), 1))
        return torch.cat((core, ext), 1)

    def _forward_single(self, numeric, a, c, w, o):
        qin = self._query_input(numeric, a, c, w)
        qc = self.query(qin)
        oin = self._obj_input(o[0])
        core_kv = torch.cat((self.null.squeeze(0), self.obj(oin)), 0) if o.shape[1] else self.null.squeeze(0)
        core = self._finish_core(qc, _attn_single(self.attn, qc, core_kv))
        qe = self.q_ext(qin)
        te = self.tok_ext(oin)
        xa = self.xattn.out_proj(_attn_single(self.xattn, qe, torch.cat((self.null_ext, te), 0)).reshape(1, self.de))
        enemy = (o[0, :, 8] < 0.5) & (o[0, :, 9] > 0.5)
        mp = te[enemy].max(0, keepdim=True).values if bool(enemy.any()) else qe.new_zeros((1, self.de))
        ext = self.ext_out(torch.cat((qe, xa, mp), 1))
        return torch.cat((core, ext), 1)

    def forward(self, s):
        numeric, a, c, w, o, *mask = s
        B = numeric.shape[0]
        if B == 1 and (not mask or mask[0] is None):
            return self._forward_single(numeric, a, c, w, o)
        if mask and mask[0] is not None and o.shape[1]:
            valid = ~mask[0][:, 1:]
        else:
            valid = torch.ones(o.shape[:2], dtype=torch.bool, device=o.device)
        nz = valid.nonzero(as_tuple=False)
        return self.forward_ragged(numeric, a, c, w, o[nz[:, 0], nz[:, 1]], nz[:, 0])


def init_v12(net, d, opp_pred, cfg):
    """Build the v12 modules on `net` (called from SokuActorCritic.__init__)."""
    cfg = dict(cfg or {})
    net.d_ext = int(cfg.get("d_ext", D_EXT_DEFAULT))
    net.input_delay = int(cfg.get("input_delay", 0))
    net.obj_dim = int(cfg.get("obj_dim", OBJ_DIM_V12_LEGACY))   # no key: a checkpoint from before the activation dims
    net.knowledge = cfg.get("knowledge") or None                 # game_knowledge.KNOWLEDGE_VERSION or None (older)
    net.v12_cfg = cfg
    n_num = num_numeric_v12(net.input_delay)
    net.has_hold = True
    net.uses_prev_action = False
    net.has_enc_skip = True
    net.actor = EncoderV12(d, net.d_ext, n_num, net.obj_dim, net.knowledge)
    net.critic = EncoderV12(d, net.d_ext, n_num, net.obj_dim, net.knowledge)
    net.style = nn.Embedding(16, 8)
    net.gru = nn.GRUCell(d + 10, d)
    f2 = 2 * d
    net.fuse_lin = nn.Linear(f2, f2)
    net.fuse_norm = nn.LayerNorm(f2)
    net.intent = nn.Linear(f2, NUM_INTENTS_V12)
    net.direction = nn.Linear(f2 + NUM_INTENTS_V12, 9)
    net.buttons = nn.Linear(f2 + NUM_INTENTS_V12 + 9, 6)
    net.hold = nn.Sequential(nn.Linear(f2 + 15, max(16, d // 2)), nn.SiLU(), nn.Linear(max(16, d // 2), 4))
    net.value = nn.Sequential(nn.Linear(d * 2, d), nn.SiLU(), nn.Linear(d, 1))
    net.opp_pred = None
    if opp_pred:
        net.add_opp_pred(opp_pred)


def fuse(net, x):
    return x + F.silu(net.fuse_norm(net.fuse_lin(x)))


def ar_heads(net, feat, intent, ego_dir, buttons):
    """Teacher-forced v12 logits (direction | intent, buttons | intent + direction, intent, hold | direction +
    buttons) at the given action prefix. `feat` is the fused head input (policy_features)."""
    lead = feat.shape[:-1]
    it = torch.as_tensor(intent, device=feat.device, dtype=torch.long)
    dt = torch.as_tensor(ego_dir, device=feat.device, dtype=torch.long)
    if it.dim() == 0:
        it = it.expand(lead)
    if dt.dim() == 0:
        dt = dt.expand(lead)
    d, b, i = ar_dbi(net, feat, it, dt)
    h = net.hold_logits(feat, dt, buttons)
    return d, b, i, h


def ar_dbi(net, feat, intent, ego_dir):
    """(direction | intent, buttons | intent + direction, intent) logits; `intent` / `ego_dir` long tensors."""
    io = F.one_hot(intent.clamp(0, NUM_INTENTS_V12 - 1), NUM_INTENTS_V12).to(feat.dtype)
    do = F.one_hot(ego_dir.clamp(0, 8), 9).to(feat.dtype)
    i = net.intent(feat)
    d = net.direction(torch.cat((feat, io), -1))
    b = net.buttons(torch.cat((feat, io, do), -1))
    return d, b, i


# ------------------------------------------------------------------------------------------------
# Upgrade v10 / v11 -> v12 (function preserving)
# ------------------------------------------------------------------------------------------------

def _copy_encoder(dst, src_sd, prefix, n_old_num):
    """Old v8-family encoder (`prefix` + names) into the core of an EncoderV12; new input columns are zero."""
    sd = {k[len(prefix):]: v for k, v in src_sd.items() if k.startswith(prefix)}
    with torch.no_grad():
        for name in ("act.weight", "card.weight", "weather.weight", "null", "attn.in_proj_weight", "attn.in_proj_bias",
                     "attn.out_proj.weight", "attn.out_proj.bias", "norm1.weight", "norm1.bias", "ffn.0.weight",
                     "ffn.0.bias", "ffn.2.weight", "ffn.2.bias", "norm2.weight", "norm2.bias",
                     "query.1.weight", "query.1.bias", "query.3.weight", "query.3.bias", "query.4.weight",
                     "query.4.bias", "query.0.bias", "obj.0.bias", "obj.1.weight", "obj.1.bias", "obj.3.weight",
                     "obj.3.bias"):
            dst.get_parameter(name).copy_(sd[name])
        w_old = sd["query.0.weight"]                       # [dc, n_old + 80]
        if w_old.shape[1] != n_old_num + 80:
            raise ValueError(f"{prefix}query.0.weight has {w_old.shape[1]} inputs, expected {n_old_num + 80}")
        w = dst.query[0].weight
        w.zero_()
        keep = min(n_old_num, NUM_BASE_V12)               # v11's habit columns have no v12 counterpart
        w[:, :keep] = w_old[:, :keep]
        n = dst.n_numeric
        w[:, n:n + 80] = w_old[:, n_old_num:n_old_num + 80]
        wo = dst.obj[0].weight
        wo.zero_()
        wo[:, :18] = sd["obj.0.weight"]


def upgrade_to_v12(ck, d=192, *, d_ext=None, input_delay=0, hold_lock_px=HOLD_LOCK_PX_DEFAULT, ext=True,
                   intent_421_bias=INTENT_421_BIAS, seed=12):
    """v8..v11 checkpoint (imitation or PPO, with or without opp_pred) -> v12 checkpoint with the same policy.

    The new parts are randomly initialised (seeded) where that cannot change an output and zero where a new
    input or unit enters an old one, so the gradients of the zero weights are not zero and the new inputs are
    learned in fine-tuning. Exactly preserved: everything; v11 sources lose their 13 whole-match habit inputs
    (v12 replaces that block), and intent 421 starts at `intent_421_bias`. Changed on purpose and recorded in
    the config: observation delay 0 and the hold lock (behaviour in the game differs until fine-tuned)."""
    cfg_src = dict(ck["config"])
    fv = cfg_src.get("feature_version")
    if fv not in M.V8_FAMILY:
        raise ValueError(f"upgrade_to_v12 needs a v8..v11 checkpoint, got feature_version {fv!r}")
    if fv < 10:
        ck = {**ck, **M.upgrade_v8_family(ck, 10)}
        fv = 10
    dc = int(cfg_src["d"])
    d = int(d)
    d_ext = d - dc if d_ext is None else int(d_ext)
    if d_ext != d - dc or d_ext <= 0:
        raise ValueError(f"v12 width d={d} must be the source width {dc} plus d_ext > 0")
    n_old = M.NUM_NUMERIC_BY_VERSION[fv]
    src = ck["model_state_dict"]
    opp_classes = M.checkpoint_opp_pred(ck)
    v12cfg = dict(d_ext=d_ext, input_delay=int(input_delay), hold_lock_px=hold_lock_px, ext=bool(ext),
                  **new_v12_inputs())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = M.SokuActorCritic(d, FEATURE_VERSION_V12, opp_classes, v12=v12cfg)
    for enc in ("actor", "critic"):
        _copy_encoder(getattr(net, enc), src, f"{enc}.", n_old)
    # Column map of the old head input cat(h[dc], enc[dc]) into the new cat(h[d], enc[d]).
    cols = list(range(dc)) + list(range(d, d + dc))

    def put(dst_w, src_w, rows=None, col_map=cols, zero=True):
        rows = list(range(src_w.shape[0])) if rows is None else rows
        if zero:
            dst_w[rows] = 0.0
        dst_w[torch.tensor(rows)[:, None], torch.tensor(col_map)[None, :]] = src_w

    with torch.no_grad():
        net.style.weight.copy_(src["style.weight"])
        # GRU: gates r, z, n; old unit i of gate g -> row g*d + i; inputs [enc_core, enc_ext, 10 extras].
        wih, whh = net.gru.weight_ih, net.gru.weight_hh
        bih, bhh = net.gru.bias_ih, net.gru.bias_hh
        in_map = list(range(dc)) + list(range(d, d + 10))
        for g in range(3):
            rows = list(range(g * d, g * d + dc))
            src_rows = slice(g * dc, (g + 1) * dc)
            put(wih, src["gru.weight_ih"][src_rows], rows, in_map)
            put(whh, src["gru.weight_hh"][src_rows], rows, list(range(dc)))
            bih[g * d:g * d + dc] = src["gru.bias_ih"][src_rows]
            bhh[g * d:g * d + dc] = src["gru.bias_hh"][src_rows]
        # Fusion block = identity: LayerNorm gain and bias 0 -> SiLU(0) = 0.
        net.fuse_norm.weight.zero_()
        net.fuse_norm.bias.zero_()
        # Heads.
        net.intent.weight.zero_()
        net.intent.bias.zero_()
        put(net.intent.weight, src["intent.weight"], list(range(8)))
        net.intent.bias[:8] = src["intent.bias"]
        net.intent.bias[INTENT_421] = float(src["intent.bias"][1:5].max()) + intent_421_bias
        net.direction.weight.zero_()
        put(net.direction.weight, src["direction.weight"])
        net.direction.bias.copy_(src["direction.bias"])
        net.buttons.weight.zero_()
        put(net.buttons.weight, src["buttons.weight"])
        net.buttons.bias.copy_(src["buttons.bias"])
        # Hold: old hidden units first; the new hidden units keep their random input weights, output 0.
        hw0 = src["hold.0.weight"]                       # [hh_old, 2dc + 15]
        hh_old = hw0.shape[0]
        hold_cols = cols + list(range(2 * d, 2 * d + 15))
        put(net.hold[0].weight, hw0, list(range(hh_old)), hold_cols)
        net.hold[0].bias[:hh_old] = src["hold.0.bias"]
        net.hold[2].weight.zero_()
        net.hold[2].weight[:, :hh_old] = src["hold.2.weight"]
        net.hold[2].bias.copy_(src["hold.2.bias"])
        # Value: input cat(h[d], critic_enc[d]); old hidden units first, new ones output 0.
        vw0 = src["value.0.weight"]                      # [dc, 2dc]
        put(net.value[0].weight, vw0, list(range(dc)), cols)
        net.value[0].bias[:dc] = src["value.0.bias"]
        net.value[2].weight.zero_()
        net.value[2].weight[:, :dc] = src["value.2.weight"]
        net.value[2].bias.copy_(src["value.2.bias"])
        if opp_classes:
            put(net.opp_pred[0].weight, src["opp_pred.0.weight"])
            net.opp_pred[0].bias.copy_(src["opp_pred.0.bias"])
            net.opp_pred[2].weight.copy_(src["opp_pred.2.weight"])
            net.opp_pred[2].bias.copy_(src["opp_pred.2.bias"])
    cfg = dict(cfg_src)
    weights = list(cfg_src.get("intent_loss_weights", [1.0] + [16.0] * 7))
    cfg.update(
        feature_version=FEATURE_VERSION_V12,
        d=d,
        v12=v12cfg,
        delay=0,
        delay_min=0,
        input_delay=int(input_delay),
        intent_loss_weights=weights[:8] + [16.0],
        upgraded_from_feature_version=cfg_src.get("feature_version"),
        upgraded_from_d=dc,
        upgraded_to_v12=True,
    )
    out = {"config": cfg, "model_state_dict": net.state_dict()}
    if "training" in ck:
        # A PPO policy stays a PPO policy for inference (temperature 1.0); train_ppo starts a fresh run from it.
        out["training"] = {"upgraded_to_v12": True}
    for key in ("stats",):
        if key in ck:
            out[key] = ck[key]
    return out


def set_v12_input_delay(ck, input_delay):
    """A v12 checkpoint whose model observes `input_delay` pending inputs: the numeric block grows or shrinks
    by 15 dims per slot at its end; new columns of the query layers (core and ext stream, actor and critic)
    are zero, so the policy is unchanged until it learns to use them."""
    cfg = dict(ck["config"])
    v12 = dict(cfg.get("v12") or {})
    old_k, new_k = int(v12.get("input_delay", 0)), int(input_delay)
    if not 0 <= new_k <= 10:
        raise ValueError("input_delay must be in 0..10")
    if old_k == new_k:
        return ck
    n_old, n_new = num_numeric_v12(old_k), num_numeric_v12(new_k)
    sd = {k: v.clone() for k, v in ck["model_state_dict"].items()}
    for enc in ("actor", "critic"):
        for layer in ("query.0.weight", "q_ext.0.weight"):
            key = f"{enc}.{layer}"
            w = sd[key]
            keep = min(n_old, n_new)
            pad = w.new_zeros((w.shape[0], max(0, n_new - n_old)))
            sd[key] = torch.cat((w[:, :keep], pad, w[:, n_old:]), 1)
    v12["input_delay"] = new_k
    cfg.update(v12=v12, input_delay=new_k, delay=0, delay_min=0)
    return {**ck, "config": cfg, "model_state_dict": sd}



# ------------------------------------------------------------------------------------------------
# Object activation + game knowledge inputs (function preserving upgrade of existing v12 checkpoints)
# ------------------------------------------------------------------------------------------------

def new_v12_inputs():
    """The config["v12"] entries of a checkpoint made now: 34-wide object tokens and the shipped game knowledge."""
    from .game_knowledge import KNOWLEDGE_VERSION
    return dict(obj_dim=OBJ_DIM_V12, knowledge=KNOWLEDGE_VERSION)


def _pad_cols(w, n):
    return torch.cat((w, w.new_zeros((w.shape[0], n))), 1) if n > 0 else w


def upgrade_v12_knowledge(ck):
    """A v12 checkpoint with older inputs (24-wide object tokens and / or no game knowledge) -> the same policy
    with the current inputs: the object-token input layers (obj.0 of the core, tok_ext.0 of the ext stream) get
    zero columns for the new token dims, the query input layers (query.0 of the core, q_ext.0 of the ext stream)
    get zero columns for the fixed action descriptors and the fighter knowledge block (actor and critic). The
    outputs are unchanged (up to float summation order); the new weights get gradients in fine-tuning."""
    from .game_knowledge import KN_NUMERIC_DIM, KNOWLEDGE_VERSION
    cfg = dict(ck["config"])
    if cfg.get("feature_version") != FEATURE_VERSION_V12:
        raise ValueError("upgrade_v12_knowledge needs a v12 checkpoint")
    v12 = dict(cfg.get("v12") or {})
    old_obj = int(v12.get("obj_dim", OBJ_DIM_V12_LEGACY))
    old_kn = v12.get("knowledge") or None
    if old_kn not in (None, KNOWLEDGE_VERSION):
        raise ValueError(f"checkpoint has game knowledge {old_kn!r}; this code ships {KNOWLEDGE_VERSION!r}")
    if old_obj == OBJ_DIM_V12 and old_kn == KNOWLEDGE_VERSION:
        return ck
    sd = {k: v.clone() for k, v in ck["model_state_dict"].items()}
    for enc in ("actor", "critic"):
        for layer in ("obj.0.weight", "tok_ext.0.weight"):
            key = f"{enc}.{layer}"
            sd[key] = _pad_cols(sd[key], OBJ_DIM_V12 - old_obj)
        if old_kn is None:
            for layer in ("query.0.weight", "q_ext.0.weight"):
                key = f"{enc}.{layer}"
                sd[key] = _pad_cols(sd[key], KN_NUMERIC_DIM)
    v12.update(new_v12_inputs())
    cfg["v12"] = v12
    cfg["upgraded_v12_inputs_from"] = dict(obj_dim=old_obj, knowledge=old_kn)
    return {**ck, "config": cfg, "model_state_dict": sd}


upgrade_v12_tokens = upgrade_v12_knowledge     # the name of the first (object activation only) version
