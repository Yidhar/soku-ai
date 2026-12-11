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
OBJ_DIM_V12 = 54                # object token width of new checkpoints (and of the features); rev 2: 34
OBJ_DIM_V12_REV2 = 34           # widest token a rev 2 encoder reads
OBJ_DIM_V12_LEGACY = 24         # checkpoints whose config has no v12.obj_dim
OBJ_EXT_DIM = 6                 # ext-derived dims of `ext_object_features`
OBJ_ACT_DIM = 3                 # activation dims of `object_activation`            -> token dims [24, 27)
OBJ_KN_START = 27               # game-knowledge dims (game_knowledge.OBJ_KN_NAMES)  -> token dims [27, 31)
OBJ_TRIG_START = 31             # per-object trigger dims (object_triggers.TRIGGER_NAMES) -> token dims [31, 34)
OBJ_GEO_START = 34              # rev 3: true attack-box geometry / velocity / threat dims -> token dims [34, 48)
OBJ_GEO_DIM = 14
OBJ_GEO_NAMES = ("boxed", "box_dx", "box_dy", "box_w", "box_h", "edge_dist", "vx_true", "closing_true",
                 "eta_true", "live_threat", "contact_live", "rotated", "limit_known", "contacts_left")
GEO_LIVE = OBJ_GEO_START + OBJ_GEO_NAMES.index("live_threat")          # 43: rev 3 threat column
OBJ_KIND_START = 48             # rev 3: trigger_kind (token 33, an ordinal float) as a one-hot -> token dims [48, 54)
OBJ_KIND_DIM = 6                # none / nothing / timer / owner / opponent / collision (object_triggers.TRIGGER_KIND)
OBJ_KIND_COL = 33               # the ordinal trigger_kind column; rev 3 encoders do not read it
BODY_DY = 60.0                  # point of the fighter the box distance / closing speed are measured from (px above y)
# Structure revision of v12 checkpoints (config["v12"]["rev"]; missing = 1). Rev 2 (2026-12-11): padding row 0
# for the action / card / object-action embeddings (action ids enter as id + 1, 0 = unknown opponent), a dense
# object-action table instead of the hashed action / image tables (token dim 19 is reserved, always 0), the enemy
# max-pool over live threats only with a learned empty value, direction without the intent columns and a
# 2-layer button MLP next to the linear button head. Older checkpoints are converted by `upgrade_v12_rev2`.
# Rev 3 (2026-12-11): object tokens 54 wide (true attack-box geometry from the extension packet: union of all
# attack boxes incl. rotated ones, the bullet's own facing for its velocity, multi-hit-aware threat flag, contacts
# left; [34, 48); trigger_kind as a one-hot [48, 54), the ordinal column 33 is no longer read),
# a numeric tail after the game knowledge (enemy threat summary + weather mechanics, NUM_TAIL_V12 dims), a
# dedicated threat attention over enemy threat tokens only (learned empty value) and the max-pool over the rev 3
# threat column. Rev 2 checkpoints still load as rev 2 (they read the first 34 token dims and no tail);
# `upgrade_v12_rev3` converts them (new inputs at zero weight).
V12_REV = 3
V12_REVS = (2, 3)
OBJ_ACT_INDEX_FILE = "obj_action_index_v1.json"


def _load_obj_action_index():
    import json
    from pathlib import Path
    pairs = json.loads((Path(__file__).with_name(OBJ_ACT_INDEX_FILE)).read_text(encoding="utf8"))["pairs"]
    keys = np.array([(int(c) << 16) | int(a) for c, a in pairs], dtype=np.int64)
    order = np.argsort(keys)
    return keys[order], (order + 1).astype(np.int64)


OBJ_ACT_KEYS, OBJ_ACT_IDS = _load_obj_action_index()
OBJ_ACT_VOCAB = len(OBJ_ACT_KEYS) + 1           # 890: row 0 = padding (no ext / unmatched / not in the .pat)


def obj_action_ids(owner_char, action):
    """Dense object-action index (1..889) of (character, action) pairs from the game's .pat files; 0 when the pair
    is not an object action of that character (or the inputs are not matched objects). numpy int64 arrays."""
    key = (np.asarray(owner_char, dtype=np.int64) << 16) | (np.asarray(action, dtype=np.int64) & 0xFFFF)
    i = np.minimum(np.searchsorted(OBJ_ACT_KEYS, key), len(OBJ_ACT_KEYS) - 1)
    return np.where(OBJ_ACT_KEYS[i] == key, OBJ_ACT_IDS[i], 0)


def obj_action_id(owner_char, action):
    return int(obj_action_ids(np.array([owner_char]), np.array([action]))[0])


def num_numeric_v12(input_delay=0):
    return NUM_NUMERIC_V12 + PENDING_SLOT_DIM * int(input_delay)


# Rev 3 numeric tail (after the KN_NUMERIC_DIM game-knowledge dims): enemy threat summary, then weather mechanics.
THREAT_SLOTS = 2
THREAT_SLOT_NAMES = ("present", "dx", "dy", "edge", "urgency", "closing", "grazeable", "low", "mid", "high")
THREAT_SECTOR_NAMES = ("front_near", "behind_near", "above", "far_front", "graze_near", "solid_near",
                       "max_urgency", "live_total")
THREAT_SUM_DIM = THREAT_SLOTS * len(THREAT_SLOT_NAMES) + len(THREAT_SECTOR_NAMES)     # 28
from .weather_table import WEATHER_DIM  # noqa: E402
NUM_TAIL_V12 = THREAT_SUM_DIM + WEATHER_DIM                                           # 55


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


def ext_object_features(eo, owner_char):
    """6 dims of an ExtObject matched to a frame object (zeros: not matched / no extension packet)."""
    if eo is None:
        return [0.0] * 6
    return [
        float(obj_action_id(owner_char, eo.action)),
        0.0,                                                    # reserved (rev 1: hashed image id)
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
# Rev 3 adds OBJ_GEO_RAW_COLS (signed ints; the sidecar keeps them in `obj_geo`): the union of all attack boxes
# (rotated ones by their four corners) in the game's box coordinates (x right, y DOWN: world y = -box y), whether
# a rotated box is part of it, the object's own facing (ExtObject.direction: its x speed is in that frame) and,
# when the extension packet carries them (protocol.EXT_OBJ_V2 packets), the object's collision state
# (ExtObject.collision_type: 0 none, 1 hit, 2 blocked, 6 grazed, 8 clash, ...) and the contacts it may still make
# (collision_limit) - both -1 for older packets.
OBJ_BASE_RAW_COLS = ("matched", "owner_char", "action", "image", "frame", "n_attack", "n_hurt", "fflags", "aflags")
OBJ_GEO_RAW_COLS = ("box_l", "box_t", "box_r", "box_b", "has_rot", "direction", "coll", "hits")
OBJ_RAW_COLS = OBJ_BASE_RAW_COLS + OBJ_GEO_RAW_COLS
NO_GEO_RAW = (0, 0, 0, 0, 0, 0, -1, -1)
NO_OBJ_RAW = (0,) * len(OBJ_BASE_RAW_COLS) + NO_GEO_RAW
OBJ_TOKEN_EXT_DIM = OBJ_GEO_START - 18      # 16: token dims [18, 34) (`object_token_ext`)
def ext_geo_raw(eo, v2=False):
    """OBJ_GEO_RAW_COLS of one matched ExtObject (`v2`: the packet carries collision_type / collision_limit)."""
    coll = int(eo.collision_type) if v2 else -1
    lim = int(eo.collision_limit) if v2 else -1
    na = min(int(eo.n_attack), 5)
    xs, ys = [], []
    k = 0
    rot = 0
    rb = eo.attack_rot_box
    for i in range(min(na, len(eo.attack))):
        left, top, right, bottom = eo.attack[i]
        if eo.attack_rot >> i & 1 and k < len(rb):
            p1x, p1y, p2x, p2y = rb[k]
            k += 1
            rot = 1
            xs += (left, left + p1x, left + p1x + p2x, left + p2x)
            ys += (top, top + p1y, top + p1y + p2y, top + p2y)
        else:
            xs += (left, right)
            ys += (top, bottom)
    if not xs:
        return (0, 0, 0, 0, 0, int(eo.direction), coll, lim)
    return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)), rot, int(eo.direction), coll, lim)


def _raw_row(char, eo, v2=False):
    return (1, char, eo.action, eo.image & 0xFFFF, eo.frame, eo.n_attack, eo.n_hurt, eo.frame_flags,
            eo.attack_flags) + ext_geo_raw(eo, v2)


def ext_v2(ext):
    """Does the extension packet carry the objects' collision state (protocol.EXT_OBJ_V2)?"""
    from .protocol import EXT_OBJ_V2
    return ext is not None and bool(ext.flags & EXT_OBJ_V2)


def object_raw_rows(objects, matched, chars, skip=None, v2=False):
    """OBJ_RAW_COLS rows of `objects` (protocol.Object) with their matched ExtObjects (None: no match);
    objects for which `skip(o)` is true are left out. `v2`: the packet is an EXT_OBJ_V2 one (`ext_v2`)."""
    return [_raw_row(chars[o.owner], eo, v2) if eo is not None else NO_OBJ_RAW
            for o, eo in zip(objects, matched) if skip is None or not skip(o)]


def match_ext_raw(objects, ext, chars):
    """`object_raw_rows(objects, match_ext_objects(objects, ext), chars, M.is_sentinel_object)` in one pass (the
    live hot path; same matching rule, then sentinel objects are left out). `ext` must not be None."""
    queues = [[o for o in ext.objects[s] if o.active] for s in (0, 1)]
    ptr = [0, 0]
    out = []
    append = out.append
    v2 = ext_v2(ext)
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
        append(NO_OBJ_RAW if eo is None else _raw_row(chars[s], eo, v2))
    return out


def object_token_ext(raw, table=None, ctx=None):
    """float32 [E, 16]: token dims [18, 34) of E objects from their OBJ_RAW_COLS rows, vectorized:
      [18, 24) `ext_object_features` (dense object-action id, reserved 0, ext flag, frame, attack / hurt box counts)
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
        obj_action_ids(ch, act),
        np.zeros(E),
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


def live_object_tokens(frame, ext, triggers=True, return_raw=False):
    """float32 [E, 16]: token dims [18, 34) of the frame's (non-sentinel) objects with the extension packet `ext`
    (not None): match, raw rows, then `object_token_ext` with the trigger context of this frame (triggers=False:
    without it, the trigger dims stay zero; for measuring their cost). return_raw: (tokens, raw rows)."""
    chars = (frame.players[0].character, frame.players[1].character)
    raw = match_ext_raw(frame.objects, ext, chars)
    if not triggers or not raw:
        tok = object_token_ext(raw)
        return (tok, raw) if return_raw else tok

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

    tok = object_token_ext(raw, ctx=ctx)
    return (tok, raw) if return_raw else tok


def live_geo_tokens(frame, side, raw):
    """float32 [E, OBJ_GEO_DIM]: `object_token_geo` of the frame's non-sentinel objects (raw rows of
    `match_ext_raw`, or None: no extension packet -> zeros) as `side` sees them."""
    objs = [o for o in frame.objects if not M.is_sentinel_object(o)]
    E = len(objs)
    if raw is None or E == 0:
        return np.zeros((E, OBJ_GEO_DIM), dtype=np.float32)
    me = frame.players[side]
    oxyv = np.array([(o.x, o.y, o.vx, o.vy) for o in objs], dtype=np.float64).reshape(E, 4)
    own = np.array([o.owner == side for o in objs], dtype=np.bool_)
    coll = np.array([o.collision for o in objs], dtype=np.int64)
    mev = np.broadcast_to(np.array([me.x, me.y, me.vx, me.vy], dtype=np.float64), (E, 4))
    ego = np.full(E, 1.0 if me.face >= 0 else -1.0)
    return object_token_geo(raw, oxyv, own, coll, mev, ego)


def object_token_geo(raw, oxyv, own, coll, me, ego):
    """float32 [E, OBJ_GEO_DIM]: token dims [34, 48) (rev 3) of E objects, vectorized (one implementation for the
    live and the cache path). Inputs per object: its OBJ_RAW_COLS row, the frame object's (x, y, vx, vy), whether
    it is the viewer's own, the frame object's collision state, the viewer's (x, y, vx, vy) and facing (+1 / -1).
      boxed         a matched object with at least one attack box
      box_dx/dy     centre of the union of its attack boxes (rotated boxes by their corners) relative to the
                    viewer, ego frame (dx / 1280, dy / 1000; world y = -box y)
      box_w/h       size of that union / 128
      edge_dist     distance from the viewer's body point (x, y + BODY_DY) to the union box / 1280 (0 inside)
      vx_true       the object's x speed in the viewer's ego frame from its own facing (ExtObject.direction) / 32
      closing_true  speed at which the box centre approaches the body point / 32
      eta_true      enemy live threat approaching: 1 - min(frames to reach the box edge, 30) / 30 (1 inside)
      live_threat   enemy object with attack boxes that can still hit: with collision state in the packet,
                    contacts left > 0 or no contact yet (collision_type 0); without it, any attack box (a multi-hit
                    bullet stays live after HIT / BLOCKED / GRAZED, unlike v8's collision == 0 rule)
      contact_live  live_threat after a contact (packet collision_type != 0; without it the frame's collision)
      rotated       a rotated box is part of the union
      limit_known   the packet carries the collision state
      contacts_left collision_limit clipped to 0..8, / 8 (0 when not known)
    Unmatched objects (no extension packet / no matching extension object) are zero."""
    nb = len(OBJ_BASE_RAW_COLS)
    r = np.asarray(raw, dtype=np.int64).reshape(-1, len(OBJ_RAW_COLS))
    E = r.shape[0]
    out = np.zeros((E, OBJ_GEO_DIM), dtype=np.float32)
    if E == 0:
        return out
    m = r[:, 0] != 0
    if not m.any():
        return out
    oxyv = np.asarray(oxyv, dtype=np.float64).reshape(E, 4)
    me = np.asarray(me, dtype=np.float64).reshape(E, 4)
    ego = np.asarray(ego, dtype=np.float64).reshape(E)
    own = np.asarray(own, dtype=np.bool_).reshape(E)
    coll = np.asarray(coll, dtype=np.int64).reshape(E)
    na = r[:, 5]
    bl, bt, br, bb = (r[:, nb + k].astype(np.float64) for k in range(4))
    rot, direction, pcoll, lim = r[:, nb + 4], r[:, nb + 5], r[:, nb + 6], r[:, nb + 7]
    known = m & (pcoll >= 0)
    boxed = m & (na > 0)
    cx = 0.5 * (bl + br)
    cy = -0.5 * (bt + bb)                       # world y
    w = np.abs(br - bl)
    h = np.abs(bb - bt)
    dx = (cx - me[:, 0]) * ego
    dy = cy - me[:, 1]
    by = me[:, 1] + BODY_DY
    ex = np.maximum(np.maximum(bl - me[:, 0], me[:, 0] - br), 0.0)
    ey = np.maximum(np.maximum(-bb - by, by - (-bt)), 0.0)      # box world y range [-bb, -bt]
    edge = np.hypot(ex, ey)
    has_dir = m & (direction != 0)
    vx_ego = np.where(has_dir, oxyv[:, 2] * np.sign(direction) * ego, 0.0)
    rvx = vx_ego - me[:, 2]
    rvy = oxyv[:, 3] - me[:, 3]
    ddx = dx
    ddy = cy - by
    dist = np.maximum(np.hypot(ddx, ddy), 1.0)
    closing = np.where(boxed & has_dir, -(ddx * rvx + ddy * rvy) / dist, 0.0)
    live = boxed & ~own & (~known | (lim > 0) | (pcoll == 0))
    contact = np.where(known, pcoll != 0, coll != 0)
    inside = edge <= 0.0
    eta_f = np.where(closing > 1.0, edge / np.maximum(closing, 1.0), np.inf)
    eta = np.where(live & inside, 1.0, np.where(live & (closing > 1.0), 1.0 - np.minimum(eta_f, 30.0) / 30.0, 0.0))
    out[:, 0] = boxed
    out[:, 1] = np.where(boxed, np.clip(dx / 1280.0, -2.0, 2.0), 0.0)
    out[:, 2] = np.where(boxed, np.clip(dy / 1000.0, -2.0, 2.0), 0.0)
    out[:, 3] = np.where(boxed, np.clip(w / 128.0, 0.0, 8.0), 0.0)
    out[:, 4] = np.where(boxed, np.clip(h / 128.0, 0.0, 8.0), 0.0)
    out[:, 5] = np.where(boxed, np.clip(edge / 1280.0, 0.0, 3.0), 0.0)
    out[:, 6] = np.clip(vx_ego / 32.0, -3.0, 3.0)
    out[:, 7] = np.clip(closing / 32.0, -2.0, 2.0)
    out[:, 8] = eta
    out[:, 9] = live
    out[:, 10] = live & contact
    out[:, 11] = boxed & (rot != 0)
    out[:, 12] = known
    out[:, 13] = np.where(known, np.clip(lim, 0, 8) / 8.0, 0.0)
    return out


def object_kind_onehot(otok):
    """float32 [E, OBJ_KIND_DIM]: token 33 (trigger_kind in steps of 0.2) of matched objects as a one-hot over
    object_triggers.TRIGGER_KIND (none, nothing, timer, owner, opponent, collision); unmatched objects are zero.
    `otok`: token dims [18, 34) (`object_token_ext`)."""
    t = np.asarray(otok, dtype=np.float32).reshape(-1, OBJ_TOKEN_EXT_DIM)
    out = np.zeros((t.shape[0], OBJ_KIND_DIM), dtype=np.float32)
    m = t[:, 20 - 18] > 0.5
    k = np.clip(np.rint(t[:, OBJ_KIND_COL - 18].astype(np.float64) * 5.0).astype(np.int64), 0, OBJ_KIND_DIM - 1)
    out[np.nonzero(m)[0], k[m]] = 1.0
    return out


def threat_summary(tok, bidx, N):
    """float32 [N, THREAT_SUM_DIM]: the numeric threat summary of N rows from their full object tokens `tok`
    [E, 54] (row of each object in `bidx`), vectorized (live and cache path share it). Threats are enemy objects
    that are live (token 43) or about to become dangerous (matched, no attack box yet, dormant with an activation
    countdown or an armed trigger). Two most urgent threats (urgency: eta_true for live ones, 0.5 * (1 -
    min(frames to activation, 30) / 30) for coming ones, ties: nearer first), each: present, dx, dy (box centre for
    live, anchor for coming threats, ego frame, / 1280 / 1000), edge distance / 1280, urgency, closing speed / 32,
    grazeable, height class relative to the viewer's feet (low: box top < 50 px, high: box bottom > 110 px, mid);
    then sectors over live threats (counts / 4, capped at 1): front near (edge < 300 px, ahead), behind near,
    above (dy > 150 px within 300 px horizontally), far front, grazeable near, non-grazeable near; the maximum
    urgency and the number of live threats / 8."""
    tok = np.asarray(tok, dtype=np.float32)
    bidx = np.asarray(bidx, dtype=np.int64).reshape(-1)
    out = np.zeros((N, THREAT_SUM_DIM), dtype=np.float32)
    if tok.shape[0] == 0 or tok.shape[1] < OBJ_DIM_V12:
        return out
    g = OBJ_GEO_START
    enemy = tok[:, 8] < 0.5
    live = tok[:, g + 9] > 0.5
    matched = tok[:, 20] > 0.5
    boxed = tok[:, g] > 0.5
    act_eta_f = tok[:, 26].astype(np.float64) * 60.0
    coming = enemy & matched & ~boxed & ((tok[:, 25] > 0.5) | (tok[:, 31] > 0.5))
    thr = live | coming
    if not thr.any():
        return out
    idx = np.nonzero(thr)[0]
    lv = live[idx]
    urg = np.where(lv, tok[idx, g + 8].astype(np.float64),
                   0.5 * (1.0 - np.minimum(np.where(tok[idx, 25] > 0.5, act_eta_f[idx], 30.0), 30.0) / 30.0))
    dx = np.where(lv, tok[idx, g + 1] * 1280.0, tok[idx, 0] * 1280.0).astype(np.float64)
    dy = np.where(lv, tok[idx, g + 2] * 1000.0, tok[idx, 1] * 1000.0).astype(np.float64)
    edge = np.where(lv, tok[idx, g + 5] * 1280.0, tok[idx, 2] * 1280.0).astype(np.float64)
    hh = np.where(lv, tok[idx, g + 4] * 128.0, 0.0).astype(np.float64)
    top, bottom = dy + hh / 2.0, dy - hh / 2.0
    low = top < 50.0
    high = ~low & (bottom > 110.0)
    mid = ~low & ~high
    graze = tok[idx, 10] > 0.5
    closing = np.where(lv, tok[idx, g + 7], 0.0).astype(np.float64)
    rows = bidx[idx]
    order = np.lexsort((idx, edge, -urg, rows))
    rs = rows[order]
    first = np.ones(len(rs), dtype=np.bool_)
    first[1:] = rs[1:] != rs[:-1]
    start = np.maximum.accumulate(np.where(first, np.arange(len(rs)), 0))
    rank = np.arange(len(rs)) - start
    ns = len(THREAT_SLOT_NAMES)
    for k in range(THREAT_SLOTS):
        sel = order[rank == k]
        rr = rows[sel]
        o = k * ns
        out[rr, o + 0] = 1.0
        out[rr, o + 1] = np.clip(dx[sel] / 1280.0, -2.0, 2.0)
        out[rr, o + 2] = np.clip(dy[sel] / 1000.0, -2.0, 2.0)
        out[rr, o + 3] = np.clip(edge[sel] / 1280.0, 0.0, 3.0)
        out[rr, o + 4] = urg[sel]
        out[rr, o + 5] = np.clip(closing[sel] / 32.0, -2.0, 2.0)
        out[rr, o + 6] = graze[sel]
        out[rr, o + 7] = low[sel]
        out[rr, o + 8] = mid[sel]
        out[rr, o + 9] = high[sel]
    s0 = THREAT_SLOTS * ns
    near = edge < 300.0
    cnt = (
        lv & near & (dx >= 0.0),
        lv & near & (dx < 0.0),
        lv & (dy > 150.0) & (np.abs(dx) < 300.0),
        lv & ~near & (dx >= 0.0),
        lv & near & graze,
        lv & near & ~graze,
    )
    for k, c in enumerate(cnt):
        out[:, s0 + k] = np.minimum(np.bincount(rows[c], minlength=N)[:N] / 4.0, 1.0)
    mu = np.zeros(N, dtype=np.float64)
    np.maximum.at(mu, rows, urg)
    out[:, s0 + 6] = mu
    out[:, s0 + 7] = np.minimum(np.bincount(rows[lv], minlength=N)[:N] / 8.0, 1.0)
    return out


def numeric_tail(numeric, weather_ids, tok, bidx, N):
    """float32 [N, NUM_TAIL_V12]: `threat_summary` + weather_table.weather_block from the feature tensors (numeric
    [N, >= 255], weather ids [N, 2], full object tokens [E, 54] + rows) - the same inputs on both data paths."""
    from .weather_table import weather_block
    num = np.asarray(numeric, dtype=np.float32)
    wid = np.asarray(weather_ids, dtype=np.int64).reshape(N, 2)
    e = EXT_START + 1
    me, op = num[:, e:e + EXT_PLAYER_DIM], num[:, e + EXT_PLAYER_DIM:e + 2 * EXT_PLAYER_DIM]
    wb = weather_block(wid[:, 0], wid[:, 1], num[:, 11], me[:, 2], me[:, 1], op[:, 2], op[:, 1], num[:, 0])
    return np.concatenate((threat_summary(tok, bidx, N), wb), 1)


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


def knowledge_block(frame, side, ext, version=None):
    """float32 [KN_NUMERIC_DIM = 120], the numeric block tail of the game knowledge (game_knowledge.py):
    A (action descriptors, 32 each) of me and of the opponent (zero when not visible), then B (sequence position,
    28 each) of me (position from the frame's `sub`) and of the opponent (position from the extension packet's
    motion frame counter when there is one, else the start of its pose: the fair view hides the opponent's
    `sub`; zero when not visible). `version`: the game-knowledge tables the model was built with (None: current)."""
    from .game_knowledge import N_ACTIONS, NA, knowledge
    kn = knowledge(version)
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


def features_v12(frame, side, dev, tracker=None, ext=None, pending=None, input_delay=0, knowledge_version=None):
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
    kb = torch.from_numpy(knowledge_block(frame, side, ext, knowledge_version)).to(numeric.device).unsqueeze(0)
    numeric = torch.cat((numeric, torch.tensor(extra, dtype=torch.float32, device=numeric.device).unsqueeze(0), kb), 1)
    # Match on the full list (as the cache sidecar does), then keep what _features_v8 kept.
    E = objects.shape[1]
    if ext is None:
        otok = np.zeros((E, OBJ_TOKEN_EXT_DIM), dtype=np.float32)
        geo = np.zeros((E, OBJ_GEO_DIM), dtype=np.float32)
    else:
        otok, raw = live_object_tokens(frame, ext, return_raw=True)
        geo = live_geo_tokens(frame, side, raw)
    full = np.concatenate((objects[0].cpu().numpy(), otok, geo, object_kind_onehot(otok)), 1)
    objects = torch.from_numpy(full).to(objects.device).unsqueeze(0)
    tail = numeric_tail(numeric.cpu().numpy(), w.cpu().numpy().reshape(1, 2), full, np.zeros(E, dtype=np.int64), 1)
    numeric = torch.cat((numeric, torch.from_numpy(tail).to(numeric.device)), 1)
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


def _attn_ragged_nonull(attn, q_in, tok, bidx, B):
    """Single-query multi-head attention of each row's query over that row's tokens only (no null slot).
    Returns (per-head mix [B, H, Dh] before out_proj, has [B] bool); rows without tokens give zeros."""
    D = q_in.shape[-1]
    H = attn.num_heads
    Dh = D // H
    has = torch.zeros(B, dtype=torch.bool, device=q_in.device)
    if tok.shape[0] == 0:
        return q_in.new_zeros((B, H, Dh)), has
    has[bidx] = True
    Wq, Wk, Wv = attn.in_proj_weight.chunk(3, dim=0)
    bq, bk, bv = attn.in_proj_bias.chunk(3, dim=0)
    Q = F.linear(q_in, Wq, bq).view(B, H, Dh)
    K = F.linear(tok, Wk, bk).view(-1, H, Dh)
    V = F.linear(tok, Wv, bv).view(-1, H, Dh)
    s = (Q[bidx] * K).sum(-1) * Dh ** -0.5
    m = torch.full((B, H), -1e30, dtype=s.dtype, device=s.device)
    m = m.scatter_reduce(0, bidx.unsqueeze(1).expand(-1, H), s.detach(), reduce="amax", include_self=True)
    w = (s - m[bidx]).exp()
    denom = s.new_zeros((B, H)).index_add(0, bidx, w)
    out = q_in.new_zeros((B, H, Dh)).index_add(0, bidx, w.unsqueeze(-1) * V)
    return out / denom.clamp_min(1e-30).unsqueeze(-1), has


def threat_token_mask(o):
    """bool [...]: rev 3 threat tokens of objects `o` [..., 54]: enemy objects that are live (token 43) or about
    to become dangerous (matched, no attack box yet, dormant or armed)."""
    enemy = o[..., 8] < 0.5
    live = o[..., GEO_LIVE] > 0.5
    coming = (o[..., 20] > 0.5) & (o[..., OBJ_GEO_START] < 0.5) & ((o[..., 25] > 0.5) | (o[..., 31] > 0.5))
    return enemy & (live | coming)


class EncoderV12(nn.Module):
    def __init__(self, d, d_ext=D_EXT_DEFAULT, n_numeric=NUM_NUMERIC_V12, obj_dim=OBJ_DIM_V12, knowledge=None,
                 rev=V12_REV):
        super().__init__()
        if not 0 < d_ext < d or (d - d_ext) % 4 or d_ext % 2:
            raise ValueError("v12 needs 0 < d_ext < d, d - d_ext divisible by 4, d_ext even")
        self.rev = int(rev)
        if self.rev not in V12_REVS:
            raise ValueError(f"v12 structure revision {rev} is not built by this code ({V12_REVS})")
        if self.rev >= 3:
            if obj_dim != OBJ_DIM_V12:
                raise ValueError(f"v12 rev 3 object tokens are {OBJ_DIM_V12} wide, not {obj_dim}")
            if not knowledge:
                raise ValueError("v12 rev 3 needs the game knowledge inputs")
        elif not OBJ_DIM_V12_LEGACY <= obj_dim <= OBJ_DIM_V12_REV2:
            raise ValueError(f"v12 rev 2 object tokens are {OBJ_DIM_V12_LEGACY}..{OBJ_DIM_V12_REV2} wide, not {obj_dim}")
        dc, de = d - d_ext, d_ext
        self.d, self.dc, self.de = d, dc, de
        self.feature_version = FEATURE_VERSION_V12
        self.n_numeric = int(n_numeric)
        # row 0 of the action, card and object-action tables is padding (zero, never trained): action ids enter
        # as id + 1 with 0 for an unknown opponent, card 0 is an empty slot, object action 0 is "no ext / unknown"
        self.act = nn.Embedding(2049, 16, padding_idx=0)
        self.card_vocab = CARD_VOCAB_SIZE
        self.card = nn.Embedding(CARD_VOCAB_SIZE, 4, padding_idx=0)
        self.weather = nn.Embedding(32, 4)
        self.char = nn.Embedding(20, 16)
        self.film = nn.Linear(16, 32)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.obj_act = nn.Embedding(OBJ_ACT_VOCAB, 8, padding_idx=0)
        # game knowledge (game_knowledge.py): the fixed (not learned) KN_NUMERIC_DIM tail of the numeric block
        # (action descriptors of both fighters, their sequence positions) enters the query layers as their last
        # input columns, after the learned action / card / weather / character embeddings.
        self.knowledge = knowledge
        self.kb_dim = 0
        if knowledge:
            from .game_knowledge import KN_NUMERIC_DIM, KNOWLEDGE_FILES
            if knowledge not in KNOWLEDGE_FILES:
                raise ValueError(f"checkpoint wants game knowledge {knowledge!r}; this code has {sorted(KNOWLEDGE_FILES)}")
            self.kb_dim = KN_NUMERIC_DIM
        # rev 3: the threat summary + weather tail of the numeric block (after the game knowledge) is read last
        self.tail_dim = NUM_TAIL_V12 if self.rev >= 3 else 0
        self.q_in_dim = self.n_numeric + 32 + 40 + 8 + 32 + self.kb_dim + self.tail_dim
        self.obj_dim = int(obj_dim)
        # token input: 18 v8 dims, the 8-dim object-action embedding, then the dims 20..obj_dim (4 ext,
        # 3 activation, 4 knowledge, 3 trigger dims; rev 3: 12 geometry dims and the trigger-kind one-hot, without
        # the ordinal trigger_kind 33); token dim 19 is reserved and not read
        rest = [k for k in range(20, self.obj_dim) if not (self.rev >= 3 and k == OBJ_KIND_COL)]
        self.register_buffer("rest_cols", torch.tensor(rest, dtype=torch.long), persistent=False)
        self.o_in_dim = 18 + 8 + len(rest)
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
                c0 = 18 + 8 + OBJ_TRIG_START - 20
                self.obj[0].weight[:, c0:].zero_()
                self.tok_ext[0].weight[:, c0:].zero_()
        self.null_ext = nn.Parameter(torch.zeros(1, de))
        # max-pool value when no enemy live threat is on screen (SiLU outputs can be negative, so 0 is not neutral)
        self.mp_empty = nn.Parameter(torch.zeros(1, de))
        self.xattn = nn.MultiheadAttention(de, 2, batch_first=True)
        n_parts = 3
        if self.rev >= 3:
            # dedicated attention over enemy threat tokens only (no null slot); a learned value when there are none
            self.tattn = nn.MultiheadAttention(de, 2, batch_first=True)
            self.threat_empty = nn.Parameter(torch.zeros(1, de))
            n_parts = 4
        self.ext_out = nn.Sequential(nn.Linear(n_parts * de, de), nn.LayerNorm(de), nn.SiLU())

    def _query_input(self, numeric, a, c, w):
        known = numeric[:, :1]                                       # opp_known
        ida = (a[:, :2].clamp(0, 2047) + 1) * torch.cat((torch.ones_like(a[:, :1]), (known > 0.5).long()), 1)
        ae = self.act(ida)                                           # [B, 2, 16]; unknown opponent: row 0 = 0
        ce = self.char(a[:, 2:4].clamp(0, 19))                       # [B, 2, 16]
        kn = known.unsqueeze(-1)
        ce = torch.cat((ce[:, :1], ce[:, 1:] * kn), 1)
        gamma, beta = self.film(ce).chunk(2, -1)
        ae = ae * (1 + gamma) + beta
        ae = torch.cat((ae[:, :1], ae[:, 1:] * kn), 1)               # nothing (not even the FiLM bias) when unknown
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
        if self.tail_dim:
            t0 = self.n_numeric + self.kb_dim
            tl = numeric[:, t0:t0 + self.tail_dim]
            if tl.shape[1] < self.tail_dim:
                tl = torch.cat((tl, tl.new_zeros((tl.shape[0], self.tail_dim - tl.shape[1]))), 1)
            parts.append(tl)
        return torch.cat(parts, 1)

    def _obj_input(self, o):
        """The token input of objects `o` [..., >= 24]: an encoder reads the first `obj_dim` dims (features carry
        34; a 24-wide checkpoint ignores the activation / knowledge / trigger dims; narrower input reads as zeros)."""
        ida = o[..., 18].round().long().clamp(0, OBJ_ACT_VOCAB - 1)
        if o.shape[-1] < self.obj_dim:
            o = torch.cat((o, o.new_zeros(o.shape[:-1] + (self.obj_dim - o.shape[-1],))), -1)
        rest = o.index_select(-1, self.rest_cols)
        return torch.cat((o[..., :18], self.obj_act(ida), rest), -1)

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
        # rev 2: v8's is_live_threat (enemy, hitbox, collision 0); rev 3: the multi-hit-aware live column
        live_col = GEO_LIVE if self.rev >= 3 else 14
        threat = obj_flat[:, live_col] > 0.5 if obj_flat.shape[0] else obj_flat.new_zeros((0,), dtype=torch.bool)
        mp = self.mp_empty.expand(B, self.de)
        if bool(threat.any()):
            bi = obj_batch_idx[threat]
            idx = bi.unsqueeze(1).expand(-1, self.de)
            pooled = te.new_zeros((B, self.de)).scatter_reduce(0, idx, te[threat], reduce="amax", include_self=False)
            has = torch.zeros(B, dtype=torch.bool, device=te.device)
            has[bi] = True
            mp = torch.where(has.unsqueeze(1), pooled, mp)
        parts = [qe, xa, mp]
        if self.rev >= 3:
            tm = threat_token_mask(obj_flat) if obj_flat.shape[0] else threat
            heads, has_t = _attn_ragged_nonull(self.tattn, qe, te[tm], obj_batch_idx[tm], B)
            xt = self.tattn.out_proj(heads.reshape(B, self.de))
            parts.append(torch.where(has_t.unsqueeze(1), xt, self.threat_empty.expand(B, self.de)))
        ext = self.ext_out(torch.cat(parts, 1))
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
        threat = o[0, :, GEO_LIVE if self.rev >= 3 else 14] > 0.5
        mp = te[threat].max(0, keepdim=True).values if bool(threat.any()) else self.mp_empty
        parts = [qe, xa, mp]
        if self.rev >= 3:
            tm = threat_token_mask(o[0])
            if bool(tm.any()):
                xt = self.tattn.out_proj(_attn_single(self.tattn, qe, te[tm]).reshape(1, self.de))
            else:
                xt = self.threat_empty
            parts.append(xt)
        ext = self.ext_out(torch.cat(parts, 1))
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
    rev = int(cfg.get("rev", V12_REV))      # checkpoints without the key are rev 1 (model.checkpoint_v12)
    if rev not in V12_REVS:
        raise ValueError(f"v12 structure revision {rev} is not built by this code (revs {V12_REVS}); convert the "
                         "checkpoint with model_v12.ensure_v12_rev / upgrade_v12_rev3 (scripts/upgrade_v12_knowledge.py)")
    net.v12_rev = rev
    net.v12_cfg = cfg
    n_num = num_numeric_v12(net.input_delay)
    net.has_hold = True
    net.uses_prev_action = False
    net.has_enc_skip = True
    net.actor = EncoderV12(d, net.d_ext, n_num, net.obj_dim, net.knowledge, rev)
    net.critic = EncoderV12(d, net.d_ext, n_num, net.obj_dim, net.knowledge, rev)
    net.style = nn.Embedding(16, 8)
    net.gru = nn.GRUCell(d + 10, d)
    f2 = 2 * d
    net.fuse_lin = nn.Linear(f2, f2)
    net.fuse_norm = nn.LayerNorm(f2)
    net.intent = nn.Linear(f2, NUM_INTENTS_V12)
    # direction exists only for intent 0 (direct input), so it reads `feat` alone; buttons = a linear head plus a
    # 2-layer MLP over cat(feat, intent one-hot, direction one-hot), so direction and buttons interact per state
    net.direction = nn.Linear(f2, 9)
    net.buttons = nn.Linear(f2 + NUM_INTENTS_V12 + 9, 6)
    hb = max(16, d // 2)
    net.buttons_mlp = nn.Sequential(nn.Linear(f2 + NUM_INTENTS_V12 + 9, hb), nn.SiLU(), nn.Linear(hb, 6))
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


def button_logits(net, feat, io, do):
    """v12 button logits from `feat` and the one-hot intent / direction (floats, same leading shape)."""
    x = torch.cat((feat, io, do), -1)
    return net.buttons(x) + net.buttons_mlp(x)


def ar_dbi(net, feat, intent, ego_dir, i=None):
    """(direction, buttons | intent + direction, intent) logits; `intent` / `ego_dir` long tensors. `i`: the intent
    logits when already computed (actor_heads)."""
    io = F.one_hot(intent.clamp(0, NUM_INTENTS_V12 - 1), NUM_INTENTS_V12).to(feat.dtype)
    do = F.one_hot(ego_dir.clamp(0, 8), 9).to(feat.dtype)
    if i is None:
        i = net.intent(feat)
    d = net.direction(feat)
    b = button_logits(net, feat, io, do)
    return d, b, i


# ------------------------------------------------------------------------------------------------
# Upgrade v10 / v11 -> v12 (function preserving)
# ------------------------------------------------------------------------------------------------

def _copy_encoder(dst, src_sd, prefix, n_old_num):
    """Old v8-family encoder (`prefix` + names) into the core of an EncoderV12; new input columns are zero."""
    sd = {k[len(prefix):]: v for k, v in src_sd.items() if k.startswith(prefix)}
    with torch.no_grad():
        for name in ("weather.weight", "null", "attn.in_proj_weight", "attn.in_proj_bias",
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
        _pad_row_tables(dst, sd["act.weight"], sd["card.weight"])


def _card_cols(enc):
    """Input columns of the 10 card slots (4 dims each) in the query layers of EncoderV12 `enc`."""
    c0 = enc.n_numeric + 32
    return [list(range(c0 + 4 * k, c0 + 4 * k + 4)) for k in range(10)]


def _pad_row_tables(dst, act_old, card_old):
    """Rev 2 action / card tables of EncoderV12 `dst` from tables whose row 0 was a trained row: action ids move
    up by one (row 0 = unknown opponent = zero); card rows are shifted by the old empty-slot row, which then
    becomes the zero padding row, and the constant this removes from every slot is folded into the biases of
    the query layers that read the cards (same outputs)."""
    with torch.no_grad():
        dst.act.weight.zero_()
        dst.act.weight[1:] = act_old[:2048]
        e0 = card_old[0].clone()
        dst.card.weight.copy_(card_old - e0)
        dst.card.weight[0].zero_()
        for lin in (dst.query[0], dst.q_ext[0]):
            for cols in _card_cols(dst):
                lin.bias += lin.weight[:, cols] @ e0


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
        # the button MLP enters at zero output (its hidden layer keeps the seeded random weights, so the output
        # layer gets gradients from the first BC step)
        net.buttons_mlp[2].weight.zero_()
        net.buttons_mlp[2].bias.zero_()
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
# Structure revision 2 (converter for rev 1 checkpoints)
# ------------------------------------------------------------------------------------------------

def _rev1_hash(kind, character, value):
    mul = 1009 if kind == 0 else 2003
    return 1 + (int(character) * mul + int(value)) % 4095


def upgrade_v12_rev2(ck, seed=12):
    """A rev 1 v12 checkpoint -> rev 2 (see V12_REV). Same outputs except where rev 2 changes what is read:
    the opponent's action embedding of frames with an unknown opponent (now zero), the object image ids (gone:
    their contribution is lost; the object-action rows are the old hashed rows of each .pat object action) and
    the enemy max-pool (live threats only). Direction keeps its intent-0 column folded into the bias (direction is
    only used with intent 0); the button MLP starts at zero output; the empty max-pool value starts at 0 (rev 1)."""
    cfg = dict(ck["config"])
    if cfg.get("feature_version") != FEATURE_VERSION_V12:
        raise ValueError("upgrade_v12_rev2 needs a v12 checkpoint")
    v12 = dict(cfg.get("v12") or {})
    if int(v12.get("rev", 1)) >= 2:
        return ck
    old = ck["model_state_dict"]
    v12["rev"] = 2
    if "actor.obj_img.weight" not in old:      # already rev 2 weights (a config written without the key)
        cfg["v12"] = v12
        return {**ck, "config": cfg}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = M.SokuActorCritic(int(cfg["d"]), FEATURE_VERSION_V12, M.checkpoint_opp_pred(ck), v12=v12)
    new = net.state_dict()
    for k, v in old.items():
        if k in new and new[k].shape == v.shape:
            new[k] = v.clone()
    with torch.no_grad():
        for enc in ("actor", "critic"):
            dst = getattr(net, enc)
            dst.load_state_dict({k[len(enc) + 1:]: v for k, v in new.items() if k.startswith(enc + ".")})
            _pad_row_tables(dst, old[f"{enc}.act.weight"], old[f"{enc}.card.weight"])
            oa, oi = old[f"{enc}.obj_act.weight"], old[f"{enc}.obj_img.weight"]
            a0, i0 = oa[0].clone(), oi[0].clone()
            table = dst.obj_act.weight
            table.zero_()
            for k, key in enumerate(OBJ_ACT_KEYS):
                table[int(OBJ_ACT_IDS[k])] = oa[_rev1_hash(0, int(key) >> 16, int(key) & 0xFFFF)] - a0
            for lin_name in ("obj", "tok_ext"):
                lin = getattr(dst, lin_name)[0]
                w_old = old[f"{enc}.{lin_name}.0.weight"]          # [out, 18 + 16 + rest]
                lin.weight.copy_(torch.cat((w_old[:, :26], w_old[:, 34:]), 1))
                lin.bias.copy_(old[f"{enc}.{lin_name}.0.bias"] + w_old[:, 18:26] @ a0 + w_old[:, 26:34] @ i0)
            dst.mp_empty.zero_()
            for k2, v2 in dst.state_dict().items():
                new[f"{enc}.{k2}"] = v2.clone()
        f2 = 2 * int(cfg["d"])
        wd = old["direction.weight"]
        new["direction.weight"] = wd[:, :f2].clone()
        new["direction.bias"] = old["direction.bias"] + wd[:, f2]
        new["buttons_mlp.2.weight"].zero_()
        new["buttons_mlp.2.bias"].zero_()
    cfg["v12"] = v12
    cfg["upgraded_v12_rev_from"] = 1
    return {**ck, "config": cfg, "model_state_dict": new}


def ensure_v12_rev(ck):
    """Any checkpoint -> one this code builds (v12 rev 1 converted to rev 2; rev 2 and 3 load as they are; use
    `upgrade_v12_rev3` / `upgrade_v12_knowledge` to give a rev 2 checkpoint the rev 3 inputs)."""
    cfg = ck.get("config") or {}
    if cfg.get("feature_version") == FEATURE_VERSION_V12 and int((cfg.get("v12") or {}).get("rev", 1)) < 2:
        return upgrade_v12_rev2(ck)
    return ck


# ------------------------------------------------------------------------------------------------
# Object activation + game knowledge inputs (function preserving upgrade of existing v12 checkpoints)
# ------------------------------------------------------------------------------------------------

def new_v12_inputs():
    """The config["v12"] entries of a checkpoint made now: 34-wide object tokens and the shipped game knowledge."""
    from .game_knowledge import KNOWLEDGE_VERSION
    return dict(obj_dim=OBJ_DIM_V12, knowledge=KNOWLEDGE_VERSION, rev=V12_REV)


def _pad_cols(w, n):
    return torch.cat((w, w.new_zeros((w.shape[0], n))), 1) if n > 0 else w


def upgrade_v12_knowledge(ck, rev3=True):
    """A v12 checkpoint with older inputs -> the current structure (rev 3) with the same policy up to the rev 3
    changes: rev 1 -> rev 2 (`upgrade_v12_rev2`); a rev 2 checkpoint without the object activation / game knowledge
    inputs (24-wide tokens and / or no knowledge) first gets them through zero weights (the object-token input
    layers obj.0 / tok_ext.0 and the query input layers query.0 / q_ext.0, actor and critic); then
    `upgrade_v12_rev3` (rev3=False: stop at rev 2 with the inputs, the exactly function-preserving part).
    A rev 3 checkpoint is returned unchanged."""
    from .game_knowledge import KN_NUMERIC_DIM, KNOWLEDGE_FILES
    if (ck.get("config") or {}).get("feature_version") != FEATURE_VERSION_V12:
        raise ValueError("upgrade_v12_knowledge needs a v12 checkpoint")
    ck = upgrade_v12_rev2(ck)
    cfg = dict(ck["config"])
    v12 = dict(cfg.get("v12") or {})
    if int(v12.get("rev", 2)) >= 3:
        return ck
    old_obj = int(v12.get("obj_dim", OBJ_DIM_V12_LEGACY))
    old_kn = v12.get("knowledge") or None
    if old_kn is not None and old_kn not in KNOWLEDGE_FILES:
        raise ValueError(f"checkpoint has game knowledge {old_kn!r}; this code has {sorted(KNOWLEDGE_FILES)}")
    if old_obj == OBJ_DIM_V12_REV2 and old_kn is not None and not rev3:
        return ck
    if not (old_obj == OBJ_DIM_V12_REV2 and old_kn is not None):
        from .game_knowledge import KNOWLEDGE_VERSION
        sd = {k: v.clone() for k, v in ck["model_state_dict"].items()}
        for enc in ("actor", "critic"):
            for layer in ("obj.0.weight", "tok_ext.0.weight"):
                key = f"{enc}.{layer}"
                sd[key] = _pad_cols(sd[key], OBJ_DIM_V12_REV2 - old_obj)
            if old_kn is None:
                for layer in ("query.0.weight", "q_ext.0.weight"):
                    key = f"{enc}.{layer}"
                    sd[key] = _pad_cols(sd[key], KN_NUMERIC_DIM)
        v12.update(obj_dim=OBJ_DIM_V12_REV2, knowledge=old_kn or KNOWLEDGE_VERSION, rev=2)
        cfg["v12"] = v12
        cfg["upgraded_v12_inputs_from"] = dict(obj_dim=old_obj, knowledge=old_kn)
        ck = {**ck, "config": cfg, "model_state_dict": sd}
    return upgrade_v12_rev3(ck) if rev3 else ck


def upgrade_v12_rev3(ck, seed=13):
    """A rev 2 v12 checkpoint with 34-wide tokens and game knowledge -> rev 3 (V12_REV). New inputs enter through
    zero weights (token geometry dims [34, 48), the numeric tail); the ordinal trigger_kind column becomes the
    one-hot [48, 54) with weights w_33 * kind value (exactly the same contribution); the threat attention's output
    enters ext_out through zero columns. The one change of what is computed: the enemy max-pool reads the rev 3
    live-threat column (multi-hit aware, extension geometry) instead of v8's collision == 0 rule."""
    cfg = dict(ck["config"])
    v12 = dict(cfg.get("v12") or {})
    rev = int(v12.get("rev", 1))
    if rev >= 3:
        return ck
    if rev != 2 or int(v12.get("obj_dim", OBJ_DIM_V12_LEGACY)) != OBJ_DIM_V12_REV2 or not v12.get("knowledge"):
        return upgrade_v12_knowledge(ck)
    old = ck["model_state_dict"]
    v12.update(rev=V12_REV, obj_dim=OBJ_DIM_V12)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = M.SokuActorCritic(int(cfg["d"]), FEATURE_VERSION_V12, M.checkpoint_opp_pred(ck), v12=v12)
    new = net.state_dict()
    special = ("query.0.weight", "q_ext.0.weight", "obj.0.weight", "tok_ext.0.weight", "ext_out.0.weight")
    for k, v in old.items():
        if k in new and new[k].shape == v.shape and not k.endswith(special):
            new[k] = v.clone()
    from .object_triggers import TRIGGER_KIND
    kinds = sorted(TRIGGER_KIND.values())
    assert len(kinds) == OBJ_KIND_DIM
    with torch.no_grad():
        for enc in ("actor", "critic"):
            for layer in ("query.0.weight", "q_ext.0.weight"):
                key = f"{enc}.{layer}"
                w_old = old[key]
                w = new[key]
                w.zero_()
                w[:, :w_old.shape[1]] = w_old
            for layer in ("obj.0.weight", "tok_ext.0.weight"):
                key = f"{enc}.{layer}"
                w_old = old[key]                                  # [out, 18 + 8 + 14]: rest cols 20..33
                w = new[key]                                      # [out, 18 + 8 + 13 + 12 + 6]
                w.zero_()
                w[:, :26] = w_old[:, :26]
                w[:, 26:39] = w_old[:, 26:39]                      # token cols 20..32
                w33 = w_old[:, 39]
                k0 = 26 + 13 + OBJ_GEO_DIM
                for k, kv in enumerate(kinds):
                    w[:, k0 + k] = w33 * float(kv)
            key = f"{enc}.ext_out.0.weight"
            w_old = old[key]
            w = new[key]
            w.zero_()
            w[:, :w_old.shape[1]] = w_old
            new[f"{enc}.threat_empty"].zero_()
    cfg["v12"] = v12
    cfg["upgraded_v12_rev_from"] = rev
    return {**ck, "config": cfg, "model_state_dict": new}


upgrade_v12_tokens = upgrade_v12_knowledge     # the name of the first (object activation only) version
