import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from .cards import CARD_VOCAB_SIZE, char_scoped_card_id, hand_card_features

# Legacy default preserved for v3..v7 callers and existing unit tests; v8 paths opt in explicitly via FEATURE_VERSION_V8.
FEATURE_VERSION = 4
FEATURE_VERSION_V8 = 8
PREV_ACTION_DIM = 17
HOLD_DURATIONS_LEGACY = (1, 2, 3, 6)
HOLD_DURATIONS_V8 = (1, 2, 3, 4)
NUM_NUMERIC_V8 = 134
QUERY_DIM_V8 = 214
# v9 = v8 layout + 10 appended state dims (grab / air-tech / ground-tech / air-guard / invulnerable,
# opponent untech gate) and corrected hitstun/knockdown/follow-up semantics. Same heads as v8.
FEATURE_VERSION_V9 = 9
NUM_NUMERIC_V9 = 144
QUERY_DIM_V9 = 224
# v10 = v9 + 20 dims: the skill variant currently equipped in each of the 5 skill slots, for both
# fighters (alt1 / alt2 flags). Skill cards replace the move on a slot for the rest of the match and
# 31% of human motion skills are thrown with an alternate equipped, so the move behind "236" is
# otherwise unknowable after the round the card was used in.
FEATURE_VERSION_V10 = 10
NUM_NUMERIC_V10 = 164
QUERY_DIM_V10 = 244
# v11 = v10 + 13 dims: running statistics of how the OPPONENT has played so far in THIS match (jump /
# dash / attack rates, time airborne, blocked share, wake-up and after-block choices), so the policy
# can adapt to the player in front of it. Match-level state like the v10 skill dims: it keeps
# accumulating across rounds and is cleared when a new match starts.
FEATURE_VERSION_V11 = 11
HABIT_DIM = 13
NUM_NUMERIC_V11 = NUM_NUMERIC_V10 + HABIT_DIM
QUERY_DIM_V11 = QUERY_DIM_V10 + HABIT_DIM
V8_FAMILY = (8, 9, 10, 11)
NUM_NUMERIC_BY_VERSION = {8: NUM_NUMERIC_V8, 9: NUM_NUMERIC_V9, 10: NUM_NUMERIC_V10, 11: NUM_NUMERIC_V11}
SKILL_SLOTS = 5
_NO_SKILLS = (0,) * SKILL_SLOTS

# --- v11 opponent habit block --------------------------------------------------------------------
# 15 counters about the opponent, accumulated over observed fight frames only (match_state == 2 and
# the opponent visible). An "onset" is a frame whose action id differs from the previous observed
# frame's and falls in the listed set.
HABIT_COUNTERS = (
    "T",          # fight frames observed
    "air",        # frames with y > 0
    "jump",       # onsets of 6 / 7 / 8
    "airdash",    # onsets of 202 / 203
    "dash_f",     # onsets of 200
    "dash_b",     # onsets of 201
    "melee",      # onsets of 300..399
    "bullet",     # onsets of 400..499
    "skill",      # onsets of 500..599
    "block",      # onsets of 150..166 when the previous action was not a hit state
    "hit",        # onsets of a hit state (50..107)
    "wake_roll",  # 97 / 98 (knocked down) directly to 197 / 198 (forward / backward tech)
    "wake_stay",  # 97 / 98 directly to 199 (in-place tech)
    "ab_end",     # frames where blockstun (150..166) is left
    "ab_jump",    # jump onsets at most HABIT_AB_WINDOW frames after an ab_end (one per ab_end)
)
(H_T, H_AIR, H_JUMP, H_AIRDASH, H_DASH_F, H_DASH_B, H_MELEE, H_BULLET, H_SKILL,
 H_BLOCK, H_HIT, H_WAKE_ROLL, H_WAKE_STAY, H_AB_END, H_AB_JUMP) = range(15)
_NO_HABIT = (0,) * len(HABIT_COUNTERS)
# v12 habit state (model_v12.habit12_step): decayed rates x 2 time constants, their weights, the last 4 wake-up
# and after-block choices (newest first, -1 empty), and the open after-block window's age.
NO_HABIT12 = ((0.0,) * 20, (0.0, 0.0), (-1, -1, -1, -1), (-1, -1, -1, -1), -1)
HABIT_AB_WINDOW = 30
# Shrinkage: every rate starts at its prior with HABIT_PRIOR_MINUTES of pseudo-observation; the
# shares use the pseudo-counts below.
HABIT_PRIOR_MINUTES = 1.0 / 3.0
HABIT_AIR_PRIOR_FRAMES = 1200.0
HABIT_BLOCK_PRIOR_N = 4.0
HABIT_WAKE_PRIOR_N = 3.0
HABIT_ABJ_PRIOR_N = 4.0
# Population means: per-minute rates (jump .. skill) and shares (air, block, wake, abj), each the
# mean over player-matches of that player's own end-of-match value. Measured on 600 player-matches
# (300 random matches of data/cache/shards_v3_raw, undelayed stream) with
#   PYTHONPATH=python python scripts/measure_habit_priors.py --matches 300 --seed 11
# The whole corpus (4296 player-matches) gives the same numbers within 3%.
HABIT_PRIORS = dict(
    jump=2.47, airdash=3.98, dash_f=6.25, dash_b=0.53, melee=23.2, bullet=12.8, skill=3.86,
    air=0.549,     # share of fight frames spent airborne
    block=0.328,   # block / (block + hit)
    wake=0.550,    # wake_roll / (wake_roll + wake_stay)
    abj=0.039,     # ab_jump / ab_end
)
# Divisors that put the 95th percentile of each end-of-match rate at about 0.5 .. 0.9 (same run).
# jump (6/7/8 only; high jumps and flight are other actions) and dash_b are rare, so their
# divisors are 8 and 2.5 instead of the 30 and 10 first planned, which squeezed them into [0, 0.2].
HABIT_RATE_SCALE = dict(jump=8.0, airdash=20.0, dash_f=20.0, dash_b=2.5, melee=40.0, bullet=30.0, skill=15.0)
# Only ~4% of blockstun exits are followed by a 6/7/8 jump, so that share is stretched as well.
HABIT_ABJ_SCALE = 0.2
HABIT_FEATURE_MAX = 4.0   # hard cap so the block keeps the v8 family's |numeric| <= 5 bound


def is_hit_state(a: int) -> bool:
    """Being hit, in SokuLib terms: 50..99 (hitstun / knocked down) and 100..107 (grabbed, thrown)."""
    return 50 <= a <= 107


def habit_step(counts, ab_age, prev_act, act, y):
    """Advance the habit counters by one observed fight frame of the opponent (pure).
    `prev_act` is the action on the previous observed frame (None when it was not observed);
    `ab_age` is the number of frames since blockstun was last left (-1: no open window).
    Returns (counts, ab_age). Mirrored bit-for-bit by `wire_cache.habit_events`."""
    c = list(counts)
    c[H_T] += 1
    if y > 0:
        c[H_AIR] += 1
    if ab_age >= 0:
        ab_age = ab_age + 1 if ab_age < HABIT_AB_WINDOW else -1
    if prev_act is not None and act != prev_act:
        jump = act in (6, 7, 8)
        if jump:
            c[H_JUMP] += 1
        elif act in (202, 203):
            c[H_AIRDASH] += 1
        elif act == 200:
            c[H_DASH_F] += 1
        elif act == 201:
            c[H_DASH_B] += 1
        elif 300 <= act < 400:
            c[H_MELEE] += 1
        elif 400 <= act < 500:
            c[H_BULLET] += 1
        elif 500 <= act < 600:
            c[H_SKILL] += 1
        elif 150 <= act <= 166:
            if not is_hit_state(prev_act):
                c[H_BLOCK] += 1
        elif is_hit_state(act):
            c[H_HIT] += 1
        if prev_act in (97, 98):
            if act in (197, 198):
                c[H_WAKE_ROLL] += 1
            elif act == 199:
                c[H_WAKE_STAY] += 1
        if 150 <= prev_act <= 166 and not 150 <= act <= 166:
            c[H_AB_END] += 1
            ab_age = 0
        if jump and ab_age >= 0:
            c[H_AB_JUMP] += 1
            ab_age = -1
    return tuple(c), ab_age


def habit_features(c) -> list:
    """The 13 v11 habit features from the 15 counters (`wire_cache.habit_features_np` is the
    vectorized twin; both do the same float64 arithmetic, so they agree to float32 rounding)."""
    m = c[H_T] / 3600.0
    k = HABIT_PRIOR_MINUTES
    p, s = HABIT_PRIORS, HABIT_RATE_SCALE

    def rate(x, name):
        return (x + p[name] * k) / (m + k) / s[name]

    def share(a, b, prior, n):
        return (a + prior * n) / (a + b + n)

    wakes = c[H_WAKE_ROLL] + c[H_WAKE_STAY]
    out = [
        min(m, 3.0) / 3.0,
        rate(c[H_JUMP], "jump"),
        rate(c[H_AIRDASH], "airdash"),
        share(c[H_AIR], c[H_T] - c[H_AIR], p["air"], HABIT_AIR_PRIOR_FRAMES),
        rate(c[H_DASH_F], "dash_f"),
        rate(c[H_DASH_B], "dash_b"),
        rate(c[H_MELEE], "melee"),
        rate(c[H_BULLET], "bullet"),
        rate(c[H_SKILL], "skill"),
        share(c[H_BLOCK], c[H_HIT], p["block"], HABIT_BLOCK_PRIOR_N),
        share(c[H_WAKE_ROLL], c[H_WAKE_STAY], p["wake"], HABIT_WAKE_PRIOR_N),
        min(wakes, 6) / 6.0,
        share(c[H_AB_JUMP], c[H_AB_END] - c[H_AB_JUMP], p["abj"], HABIT_ABJ_PRIOR_N) / HABIT_ABJ_SCALE,
    ]
    return [_clamp(v, 0.0, HABIT_FEATURE_MAX) for v in out]


def skill_card_slot_variant(card_id: int, character: int):
    """(slot, variant) a skill card equips. Engine rule, confirmed on 1773/1792 card uses that were
    followed by a skill action: card_id - 100 == variant * n_slots + slot (5 slots for Patchouli, else 4)."""
    if not 100 <= card_id < 200:
        return None
    from .skill_table import SKILL_SLOT_MOTION
    n_slots = len(SKILL_SLOT_MOTION.get(int(character), ())) or 4
    var, slot = divmod(card_id - 100, n_slots)
    return (slot, var) if var <= 2 else None


def used_front_card(prev_cards, cards):
    """Card id consumed between two consecutive hands (the front card is the one that gets used and
    the rest shift left), else None."""
    n_prev = sum(c != 65535 for c in prev_cards)
    n_cur = sum(c != 65535 for c in cards)
    if n_cur == n_prev - 1 and tuple(cards[:4]) == tuple(prev_cards[1:5]):
        return prev_cards[0]
    return None


def skill_slot_variant(a: int):
    """(slot, variant) of a skill action ID (500 + 20*slot + 5*variant + B/C/air offset), else None."""
    if 500 <= a < 600:
        slot, rem = divmod(a - 500, 20)
        var = rem // 5
        if slot < SKILL_SLOTS and var <= 2:
            return slot, var
    return None
OBJ_DIM_V8 = 18
INFER_ELO_DEFAULT = 2000.0

_EGO_DIR_MAP = {
    (0, 0): 0, (-1, 1): 1, (0, 1): 2, (1, 1): 3,
    (-1, 0): 4, (1, 0): 5, (-1, -1): 6, (0, -1): 7, (1, -1): 8,
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


# --- Exact 13 mutually-exclusive SokuLib Action.hpp visual combat-state predicates (zero overlap across 50..699) ---

def is_hitstun_chaseable(a: int) -> bool:
    return (50 <= a < 97) or (a == 100)


def is_knockdown(a: int) -> bool:
    return (97 <= a <= 105) and (a != 100)


def is_teching(a: int) -> bool:
    return (a in (180, 181)) or (197 <= a <= 199)


def is_crushed(a: int) -> bool:
    return a in (143, 145)


# --- v9 corrected predicates (SokuLib Action.hpp: 97/98 knocked down, 100 ACTION_GRABBED, 101..107 throw
#     victim follow-ups, 180/181 air tech (still hittable), 197..199 ground tech (invulnerable)) ---

def is_hitstun_v9(a: int) -> bool:
    return 50 <= a < 97


def is_knockdown_v9(a: int) -> bool:
    return 97 <= a <= 99


def is_grabbed(a: int) -> bool:
    return 100 <= a <= 107


def is_air_tech(a: int) -> bool:
    return a in (180, 181)


def is_ground_tech(a: int) -> bool:
    return 197 <= a <= 199


def is_air_guard(a: int) -> bool:
    return a == 158


def is_invulnerable_state(a: int) -> bool:
    """States where a follow-up attack cannot connect: lying down, being thrown, ground tech roll."""
    return is_knockdown_v9(a) or is_grabbed(a) or is_ground_tech(a)


def is_rightblock(a: int) -> bool:
    return 150 <= a <= 158


def is_wrongblock(a: int) -> bool:
    return 159 <= a <= 166


def is_blockstun(a: int) -> bool:
    return 150 <= a <= 166


def is_border_escape(a: int) -> bool:
    return 220 <= a <= 226


def is_hardland_dashrec(a: int) -> bool:
    return a in (204, 215)


def is_dash_fly(a: int) -> bool:
    return (200 <= a <= 214) and (a != 204)


def is_melee_atk(a: int) -> bool:
    return 300 <= a < 400


def is_bullet_atk(a: int) -> bool:
    return 400 <= a < 500


def is_skill_atk(a: int) -> bool:
    return 500 <= a < 600


def is_spell_atk(a: int) -> bool:
    return 600 <= a < 700


def is_can_act_move(a: int) -> bool:
    return (a < 50) or (200 <= a <= 214 and a != 204)


def is_in_hit_combo(a: int) -> bool:
    return (50 <= a <= 99) or (a == 100)


def is_recoverable_exit_state(a: int) -> bool:
    return (50 <= a <= 99) or (a in (100, 143, 145, 180, 181)) or (197 <= a <= 199)


def safe_spirit(s: int) -> int:
    """Clamp Wire v3 u16 negative spirit wraparound (e.g. 65531 = -5 during air-crush 145) cleanly to [0, 1000]."""
    v = int(s)
    return 0 if (v < 0 or v > 1000) else v


def is_sentinel_object(o) -> bool:
    """Drop Soku far-offscreen zero-hitbox helper objects whose pos stores timer/sentinel bits (±1e10).
    Preserves 100% of on-screen w==0, h==0, collision==0 projectile/laser telegraphs.
    """
    return o.w == 0 and o.h == 0 and (abs(o.x) > 3000.0 or abs(o.y) > 3000.0)


def _visual_state_flags(a: int, v9: bool = False) -> tuple[float, ...]:
    """13 mutually-exclusive semantic visual combat-state flags for action ID `a`.
    v9 narrows hitstun to 50..96 and knockdown to 97..99 (grab states get their own v9 dim)."""
    return (
        float(is_hitstun_v9(a) if v9 else is_hitstun_chaseable(a)),
        float(is_knockdown_v9(a) if v9 else is_knockdown(a)),
        float(is_teching(a)),
        float(is_crushed(a)),
        float(is_rightblock(a)),
        float(is_wrongblock(a)),
        float(is_border_escape(a)),
        float(is_hardland_dashrec(a)),
        float(is_dash_fly(a)),
        float(is_melee_atk(a)),
        float(is_bullet_atk(a)),
        float(is_skill_atk(a)),
        float(is_spell_atk(a)),
    )


# --- Checkpoint metadata helpers (single source of truth, re-exported in policy.py) ---

def checkpoint_feature_version(ck) -> int:
    version = ck["config"].get("feature_version")
    if type(version) is not int or version not in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
        raise ValueError("incompatible checkpoint feature_version")
    return version


def checkpoint_hold_durations(ck) -> tuple[int, ...]:
    fv = checkpoint_feature_version(ck)
    if fv >= 8:
        raw = ck["config"].get("hold_durations", HOLD_DURATIONS_V8)
        return tuple(int(x) for x in raw)
    if fv in (6, 7):
        raw = ck["config"].get("hold_durations", HOLD_DURATIONS_LEGACY)
        return tuple(int(x) for x in raw)
    return (1,)


def checkpoint_uses_prev_action(ck) -> bool:
    return checkpoint_feature_version(ck) in (5, 7)


def checkpoint_infer_elo(ck) -> float:
    val = ck.get("config", {}).get("infer_elo")
    if val is not None:
        fval = float(val)
        if math.isfinite(fval):
            return fval
    return INFER_ELO_DEFAULT


def checkpoint_opp_pred(ck) -> int:
    """Classes of the auxiliary opponent-prediction head (`config["opp_pred"]`); 0: the checkpoint has none."""
    spec = ck["config"].get("opp_pred")
    return int(spec["classes"]) if spec else 0


def checkpoint_v12(ck):
    """v12 settings of a checkpoint (d_ext, input_delay, hold_lock_px, ext, obj_dim, knowledge); {} below v12."""
    if checkpoint_feature_version(ck) < 12:
        return {}
    cfg = dict(ck["config"].get("v12") or {})
    cfg.setdefault("d_ext", 64)
    cfg.setdefault("input_delay", int(ck["config"].get("input_delay") or 0))
    # 2026-12-10 (user decision): the close-range distance rule is dropped for every checkpoint, including ones
    # saved with 220 px; per-frame decisions stay only while the opponent is in hitstun / guard crush.
    cfg["hold_lock_px"] = None
    cfg.setdefault("ext", True)
    cfg.setdefault("hold_lock", True)   # False: no per-frame decisions, the macro holds as in v8..v11
    cfg.setdefault("obj_dim", 24)       # object token width; 34 with the activation / knowledge / trigger dims
    cfg.setdefault("knowledge", None)   # game_knowledge.KNOWLEDGE_VERSION of the fixed game-knowledge inputs
    cfg.setdefault("rev", 1)            # structure revision (model_v12.V12_REV); 1 = before 2026-12-11
    return cfg


def net_from_checkpoint(ck):
    """An (untrained-weights) SokuActorCritic with the architecture of checkpoint `ck`."""
    fv = checkpoint_feature_version(ck)
    return SokuActorCritic(ck["config"]["d"], fv, checkpoint_opp_pred(ck), v12=checkpoint_v12(ck) or None)


# --- Causal Fair-View FrameTracker (zero previous-key leakage, replaces corrupted p.flight & dead opp.untech) ---

class FrameTrackerSnapshot(NamedTuple):
    me_action_age: int = 0
    opp_action_age: int = 0
    opp_hitstun_age: int = 0
    opp_frames_since_hit: int = 0
    me_flight_age: int = 0
    opp_flight_age: int = 0
    me_hitstop: float = 0.0
    me_action_onset: float = 0.0
    opp_action_onset: float = 0.0
    opp_dmg_edge: float = 0.0
    opp_spirit_edge: float = 0.0
    me_dmg_edge: float = 0.0
    skill_me: tuple = _NO_SKILLS
    skill_opp: tuple = _NO_SKILLS
    habit: tuple = _NO_HABIT
    habit12: tuple = NO_HABIT12


class FrameTracker:
    """Tracks causal fair-view action ages, combo/hitstun clocks, flight age, and zero-lag HUD edges across a round.
    Call `.update(view, side)` ONCE per tick before `features(..., tracker=tracker)`.
    For counterfactual probes (`audit_bc.py`), call `.peek(perturbed_view, side)` to get a non-mutating snapshot.
    """
    __slots__ = (
        "initialized",
        "prev_me_action", "prev_me_seq", "prev_me_pose", "prev_me_sub", "prev_me_hp", "prev_me_hits",
        "prev_opp_known", "prev_opp_action", "prev_opp_hp", "prev_opp_spirit",
        "me_action_age", "opp_action_age", "opp_hitstun_age", "opp_frames_since_hit",
        "me_flight_age", "opp_flight_age",
        "me_hitstop", "me_action_onset", "opp_action_onset",
        "opp_dmg_edge", "opp_spirit_edge", "me_dmg_edge",
        # Match-level skill state (v10). Survives reset(): rounds reset timing, not equipped skills.
        "skill_me", "skill_opp", "match_seq", "match_wins", "match_me_char", "match_opp_char",
        "prev_me_cards", "prev_opp_cards", "prev_round",
        # Opponent habit counters (v11): match-level like the skills. `habit_ab_age` is the short
        # "just left blockstun" window, which is round-level timing state.
        "habit", "habit_ab_age",
        # v12 habit state (match-level); only maintained when `v12` is set (v8..v11 trackers skip it).
        "habit12", "v12",
    )

    def __init__(self, v12=False):
        self.v12 = bool(v12)
        self.reset(match=True)

    def inherit_match(self, other: "FrameTracker"):
        """Carry the match-level state (equipped skills, opponent habit counters) over from a
        previous tracker of the same match."""
        self.skill_me, self.skill_opp = other.skill_me, other.skill_opp
        self.habit = other.habit
        self.habit12 = other.habit12
        self.v12 = other.v12
        self.match_seq, self.match_wins = other.match_seq, other.match_wins
        # prev_*_cards / prev_round stay None: hands are never compared across a round reset
        self.match_me_char, self.match_opp_char = other.match_me_char, other.match_opp_char

    def reset(self, match: bool = False):
        """Round reset. `match=True` also forgets the equipped skills and the opponent habit counters
        (a new match is otherwise detected automatically in update(): frame counter restarts, win
        count drops, or a fighter changes)."""
        if match:
            self.skill_me = self.skill_opp = _NO_SKILLS
            self.habit = _NO_HABIT
            self.habit12 = NO_HABIT12
            self.match_seq = self.match_wins = self.match_me_char = self.match_opp_char = None
        self.habit_ab_age = -1
        # Hands are only compared between consecutive frames of one round.
        self.prev_me_cards = self.prev_opp_cards = self.prev_round = None
        self.initialized = False
        self.prev_me_action = -1
        self.prev_me_seq = -1
        self.prev_me_pose = -1
        self.prev_me_sub = -1
        self.prev_me_hp = 10000
        self.prev_me_hits = 0
        self.prev_opp_known = False
        self.prev_opp_action = -1
        self.prev_opp_hp = 10000
        self.prev_opp_spirit = 1000
        self.me_action_age = 0
        self.opp_action_age = 0
        self.opp_hitstun_age = 0
        self.opp_frames_since_hit = 0
        self.me_flight_age = 0
        self.opp_flight_age = 0
        self.me_hitstop = 0.0
        self.me_action_onset = 0.0
        self.opp_action_onset = 0.0
        self.opp_dmg_edge = 0.0
        self.opp_spirit_edge = 0.0
        self.me_dmg_edge = 0.0

    def snapshot(self) -> FrameTrackerSnapshot:
        return FrameTrackerSnapshot(
            self.me_action_age, self.opp_action_age, self.opp_hitstun_age,
            self.opp_frames_since_hit, self.me_flight_age, self.opp_flight_age,
            self.me_hitstop, self.me_action_onset, self.opp_action_onset,
            self.opp_dmg_edge, self.opp_spirit_edge, self.me_dmg_edge,
            self.skill_me, self.skill_opp, self.habit, self.habit12,
        )

    def _is_new_match(self, view, side: int) -> bool:
        return (
            (self.match_seq is not None and view.seq < self.match_seq)
            or (self.match_wins is not None and view.p1_wins + view.p2_wins < self.match_wins)
            or (self.match_me_char is not None and view.players[side].character != self.match_me_char)
        )

    def _habit_next(self, view, side: int):
        """Opponent habit counters and after-block window age after seeing `view` (pure).
        Counts what this tracker is shown: with a delayed fair view that is the lagged opponent,
        gated by the view's own (current) match_state."""
        opp = view.players[1 - side]
        known = opp.face != 0
        fresh = self._is_new_match(view, side) or (
            known and self.match_opp_char is not None and opp.character != self.match_opp_char
        )
        counts = _NO_HABIT if fresh else self.habit
        if view.match_state != 2 or not known:
            return counts, -1
        prev = self.prev_opp_action if (self.prev_opp_known and not fresh) else None
        return habit_step(counts, -1 if fresh else self.habit_ab_age, prev, opp.action, opp.y)

    def _habit12_next(self, view, side):
        """v12 habit state after seeing `view` (pure); same match / visibility rules as `_habit_next`."""
        from .model_v12 import habit12_step
        opp = view.players[1 - side]
        known = opp.face != 0
        fresh = self._is_new_match(view, side) or (
            known and self.match_opp_char is not None and opp.character != self.match_opp_char
        )
        state = NO_HABIT12 if fresh else self.habit12
        prev = self.prev_opp_action if (self.prev_opp_known and not fresh) else None
        return habit12_step(state, prev, opp.action, opp.y, view.match_state == 2 and known)

    def _skills_next(self, view, side: int):
        """Equipped skill variant per slot after seeing `view` (pure). Two engine facts feed it:
        a skill card leaving the front of the hand equips its (slot, variant) -- 14.5% of card uses
        show no skill action at all (e.g. used airborne) -- and any skill action seen in a slot shows
        what is equipped there (it has the final say)."""
        me, opp = view.players[side], view.players[1 - side]
        wins = view.p1_wins + view.p2_wins
        new_match = self._is_new_match(view, side)
        sm, so = (_NO_SKILLS, _NO_SKILLS) if new_match else (self.skill_me, self.skill_opp)
        consecutive = (
            not new_match
            and self.match_seq is not None and view.seq == self.match_seq + 1
            and wins == self.match_wins and view.current_round == self.prev_round
        )

        def apply(state, sv):
            return state if sv is None or state[sv[0]] == sv[1] else state[:sv[0]] + (sv[1],) + state[sv[0] + 1:]

        if consecutive and self.prev_me_cards is not None:
            used = used_front_card(self.prev_me_cards, me.cards)
            if used is not None:
                sm = apply(sm, skill_card_slot_variant(used, me.character))
        sm = apply(sm, skill_slot_variant(me.action))
        if opp.face != 0:
            if not new_match and self.match_opp_char is not None and opp.character != self.match_opp_char:
                so = _NO_SKILLS
            if consecutive and self.prev_opp_cards is not None:
                used = used_front_card(self.prev_opp_cards, opp.cards)
                if used is not None:
                    so = apply(so, skill_card_slot_variant(used, opp.character))
            so = apply(so, skill_slot_variant(opp.action))
        return sm, so

    def _compute_next(self, view, side: int) -> FrameTrackerSnapshot:
        return self._compute_full(view, side)[0]

    def _compute_full(self, view, side: int):
        """(snapshot after `view`, after-block window age) without mutating anything."""
        skill_me, skill_opp = self._skills_next(view, side)
        habit, ab_age = self._habit_next(view, side)
        snap = self._compute_timing(view, side)._replace(skill_me=skill_me, skill_opp=skill_opp, habit=habit)
        if self.v12:
            snap = snap._replace(habit12=self._habit12_next(view, side))
        return snap, ab_age

    def _compute_timing(self, view, side: int) -> FrameTrackerSnapshot:
        me, opp = view.players[side], view.players[1 - side]
        opp_known = (opp.face != 0)
        opp_sp = safe_spirit(opp.spirit)
        if not self.initialized:
            me_age = 1
            opp_age = 1 if opp_known else 0
            opp_hs_age = 1 if (opp_known and is_hitstun_chaseable(opp.action)) else 0
            opp_fsh = 0
            me_fl = 1 if (208 <= me.action <= 214) else 0
            opp_fl = 1 if (opp_known and 208 <= opp.action <= 214) else 0
            return FrameTrackerSnapshot(me_age, opp_age, opp_hs_age, opp_fsh, me_fl, opp_fl,
                                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        me_same = (me.action == self.prev_me_action)
        me_age = (self.me_action_age + 1) if me_same else 1
        me_onset = 0.0 if me_same else 1.0
        me_hitstop = float(
            me.action >= 50
            and me_same
            and me.sequence == self.prev_me_seq
            and me.pose == self.prev_me_pose
            and me.sub == self.prev_me_sub
        )
        me_fl = (self.me_flight_age + 1) if (208 <= me.action <= 214) else 0
        me_dmg = float(me.hp < self.prev_me_hp)

        if opp_known:
            opp_same = self.prev_opp_known and (opp.action == self.prev_opp_action)
            opp_age = (self.opp_action_age + 1) if opp_same else 1
            opp_onset = float(self.prev_opp_known and not opp_same)
            opp_hs_age = (self.opp_hitstun_age + 1) if is_hitstun_chaseable(opp.action) else 0
            opp_fl = (self.opp_flight_age + 1) if (208 <= opp.action <= 214) else 0
            opp_dmg = float(opp.hp < self.prev_opp_hp)
            opp_sp_edge = float(opp_sp < self.prev_opp_spirit)
        else:
            opp_age = 0
            opp_onset = 0.0
            opp_hs_age = 0
            opp_fl = 0
            opp_dmg = 0.0
            opp_sp_edge = 0.0

        if me.hits <= 0:
            opp_fsh = 0
        elif me.hits > self.prev_me_hits:
            opp_fsh = 0
        else:
            opp_fsh = self.opp_frames_since_hit + 1

        return FrameTrackerSnapshot(
            me_age, opp_age, opp_hs_age, opp_fsh, me_fl, opp_fl,
            me_hitstop, me_onset, opp_onset, opp_dmg, opp_sp_edge, me_dmg,
        )

    def peek(self, view, side: int) -> FrameTrackerSnapshot:
        """Compute causal snapshot for `view` relative to prior state WITHOUT mutating tracker state."""
        return self._compute_next(view, side)

    def update(self, view, side: int) -> FrameTrackerSnapshot:
        """Advance causal tracker state by one fair observation `view` and return its snapshot."""
        snap, self.habit_ab_age = self._compute_full(view, side)
        me, opp = view.players[side], view.players[1 - side]
        self.initialized = True
        self.prev_me_action = me.action
        self.prev_me_seq = me.sequence
        self.prev_me_pose = me.pose
        self.prev_me_sub = me.sub
        self.prev_me_hp = me.hp
        self.prev_me_hits = me.hits
        self.prev_opp_known = (opp.face != 0)
        self.prev_opp_action = opp.action
        self.prev_opp_hp = opp.hp
        self.prev_opp_spirit = safe_spirit(opp.spirit)
        (
            self.me_action_age, self.opp_action_age, self.opp_hitstun_age,
            self.opp_frames_since_hit, self.me_flight_age, self.opp_flight_age,
            self.me_hitstop, self.me_action_onset, self.opp_action_onset,
            self.opp_dmg_edge, self.opp_spirit_edge, self.me_dmg_edge,
            self.skill_me, self.skill_opp, self.habit, self.habit12,
        ) = snap
        self.match_seq = view.seq
        self.match_wins = view.p1_wins + view.p2_wins
        self.match_me_char = me.character
        self.prev_round = view.current_round
        self.prev_me_cards = tuple(me.cards)
        if opp.face != 0:
            self.match_opp_char = opp.character
            self.prev_opp_cards = tuple(opp.cards)
        else:
            self.prev_opp_cards = None
        return snap


# --- Legacy v5/v7 prev_action helpers (retained for backward compatibility with fv in (5, 7)) ---

def prev_action_vector(prev_dir=None, prev_btns=0, dir_hold=0, btn_hold=0, *, device="cpu", dtype=torch.float32):
    """17-dim ego-relative self-action continuity vector for legacy v5/v7 GRU (never used in v8)."""
    v = torch.zeros((1, PREV_ACTION_DIM), dtype=dtype, device=device)
    if prev_dir is not None and 0 <= prev_dir < 9:
        v[0, prev_dir] = 1.0
    for j in range(6):
        if (prev_btns >> j) & 1:
            v[0, 9 + j] = 1.0
    v[0, 15] = min(max(int(dir_hold), 0), 15) / 15.0
    v[0, 16] = min(max(int(btn_hold), 0), 15) / 15.0
    return v


class ActionHistory:
    """Tracks the agent's own previous ego-relative action and hold age across a round (legacy v5/v7 only)."""
    __slots__ = ("prev_dir", "prev_btns", "dir_hold", "btn_hold")

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev_dir = None
        self.prev_btns = 0
        self.dir_hold = 0
        self.btn_hold = 0

    def vector(self, *, device="cpu", dtype=torch.float32):
        return prev_action_vector(self.prev_dir, self.prev_btns, self.dir_hold, self.btn_hold,
                                  device=device, dtype=dtype)

    def update(self, ego_dir, btns):
        ego_dir = int(ego_dir)
        btns = int(btns)
        self.dir_hold = (self.dir_hold + 1) if self.prev_dir == ego_dir else 1
        self.btn_hold = (self.btn_hold + 1) if (btns and self.prev_btns == btns) else int(bool(btns))
        self.prev_dir = ego_dir
        self.prev_btns = btns

    def update_world(self, keys, face):
        """Update history from actual executed world keys (kx, ky, buttons) and fighter facing."""
        kx, ky, btns = keys
        ego = 1 if face >= 0 else -1
        d_idx = _EGO_DIR_MAP.get((int(kx) * ego, int(ky)), 0)
        self.update(d_idx, int(btns))


def upgrade_v4_to_v5(ck):
    """Zero-shock warm-start from a v4 checkpoint to v5 (identical outputs before update 1)."""
    cfg = dict(ck["config"])
    ver = cfg.get("feature_version")
    if ver == 5:
        return ck
    if ver != 4:
        raise ValueError(f"upgrade_v4_to_v5 requires feature_version=4, got {ver!r}")
    sd = {k: v.clone() for k, v in ck["model_state_dict"].items()}
    w = sd["gru.weight_ih"]
    d = cfg["d"]
    if w.shape != (3 * d, d + 10):
        raise ValueError(f"unexpected v4 gru.weight_ih shape: {tuple(w.shape)}")
    sd["gru.weight_ih"] = torch.cat((w, w.new_zeros((3 * d, PREV_ACTION_DIM))), dim=1)
    sd["action_continuity.weight"] = w.new_zeros((15, PREV_ACTION_DIM))
    cfg["feature_version"] = 5
    return {"config": cfg, "model_state_dict": sd}


def upgrade_v4_to_v6(ck):
    """Warm-start a v6 hold-head model from a v4 checkpoint with zeroed hold head."""
    cfg = dict(ck["config"])
    ver = cfg.get("feature_version")
    if ver == 6:
        return ck
    if ver != 4:
        raise ValueError(f"upgrade_v4_to_v6 requires feature_version=4, got {ver!r}")
    sd = {k: v.clone() for k, v in ck["model_state_dict"].items()}
    d = cfg["d"]
    w = sd["direction.weight"]
    sd["hold.weight"] = w.new_zeros((4, d))
    sd["hold.bias"] = w.new_zeros((4,))
    cfg["feature_version"] = 6
    cfg["has_hold"] = True
    return {"config": cfg, "model_state_dict": sd}


def upgrade_v8_family(ck, target: int):
    """Warm-start a newer v8-family model (v9, v10, v11) from an older one: the new numeric dims are
    inserted after the old numeric block with zero input weights in both encoders, so the upgraded
    net is unchanged on everything it already knew."""
    cfg = dict(ck["config"])
    ver = cfg.get("feature_version")
    if ver == target:
        return ck
    if ver not in V8_FAMILY or target not in V8_FAMILY or ver > target:
        raise ValueError(f"cannot upgrade feature_version {ver!r} to {target!r}")
    n_old, n_new = NUM_NUMERIC_BY_VERSION[ver], NUM_NUMERIC_BY_VERSION[target]
    sd = {k: v.clone() for k, v in ck["model_state_dict"].items()}
    for enc in ("actor", "critic"):
        key = f"{enc}.query.0.weight"
        w = sd[key]
        if w.shape[1] != n_old + 80:
            raise ValueError(f"{key} has in_dim {w.shape[1]}, expected {n_old + 80}")
        sd[key] = torch.cat((w[:, :n_old], w.new_zeros((w.shape[0], n_new - n_old)), w[:, n_old:]), dim=1)
    cfg["feature_version"] = target
    cfg["upgraded_from_feature_version"] = ver
    return {"config": cfg, "model_state_dict": sd}


def upgrade_v8_to_v9(ck):
    """Warm-start a v9 model from a v8 checkpoint: the 10 new numeric dims are inserted after numeric[133]
    with zero input weights in both encoders, so the upgraded net reproduces v8 outputs exactly on the
    shared dims. Other config (hold durations, infer_elo, intent weights) carries over unchanged.
    """
    cfg = dict(ck["config"])
    ver = cfg.get("feature_version")
    if ver == 9:
        return ck
    if ver != 8:
        raise ValueError(f"upgrade_v8_to_v9 requires feature_version=8, got {ver!r}")
    extra = NUM_NUMERIC_V9 - NUM_NUMERIC_V8
    sd = {k: v.clone() for k, v in ck["model_state_dict"].items()}
    for enc in ("actor", "critic"):
        key = f"{enc}.query.0.weight"
        w = sd[key]
        if w.shape[1] != QUERY_DIM_V8:
            raise ValueError(f"{key} has in_dim {w.shape[1]}, expected {QUERY_DIM_V8}")
        sd[key] = torch.cat(
            (w[:, :NUM_NUMERIC_V8], w.new_zeros((w.shape[0], extra)), w[:, NUM_NUMERIC_V8:]), dim=1
        )
    cfg["feature_version"] = 9
    cfg["upgraded_from_feature_version"] = 8
    return {"config": cfg, "model_state_dict": sd}


def human_policy_logits(heads, intent_loss_weights):
    """Undo the intent CE sampling-prior shift before sampling or computing KL.
    Direction, button, and optional hold logits are unchanged; temperatures are a caller decision.
    """
    d, b, i, *rest = heads
    weights = torch.as_tensor(intent_loss_weights, device=i.device, dtype=i.dtype)
    return (d, b, i - weights.log(), *rest)


def device():
    """Probe the actual training operators, not just a vendor string."""
    import warnings
    candidates = []
    if getattr(torch.version, "hip", None) and torch.cuda.is_available():
        candidates.append(torch.device("cuda"))  # ROCm API name, not an NVIDIA wheel
    try:
        import torch_directml
    except (ImportError, OSError):
        torch_directml = None
    if torch_directml is not None:
        try:
            if torch_directml.is_available():
                candidates.append(torch_directml.device())
        except (OSError, RuntimeError) as exc:
            warnings.warn(f"DirectML initialization failed: {exc}", RuntimeWarning)
    from .protocol import Frame, Fighter
    for dev in candidates:
        try:
            with torch.random.fork_rng(devices=[]), torch.enable_grad():
                probe = SokuActorCritic(d=16).to(dev)
                s = features(Frame(0, 0, (Fighter(), Fighter())), 0, dev)
                heads, v, _ = probe(s, s, torch.tensor([1500], device=dev), torch.tensor([0], device=dev))
                (sum(t.mean() for t in heads) + v.mean()).backward()
            return dev
        except (RuntimeError, NotImplementedError, OSError) as exc:
            warnings.warn(f"{dev} unsupported in this PyTorch build: {exc}", RuntimeWarning)
    return torch.device("cpu")


def _features_v8(frame, side, dev, tracker=None, v9=False, v10=False, v11=False):
    """Phase 9 (v8) ego-centric, left/right-equivariant features:
    - 134 strictly bounded numeric dims (max |v| <= 5.0), ZERO previous-key leakage
    - 18 strictly bounded object dims (sentinel offscreen w=h=0 objects dropped, ego-frame vx, vertically-gated ETA)
    - 13 mutually-exclusive visual combat-state flags per fighter (separates crush 143/145, KD 97..105, tech 180/181/197..199, right/wrong block 150..166, BE 220..226)
    - Public HUD opp.cards features (10 dims) + char-scoped card embeddings for both fighters
    - Causal FrameTracker timing (action ages, hitstun age, frames_since_hit, flight_age replacing corrupted p.flight, hitstop & HUD edges)
    """
    me, opp = frame.players[side], frame.players[1 - side]
    ego = 1.0 if me.face >= 0 else -1.0
    opp_known = 1.0 if opp.face != 0 else 0.0
    opp_ego = 1.0 if opp.face >= 0 else -1.0
    dx_world = opp.x - me.x
    dy_world = opp.y - me.y
    rel_dx = (dx_world * ego / 1280.0) * opp_known
    rel_dy = (dy_world / 1000.0) * opp_known
    abs_dx = (abs(dx_world) / 1280.0) * opp_known
    dist = (math.hypot(dx_world, dy_world) / 1280.0) * opp_known
    me_front = ((1240.0 - me.x) if ego > 0 else (me.x - 40.0)) / 1200.0
    me_back = ((me.x - 40.0) if ego > 0 else (1240.0 - me.x)) / 1200.0
    opp_front = (((1240.0 - opp.x) if opp_ego > 0 else (opp.x - 40.0)) / 1200.0) * opp_known
    opp_back = (((opp.x - 40.0) if opp_ego > 0 else (1240.0 - opp.x)) / 1200.0) * opp_known
    opp_facing_me = (1.0 if opp.face == -int(ego) else -1.0) * opp_known
    me_wins = (frame.p1_wins if side == 0 else frame.p2_wins) / 2.0
    opp_wins = (frame.p2_wins if side == 0 else frame.p1_wins) / 2.0

    # Read causal FrameTracker snapshot (never mutates tracker; defaults to zeros if tracker is None)
    if tracker is None:
        snap = FrameTrackerSnapshot()
    elif isinstance(tracker, FrameTrackerSnapshot):
        snap = tracker
    else:
        snap = tracker.snapshot()

    # 18-dim ego-centric object features + summary threat scalars
    objects = []
    max_eta_urgency = 0.0
    enemy_threat_cnt = 0
    for o in frame.objects:
        if is_sentinel_object(o):
            continue
        odx = (o.x - me.x) * ego
        ody = o.y - me.y
        odist = math.hypot(odx, ody)
        is_own = (o.owner == side)
        has_hitbox = (o.w > 0.0 and o.h > 0.0)
        is_live_threat = (not is_own) and has_hitbox and (o.collision == 0)
        is_resolved = o.collision in (1, 2, 4, 6, 8)
        close_box = (not is_own) and (o.collision == 0) and (abs(odx) < 250.0 and abs(ody) < 200.0)
        # Convert owner-facing o.vx into me's ego frame (92.8% exact; note 7.2% post-turnaround spawn-face caveat)
        o_vx_ego = o.vx if is_own else (o.vx * (-opp_facing_me) if opp_known > 0.0 else -o.vx)
        rel_vx_obj = o_vx_ego - me.vx
        rel_vy_obj = o.vy - me.vy
        closing_speed = -(odx * rel_vx_obj + ody * rel_vy_obj) / max(odist, 1.0)
        if (not is_own) and (o.collision == 0) and (abs(ody) < 220.0) and (closing_speed > 1.0):
            half_diag = 0.5 * math.hypot(min(max(o.w, 0.0), 640.0), min(max(o.h, 0.0), 640.0))
            eta_frames = max(0.0, odist - half_diag) / closing_speed
            imminent_eta = max(0.0, 1.0 - min(eta_frames, 30.0) / 30.0)
        else:
            imminent_eta = 0.0
        if is_live_threat:
            if imminent_eta > max_eta_urgency:
                max_eta_urgency = imminent_eta
            if abs(odx) < 350.0 and abs(ody) < 250.0:
                enemy_threat_cnt += 1
        objects.append([
            _clamp(odx / 1280.0, -2.0, 2.0),
            _clamp(ody / 1000.0, -2.0, 2.0),
            _clamp(odist / 1280.0, 0.0, 3.0),
            float(close_box),
            _clamp(o_vx_ego / 32.0, -3.0, 3.0),
            _clamp(o.vy / 32.0, -3.0, 3.0),
            _clamp(o.w / 128.0, 0.0, 5.0),
            _clamp(o.h / 128.0, 0.0, 5.0),
            float(is_own),
            float(bool(o.alive)),
            float(bool(o.graze)),
            _clamp(o.collision / 8.0, 0.0, 2.0),
            _clamp(min(max(o.graze_count, 0), 8) / 8.0, 0.0, 1.0),
            float(has_hitbox),
            float(is_live_threat),
            float(is_resolved),
            _clamp(closing_speed / 32.0, -2.0, 2.0),
            imminent_eta,
        ])

    # [0..13] 14 base relative geometry & match context
    numeric = [
        opp_known,
        _clamp(rel_dx, -2.0, 2.0),
        _clamp(rel_dy, -2.0, 2.0),
        _clamp(abs_dx, 0.0, 2.0),
        _clamp(dist, 0.0, 3.0),
        _clamp(me_front, -1.0, 2.0),
        _clamp(me_back, -1.0, 2.0),
        _clamp(opp_front, -1.0, 2.0),
        _clamp(opp_back, -1.0, 2.0),
        opp_facing_me,
        _clamp((me.hp - opp.hp) / 10000.0, -1.5, 1.5),
        _clamp(frame.weather_counter / 1000.0, 0.0, 2.0),
        _clamp(me_wins, 0.0, 1.5),
        _clamp(opp_wins, 0.0, 1.5),
    ]

    # [14..61] 48 per-fighter clamped physics (24 x 2; replaces corrupted p.flight with causal flight_age)
    opp_vx_ego = opp.vx * (-opp_facing_me) * opp_known
    me_sp = safe_spirit(me.spirit)
    opp_sp = safe_spirit(opp.spirit)
    for is_me, p, sp, fl_age in (
        (True, me, me_sp, snap.me_flight_age),
        (False, opp, opp_sp, snap.opp_flight_age),
    ):
        max_sp = safe_spirit(p.max_spirit) if p.max_spirit <= 1000 else 1000
        vx_ego = p.vx if is_me else opp_vx_ego
        if v9:
            # v9 exposes the (delay-lagged) opponent untech: it is the only signal for "can the combo continue".
            p_untech = (_clamp(p.untech, 0.0, 180.0) / 120.0) * float(is_hitstun_v9(p.action))
        else:
            # v8 never saw opponent untech (Delay used to zero it); keep that exactly for v8 checkpoints.
            p_untech = 0.0 if not is_me else (_clamp(p.untech, 0.0, 180.0) / 120.0) * float(is_hitstun_chaseable(p.action))
        numeric += [
            _clamp(p.y / 1000.0, -0.5, 2.5),
            _clamp(vx_ego / 32.0, -3.0, 3.0),
            _clamp(p.vy / 32.0, -3.0, 3.0),
            _clamp(p.character / 32.0, 0.0, 1.0),
            _clamp(p.hp / 10000.0, 0.0, 1.5),
            sp / 1000.0,
            _clamp(p.limit / 100.0, 0.0, 2.0),
            p_untech,
            _clamp(p.air / 4.0, 0.0, 2.0),
            _clamp(fl_age / 120.0, 0.0, 1.5),
            _clamp(p.sequence / 16.0, 0.0, 2.0),
            _clamp(p.pose / 32.0, 0.0, 2.0),
            _clamp(p.sub / 32.0, 0.0, 2.0),
            _clamp(p.hits / 32.0, 0.0, 3.0),
            _clamp(p.damage / 10000.0, 0.0, 2.0),
            float(bool(p.graze_frame)),
            _clamp(min(max(p.graze_timer, 0), 10) / 10.0, 0.0, 1.0),
            float(p.y == 0),
            (sp // 200) / 5.0,
            float(sp >= 200),
            _clamp(max(0, 1000 - max_sp) / 1000.0, 0.0, 1.0),
            _clamp(p.spirit_regen_delay / 120.0, 0.0, 1.5),
            _clamp(p.time_with_broken_orb / 1500.0, 0.0, 1.5),
            _clamp(p.ground_dash_count / 2.0, 0.0, 2.0),
        ]

    # [62..91] 30 per-fighter flags (63..77 are all opp_known-masked so legacy opp-unknown checks stay 0)
    me_cornered = float(me.x < 220.0 or me.x > 1060.0)
    opp_cornered = float(opp.x < 220.0 or opp.x > 1060.0) * opp_known
    opp_states = _visual_state_flags(opp.action, v9)
    me_states = _visual_state_flags(me.action, v9)
    numeric.append(me_cornered)
    numeric.append(opp_cornered)
    numeric.append(float(opp_sp < 200) * opp_known)
    numeric.extend(v * opp_known for v in opp_states)
    numeric.append(float(me_sp < 200))
    numeric.extend(me_states)

    # [92..102] 11 global combat scalars
    closing_sign = 1.0 if rel_dx >= 0.0 else -1.0
    closing_vx = _clamp(((me.vx - opp_vx_ego) * closing_sign) / 32.0, -3.0, 3.0) * opp_known
    opp_melee_threat = float(
        opp_known > 0.0 and is_melee_atk(opp.action) and abs(dx_world) < 280.0 and abs(dy_world) < 180.0
    )
    if v9:
        opp_untech_open = bool(is_hitstun_v9(opp.action) and opp.untech > 0)
        opp_follow_up_open = float(
            opp_known > 0.0
            and (is_crushed(opp.action) or (opp_untech_open and opp.limit < 100) or is_hardland_dashrec(opp.action))
        )
    else:
        opp_follow_up_open = float(
            opp_known > 0.0
            and (
                is_crushed(opp.action)
                or (is_hitstun_chaseable(opp.action) and opp.limit < 100)
                or is_hardland_dashrec(opp.action)
            )
        )
    numeric += [
        closing_vx,
        float(me.hits > 0),
        float(opp.hits > 0) * opp_known,
        float(is_can_act_move(me.action)),
        float(is_can_act_move(opp.action)) * opp_known,
        opp_melee_threat,
        max_eta_urgency,
        min(enemy_threat_cnt, 8) / 8.0,
        float(opp.limit >= 80) * opp_known,
        float(opp.limit >= 100) * opp_known,
        opp_follow_up_open,
    ]

    # [103..123] 21 public HUD card features (11 me + 10 opp)
    me_hand_frac = sum(0 <= c < 65535 for c in me.cards) / 5.0
    opp_hand_frac = (sum(0 <= c < 65535 for c in opp.cards) / 5.0) * opp_known
    opp_card_feats = hand_card_features(opp.character, opp.cards)
    numeric += [
        me_hand_frac,
        float(me_sp < 400),
        *hand_card_features(me.character, me.cards),
        opp_hand_frac,
        *(v * opp_known for v in opp_card_feats),
    ]

    # [124..133] 10 FrameTracker causal timing features
    numeric += [
        _clamp(snap.me_action_age / 60.0, 0.0, 1.0),
        _clamp(snap.opp_action_age / 60.0, 0.0, 1.0) * opp_known,
        _clamp(snap.opp_hitstun_age / 120.0, 0.0, 1.0) * opp_known,
        _clamp(snap.opp_frames_since_hit / 60.0, 0.0, 1.0),
        snap.me_hitstop,
        snap.me_action_onset,
        snap.opp_action_onset * opp_known,
        snap.opp_dmg_edge * opp_known,
        snap.opp_spirit_edge * opp_known,
        snap.me_dmg_edge,
    ]

    if v9:
        # [134..143] 10 v9 state dims
        oa, ma = opp.action, me.action
        numeric += [
            float(is_grabbed(oa)) * opp_known,
            float(is_air_tech(oa)) * opp_known,
            float(is_ground_tech(oa)) * opp_known,
            float(is_air_guard(oa)) * opp_known,
            float(is_invulnerable_state(oa)) * opp_known,
            float(opp_untech_open) * opp_known,
            (_clamp(opp.untech, 0.0, 60.0) / 60.0) * float(is_hitstun_v9(oa)) * opp_known,
            float(is_grabbed(ma)),
            float(is_air_tech(ma)),
            float(is_ground_tech(ma)),
        ]

    if v10:
        # [144..163] equipped skill variant per slot: me alt1/alt2 x5, then opponent alt1/alt2 x5.
        # Match-level knowledge (seen when the card was used), so it is not opp_known-masked.
        for skills in (snap.skill_me, snap.skill_opp):
            for var in skills:
                numeric.append(float(var == 1))
                numeric.append(float(var == 2))

    if v11:
        # [164..176] opponent habit block: how the opponent has played so far in this match.
        # Match-level knowledge like the skill dims, so it is not opp_known-masked either.
        numeric += habit_features(snap.habit)

    def tensor(x, dtype):
        return torch.tensor(x, dtype=dtype, device=dev).unsqueeze(0)

    card_ids = [char_scoped_card_id(me.character, x) for x in me.cards]
    card_ids += ([char_scoped_card_id(opp.character, x) for x in opp.cards] if opp_known > 0.0 else [0] * 5)
    return (
        tensor(numeric, torch.float32),
        tensor([me.action, opp.action if opp_known > 0.0 else 0], torch.long),
        tensor(card_ids, torch.long),
        tensor([frame.weather, frame.displayed_weather], torch.long),
        tensor(objects, torch.float32).reshape(1, -1, OBJ_DIM_V8),
    )


def features(frame, side, dev, version=FEATURE_VERSION, tracker=None, ext=None, pending=None, input_delay=0,
             knowledge_version=None):
    """Ego-centric, left/right-equivariant features with ZERO previous-key leakage.
    v12 only: `ext` (protocol.Ext of the same frame or None), `pending` / `input_delay`, `knowledge_version` (the
    game-knowledge tables of the model, net.knowledge; None = current) (model_v12)."""
    if version == 12:
        from .model_v12 import features_v12
        return features_v12(frame, side, dev, tracker=tracker, ext=ext, pending=pending, input_delay=input_delay,
                            knowledge_version=knowledge_version)
    if version in V8_FAMILY:
        return _features_v8(
            frame, side, dev, tracker=tracker, v9=(version >= 9), v10=(version >= 10), v11=(version >= 11)
        )
    me, opp = frame.players[side], frame.players[1 - side]
    ego = 1.0 if me.face >= 0 else -1.0
    opp_known = 1.0 if opp.face != 0 else 0.0
    opp_ego = 1.0 if opp.face >= 0 else -1.0
    dx_world = opp.x - me.x
    dy_world = opp.y - me.y
    rel_dx = (dx_world * ego / 1280.0) * opp_known
    rel_dy = (dy_world / 1000.0) * opp_known
    abs_dx = (abs(dx_world) / 1280.0) * opp_known
    dist = (math.hypot(dx_world, dy_world) / 1280.0) * opp_known
    me_front = ((1240.0 - me.x) if ego > 0 else (me.x - 40.0)) / 1200.0
    me_back = ((me.x - 40.0) if ego > 0 else (1240.0 - me.x)) / 1200.0
    opp_front = (((1240.0 - opp.x) if opp_ego > 0 else (opp.x - 40.0)) / 1200.0) * opp_known
    opp_back = (((opp.x - 40.0) if opp_ego > 0 else (1240.0 - opp.x)) / 1200.0) * opp_known
    opp_facing_me = (1.0 if opp.face == -int(ego) else -1.0) * opp_known
    me_wins = (frame.p1_wins if side == 0 else frame.p2_wins) / 2.0
    opp_wins = (frame.p2_wins if side == 0 else frame.p1_wins) / 2.0

    # 14 explicit relative geometry & match-context features
    numeric = [
        opp_known, rel_dx, rel_dy, abs_dx, dist,
        me_front, me_back, opp_front, opp_back, opp_facing_me,
        (me.hp - opp.hp) / 10000.0, frame.weather_counter / 1000.0, me_wins, opp_wins,
    ]
    # 24 per-fighter physics/state features (strictly NO kx/ky/buttons!)
    for p in (me, opp):
        # Legacy models never saw opponent untech (Delay zeroed it); keep it zero for them.
        unt = p.untech if p is me else 0
        numeric += [
            p.y / 1000.0, p.vx / 32.0, p.vy / 32.0, p.character / 32.0, p.hp / 10000.0,
            p.spirit / 1000.0, p.limit / 100.0, unt / 120.0, p.air / 4.0, p.flight / 120.0,
            p.sequence / 16.0, p.pose / 32.0, p.sub / 16.0, p.hits / 32.0, p.damage / 10000.0,
            float(p.graze_frame), min(p.graze_timer, 10) / 10.0,
            float(p.y == 0), (p.spirit // 200) / 5, float(p.spirit >= 200),
            max(0, 1000 - p.max_spirit) / 1000, p.spirit_regen_delay / 120,
            p.time_with_broken_orb / 300, p.ground_dash_count / 2,
        ]
    if version in (4, 5, 6, 7):
        def stun(p):
            return (50 <= p.action < 97, 97 <= p.action <= 105 or 197 <= p.action <= 199, 143 <= p.action < 170)
        numeric += [
            float(me.x < 220 or me.x > 1060), float(opp.x < 220 or opp.x > 1060) * opp_known,
            *map(float, stun(me)), *(v * opp_known for v in stun(opp)),
            float(me.action >= 300), float(opp.action >= 300) * opp_known,
            sum(0 <= c < 65535 for c in me.cards) / 5., float(me.spirit < 400),
        ]
        if version == 7:
            numeric += hand_card_features(me.character, me.cards)
    elif version != 3:
        raise ValueError("unsupported feature version")
    # 13 ego-centric projectile features
    objects = []
    for o in frame.objects:
        odx = (o.x - me.x) * ego
        ody = o.y - me.y
        odist = math.hypot(odx, ody)
        objects.append([
            odx / 1280.0, ody / 1000.0, odist / 1280.0,
            1.0 if (abs(odx) < 250.0 and abs(ody) < 200.0) else 0.0,
            o.vx / 32.0, o.vy / 32.0, o.w / 128.0, o.h / 128.0,
            float(o.owner == side), float(o.alive), float(o.graze),
            o.collision / 8.0, min(o.graze_count, 8) / 8.0,
        ])

    def tensor(x, dtype):
        return torch.tensor(x, dtype=dtype, device=dev).unsqueeze(0)

    card_ids = (
        [char_scoped_card_id(p.character, x) for p in (me, opp) for x in p.cards]
        if version == 7 else [x for p in (me, opp) for x in p.cards]
    )
    return (
        tensor(numeric, torch.float32),
        tensor([me.action, opp.action], torch.long),
        tensor(card_ids, torch.long),
        tensor([frame.weather, frame.displayed_weather], torch.long),
        tensor(objects, torch.float32).reshape(1, -1, 13),
    )


class Encoder(nn.Module):
    def __init__(self, d, feature_version=FEATURE_VERSION):
        super().__init__()
        if feature_version not in (3, 4, 5, 6, 7, 8, 9, 10, 11):
            raise ValueError("unsupported feature version")
        self.d = d
        self.feature_version = feature_version
        self.act = nn.Embedding(2049, 16)
        self.card_vocab = CARD_VOCAB_SIZE if feature_version in (7, 8, 9, 10, 11) else 513
        self.card = nn.Embedding(self.card_vocab, 4)
        self.weather = nn.Embedding(32, 4)
        # 62+80=142 (v3), 74+80=154 (v4/v5/v6), 83+80=163 (v7), 134+80=214 (v8)
        in_dim = (
            QUERY_DIM_V11 if feature_version == 11
            else QUERY_DIM_V10 if feature_version == 10
            else QUERY_DIM_V9 if feature_version == 9
            else QUERY_DIM_V8 if feature_version == 8
            else (163 if feature_version == 7 else (142 if feature_version == 3 else 154))
        )
        self.obj_dim = OBJ_DIM_V8 if feature_version in V8_FAMILY else 13
        self.query = nn.Sequential(
            nn.Linear(in_dim, d), nn.LayerNorm(d), nn.SiLU(),
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(),
        )
        self.obj = nn.Sequential(
            nn.Linear(self.obj_dim, d), nn.LayerNorm(d), nn.SiLU(),
            nn.Linear(d, d),
        )
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
        self.norm2 = nn.LayerNorm(d)

    def _encode_query(self, numeric, a, c, w):
        inp = torch.cat((
            numeric,
            self.act(a.clamp(0, 2048)).flatten(1),
            self.card(c.clamp(0, self.card_vocab - 1)).flatten(1),
            self.weather(w.clamp(0, 31)).flatten(1),
        ), 1)
        return self.query(inp)

    def _finish(self, q_in, att_heads):
        att = self.attn.out_proj(att_heads.reshape(q_in.shape[0], self.d))
        x = self.norm1(q_in + att)
        return self.norm2(x + self.ffn(x))

    def forward_ragged(self, numeric, a, c, w, obj_flat, obj_batch_idx):
        """Exact Ragged Segmented-Softmax single-query multihead attention over [null, valid objects].
        Uses the exact same `self.obj` & `self.attn` parameters with zero padding FLOPs (max_abs_diff < 1e-6).
        """
        q_in = self._encode_query(numeric, a, c, w)  # [B, d]
        B = q_in.shape[0]
        H = self.attn.num_heads
        Dh = self.d // H
        scale = Dh ** -0.5

        W = self.attn.in_proj_weight
        b = self.attn.in_proj_bias
        Wq, Wk, Wv = W.chunk(3, dim=0)
        bq, bk, bv = (b.chunk(3, dim=0) if b is not None else (None, None, None))

        Q = F.linear(q_in, Wq, bq).view(B, H, Dh)
        null_2d = self.null.squeeze(0)  # [1, d]
        K_null = F.linear(null_2d, Wk, bk).view(1, H, Dh)
        V_null = F.linear(null_2d, Wv, bv).view(1, H, Dh)

        E = obj_flat.shape[0]
        if E == 0:
            if torch.is_grad_enabled():
                # Keep zero-gradient graph connectivity on obj/Wq/Wk when a batch has 0 objects.
                s_null = (Q * K_null).sum(-1) * scale
                att_heads = (s_null - s_null).unsqueeze(-1) + V_null.expand(B, H, Dh)
                att_heads = att_heads + self.obj(obj_flat).sum() * 0.0
            else:
                att_heads = V_null.expand(B, H, Dh)
            return self._finish(q_in, att_heads)

        s_null = (Q * K_null).sum(-1) * scale  # [B, H]
        oe = self.obj(obj_flat)  # [E, d]
        K_obj = F.linear(oe, Wk, bk).view(E, H, Dh)
        V_obj = F.linear(oe, Wv, bv).view(E, H, Dh)
        s_obj = (Q[obj_batch_idx] * K_obj).sum(-1) * scale  # [E, H]

        # Shift-invariant max reduction (detach max so softmax backward is clean and exact)
        m = s_null.detach().clone()
        m.scatter_reduce_(0, obj_batch_idx.unsqueeze(1).expand(E, H), s_obj.detach(),
                          reduce="amax", include_self=True)

        w_null = (s_null - m).exp()  # [B, H]
        w_obj = (s_obj - m[obj_batch_idx]).exp()  # [E, H]
        denom = w_null.clone()
        denom.index_add_(0, obj_batch_idx, w_obj)
        out = w_null.unsqueeze(-1) * V_null
        out.index_add_(0, obj_batch_idx, w_obj.unsqueeze(-1) * V_obj)
        att_heads = out / denom.unsqueeze(-1)
        return self._finish(q_in, att_heads)

    def _forward_single(self, q_in, o):
        """Direct bs=1 multihead attention without nn.MultiheadAttention dispatch overhead (max_abs_diff < 1e-6)."""
        H = self.attn.num_heads
        Dh = self.d // H
        scale = Dh ** -0.5

        W = self.attn.in_proj_weight
        b = self.attn.in_proj_bias
        Wq, Wk, Wv = W.chunk(3, dim=0)
        bq, bk, bv = (b.chunk(3, dim=0) if b is not None else (None, None, None))

        if o.shape[1] == 0 and not torch.is_grad_enabled():
            V_null = F.linear(self.null.squeeze(0), Wv, bv).view(1, H, Dh)
            return self._finish(q_in, V_null)

        kv = torch.cat((self.null.squeeze(0), self.obj(o[0])), dim=0)  # [1+M, d]
        Q = F.linear(q_in, Wq, bq).view(H, 1, Dh)  # [H, 1, Dh]
        K = F.linear(kv, Wk, bk).view(-1, H, Dh).transpose(0, 1)  # [H, 1+M, Dh]
        V = F.linear(kv, Wv, bv).view(-1, H, Dh).transpose(0, 1)  # [H, 1+M, Dh]
        scores = torch.bmm(Q, K.transpose(1, 2)) * scale  # [H, 1, 1+M]
        weights = scores.softmax(-1)
        att_heads = torch.bmm(weights, V).transpose(0, 1)  # [1, H, Dh]
        return self._finish(q_in, att_heads)

    def forward(self, s):
        numeric, a, c, w, o, *mask = s
        B = numeric.shape[0]
        # Fast direct bs=1 path (inference / rollout)
        if B == 1 and not mask:
            q_in = self._encode_query(numeric, a, c, w)
            return self._forward_single(q_in, o)
        # Fast exact ragged path whenever batched padded inputs carry a key_padding_mask
        if mask and mask[0] is not None:
            pad_mask = mask[0]
            if o.shape[1] == 0:
                return self.forward_ragged(numeric, a, c, w, o.reshape(0, self.obj_dim),
                                           torch.empty(0, dtype=torch.long, device=o.device))
            valid_obj = ~pad_mask[:, 1:]  # [B, max_obj]
            nz = valid_obj.nonzero(as_tuple=False)
            if nz.numel() == 0:
                return self.forward_ragged(numeric, a, c, w, o.reshape(0, self.obj_dim),
                                           torch.empty(0, dtype=torch.long, device=o.device))
            batch_idx = nz[:, 0]
            obj_flat = o[batch_idx, nz[:, 1]]
            return self.forward_ragged(numeric, a, c, w, obj_flat, batch_idx)
        # Standard dense unmasked batch path
        q = self._encode_query(numeric, a, c, w).unsqueeze(1)
        kv = torch.cat((self.null.expand(B, -1, -1), self.obj(o)), 1)
        att = self.attn(q, kv, kv, need_weights=False)[0]
        x = self.norm1((q + att).squeeze(1))
        return self.norm2(x + self.ffn(x))


class SokuActorCritic(nn.Module):
    def __init__(self, d=64, feature_version=FEATURE_VERSION, opp_pred=0, *, v12=None):
        super().__init__()
        self.d = d
        self.feature_version = feature_version
        if feature_version == 12:
            from .model_v12 import init_v12
            init_v12(self, d, opp_pred, v12)
            return
        self.has_hold = feature_version in (6, 7, 8, 9, 10, 11)
        self.uses_prev_action = feature_version in (5, 7)
        self.has_enc_skip = feature_version in V8_FAMILY
        self.actor = Encoder(d, feature_version)
        self.critic = Encoder(d, feature_version)
        self.style = nn.Embedding(16, 8)
        extra = 9 if feature_version == 3 else (10 + PREV_ACTION_DIM if feature_version in (5, 7) else 10)
        self.gru = nn.GRUCell(d + extra, d)
        head_in = 2 * d if feature_version in V8_FAMILY else d
        self.direction = nn.Linear(head_in, 9)
        self.buttons = nn.Linear(head_in, 6)
        self.intent = nn.Linear(head_in, 8)
        if feature_version == 5:
            self.action_continuity = nn.Linear(PREV_ACTION_DIM, 15, bias=False)
            nn.init.zeros_(self.action_continuity.weight)
        if feature_version in (6, 7):
            self.hold = nn.Linear(d, 4)
        elif feature_version in V8_FAMILY:
            # 2-layer EGO-conditioned hold head: input = cat(z[2d], ego_dir_onehot[9], btn_bits[6])
            self.hold = nn.Sequential(
                nn.Linear(head_in + 15, max(16, d // 2)),
                nn.SiLU(),
                nn.Linear(max(16, d // 2), 4),
            )
        self.value = nn.Sequential(nn.Linear(d * 2, d), nn.SiLU(), nn.Linear(d, 1))
        # Optional auxiliary head (PPO --opp-pred-coef, see opp_pred.py): `opp_pred` classes of the opponent's
        # action some frames ahead, read from the same `feat` as the policy heads. It is created last and only
        # on request, so a network without it has exactly the parameters and initialisation it always had.
        self.opp_pred = None
        if opp_pred:
            self.add_opp_pred(opp_pred)

    def add_opp_pred(self, classes):
        """Attach a freshly initialised opponent-prediction head (training only; inference ignores it)."""
        lin = self.intent   # same in_features as direction below v12
        self.opp_pred = nn.Sequential(
            nn.Linear(lin.in_features, 128), nn.ReLU(), nn.Linear(128, int(classes)),
        ).to(lin.weight.device)

    # --- Clean actor/critic split helpers (support learner-hoisted critic/anchor & bootstrap_actor h_T) ---

    def encode_actor(self, s):
        return self.actor(s)

    def encode_actor_ragged(self, numeric, a, c, w, obj_flat, obj_batch_idx):
        return self.actor.forward_ragged(numeric, a, c, w, obj_flat, obj_batch_idx)

    def encode_critic(self, s):
        return self.critic(s)

    def encode_critic_ragged(self, numeric, a, c, w, obj_flat, obj_batch_idx):
        return self.critic.forward_ragged(numeric, a, c, w, obj_flat, obj_batch_idx)

    def critic_value(self, h, critic_enc):
        return self.value(torch.cat((h, critic_enc), dim=-1))

    def gru_input(self, a, player_elo, style, aggression=None, prev_action=None):
        """Assemble single-step [B, d+extra] or sequence [B, L, d+extra] GRU input."""
        is_seq = (a.dim() == 3)
        if is_seq:
            B, L, _ = a.shape
            elo_t = torch.as_tensor(player_elo, device=a.device, dtype=a.dtype)
            if elo_t.dim() <= 1:
                elo_t = elo_t.reshape(-1, 1, 1).expand(B, L, 1)
            else:
                elo_t = elo_t.reshape(B, L, 1)
            elo_norm = (elo_t - 1500.0) / 500.0
            if self.feature_version >= 8:
                elo_norm = elo_norm.clamp(-1.0, 1.2)
            st_t = torch.as_tensor(style, device=a.device, dtype=torch.long)
            if st_t.dim() <= 1:
                st_emb = self.style(st_t.reshape(-1)).unsqueeze(1).expand(B, L, 8)
            else:
                st_emb = self.style(st_t.reshape(B, L))
            parts = [a, elo_norm, st_emb]
            if self.feature_version >= 4:
                if aggression is None:
                    cond = a.new_zeros((B, L, 1))
                else:
                    ag_t = torch.as_tensor(aggression, device=a.device, dtype=a.dtype)
                    if ag_t.dim() <= 1:
                        cond = (ag_t.reshape(-1, 1, 1) - 1.0).expand(B, L, 1)
                    else:
                        cond = ag_t.reshape(B, L, 1) - 1.0
                parts.append(cond)
            if self.uses_prev_action:
                pa = (a.new_zeros((B, L, PREV_ACTION_DIM)) if prev_action is None else
                      torch.as_tensor(prev_action, device=a.device, dtype=a.dtype).reshape(B, L, PREV_ACTION_DIM))
                parts.append(pa)
            return torch.cat(parts, dim=-1)

        B = a.shape[0]
        elo_norm = (torch.as_tensor(player_elo, device=a.device, dtype=a.dtype).reshape(-1, 1) - 1500.0) / 500.0
        if elo_norm.shape[0] == 1 and B > 1:
            elo_norm = elo_norm.expand(B, 1)
        if self.feature_version >= 8:
            elo_norm = elo_norm.clamp(-1.0, 1.2)
        st_t = torch.as_tensor(style, device=a.device, dtype=torch.long).reshape(-1)
        st_emb = self.style(st_t)
        if st_emb.shape[0] == 1 and B > 1:
            st_emb = st_emb.expand(B, 8)
        parts = [a, elo_norm, st_emb]
        if self.feature_version >= 4:
            condition = (
                a.new_zeros((B, 1)) if aggression is None
                else (torch.as_tensor(aggression, device=a.device, dtype=a.dtype).reshape(-1, 1) - 1.0).expand(B, 1)
            )
            parts.append(condition)
        if self.uses_prev_action:
            pa = (
                a.new_zeros((B, PREV_ACTION_DIM)) if prev_action is None
                else torch.as_tensor(prev_action, device=a.device, dtype=a.dtype).reshape(B, PREV_ACTION_DIM)
            )
            parts.append(pa)
        return torch.cat(parts, dim=1)

    def unroll_gru(self, x_seq, h0=None, done=None):
        """Fused C++ nn.GRU unroll sharing exact `self.gru` GRUCell weights (max_abs_diff < 1e-6 vs GRUCell loop).
        `x_seq`: [B, L, D_in], `h0`: [B, d] or None, `done`: optional bool [B, L] where done[:, j-1] resets h before step j.
        Returns `(h_seq [B, L, d], h_last [B, d])`.
        """
        B, L, _ = x_seq.shape
        if h0 is None:
            h0 = x_seq.new_zeros((B, self.d))
        if x_seq.device.type == "cpu" and torch.is_grad_enabled():
            from .fast_gru import autocast_cpu_active, gru_sequence
            if autocast_cpu_active():
                # The fused kernel stays fp32 under CPU autocast; this unroll puts the whole chunk's input
                # projection into one bf16 GEMM (AMX) and keeps h / gate math fp32 (fast_gru module docstring).
                resets = None
                if done is not None and L > 1 and bool(done[:, :-1].any()):
                    resets = torch.zeros((B, L), dtype=torch.bool, device=x_seq.device)
                    resets[:, 1:] = done[:, :-1]
                return gru_sequence(x_seq, h0, self.gru.weight_ih, self.gru.weight_hh, self.gru.bias_ih,
                                    self.gru.bias_hh, resets, batch_first=True)
        params = (self.gru.weight_ih, self.gru.weight_hh, self.gru.bias_ih, self.gru.bias_hh)
        # GPU RNN backends (cuDNN / MIOpen) refuse backward unless the call is in "training" mode.
        # Dropout is 0, so the flag changes nothing numerically; CPU keeps the original call.
        rnn_train = bool(x_seq.device.type != "cpu" and torch.is_grad_enabled())
        if done is None or L <= 1 or not bool(done[:, :-1].any()):
            out, hn = torch._VF.gru(x_seq, h0.unsqueeze(0).contiguous(), params, True, 1, 0.0, rnn_train, False, True)
            return out, hn.squeeze(0)

        # Split rows with mid-chunk done resets (<2% of PPO chunks) from clean rows so >=98% run in one fused call.
        has_reset = done[:, :-1].any(dim=1)
        clean_idx = (~has_reset).nonzero(as_tuple=False).squeeze(-1)
        dirty_idx = has_reset.nonzero(as_tuple=False).squeeze(-1)
        out = x_seq.new_empty((B, L, self.d))
        h_last = x_seq.new_empty((B, self.d))
        if clean_idx.numel():
            c_out, c_hn = torch._VF.gru(
                x_seq[clean_idx], h0[clean_idx].unsqueeze(0).contiguous(), params,
                True, 1, 0.0, rnn_train, False, True,
            )
            out[clean_idx] = c_out
            h_last[clean_idx] = c_hn.squeeze(0)
        if dirty_idx.numel():
            h = h0[dirty_idx]
            d_x = x_seq[dirty_idx]
            d_done = done[dirty_idx]
            steps = []
            for j in range(L):
                if j:
                    h = h * (~d_done[:, j - 1]).to(h.dtype).unsqueeze(-1)
                h = self.gru(d_x[:, j], h)
                steps.append(h)
            out[dirty_idx] = torch.stack(steps, dim=1)
            h_last[dirty_idx] = h
        return out, h_last

    def policy_features(self, enc, h, *, h_dropout=0.0, h_zero_prob=0.0):
        """Build head input feature vector. For v8, concatenates ungated current-screen `enc` with `h_branch`
        (applying BC-only inverted dropout ONLY when explicitly requested; strictly 0.0 in PPO/eval/live).
        """
        if not self.has_enc_skip:
            return h
        hb = h
        if self.feature_version == 12:
            from .model_v12 import fuse
            if h_dropout > 0.0:
                hb = F.dropout(hb, p=float(h_dropout), training=True)
            if h_zero_prob > 0.0:
                p = float(h_zero_prob)
                keep = (torch.rand((*hb.shape[:-1], 1), device=hb.device) >= p).to(hb.dtype)
                hb = hb * (keep / (1.0 - p))
            return fuse(self, torch.cat((hb, enc), dim=-1))
        if h_dropout > 0.0:
            hb = F.dropout(hb, p=float(h_dropout), training=True)
        if h_zero_prob > 0.0:
            p = float(h_zero_prob)
            shape = (*hb.shape[:-1], 1)
            keep = (torch.rand(shape, device=hb.device) >= p).to(hb.dtype)
            hb = hb * (keep / (1.0 - p))
        return torch.cat((hb, enc), dim=-1)

    def actor_step(self, enc, player_elo, style, h=None, aggression=None, prev_action=None,
                   *, h_dropout=0.0, h_zero_prob=0.0):
        """Single-step GRU update returning `(h_next, head_feat)`."""
        x = self.gru_input(enc, player_elo, style, aggression, prev_action)
        h_next = self.gru(x, h)
        feat = self.policy_features(enc, h_next, h_dropout=h_dropout, h_zero_prob=h_zero_prob)
        return h_next, feat

    def actor_heads(self, feat, prev_action=None):
        """Compute policy head logits from `feat`.
        Returns `(d_log, b_log, i_log)` for v3/v4/v5/v8 (v8 hold is conditioned via `hold_logits`),
        or `(d_log, b_log, i_log, hold_log)` for legacy v6/v7.
        """
        if self.feature_version == 12:
            from .model_v12 import ARHeads
            return ARHeads(feat, self.intent(feat))
        d_log, b_log, i_log = self.direction(feat), self.buttons(feat), self.intent(feat)
        if self.feature_version == 5:
            pa = (
                feat.new_zeros((feat.shape[0], PREV_ACTION_DIM)) if prev_action is None
                else torch.as_tensor(prev_action, device=feat.device, dtype=feat.dtype).reshape(feat.shape[0], PREV_ACTION_DIM)
            )
            delta = self.action_continuity(pa)
            d_log = d_log + delta[:, :9]
            b_log = b_log + delta[:, 9:]
        if self.feature_version in (6, 7):
            return (d_log, b_log, i_log, self.hold(feat))
        return (d_log, b_log, i_log)

    def ar_heads(self, feat, intent, ego_dir, buttons):
        """v12: teacher-forced (direction, buttons, intent, hold) logits at the given action prefix."""
        from .model_v12 import ar_heads
        return ar_heads(self, feat, intent, ego_dir, buttons)

    def hold_logits(self, feat, ego_dir=None, buttons=None):
        """Compute 4-way hold duration logits.
        For v8, conditions on EGO direction (`0..8`) and button bitmask (`0..63`) or `[..., 6]` binary bits.
        For legacy v6/v7, ignores `ego_dir`/`buttons` and applies linear `self.hold(feat)`.
        """
        if not self.has_hold:
            raise ValueError(f"feature_version={self.feature_version} has no hold head")
        if self.feature_version in (6, 7):
            return self.hold(feat)
        if ego_dir is None or buttons is None:
            raise ValueError("v8 hold_logits requires EGO dir_idx and buttons bitmask/bits")
        lead_shape = feat.shape[:-1]
        d_t = torch.as_tensor(ego_dir, device=feat.device, dtype=torch.long)
        if d_t.dim() == 0:
            d_t = d_t.expand(lead_shape)
        d_oh = F.one_hot(d_t.clamp(0, 8), num_classes=9).to(feat.dtype)
        b_t = torch.as_tensor(buttons, device=feat.device)
        if b_t.dim() == feat.dim() and b_t.shape[-1] == 6:
            bits = b_t.to(feat.dtype)
        else:
            b_long = b_t.to(torch.long)
            if b_long.dim() == 0:
                b_long = b_long.expand(lead_shape)
            shifts = torch.arange(6, device=feat.device, dtype=torch.long)
            bits = ((b_long[..., None] >> shifts) & 1).to(feat.dtype)
        return self.hold(torch.cat((feat, d_oh, bits), dim=-1))

    def policy_encoded(self, a, player_elo, style, h=None, aggression=None, prev_action=None,
                       *, h_dropout=0.0, h_zero_prob=0.0):
        h_next, feat = self.actor_step(
            a, player_elo, style, h, aggression, prev_action,
            h_dropout=h_dropout, h_zero_prob=h_zero_prob,
        )
        return self.actor_heads(feat, prev_action), h_next

    def forward(self, actor, critic, player_elo, style, h=None, aggression=None, prev_action=None):
        enc_a = self.encode_actor(actor)
        heads, h_next = self.policy_encoded(enc_a, player_elo, style, h, aggression, prev_action)
        return heads, self.critic_value(h_next, self.encode_critic(critic)), h_next
