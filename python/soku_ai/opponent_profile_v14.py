"""48-dim causal conditional OpponentProfileV14 (batch match builder + incremental live tracker).

Strictly causal on delayed/confirmed opponent frames, strictly gated on `match_state == 2`,
persistent across rounds within a BO3 match, and reset ONLY on a new match.

Exact 48-dim index map (OPP_PROFILE_DIM = 48):
  [0..11]  Dual-timescale 12-class action onset EMA (fast half-life 600f = 10s, rate/30 capped at 2.0)
  [12..23] Dual-timescale 12-class action onset EMA (slow half-life 2700f = 45s, rate/30 capped at 2.0)
  [24..28] Ground KD wakeup/tech stats (gamma = 0.80 / event):
             24: gkd_fwd_197         (action 197 = forward roll)
             25: gkd_back_198        (action 198 = back roll)
             26: gkd_neutral_199     (action 199 = neutral standup)
             27: gkd_rev_or_spell    (skill/spell 500..699 within 12f after exiting 197/198/199)
             28: gkd_conf            (1 - 0.80^n)
  [29..32] Air-tech preference (gamma = 0.80 / event):
             29: airtech_fwd_180     (action 180 = forward air-tech)
             30: airtech_back_181    (action 181 = back air-tech)
             31: airtech_natural_fall(landed/KD without air-teching after air hitstun)
             32: airtech_conf        (1 - 0.80^n)
  [33..38] Post-blockstring response within 15f after exiting 150..166 (gamma = 0.80 / event):
             33: postbs_mash_melee              (300..399)
             34: postbs_bullet_or_skill         (400..599)
             35: postbs_jump_or_airdash         (6..9 or 202..215)
             36: postbs_backdash                (201)
             37: postbs_spell_or_be_or_guardcard(220..226 BE or 600..699 spell/guard card)
             38: postbs_conf                    (1 - 0.80^n; implicit keep_blocking = 1 - sum(33..37) when n > 0)
  [39..45] Self hit-source attribution (gamma = 0.85 / event):
             39: hitsrc_low_melee
             40: hitsrc_high_or_mix
             41: hitsrc_mid_or_throw
             42: hitsrc_air_to_air
             43: hitsrc_enemy_bullet_or_setup
             44: hitsrc_guard_crush             (self enters 143/145)
             45: hitsrc_conf                    (1 - 0.85^n)
  [46..47] Match exposure:
             46: match_log_fight_mins           (log1p(fight_frames / 3600.0))
             47: match_rounds_seen              (effective_rounds_seen / 2.0)
"""
from __future__ import annotations

import math

import numpy as np

from .weather_table import AURORA, CLEAR

DIAMOND_DUST = 15

OPP_PROFILE_DIM = 48

HL_FAST = 600.0   # 10s @ 60fps
HL_SLOW = 2700.0  # 45s @ 60fps
DECAY_FAST = 0.5 ** (1.0 / HL_FAST)
DECAY_SLOW = 0.5 ** (1.0 / HL_SLOW)

GAMMA_GKD = 0.80
GAMMA_AIRTECH = 0.80
GAMMA_POSTBS = 0.80
GAMMA_HITSRC = 0.85

GKD_REV_WINDOW = 12
POSTBS_WINDOW = 15

# Empirical Soku ground tech action IDs (strictly verified in v14_architecture_spec.md)
ACT_GKD_FWD = 197
ACT_GKD_BACK = 198
ACT_GKD_NEUTRAL = 199
ACT_AIRTECH_FWD = 180
ACT_AIRTECH_BACK = 181

OPP_PROFILE_NAMES = (
    tuple(f"ema_fast_c{i}" for i in range(12))
    + tuple(f"ema_slow_c{i}" for i in range(12))
    + ("gkd_fwd_197", "gkd_back_198", "gkd_neutral_199", "gkd_rev_or_spell", "gkd_conf")
    + ("airtech_fwd_180", "airtech_back_181", "airtech_natural_fall", "airtech_conf")
    + (
        "postbs_mash_melee",
        "postbs_bullet_or_skill",
        "postbs_jump_or_airdash",
        "postbs_backdash",
        "postbs_spell_or_be_or_guardcard",
        "postbs_conf",
    )
    + (
        "hitsrc_low_melee",
        "hitsrc_high_or_mix",
        "hitsrc_mid_or_throw",
        "hitsrc_air_to_air",
        "hitsrc_enemy_bullet_or_setup",
        "hitsrc_guard_crush",
        "hitsrc_conf",
    )
    + ("match_log_fight_mins", "match_rounds_seen")
)
assert len(OPP_PROFILE_NAMES) == OPP_PROFILE_DIM

_CLASS_LUT = None
_CLASS_LUT_NP = None
_HIT_TAG_LUT = None  # [20, 2049] uint8: bit0=grazable, bit1=low_only, bit2=overhead


def _get_class_lut():
    global _CLASS_LUT, _CLASS_LUT_NP
    if _CLASS_LUT is None:
        from .opp_pred import action_class_v14
        _CLASS_LUT = tuple(action_class_v14(a) for a in range(1024))
        _CLASS_LUT_NP = np.asarray(_CLASS_LUT, dtype=np.int64)
    return _CLASS_LUT, _CLASS_LUT_NP


def _get_hit_tag_lut():
    """Static [20, 2049] uint8 action tags from game_knowledge_v2.npz (pure function of char & action, zero ext)."""
    global _HIT_TAG_LUT
    if _HIT_TAG_LUT is None:
        from .game_knowledge import ACTION_DESC_NAMES, N_ACTIONS, N_CHARS, knowledge
        kn = knowledge()
        mat = kn.action_matrix.reshape(N_CHARS, N_ACTIONS, -1)
        i_known = ACTION_DESC_NAMES.index("known")
        i_mid = ACTION_DESC_NAMES.index("af_mid")
        i_sg = ACTION_DESC_NAMES.index("af_stand_guard")
        i_cg = ACTION_DESC_NAMES.index("af_crouch_guard")
        i_gr = ACTION_DESC_NAMES.index("af_grazable")
        known = mat[:, :, i_known] > 0.5
        grazable = known & (mat[:, :, i_gr] > 0.5)
        low_only = known & (mat[:, :, i_cg] > 0.5) & (mat[:, :, i_sg] < 0.5)
        overhead = known & (mat[:, :, i_mid] > 0.5) & (mat[:, :, i_cg] < 0.5)
        lut = np.zeros((N_CHARS, N_ACTIONS), dtype=np.uint8)
        lut[grazable] |= 1
        lut[low_only] |= 2
        lut[overhead] |= 4
        _HIT_TAG_LUT = lut
    return _HIT_TAG_LUT


def _classify_hit_source(
    me_act: int,
    prev_me_act: int,
    me_x: float,
    me_y: float,
    opp_act: int,
    opp_char: int,
    opp_x: float,
    opp_y: float,
    opp_known: bool,
    hit_lut,
) -> int:
    """Return self hit-source class in 0..5:
      0=low_melee, 1=high_or_mix, 2=mid_or_throw, 3=air_to_air, 4=enemy_bullet_or_setup, 5=guard_crush.
    Purely causal from observable fighter state + static .pat action tags."""
    if me_act in (143, 145):
        return 5
    if 100 <= me_act <= 114:
        return 2
    if not opp_known:
        return 4
    if me_y > 0.0 and opp_y > 0.0 and 300 <= opp_act < 400:
        return 3
    dx = abs(opp_x - me_x)
    c_idx = opp_char if 0 <= opp_char < 20 else 0
    a_idx = opp_act if 0 <= opp_act < 2049 else 2048
    tag = int(hit_lut[c_idx, a_idx])
    is_close_melee = (300 <= opp_act < 400 and dx <= 260.0) or (500 <= opp_act < 600 and dx <= 220.0)
    if (not is_close_melee) or (tag & 1):
        return 4
    if (tag & 2) or (opp_act in (302, 303)):
        return 0
    if (opp_y > 0.0) or (159 <= prev_me_act <= 166) or ((tag & 4) and opp_act not in (300, 301)):
        return 1
    return 2


class _SideTracker:
    """Incremental single-perspective causal OpponentProfileV14 state (matches batch builder identically)."""

    __slots__ = (
        "acc_fast", "acc_slow", "eff_fast", "eff_slow",
        "gkd_c0", "gkd_c1", "gkd_c2", "gkd_w", "gkd_n",
        "gkd_rev_c", "gkd_rev_w", "gkd_rev_timer", "gkd_rev_counted",
        "at_c0", "at_c1", "at_c2", "at_w", "at_n", "opp_air_hs",
        "bs_c0", "bs_c1", "bs_c2", "bs_c3", "bs_c4", "bs_w", "bs_n",
        "bs_timer", "bs_resolved",
        "hs_c0", "hs_c1", "hs_c2", "hs_c3", "hs_c4", "hs_c5", "hs_w", "hs_n",
        "fight_frames", "rounds_seen", "last_round_key",
        "prev_opp_act", "prev_me_act",
    )

    def __init__(self):
        self.reset()

    def reset(self):
        self.acc_fast = [0.0] * 12
        self.acc_slow = [0.0] * 12
        self.eff_fast = 0.0
        self.eff_slow = 0.0
        self.gkd_c0 = self.gkd_c1 = self.gkd_c2 = self.gkd_w = 0.0
        self.gkd_n = 0
        self.gkd_rev_c = self.gkd_rev_w = 0.0
        self.gkd_rev_timer = 0
        self.gkd_rev_counted = False
        self.at_c0 = self.at_c1 = self.at_c2 = self.at_w = 0.0
        self.at_n = 0
        self.opp_air_hs = False
        self.bs_c0 = self.bs_c1 = self.bs_c2 = self.bs_c3 = self.bs_c4 = self.bs_w = 0.0
        self.bs_n = 0
        self.bs_timer = 0
        self.bs_resolved = True
        self.hs_c0 = self.hs_c1 = self.hs_c2 = self.hs_c3 = self.hs_c4 = self.hs_c5 = self.hs_w = 0.0
        self.hs_n = 0
        self.fight_frames = 0
        self.rounds_seen = 0
        self.last_round_key = None
        self.prev_opp_act = -1
        self.prev_me_act = -1

    def _clear_transient(self):
        self.prev_opp_act = -1
        self.prev_me_act = -1
        self.gkd_rev_timer = 0
        self.gkd_rev_counted = False
        self.opp_air_hs = False
        self.bs_timer = 0
        self.bs_resolved = True

    def clone_state(self):
        return (
            self.acc_fast.copy(), self.acc_slow.copy(), self.eff_fast, self.eff_slow,
            self.gkd_c0, self.gkd_c1, self.gkd_c2, self.gkd_w, self.gkd_n,
            self.gkd_rev_c, self.gkd_rev_w, self.gkd_rev_timer, self.gkd_rev_counted,
            self.at_c0, self.at_c1, self.at_c2, self.at_w, self.at_n, self.opp_air_hs,
            self.bs_c0, self.bs_c1, self.bs_c2, self.bs_c3, self.bs_c4, self.bs_w, self.bs_n,
            self.bs_timer, self.bs_resolved,
            self.hs_c0, self.hs_c1, self.hs_c2, self.hs_c3, self.hs_c4, self.hs_c5, self.hs_w, self.hs_n,
            self.fight_frames, self.rounds_seen, self.last_round_key,
            self.prev_opp_act, self.prev_me_act,
        )

    def restore_state(self, st):
        (
            af, asl, self.eff_fast, self.eff_slow,
            self.gkd_c0, self.gkd_c1, self.gkd_c2, self.gkd_w, self.gkd_n,
            self.gkd_rev_c, self.gkd_rev_w, self.gkd_rev_timer, self.gkd_rev_counted,
            self.at_c0, self.at_c1, self.at_c2, self.at_w, self.at_n, self.opp_air_hs,
            self.bs_c0, self.bs_c1, self.bs_c2, self.bs_c3, self.bs_c4, self.bs_w, self.bs_n,
            self.bs_timer, self.bs_resolved,
            self.hs_c0, self.hs_c1, self.hs_c2, self.hs_c3, self.hs_c4, self.hs_c5, self.hs_w, self.hs_n,
            self.fight_frames, self.rounds_seen, self.last_round_key,
            self.prev_opp_act, self.prev_me_act,
        ) = st
        self.acc_fast = af.copy()
        self.acc_slow = asl.copy()

    def step(
        self,
        match_state: int,
        round_key: tuple[int, int, int],
        me_act: int,
        me_x: float,
        me_y: float,
        opp_act: int,
        opp_char: int,
        opp_x: float,
        opp_y: float,
        opp_known: bool,
        cls_lut,
        hit_lut,
        w_vis: int = CLEAR,
    ):
        """Advance state by 1 frame. Strictly gated on match_state == 2."""
        if match_state != 2:
            self._clear_transient()
            return
        if self.last_round_key != round_key:
            self._clear_transient()
            self.last_round_key = round_key
            self.rounds_seen += 1

        self.fight_frames += 1

        # 0. Dual-timescale 12-class opponent action onset EMAs (24d)
        af = self.acc_fast
        asl = self.acc_slow
        df = DECAY_FAST
        ds = DECAY_SLOW
        for c in range(12):
            af[c] *= df
            asl[c] *= ds
        self.eff_fast = self.eff_fast * df + 1.0
        self.eff_slow = self.eff_slow * ds + 1.0

        prev_oa = self.prev_opp_act
        prev_ma = self.prev_me_act

        if opp_known:
            if prev_oa >= 0 and opp_act != prev_oa:
                cls = cls_lut[opp_act if 0 <= opp_act < 1024 else 1023]
                af[cls] += 1.0
                asl[cls] += 1.0

            # 1. Ground KD wakeup/tech stats (5d, gamma=0.80/event): 197=fwd, 198=back, 199=neutral
            # Skip Diamond Dust (w_vis==15) where ground tech is disabled and 199 is forced!
            if (
                w_vis != DIAMOND_DUST
                and opp_act in (ACT_GKD_FWD, ACT_GKD_BACK, ACT_GKD_NEUTRAL)
                and opp_act != prev_oa
            ):
                g = GAMMA_GKD
                self.gkd_c0 = self.gkd_c0 * g + (1.0 if opp_act == ACT_GKD_FWD else 0.0)
                self.gkd_c1 = self.gkd_c1 * g + (1.0 if opp_act == ACT_GKD_BACK else 0.0)
                self.gkd_c2 = self.gkd_c2 * g + (1.0 if opp_act == ACT_GKD_NEUTRAL else 0.0)
                self.gkd_w = self.gkd_w * g + 1.0
                self.gkd_n += 1

            # Start 12f reversal/spell watch upon exiting 197/198/199
            if prev_oa in (ACT_GKD_FWD, ACT_GKD_BACK, ACT_GKD_NEUTRAL) and opp_act not in (
                ACT_GKD_FWD, ACT_GKD_BACK, ACT_GKD_NEUTRAL
            ):
                g = GAMMA_GKD
                self.gkd_rev_c *= g
                self.gkd_rev_w = self.gkd_rev_w * g + 1.0
                self.gkd_rev_timer = GKD_REV_WINDOW
                self.gkd_rev_counted = False

            if self.gkd_rev_timer > 0:
                if not self.gkd_rev_counted and 500 <= opp_act < 700:
                    self.gkd_rev_c += 1.0
                    self.gkd_rev_counted = True
                self.gkd_rev_timer -= 1

            # 2. Air-tech preference (4d, gamma=0.80/event): 180=fwd, 181=back, natural_fall
            if opp_act == ACT_AIRTECH_FWD and prev_oa != ACT_AIRTECH_FWD:
                g = GAMMA_AIRTECH
                self.at_c0 = self.at_c0 * g + 1.0
                self.at_c1 *= g
                self.at_c2 *= g
                self.at_w = self.at_w * g + 1.0
                self.at_n += 1
                self.opp_air_hs = False
            elif opp_act == ACT_AIRTECH_BACK and prev_oa != ACT_AIRTECH_BACK:
                g = GAMMA_AIRTECH
                self.at_c0 *= g
                self.at_c1 = self.at_c1 * g + 1.0
                self.at_c2 *= g
                self.at_w = self.at_w * g + 1.0
                self.at_n += 1
                self.opp_air_hs = False
            elif 50 <= opp_act <= 96 and opp_y > 0.0:
                self.opp_air_hs = True
            elif self.opp_air_hs and (
                opp_act in (97, 98, 99)
                or (opp_y <= 0.0 and not (50 <= opp_act <= 96) and not (100 <= opp_act <= 114))
            ):
                g = GAMMA_AIRTECH
                self.at_c0 *= g
                self.at_c1 *= g
                self.at_c2 = self.at_c2 * g + 1.0
                self.at_w = self.at_w * g + 1.0
                self.at_n += 1
                self.opp_air_hs = False

            # 3. Post-blockstring response within 15f after exiting 150..166 (6d, gamma=0.80/event)
            if 150 <= prev_oa <= 166 and not (150 <= opp_act <= 166):
                # Ignore exits into hitstun/KD/grab or guard crush
                if not (50 <= opp_act <= 114) and opp_act not in (143, 145):
                    g = GAMMA_POSTBS
                    self.bs_c0 *= g
                    self.bs_c1 *= g
                    self.bs_c2 *= g
                    self.bs_c3 *= g
                    self.bs_c4 *= g
                    self.bs_w = self.bs_w * g + 1.0
                    self.bs_n += 1
                    self.bs_timer = POSTBS_WINDOW
                    self.bs_resolved = False

            if self.bs_timer > 0 and not self.bs_resolved:
                if 300 <= opp_act < 400:
                    self.bs_c0 += 1.0
                    self.bs_resolved = True
                elif 400 <= opp_act < 600:
                    self.bs_c1 += 1.0
                    self.bs_resolved = True
                elif (6 <= opp_act <= 9) or (opp_act == 11) or (202 <= opp_act <= 215) or (opp_act in (218, 219)):
                    self.bs_c2 += 1.0
                    self.bs_resolved = True
                elif opp_act == 201:
                    self.bs_c3 += 1.0
                    self.bs_resolved = True
                elif (220 <= opp_act <= 226) or (600 <= opp_act < 700):
                    self.bs_c4 += 1.0
                    self.bs_resolved = True
                elif (150 <= opp_act <= 166) or (50 <= opp_act <= 114) or opp_act in (143, 145):
                    # Stayed blocking / re-entered blockstun without active escape -> implicit keep_blocking
                    self.bs_resolved = True
                self.bs_timer -= 1
            elif self.bs_timer > 0:
                self.bs_timer -= 1

            self.prev_opp_act = opp_act
        else:
            self.prev_opp_act = -1

        # 4. Self hit-source attribution (7d, gamma=0.85/event)
        hit_ev = False
        if me_act in (143, 145) and prev_ma not in (143, 145):
            hit_ev = True
        elif (50 <= me_act <= 114) and not (50 <= prev_ma <= 114):
            hit_ev = True
        if hit_ev:
            hcls = _classify_hit_source(
                me_act, prev_ma, me_x, me_y, opp_act, opp_char, opp_x, opp_y, opp_known, hit_lut
            )
            g = GAMMA_HITSRC
            self.hs_c0 = self.hs_c0 * g + (1.0 if hcls == 0 else 0.0)
            self.hs_c1 = self.hs_c1 * g + (1.0 if hcls == 1 else 0.0)
            self.hs_c2 = self.hs_c2 * g + (1.0 if hcls == 2 else 0.0)
            self.hs_c3 = self.hs_c3 * g + (1.0 if hcls == 3 else 0.0)
            self.hs_c4 = self.hs_c4 * g + (1.0 if hcls == 4 else 0.0)
            self.hs_c5 = self.hs_c5 * g + (1.0 if hcls == 5 else 0.0)
            self.hs_w = self.hs_w * g + 1.0
            self.hs_n += 1

        self.prev_me_act = me_act

    def to_tuple(self) -> tuple[float, ...]:
        """Return exact 48-float feature tuple (float64 values matching batch builder)."""
        sf = 120.0 / (self.eff_fast if self.eff_fast > 60.0 else 60.0)
        ss = 120.0 / (self.eff_slow if self.eff_slow > 60.0 else 60.0)
        af = self.acc_fast
        asl = self.acc_slow
        out = [0.0] * OPP_PROFILE_DIM
        for c in range(12):
            vf = af[c] * sf
            out[c] = 2.0 if vf > 2.0 else vf
            vs = asl[c] * ss
            out[12 + c] = 2.0 if vs > 2.0 else vs

        if self.gkd_w > 0.0:
            inv = 1.0 / self.gkd_w
            out[24] = self.gkd_c0 * inv
            out[25] = self.gkd_c1 * inv
            out[26] = self.gkd_c2 * inv
        if self.gkd_rev_w > 0.0:
            out[27] = self.gkd_rev_c / self.gkd_rev_w
        out[28] = 1.0 - (GAMMA_GKD ** self.gkd_n) if self.gkd_n > 0 else 0.0

        if self.at_w > 0.0:
            inv = 1.0 / self.at_w
            out[29] = self.at_c0 * inv
            out[30] = self.at_c1 * inv
            out[31] = self.at_c2 * inv
        out[32] = 1.0 - (GAMMA_AIRTECH ** self.at_n) if self.at_n > 0 else 0.0

        if self.bs_w > 0.0:
            inv = 1.0 / self.bs_w
            out[33] = self.bs_c0 * inv
            out[34] = self.bs_c1 * inv
            out[35] = self.bs_c2 * inv
            out[36] = self.bs_c3 * inv
            out[37] = self.bs_c4 * inv
        out[38] = 1.0 - (GAMMA_POSTBS ** self.bs_n) if self.bs_n > 0 else 0.0

        if self.hs_w > 0.0:
            inv = 1.0 / self.hs_w
            out[39] = self.hs_c0 * inv
            out[40] = self.hs_c1 * inv
            out[41] = self.hs_c2 * inv
            out[42] = self.hs_c3 * inv
            out[43] = self.hs_c4 * inv
            out[44] = self.hs_c5 * inv
        out[45] = 1.0 - (GAMMA_HITSRC ** self.hs_n) if self.hs_n > 0 else 0.0

        out[46] = math.log1p(self.fight_frames / 3600.0)
        out[47] = self.rounds_seen / 2.0
        return tuple(out)


class LiveOpponentProfileV14:
    """Incremental BO3-persistent 48-dim causal opponent profile tracker for both sides (0 and 1).

    Usage:
      prof = LiveOpponentProfileV14()
      prof.push(frame)             # advances both perspectives strictly when frame.match_state == 2
      v = prof.vector(side)        # float32 [48] for viewer `side` (profiling opponent `1 - side`)
      prof.reset()                 # ONLY on new BO3 match (NEVER on round start!)
    """

    def __init__(self):
        self._cls_lut, _ = _get_class_lut()
        self._hit_lut = _get_hit_tag_lut()
        self._sides = (_SideTracker(), _SideTracker())
        self._prev_snapshot = None

    def reset(self):
        """Reset all match-level statistics. Call ONLY on a new BO3 match."""
        self._sides[0].reset()
        self._sides[1].reset()
        self._prev_snapshot = None

    def push(self, frame) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Update both perspectives from a single protocol.Frame. Returns (tuple_side0, tuple_side1)."""
        self._prev_snapshot = (self._sides[0].clone_state(), self._sides[1].clone_state())
        ms = int(frame.match_state)
        rkey = (int(frame.current_round), int(frame.p1_wins), int(frame.p2_wins))
        w = int(frame.weather)
        disp = int(frame.displayed_weather)
        w_vis = AURORA if (0 <= w < CLEAR and disp == AURORA) else w
        p0, p1 = frame.players[0], frame.players[1]
        self._sides[0].step(
            ms, rkey,
            int(p0.action), float(p0.x), float(p0.y),
            int(p1.action), int(p1.character), float(p1.x), float(p1.y),
            int(p1.face) != 0,
            self._cls_lut, self._hit_lut,
            w_vis=w_vis,
        )
        self._sides[1].step(
            ms, rkey,
            int(p1.action), float(p1.x), float(p1.y),
            int(p0.action), int(p0.character), float(p0.x), float(p0.y),
            int(p0.face) != 0,
            self._cls_lut, self._hit_lut,
            w_vis=w_vis,
        )
        return (self._sides[0].to_tuple(), self._sides[1].to_tuple())

    def replace_last(self, frame) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Rollback-safe replace of the newest frame (restores pre-last state then re-applies `frame`)."""
        if self._prev_snapshot is not None:
            self._sides[0].restore_state(self._prev_snapshot[0])
            self._sides[1].restore_state(self._prev_snapshot[1])
        return self.push(frame)

    def update(self, frame, side: int) -> np.ndarray:
        """Convenience single-side update: pushes `frame` and returns float32 [48] for viewer `side`."""
        self.push(frame)
        return self.vector(side)

    def as_tuple(self, side: int) -> tuple[float, ...]:
        return self._sides[int(side)].to_tuple()

    def vector(self, side: int) -> np.ndarray:
        return np.asarray(self._sides[int(side)].to_tuple(), dtype=np.float32)


def _chunked_ema_24d(
    ms: np.ndarray,
    opp_act: np.ndarray,
    opp_known: np.ndarray,
    round_chg: np.ndarray,
    cls_lut_np: np.ndarray,
) -> np.ndarray:
    """Exact float64 chunked vectorized computation of Block 0 ([0..23], dual-timescale 12-class onset EMAs).
    Bit-equivalent (<1e-13 float64 diff, 0.0 float32 diff) to _SideTracker's scalar recurrence."""
    F = len(ms)
    out = np.zeros((F, 24), dtype=np.float64)
    if F == 0:
        return out
    fight = (ms == 2)
    f_idx = np.flatnonzero(fight)
    nf = len(f_idx)
    if nf == 0:
        return out

    # Compute exact onset indicator among fight frames matching _SideTracker.step
    oa = opp_act[f_idx]
    ok = opp_known[f_idx]
    # prev_opp_act is cleared whenever a non-fight frame intervened, round_key changed, or prev frame had ~opp_known
    cont = np.zeros(nf, dtype=bool)
    if nf > 1:
        cont[1:] = (f_idx[1:] == f_idx[:-1] + 1) & (~round_chg[f_idx[1:]]) & ok[:-1]
    is_onset = ok & cont & (oa != np.r_[-1, oa[:-1]])
    cls = cls_lut_np[np.clip(oa, 0, 1023)]

    # Build sparse onset matrix [nf, 12]
    onsets = np.zeros((nf, 12), dtype=np.float64)
    oi = np.flatnonzero(is_onset)
    if len(oi):
        onsets[oi, cls[oi]] = 1.0

    # Exact chunked geometric scan (chunk=256 keeps 0.5^(-256/600) < 1.35: zero float64 precision loss)
    CHUNK = 256
    acc_f = np.zeros((nf, 12), dtype=np.float64)
    acc_s = np.zeros((nf, 12), dtype=np.float64)
    t_arr = np.arange(1, nf + 1, dtype=np.float64)
    eff_f = (1.0 - DECAY_FAST ** t_arr) / (1.0 - DECAY_FAST)
    eff_s = (1.0 - DECAY_SLOW ** t_arr) / (1.0 - DECAY_SLOW)

    p_f = DECAY_FAST ** np.arange(CHUNK, dtype=np.float64)
    inv_f = 1.0 / p_f
    p_s = DECAY_SLOW ** np.arange(CHUNK, dtype=np.float64)
    inv_s = 1.0 / p_s

    carry_f = np.zeros(12, dtype=np.float64)
    carry_s = np.zeros(12, dtype=np.float64)
    for a in range(0, nf, CHUNK):
        b = min(a + CHUNK, nf)
        m = b - a
        pf, ivf = p_f[:m, None], inv_f[:m, None]
        ps, ivs = p_s[:m, None], inv_s[:m, None]
        blk = onsets[a:b]
        cf = np.cumsum(blk * ivf, axis=0) * pf + carry_f[None, :] * (pf * DECAY_FAST)
        cs = np.cumsum(blk * ivs, axis=0) * ps + carry_s[None, :] * (ps * DECAY_SLOW)
        acc_f[a:b] = cf
        acc_s[a:b] = cs
        carry_f = cf[-1]
        carry_s = cs[-1]

    sf = 120.0 / np.maximum(eff_f, 60.0)[:, None]
    ss = 120.0 / np.maximum(eff_s, 60.0)[:, None]
    feat_f = np.minimum(acc_f * sf, 2.0)
    feat_s = np.minimum(acc_s * ss, 2.0)

    # Forward-fill across non-fight frames (ms != 2 preserves last computed profile state!)
    # Index of most recent fight frame <= t:
    fight_pos = np.cumsum(fight, dtype=np.int64) - 1
    valid = fight_pos >= 0
    if valid.any():
        fp = fight_pos[valid]
        out[valid, :12] = feat_f[fp]
        out[valid, 12:24] = feat_s[fp]
    return out


def profile_sequence_v14(
    match_state,
    cur_round,
    p1_wins,
    p2_wins,
    act,
    x,
    y,
    char,
    face,
    weather=None,
    displayed_weather=None,
) -> np.ndarray:
    """Compute causal float32 [F, 2, 48] opponent profile over a match sequence of length F.

    `out[t, side]` is the 48-dim opponent profile for viewer `side` (profiling opponent `1 - side`)
    using strictly frames `[0..t]`, gated on `match_state == 2`, persistent across rounds.
    Guaranteed numerical parity (< 1e-5, typically < 1e-7) with LiveOpponentProfileV14.
    """
    ms = np.asarray(match_state, dtype=np.int64)
    cr = np.asarray(cur_round, dtype=np.int64)
    w1 = np.asarray(p1_wins, dtype=np.int64)
    w2 = np.asarray(p2_wins, dtype=np.int64)
    act_a = np.asarray(act, dtype=np.int64)     # [F, 2]
    x_a = np.asarray(x, dtype=np.float64)       # [F, 2]
    y_a = np.asarray(y, dtype=np.float64)       # [F, 2]
    ch_a = np.asarray(char, dtype=np.int64)     # [F, 2]
    fc_a = np.asarray(face, dtype=np.int64)     # [F, 2]
    F = len(ms)
    out = np.zeros((F, 2, OPP_PROFILE_DIM), dtype=np.float32)
    if F == 0:
        return out

    cls_lut, cls_lut_np = _get_class_lut()
    hit_lut = _get_hit_tag_lut()

    # Detect round key changes on fight frames
    rkey_int = (cr << 16) | ((w1 & 0xFF) << 8) | (w2 & 0xFF)
    fight = (ms == 2)
    f_idx = np.flatnonzero(fight)
    round_chg = np.zeros(F, dtype=bool)
    if len(f_idx):
        rk_f = rkey_int[f_idx]
        rc_f = np.ones(len(f_idx), dtype=bool)
        if len(f_idx) > 1:
            rc_f[1:] = rk_f[1:] != rk_f[:-1]
        round_chg[f_idx] = rc_f

    # Match exposure [46..47] is identical for both sides
    fight_cum = np.cumsum(fight, dtype=np.int64)
    rounds_cum = np.cumsum(round_chg, dtype=np.int64)
    exp_46 = np.log1p(fight_cum.astype(np.float64) / 3600.0)
    exp_47 = rounds_cum.astype(np.float64) / 2.0

    ms_list = ms.tolist()
    cr_list = cr.tolist()
    w1_list = w1.tolist()
    w2_list = w2.tolist()
    if weather is not None:
        wx_a = np.asarray(weather, dtype=np.int64)
        if displayed_weather is not None:
            dw_a = np.asarray(displayed_weather, dtype=np.int64)
            wvis_a = np.where((wx_a >= 0) & (wx_a < CLEAR) & (dw_a == AURORA), AURORA, wx_a)
        else:
            wvis_a = wx_a
        wvis_list = wvis_a.tolist()
    else:
        wvis_list = None

    for side in (0, 1):
        opp = 1 - side
        # Vectorized Block 0 [0..23]
        ema24 = _chunked_ema_24d(ms, act_a[:, opp], fc_a[:, opp] != 0, round_chg, cls_lut_np)
        out[:, side, :24] = ema24.astype(np.float32)
        out[:, side, 46] = exp_46.astype(np.float32)
        out[:, side, 47] = exp_47.astype(np.float32)

        # Event-based Blocks 1..4 [24..45] via exact same recurrence as _SideTracker
        ma_l = act_a[:, side].tolist()
        mx_l = x_a[:, side].tolist()
        my_l = y_a[:, side].tolist()
        oa_l = act_a[:, opp].tolist()
        oc_l = ch_a[:, opp].tolist()
        ox_l = x_a[:, opp].tolist()
        oy_l = y_a[:, opp].tolist()
        ok_l = (fc_a[:, opp] != 0).tolist()

        ev_buf = np.zeros((F, 22), dtype=np.float64)
        gkd_c0 = gkd_c1 = gkd_c2 = gkd_w = 0.0
        gkd_n = 0
        gkd_rev_c = gkd_rev_w = 0.0
        gkd_rev_timer = 0
        gkd_rev_counted = False
        at_c0 = at_c1 = at_c2 = at_w = 0.0
        at_n = 0
        opp_air_hs = False
        bs_c0 = bs_c1 = bs_c2 = bs_c3 = bs_c4 = bs_w = 0.0
        bs_n = 0
        bs_timer = 0
        bs_resolved = True
        hs_c0 = hs_c1 = hs_c2 = hs_c3 = hs_c4 = hs_c5 = hs_w = 0.0
        hs_n = 0
        last_rk = None
        prev_oa = -1
        prev_ma = -1
        cur_row = [0.0] * 22

        for t in range(F):
            if ms_list[t] != 2:
                prev_oa = -1
                prev_ma = -1
                gkd_rev_timer = 0
                gkd_rev_counted = False
                opp_air_hs = False
                bs_timer = 0
                bs_resolved = True
                ev_buf[t] = cur_row
                continue

            rk = (cr_list[t], w1_list[t], w2_list[t])
            if last_rk != rk:
                prev_oa = -1
                prev_ma = -1
                gkd_rev_timer = 0
                gkd_rev_counted = False
                opp_air_hs = False
                bs_timer = 0
                bs_resolved = True
                last_rk = rk

            dirty = False
            oa = oa_l[t]
            ma = ma_l[t]
            ok = ok_l[t]

            if ok:
                # Ground KD wakeup/tech (skip Diamond Dust w_vis==15 where 199 is forced!)
                w_v = wvis_list[t] if wvis_list is not None else CLEAR
                if (
                    w_v != DIAMOND_DUST
                    and oa in (ACT_GKD_FWD, ACT_GKD_BACK, ACT_GKD_NEUTRAL)
                    and oa != prev_oa
                ):
                    g = GAMMA_GKD
                    gkd_c0 = gkd_c0 * g + (1.0 if oa == ACT_GKD_FWD else 0.0)
                    gkd_c1 = gkd_c1 * g + (1.0 if oa == ACT_GKD_BACK else 0.0)
                    gkd_c2 = gkd_c2 * g + (1.0 if oa == ACT_GKD_NEUTRAL else 0.0)
                    gkd_w = gkd_w * g + 1.0
                    gkd_n += 1
                    dirty = True

                if prev_oa in (ACT_GKD_FWD, ACT_GKD_BACK, ACT_GKD_NEUTRAL) and oa not in (
                    ACT_GKD_FWD, ACT_GKD_BACK, ACT_GKD_NEUTRAL
                ):
                    g = GAMMA_GKD
                    gkd_rev_c *= g
                    gkd_rev_w = gkd_rev_w * g + 1.0
                    gkd_rev_timer = GKD_REV_WINDOW
                    gkd_rev_counted = False
                    dirty = True

                if gkd_rev_timer > 0:
                    if not gkd_rev_counted and 500 <= oa < 700:
                        gkd_rev_c += 1.0
                        gkd_rev_counted = True
                        dirty = True
                    gkd_rev_timer -= 1

                # Air-tech
                if oa == ACT_AIRTECH_FWD and prev_oa != ACT_AIRTECH_FWD:
                    g = GAMMA_AIRTECH
                    at_c0 = at_c0 * g + 1.0
                    at_c1 *= g
                    at_c2 *= g
                    at_w = at_w * g + 1.0
                    at_n += 1
                    opp_air_hs = False
                    dirty = True
                elif oa == ACT_AIRTECH_BACK and prev_oa != ACT_AIRTECH_BACK:
                    g = GAMMA_AIRTECH
                    at_c0 *= g
                    at_c1 = at_c1 * g + 1.0
                    at_c2 *= g
                    at_w = at_w * g + 1.0
                    at_n += 1
                    opp_air_hs = False
                    dirty = True
                elif 50 <= oa <= 96 and oy_l[t] > 0.0:
                    opp_air_hs = True
                elif opp_air_hs and (
                    oa in (97, 98, 99)
                    or (oy_l[t] <= 0.0 and not (50 <= oa <= 96) and not (100 <= oa <= 114))
                ):
                    g = GAMMA_AIRTECH
                    at_c0 *= g
                    at_c1 *= g
                    at_c2 = at_c2 * g + 1.0
                    at_w = at_w * g + 1.0
                    at_n += 1
                    opp_air_hs = False
                    dirty = True

                # Post-blockstring
                if 150 <= prev_oa <= 166 and not (150 <= oa <= 166):
                    if not (50 <= oa <= 114) and oa not in (143, 145):
                        g = GAMMA_POSTBS
                        bs_c0 *= g
                        bs_c1 *= g
                        bs_c2 *= g
                        bs_c3 *= g
                        bs_c4 *= g
                        bs_w = bs_w * g + 1.0
                        bs_n += 1
                        bs_timer = POSTBS_WINDOW
                        bs_resolved = False
                        dirty = True

                if bs_timer > 0 and not bs_resolved:
                    if 300 <= oa < 400:
                        bs_c0 += 1.0
                        bs_resolved = True
                        dirty = True
                    elif 400 <= oa < 600:
                        bs_c1 += 1.0
                        bs_resolved = True
                        dirty = True
                    elif (6 <= oa <= 9) or (oa == 11) or (202 <= oa <= 215) or (oa in (218, 219)):
                        bs_c2 += 1.0
                        bs_resolved = True
                        dirty = True
                    elif oa == 201:
                        bs_c3 += 1.0
                        bs_resolved = True
                        dirty = True
                    elif (220 <= oa <= 226) or (600 <= oa < 700):
                        bs_c4 += 1.0
                        bs_resolved = True
                        dirty = True
                    elif (150 <= oa <= 166) or (50 <= oa <= 114) or oa in (143, 145):
                        bs_resolved = True
                    bs_timer -= 1
                elif bs_timer > 0:
                    bs_timer -= 1

                prev_oa = oa
            else:
                prev_oa = -1

            # Self hit-source attribution
            hit_ev = (ma in (143, 145) and prev_ma not in (143, 145)) or (
                (50 <= ma <= 114) and not (50 <= prev_ma <= 114)
            )
            if hit_ev:
                hcls = _classify_hit_source(
                    ma, prev_ma, mx_l[t], my_l[t], oa, oc_l[t], ox_l[t], oy_l[t], ok, hit_lut
                )
                g = GAMMA_HITSRC
                hs_c0 = hs_c0 * g + (1.0 if hcls == 0 else 0.0)
                hs_c1 = hs_c1 * g + (1.0 if hcls == 1 else 0.0)
                hs_c2 = hs_c2 * g + (1.0 if hcls == 2 else 0.0)
                hs_c3 = hs_c3 * g + (1.0 if hcls == 3 else 0.0)
                hs_c4 = hs_c4 * g + (1.0 if hcls == 4 else 0.0)
                hs_c5 = hs_c5 * g + (1.0 if hcls == 5 else 0.0)
                hs_w = hs_w * g + 1.0
                hs_n += 1
                dirty = True

            prev_ma = ma

            if dirty:
                if gkd_w > 0.0:
                    inv = 1.0 / gkd_w
                    cur_row[0], cur_row[1], cur_row[2] = gkd_c0 * inv, gkd_c1 * inv, gkd_c2 * inv
                if gkd_rev_w > 0.0:
                    cur_row[3] = gkd_rev_c / gkd_rev_w
                cur_row[4] = 1.0 - (GAMMA_GKD ** gkd_n) if gkd_n > 0 else 0.0

                if at_w > 0.0:
                    inv = 1.0 / at_w
                    cur_row[5], cur_row[6], cur_row[7] = at_c0 * inv, at_c1 * inv, at_c2 * inv
                cur_row[8] = 1.0 - (GAMMA_AIRTECH ** at_n) if at_n > 0 else 0.0

                if bs_w > 0.0:
                    inv = 1.0 / bs_w
                    cur_row[9], cur_row[10], cur_row[11] = bs_c0 * inv, bs_c1 * inv, bs_c2 * inv
                    cur_row[12], cur_row[13] = bs_c3 * inv, bs_c4 * inv
                cur_row[14] = 1.0 - (GAMMA_POSTBS ** bs_n) if bs_n > 0 else 0.0

                if hs_w > 0.0:
                    inv = 1.0 / hs_w
                    cur_row[15], cur_row[16], cur_row[17] = hs_c0 * inv, hs_c1 * inv, hs_c2 * inv
                    cur_row[18], cur_row[19], cur_row[20] = hs_c3 * inv, hs_c4 * inv, hs_c5 * inv
                cur_row[21] = 1.0 - (GAMMA_HITSRC ** hs_n) if hs_n > 0 else 0.0

            ev_buf[t] = cur_row

        out[:, side, 24:46] = ev_buf.astype(np.float32)

    return out


def profile_match_v14(block, f0: int, f1: int) -> np.ndarray:
    """Compute float32 [f1 - f0, 2, 48] causal opponent profile for match slice [f0, f1) of a Block."""
    c = block.cache
    meta = np.asarray(c.frame_meta[f0:f1], dtype=np.int64)
    return profile_sequence_v14(
        meta[:, 5],                       # match_state
        meta[:, 6],                       # current_round
        meta[:, 7],                       # p1_wins
        meta[:, 8],                       # p2_wins
        c.p_u16[f0:f1, :, 0],             # action
        c.p_f32[f0:f1, :, 0],             # x
        c.p_f32[f0:f1, :, 1],             # y
        c.p_i8[f0:f1, :, 1],              # character
        c.p_i8[f0:f1, :, 0],              # face
        weather=meta[:, 0],               # weather
        displayed_weather=meta[:, 1],     # displayed_weather (for Aurora-fair Diamond Dust gating)
    )
