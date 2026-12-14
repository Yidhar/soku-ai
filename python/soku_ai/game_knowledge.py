"""Static game knowledge for the v12 model: fixed (not learned) descriptors read from the game's own pattern files.

Table: game_knowledge_v2.npz next to this module (package data; v1 kept, KNOWLEDGE_FILES), built by tools/build_game_knowledge.py from
data/character/<name>/<name>.pat. Per (character, action, sequence, pose): duration, offset in the sequence,
attack box yes/no, image, frame flags (fflags) and attack flags (aflags); per (character, action) a descriptor.

Three uses (model_v12):
  A  ACTION descriptor of both fighters' current action (NA dims, `action_matrix`), looked up inside the network
     from the action tensor (a fixed buffer next to the learned action embedding). Needs only the action id.
  B  FIGHTER dynamics (KB_PER_FIGHTER dims per fighter, `fighter_knowledge`, numeric block tail): where the
     fighter is inside its current sequence and what that means: frames until the next attack box, until the
     current attack box ends, until the sequence ends, plus the flag bits of the current pose. The frame packet
     carries action / sequence / pose of both fighters and `sub` (frames into the pose) of mine; the opponent's
     `sub` is hidden by the fair view (env.Delay), so its position inside the pose comes from the extension
     packet's motion frame counter (ExtFighter.frame = frames since the sequence began; on looping sequences it
     keeps counting, the pose is at frame % length). Without an extension packet the opponent's position is the
     start of its pose (pos_exact = 0) and the remaining-frame dims are upper bounds by up to the pose length.
  C  OBJECT dynamics (OBJ_KN_DIM dims per object token, `object_knowledge`): objects use their owner's pattern
     file (actions 800+), but the extension packet has no sequence / pose for objects, so the pose is found
     from (action, image, frame counter, flags): candidates with that image whose frames cover the counter
     (mod the length on looping sequences) and whose fflags / aflags equal the packet's. Resolved when every
     remaining candidate gives the same answer.

Identities measured on 2140 human replays with extension packets (see the report of the change that added this
module): ExtFighter.image == pat image + 85 for all 20 characters (IMAGE_OFFSET); ExtFighter.frame % sequence
length == offset(pose) + sub on 99.9 % of fighter frames; fighter frame / attack flags equal the pat flags of the
pose. Frame counts are animation frames: hitstop and time stop pause them.

Flag bits (FIGHTER_FFLAG_BITS / FIGHTER_AFLAG_BITS) and how each was identified:
  th123_ai scripts (python/soku_ai/th123ai_scripts.zip, their comments): fflags 0 standing and 2 airborne
  ("standing or in the air -> expect a mid"), 5 can act ("if not 2^5: cannot act, send no keys"), 6 counter hit
  on hit (script_ai FF_CH_ON_HIT), 10 grazing ("already grazing"), 11 guarding ("opponent guarding, probably"),
  13 / 14 invulnerability (the script does not attack when they are set; bit 15 never occurs in pat data),
  21 high-jump cancellable ("HJC"); aflags 1 ("mid" in the guard script), 13 (attack flag the guard script reacts
  to), 14 answered with a standing guard, 15 answered with a crouching guard, 19 charged attack ("charge: wait
  for 2^19"), 22 grazable ("graze into it").
  Frame-weighted share in the pat data per action range: fflags 1 crouching (crouch guard 45 % of guard frames),
  3 down (knock-down / wake-up), 4 guard possible (moves 95 %, guard 100 %), 7 (spell cards only, 36 %: super
  armour by SokuLib's naming, not verified), 12 (hit-stun 39 %: grab invulnerability by SokuLib's naming, not
  verified).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# v2 (2026-12-11): same columns and widths as v1; action descriptors of attacks cover the whole sequence chain
# (v1 read only the first non-looping sequence: 265 of 712 fighter attacks 300..799 had has_attack = 0), and the
# next-attack lookahead of a fighter's startup sequences crosses into the later sequence that holds the hit.
KNOWLEDGE_VERSION = "game_knowledge_v2"
KNOWLEDGE_FILES = {"game_knowledge_v1": "game_knowledge_v1.npz", "game_knowledge_v2": "game_knowledge_v2.npz"}
KNOWLEDGE_FILE = KNOWLEDGE_FILES[KNOWLEDGE_VERSION]
IMAGE_OFFSET = 85                  # extension packet image id = pat image index + 85 (all characters)
NO_END = 1 << 20                   # run end of a looping sequence that has an attack box on every frame
N_CHARS = 20
N_ACTIONS = 2049                   # the network's action range (model_v12 clamps action ids to 0..2048)

# c{c}_pose columns
(P_OFF, P_DUR, P_TOTAL, P_LOOP, P_ATK, P_NEXT, P_RUN_END, P_IMAGE, P_FFLAGS, P_AFLAGS, P_SEQ_ATK, P_NSEQ,
 P_REP) = range(13)

ACTION_AFLAG_BITS = (("af_mid", 1), ("af_stand_guard", 14), ("af_crouch_guard", 15), ("af_charged", 19),
                     ("af_grazable", 22))
ACTION_FFLAG_SHARES = (("ff_invul", (13, 14)), ("ff_counter_hit", (6,)), ("ff_armor", (7,)), ("ff_graze", (10,)),
                       ("ff_air", (2,)), ("ff_can_act", (5,)))
ACTION_DESC_NAMES = (
    "known", "total", "loops", "n_sequences", "has_attack", "startup", "active", "recovery", "damage",
    "hit_stop_opp", "block_stop_opp", "attack_level", "untech", "proration", "limit", "spirit_damage",
    "reach_fwd", "reach_up", "reach_down", "hurt_fwd", "hurt_up",
) + tuple(n for n, _ in ACTION_FFLAG_SHARES) + tuple(n for n, _ in ACTION_AFLAG_BITS)
NA = len(ACTION_DESC_NAMES)        # 32

FIGHTER_FFLAG_BITS = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 21)
# V14 extra fighter FrameFlag masks (P0-10 fix: removed dead bit 8 [0 poses], dead fighter bit 19 [0 fighter poses],
# and collapsed identical bits 15/16/17 [39 identical parry poses] into one union mask `ff_parry_any`, adding genuinely
# active non-V13 fighter flags from SokuLib FrameData.hpp:48-73):
#   bit 9 guardPoint (27 poses), bits 15|16|17 parry_any (39 poses), bit 18 invShoot (1 pose),
#   bit 20 flipVelocity (1,908 poses), bit 22 unk400000 (98 poses), bit 23 unk800000 (749 poses).
FIGHTER_FFLAG_EXTRA_V14_SPECS = (
    ("ff_guard_point", 1 << 9),
    ("ff_parry_any", (1 << 15) | (1 << 16) | (1 << 17)),
    ("ff_inv_shoot", 1 << 18),
    ("ff_flip_velocity", 1 << 20),
    ("ff_unk22", 1 << 22),
    ("ff_unk23", 1 << 23),
)
FIGHTER_FFLAG_EXTRA_V14 = tuple(name for name, _ in FIGHTER_FFLAG_EXTRA_V14_SPECS)
FIGHTER_FFLAG_MASKS_V14 = tuple(1 << b for b in FIGHTER_FFLAG_BITS) + tuple(m for _, m in FIGHTER_FFLAG_EXTRA_V14_SPECS)
FIGHTER_FFLAG_BITS_V14 = FIGHTER_FFLAG_BITS + (9, 15, 18, 20, 22, 23)
FIGHTER_AFLAG_BITS = (1, 13, 14, 15, 19, 22)
FIGHTER_DYN_NAMES = ("resolved", "pos_exact", "attack_now", "attack_ahead", "until_attack", "active_left",
                     "seq_left", "seq_loops")
KB_PER_FIGHTER = len(FIGHTER_DYN_NAMES) + len(FIGHTER_FFLAG_BITS) + len(FIGHTER_AFLAG_BITS)              # 28
PROXY_ATK_COLS_V14 = ("proxy_attack_expected", "proxy_startup_rem", "proxy_reach_fwd", "proxy_graze_class")
# Static body proxy-attack telegraph table for puppet/trap starters whose attack boxes live on spawned objects:
# (char, action) -> (expected=1.0, startup_frames, reach_fwd_px, graze_class=1.0)
PROXY_ATTACK_TABLE_V14 = {
    (3, 301): (1.0, 10.0, 160.0, 1.0),
    (3, 302): (1.0, 14.0, 220.0, 1.0),
    (3, 304): (1.0, 13.0, 150.0, 1.0),
    (3, 307): (1.0, 14.0, 160.0, 1.0),
    (3, 308): (1.0, 16.0, 210.0, 1.0),
    (3, 309): (1.0, 14.0, 150.0, 1.0),
    (3, 408): (1.0, 16.0, 240.0, 1.0),
    (3, 418): (1.0, 18.0, 260.0, 1.0),
    (4, 307): (1.0, 14.0, 150.0, 1.0),
    (4, 309): (1.0, 11.0, 140.0, 1.0),
    (4, 408): (1.0, 16.0, 200.0, 1.0),
    (19, 303): (1.0, 12.0, 160.0, 1.0),
    (19, 304): (1.0, 16.0, 180.0, 1.0),
    (19, 305): (1.0, 14.0, 150.0, 1.0),
}
PROXY_ATTACK_SEQ_STARTUP_V14 = {
    (3, 302, 1): 20.0,
}
KB_PER_FIGHTER_V14 = len(FIGHTER_DYN_NAMES) + len(FIGHTER_FFLAG_MASKS_V14) + len(FIGHTER_AFLAG_BITS) + 4  # 38
KB_DIM = 2 * KB_PER_FIGHTER                                                                     # 56 (me, opp)
# The numeric block tail of a v12 model with game knowledge: A of me, A of the opponent, B of me, B of the opponent.
KN_NUMERIC_DIM = 2 * NA + KB_DIM                                                                # 120
OBJ_KN_NAMES = ("resolved", "until_attack", "attack_ahead", "waiting")
OBJ_KN_DIM = len(OBJ_KN_NAMES)     # 4
WAKEUP_ACTIONS = frozenset((97, 98, 99, 197, 198, 199))
_TECH_CHAIN_ACTIONS = frozenset((197, 198, 199))
_INF_SEQ_SENTINEL = 9000

# [2, 14] masks: row 0 fflags bits, row 1 aflags bits (padded with 0); _FLAG_SEL picks the real ones.
_FLAG_MASKS = np.zeros((2, len(FIGHTER_FFLAG_BITS)), dtype=np.int64)
_FLAG_MASKS[0] = [1 << b for b in FIGHTER_FFLAG_BITS]
_FLAG_MASKS[1, :len(FIGHTER_AFLAG_BITS)] = [1 << b for b in FIGHTER_AFLAG_BITS]
_ZERO_KB = [0.0] * (8 + len(FIGHTER_FFLAG_BITS) + len(FIGHTER_AFLAG_BITS))
_FLAG_SEL = np.r_[np.arange(len(FIGHTER_FFLAG_BITS)), len(FIGHTER_FFLAG_BITS) + np.arange(len(FIGHTER_AFLAG_BITS))]

# V14 [2, 20] flag masks for fighter_v14 / fighter_rows_v14 (zero dead bits, zero duplicate bits).
_FLAG_MASKS_V14 = np.zeros((2, len(FIGHTER_FFLAG_MASKS_V14)), dtype=np.int64)
_FLAG_MASKS_V14[0] = list(FIGHTER_FFLAG_MASKS_V14)
_FLAG_MASKS_V14[1, :len(FIGHTER_AFLAG_BITS)] = [1 << b for b in FIGHTER_AFLAG_BITS]
_ZERO_KB_V14 = [0.0] * KB_PER_FIGHTER_V14
_FLAG_SEL_V14 = np.r_[np.arange(len(FIGHTER_FFLAG_MASKS_V14)),
                      len(FIGHTER_FFLAG_MASKS_V14) + np.arange(len(FIGHTER_AFLAG_BITS))]
_PROXY_ATK_LUT_V14 = np.zeros((N_CHARS, N_ACTIONS, 4), dtype=np.float64)
_PROXY_ATK_PY_V14 = {}
_PROXY_SEQ_ST_LUT_V14 = np.full((N_CHARS, N_ACTIONS, 4), -1.0, dtype=np.float64)
for (_pch, _pac), (_pexp, _pst, _preach, _pgrz) in PROXY_ATTACK_TABLE_V14.items():
    _PROXY_ATK_LUT_V14[_pch, _pac] = (_pexp, _pst, _preach / 640.0, _pgrz)
    _PROXY_ATK_PY_V14[(_pch << 16) | _pac] = (float(_pexp), float(_pst), float(_preach) / 640.0, float(_pgrz))
    _PROXY_SEQ_ST_LUT_V14[_pch, _pac, 0] = float(_pst)
for (_pch, _pac, _psq), _pst_sq in PROXY_ATTACK_SEQ_STARTUP_V14.items():
    if 0 <= _psq < 4:
        _PROXY_SEQ_ST_LUT_V14[_pch, _pac, _psq] = float(_pst_sq)


def _gkey(char, action, seq, pose):
    return (np.asarray(char, dtype=np.int64) << 48) | (np.asarray(action, dtype=np.int64) << 32) \
        | (np.asarray(seq, dtype=np.int64) << 16) | np.asarray(pose, dtype=np.int64)


class GameKnowledge:
    def __init__(self, path=None, version=None):
        """`path`: an explicit table file; else the shipped file of `version` (KNOWLEDGE_FILES; default the
        current KNOWLEDGE_VERSION)."""
        if path is None:
            v = version or KNOWLEDGE_VERSION
            if v not in KNOWLEDGE_FILES:
                raise ValueError(f"unknown game knowledge version {v!r}; known: {sorted(KNOWLEDGE_FILES)}")
            path = Path(__file__).with_name(KNOWLEDGE_FILES[v])
        p = Path(path)
        with np.load(p, allow_pickle=False) as z:
            self.version = str(z["version"])
            keys, rows = [], []
            amat = np.zeros((N_CHARS * N_ACTIONS, NA), dtype=np.float32)
            for c in range(N_CHARS):
                pk = np.asarray(z[f"c{c}_pkey"], dtype=np.int64)
                keys.append((np.int64(c) << 48) | pk)
                rows.append(np.asarray(z[f"c{c}_pose"], dtype=np.int64))
                ak = np.asarray(z[f"c{c}_akey"], dtype=np.int64)
                ad = np.asarray(z[f"c{c}_adesc"], dtype=np.float32)
                ok = ak < N_ACTIONS - 1          # slot 2048 (clamped ids) stays unknown
                amat[c * N_ACTIONS + ak[ok]] = ad[ok]
            tables = {k: np.asarray(z[k]) for k in ("obj_gkey", "obj_ginfo", "obj_code") if k in z.files}
        self.keys = np.concatenate(keys)
        self.rows = np.concatenate(rows)
        assert (np.diff(self.keys) > 0).all()
        self.action_matrix = amat
        self._by_image_d = None
        self._rows_py = [tuple(r) for r in self.rows.tolist()]
        self._row_of_key = dict(zip(self.keys.tolist(), self._rows_py))
        # Vectorized object lookup: rows sorted by group key (char, action, image), one [start, start + count)
        # range per group.
        gk = (self.keys >> 48 << 40) | (((self.keys >> 32) & 0xFFFF) << 20) | self.rows[:, P_IMAGE]
        order = np.argsort(gk, kind="stable")
        self._gkeys, self._gstart, self._gcount = np.unique(gk[order], return_index=True, return_counts=True)
        r = self.rows
        self._c_off, self._c_dur, self._c_total = r[order, P_OFF], r[order, P_DUR], r[order, P_TOTAL]
        self._c_loop = r[order, P_LOOP] != 0
        self._c_atk = r[order, P_ATK] != 0
        self._c_next = r[order, P_NEXT]
        self._c_ff = r[order, P_FFLAGS] & 0xFFFFFFFF
        self._c_af = r[order, P_AFLAGS] & 0xFFFFFFFF
        self._c_wait = self._c_loop & (r[order, P_SEQ_ATK] == 0)
        # fused per-candidate values of `objects`: t = frame % mod (mod = length on looping sequences, else
        # larger than any frame counter), flags as one key, the answer code without the countdown part
        self._c_mod = np.where(self._c_loop & (self._c_total > 0), self._c_total, np.int64(1) << 40)
        self._c_fa = (self._c_ff << 32) | self._c_af
        self._c_need = ~self._c_atk & (self._c_next >= 0)
        self._c_base = (self._c_atk | (self._c_next >= 0)).astype(np.int64) * 2 + self._c_wait
        # Per-group frame tables (built by tools/build_game_knowledge.py with `object_frame_tables`):
        # obj_ginfo[g] = (start in obj_code, F0, L); the answer of an object of group g with frame counter f is
        # obj_code[start + (f if f < F0 else F0 + (f - F0) % L)]; L == 0: no table (too long a period).
        if len(tables) != 3:
            tables = dict(zip(("obj_gkey", "obj_ginfo", "obj_code"), self.object_frame_tables()))
        if not np.array_equal(tables["obj_gkey"], self._gkeys):
            raise ValueError("game knowledge: object frame tables do not match the pose table")
        self._g_info = np.asarray(tables["obj_ginfo"], dtype=np.int64)
        self._g_code = np.asarray(tables["obj_code"], dtype=np.int64)
        # V14 wakeup/tech tail table & P0-9 final-sequence wakeup table for ground tech (197, 198, 199).
        self._wakeup_after = {}
        self._wakeup_final_seq = {}
        self._wakeup_final_seq_arr = np.full((N_CHARS, 3), -1, dtype=np.int64)
        for c in range(N_CHARS):
            for a in _TECH_CHAIN_ACTIONS:
                # collect unique sequences present for (c, a)
                seqs_info = {}
                for s in range(16):
                    r0 = self._row_of_key.get((c << 48) | (a << 32) | (s << 16))
                    if r0 is not None:
                        seqs_info[s] = (int(r0[P_TOTAL]), bool(r0[P_LOOP]))
                if not seqs_info:
                    continue
                ordered = sorted(seqs_info)
                s_last = ordered[-1]
                tot_last, lp_last = seqs_info[s_last]
                if (not lp_last) and tot_last < _INF_SEQ_SENTINEL:
                    self._wakeup_final_seq[(c, a)] = s_last
                    self._wakeup_final_seq_arr[c, a - 197] = s_last
                suffix = 0
                valid_tail = True
                for s in reversed(ordered):
                    tot, lp = seqs_info[s]
                    self._wakeup_after[(c, a, s)] = suffix if valid_tail else -1
                    if lp or tot >= _INF_SEQ_SENTINEL:
                        valid_tail = False
                    else:
                        suffix += tot
        # P0-5 static non-grazable / melee object lookup derived directly from game_knowledge_v2 object poses:
        # True (1) iff (char, obj_act >= 800) has ANY pose with non-zero attack flags and af_grazable (bit 22) == 0.
        ch_all = self.keys >> 48
        ac_all = (self.keys >> 32) & 0xFFFF
        af_all = self.rows[:, P_AFLAGS].astype(np.int64) & 0xFFFFFFFF
        melee_obj_mask = (ac_all >= 800) & (ac_all < N_ACTIONS) & (af_all != 0) & ((af_all & (1 << 22)) == 0)
        self._obj_melee_ever_tbl = np.zeros((N_CHARS, N_ACTIONS), dtype=np.uint8)
        if melee_obj_mask.any():
            mc = ch_all[melee_obj_mask]
            ma = ac_all[melee_obj_mask]
            valid_m = (mc >= 0) & (mc < N_CHARS) & (ma >= 0) & (ma < N_ACTIONS)
            self._obj_melee_ever_tbl[mc[valid_m], ma[valid_m]] = 1
        melee_coords = np.nonzero(self._obj_melee_ever_tbl)
        self._obj_melee_ever_set = frozenset(zip(melee_coords[0].tolist(), melee_coords[1].tolist()))

    @property
    def _by_image(self):
        """(char, action, image) -> row indices (for the scalar reference `object`)."""
        if self._by_image_d is None:
            d = {}
            ch = (self.keys >> 48).tolist()
            ac = ((self.keys >> 32) & 0xFFFF).tolist()
            for i, k in enumerate(zip(ch, ac, self.rows[:, P_IMAGE].tolist())):
                d.setdefault(k, []).append(i)
            self._by_image_d = d
        return self._by_image_d

    def object_frame_tables(self, max_len=4096):
        """(group keys, [G, 3] (start, F0, L), codes): per (char, action, image) group the answer code of
        `objects` for every frame counter value up to its period: F0 = the end of the group's non-looping
        candidates, L = the lcm of its looping candidates' lengths (1 without loops). Code: until * 4 +
        attack_ahead * 2 + waiting when every candidate whose frames cover the counter agrees, -1 when none
        does, -2 when they disagree (the object's flags decide: `objects` falls back to the pair computation)."""
        import math
        info = np.zeros((len(self._gkeys), 3), dtype=np.int64)
        codes, pos = [], 0
        big = np.int64(1) << 40
        for g, (s0, n) in enumerate(zip(self._gstart.tolist(), self._gcount.tolist())):
            sl = slice(s0, s0 + n)
            loop = self._c_mod[sl] < big
            F0 = int((self._c_off[sl] + self._c_dur[sl])[~loop].max()) if (~loop).any() else 0
            L = 1
            for t in set(self._c_mod[sl][loop].tolist()):
                L = L * t // math.gcd(L, t)
                if L > max_len:
                    break
            if L > max_len or F0 > max_len:
                info[g] = (0, 0, 0)
                continue
            f = np.arange(F0 + L, dtype=np.int64)
            t = f[None, :] % self._c_mod[sl, None]
            off = self._c_off[sl, None]
            timing = (t >= off) & (t < off + self._c_dur[sl, None])
            code = np.where(self._c_need[sl, None], np.clip(self._c_next[sl, None] - t, 0, 120) * 4, 0)                 + self._c_base[sl, None]
            cmin = np.where(timing, code, big).min(0)
            cmax = np.where(timing, code, -1).max(0)
            c = np.where(~timing.any(0), -1, np.where(cmin == cmax, cmin, -2))
            codes.append(c.astype(np.int32))
            info[g] = (pos, F0, L)
            pos += len(c)
        return self._gkeys.copy(), info, np.concatenate(codes)

    # -- A ---------------------------------------------------------------------------------------------------
    def action_rows(self, char, action):
        """float32 [N, NA]: the action descriptors (zero rows: unknown, or action ids past 2047)."""
        c = np.clip(np.asarray(char, dtype=np.int64), 0, N_CHARS - 1)
        a = np.clip(np.asarray(action, dtype=np.int64), 0, N_ACTIONS - 1)
        return self.action_matrix[c * N_ACTIONS + a]

    # -- B ---------------------------------------------------------------------------------------------------
    def fighter(self, valid, char, action, seq, pose, sub, sub_exact, ext_frame, use_ext):
        """float32 [N, KB_PER_FIGHTER] (FIGHTER_DYN_NAMES, then the fflags / aflags bits of the current pose).
        Per row: valid (the fighter is visible), its character / action / sequence / pose, `sub` (frames into
        the pose; 0 when hidden) and whether it is exact, the extension packet's motion frame counter and
        whether to use it (an extension packet exists). Rows the table does not know are zero. Arguments are
        int64 / bool arrays (or sequences) of one length."""
        valid = np.asarray(valid, dtype=np.bool_)
        key = (np.asarray(char, dtype=np.int64) << 48) | (np.asarray(action, dtype=np.int64) << 32)             | (np.asarray(seq, dtype=np.int64) << 16) | np.asarray(pose, dtype=np.int64)
        idx = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        known = valid & (self.keys[idx] == key)
        r = self.rows[idx]
        off, dur, total = r[:, P_OFF], r[:, P_DUR], r[:, P_TOTAL]
        loop = r[:, P_LOOP] != 0
        t = off + np.minimum(np.maximum(np.asarray(sub, dtype=np.int64), 0), np.maximum(dur - 1, 0))
        ef = np.asarray(ext_frame, dtype=np.int64)
        t_ext = np.where(loop & (total > 0), ef % np.maximum(total, 1), ef)
        ext_ok = np.asarray(use_ext, dtype=np.bool_) & (t_ext >= off) & (t_ext < off + dur)
        t = np.where(ext_ok, t_ext, t)
        atk = r[:, P_ATK] != 0
        nxt = r[:, P_NEXT]
        out = np.empty((key.shape[0], KB_PER_FIGHTER), dtype=np.float64)
        out[:, 0] = 1.0
        out[:, 1] = ext_ok | np.asarray(sub_exact, dtype=np.bool_)
        out[:, 2] = atk
        out[:, 3] = atk | (nxt >= 0)
        out[:, 4] = np.where(~atk & (nxt >= 0), np.clip((nxt - t) / 60.0, 0.0, 2.0), 0.0)
        out[:, 5] = np.where(atk, np.clip((r[:, P_RUN_END] - t) / 30.0, 0.0, 2.0), 0.0)
        out[:, 6] = np.where(loop, 0.0, np.clip((total - t) / 60.0, 0.0, 2.0))
        out[:, 7] = loop
        nd = len(FIGHTER_DYN_NAMES)
        out[:, nd:] = (r[:, P_FFLAGS:P_AFLAGS + 1, None] & _FLAG_MASKS).reshape(len(key), -1)[:, _FLAG_SEL] != 0
        out[~known] = 0.0
        return out.astype(np.float32)

    def fighter_rows(self, rows):
        """float32 [N, KB_PER_FIGHTER]: `fighter` of a few fighters in plain Python (the live path: 2 rows per
        frame, where numpy's per-call cost dominates). `rows`: (valid, char, action, seq, pose, sub, sub_exact,
        ext_frame, use_ext) per fighter. Same float64 arithmetic as `fighter`, so the results are identical
        (tests/test_v12.py)."""
        out = []
        for valid, char, action, seq, pose, sub, sub_exact, ef, use_ext in rows:
            r = self._row_of_key.get((char << 48) | (action << 32) | (seq << 16) | pose) if valid else None
            if r is None:
                out.append(_ZERO_KB)
                continue
            off, dur, total, loop = r[P_OFF], r[P_DUR], r[P_TOTAL], r[P_LOOP] != 0
            t = off + min(max(sub, 0), max(dur - 1, 0))
            t_ext = ef % max(total, 1) if (loop and total > 0) else ef
            ext_ok = bool(use_ext) and off <= t_ext < off + dur
            if ext_ok:
                t = t_ext
            atk = r[P_ATK] != 0
            nxt = r[P_NEXT]
            ff, af = r[P_FFLAGS], r[P_AFLAGS]
            out.append([
                1.0, float(ext_ok or bool(sub_exact)), float(atk), float(atk or nxt >= 0),
                min(max((nxt - t) / 60.0, 0.0), 2.0) if (not atk and nxt >= 0) else 0.0,
                min(max((r[P_RUN_END] - t) / 30.0, 0.0), 2.0) if atk else 0.0,
                0.0 if loop else min(max((total - t) / 60.0, 0.0), 2.0),
                float(loop),
            ] + [float(ff >> b & 1) for b in FIGHTER_FFLAG_BITS] + [float(af >> b & 1) for b in FIGHTER_AFLAG_BITS])
        return np.asarray(out, dtype=np.float64).astype(np.float32).reshape(-1, KB_PER_FIGHTER)

    def fighter_v14(self, valid, char, action, seq, pose, sub, sub_exact, ext_frame, use_ext):
        """float32 [N, KB_PER_FIGHTER_V14 (38)]: V14 fighter knowledge with clean extra fflags + proxy-attack telegraph."""
        valid = np.asarray(valid, dtype=np.bool_)
        ch_a = np.asarray(char, dtype=np.int64)
        ac_a = np.asarray(action, dtype=np.int64)
        sq_a = np.asarray(seq, dtype=np.int64)
        key = (ch_a << 48) | (ac_a << 32) | (sq_a << 16) | np.asarray(pose, dtype=np.int64)
        idx = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        known = valid & (self.keys[idx] == key)
        r = self.rows[idx]
        off, dur, total = r[:, P_OFF], r[:, P_DUR], r[:, P_TOTAL]
        loop = r[:, P_LOOP] != 0
        t = off + np.minimum(np.maximum(np.asarray(sub, dtype=np.int64), 0), np.maximum(dur - 1, 0))
        ef = np.asarray(ext_frame, dtype=np.int64)
        t_ext = np.where(loop & (total > 0), ef % np.maximum(total, 1), ef)
        ext_ok = np.asarray(use_ext, dtype=np.bool_) & (t_ext >= off) & (t_ext < off + dur)
        t = np.where(ext_ok, t_ext, t)
        atk = r[:, P_ATK] != 0
        nxt = r[:, P_NEXT]
        out = np.empty((key.shape[0], KB_PER_FIGHTER_V14), dtype=np.float64)
        out[:, 0] = 1.0
        out[:, 1] = ext_ok | np.asarray(sub_exact, dtype=np.bool_)
        out[:, 2] = atk
        out[:, 3] = atk | (nxt >= 0)
        out[:, 4] = np.where(~atk & (nxt >= 0), np.clip((nxt - t) / 60.0, 0.0, 2.0), 0.0)
        out[:, 5] = np.where(atk, np.clip((r[:, P_RUN_END] - t) / 30.0, 0.0, 2.0), 0.0)
        out[:, 6] = np.where(loop, 0.0, np.clip((total - t) / 60.0, 0.0, 2.0))
        out[:, 7] = loop
        nd = len(FIGHTER_DYN_NAMES)
        fl_end = nd + len(FIGHTER_FFLAG_MASKS_V14) + len(FIGHTER_AFLAG_BITS)
        out[:, nd:fl_end] = (r[:, P_FFLAGS:P_AFLAGS + 1, None] & _FLAG_MASKS_V14).reshape(len(key), -1)[:, _FLAG_SEL_V14] != 0
        # 4-dim body proxy-attack telegraph (pre-hitbox warning for puppet/trap starters)
        ok_ca = (ch_a >= 0) & (ch_a < N_CHARS) & (ac_a >= 0) & (ac_a < N_ACTIONS)
        ch_safe = np.where(ok_ca, ch_a, 0)
        ac_safe = np.where(ok_ca, ac_a, 0)
        pr = _PROXY_ATK_LUT_V14[ch_safe, ac_safe]
        is_pr = ok_ca & (pr[:, 0] > 0.5)
        ok_sq = (sq_a >= 0) & (sq_a < 4)
        st_seq = _PROXY_SEQ_ST_LUT_V14[ch_safe, ac_safe, np.where(ok_sq, sq_a, 0)]
        has_st = is_pr & ok_sq & (st_seq >= 0.0)
        out[:, fl_end] = np.where(is_pr, 1.0, 0.0)
        out[:, fl_end + 1] = np.where(has_st, np.clip((st_seq - t) / 60.0, 0.0, 1.0), 0.0)
        out[:, fl_end + 2] = np.where(is_pr, pr[:, 2], 0.0)
        out[:, fl_end + 3] = np.where(is_pr, pr[:, 3], 0.0)
        out[~known] = 0.0
        return out.astype(np.float32)

    def fighter_rows_v14(self, rows):
        """float32 [N, KB_PER_FIGHTER_V14 (38)]: plain-Python twin of `fighter_v14` (exact parity for live_v14)."""
        out = []
        pr_get = _PROXY_ATK_PY_V14.get
        for valid, char, action, seq, pose, sub, sub_exact, ef, use_ext in rows:
            r = self._row_of_key.get((char << 48) | (action << 32) | (seq << 16) | pose) if valid else None
            if r is None:
                out.append(_ZERO_KB_V14)
                continue
            off, dur, total, loop = r[P_OFF], r[P_DUR], r[P_TOTAL], r[P_LOOP] != 0
            t = off + min(max(sub, 0), max(dur - 1, 0))
            t_ext = ef % max(total, 1) if (loop and total > 0) else ef
            ext_ok = bool(use_ext) and off <= t_ext < off + dur
            if ext_ok:
                t = t_ext
            atk = r[P_ATK] != 0
            nxt = r[P_NEXT]
            ff, af = r[P_FFLAGS], r[P_AFLAGS]
            pr = pr_get((int(char) << 16) | int(action))
            if pr is None:
                p0 = p1 = p2 = p3 = 0.0
            else:
                p0, st_f0, p2, p3 = pr
                st_ov = PROXY_ATTACK_SEQ_STARTUP_V14.get((int(char), int(action), int(seq)))
                if st_ov is not None:
                    rem = (st_ov - t) / 60.0
                    p1 = 0.0 if rem < 0.0 else (1.0 if rem > 1.0 else rem)
                elif int(seq) == 0:
                    rem = (st_f0 - t) / 60.0
                    p1 = 0.0 if rem < 0.0 else (1.0 if rem > 1.0 else rem)
                else:
                    p1 = 0.0
            out.append([
                1.0, float(ext_ok or bool(sub_exact)), float(atk), float(atk or nxt >= 0),
                min(max((nxt - t) / 60.0, 0.0), 2.0) if (not atk and nxt >= 0) else 0.0,
                min(max((r[P_RUN_END] - t) / 30.0, 0.0), 2.0) if atk else 0.0,
                0.0 if loop else min(max((total - t) / 60.0, 0.0), 2.0),
                float(loop),
            ] + [float((ff & m) != 0) for m in FIGHTER_FFLAG_MASKS_V14] + [float(af >> b & 1) for b in FIGHTER_AFLAG_BITS]
                + [p0, p1, p2, p3])
        return np.asarray(out, dtype=np.float64).astype(np.float32).reshape(-1, KB_PER_FIGHTER_V14)

    def pose_seq_remaining(self, char: int, action: int, sequence: int, pose: int, sub: int = 0) -> int:
        """Exact integer frames remaining in the current deterministic non-looping .pat sequence, or -1 if
        unknown, looping, or infinite-sentinel (total >= 9000). O(1) dict lookup for live_v14 / v14_action."""
        r = self._row_of_key.get((int(char) << 48) | (int(action) << 32) | (int(sequence) << 16) | int(pose))
        if r is None or r[P_LOOP] or r[P_TOTAL] >= _INF_SEQ_SENTINEL:
            return -1
        off, dur, total = r[P_OFF], r[P_DUR], r[P_TOTAL]
        s = int(sub)
        if s < 0:
            s = 0
        elif dur > 0 and s >= dur:
            s = dur - 1
        rem = total - (off + s)
        return rem if rem > 0 else 0

    def pose_seq_remaining_batch(self, char, action, sequence, pose, sub=0):
        """int32 [N] vectorized twin of `pose_seq_remaining`."""
        ch = np.asarray(char, dtype=np.int64)
        ac = np.asarray(action, dtype=np.int64)
        sq = np.asarray(sequence, dtype=np.int64)
        po = np.asarray(pose, dtype=np.int64)
        sb = np.broadcast_to(np.asarray(sub, dtype=np.int64), ch.shape)
        key = (ch << 48) | (ac << 32) | (sq << 16) | po
        idx = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        r = self.rows[idx]
        ok = (self.keys[idx] == key) & (r[:, P_LOOP] == 0) & (r[:, P_TOTAL] < _INF_SEQ_SENTINEL)
        t = r[:, P_OFF] + np.minimum(np.maximum(sb, 0), np.maximum(r[:, P_DUR] - 1, 0))
        rem = np.maximum(r[:, P_TOTAL] - t, 0)
        return np.where(ok, rem, -1).astype(np.int32)

    def wakeup_remaining_frames(self, char: int, action: int, sequence: int, pose: int, sub: int = 0) -> int:
        """Exact integer frames remaining until wakeup/KD recovery ends for deterministic wakeup/KD actions
        (97, 98, 99, 197, 198, 199), or -1 if not a wakeup/KD action or inside a looping / infinite sequence.
        For ground tech rolls/neutral wakeup (197, 198, 199), sums any trailing deterministic non-looping
        sequences after `sequence` so `rem == K + 2` triggers cleanly even when K=8 exceeds the final seq."""
        ac = int(action)
        if ac not in WAKEUP_ACTIONS:
            return -1
        rem = self.pose_seq_remaining(char, ac, sequence, pose, sub)
        if rem < 0:
            return -1
        if ac in _TECH_CHAIN_ACTIONS:
            after = self._wakeup_after.get((int(char), ac, int(sequence)), -1)
            if after < 0:
                return -1
            return rem + after
        return rem

    def wakeup_remaining_frames_batch(self, char, action, sequence, pose, sub=0):
        """int32 [N] vectorized twin of `wakeup_remaining_frames` (exact parity with scalar)."""
        ch = np.asarray(char, dtype=np.int64)
        ac = np.asarray(action, dtype=np.int64)
        sq = np.asarray(sequence, dtype=np.int64)
        po = np.asarray(pose, dtype=np.int64)
        sb = np.broadcast_to(np.asarray(sub, dtype=np.int64), ch.shape)
        rem = self.pose_seq_remaining_batch(ch, ac, sq, po, sb)
        is_wu = np.isin(ac, (97, 98, 99, 197, 198, 199))
        out = np.where(is_wu, rem, -1).astype(np.int32)
        tech_mask = (out >= 0) & np.isin(ac, (197, 198, 199))
        if tech_mask.any():
            idxs = np.nonzero(tech_mask)[0]
            wa = self._wakeup_after
            for i in idxs.tolist():
                after = wa.get((int(ch[i]), int(ac[i]), int(sq[i])), -1)
                out[i] = -1 if after < 0 else (int(out[i]) + after)
        return out

    def wakeup_final_seq_remaining(self, char: int, action: int, sequence: int, pose: int, sub: int = 0) -> int:
        """P0-9 fix: exact integer frames remaining ONLY on the final non-looping sequence of actual ground
        wakeup tech actions (197, 198, 199). Strictly returns -1 on KD actions (97, 98, 99), non-wakeup actions,
        and non-final sequences so `wakeup_buffer_edge` fires at most ONCE per wakeup."""
        ac = int(action)
        if ac not in _TECH_CHAIN_ACTIONS:
            return -1
        s_last = self._wakeup_final_seq.get((int(char), ac), -1)
        if s_last < 0 or int(sequence) != s_last:
            return -1
        return self.pose_seq_remaining(char, ac, sequence, pose, sub)

    def wakeup_final_seq_remaining_batch(self, char, action, sequence, pose, sub=0) -> np.ndarray:
        """int32 [N] fully vectorized twin of `wakeup_final_seq_remaining` (exact parity with scalar)."""
        ch = np.asarray(char, dtype=np.int64)
        ac = np.asarray(action, dtype=np.int64)
        sq = np.asarray(sequence, dtype=np.int64)
        po = np.asarray(pose, dtype=np.int64)
        sb = np.broadcast_to(np.asarray(sub, dtype=np.int64), ch.shape)
        is_tech = (ac >= 197) & (ac <= 199) & (ch >= 0) & (ch < N_CHARS)
        ch_c = np.clip(ch, 0, N_CHARS - 1)
        ac_c = np.clip(ac - 197, 0, 2)
        s_last = np.where(is_tech, self._wakeup_final_seq_arr[ch_c, ac_c], -1)
        on_final = is_tech & (s_last >= 0) & (sq == s_last)
        rem = self.pose_seq_remaining_batch(ch, ac, sq, po, sb)
        return np.where(on_final, rem, -1).astype(np.int32)

    def obj_is_melee_ever(self, char: int, obj_act: int) -> int:
        """P0-5 static non-grazable/melee object indicator (0 or 1) from game_knowledge_v2.npz.
        Returns 1 iff `(char, obj_act >= 800)` has any non-grazable (melee) attack pose in .pat
        (e.g. Alice 3|849, Alice 3|821, Sanae 15|820), breaking startup `af_grazable == 1` lies."""
        return 1 if (int(char), int(obj_act)) in self._obj_melee_ever_set else 0

    def obj_is_melee_ever_batch(self, char, obj_act) -> np.ndarray:
        """uint8 [...] vectorized twin of `obj_is_melee_ever` (values 0 or 1; exact parity with scalar)."""
        c, a = np.broadcast_arrays(np.asarray(char, dtype=np.int64), np.asarray(obj_act, dtype=np.int64))
        ok = (c >= 0) & (c < N_CHARS) & (a >= 800) & (a < N_ACTIONS)
        cc = np.where(ok, c, 0)
        aa = np.where(ok, a, 0)
        return np.where(ok, self._obj_melee_ever_tbl[cc, aa], np.uint8(0)).astype(np.uint8)

    # -- C ---------------------------------------------------------------------------------------------------
    def object(self, owner_char, action, image, frame, fflags, aflags):
        """OBJ_KN_NAMES of one object (Python floats; zeros when the pose cannot be resolved). Reference
        implementation of `objects` (which the features use)."""
        cands = self._by_image.get((int(owner_char), int(action), int(image) & 0xFFFF))
        if not cands:
            return (0.0, 0.0, 0.0, 0.0)
        fr = int(frame)
        hit = []
        for i in cands:
            r = self._rows_py[i]
            total = r[P_TOTAL]
            t = fr % total if (r[P_LOOP] and total > 0) else fr
            if r[P_OFF] <= t < r[P_OFF] + r[P_DUR]:
                hit.append((r, t))
        if len(hit) > 1:
            ff, af = int(fflags) & 0xFFFFFFFF, int(aflags) & 0xFFFFFFFF
            same = [(r, t) for r, t in hit if (r[P_FFLAGS] & 0xFFFFFFFF) == ff and (r[P_AFLAGS] & 0xFFFFFFFF) == af]
            if same:
                hit = same
        if not hit:
            return (0.0, 0.0, 0.0, 0.0)
        answers = set()
        for r, t in hit:
            atk = r[P_ATK] != 0
            nxt = r[P_NEXT]
            until = 0.0 if atk or nxt < 0 else min(max(nxt - t, 0), 120) / 60.0
            answers.add((until, float(atk or nxt >= 0), float(bool(r[P_LOOP]) and not r[P_SEQ_ATK])))
        if len(answers) != 1:
            return (0.0, 0.0, 0.0, 0.0)
        until, ahead, waiting = answers.pop()
        return (1.0, until, ahead, waiting)

    def objects(self, matched, owner_char, action, image, frame, fflags, aflags):
        """float32 [E, OBJ_KN_DIM]: `object` of E objects at once (numpy, no per-object Python): one gather from
        the per-group frame tables; objects those cannot answer (flags decide, or no table) go through
        `_objects_pairs`. Equal to `object` row by row (tests/test_v12.py). Arguments: int64 arrays [E]."""
        gk = (owner_char << 40) | (action << 20) | (image & 0xFFFF)
        gi = np.minimum(np.searchsorted(self._gkeys, gk), len(self._gkeys) - 1)
        found = np.asarray(matched, dtype=np.bool_) & (self._gkeys[gi] == gk)
        info = self._g_info[gi]
        F0, L = info[:, 1], info[:, 2]
        tabled = found & (L > 0)
        fi = np.where(frame < F0, frame, F0 + (frame - F0) % np.maximum(L, 1))
        raw = np.where(tabled, self._g_code[np.where(tabled, info[:, 0] + fi, 0)], -1)
        ok = raw >= 0
        code = np.where(ok, raw, 0)
        out = np.stack((ok, (code >> 2) / 60.0, (code >> 1) & 1, code & 1), 1).astype(np.float32)
        fb = found & ((L == 0) | (raw == -2))
        if fb.any():
            i = np.nonzero(fb)[0]
            out[i] = self._objects_pairs(np.ones(len(i), dtype=np.bool_), owner_char[i], action[i], image[i],
                                         frame[i], fflags[i], aflags[i])
        return out

    def _objects_pairs(self, matched, owner_char, action, image, frame, fflags, aflags):
        """`objects` over all (object, candidate pose) pairs: the general path, used for the objects the frame
        tables do not answer."""
        m = np.asarray(matched, dtype=np.bool_)
        E = m.shape[0]
        gk = (owner_char << 40) | (action << 20) | (image & 0xFFFF)
        gi = np.minimum(np.searchsorted(self._gkeys, gk), len(self._gkeys) - 1)
        cnt = np.where(m & (self._gkeys[gi] == gk), self._gcount[gi], 0)
        P = int(cnt.sum())
        if P == 0:
            return np.zeros((E, OBJ_KN_DIM), dtype=np.float32)
        has = cnt > 0
        all_have = bool(has.all())
        seg0 = np.cumsum(cnt) - cnt                                    # first pair of each object
        c = np.arange(P) + np.repeat(self._gstart[gi] - seg0, cnt)    # candidate index (group-sorted order)
        t = np.repeat(frame, cnt) % self._c_mod[c]                     # position in the candidate's sequence
        dt = t - self._c_off[c]
        timing = (dt >= 0) & (dt < self._c_dur[c])
        flag = timing & (self._c_fa[c] == np.repeat(((fflags & 0xFFFFFFFF) << 32) | (aflags & 0xFFFFFFFF), cnt))
        starts = seg0 if all_have else seg0[has]
        n = np.add.reduceat(np.stack((timing, flag), 1).view(np.int8).astype(np.int32), starts, axis=0)
        use_flag = (n[:, 0] > 1) & (n[:, 1] > 0)
        if not all_have:
            uf = np.zeros(E, dtype=np.bool_)
            uf[has] = use_flag
            use_flag = uf
        sel = np.where(np.repeat(use_flag, cnt), flag, timing)
        code = np.where(self._c_need[c], np.clip(self._c_next[c] - t, 0, 120) * 4, 0) + self._c_base[c]
        big = np.int64(1) << 40
        mm = np.minimum.reduceat(np.stack((np.where(sel, code, big), np.where(sel, -code, big)), 1), starts, axis=0)
        ok_h = mm[:, 0] == -mm[:, 1]                                   # min == max: every candidate agrees
        code_h = np.where(ok_h, mm[:, 0], 0)
        res = np.stack((ok_h, (code_h >> 2) / 60.0, (code_h >> 1) & 1, code_h & 1), 1).astype(np.float32)
        if all_have:
            return res
        out = np.zeros((E, OBJ_KN_DIM), dtype=np.float32)
        out[has] = res
        return out

    def object_candidates(self, owner_char, action, image, frame, fflags, aflags):
        """(timing candidates, after the flag filter) of one object, for measuring the lookup."""
        cands = self._by_image.get((int(owner_char), int(action), int(image) & 0xFFFF)) or []
        hit = []
        for i in cands:
            r = self._rows_py[i]
            total = r[P_TOTAL]
            t = int(frame) % total if (r[P_LOOP] and total > 0) else int(frame)
            if r[P_OFF] <= t < r[P_OFF] + r[P_DUR]:
                hit.append(r)
        ff, af = int(fflags) & 0xFFFFFFFF, int(aflags) & 0xFFFFFFFF
        same = [r for r in hit if (r[P_FFLAGS] & 0xFFFFFFFF) == ff and (r[P_AFLAGS] & 0xFFFFFFFF) == af]
        return len(cands), len(hit), len(same)


_SHARED = {}


def knowledge(version=None) -> GameKnowledge:
    """The shipped table of `version` (default: the current KNOWLEDGE_VERSION), loaded once per process."""
    v = version or KNOWLEDGE_VERSION
    if v not in _SHARED:
        _SHARED[v] = GameKnowledge(version=v)
    return _SHARED[v]


def obj_is_melee_ever(char: int, obj_act: int, version=None) -> int:
    """Module-level convenience wrapper for `knowledge(version).obj_is_melee_ever`."""
    return knowledge(version).obj_is_melee_ever(char, obj_act)


def obj_is_melee_ever_batch(char, obj_act, version=None) -> np.ndarray:
    """Module-level convenience wrapper for `knowledge(version).obj_is_melee_ever_batch`."""
    return knowledge(version).obj_is_melee_ever_batch(char, obj_act)


def wakeup_final_seq_remaining(char: int, action: int, sequence: int, pose: int, sub: int = 0, version=None) -> int:
    """Module-level convenience wrapper for `knowledge(version).wakeup_final_seq_remaining`."""
    return knowledge(version).wakeup_final_seq_remaining(char, action, sequence, pose, sub)


def wakeup_final_seq_remaining_batch(char, action, sequence, pose, sub=0, version=None) -> np.ndarray:
    """Module-level convenience wrapper for `knowledge(version).wakeup_final_seq_remaining_batch`."""
    return knowledge(version).wakeup_final_seq_remaining_batch(char, action, sequence, pose, sub)
