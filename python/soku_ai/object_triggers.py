"""Per-object trigger rules of the v12 model: token dims [31, 34) (model_v12.OBJ_TRIG_START).

Table: object_triggers_v1.json next to this module (package data), built by tools/build_object_triggers.py from the
static disassembly notes data/object_triggers_re_v1.json + object_triggers_re_v2_{a,b,c,d}.json (th123.exe 1.10a):
per kind "owner_char|object_action" its activation class, confidence, and PHASES per object sequence.

The extension packet has no object sequence, so an object's phase is found like game_knowledge finds its pose:
the pattern poses of (owner character, action) with the object's image whose frames cover its frame counter (mod
the length on looping sequences), narrowed by frame / attack flags when several do. Every candidate pose maps to
the phase of its sequence; the object gets that phase when all remaining candidates agree, else the kind's
default phase. Sequences without a written phase: live (L) if the sequence's pattern has an attack box, else U
(live iff the object has an attack box now); with "own" a live sequence needs the owner in those actions (O).

Three dims per object (zeros: unknown kind, disabled kind, no matched extension object / no extension packet):
  armed        1 if the rule says the object can hurt now or its trigger condition holds now (a live sequence;
               a timer that has run out; the owner in the triggering action / past the release pose; the opponent
               inside a trap's distance window ...), else 0
  trigger_eta  frames until it becomes dangerous when a timer or the owner's animation decides that, / 60,
               clamped to [0, 2]; else 0 (also once armed)
  trigger_kind what the object waits on (TRIGGER_KIND): 0 no rule; 0.2 nothing (live or spent: `armed` says
               which); 0.4 a timer; 0.6 its owner (action, animation, button release, time stop); 0.8 the
               opponent's position; 1.0 a collision (ground contact, a touch) or something not modelled.
               Zero is kept for "no rule" so that an unknown kind never reads as an immediate one; the order runs
               from fully predictable to not predictable.

Context per frame (`fighter_ctx_*`): per fighter visible, action, sequence, pose, the extension packet's motion
frame counter, its time stop counter (clamped to 0..120) and the skill level per slot (0..6), plus x / y. The
live path reads them from the frame and the extension packet, the imitation cache path from the raw cache and the
sidecar (whose per-player features hold the levels as level / 4 and the time stop as t / 120, both exact in
float32), so both paths evaluate the same integers.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

TRIGGERS_VERSION = "object_triggers_v1"
TRIGGERS_VERSION_V14 = "object_triggers_v14"
TRIGGERS_FILE = "object_triggers_v1.json"
# V14 trigger overrides applied in-memory when `v14=True` (leaves object_triggers_v1.json / V12-V13 untouched):
#   10|847 (Reisen illusion clone): copies Reisen's frame data & image every frame, so its hitbox is live
#   whenever Reisen is in an attack/skill/spell action (300..699), regardless of which sprite image it mirrors.
V14_OVERRIDES = {
    "10|847": {
        "phases": {"0": {"s": "O", "acts": [[300, 699]]}},
        "default": {"s": "O", "acts": [[300, 699]]},
    },
}
TRIG_DIM = 3
TRIGGER_NAMES = ("armed", "trigger_eta", "trigger_kind")
ETA_FRAMES = 60.0
ETA_MAX = 2.0

# phase type codes
NONE, LIVE, OFF, AUTO, WAIT, COLL, TIMER, INPUT, OWNER, ANIM, PROX, TSTOP = range(12)
_TYPE_OF = dict(L=LIVE, X=OFF, U=AUTO, W=WAIT, C=COLL, T=TIMER, I=INPUT, O=OWNER, A=ANIM, P=PROX, S=TSTOP)
CLASS_KIND = dict(immediate=0.2, timer=0.4, owner_action=0.6, owner_animation=0.6, owner_input=0.6,
                  opponent_proximity=0.8, collision=1.0, other=1.0)
TRIGGER_KIND = dict(none=0.0, nothing=0.2, timer=0.4, owner=0.6, opponent=0.8, collision=1.0)
_KIND_OF_TYPE = {LIVE: 0.2, OFF: 0.2, AUTO: 0.2, COLL: 1.0, TIMER: 0.4, INPUT: 0.6, OWNER: 0.6, ANIM: 0.6,
                 TSTOP: 0.6}
R = 8                       # action ranges per phase (padded)
TABLE_CAP = 16384           # frame-table length of groups with very long sequences
BIG = np.int64(1) << 40

# fighter context columns (int64); x / y ride in a float64 array next to it
FC_VIS, FC_ACT, FC_SEQ, FC_POSE, FC_FRAME, FC_TS, FC_LV0 = range(7)
FC_DIM = FC_LV0 + 5
TS_MAX = 120
LV_MAX = 6


@lru_cache(maxsize=8)
def _reisen_847_lut(device):
    """Owner seq 0, final five animation frames before first box (game_knowledge_v2, char 10).
    Each row is [owner pose, expected clone image, clone frame flags]. Only observed normals.
    """
    lut = np.full((31, 24, 3), -1, dtype=np.int64)
    lut[300 - 300, 1:6] = [[1, 86, 1], [2, 87, 1], [3, 88, 1], [4, 89, 1], [4, 89, 1]]
    lut[301 - 300, 6:11] = [[3, 94, 65], [4, 95, 65], [4, 95, 65], [5, 96, 65], [5, 96, 65]]
    lut[302 - 300, 8:13] = [[2, 129, 65], [2, 129, 65], [2, 129, 65], [2, 129, 65], [2, 129, 65]]
    lut[303 - 300, 1:6] = [[0, 538, 2], [0, 538, 2], [1, 124, 2], [1, 124, 2], [1, 124, 2]]
    lut[304 - 300, 5:10] = [[2, 167, 66], [2, 167, 66], [2, 167, 66], [3, 168, 66], [3, 168, 66]]
    lut[305 - 300, 7:12] = [[2, 102, 65], [3, 103, 65], [3, 103, 65], [4, 104, 65], [4, 104, 65]]
    lut[306 - 300, 3:8] = [[1, 140, 68], [2, 141, 68], [2, 141, 68], [3, 142, 68], [3, 142, 68]]
    lut[307 - 300, 8:13] = [[4, 179, 68], [4, 179, 68], [4, 179, 68], [5, 180, 68], [5, 180, 68]]
    lut[308 - 300, 19:24] = [[8, 151, 68], [8, 151, 68], [9, 152, 68], [9, 152, 68], [9, 152, 68]]
    lut[309 - 300, 5:10] = [[2, 158, 68], [3, 159, 68], [4, 160, 68], [5, 161, 68], [5, 161, 68]]
    lut[320 - 300, 2:7] = [[2, 87, 1], [2, 87, 1], [3, 88, 1], [4, 89, 1], [4, 89, 1]]
    lut[321 - 300, 3:8] = [[1, 93, 65], [2, 94, 65], [2, 94, 65], [3, 95, 65], [3, 95, 65]]
    lut[322 - 300, 9:14] = [[2, 102, 65], [3, 103, 65], [3, 103, 65], [4, 104, 65], [4, 104, 65]]
    lut[330 - 300, 1:6] = [[1, 86, 1], [2, 87, 1], [3, 88, 1], [4, 89, 1], [4, 89, 1]]
    if device is None:
        return lut
    import torch
    return torch.as_tensor(lut, device=device)


def _reisen_847(candidate, action, seq, pose, age, img, frame, flags, attack_flags, limit):
    """No 41-frame timer. A fresh clone mirrors its owner, with collision limit zero even before contact."""
    cpu = isinstance(action, np.ndarray)
    if cpu and not candidate.any():
        return candidate
    lut = _reisen_847_lut(None if cpu else action.device)
    ref = lut[action.clip(300, 330) - 300, age.clip(0, 23)]
    return (
        candidate & (action >= 300) & (action <= 330) & (seq == 0) & (age >= 0) & (age < 24)
        & (frame == 0) & (limit == 0) & (attack_flags == 0)
        & (pose == ref[:, 0]) & (img == ref[:, 1]) & (flags == ref[:, 2])
    )


def proxy_windups(raw, own, char, act, image, frame, flags, attack_flags, owner):
    """Exact observable melee proxy windup predicate ported from production V13."""
    action, seq, pose = owner[:, FC_ACT], owner[:, FC_SEQ], owner[:, FC_POSE]
    age = owner[:, FC_FRAME]
    img = image & 0xFFFF
    alice = (char == 3) & (act == 849)
    patch = (char == 4) & (act == 848) & (action == 309)
    suwa = (char == 19) & (act == 989) & ((action == 303) | (action == 304))
    alice = alice & ((action == 301) | (action == 302) | (action == 304) | (action == 307))
    coll, limit = raw[:, 8], raw[:, 9]
    managed = (~own & (owner[:, FC_VIS] != 0) & (raw[:, 7] == 0) & (coll >= 0)
               & (alice | patch | suwa))
    eligible = managed & (raw[:, 6] != 0) & (coll == 0)
    start = (frame >= 1) & (frame <= 5)
    first = (frame == 1) | (frame == 2)
    jab = ((action == 301) & (seq == 0) & (limit == 0)
           & (((img == 314) & first & (pose == 2) & ((age == 6) | (age == 7)))
              | ((img == 316) & ((frame == 0) | (frame == 1)) & ((pose == 2) | (pose == 3))
                 & ((age == 8) | (age == 9)))))
    lunge = (((seq == 0) & ((pose == 3) | (pose == 4)) & ((action == 302) | (action == 307)))
             | ((action == 302) & (seq == 1) & ((pose == 1) | (pose == 2))))
    low = ((action == 304) & (seq == 0) & (pose >= 4) & (pose <= 6)
           & ((first & (img == 314)) | ((frame >= 3) & (img == 316))))
    doll = (alice & (flags == 0) & (attack_flags == 0x42000E)
            & (jab | ((limit == 1) & start & ((lunge & (img == 294)) | low))))
    book = (patch & (seq == 0) & ((pose == 4) | (pose == 5)) & (limit == 0)
            & (frame >= 1) & (frame <= 3) & (img == frame + 617)
            & (flags == 0) & (attack_flags == 9230))
    frog_a = ((action == 303) & (pose == 5) & first & (img == 178)
              & (flags == 0x1000000) & (attack_flags == 197644))
    frog_b = ((action == 304) & ((pose == 5) | (pose == 6)) & (flags == 0) & (attack_flags == 0)
              & ((first & (img == frame + 672)) | (((frame == 3) | (frame == 4)) & (img == 675))))
    frog = suwa & (seq == 0) & (limit == 1) & (frog_a | frog_b)
    return managed, eligible & (doll | book | frog)


def refine_proxy_triggers(
    trig, raw, own, char, act, image, frame, flags, attack_flags, owner,
    *, xp=np, seq_resolved=None,
):
    """Refine V14 trigger tensor [E, 8] (`armed, eta, 6 kind bits`) using proxy_windups; returns `managed` mask.

    Always governs unboxed enemy melee proxies (`3|849`, `4|848`, `19|989`): `seq_resolved`
    must NEVER bypass `proxy_windups` because knowing `o_seq` alone does not distinguish active
    windup frames from already-spent/blocked/companion objects.
    """
    managed, armed = proxy_windups(raw, own, char, act, image, frame, flags, attack_flags, owner)
    override = managed
    if (xp is np and not np.any(managed)) or not len(raw):
        return managed
    trig[:, 0] = xp.where(override, armed, trig[:, 0])
    trig[:, 1] = xp.where(override, 0.0, trig[:, 1])
    arm_ov = armed & override
    trig[:, 2:] = xp.where(arm_ov[:, None], 0.0, trig[:, 2:])
    k = 2 + round(TRIGGER_KIND["owner"] * 5)
    trig[:, k] = xp.where(arm_ov, 1.0, trig[:, k])
    return managed


def proxy_admission(own, live, act3, kn, trig, managed=None, active=None):
    """Exclude filtered companion/FX proxies (`managed & ~armed`) from stale act3/kn4 PE admission."""
    forecast = (act3[:, 1] > 0.5) | (kn[:, 2] > 0.5)
    if managed is not None:
        forecast = forecast & ~managed
    eta_hot = trig[:, 1] > 0.0
    if active is not None:
        eta_hot = eta_hot & (active != 0)
    if managed is not None:
        eta_hot = eta_hot & ~managed
    trig_hot = (trig[:, 0] > 0.5) | eta_hot
    return ~own & (live | forecast | trig_hot)


def _ranges(lst):
    lo = np.ones(R, dtype=np.int64)
    hi = np.zeros(R, dtype=np.int64)
    if len(lst) > R:
        raise ValueError(f"at most {R} action ranges per phase")
    for j, (a, b) in enumerate(lst):
        lo[j], hi[j] = a, b
    return lo, hi


def _in(a, lo, hi):
    """a [E] in any of the ranges lo / hi [E, R]."""
    return ((a[:, None] >= lo) & (a[:, None] <= hi)).any(1)


class TriggerRules:
    def __init__(self, path=None, kn=None, v14: bool = False):
        from .game_knowledge import P_ATK, P_IMAGE, P_LOOP, P_NEXT, P_OFF, P_SEQ_ATK, P_TOTAL, knowledge
        p = Path(path) if path is not None else Path(__file__).with_name(TRIGGERS_FILE)
        with open(p, encoding="utf-8") as fh:
            raw = json.load(fh)
        self.version = TRIGGERS_VERSION_V14 if v14 else raw["version"]
        self.table = raw["table"]
        if v14:
            for k, patch in V14_OVERRIDES.items():
                if k in self.table:
                    self.table[k] = {**self.table[k], **patch}
        kn = knowledge() if kn is None else kn
        self.kn = kn
        # -- phase table ---------------------------------------------------------------------------------
        self._phases = [dict(s="NONE")]
        self._phase_kind = [0.0]
        self._phase_ix = {}

        def add(ph, cls):
            typ = _TYPE_OF[ph["s"]]
            if typ == WAIT:
                kind = CLASS_KIND[cls]
            elif typ == PROX:
                kind = 0.8 if ph.get("who", "opp") == "opp" else 0.6
            else:
                kind = _KIND_OF_TYPE[typ]
            key = (json.dumps(ph, sort_keys=True), kind)
            if key not in self._phase_ix:
                self._phase_ix[key] = len(self._phases)
                self._phases.append(ph)
                self._phase_kind.append(kind)
            return self._phase_ix[key]

        # every (char, action, seq) of the pattern table and whether the sequence has an attack box
        keys, rows = kn.keys, kn.rows
        k3 = keys >> 16
        u3, first = np.unique(k3, return_index=True)
        seq_atk = dict(zip(u3.tolist(), (rows[first, P_SEQ_ATK] != 0).tolist()))
        seqs_of = {}
        for k in u3.tolist():
            seqs_of.setdefault(k >> 16, []).append(k & 0xFFFF)
        rule_keys, rule_default, seq_phase, anim_pairs = [], [], {}, set()
        for name, e in self.table.items():
            if e.get("disabled"):
                continue
            ch, ac = (int(x) for x in name.split("|"))
            cls = e["cls"]
            live = add(dict(s="O", acts=e["own"]), cls) if e.get("own") else add(dict(s="L"), cls)
            auto = add(dict(s="U"), cls)
            for sq in seqs_of.get((ch << 16) | ac, ()):
                ph = e["phases"].get(str(sq))
                if ph is not None:
                    seq_phase[(ch, ac, sq)] = add(ph, cls)
                else:
                    seq_phase[(ch, ac, sq)] = live if seq_atk[(ch << 32) | (ac << 16) | sq] else auto
            rule_keys.append(ch * 65536 + ac)
            rule_default.append(add(e.get("default", dict(s="W")), cls))
            for ph in list(e["phases"].values()) + [e.get("default", {})]:
                if ph.get("s") == "A":
                    anim_pairs.add((add(ph, cls), ch))
        self._seq_phase = seq_phase
        if seq_phase:
            s_keys = sorted((ch << 32) | (ac << 16) | sq for (ch, ac, sq) in seq_phase)
            self._seq3_keys = np.asarray(s_keys, dtype=np.int64)
            self._seq3_phase = np.asarray(
                [seq_phase[(k >> 32, (k >> 16) & 0xFFFF, k & 0xFFFF)] for k in s_keys],
                dtype=np.int64,
            )
        else:
            self._seq3_keys = np.zeros(0, dtype=np.int64)
            self._seq3_phase = np.zeros(0, dtype=np.int64)
        # Precompute finite post-attack/trailing object poses (P_ATK==0, P_NEXT<0, P_LOOP==0) so
        # ExtObjV3 (o_seq, o_pose) never lets owner-action/sequence rules re-arm dead/recovery poses.
        dead_obj = (
            ((keys >> 32) & 0xFFFF >= 800)
            & (rows[:, P_ATK] == 0)
            & (rows[:, P_NEXT] < 0)
            & (rows[:, P_LOOP] == 0)
        )
        self._dead_pose4_keys = np.asarray(keys[dead_obj], dtype=np.int64)
        o = np.argsort(rule_keys)
        self.rule_keys = np.asarray(rule_keys, dtype=np.int64)[o]
        self.rule_default = np.asarray(rule_default, dtype=np.int64)[o]
        self._build_phase_arrays()
        # -- candidate poses in game_knowledge's group order, each with the phase of its sequence -------------
        gk = (keys >> 48 << 40) | (((keys >> 32) & 0xFFFF) << 20) | rows[:, P_IMAGE]
        order = np.argsort(gk, kind="stable")
        if not np.array_equal(np.unique(gk[order]), kn._gkeys):
            raise ValueError("object triggers: game knowledge group order changed")
        ck = keys[order]
        cand = [seq_phase.get((c, a, s), 0) for c, a, s in zip((ck >> 48).tolist(), ((ck >> 32) & 0xFFFF).tolist(),
                                                                ((ck >> 16) & 0xFFFF).tolist())]
        self._c_phase = np.asarray(cand, dtype=np.int64)
        G = len(kn._gkeys)
        gmin = np.minimum.reduceat(self._c_phase, kn._gstart)
        gmax = np.maximum.reduceat(self._c_phase, kn._gstart)
        self._g_const = np.where(gmin == gmax, gmin, -3)
        # Frame tables of the groups whose candidates disagree. Per frame f (mod the group's period) and per
        # distinct (frame flags, attack flags) pair k of the group's candidates: the agreed phase of the candidates
        # covering f, or, where those disagree, of the covering candidates with flag pair k (game_knowledge's flag
        # rule); column K = an object whose flags match no candidate. -1: none / still disagreeing -> the kind's
        # default phase. info = (start, F0, L, K): entry start + fi * (K + 1) + k, fi = f below F0, else
        # F0 + (f - F0) % L; L = 0: no wrap (very long loops), counters past F0 take the pair path.
        info = np.zeros((G, 4), dtype=np.int64)
        tabs, fas, fstart, pos, fpos = [], [], np.zeros(G, dtype=np.int64), 0, 0
        for g in np.nonzero(self._g_const == -3)[0].tolist():
            s0, n = int(kn._gstart[g]), int(kn._gcount[g])
            sl = slice(s0, s0 + n)
            loop = kn._c_mod[sl] < BIG
            F0 = int((kn._c_off[sl] + kn._c_dur[sl])[~loop].max()) if (~loop).any() else 0
            Lc = 1
            for t in set(kn._c_mod[sl][loop].tolist()):
                Lc = Lc * t // math.gcd(Lc, t)
                if Lc > 4096:
                    break
            if Lc > 4096 or F0 > 4096:
                F0, Lc = TABLE_CAP, 0
            f = np.arange(F0 + Lc, dtype=np.int64)
            t = f[None, :] % kn._c_mod[sl, None]
            off = kn._c_off[sl, None]
            timing = (t >= off) & (t < off + kn._c_dur[sl, None])
            ph = self._c_phase[sl, None]
            cmin = np.where(timing, ph, BIG).min(0)
            cmax = np.where(timing, ph, -1).max(0)
            code = np.where(~timing.any(0), -1, np.where(cmin == cmax, cmin, -2))
            ufa = np.unique(kn._c_fa[sl])
            K = len(ufa)
            tab = np.repeat(np.where(code == -2, -1, code)[:, None], K + 1, 1)
            dis = np.nonzero(code == -2)[0]
            for k, fa in enumerate(ufa.tolist()):
                tk = timing[:, dis] & (kn._c_fa[sl, None] == fa)
                kmin = np.where(tk, ph, BIG).min(0)
                kmax = np.where(tk, ph, -1).max(0)
                tab[dis, k] = np.where(tk.any(0) & (kmin == kmax), kmin, -1)
            tabs.append(tab.reshape(-1).astype(np.int16))
            fas.append(ufa)
            info[g] = (pos, F0, Lc, K)
            fstart[g] = fpos
            pos += tab.size
            fpos += K
        assert len(self._phases) < 32000
        self._g_info = info
        self._g_tab = np.concatenate(tabs) if tabs else np.zeros(1, dtype=np.int16)
        self._g_fa = np.concatenate(fas) if fas else np.zeros(1, dtype=np.int64)
        self._g_fa_start = fstart
        self._k_max = max(int(info[:, 3].max()), 1) if G else 1
        # the default phase of each group's kind (0: no rule)
        gch, gac = kn._gkeys >> 40, (kn._gkeys >> 20) & 0xFFFFF
        rk = gch * 65536 + gac
        ri = np.minimum(np.searchsorted(self.rule_keys, rk), max(len(self.rule_keys) - 1, 0))
        if len(self.rule_keys):
            self._g_default = np.where(self.rule_keys[ri] == rk, self.rule_default[ri], 0)
        else:
            self._g_default = np.zeros(G, dtype=np.int64)
        # -- owner timelines (for ANIM phases): per (char, action, seq) its start in the action (sequences
        # played in index order), length, loop flag, and the first looping sequence at or after it
        tot = rows[first, P_TOTAL].astype(np.int64)
        lp = rows[first, P_LOOP] != 0
        cum = np.zeros(len(u3), dtype=np.int64)
        nloop = np.zeros(len(u3), dtype=np.int64)
        ca = u3 >> 16
        starts = np.r_[0, np.nonzero(np.diff(ca))[0] + 1, len(u3)]
        for a, b in zip(starts[:-1].tolist(), starts[1:].tolist()):
            c = 0
            for i in range(a, b):
                cum[i] = c
                c += int(tot[i])
            nxt = 1 << 16
            for i in range(b - 1, a - 1, -1):
                if lp[i]:
                    nxt = int(u3[i] & 0xFFFF)
                nloop[i] = nxt
        self._t_keys, self._t_cum, self._t_tot, self._t_loop, self._t_nloop = u3, cum, tot, lp, nloop
        # per (ANIM phase, owner character, owner action in its acts): the target's frame in the action (-1:
        # the target pose does not exist), keyed phase << 40 | char << 16 | action
        t_index = {int(k): i for i, k in enumerate(u3.tolist())}
        pose_off = dict(zip(keys.tolist(), rows[:, P_OFF].tolist()))
        ak, av = [], []
        for pid, ch in sorted(anim_pairs):
            ph = self._phases[pid]
            S, Pp = int(ph["seq"]), int(ph.get("pose", 0))
            for lo, hi in ph["acts"]:
                for a in range(lo, hi + 1):
                    i = t_index.get((ch << 32) | (a << 16) | S)
                    off = pose_off.get((ch << 48) | (a << 32) | (S << 16) | Pp)
                    ak.append((pid << 40) | (ch << 16) | a)
                    av.append(int(cum[i]) + int(off) if i is not None and off is not None else -1)
        o = np.argsort(ak)
        self._a_keys = np.asarray(ak, dtype=np.int64)[o] if ak else np.full(1, -1, dtype=np.int64)
        self._a_tgt = np.asarray(av, dtype=np.int64)[o] if ak else np.full(1, -1, dtype=np.int64)

    def _build_phase_arrays(self):
        ph = self._phases
        n = len(ph)
        self.p_type = np.asarray([_TYPE_OF.get(p["s"], NONE) for p in ph], dtype=np.int64)
        self.p_kind = np.asarray(self._phase_kind, dtype=np.float64)
        self.p_t = np.asarray([int(p.get("t", 0)) for p in ph], dtype=np.int64)
        self.p_tlv = np.asarray([p.get("t_lv", [-1] * 5) for p in ph], dtype=np.int64)
        self.p_slot = np.asarray([int(p.get("slot", 0)) for p in ph], dtype=np.int64)
        self.p_add = np.asarray([int(p.get("add", 0)) for p in ph], dtype=np.int64)
        lo, hi = zip(*[_ranges(p.get("acts", [])) for p in ph])
        self.p_act_lo, self.p_act_hi = np.stack(lo), np.stack(hi)
        self.p_has_acts = np.asarray(["acts" in p for p in ph], dtype=np.bool_)
        lo, hi = zip(*[_ranges(p.get("excl", [])) for p in ph])
        self.p_ex_lo, self.p_ex_hi = np.stack(lo), np.stack(hi)
        self.p_oseq = np.asarray([p.get("oseq", [0, 1 << 16]) for p in ph], dtype=np.int64)
        self.p_opose = np.asarray([p.get("opose", [0, 1 << 16]) for p in ph], dtype=np.int64)
        self.p_ts0 = np.asarray([bool(p.get("ts0")) for p in ph], dtype=np.bool_)
        self.p_seq = np.asarray([int(p.get("seq", 0)) for p in ph], dtype=np.int64)
        self.p_pose = np.asarray([int(p.get("pose", 0)) for p in ph], dtype=np.int64)
        self.p_rel = np.asarray([bool(p.get("rel")) for p in ph], dtype=np.bool_)
        self.p_win = np.asarray([int(p.get("win", 0)) for p in ph], dtype=np.int64)
        self.p_owner = np.asarray([p.get("who", "opp") == "owner" for p in ph], dtype=np.bool_)
        self.p_dx = np.asarray([p.get("dx", np.inf) for p in ph], dtype=np.float64)
        self.p_dxlv = np.asarray([p.get("dx_lv", [np.nan] * 5) for p in ph], dtype=np.float64)
        self.p_dy = np.asarray([p.get("dy", np.inf) for p in ph], dtype=np.float64)
        self.p_arm = np.asarray([int(p.get("arm", 0)) for p in ph], dtype=np.int64)
        assert all(len(x) == n for x in (self.p_type, self.p_t, self.p_tlv, self.p_dx))
        self._p_live = (self.p_type == LIVE).astype(np.float64)
        self._p_auto = ((self.p_type == AUTO) | (self.p_type == WAIT)).astype(np.float64)
        self._p_cond = self.p_type >= TIMER
        self._any_lv = bool((self.p_tlv[:, 0] >= 0).any())

    # -- phase of each object ----------------------------------------------------------------------------
    def phase_ids(self, raw, o_seq=None, o_pose=None, return_seq_resolved: bool = False):
        """int64 [E]: phase id of each OBJ_RAW_COLS row (0: no rule / not matched).

        When `o_seq` / `o_pose` (ExtObjV3 engine sequenceId & pose, `-1` for legacy) are supplied:
          1) finite non-looping trailing poses (`P_ATK==0, P_NEXT<0, P_LOOP==0`) with `na==0` are
             forced to phase `0` (`seq_resolved=True`) so dead/post-attack poses are never re-armed;
          2) otherwise `(char, act, o_seq)` resolves directly via `_seq3_keys`.
        """
        kn = self.kn
        ch, act, img, fr = raw[:, 1], raw[:, 2], raw[:, 3], raw[:, 4]
        gk = (ch << 40) | (act << 20) | (img & 0xFFFF)
        gi = np.searchsorted(kn._gkeys, gk)
        np.minimum(gi, len(kn._gkeys) - 1, out=gi)
        ph = np.where(kn._gkeys[gi] == gk, self._g_const[gi], -1)
        ph[raw[:, 0] == 0] = 0

        seq_hit = np.zeros(len(raw), dtype=bool)
        if o_seq is not None and len(self._seq3_keys) > 0:
            sq_a = np.asarray(o_seq, dtype=np.int64)
            has_sq = (raw[:, 0] != 0) & (sq_a >= 0) & (sq_a < 65536)
            if has_sq.any():
                k3 = (ch << 32) | (act << 16) | np.clip(sq_a, 0, 65535)
                si = np.searchsorted(self._seq3_keys, k3)
                si_c = np.minimum(si, len(self._seq3_keys) - 1)
                seq_hit = has_sq & (self._seq3_keys[si_c] == k3)
                if seq_hit.any():
                    ph[seq_hit] = self._seq3_phase[si_c[seq_hit]]

        if o_seq is not None and o_pose is not None and len(self._dead_pose4_keys) > 0:
            sq_a = np.asarray(o_seq, dtype=np.int64)
            po_a = np.asarray(o_pose, dtype=np.int64)
            has_sp = (
                (raw[:, 0] != 0)
                & (raw[:, 5] == 0)
                & (sq_a >= 0) & (sq_a < 65536)
                & (po_a >= 0) & (po_a < 65536)
            )
            if has_sp.any():
                k4 = (ch << 48) | (act << 32) | (np.clip(sq_a, 0, 65535) << 16) | np.clip(po_a, 0, 65535)
                di = np.searchsorted(self._dead_pose4_keys, k4)
                di_c = np.minimum(di, len(self._dead_pose4_keys) - 1)
                dead_hit = has_sp & (self._dead_pose4_keys[di_c] == k4)
                if dead_hit.any():
                    ph[dead_hit] = 0
                    seq_hit = seq_hit | dead_hit

        sp = (ph < 0) & (~seq_hit)
        if sp.any():
            i = np.nonzero(sp)[0]
            ph[i] = self._resolve(ph[i], gi[i], raw[i])
        return (ph, seq_hit) if return_seq_resolved else ph

    def phases(self, ch, act, img, fr, ff, af):
        """`phase_ids` from separate columns (all objects matched)."""
        ch = np.asarray(ch, dtype=np.int64)
        z = np.zeros_like(ch)
        return self.phase_ids(np.stack((np.ones_like(ch), ch, act, img, fr, z, z, ff, af), 1).astype(np.int64))

    def _resolve(self, ph, gi, r):
        """Objects whose group is mixed (-3) or not in the pattern (-1): the frame / flag tables (counters past a
        no-wrap table: the pair path); what stays open gets the kind's default phase (0 without a rule)."""
        mixed = ph == -3
        if mixed.any():
            fr = r[:, 4]
            info = self._g_info[gi]
            F0, Lc, K = info[:, 1], info[:, 2], info[:, 3]
            fi = np.where(fr < F0, fr, F0 + (fr - F0) % np.maximum(Lc, 1))
            fa = ((r[:, 7] & 0xFFFFFFFF) << 32) | (r[:, 8] & 0xFFFFFFFF)
            ar = np.arange(self._k_max)
            j = np.minimum(self._g_fa_start[gi, None] + ar, len(self._g_fa) - 1)
            hit = (ar < K[:, None]) & (self._g_fa[j] == fa[:, None])
            k = np.where(hit.any(1), hit.argmax(1), K)
            tab = mixed & ((Lc > 0) | (fr < F0))
            ph = np.where(tab, self._g_tab[np.where(tab, info[:, 0] + fi * (K + 1) + k, 0)], ph)
            pair = mixed & ~tab
            if pair.any():
                i = np.nonzero(pair)[0]
                ph[i] = self._pairs(gi[i], fr[i], r[i, 7], r[i, 8])
        open_ = ph < 0
        if open_.any():
            found = self.kn._gkeys[gi] == ((r[:, 1] << 40) | (r[:, 2] << 20) | (r[:, 3] & 0xFFFF))
            rk = r[:, 1] * 65536 + r[:, 2]
            ri = np.minimum(np.searchsorted(self.rule_keys, rk), max(len(self.rule_keys) - 1, 0))
            has = (self.rule_keys[ri] == rk) if len(self.rule_keys) else np.zeros(len(rk), np.bool_)
            dflt = np.where(found, self._g_default[gi], np.where(has, self.rule_default[ri], 0) if len(
                self.rule_keys) else 0)
            ph = np.where(open_, dflt, ph)
        return ph

    def _pairs(self, gi, fr, ff, af):
        """Phase over all (object, candidate pose) pairs with the flag filter (game_knowledge._objects_pairs):
        phase id, -1 (no candidate covers the frame) or -2 (candidates disagree)."""
        kn = self.kn
        cnt = kn._gcount[gi]
        P = int(cnt.sum())
        seg0 = np.cumsum(cnt) - cnt
        c = np.arange(P) + np.repeat(kn._gstart[gi] - seg0, cnt)
        t = np.repeat(fr, cnt) % kn._c_mod[c]
        dt = t - kn._c_off[c]
        timing = (dt >= 0) & (dt < kn._c_dur[c])
        flag = timing & (kn._c_fa[c] == np.repeat(((ff & 0xFFFFFFFF) << 32) | (af & 0xFFFFFFFF), cnt))
        n = np.add.reduceat(np.stack((timing, flag), 1).astype(np.int32), seg0, axis=0)
        use_flag = (n[:, 0] > 1) & (n[:, 1] > 0)
        sel = np.where(np.repeat(use_flag, cnt), flag, timing)
        ph = self._c_phase[c]
        mn = np.minimum.reduceat(np.where(sel, ph, BIG), seg0)
        mx = np.maximum.reduceat(np.where(sel, ph, -1), seg0)
        return np.where(mn == BIG, -1, np.where(mn == mx, mn, -2))

    # -- evaluation --------------------------------------------------------------------------------------
    def evaluate(self, raw, F, Fxy, io, iop, oxy):
        """float32 [E, 3] (armed, trigger_eta, trigger_kind) of E objects.
        raw: int64 [E, 9] model_v12.OBJ_RAW_COLS rows; F int64 [M, FC_DIM] / Fxy float64 [M, 2] fighter context
        rows; io / iop int64 [E]: the row of each object's owner / of the owner's opponent; oxy float64 [E, 2]
        object positions."""
        return self.evaluate_ctx(raw, (F, Fxy, io, iop, oxy))

    def evaluate_ctx(self, raw, ctx, o_seq=None, o_pose=None, return_seq_resolved: bool = False):
        """`evaluate` with ctx = the tuple (F, Fxy, io, iop, oxy), or a function (raw, need_pos) -> that tuple."""
        E = raw.shape[0]
        out = np.zeros((E, TRIG_DIM), dtype=np.float32)
        if E == 0:
            return (out, np.zeros(0, dtype=bool)) if return_seq_resolved else out
        ph, seq_hit = self.phase_ids(raw, o_seq=o_seq, o_pose=o_pose, return_seq_resolved=True)
        armed = self._p_live[ph] + self._p_auto[ph] * (raw[:, 5] > 0)
        cond = self._p_cond[ph]
        if cond.any():
            c = np.nonzero(cond)[0]
            pc = ph[c]
            n = np.bincount(self.p_type[pc], minlength=TSTOP + 1)
            if n[TSTOP] or n[OWNER] or n[ANIM] or n[PROX] or (self._any_lv and (self.p_tlv[pc, 0] >= 0).any()):
                F, Fxy, io, iop, oxy = ctx if isinstance(ctx, tuple) else ctx(raw, bool(n[PROX]))
                own, opp = io[c], iop[c]
                oxy = oxy[c] if n[PROX] else None
            else:
                F = Fxy = own = opp = oxy = None
            eta = np.zeros(E, dtype=np.float64)
            self._conditional(c, pc, n, raw[c, 4], raw[c, 1], F, Fxy, own, opp, oxy, armed, eta)
            out[:, 1] = np.minimum(eta * (1.0 / ETA_FRAMES), ETA_MAX)
        out[:, 2] = self.p_kind[ph]
        # Never re-arm exhausted/spent collision objects without attack boxes (na==0 & coll>0 & limit==0)
        if raw.shape[1] >= 17:
            spent = (raw[:, 5] == 0) & (raw[:, 15] > 0) & (raw[:, 16] == 0)
            if spent.any():
                armed[spent] = 0.0
                out[spent, 1] = 0.0
                out[spent, 2] = 0.0
        out[:, 0] = armed
        return (out, seq_hit) if return_seq_resolved else out

    def _level(self, ph, F, own):
        return np.clip(F[own, FC_LV0 + self.p_slot[ph]], 0, 4)

    def _conditional(self, c, ph, n, fr, char, F, Fxy, own, opp, oxy, armed, eta):
        typ = self.p_type[ph]
        # timers (T, I) and the time stop wait (S)
        t = self.p_t[ph]
        if self._any_lv:
            lvp = self.p_tlv[ph, 0] >= 0
            if lvp.any():
                t = np.where(lvp, self.p_tlv[ph, self._level(ph, F, own)], t)
        if n[TIMER] + n[INPUT] == len(c):            # only timers (the common case): no masks
            armed[c] = fr >= t
            eta[c] = np.where(fr < t, t - fr + self.p_add[ph], 0)
            return
        if n[TIMER] or n[INPUT]:
            tm = (typ == TIMER) | (typ == INPUT)
            armed[c[tm]] = fr[tm] >= t[tm]
            eta[c[tm]] = np.where(fr[tm] < t[tm], t[tm] - fr[tm] + self.p_add[ph[tm]], 0)
        if n[TSTOP]:
            s = typ == TSTOP
            ts = F[own[s], FC_TS]
            ok = (ts == 0) & (fr[s] >= t[s])
            armed[c[s]] = ok
            eta[c[s]] = np.where(ok, 0, np.maximum(ts, t[s] - fr[s]))
        # owner in an action window (O)
        if n[OWNER]:
            o = typ == OWNER
            p, w = ph[o], own[o]
            act = F[w, FC_ACT]
            ok = _in(act, self.p_act_lo[p], self.p_act_hi[p])
            sq, po = F[w, FC_SEQ], F[w, FC_POSE]
            ok &= (sq >= self.p_oseq[p, 0]) & (sq <= self.p_oseq[p, 1])
            ok &= (po >= self.p_opose[p, 0]) & (po <= self.p_opose[p, 1])
            ok &= ~self.p_ts0[p] | (F[w, FC_TS] == 0)
            armed[c[o]] = ok
        # owner animation reaching (seq, pose) (A)
        if n[ANIM]:
            a = typ == ANIM
            armed[c[a]], eta[c[a]] = self._anim(ph[a], char[a], F, own[a])
        # distance window (P)
        if n[PROX]:
            p_ = typ == PROX
            p = ph[p_]
            w = np.where(self.p_owner[p], own[p_], opp[p_])
            act = F[w, FC_ACT]
            dx = np.where(np.isnan(self.p_dxlv[p, 0]), self.p_dx[p],
                          self.p_dxlv[p, self._level(p, F, own[p_])])
            ok = (F[w, FC_VIS] != 0) & (fr[p_] >= self.p_arm[p])
            ok &= np.abs(Fxy[w, 0] - oxy[p_, 0]) <= dx
            ok &= np.abs(Fxy[w, 1] - oxy[p_, 1]) <= self.p_dy[p]
            ok &= ~_in(act, self.p_ex_lo[p], self.p_ex_hi[p])
            ok &= ~self.p_has_acts[p] | _in(act, self.p_act_lo[p], self.p_act_hi[p])
            armed[c[p_]] = ok
            tp = t[p_]
            eta[c[p_]] = np.where(~ok & (tp > 0) & (fr[p_] < tp), tp - fr[p_], 0)

    def _anim(self, p, char, F, w):
        Fw = F[w]
        act, sq, po, pf = Fw[:, FC_ACT], Fw[:, FC_SEQ], Fw[:, FC_POSE], Fw[:, FC_FRAME]
        ka = (p << 40) | (char << 16) | act
        ia = np.searchsorted(self._a_keys, ka)
        np.minimum(ia, len(self._a_keys) - 1, out=ia)
        in_acts = self._a_keys[ia] == ka
        S = self.p_seq[p]
        past = (sq > S) | ((sq == S) & (po >= self.p_pose[p]))
        # the owner's position in its action (sequences played in index order) and the target's
        k3 = (char << 32) | (act << 16) | sq
        i3 = np.searchsorted(self._t_keys, k3)
        np.minimum(i3, len(self._t_keys) - 1, out=i3)
        tot = self._t_tot[i3]
        pos = self._t_cum[i3] + np.where(self._t_loop[i3], pf % np.maximum(tot, 1), pf)
        target = np.where(in_acts, self._a_tgt[ia], -1)
        win = self.p_win[p]
        in_win = (win == 0) | ((target >= 0) & (pos - target < win))
        armed = (in_acts & past & in_win & (~self.p_ts0[p] | (Fw[:, FC_TS] == 0))) | (self.p_rel[p] & ~in_acts)
        # eta: through non-looping sequences only
        ok = ~past & (target >= 0) & (self._t_keys[i3] == k3) & (self._t_nloop[i3] >= S)
        eta = np.where(ok, np.maximum(target - pos, 0) + self.p_add[p], 0)
        return armed, eta


_SHARED = None
_SHARED_V14 = None


def trigger_rules() -> TriggerRules:
    """The shipped v1 table, loaded once per process (V12/V13 compatible)."""
    global _SHARED
    if _SHARED is None:
        _SHARED = TriggerRules()
    return _SHARED


def trigger_rules_v14() -> TriggerRules:
    """The V14 trigger rules table (with fixed Reisen 10|847 phantom window), loaded once per process."""
    global _SHARED_V14
    if _SHARED_V14 is None:
        _SHARED_V14 = TriggerRules(v14=True)
    return _SHARED_V14


# -- fighter context ------------------------------------------------------------------------------------

def slot_levels(skills, character):
    """Skill level per slot (5) of a protocol.ExtFighter.skills byte string, as ext_player_features reads it:
    the best level over the slot's variants (0xFF: not equipped), clamped to LV_MAX."""
    from .skill_table import SKILL_SLOT_MOTION
    n_slots = len(SKILL_SLOT_MOTION.get(int(character), ())) or 4
    out = []
    for slot in range(5):
        best = 0
        if slot < n_slots:
            for var in range(3):
                sid = var * n_slots + slot
                if sid < len(skills) and skills[sid] != 0xFF and skills[sid] > best:
                    best = skills[sid]
        out.append(min(best, LV_MAX))
    return out


def fighter_ctx_live(frame, ext):
    """(F int64 [2, FC_DIM], Fxy float64 [2, 2]) of one frame with its extension packet."""
    F, xy = [], []
    for s in (0, 1):
        p, e = frame.players[s], ext.players[s]
        F.append([int(p.face != 0), p.action, p.sequence, p.pose, e.frame, min(max(e.time_stop, 0), TS_MAX)]
                 + slot_levels(e.skills, p.character))
        xy.append((p.x, p.y))
    return np.asarray(F, dtype=np.int64), np.asarray(xy, dtype=np.float64)


def fighter_ctx_arrays(face, u16, xy, pframe, player):
    """(F int64 [2N, FC_DIM], Fxy float64 [2N, 2]), row 2 * i + side, from per-frame arrays: face int [N, 2],
    u16 [N, 2, >= 3] (action, sequence, pose), xy [N, 2, 2], the motion frame counters [N, 2] and the sidecar's
    per-player features [N, 2, 20] (model_v12.ext_player_features: levels at 4..8 as level / 4, time stop at 13
    as t / 120)."""
    N = len(face)
    F = np.zeros((N, 2, FC_DIM), dtype=np.int64)
    F[:, :, FC_VIS] = np.asarray(face) != 0
    F[:, :, FC_ACT:FC_POSE + 1] = np.asarray(u16)[:, :, :3]
    F[:, :, FC_FRAME] = pframe
    pl = np.asarray(player, dtype=np.float64)
    F[:, :, FC_TS] = np.rint(pl[:, :, 13] * TS_MAX)
    F[:, :, FC_LV0:] = np.rint(pl[:, :, 4:9] * 4.0)
    return F.reshape(2 * N, FC_DIM), np.asarray(xy, dtype=np.float64).reshape(2 * N, 2)
