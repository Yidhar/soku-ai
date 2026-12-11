"""v12 object activation dims, game knowledge (game_knowledge.py) and the upgrade of v12 checkpoints to the current
inputs (model_v12.upgrade_v12_knowledge). Pure Python except the tests marked needs_data (real project data from
SOKU_AI_ROOT, default D:/thsoku/soku-ai)."""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import protocol as w
from soku_ai.game_knowledge import (
    FIGHTER_DYN_NAMES,
    KB_PER_FIGHTER,
    KN_NUMERIC_DIM,
    KNOWLEDGE_VERSION,
    NA,
    ACTION_DESC_NAMES,
    knowledge,
)
from soku_ai.model import FrameTracker, SokuActorCritic, checkpoint_v12, features, net_from_checkpoint
from soku_ai.model_v12 import (
    NUM_TAIL_V12,
    NUM_NUMERIC_V12,
    OBJ_DIM_V12,
    activation_table,
    load_activation_table,
    match_ext_objects,
    match_ext_raw,
    object_activation,
    object_raw_rows,
    object_token_ext,
    upgrade_v12_knowledge,
)

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SOKU_AI_ROOT", r"D:/thsoku/soku-ai"))
V12_DIR = DATA_ROOT / "data" / "v12"
needs_data = pytest.mark.skipif(not (DATA_ROOT / "data" / "ext_corpus_v1").is_dir(),
                                reason="real project data not found (SOKU_AI_ROOT)")
LEGACY = dict(d_ext=16, input_delay=0, hold_lock_px=220.0, ext=True)        # a v12 config from before the change
D = 32


# ---------------------------------------------------------------------------------------------------
# Object activation statistics (object_activation_v2.json)
# ---------------------------------------------------------------------------------------------------

def _table(tmp_path):
    t = {
        "18|851": dict(segments=100, hit_segments=80, p_hit=0.8, countdown_ok=1.0, frame_at_hit_p10=20.0,
                       frame_at_hit_p50=60.0, frame_at_hit_p90=90.0),          # a mine: dormant, counts down
        "18|852": dict(segments=100, hit_segments=90, p_hit=0.9, countdown_ok=0.2, frame_at_hit_p10=5.0,
                       frame_at_hit_p50=30.0, frame_at_hit_p90=50.0),          # dormant, counter unreliable
        "18|900": dict(segments=1000, hit_segments=0, p_hit=0.0, countdown_ok=None),   # a visual effect
    }
    p = tmp_path / "act.json"
    p.write_text(json.dumps(dict(version=2, table=t)))
    return load_activation_table(p)


def test_activation_dims_dormant_effect_unknown_and_no_ext(tmp_path):
    tab = _table(tmp_path)
    assert tab.global_p_hit == pytest.approx(170 / 1200)
    #            matched  char  action  frame  n_attack
    rows = [(True, 18, 851, 30, 0),     # dormant mine, 30 frames before its typical first attack box
            (True, 18, 851, 30, 2),     # same kind, already has an attack box: not dormant
            (True, 18, 851, 95, 0),     # past p90: not dormant any more
            (True, 18, 851, 0, 0),      # eta clamps at 1 s (60 frames / 60)
            (True, 18, 852, 10, 0),     # dormant, but the counter is not a countdown: eta 0
            (True, 18, 900, 10, 0),     # visual effect
            (True, 7, 851, 10, 0),      # unknown key (other character): the global hit share
            (False, 18, 851, 30, 0)]    # no extension object
    m, ch, ac, fr, na = (np.array(c) for c in zip(*rows))
    out = object_activation(m, ch, ac, fr, na, tab)
    assert out.dtype == np.float32 and out.shape == (8, 3)
    exp = [(0.8, 1, 0.5), (0.8, 0, 0), (0.8, 0, 0), (0.8, 1, 1.0), (0.9, 1, 0), (0.0, 0, 0),
           (170 / 1200, 0, 0), (0, 0, 0)]
    assert np.allclose(out, np.array(exp, dtype=np.float32))
    assert (out >= 0).all() and (out[:, 0] <= 1).all() and (out[:, 2] <= 2).all()


def test_shipped_activation_table_is_small_and_sane():
    raw = json.loads((REPO / "python" / "soku_ai" / "object_activation_v2.json").read_text())
    assert raw["version"] == 2 and raw["min_segments"] == 30
    assert all(e["segments"] >= 30 for e in raw["table"].values())
    tab = activation_table()
    assert 0.1 < tab.global_p_hit < 0.25 and len(tab.keys) == len(raw["table"])
    assert ((tab.p_hit >= 0) & (tab.p_hit <= 1)).all()


# ---------------------------------------------------------------------------------------------------
# Game knowledge: A (actions), B (fighters), C (objects)
# ---------------------------------------------------------------------------------------------------

def test_action_descriptor_of_utsuho_5a():
    kn = knowledge()
    assert kn.version == KNOWLEDGE_VERSION
    d = dict(zip(ACTION_DESC_NAMES, kn.action_rows([18], [300])[0].tolist()))
    # Utsuho 5A: poses 6 (startup) | 2 + 4 (attack boxes) | 10 + 5 + 5 (recovery) frames, 750 damage
    assert d["known"] == 1 and d["has_attack"] == 1
    assert d["startup"] == pytest.approx(6 / 60) and d["active"] == pytest.approx(6 / 30)
    assert d["recovery"] == pytest.approx(20 / 60) and d["total"] == pytest.approx(32 / 60)
    assert d["damage"] == pytest.approx(0.75)
    assert not kn.action_rows([18], [2047]).any()                       # unknown action: zero row
    m = kn.action_matrix
    assert m.min() >= -1.0 and m.max() <= 3.0 and len(ACTION_DESC_NAMES) == NA


def test_fighter_windows_through_utsuho_5a():
    kn = knowledge()
    names = list(FIGHTER_DYN_NAMES)

    def at(pose, sub, use_ext=False, ef=0, exact=True):
        return dict(zip(names, kn.fighter([True], [18], [300], [0], [pose], [sub], [exact], [ef], [use_ext])[0].tolist()))
    a = at(0, 0)
    assert a["resolved"] == 1 and a["attack_now"] == 0 and a["attack_ahead"] == 1
    assert a["until_attack"] == pytest.approx(6 / 60) and a["seq_left"] == pytest.approx(32 / 60)
    a = at(0, 4)
    assert a["until_attack"] == pytest.approx(2 / 60)
    a = at(1, 1)                                    # inside the 6 active frames
    assert a["attack_now"] == 1 and a["active_left"] == pytest.approx(5 / 30) and a["until_attack"] == 0
    a = at(3, 0)                                    # recovery: 20 frames left, no attack ahead
    assert a["attack_now"] == 0 and a["attack_ahead"] == 0 and a["seq_left"] == pytest.approx(20 / 60)
    # the opponent: no `sub`, position from the extension packet's frame counter (12 = 10 + 2 into pose 3)
    a = at(3, 0, use_ext=True, ef=14, exact=False)
    assert a["pos_exact"] == 1 and a["seq_left"] == pytest.approx(18 / 60)
    a = at(3, 0, use_ext=True, ef=3, exact=False)   # counter outside the pose: fall back to its start
    assert a["pos_exact"] == 0 and a["seq_left"] == pytest.approx(20 / 60)
    assert not kn.fighter([False], [18], [300], [0], [0], [0], [True], [0], [False]).any()   # not visible


def test_fighter_python_path_equals_numpy_path():
    kn = knowledge()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(kn.keys), 3000)
    ch, ac = kn.keys[idx] >> 48, (kn.keys[idx] >> 32) & 0xFFFF
    sq, po = (kn.keys[idx] >> 16) & 0xFFFF, kn.keys[idx] & 0xFFFF
    sub = rng.integers(0, 30, 3000)
    ef = rng.integers(0, 400, 3000)
    valid, exact, use = rng.random(3000) < 0.9, rng.random(3000) < 0.5, rng.random(3000) < 0.7
    po = np.where(rng.random(3000) < 0.05, po + 50, po)               # some unknown poses
    vec = kn.fighter(valid, ch, ac, sq, po, sub, exact, ef, use)
    py = kn.fighter_rows(list(zip(valid.tolist(), ch.tolist(), ac.tolist(), sq.tolist(), po.tolist(), sub.tolist(),
                                  exact.tolist(), ef.tolist(), use.tolist())))
    assert vec.shape == (3000, KB_PER_FIGHTER) and np.array_equal(vec, py)
    assert vec[:, 0].sum() > 2000


def test_object_lookup_vectorized_equals_reference():
    kn = knowledge()
    rng = random.Random(3)
    rows = []
    obj_rows = np.nonzero(((kn.keys >> 32) & 0xFFFF) >= 800)[0]
    for _ in range(4000):
        i = int(obj_rows[rng.randrange(len(obj_rows))])
        r = kn.rows[i]
        ch, ac = int(kn.keys[i] >> 48), int(kn.keys[i] >> 32 & 0xFFFF)
        fr = int(r[0]) + rng.randrange(max(int(r[1]), 1)) + rng.choice((0, 0, int(r[2]), 7 * int(r[2]) + 3, 5000))
        ff, af = int(r[8]) & 0xFFFFFFFF, int(r[9]) & 0xFFFFFFFF
        if rng.random() < 0.2:
            ff ^= 1 << rng.randrange(24)
        img = int(r[7]) if rng.random() < 0.95 else rng.randrange(2000)
        rows.append((1, ch, ac, img, fr, 0, 0, ff, af))
    r = np.array(rows, dtype=np.int64)
    vec = kn.objects(r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 7], r[:, 8])
    ref = np.array([kn.object(x[1], x[2], x[3], x[4], x[7], x[8]) for x in rows], dtype=np.float32)
    assert np.array_equal(vec, ref)
    assert 0.3 < vec[:, 0].mean() < 1.0                               # both resolved and unresolved cases
    # the per-group frame tables answer most objects; the general pair path agrees with them
    pairs = kn._objects_pairs(r[:, 0], r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 7], r[:, 8])
    assert np.array_equal(vec, pairs)


def _ext_object(action, image, frame, x, y, ff=0, af=0, n_attack=0):
    return w.ExtObject(id=1, x=x, y=y, action=action, image=image, frame=frame, frame_flags=ff, attack_flags=af,
                       n_attack=n_attack, attack=((1, 2, 3, 4),) * n_attack, n_hurt=1, hurt=((1, 2, 3, 4),), active=1)


def _frame_with(objects, me_char=18, opp_char=15, me_action=300, sub=2):
    return w.Frame(seq=5, weather=0, scene_id=5, match_state=2, objects=tuple(objects), players=(
        w.Fighter(x=400.0, face=1, character=me_char, action=me_action, sequence=0, pose=0, sub=sub, hp=9000),
        w.Fighter(x=800.0, face=-1, character=opp_char, action=0, hp=9000)))


def test_object_token_dims_on_a_frame():
    """Token = 18 v8 dims, 6 ext dims, 3 activation, 4 knowledge, 3 trigger dims."""
    kn = knowledge()
    # a real Utsuho object pose (owner P1 = character 18)
    i = int(np.nonzero(((kn.keys >> 48) == 18) & (((kn.keys >> 32) & 0xFFFF) == 800))[0][0])
    r = kn.rows[i]
    objs = [w.Object(500.0, 100.0, 1.0, 0.0, 20.0, 20.0, 0, 1, 0, 0),     # real kind
            w.Object(520.0, 100.0, 1.0, 0.0, 20.0, 20.0, 0, 1, 0, 0),     # unknown kind
            w.Object(540.0, 100.0, 1.0, 0.0, 20.0, 20.0, 1, 1, 0, 0)]     # opponent's, no ext object
    f = _frame_with(objs)
    ext = w.Ext(5, objects=((_ext_object(800, int(r[7]), int(r[0]), 500.0, 100.0, int(r[8]) & 0xFFFFFFFF,
                                         int(r[9]) & 0xFFFFFFFF, int(r[4])),
                             _ext_object(3999, 5, 3, 520.0, 100.0)), ()), object_totals=(2, 0))
    tr = FrameTracker(v12=True)
    tr.update(f, 0)
    s = features(f, 0, "cpu", 12, tracker=tr, ext=ext)
    o = s[4][0]
    assert o.shape == (3, OBJ_DIM_V12) == (3, 54)
    assert o[0, 20] == 1 and o[1, 20] == 1 and o[2, 20] == 0           # ext-present flag
    assert o[0, 27] == 1                                               # resolved pose
    assert o[1, 24] == pytest.approx(activation_table().global_p_hit) and o[1, 27] == 0
    assert not o[2, 18:].any()                                         # unmatched: all ext dims zero
    assert o[0, 31] == 1 and o[0, 32] == 0 and o[0, 33] == pytest.approx(0.2)   # 18|800: immediate, live sequence
    assert not o[1:, 31:34].any()                                      # unknown kind / unmatched: no rule
    assert o[1, 48] == 1 and o[1, 48:54].sum() == 1                    # matched, no rule: kind "none"
    assert not o[2, 34:].any()                                         # unmatched: no geometry, no kind
    # numeric tail: A me, A opp, B me, B opp
    tail = s[0][0, -(KN_NUMERIC_DIM + NUM_TAIL_V12):-NUM_TAIL_V12]
    assert s[0].shape[1] == NUM_NUMERIC_V12 + KN_NUMERIC_DIM + NUM_TAIL_V12
    assert o[0, 48 + 1] == 1 and o[0, 48:54].sum() == 1               # trigger kind 0.2 = "nothing", one-hot
    assert torch.equal(tail[:NA], torch.from_numpy(kn.action_rows([18], [300])[0]))
    b_me = tail[2 * NA:2 * NA + KB_PER_FIGHTER]
    assert b_me[0] == 1 and b_me[1] == 1 and b_me[4] == pytest.approx(4 / 60)   # pose 0, sub 2: 4 frames to go
    # without the extension packet: the object dims are zero, A and my B are not
    s2 = features(f, 0, "cpu", 12, tracker=tr, ext=None)
    k0, k1 = -(KN_NUMERIC_DIM + NUM_TAIL_V12), -(KB_PER_FIGHTER + NUM_TAIL_V12)
    assert not s2[4][0, :, 18:].any() and torch.equal(s2[0][0, k0:k1], s[0][0, k0:k1])


def test_merged_live_matching_equals_matching_then_rows():
    rng = random.Random(1)
    for t in range(200):
        objs, eobjs = [], ([], [])
        for k in range(rng.randrange(0, 40)):
            owner = rng.choice((0, 1, 1, 2))
            far = rng.random() < 0.1
            o = w.Object(1e10 if far else rng.randrange(1200) * 1.0, rng.randrange(600) * 1.0, 0.0, 0.0,
                         0.0 if far else 10.0, 0.0 if far else 10.0, owner, 1, 0, 0)
            objs.append(o)
            if owner in (0, 1) and rng.random() < 0.8:
                if rng.random() < 0.2:
                    eobjs[owner].append(w.ExtObject(x=-1.0, y=-1.0, active=rng.choice((0, 1))))
                eobjs[owner].append(_ext_object(800 + rng.randrange(60), rng.randrange(500), rng.randrange(90),
                                                o.x, o.y, rng.randrange(1 << 30), rng.randrange(1 << 30)))
        ext = w.Ext(t, objects=(tuple(eobjs[0]), tuple(eobjs[1])))
        chars = (18, 15)
        from soku_ai.model import is_sentinel_object
        ref = object_raw_rows(objs, match_ext_objects(objs, ext), chars, is_sentinel_object)
        assert match_ext_raw(objs, ext, chars) == ref


# ---------------------------------------------------------------------------------------------------
# Object trigger rules (object_triggers.py): token dims [31, 34)
# ---------------------------------------------------------------------------------------------------

def _seq_with_unique_image(char, min_seqs=2, skip=()):
    """(action, seq, image, frame) of an object kind of `char` with an image that only one of its sequences uses
    (so the phase resolution has a single answer); frame = a frame of a pose with that image."""
    from soku_ai.game_knowledge import P_IMAGE, P_OFF
    kn = knowledge()
    k = kn.keys
    sel = ((k >> 48) == char) & (((k >> 32) & 0xFFFF) >= 800)
    by = {}
    for key, r in zip(k[sel].tolist(), kn.rows[sel].tolist()):
        by.setdefault(((key >> 32) & 0xFFFF, r[P_IMAGE]), []).append(((key >> 16) & 0xFFFF, r[P_OFF]))
    seqs_of = {}
    for (a, _img), v in by.items():
        seqs_of.setdefault(a, set()).update(s for s, _ in v)
    for (a, img), v in sorted(by.items()):
        if a in skip or len(seqs_of[a]) < min_seqs or len({s for s, _ in v}) != 1:
            continue
        return a, v[0][0], img, v[0][1]
    raise AssertionError("no kind with a unique image")


def _rules(tmp_path, char, action, phases, cls="timer", **extra):
    from soku_ai.object_triggers import TriggerRules
    ent = dict(name="test", src="test", cls=cls, conf="high", phases={str(s): p for s, p in phases.items()}, **extra)
    p = tmp_path / f"trig_{char}_{action}_{len(list(tmp_path.iterdir()))}.json"
    p.write_text(json.dumps(dict(version="test", table={f"{char}|{action}": ent})))
    return TriggerRules(p)


def _ctx(owner=None, opp=None):
    """Fighter context rows: row 0 the owner, row 1 its opponent (dict fields over defaults)."""
    from soku_ai.object_triggers import FC_DIM
    rows, xy = [], []
    for d in (owner or {}, opp or {}):
        r = [d.get("vis", 1), d.get("action", 0), d.get("seq", 0), d.get("pose", 0), d.get("frame", 0),
             d.get("ts", 0)] + list(d.get("lv", (0, 0, 0, 0, 0)))
        assert len(r) == FC_DIM
        rows.append(r)
        xy.append((d.get("x", 0.0), d.get("y", 0.0)))
    return np.array(rows, dtype=np.int64), np.array(xy, dtype=np.float64)


def _eval(tr, char, action, image, frame, n_attack=0, owner=None, opp=None, oxy=(0.0, 0.0)):
    F, Fxy = _ctx(owner, opp)
    raw = np.array([[1, char, action, image, frame, n_attack, 0, 0, 0]], dtype=np.int64)
    out = tr.evaluate(raw, F, Fxy, np.array([0]), np.array([1]), np.array([oxy], dtype=np.float64))
    assert out.dtype == np.float32 and out.shape == (1, 3)
    return tuple(float(x) for x in out[0])


def test_trigger_rules_timer_input_and_level_tables(tmp_path):
    a, s, img, f0 = _seq_with_unique_image(18)
    tr = _rules(tmp_path, 18, a, {s: dict(s="T", t=30, add=5)})
    assert _eval(tr, 18, a, img, 10) == pytest.approx((0.0, 25 / 60, 0.4))        # 20 frames + 5 later
    assert _eval(tr, 18, a, img, 30) == pytest.approx((1.0, 0.0, 0.4))
    assert _eval(tr, 18, a, img, 0) == pytest.approx((0.0, 35 / 60, 0.4))
    tr = _rules(tmp_path, 18, a, {s: dict(s="T", t=0, t_lv=[200, 150, 100, 80, 60], slot=2)})
    lv = lambda v: dict(lv=(0, 0, v, 0, 0))                                         # noqa: E731
    assert _eval(tr, 18, a, img, 10, owner=lv(0)) == pytest.approx((0.0, 2.0, 0.4))   # clamped at 2 s
    assert _eval(tr, 18, a, img, 10, owner=lv(2)) == pytest.approx((0.0, 90 / 60, 0.4))
    assert _eval(tr, 18, a, img, 70, owner=lv(6)) == pytest.approx((1.0, 0.0, 0.4))   # level clamps to 4
    tr = _rules(tmp_path, 18, a, {s: dict(s="I", t=180)}, cls="owner_input")
    assert _eval(tr, 18, a, img, 120) == pytest.approx((0.0, 1.0, 0.6))
    assert _eval(tr, 18, a, img, 180) == pytest.approx((1.0, 0.0, 0.6))


def test_trigger_rules_owner_action_time_stop_and_constant_phases(tmp_path):
    a, s, img, f0 = _seq_with_unique_image(18)
    tr = _rules(tmp_path, 18, a, {s: dict(s="O", acts=[[200, 202], [214, 214]], oseq=[1, 2], ts0=1)},
                cls="owner_action")
    assert _eval(tr, 18, a, img, 5, owner=dict(action=201, seq=1)) == (1.0, 0.0, pytest.approx(0.6))
    assert _eval(tr, 18, a, img, 5, owner=dict(action=214, seq=2))[0] == 1.0
    assert _eval(tr, 18, a, img, 5, owner=dict(action=203, seq=1))[0] == 0.0       # not in the actions
    assert _eval(tr, 18, a, img, 5, owner=dict(action=201, seq=0))[0] == 0.0       # sequence out of range
    assert _eval(tr, 18, a, img, 5, owner=dict(action=201, seq=1, ts=3))[0] == 0.0  # time stop running
    tr = _rules(tmp_path, 18, a, {s: dict(s="S", t=5)})
    assert _eval(tr, 18, a, img, 10, owner=dict(ts=30)) == pytest.approx((0.0, 0.5, 0.6))
    assert _eval(tr, 18, a, img, 2, owner=dict(ts=0)) == pytest.approx((0.0, 3 / 60, 0.6))
    assert _eval(tr, 18, a, img, 10, owner=dict(ts=0)) == pytest.approx((1.0, 0.0, 0.6))
    for ph, cls, exp in ((dict(s="L"), "immediate", (1.0, 0.0, 0.2)), (dict(s="X"), "timer", (0.0, 0.0, 0.2)),
                         (dict(s="C"), "collision", (0.0, 0.0, 1.0)), (dict(s="W"), "other", (0.0, 0.0, 1.0))):
        tr = _rules(tmp_path, 18, a, {s: ph}, cls=cls)
        assert _eval(tr, 18, a, img, 3) == pytest.approx(exp)
    tr = _rules(tmp_path, 18, a, {s: dict(s="W")}, cls="timer")
    assert _eval(tr, 18, a, img, 3, n_attack=2) == pytest.approx((1.0, 0.0, 0.4))   # W: the attack box decides


def test_trigger_rules_opponent_and_owner_proximity(tmp_path):
    a, s, img, f0 = _seq_with_unique_image(0)
    tr = _rules(tmp_path, 0, a, {s: dict(s="P", who="opp", dx=120.0, dy=10.0, arm=30, excl=[[97, 99], [197, 199]],
                                         t=90)}, cls="opponent_proximity")
    near = dict(x=550.0, y=0.0)
    obj = (500.0, 0.0)
    assert _eval(tr, 0, a, img, 40, opp=near, oxy=obj) == pytest.approx((1.0, 0.0, 0.8))
    assert _eval(tr, 0, a, img, 20, opp=near, oxy=obj) == pytest.approx((0.0, 70 / 60, 0.8))   # not armed yet
    assert _eval(tr, 0, a, img, 40, opp=dict(x=700.0), oxy=obj)[0] == 0.0                    # too far in x
    assert _eval(tr, 0, a, img, 40, opp=dict(x=550.0, y=30.0), oxy=obj)[0] == 0.0            # too high
    assert _eval(tr, 0, a, img, 40, opp=dict(near, action=98), oxy=obj)[0] == 0.0            # knocked down
    assert _eval(tr, 0, a, img, 40, opp=dict(near, vis=0), oxy=obj)[0] == 0.0                # not visible
    assert _eval(tr, 0, a, img, 95, opp=dict(x=700.0), oxy=obj) == pytest.approx((0.0, 0.0, 0.8))   # timed out
    tr = _rules(tmp_path, 0, a, {s: dict(s="P", who="owner", dx=75.0, dy=100.0, acts=[[300, 699]])},
                cls="owner_animation")
    assert _eval(tr, 0, a, img, 5, owner=dict(x=520.0, action=300), oxy=obj) == pytest.approx((1.0, 0.0, 0.6))
    assert _eval(tr, 0, a, img, 5, owner=dict(x=520.0, action=0), oxy=obj)[0] == 0.0
    assert _eval(tr, 0, a, img, 5, owner=dict(x=520.0, action=300), opp=near, oxy=(900.0, 0.0))[0] == 0.0


def _owner_action_with_chain(char):
    """(action, total of seq 0, offset of pose 1 of seq 1) of an owner action whose seq 0 does not loop and whose
    seq 1 has a pose 1."""
    from soku_ai.game_knowledge import P_LOOP, P_OFF, P_TOTAL
    kn = knowledge()
    for a in range(300, 700):
        r0 = kn._row_of_key.get((char << 48) | (a << 32))
        r1 = kn._row_of_key.get((char << 48) | (a << 32) | (1 << 16) | 1)
        if r0 and r1 and not r0[P_LOOP] and r0[P_TOTAL] > 3:
            return a, r0[P_TOTAL], r1[P_OFF]
    raise AssertionError("no chained owner action")


def test_trigger_rules_owner_animation_eta_window_and_release(tmp_path):
    a, s, img, f0 = _seq_with_unique_image(18)
    oa, tot0, off11 = _owner_action_with_chain(18)
    tr = _rules(tmp_path, 18, a, {s: dict(s="A", acts=[[oa, oa]], seq=1, pose=1)}, cls="owner_animation")
    # owner in seq 0, 2 frames in: tot0 - 2 frames to the end of seq 0, then off11 into seq 1
    exp = min((tot0 - 2 + off11) / 60, 2.0)
    assert _eval(tr, 18, a, img, 0, owner=dict(action=oa, seq=0, pose=0, frame=2)) == pytest.approx((0.0, exp, 0.6))
    assert _eval(tr, 18, a, img, 0, owner=dict(action=oa, seq=1, pose=1, frame=off11)) == pytest.approx(
        (1.0, 0.0, 0.6))
    assert _eval(tr, 18, a, img, 0, owner=dict(action=oa, seq=2, pose=0)) [0] == 1.0          # past the target
    assert _eval(tr, 18, a, img, 0, owner=dict(action=oa + 1000, seq=0)) == pytest.approx((0.0, 0.0, 0.6))
    tr = _rules(tmp_path, 18, a, {s: dict(s="A", acts=[[oa, oa]], seq=1, pose=1, rel=1, win=4)},
                cls="owner_animation")
    assert _eval(tr, 18, a, img, 0, owner=dict(action=0))[0] == 1.0                           # released
    at = dict(action=oa, seq=1, pose=1, frame=off11)
    assert _eval(tr, 18, a, img, 0, owner=at)[0] == 1.0
    assert _eval(tr, 18, a, img, 0, owner=dict(at, frame=off11 + 4))[0] == 0.0                # window over


def test_trigger_rules_unknown_disabled_unmatched_and_auto_phases(tmp_path):
    from soku_ai.game_knowledge import P_SEQ_ATK
    from soku_ai.object_triggers import TriggerRules
    a, s, img, f0 = _seq_with_unique_image(18)
    tr = _rules(tmp_path, 18, a, {s: dict(s="T", t=30)})
    assert _eval(tr, 18, a + 1, img, 10) == (0.0, 0.0, 0.0)                     # kind without a rule
    assert _eval(tr, 17, a, img, 10) == (0.0, 0.0, 0.0)                         # other character
    F, Fxy = _ctx()
    raw = np.array([[0, 18, a, img, 10, 0, 0, 0, 0]], dtype=np.int64)          # no matched extension object
    assert not tr.evaluate(raw, F, Fxy, np.array([0]), np.array([1]), np.zeros((1, 2))).any()
    assert tr.evaluate(raw[:0], F, Fxy, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 2))).shape == (0, 3)
    dis = _rules(tmp_path, 18, a, {s: dict(s="T", t=30)}, disabled="test")
    assert _eval(dis, 18, a, img, 10) == (0.0, 0.0, 0.0)
    # sequences without a written phase: L if the pattern sequence has an attack box, else U (attack box decides);
    # an image the pattern does not have: the default phase (W)
    kn = knowledge()
    k = kn.keys
    rows = np.nonzero(((k >> 48) == 18) & (((k >> 32) & 0xFFFF) == a))[0]
    seq_atk = {int((k[i] >> 16) & 0xFFFF): bool(kn.rows[i, P_SEQ_ATK]) for i in rows}
    tr = _rules(tmp_path, 18, a, {})
    got = _eval(tr, 18, a, img, f0)
    assert got == ((1.0, 0.0, pytest.approx(0.2)) if seq_atk[s] else (0.0, 0.0, pytest.approx(0.2)))
    assert _eval(tr, 18, a, 65000, 3) == pytest.approx((0.0, 0.0, 0.4))
    assert _eval(tr, 18, a, 65000, 3, n_attack=1) == pytest.approx((1.0, 0.0, 0.4))
    assert isinstance(tr, TriggerRules)


def _reference_phase(tr, ch, ac, img, fr, ff, af):
    """Scalar reference of TriggerRules.phase_ids: candidates with the image (one phase among them: that one), the
    frame filter, the flag filter (when several remain and some match), then agreement or the kind's default."""
    from soku_ai.game_knowledge import P_AFLAGS, P_FFLAGS, P_LOOP, P_OFF, P_TOTAL, P_DUR
    kn = knowledge()
    rk = ch * 65536 + ac
    i = int(np.searchsorted(tr.rule_keys, rk))
    if i >= len(tr.rule_keys) or tr.rule_keys[i] != rk:
        return 0
    dflt = int(tr.rule_default[i])
    cands = kn._by_image.get((ch, ac, img & 0xFFFF))
    if not cands:
        return dflt
    phs = {tr._seq_phase[(ch, ac, int((kn.keys[j] >> 16) & 0xFFFF))] for j in cands}
    if len(phs) == 1:                     # every pose with this image is in the same phase: the frame is not needed
        return phs.pop()
    hit = []
    for j in cands:
        r = kn._rows_py[j]
        t = fr % r[P_TOTAL] if (r[P_LOOP] and r[P_TOTAL] > 0) else fr
        if r[P_OFF] <= t < r[P_OFF] + r[P_DUR]:
            hit.append(j)
    if len(hit) > 1:
        same = [j for j in hit if (kn._rows_py[j][P_FFLAGS] & 0xFFFFFFFF) == ff
                and (kn._rows_py[j][P_AFLAGS] & 0xFFFFFFFF) == af]
        hit = same or hit
    phs = {tr._seq_phase[(ch, ac, int((kn.keys[j] >> 16) & 0xFFFF))] for j in hit}
    return phs.pop() if len(phs) == 1 else dflt


def test_trigger_phase_lookup_vectorized_equals_reference():
    from soku_ai.object_triggers import trigger_rules
    tr = trigger_rules()
    kn = knowledge()
    rng = random.Random(7)
    keys = set(tr.rule_keys.tolist())
    obj_rows = [i for i in np.nonzero(((kn.keys >> 32) & 0xFFFF) >= 800)[0].tolist()
                if int(kn.keys[i] >> 48) * 65536 + int(kn.keys[i] >> 32 & 0xFFFF) in keys]
    rows = []
    for _ in range(6000):
        i = obj_rows[rng.randrange(len(obj_rows))]
        r = kn.rows[i]
        ch, ac = int(kn.keys[i] >> 48), int(kn.keys[i] >> 32 & 0xFFFF)
        fr = int(r[0]) + rng.randrange(max(int(r[1]), 1)) + rng.choice((0, 0, int(r[2]), 7 * int(r[2]) + 3, 5000))
        ff, af = int(r[8]) & 0xFFFFFFFF, int(r[9]) & 0xFFFFFFFF
        if rng.random() < 0.2:
            ff ^= 1 << rng.randrange(24)
        img = int(r[7]) if rng.random() < 0.95 else rng.randrange(2000)
        if rng.random() < 0.05:
            ac += 1                                        # mostly a kind without a rule
        rows.append((1, ch, ac, img, fr, 0, 0, ff, af))
    raw = np.array(rows, dtype=np.int64)
    vec = tr.phase_ids(raw)
    ref = np.array([_reference_phase(tr, x[1], x[2], x[3], x[4], x[7], x[8]) for x in rows])
    assert np.array_equal(vec, ref)
    dflt = np.isin(vec, tr.rule_default)
    assert 0.2 < (vec > 0).mean() and dflt.mean() < 0.6           # both resolved and default answers


def test_shipped_trigger_table_covers_the_notes():
    from soku_ai.object_triggers import CLASS_KIND, TRIGGERS_FILE, trigger_rules
    raw = json.loads((REPO / "python" / "soku_ai" / TRIGGERS_FILE).read_text())
    tab = raw["table"]
    assert raw["version"] == "object_triggers_v1" and len(tab) >= 270
    assert {e["cls"] for e in tab.values()} <= set(CLASS_KIND)
    for k, e in tab.items():
        assert e["conf"] in ("high", "medium", "low"), k
        if e["cls"] != "immediate":
            assert e["phases"] or e.get("default") or e.get("own") or k in ("10|847", "15|810", "17|1007",
                                                                             "19|857"), k
    tr = trigger_rules()
    assert len(tr.rule_keys) == sum(1 for e in tab.values() if not e.get("disabled"))
    # Utsuho's sun (18|861) is harmless unless she dashes / flies
    assert tab["18|861"]["phases"]["0"]["acts"] == [[a, a] for a in (200, 202, 211, 212, 214, 217)]


def test_trigger_dims_on_a_frame_through_the_live_features():
    """Utsuho's sun (18|861, seq 0 = waiting) becomes armed when Utsuho dashes; no ext packet: zeros."""
    from soku_ai.game_knowledge import P_IMAGE, P_OFF
    from soku_ai.object_triggers import trigger_rules
    kn = knowledge()
    tr = trigger_rules()
    rows = np.nonzero(kn.keys >> 16 == (18 << 32) | (861 << 16))[0]       # (char 18, action 861, seq 0)
    img = None
    for i in rows.tolist():
        cand = kn._by_image.get((18, 861, int(kn.rows[i, P_IMAGE])))
        if {int((kn.keys[j] >> 16) & 0xFFFF) for j in cand} <= {0, 1, 2}:
            img, fr = int(kn.rows[i, P_IMAGE]), int(kn.rows[i, P_OFF])
            break
    assert img is not None
    objs = [w.Object(500.0, 250.0, 0.0, 0.0, 20.0, 20.0, 0, 1, 0, 0)]
    for me_action, armed in ((0, 0.0), (200, 1.0), (214, 1.0), (300, 0.0)):
        f = _frame_with(objs, me_char=18, me_action=me_action)
        ext = w.Ext(5, objects=((_ext_object(861, img, fr, 500.0, 250.0),), ()), object_totals=(1, 0))
        tr_ = FrameTracker(v12=True)
        tr_.update(f, 0)
        o = features(f, 0, "cpu", 12, tracker=tr_, ext=ext)[4][0]
        assert o[0, 31] == armed and o[0, 32] == 0 and o[0, 33] == pytest.approx(0.6), me_action
        assert not features(f, 0, "cpu", 12, tracker=tr_, ext=None)[4][0, :, 31:].any()
    assert tr.version == "object_triggers_v1"


def test_new_v12_nets_take_the_trigger_dims_through_zero_weights():
    torch.manual_seed(0)
    net = SokuActorCritic(D, 12, v12=dict(LEGACY, obj_dim=34, knowledge=KNOWLEDGE_VERSION, rev=2)).eval()
    for enc in (net.actor, net.critic):
        # token dims >= 20 enter after the 18 v8 dims and the 8-dim object-action embedding (rev 2)
        assert not enc.obj[0].weight[:, 37:].any() and not enc.tok_ext[0].weight[:, 37:].any()
        assert enc.obj[0].weight[:, 36].abs().sum() > 0                   # the knowledge dims are not zeroed
        assert enc.o_in_dim == 40
    # rev 3: the trigger dims, the geometry dims and the trigger-kind one-hot (token 33 is not read) enter at zero
    net = SokuActorCritic(D, 12, v12=dict(LEGACY, obj_dim=OBJ_DIM_V12, knowledge=KNOWLEDGE_VERSION)).eval()
    for enc in (net.actor, net.critic):
        assert enc.rev == 3 and enc.o_in_dim == 18 + 8 + 13 + 14 + 6 and 33 not in enc.rest_cols.tolist()
        assert not enc.obj[0].weight[:, 37:].any() and enc.obj[0].weight[:, 36].abs().sum() > 0


@needs_data
def test_trigger_dims_cost_on_the_densest_real_frames():
    """The trigger dims add < 0.1 ms per frame to the live object tokens on the densest frames of real matches
    (best of repeated runs, so a busy machine does not fail it)."""
    import timeit
    from soku_ai.model_v12 import live_object_tokens
    from soku_ai.wire_cache import RawWireCache
    from soku_ai.wire_cache_v12 import ext_bodies
    cache = RawWireCache(DATA_ROOT / "data" / "cache" / "shards_v3_raw", mmap=True)
    corpus = DATA_ROOT / "data" / "ext_corpus_v1"
    dense = []
    for sh in cache.shards[:200:10]:
        p = corpus / f"{sh['stem']}.npz"
        if not p.is_file():
            continue
        bodies = ext_bodies(p)
        f0 = int(sh["frame_start"])
        n = np.diff(np.asarray(cache.obj_offsets[f0:f0 + len(bodies) + 1]))
        for t in np.argsort(-n)[:2].tolist():
            dense.append((int(n[t]), f0 + t, bodies[t]))
    dense = sorted(dense, key=lambda x: -x[0])[:6]
    assert dense and dense[0][0] >= 60
    added = []
    for n, g, body in dense:
        f = cache.reconstruct_frame(g)
        e = w.decode_ext(int(cache.frame_seq[g]), body)
        on = live_object_tokens(f, e)
        assert np.array_equal(on[:, :13], live_object_tokens(f, e, triggers=False)[:, :13])
        assert (on[:, 15] > 0).mean() > 0.5                               # most objects have a rule
        t_on = min(timeit.repeat(lambda: live_object_tokens(f, e), number=50, repeat=7)) / 50
        t_off = min(timeit.repeat(lambda: live_object_tokens(f, e, triggers=False), number=50, repeat=7)) / 50
        added.append(t_on - t_off)
    print("trigger dims: objects", [d[0] for d in dense], "added ms", [round(a * 1e3, 4) for a in added])
    assert max(added) < 1e-4, added


# ---------------------------------------------------------------------------------------------------
# Checkpoints: legacy configs, upgrade equivalence
# ---------------------------------------------------------------------------------------------------

def _legacy_ck(seed=0, opp_pred=0):
    torch.manual_seed(seed)
    net = SokuActorCritic(D, 12, opp_pred, v12=dict(LEGACY, rev=2))
    cfg = dict(wire_version=w.VERSION, feature_version=12, d=D, delay=0, delay_min=0, input_delay=0,
               intent_loss_weights=[1.0] + [16.0] * 8, v12=dict(LEGACY, rev=2))
    return dict(config=cfg, model_state_dict=net.state_dict())


def test_legacy_v12_config_keeps_24_wide_tokens_and_no_knowledge():
    ck = _legacy_ck()
    v12 = checkpoint_v12(ck)
    assert v12["obj_dim"] == 24 and v12["knowledge"] is None
    net = net_from_checkpoint(ck)
    net.load_state_dict(ck["model_state_dict"])
    assert net.actor.obj_dim == 24 and net.actor.kb_dim == 0 and net.actor.o_in_dim == 30


def _run(net, frames_ext, side=0):
    out, h, tr = [], None, FrameTracker(v12=True)
    with torch.inference_mode():
        for f, e in frames_ext:
            tr.update(f, side)
            s = features(f, side, "cpu", 12, tracker=tr, ext=e)
            h, feat = net.actor_step(net.encode_actor(s), torch.tensor([2000.0]), torch.tensor([0]), h, 1.0)
            d, b, i, hl = net.ar_heads(feat, 1, 2, 3)
            out.append(torch.cat((i.softmax(-1), d.softmax(-1), b.sigmoid(), hl.softmax(-1),
                                  net.critic_value(h, net.encode_critic(s)).reshape(1, -1)), 1))
    return torch.cat(out)


def test_upgrade_v12_knowledge_keeps_outputs_and_zero_inits_new_columns():
    ck = _legacy_ck(5)
    up = upgrade_v12_knowledge(ck, rev3=False)
    assert up["config"]["v12"]["obj_dim"] == 34 and up["config"]["v12"]["knowledge"] == KNOWLEDGE_VERSION
    assert up["config"]["upgraded_v12_inputs_from"] == dict(obj_dim=24, knowledge=None)
    sd0, sd1 = ck["model_state_dict"], up["model_state_dict"]
    for enc in ("actor", "critic"):
        for layer, n_new in (("obj.0.weight", 10), ("tok_ext.0.weight", 10), ("query.0.weight", KN_NUMERIC_DIM),
                             ("q_ext.0.weight", KN_NUMERIC_DIM)):
            a, b = sd0[f"{enc}.{layer}"], sd1[f"{enc}.{layer}"]
            assert b.shape[1] == a.shape[1] + n_new and torch.equal(b[:, :a.shape[1]], a) and not b[:, a.shape[1]:].any()
    assert upgrade_v12_knowledge(up, rev3=False) is up                 # idempotent
    rng = random.Random(4)
    kn = knowledge()
    frames_ext = []
    for t in range(60):
        objs = [w.Object(300.0 + 20 * k, 100.0, 1.0, 0.0, 20.0, 20.0, k % 2, 1, 0, 0) for k in range(t % 9)]
        f = w.Frame(seq=t + 1, weather=0, scene_id=5, match_state=2, objects=tuple(objs), players=(
            w.Fighter(x=400.0, face=1, character=18, action=300, sequence=0, pose=t % 6, sub=1, hp=9000),
            w.Fighter(x=800.0, face=-1, character=15, action=301, pose=t % 5, hp=9000)))
        eo = ([], [])
        for o in objs:
            i = int(np.nonzero(((kn.keys >> 48) == (18, 15)[o.owner]) & (((kn.keys >> 32) & 0xFFFF) >= 800))[0][t])
            r = kn.rows[i]
            eo[o.owner].append(_ext_object(int(kn.keys[i] >> 32 & 0xFFFF), int(r[7]), int(r[0]), o.x, o.y,
                                           int(r[8]) & 0xFFFFFFFF, int(r[9]) & 0xFFFFFFFF, int(r[4])))
        e = w.Ext(t + 1, players=(w.ExtFighter(frame=rng.randrange(40)), w.ExtFighter(frame=rng.randrange(40))),
                  objects=(tuple(eo[0]), tuple(eo[1]))) if t % 3 else None
        frames_ext.append((f, e))
    nets = []
    for c in (ck, up):
        n = net_from_checkpoint(c).eval()
        n.load_state_dict(c["model_state_dict"])
        nets.append(n)
    a, b = _run(nets[0], frames_ext), _run(nets[1], frames_ext)
    assert float((a - b).abs().max()) < 1e-6
    # rev 3 conversion: the only intended change is what the enemy max-pool reads (v8 collision == 0 -> the rev 3
    # live column); with the max-pool block of ext_out zeroed in the source, rev 2 and rev 3 agree (the ordinal
    # trigger kind folded into the one-hot, zero weights for the geometry dims, the tail and the threat attention)
    from soku_ai.model_v12 import upgrade_v12_rev3
    sd = {k: v.clone() for k, v in up["model_state_dict"].items()}
    for enc in ("actor", "critic"):
        wo = sd[f"{enc}.ext_out.0.weight"]
        de = wo.shape[0]
        wo[:, 2 * de:3 * de] = 0.0
        sd[f"{enc}.obj.0.weight"][:, 39].normal_()                     # a live ordinal trigger-kind weight
        sd[f"{enc}.tok_ext.0.weight"][:, 39].normal_()
    src = {**up, "model_state_dict": sd}
    r3 = upgrade_v12_rev3(src)
    assert r3["config"]["v12"]["rev"] == 3 and r3["config"]["v12"]["obj_dim"] == OBJ_DIM_V12
    n2, n3 = net_from_checkpoint(src).eval(), net_from_checkpoint(r3).eval()
    n2.load_state_dict(src["model_state_dict"])
    n3.load_state_dict(r3["model_state_dict"])
    assert n3.actor.rev == 3 and n2.actor.rev == 2
    assert float((_run(n2, frames_ext) - _run(n3, frames_ext)).abs().max()) < 1e-5
    # the new columns are live: a nonzero weight there changes the output
    with torch.no_grad():
        nets[1].actor.query[0].weight[:, -KN_NUMERIC_DIM:].normal_()
    assert float((_run(nets[1], frames_ext) - a).abs().max()) > 1e-4


@needs_data
@pytest.mark.parametrize("name", ["var_v10env_18.pt", "var_lock14_5.pt", "v12b_bc_18_utsuho.pt"])
def test_upgrade_real_v12_checkpoints_on_frames_with_extension_packets(name):
    """Source and upgrade, each in its own process (this tree), on 600 frames of human matches with their
    extension packets (scripts/upgrade_v12_knowledge.py --check-frames; the full proof against the old code
    is in the report of the change)."""
    src = V12_DIR / name
    if not src.is_file():
        pytest.skip(f"{src} missing")
    sys.path.insert(0, str(REPO / "scripts"))
    import upgrade_v12_knowledge as U
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "up.pt"
        torch.save(upgrade_v12_knowledge(torch.load(src, map_location="cpu", weights_only=True), rev3=False), dst)
        rep = U.compare(src, dst, 600, n_matches=3)
    assert rep["frames"] == 600 and rep["ext_frames"] > 500
    for k in ("intent", "direction", "buttons", "hold", "value"):
        assert rep[k] < 1e-5, (k, rep)
