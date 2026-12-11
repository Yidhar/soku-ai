"""soku_ai.features_v13: batched (numpy) and one-item (plain Python) versions agree on real matches with their
real extension packets (v1 corpus and the EXT_OBJ_V2 corpus with collision state), plus unit checks."""
import os
from pathlib import Path

import numpy as np
import pytest

from soku_ai import protocol as w
from soku_ai.features_v13 import flags as FL
from soku_ai.features_v13 import geometry as G
from soku_ai.features_v13 import threat as T
from soku_ai.features_v13 import triggers as TR
from soku_ai.features_v13 import weather as WE

DATA = Path(os.environ.get("SOKU_AI_ROOT", r"D:/thsoku/soku-ai")) / "data"
TOL = 1e-9


def _eo(**kw):
    base = dict(id=1, x=0.0, y=0.0, vx=0.0, vy=0.0, frame=0, image=0, frame_flags=0, attack_flags=0, action=800,
                hp=0, hitstop=0, direction=1, n_attack=0, n_hurt=0, hurt_rot=0, attack_rot=0, active=1, hurt=(),
                attack=(), attack_rot_box=())
    base.update(kw)
    return w.ExtObject(**base)


def test_rotated_box_union_spans_the_parallelogram():
    # a real 45 degree bullet (Patchouli 801): stored Box 10 px high, its corners span 64 px vertically
    eo = _eo(n_attack=1, attack=((351, -432, 412, -442),), attack_rot=1, attack_rot_box=((34, -37, 29, 27),))
    l, t, r, b = G.object_geo_raw(eo)[:4]
    assert (l, t, r, b) == (351, -469, 414, -405)
    # two boxes, one rotated: union of both
    eo2 = _eo(n_attack=2, attack=((0, -10, 10, 0), (100, -20, 120, -10)), attack_rot=2,
              attack_rot_box=((0, -40, 50, 0),))
    assert G.object_geo_raw(eo2)[:5] == (0, -60, 150, 0, 1)
    assert G.object_geo_raw(_eo(n_attack=0))[:5] == (0, 0, 0, 0, 0)


def test_live_rule_and_contact_inputs():
    raw = lambda coll, lim, na=1, act=1: (0, 0, 10, 10, 0, 1, act, na, coll, lim)   # noqa: E731
    rows = [raw(-1, -1), raw(0, 0), raw(2, 0), raw(2, 1), raw(6, 3), raw(0, 1, na=0), raw(0, 1, act=0), raw(1, 0)]
    own = [False] * 8
    got = T.live_threat(rows, own)
    assert got.tolist() == [True, True, False, True, True, False, False, False]
    assert got.tolist() == [T.live_threat_one(r, o) for r, o in zip(rows, own)]
    assert not T.live_threat([raw(0, 1)], [True])[0]
    ci = T.contact_inputs(rows)
    assert np.array_equal(ci, np.array([T.contact_inputs_one(r) for r in rows]))
    assert ci[0].sum() == 0 and ci[4][T.CONTACT_COLS.index("ct_grazed")] == 1 and ci[4][1] == 3


def test_weather_features_both_versions_and_mechanics():
    cases = [(21, 21, 0), (21, 7, 300), (13, 13, 600), (16, 19, 900), (2, 2, 999), (21, 19, 50), (21, 0, 999)]
    b = WE.weather_features(*zip(*cases))
    assert np.array_equal(b, np.array([WE.weather_features_one(*c) for c in cases]))
    col = WE.WEATHER_COLS.index
    assert b[2, col("no_block")] == 1 and b[2, col("no_hitstun")] == 1 and b[2, col("remaining")] == pytest.approx(600 / 999)
    assert b[3, col("counter_hit_all")] == 1 and b[3, col("displayed_differs")] == 1      # Aurora copying Dust Storm
    assert b[1, col("forecast")] == 1 and b[1, col("progress")] == pytest.approx(300 / 999) and b[1, col("active")] == 0
    assert not b[1, len(WE.STATE_COLS):].any()                                              # forecast: no effect yet
    assert WE.front_card_cost([1, 3, 5], 2).tolist() == [1, 2, 4] and WE.front_card_cost([3], 0).tolist() == [3]


def test_flags_and_trigger_kind_both_versions():
    rng = np.random.default_rng(0)
    f = rng.integers(0, 2 ** 32, 500)
    f[:4] = (0b10, 0b100, 0b110, 1 << 22)
    a = FL.attack_flag_features(f)
    assert np.array_equal(a, np.array([FL.attack_flag_features_one(x) for x in f]))
    c = FL.FLAG_COLS.index
    assert a[0, c("overhead")] == 1 and a[1, c("low_only")] == 1 and a[2, c("overhead")] == a[2, c("low_only")] == 0
    assert a[3, c("grazable")] == 1
    kinds = np.round(rng.integers(0, 6, 200) * 0.2, 1)
    m = rng.random(200) < 0.8
    oh = TR.trigger_kind_onehot(kinds, m)
    assert np.array_equal(oh, np.array([TR.trigger_kind_onehot_one(k, mm) for k, mm in zip(kinds, m)], np.float32))
    assert TR.KIND_NAMES == ("none", "nothing", "timer", "owner", "opponent", "collision")
    assert np.array_equal(oh.sum(1), m.astype(np.float32))


def _matches(corpus, n):
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache_v12 import ext_bodies
    stems = sorted(p.stem for p in corpus.glob("*.npz"))[:n]
    for st in stems:
        shard = DATA / "shards_v3" / f"{st}.npz"
        if not shard.is_file():
            continue
        frames = load(str(shard))[0]
        bodies = ext_bodies(corpus / f"{st}.npz")
        if len(bodies) != len(frames):
            continue
        exts = []
        for f, b in zip(frames, bodies):
            try:
                exts.append(w.decode_ext(f.seq, b))
            except ValueError:
                exts.append(None)
        yield st, frames, exts


@pytest.mark.parametrize("corpus_name,n,want_v2", [("ext_corpus_v1", 2, False), ("ext_corpus_v2", 2, True)])
def test_batched_equals_one_item_on_real_matches(corpus_name, n, want_v2):
    from soku_ai.model import is_sentinel_object
    from soku_ai.model_v12 import match_ext_objects
    corpus = DATA / corpus_name
    if not corpus.is_dir() or not any(corpus.glob("*.npz")):
        pytest.skip(f"{corpus} missing")
    seen = dict(frames=0, objs=0, live=0, boxed=0, rot=0, contact_known=0, near=0, fighter_pairs=0)
    for _st, frames, exts in _matches(corpus, n):
        raws, objs, mes, egos, owns, rows, grz, flg = [], [], [], [], [], [], [], []
        one_geo, one_live, one_radar_in = [], [], []
        f_me, f_op, one_fb, wx, one_w = [], [], [], [], []
        N = 0
        for t, (f, e) in enumerate(zip(frames[::5], exts[::5])):
            if e is None:
                continue
            v2 = G.ext_v2(e)
            assert v2 == want_v2
            live_objs = [o for o in f.objects if not is_sentinel_object(o)]
            matched = match_ext_objects(live_objs, e)
            for side in (0, 1):
                me = f.players[side]
                ego = 1.0 if me.face >= 0 else -1.0
                mev = (me.x, me.y, me.vx, me.vy)
                radar_in = []
                for o, eo in zip(live_objs, matched):
                    raw = G.object_geo_raw(eo, v2) if eo is not None else G.NO_GEO_RAW
                    ov = (o.x, o.y, o.vx, o.vy)
                    own = o.owner == side
                    g1 = G.object_geometry_one(raw, ov, mev, ego)
                    lv = T.live_threat_one(raw, own)
                    raws.append(raw); objs.append(ov); mes.append(mev); egos.append(ego); owns.append(own)
                    rows.append(N); grz.append(bool(o.graze)); flg.append(eo.attack_flags if eo is not None else 0)
                    one_geo.append(g1); one_live.append(lv)
                    radar_in.append((lv, bool(o.graze), g1[1], g1[2], g1[5], g1[9]))
                one_radar_in.append(radar_in)
                f_me.append(e.players[side]); f_op.append(e.players[1 - side])
                one_fb.append(G.fighter_box_features_one(e.players[side], e.players[1 - side]))
                wx.append((f.weather, f.displayed_weather, f.weather_counter))
                one_w.append(WE.weather_features_one(f.weather, f.displayed_weather, f.weather_counter))
                N += 1
        geo = G.object_geometry(raws, objs, mes, egos)
        assert np.abs(geo - np.array(one_geo)).max() < TOL
        live = T.live_threat(raws, owns)
        assert live.tolist() == one_live
        assert np.array_equal(T.contact_inputs(raws), np.array([T.contact_inputs_one(r) for r in raws]))
        radar = T.threat_radar(live, grz, geo[:, 1], geo[:, 2], geo[:, 5], geo[:, 9], rows, N)
        assert np.abs(radar - np.array([T.threat_radar_one(x) for x in one_radar_in])).max() < TOL
        fb = G.fighter_box_features(G.fighter_box_arrays(f_me), G.fighter_box_arrays(f_op))
        assert np.abs(fb - np.array(one_fb)).max() < TOL
        wb = WE.weather_features(*zip(*wx))
        assert np.array_equal(wb, np.array(one_w))
        assert np.array_equal(FL.attack_flag_features(flg), np.array([FL.attack_flag_features_one(x) for x in flg]))
        r = np.array(raws)
        seen["frames"] += N
        seen["objs"] += len(raws)
        seen["live"] += int(live.sum())
        seen["boxed"] += int((geo[:, 0] > 0).sum())
        seen["rot"] += int((r[:, 4] > 0).sum())
        seen["contact_known"] += int((r[:, 8] >= 0).sum())
        seen["near"] += int((radar[:, 0::4] < T.EDGE_EMPTY).sum())
        seen["fighter_pairs"] += int((fb[:, 2] < G.FAR).sum())
    assert seen["frames"] > 500 and seen["live"] > 0 and seen["rot"] > 0 and seen["near"] > 0, seen
    assert seen["fighter_pairs"] > 0, seen
    assert (seen["contact_known"] > 0) == want_v2, seen
