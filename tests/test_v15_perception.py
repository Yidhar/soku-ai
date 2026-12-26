"""Tests of the actual public byte stream. Set V15_AUDIT_DIR for the local evidence suite."""
import json
import os
from dataclasses import replace
from pathlib import Path
import struct

import pytest

from soku_ai import perception_v15 as p, protocol as w
from soku_ai.weather_table import AURORA, CLEAR, CLOUDY, MOUNTAIN_VAPOR, TYPHOON

A = w.Fighter(character=5, x=180., action=300)
B = w.Fighter(character=18, x=230., face=-1)
E = w.ExtFighter()
Z = (0, 0, 0)


def packet(i, a=A, b=B, ma=E, mb=E, *, objects=((), ()), weather=CLEAR, disp=None,
           count=0, rnd=0, v14=None):
    f = w.Frame(i+1, weather, (a, b), displayed_weather=weather if disp is None else disp,
                weather_counter=count, match_state=2, current_round=rnd)
    e = w.Ext(i+1, players=(ma, mb), objects=objects, object_totals=tuple(map(len, objects)), v14=v14)
    return f, e


def sequence(n, **kw):
    return [packet(i, **kw) for i in range(n)]


def test_registry_closed_nested_and_absent():
    x = p.PerceptionV15()
    v = x.step(*packet(0))
    assert set(v) == set(p.FIELD_CLOCKS)
    assert v["opp.hp"] is None and v["tau"] == -1
    assert p.field_clock("me.hits") is p.Clock.RESULT
    assert p.field_clock("opp.objects.action") is p.Clock.TAU
    for name in ("pend", "me.kx", "me.keys", "opp.buttons", "opp.objects.id", "hidden",
                 *("me."+s for s in w.EXT_V14_CTDE_ONLY_FIELDS)):
        with pytest.raises(KeyError):
            v.get(name, 1)
        with pytest.raises(KeyError):
            p.field_clock(name)
    with pytest.raises(TypeError):
        v["t"] = -1
    with pytest.raises(KeyError):
        p.ActorView({**v, "hidden": 7})


def test_critic_only_values_never_materialize():
    a = w.ExtPlayerV14()
    b = replace(a, melee_invul_timer=98, skill_cancel_count=5, river_mist_speed=440.,
                spell_stop_counter=17, skill_cancels_used=(1, 1, 1, 1, 1))
    for side in (0, 1):
        first, second = (list(p.offline(sequence(20, v14=(x, x)), side)) for x in (a, b))
        assert [x.bits() for x in first] == [x.bits() for x in second]


@pytest.mark.parametrize("d", range(10, 15))
@pytest.mark.parametrize("side", (0, 1))
@pytest.mark.parametrize("facing", (1, -1))
def test_opp_turn_and_projectile_spawn_despawn_only_at_tau(d, side, facing):
    def series(alt):
        for i in range(45):
            change = alt and 15 <= i < 18
            b = replace(B, action=401, x=850.) if change else B
            objs = ((w.ExtObject(x=500., vx=4., y=10., action=860, direction=facing),) if change else ())
            yield packet(i, *((b, A) if side else (A, b)),
                         objects=(objs, ()) if side else ((), objs))
    orig = list(p.offline(series(False), side, d))
    alt = list(p.offline(series(True), side, d))
    for i, (u, v) in enumerate(zip(orig, alt)):
        assert u["tau"] == max(-1, i-d)
        assert (u.bits() != v.bits()) == (15+d <= i < 18+d)
    assert alt[15+d]["enemy_object_xy"] == ((500.+4*d*facing, 10.),)      # vx is along the facing


def contact_case(hit, i, side=0):
    if i < 18:
        return packet(i, *((B,A) if side else (A,B)), count=500+i)
    # On a certified normal the current body is *public*. Keep it fixed
    # while changing every hidden branch; exercise real recoil separately.
    k = int(hit)
    own = replace(A, hits=k, damage=k*200, hp=9900+k, spirit=880+k,
                  x=180.+i, cards=(1+k,)*5, pose=i)
    opp = replace(B, action=50 if hit else 150, hp=10000-k*200, limit=k, untech=35*k)
    ext = replace(E, frame_flags=32, hitstop=max(0,27-i), frame=i, card_gauge=300*k, card_count=k,
                  correction=k, card_cost=(k,)*5)
    obj = w.ExtObject(id=15, collision_type=1 if hit else 2, active=1)
    return packet(i, *((opp,own) if side else (own,opp)), ext, ext,
                  objects=((),(obj,)) if side else ((obj,), ()), count=500+k,
                  v14=(w.ExtPlayerV14(red_hp=k), w.ExtPlayerV14(red_hp=k)))


@pytest.mark.parametrize("side", (0, 1))
def test_all_result_channels_closed_then_exact_reveal(side):
    a, b = (list(p.offline((contact_case(hit, i, side) for i in range(45)), side)) for hit in (0, 1))
    assert all(u.bits() == v.bits() for u, v in zip(a[:27], b[:27]))
    assert [v["contact"] for v in a[18:27]] == [True]+[False]*8
    for v in b[18:27]:
        assert v["result_t"] == 17 and v["tau"] <= 17
        assert v["weather_counter"] == 517
        assert v["me.hitstop"] == 27-v["t"] and v["me.card_gauge"] == 0
        assert v["my_action_frame"] == v["t"] and v["me.x"] == 180.+v["t"]
        assert v["frames_in_cancel_win"] == v["t"]-17
    assert a[27].bits() != b[27].bits()
    assert a[27]["revealed"][1] == p.BLOCK and b[27]["revealed"][1] == p.HIT
    assert b[27]["me.red_hp"] == 1
    assert b[18]["can_cancel_now"] and a[18]["can_cancel_now"]


def test_every_collision_class_same_public_contact_and_no_latch_retrigger():
    views = []
    for kind in range(1, 9):
        obj = w.ExtObject(id=906, collision_type=kind, prev_collision_type=0,
                           prev_collision_limit=77, projectile_hits=kind)
        v = list(p.offline([*sequence(16), *(packet(i, objects=((obj,), ())) for i in range(16, 42))]))
        assert [i for i, row in enumerate(v) if row["revealed"]] == [25]
        assert v[16]["contact"] and v[25]["revealed"] == (16, kind if kind in (1, 2) else 0, 0)
        views.append([u.bits() for u in v[:25]])
    assert all(x == views[0] for x in views)


def test_multiple_contacts_no_reset_and_no_secondary_cadence_leak():
    def feed(indices):
        live = p.PerceptionV15()
        for i in range(55):
            k = sum(i >= c for c in indices)
            yield live.step(*packet(i, replace(A, hits=k, damage=k*100),
                                    replace(B, action=71, untech=48) if k else B))
    v = list(feed([18, 20, 24, 25]))
    single = list(feed([18]))
    assert [r.bits() for r in single[:27]] == [r.bits() for r in v[:27]]
    assert [(i, u["revealed"][0]) for i, u in enumerate(v) if u["revealed"]] == [
        (27, 18), (29, 20), (33, 24), (34, 25)]
    assert [v[t]["me.hits"] for t in (26, 27, 29, 33, 34)] == [0, 1, 2, 3, 4]
    for i, row in enumerate(v):
        for t in (18, 20, 24, 25):
            if t <= i < t+9:
                assert row["tau"] < t


def launch(i, tech=False, wx=CLEAR, duration=37):
    elapsed = i-25
    b = B
    if elapsed >= 0:
        b = replace(B, action=(181 if tech else 71) if elapsed >= duration else 71,
                    untech=max(0, duration-elapsed), x=350., y=200., hp=9200)
    return packet(i, replace(A, hits=int(elapsed >= 0)), b, weather=wx)


@pytest.mark.parametrize("lag", range(10, 15))
def test_deadline_from_visible_untech_not_live_value(lag):
    streams = [list(p.offline((launch(i, tech) for i in range(92)), d_react=lag))
               for tech in (False, True)]
    a, b = streams
    assert a[56]["age"] == 2
    assert [v.bits() for v in a[:62+lag]] == [v.bits() for v in b[:62+lag]]
    assert b[62+lag]["opp.action"] == 181 and a[62+lag]["opp.action"] == 71
    stop = a[61]["tau"]
    assert stop < 62 and all(a[i]["tau"] == stop for i in range(62, stop+lag+1))
    assert all(x["tau"] <= y["tau"] for x, y in zip(a, a[1:]))
    assert all(v["tau"] < 25 for v in a[:34])
    # Tamper the unseen countdown at a pursuit tick. Timing must NOT change.
    altered = p.PerceptionV15(d_react=lag)
    for i in range(56):
        altered.step(*launch(i))
    f, e = launch(56)
    x = altered.step(replace(f, players=(f.players[0], replace(f.players[1], untech=0))), e)
    assert x.bits() == a[56].bits()


@pytest.mark.parametrize("weather", (TYPHOON, AURORA))
def test_no_chase_under_typhoon_or_unknown_aurora(weather):
    v = list(p.offline((launch(i, wx=weather) for i in range(59))))
    assert all(x["age"] == 12 for x in v[12:])


def test_aurora_and_masked_hands_no_switch_no_hidden_cost():
    def history(wx):
        for i in range(92):
            actual = wx if 10 <= i < 75 else CLEAR
            hand = (200, 202, 65535, 65535, 65535)
            if wx == MOUNTAIN_VAPOR and i >= 10:
                hand = (202, 200, 65535, 65535, 65535)
            e = replace(E, card_cost=(2, 3, 65535, 65535, 65535), card_count=2)
            yield packet(i, replace(A, cards=hand), replace(B, cards=hand), e, e,
                         weather=actual, disp=AURORA if actual != CLEAR else CLEAR, count=900-i)
    mv, cl = (list(p.offline(history(w))) for w in (MOUNTAIN_VAPOR, CLOUDY))
    for i in range(10, 70):
        assert cl[i]["disp_vis"] == cl[i]["w_vis"] == AURORA
        assert mv[i].bits() == cl[i].bits()
    assert cl[70]["disp_vis"] == cl[70]["w_vis"] == CLOUDY
    assert cl[70]["me.front_cost"] == 1 and cl[70]["me.front_ready"]
    assert mv[70]["me.hand_hidden"] and mv[70]["me.cards"] is None
    assert mv[79]["opp.cards"] is None and mv[87]["opp.cards"][0] == 202
    assert all(row["opp_switch_age"] is None for row in mv)


def test_switch_age_and_mountain_vapor_at_both_ends():
    seq = []
    for i in range(64):
        cards = ((201, 202) if i < 18 or i >= 40 else (202, 201))+(65535,)*3
        seq.append(packet(i, b=replace(B, cards=cards), weather=MOUNTAIN_VAPOR if 36 <= i < 42 else CLEAR))
    v = list(p.offline(seq))
    assert v[29]["opp_switch_age"] is None and v[30]["opp_switch_age"] == 12
    assert v[36]["opp.cards"] is None and v[36]["me.cards"] is None
    assert all(x["opp.card_cost"] is None for x in v[36:54])
    assert v[54]["opp.cards"][:2] == (201, 202) and v[54]["opp_switch_age"] is None


@pytest.mark.parametrize("wx,cap", [(5, 500), (8, 750), (13, 750), (0, 999)])
def test_fast_weather(wx, cap):
    seq = [packet(i, count=792+i, disp=13) for i in range(10)]
    seq.extend([packet(10, count=cap, weather=wx), packet(11, count=10, weather=wx)])
    v = list(p.offline(seq))
    assert not v[7]["near_weather_start"] and v[8]["near_weather_start"]
    assert v[8]["weather_counter_vel"] == 8 and v[8]["progress"] == 800/999
    assert v[8]["forecast_effects"][0] == 1 and v[9]["is_forecasting"]
    assert v[10]["remaining"] == 1 and v[11]["near_weather_end"]


def test_sanae_cds_and_delayed_objects():
    def frame(i):
        e = replace(E, tail_len=32, tail=bytes(12)+struct.pack("<ii", 301-i, 198+i)+bytes(140))
        obj = (w.ExtObject(active=1, action=817, frame=i),)
        return packet(i, replace(A, character=15), replace(B, character=15),
                      e, e, objects=(obj, obj))
    a = list(p.offline(frame(i) for i in range(35)))
    assert a[20]["me.sanae_cd"] == (281, 218)
    assert a[20]["opp.sanae_cd"] == (293, 206)
    assert a[20]["me.tail4"][1:3] == (281/510, 218/390)
    assert a[20]["opp.tail4"][1:3] == (293/510, 206/390)
    idx = p.OBJECT_FIELDS.index("frame")
    assert a[20]["me.objects"][0][idx] == 20 and a[20]["opp.objects"][0][idx] == 8


def test_only_sent_prefix_button_duration_and_blue_sky():
    obs = p.PerceptionV15()
    for i, xy in enumerate(((0, 1), (-1, 1), (-1, 1))):
        v = obs.step(*packet(i, replace(A, action=510), ma=replace(E, frame_flags=32, frame=i),
                             weather=3 if i else CLEAR), sent=((*xy, 16), Z))
        assert v["can_cancel_now"] == bool(i)
    assert v["prefix"] == (2, 1) and v["prefix_frames"] == 3
    assert v["btn_held_frames"] == (0, 0, 0, 0, 3, 0)
    assert v["frames_in_cancel_win"] == 2 and v["my_action_frame"] == 2


def test_roll_back_64_including_pending_aurora_rng_prefix_and_jitter():
    obs = p.PerceptionV15(seed=923)
    frames = []
    for i in range(110):
        f, e = launch(i, wx=CLOUDY, duration=66)
        f = replace(f, displayed_weather=AURORA, current_round=int(i > 85))
        frames.append((f, e, ((0, 1, 8), Z)))
    ref = [obs.step(f, e, sent=k).bits() for f, e, k in frames]
    assert ref == [v.bits() for v in p.offline(frames, seed=923)]
    last = obs.snapshot()
    with pytest.raises(ValueError):
        obs.rewind(65)
    obs.rewind(64)
    assert ref[-64:] == [obs.step(f, e, sent=k).bits() for f, e, k in frames[-64:]]
    assert obs.snapshot() == last
    with pytest.raises(ValueError):
        obs.step(*packet(111))
    with pytest.raises(ValueError):
        p.PerceptionV15(side=1).restore(last)


def test_snapshot_restore_with_contacts_still_queued():
    obs = p.PerceptionV15()
    for i in range(23):
        obs.step(*contact_case(True, i))
    before = obs.snapshot()
    assert before.pending == (18,)
    ref = [obs.step(*contact_case(True, i)).bits() for i in range(23, 39)]
    obs.restore(before)
    assert ref == [obs.step(*contact_case(True, i)).bits() for i in range(23, 39)]


def test_one_bad_field_at_a_time_is_detected_even_for_extended_hud():
    """Negative control at the result barrier, including v14 fields absent in old shards."""
    from scripts.v15_leak_scan import require_equal
    refs = []
    for hit in (False, True):
        actor = p.PerceptionV15()
        for t in range(19):
            f, e = contact_case(hit, t)
            if t == 18:
                value = int(hit)
                hud = w.ExtPlayerV14(**{k: bytes([value])*16 if k == "skill_levels_raw" else value
                                        for k in w.EXT_V14_ACTOR_FAIR_FIELDS})
                e = replace(e, v14=(replace(hud, **{k:0 for k in p.BODY_HUD}), hud))
                f = replace(f, players=(f.players[0],replace(f.players[1],flight=1)))
            actor.step(f, e)
        s = actor.snapshot()
        refs.append((actor.view(), p._view(replace(s, result_t=18, tau=18))))
    require_equal(refs[0][0], refs[1][0])
    for who in ("me.", "opp."):
        for k in w.EXT_V14_ACTOR_FAIR_FIELDS:
            name = who+k
            if who == "me." and k in p.BODY_HUD:
                assert p.field_clock(name) == p.Clock.NOW
                continue
            poisoned = [p.ActorView({**v, name: bad[name]}) for v, bad in refs]
            with pytest.raises(AssertionError):
                require_equal(*poisoned)


def test_contact_not_result_native_collision_negative_control():
    from scripts.v15_leak_scan import require_equal
    observers = []
    for hit in (True, False):
        a = p.PerceptionV15()
        for t in range(19):
            a.step(*contact_case(hit, t))
        observers.append(a)
    require_equal(*(a.view() for a in observers))
    # This is the unsafe "contact := collision_type" implementation.
    with pytest.raises(AssertionError):
        require_equal(*(p.ActorView({**a.view(), "contact": a.snapshot().at(18).ext.objects[0][0].collision_type})
                        for a in observers))


def test_per_contact_release_follows_result_clock_not_kind_or_object_count():
    obs = p.PerceptionV15()
    releases = []
    for t in range(80):
        # Overlapping contacts while tau has already caught up.
        f, e = launch(t, duration=64)
        if t >= 50:
            h = min(6, t-48)
            f = replace(f, players=(replace(f.players[0], hits=h), f.players[1]))
        v = obs.step(f, e)
        if v["revealed"]:
            releases.append((t, v["revealed"][0]))
        assert not any(v["tau"] >= c for c in obs.snapshot().pending)
        if 50 <= t < 59:
            assert v["tau"] <= 49
    assert releases == [(34, 25)]+[(i+9, i) for i in range(50, 55)]


def test_no_unpublished_future_object_effect_on_tail4():
    a, b = p.PerceptionV15(), p.PerceptionV15()
    for t in range(30):
        x = []
        for j, obs in enumerate((a, b)):
            f, e = contact_case(j, t)
            f = replace(f, players=(replace(f.players[0], character=0), B))
            mine = w.ExtObject(action=817, image=196, active=1)
            objects = (mine,) if t >= 18 and j else ()
            e = replace(e, players=(replace(e.players[0], tail_len=48), E),
                        objects=(e.objects[0]+objects, ()))
            x.append(obs.step(f, e))
        if t < 27:
            assert x[0].bits() == x[1].bits()
        else:
            assert x[1]["me.tail4"][2] == 1 and x[0]["me.tail4"][2] == 0


def test_poisoned_future_untech_and_hidden_outcome_cannot_move_tau():
    # Pure field perturbation with the public contact edge fixed. Past releases
    # are preserved even when the opponent packet itself isn't visible yet.
    a, b = p.PerceptionV15(), p.PerceptionV15()
    for i in range(36):
        u = p.sense(*launch(i), a.snapshot().at(i-1))
        a.advance(u)
        if i > 25:
            u = replace(u, frame=replace(u.frame, players=(u.frame.players[0], B)))
        b.advance(u)
        assert a.view().bits() == b.view().bits()
    assert a.view()["revealed"] == () and a.view()["tau"] == 25


def test_signed_zero_not_hidden_by_comparator():
    u = p.PerceptionV15().step(*packet(0))
    v = p.ActorView({**u, "me.y": -0.})
    assert v["me.y"] == u["me.y"] and u.bits() != v.bits()



@pytest.mark.parametrize("side", (0,1))
@pytest.mark.parametrize("code,me_action", [(1,71),(2,151),(6,200),(7,5)])
def test_incoming_contact_immediate_even_when_repeated(side, code, me_action):
    o = p.PerceptionV15(side)
    for t in range(25):
        me = replace(A, action=me_action, hp=9100-t, x=50.+t, spirit=900-t, hits=0)
        foe = replace(B, action=400)
        mine = replace(E, frame=t, hitstop=t%3, card_gauge=90+t)
        shot = w.ExtObject(id=t+40, collision_type=code)
        my_obj = w.ExtObject(action=899, x=12.+t)
        others = (shot,) if t >= 18 else ()
        f,e = packet(t,*((foe,me,E,mine) if side else (me,foe,mine,E)),
                     objects=(others,(my_obj,)) if side else ((my_obj,),others),count=t)
        v = o.step(f,e)
        assert v["result_t"] == o.snapshot().body_t == t
        assert v["me.hp"] == me.hp and v["weather_counter"] == t
        assert v["me.card_gauge"] == mine.card_gauge and v["me.frame"] == t
        assert v["me.objects"][0][0] == my_obj.x
        if t >= 18:
            assert v["contact"] and not v["can_cancel_now"]
        sample = o.snapshot().at(t)
        for k, fresh in p._body(sample,sample,side,o.snapshot().wx,False).items():
            assert v["me."+k] == fresh


@pytest.mark.parametrize("side", (0,1))
def test_trade_records_both_keeps_result_barrier_and_incoming_edge(side):
    obs = p.PerceptionV15(side)
    for i in range(28):
        trade = i >= 18
        a = replace(A, action=51 if trade else 300, hits=int(trade), damage=123*int(trade), x=40.+i)
        b = replace(B, action=52 if trade else 300, hits=int(trade), damage=140*int(trade), x=80.+i)
        more = (w.ExtObject(id=i,collision_type=6),) if i in (19,20) else ()
        v = obs.step(*packet(i,a,b,objects=(more,()) if side else ((),more)))
        if 18 <= i <= 20:
            assert v["contact"]
        if 18 <= i <= 26:
            assert v["result_t"] == 17 and v["me.hits"] == 0
            assert v["me.x"] == (a,b)[side].x
    assert v["revealed"] == (18,p.HIT,p.HIT)
    assert v["result_t"] == 27 and v["me.hits"] == 1


@pytest.mark.parametrize("ch,act,projectile,held", [
    (5, 300, False, False), (18, 400, True, False), (5, 600, False, True),
    (5, 603, True, True), (5, 606, True, True), (18, 608, False, True),
    (18, 610, False, True), (18, 614, True, True), (5, 525, False, True),
    (3, 301, False, False), (3, 560, False, True), (3, 560, True, False),
    (0, 600, False, True), (0, 600, True, False), (5, 200, True, False)])
def test_exception_is_decided_before_hit(ch, act, projectile, held):
    obs = p.PerceptionV15()
    for t in range(28):
        after = t >= 18
        fire = (w.ExtObject(id=14,collision_type=1),) if after and projectile else ()
        a = replace(A,character=ch,action=0 if after and held else act,x=float(t),hits=int(after))
        e = replace(E,frame=t,hitstop=t,frame_flags=32, attack=((t,1,2,3),))
        b = replace(B,action=71 if after else 0)
        v = obs.step(*packet(t,a,b,e,objects=(fire,())))
        expect = 17 if held and 18 <= t < 27 else t
        assert obs.snapshot().body_t == expect
        assert v["me.x"] == v["me.hitstop"] == v["my_action_frame"] == expect
        assert v["me.attack"][0][0] == expect
        assert v["me.hits"] == int(t >= 27)


def test_ordinary_movement_while_detached_projectile_hits():
    obs = p.PerceptionV15()
    for t in range(35):
        me = replace(A, action=214, x=400.+t, flight=t, spirit=900-t)
        shot = w.ExtObject(id=1, action=800, x=300.+t, collision_type=int(t>=18))
        pose = w.ExtPlayerV14(flight_speed=4.+t, flight_angle=11.+t)
        v = obs.step(*packet(t,me,objects=((shot,),()),v14=(pose,pose)))
        assert v["me.flight_speed"] == pose.flight_speed and v["me.flight_angle"] == pose.flight_angle
        assert v["me.x"] == me.x and v["me.flight"] == t
        if 18 <= t < 27:
            assert v["me.spirit"] == 883 and v["me.objects"][0][0] == 317.


def test_phantom_bind_is_result_but_not_the_rest_of_the_body():
    assert p.field_clock("me.tail4.2", character=5) == p.Clock.RESULT
    obs = p.PerceptionV15()
    for i in range(28):
        data = bytearray(160)
        data[0x41] = int(i>=19)
        struct.pack_into("<h",data,0x44,180 if i>=19 else 0)
        me = replace(A,action=560,hits=int(i>=18),x=40.+i)
        v = obs.step(*packet(i,me,ma=replace(E,tail_len=76,tail=bytes(data))))
        assert v["me.tail4"][0] == int(i>=19)
        assert v["me.tail4"][2] == (0.6 if i>=27 else 0.)
        assert v["me.x"] == me.x


@pytest.mark.parametrize("lag", range(10,15))
def test_reveal_catchup_exact_bound_before_reading_untech(lag):
    obs = p.PerceptionV15(d_react=lag)
    for i in range(60):
        old = obs.snapshot()
        v = obs.step(*launch(i))
        assert 0 <= v["tau"]-old.tau <= 3
        if i < 34:
            assert v["tau"] == max(-1,i-lag)
        elif old.tau < 25:
            assert v["tau"] == min(old.tau+3,25)
        for seen in range(old.tau+1, v["tau"]+1):
            if seen < 25:
                assert i-seen >= 10
    assert v["age"] == 2


def test_guard_does_not_grant_early_catchup():
    seq = [packet(i,b=replace(B,action=150 if i>=20 else 0,untech=80)) for i in range(44)]
    for i,v in enumerate(p.offline(seq,d_react=14)):
        assert v["tau"] == max(-1,i-14)


def test_no_raw_lookahead_inside_catchup_and_new_pending_barrier():
    x,y = p.PerceptionV15(d_react=14), p.PerceptionV15(d_react=14)
    for i in range(35):
        a = p.sense(*launch(i),x.snapshot().at(i-1))
        b = a
        if i >= 23:
            b = replace(b,frame=replace(a.frame,players=(a.frame.players[0],B)))
        x.advance(a)
        y.advance(b)
        assert x.view().bits() == y.view().bits()
    assert x.view()["tau"] == 22 and x.view()["revealed"] == (25,1,0)
    for i in range(35,44):
        f,e = launch(i)
        x.step(f,replace(e,objects=((),(w.ExtObject(id=9,collision_type=6),))))
        assert x.view()["tau"] < 35


def test_complete_negative_control_table():
    from scripts.v15_leak_scan import result_controls
    raw = [p.sense(*packet(i)) for i in range(85)]
    data = result_controls(raw)
    assert not data["missed"]
    assert set(p._RESULT) <= data["kills"].keys()
    assert {k for k in p.OBJECT_CLOCKS if k.startswith("me.")} <= data["kills"].keys()
    assert "me.tail4.2" in data["kills"]


@pytest.fixture(scope="module")
def evidence():
    if not os.environ.get("V15_AUDIT_DIR"):
        pytest.skip("private local replay and native evidence suite: set V15_AUDIT_DIR")
    return Path(os.environ["V15_AUDIT_DIR"])


def test_native_pair_receipts(evidence):
    from scripts.v15_leak_scan import assess_native
    res = assess_native(evidence / "native")
    assert {f"{c}-{kind}" for c in (5, 18) for kind in ("melee", "chain", "shot", "skill")} | {
        "18-tech"} == set(res)
    assert all(r["passed"] for r in res.values()), res
    for kind, row in res.items():
        if kind != "18-tech":
            assert row["first_diff"] == row["contact"]+9
        else:
            assert row["first_diff"] == row["tech"]+12


def test_native_second_hit_only(evidence):
    from scripts.v15_leak_scan import assess_native, load_trace
    folder = evidence/"native-second"
    res = assess_native(folder)
    assert set(res) == {"5-second", "18-second"}
    for key, row in res.items():
        a, b = (list(load_trace(folder/f"{key}-{i}.wire.gz")) for i in (0, 1))
        assert sum(x[3] != y[3] for x, y in zip(a, b, strict=True)) == 1
        assert a[row["start"]+6][0].players[1].action in range(150, 167)
        assert a[row["start"]+row["contact"]][0].players[0].action == 320
        assert row["passed"], row


@pytest.mark.parametrize("lag", range(10, 15))
def test_real_contact_and_tech_all_delays(evidence, lag):
    from scripts.v15_leak_scan import first_difference, load_trace
    for name in ("native", "native-second"):
        folder = evidence/name
        idx = json.loads((folder/"index.json").read_text(encoding="utf-8"))
        for k, pair in idx["runs"].items():
            views = [list(p.offline(((f, e, (a, b)) for f, e, a, b in load_trace(folder/r["file"])),
                                    d_react=lag)) for r in pair]
            diff, _ = first_difference(*views)
            start = pair[0]["start"]
            if k.endswith("tech"):
                # No tech in one branch, backward air-tech in the other.
                tech = next(i for i, row in enumerate(load_trace(folder/pair[1]["file"]))
                            if row[0].players[1].action == 181)
                assert diff == tech+lag and views[1][diff]["tau"] == tech
            else:
                assert diff == start+pair[0]["onset"]+9, k


def test_native_contact_type_alone_breaks_invariance(evidence):
    from scripts.v15_leak_scan import load_trace, require_equal
    for ch in (5, 18):
        folder = evidence/"native"
        originals, bad = [], []
        for n in (0, 1):
            obs = p.PerceptionV15()
            for f, e, i, j in load_trace(folder/f"{ch}-shot-{n}.wire.gz"):
                v = obs.step(f, e, sent=(i, j))
                if v["contact"]:
                    originals.append(v)
                    ct = next(o.collision_type for o in e.objects[0] if o.collision_type)
                    bad.append(p.ActorView({**v, "contact": ct}))
                    break
        require_equal(*originals)
        assert [v["contact"] for v in bad] == [1, 2]
        with pytest.raises(AssertionError):
            require_equal(*bad)


def test_recording_mutations_and_exact_bytes(evidence):
    import hashlib
    r = json.loads((evidence/"c/replay.json").read_text(encoding="utf-8"))
    assert r["module_sha256"] == hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest()
    assert len({v["rep_sha256"] for v in r["evidence"]}) >= 200
    assert all(v["match"] != v["donor"] and v["stats"]["side_0"] == v["stats"]["side_1"]
               and min(b-a for a, b in zip(v["starts"], v["starts"][1:])) >= 128 for v in r["evidence"])
    stats = r["totals"]
    assert min(stats["side_0"], stats["side_1"]) >= 100_000
    assert min(stats[name] for name in ("sealed_changed", "multiple_pending", "pursuit_steps",
                                        "stopped_ahead", "restored", "offline")) > 0
    assert r["mismatches"] == 0
    assert not r["unobserved_mutations"]
    controls = r["result_controls"]
    assert not controls["missed"]
    assert set(controls["kills"]) == set(controls["targets"])
    assert set(p._RESULT) <= set(controls["kills"])
    assert {k for k in p.OBJECT_CLOCKS if k.startswith("me.")} <= set(controls["kills"])
    assert "me.tail4.2" in controls["kills"]
    killed = {k for v in r["evidence"] for k in v["mutant_kills"]}
    assert len(killed) >= 39 and {"me.card_gauge", "me.hits", "opp.untech", "opp.objects", "revealed"} <= killed


def test_leak_scan_immediate_fields(evidence):
    import hashlib
    r = json.loads((evidence/"c/leaks.json").read_text(encoding="utf-8"))
    assert r["module_sha256"] == hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest()
    now = {name for name, c in p.FIELD_CLOCKS.items() if c == p.Clock.NOW}
    assert now == set(r["registered_now"])
    assert not r["sensor_misses"] and {"me."+k for k in p.BODY_FIELDS} <= now
    assert set(r["groups"]) == {"melee", "shot", "skill", "followup"}
    for group in r["groups"].values():
        assert min(group["hits"], group["blocks"]) > 0
        for name in now:
            assert len(group["fields"][name]["by_offset_pp"]["level"]) == 9
        for name, data in group["fields"].items():
            if name in now or any(name.startswith(k+".") for k in now):
                assert data["max_pp"] <= 3.0, name
    assert r["groups"]["melee"]["fields"]["raw.opp.gauge"]["max_pp"] > 3.


def test_body_population_receipt(evidence):
    import hashlib
    receipt = json.loads((evidence/"c/body.json").read_text(encoding="utf-8"))
    assert receipt["module_sha256"] == hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest()
    assert len({x["sha256"] for x in receipt["evidence"]}) == 300
    total = receipt["totals"]
    for key in ("pre_hit_under10","outside_exceptions","incoming.frozen",
                "out.stun.miss","out.block.miss","out.combo.miss","out.hp.miss"):
        assert not total.get(key,0), key
    assert sum(receipt["by_exception"].values()) == total["all.stale"]
    assert total["pre_hit_published"] > 0
    assert all(total["incoming."+k] for k in ("hit","block","graze"))
    for c in (5,18):
        assert total[f"c{c}.n"] and sum(n for k,n in receipt["by_exception"].items()
                                      if k.startswith(str(c)+":")) == total[f"c{c}.stale"]


def test_every_native_move_pair_and_conservative_unknowns(evidence):
    from scripts.v15_leak_scan import assess_moves
    from soku_ai.tables_v14 import card_row, act_row
    report = assess_moves(evidence/"b")
    # The wire receipt is a tuple; JSON represents it as an array.
    stored = json.loads((evidence/"c/pairs-final.json").read_text(encoding="utf-8"))
    assert report["module_sha256"] == stored["module_sha256"]
    assert report["cases"] == stored["cases"]
    assert report["results"].keys() == stored["results"].keys()
    for k, row in report["results"].items():
        assert json.loads(json.dumps(row)) == stored["results"][k], k
    for char in (5,18):
        cases = {k:v for k,v in report["cases"].items() if v["char"] == char}
        done = set()
        safe, different = set(), set()
        for k, case in cases.items():
            r = report["results"][k]
            if r["reason"] == "not_recorded":
                continue
            done.add(case["name"])
            if r["reason"] != "paired":
                continue
            assert r["passed"] and r["first_difference"] == 9, k
            if r["body_differences"]:
                different.add(r["tested"])
            elif r["tested"] == r["pre_action"]:
                safe.add(r["tested"])
        assert done == {v["name"] for v in cases.values()}
        assert len({n for n in done if any(n.startswith(f"{char}-{m}-")
                                            for m in ("236","214","22","623"))}) == 24
        assert all(f"{char}-SC{c}" in done for c in range(200,250) if card_row(char,c))
        assert all(f"{char}-{air}{d}{btn}" in done for d in range(1,10)
                   for btn in ("B","C") for air in ("","j"))
        assert p.BODY_PROVED[char] == safe-different
        for i in range(300,690):
            if act_row(char,i) and (i not in safe or i in different):
                assert p.body_exception(char,i,False) and p.body_exception(char,i,True)
        assert p.body_exception(char,689,False)


def test_pinning_contacting_bullet_leaks_before_reveal(evidence):
    from scripts.v15_leak_scan import load_trace

    def pin(rows, t):
        def objects(i):
            f,e,*_ = rows[i]
            return list(p._objects(p.SensorFrame(f,e,(),False,()),0))
        # Use only a process-local address to follow each object in its own
        # game; never compare addresses across the two native executions.
        old = objects(t-1)
        frozen = {}
        for i in range(t,t+9):
            live = objects(i)
            for obj in live:
                if obj.collision_type and obj.id not in frozen:
                    frozen[obj.id] = next((q for q in old if q.id == obj.id),None)
            repaired = [frozen.get(q.id,q) for q in live]
            for index,obj in enumerate(old):
                if obj.id in frozen and all(q.id != obj.id for q in live):
                    repaired.insert(index, frozen[obj.id])
            yield [tuple(getattr(q,k) for k in p.OBJECT_FIELDS) for q in repaired if q is not None]
            old = live

    for c, onset, at in ((5,31,7),(18,17,2)):
        a,b = (list(load_trace(evidence/"native"/f"{c}-shot-{i}.wire.gz")) for i in (0,1))
        assert next(i for i,(x,y) in enumerate(zip(pin(a,40+onset),pin(b,40+onset))) if x!=y) == at



