"""V15 public tables. V15_TABLE_AUDIT is optional for native receipts only."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pytest
from soku_ai import tables_v15 as t
from soku_ai.v15_action import AIR_VARIANTS
from soku_ai.skill_table import SKILL_SLOT_MOTION


def test_integrity_and_fail_closed():
    path=Path(t.__file__).with_suffix(".npz")
    assert t.tables_sha256()==hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="SHA256"):
        t._load(path,"0"*64)


@pytest.mark.parametrize("name",sorted(t.TABLES))
def test_absent_and_unknown_have_no_numeric_default(name):
    table=t.TABLES[name]
    absent=table.lookup(*([-4096]*len(table.keys)))
    assert len(table)>0 and not absent.known_mask.any()
    assert np.isnan(absent.values).all() and not absent.source_codes.any()
    for k in table.columns:
        assert absent[k] is None and absent.field(k)==(None,False,None)
    v,known,src=table._arrays
    assert np.array_equal(known,src>0) and set(np.unique(src))<={0,1,2,3}
    assert np.isnan(v[~known]).all() and np.isfinite(v[known]).all()
    assert not any(a.flags.writeable for a in (v,known,src))
    if len(table):
        row=table[next(iter(table))]
        with pytest.raises(ValueError):
            row.values[0]=0.


def test_public_domains():
    assert list(t.SKILL_TABLE_V15.columns)==list(t.PHYSICAL) and len(t.PHYSICAL)==14
    assert len(t.SLOT_VALID)==20 and sum(map(sum,t.SLOT_VALID))==81
    assert t.SLOT_VALID[4]==(True,)*5
    assert all(t.SLOT_VALID[ch][4]==(ch==4) for ch in range(20))
    assert t.TABLES["slot"][4,4]["motion"]==421
    assert sum(100<=cid<200 for c,cid in t.TABLES["card"])==243
    assert len(t.SKILL_INPUT_V15)==81*13*4
    assert len(t.SYSTEM_CARD_SEMANTICS_V15)==21
    assert set(t.SYSTEM_PURPOSE)==set(range(21))
    assert all({c for c,*_ in t.TABLES[k]}==set(range(20)) for k in
               ("guard","skill","stage","pattern","control","posture","counter"))


@pytest.mark.parametrize("ch",[5,18])
def test_all_slots_and_observed_routes(ch):
    for slot,motion in SKILL_SLOT_MOTION[ch].items():
        for variant in range(3):
            possible=variant in AIR_VARIANTS[ch][motion]
            for btn in ("B","C"):
                for sky in (False,True):
                    for level in (int(variant>0),4):
                        u=t.skill_by_input(ch,slot,variant,level,btn,sky)
                        assert u["has_air_act"]==possible
                        assert u["legal"]==(not sky or possible)
                        if sky and not possible:
                            assert u["action"] is None
                            continue
                        a=int(u["action"])
                        assert (a-500)//20==slot and (a-500)%20//5==variant
                        assert t.posture(ch,a)["can_air"]==possible
                        assert t.skill(ch,a,level)["has_air_act"]==possible
    # Aggregate aliases deliberately retain only fields in agreement.
    if ch==18:
        assert t.activation(ch,0,1,"B",True)["action"]==505
        assert t.activation(ch,0,1,"B",False)["action"]==505
    else:
        assert t.activation(ch,0,0,"C",False)["action"]==500


def test_levels_and_both_deltas():
    low=t.skill_by_input(4,4,0,0,2)
    high=t.skill_by_input(4,4,0,4,2)
    assert low["action"]==high["action"]==580
    assert t.skill_by_input(4,4,0,0,2,weather=9) is high
    assert t.skill(4,580,0,weather=9) is t.skill(4,580,4)
    assert t.skill(4,580,0) is not t.skill(4,580,4)
    assert t.upgrade_delta(4,580,4)["startup"]==0
    assert t.upgrade_delta(4,580,0)["startup"]==t.skill(4,580,1)["startup"]-t.skill(4,580,0)["startup"]
    assert t.input_delta(4,4,0,0,"B")["startup"]==t.upgrade_delta(4,580,0)["startup"]
    assert t.input_delta(4,4,0,0,"B",weather=9)["startup"]==0
    delta=t.replacement_delta(5,520,0,525,1)
    assert delta["startup"]==t.skill(5,525,1)["startup"]-t.skill(5,520,0)["startup"]
    assert t.replacement_delta(5,520,0,530,1)["damage"] is None
    with pytest.raises(ValueError):
        t.replacement_delta(5,520,0,540)
    assert not t.upgrade_delta(99,4000,1).known_mask.any()


def test_segmented_guard():
    assert t.guard(5,302)["overhead"] and t.guard(5,303)["low_only"]
    assert t.guard(5,300)["air_unblockable"]
    assert t.guard(5,525)["command_grab"]
    assert t.guard(5,302)["guard_crush"] is None
    assert t.guard(5,302,0)["guard_crush"]==0 and t.guard(5,302,1)["guard_crush"]==1
    assert t.guard_segments(5,302)
    assert not t.guard(5,-1,weather=13).known_mask.any()
    orig=t.guard(5,300)
    windy=t.guard(5,300,weather=13)
    assert orig["stand"] and windy["stand"]==0
    assert orig["grazable"]==windy["grazable"]
    assert t.guard(5,300) is orig
    assert not t.guard_object(-1,-1,image=-1).known_mask.any()
    for c,a,s,p in t.TABLES["guard_part"]:
        row=t.TABLES["guard_part"][c,a,s,p]
        assert row["first"]<row["end"] and row["sequence"]==s


def test_all_parry_poses_are_backed_by_engine_patterns():
    assert t.is_counter_action(5,608).known
    assert (5,608,0,0) in t.TABLES["counter_span"]
    assert t.counter_windows(5,608)[0]["first"]==45
    assert t.counter_windows(5,608)[0]["end"]==65
    assert t.is_counter_action(0,550).value==t.is_counter_action(0,551).value==1
    assert t.counter_windows(0,550)[0]["counter_type"]==1
    assert t.counter_windows(0,551)[0]["counter_type"]==2
    assert t.COUNTER_V15[13,520]["guard_point"]==1
    assert not t.counter_windows(13,520)
    assert not t.is_counter_action(999,999).known
    for c,a,seq,part in t.TABLES["counter_span"]:
        row=t.TABLES["counter_span"][c,a,seq,part]
        assert row["end"]>row["first"] and row["counter_type"] in (1,2,3)
        assert all(row.source(k) in ("file","both") for k in ("first","end","counter_type"))


def test_control_cards_and_weather():
    assert t.is_steerable_or_followup(11,606,6).value==1
    assert t.control(11,606,6).source("steerable")=="both"
    assert not t.control(11,606,5).known("steerable")
    assert not t.control(11,606,7).known("steerable")
    assert t.control(5,540,1)["followup"]==1
    assert not t.is_steerable_or_followup(-1,-1,-1).known
    assert t.system_card(13)["usable_in_guard"] and t.system_card(13)["guard_cancel"]
    assert t.system_card(0)["knockback"] and t.system_card(4)["damage_reduce"]
    assert t.system_card(14)["toggle_weather"] and t.system_card(15)["heal"]
    assert len(t.WEATHER_V15)==22
    for i in range(21):
        cap=500 if i in (5,10) else 750 if i in (8,12,13) else 999
        assert t.weather(i)["ceiling"]==cap
        assert t.weather(i)["near_start"]==800
        assert t.weather(i)["near_end"]==(cap//5 if i!=19 else None)
    assert t.weather(9)["skills_max_level"]==1
    assert t.weather(13)["no_block"]==1
    assert not t.effects(100,100)


def test_effect_timelines_are_not_duration_caps():
    assert t.EFFECTS_V15[5,602,-1]["lifetime"]==240
    assert t.EFFECTS_V15[5,605,-1]["lifetime"]==600
    assert t.EFFECTS_V15[18,603,853]["lifetime"] is None
    assert t.EFFECTS_V15[18,603,853]["observed_span"]>=2300
    assert t.EFFECTS_V15[18,603,853]["simultaneous"]==1
    seq=t.trigger_waves(18,612,862)
    assert [phase["until_next"] for phase in seq]==[134,60,60,60,None]
    assert t.trigger_waves(5,606,856)[0]["until_next"]==2
    assert not t.trigger_waves(5,-1,12345)


def test_numeric_missing_is_not_false_and_game_aliases_stay_distinct():
    with pytest.raises(ValueError):
        bool(t.guard(5,-999).field("overhead"))
    assert t.guard(5,300).known("air") and t.guard(5,300)["air"]==0
    assert not t.skill(18,505,0,weather=9).known_mask.any()
    assert not t.skill(18,505,1,sequence=65535).known_mask.any()
    assert not t.skill_by_input(18,0,1,0,"B",weather=9).known_mask.any()
    assert t.skill(18,505,1)["recovery"] is None
    assert t.skill_by_input(18,0,1,1,"B",True)["recovery"]!=t.skill_by_input(18,0,1,1,"B",False)["recovery"]
    assert t.measured_condition(12,0,0,4,"B",False,0)["active"]!=t.measured_condition(12,0,0,4,"B",False,1)["active"]


def test_public_object_binding_not_a_private_guard_prediction():
    i=t.guard_object(16,815,image=168,owner_action=520,owner_sequence=1)
    j=t.guard_object(16,815,image=168,owner_action=520,owner_sequence=3)
    assert i["crouch"]==0 and j["crouch"]==1
    assert t.guard_object(16,815,image=168)["crouch"] is None
    assert t.guard_object(16,815,image=168,owner_action=520,owner_sequence=3,weather=13)["crouch"]==0
    assert any(o["object"]==803 for o in t.spawned_attacks(18,412))


@pytest.fixture(scope="module")
def audit():
    if "V15_TABLE_AUDIT" not in os.environ:
        pytest.skip("set V15_TABLE_AUDIT to the frozen offline evidence directory")
    root=Path(os.environ["V15_TABLE_AUDIT"])
    return lambda file:json.loads((root/file).read_text(encoding="utf-8"))


def test_damage_integrity_all_characters_and_no_hidden_sums():
    assert len(t.SKILL_TABLE_V15)==len(t.DAMAGE_V15)==3122
    assert len(t.SKILL_INPUT_V15)==len(t.DAMAGE_INPUT_V15)==4212
    assert len(t.PHYSICAL)==14
    for physical,split in ((t.SKILL_TABLE_V15,t.DAMAGE_V15),(t.SKILL_INPUT_V15,t.DAMAGE_INPUT_V15)):
        assert set(physical)==set(split)
        assert {k[0] for k in split if split[k].known("burst_damage")}==set(range(20))
        for k in split:
            assert physical[k].field("damage")==split[k].field("burst_damage")
            assert physical[k].field("hit_count")==split[k].field("hit_count")
            if split[k].known("burst_damage"):
                assert split[k].source("burst_damage")=="native"
    for k in t.DAMAGE_V15:
        item=t.DAMAGE_V15[k]
        parts=t.damage_parts(*k)
        for field in ("base_damage","hit_damage"):
            values={p[field] for p in parts}
            if item.known(field):assert values=={item[field]}
            if len(values)!=1:assert not item.known(field)
        for p in parts:
            raw=t.damage_pose(k[0],p["source_action"],p["sequence"],p["pose"])
            assert raw["base_damage"]==p["base_damage"] and raw.source("base_damage")=="file"
            if p.source("hit_damage")=="both":
                assert 10*p["hit_damage"]==(10+k[2])*p["base_damage"]


def test_unscaled_level_and_burst_are_not_interchangeable():
    d=t.skill_damage(5,520,2)
    assert d["base_damage"]==1000 and d["hit_damage"]==1200 and d["burst_damage"]==1200
    assert d.source("hit_damage")=="both" and d.source("burst_damage")=="native"
    assert t.skill_damage(5,520,2,weather=9)["hit_damage"]==1400
    assert t.damage_by_input(5,1,0,2,"B",weather=9)["burst_damage"]==1400
    slash=t.skill_damage(5,521,0)
    assert slash["base_damage"] is None and slash["burst_damage"]==1376 and slash["hit_count"]==2
    assert {r["base_damage"] for r in t.damage_parts(5,521,0)}=={600,850}
    assert {r["base_damage"] for r in t.damage_parts(14,566,1)} >= {400,600}
    assert {r["base_damage"] for r in t.damage_parts(17,505,1)} >= {800,1000}
    assert t.TABLES["pattern"][14,566,0]["damage"] is None
    # A single PAT price does not imply a single contact or increasing total.
    low=t.skill_damage(18,520,2)
    high=t.skill_damage(18,520,3)
    assert (low["base_damage"],low["hit_damage"],low["burst_damage"],low["hit_count"])==(400,480,1493,4)
    assert (high["hit_damage"],high["burst_damage"],high["hit_count"])==(520,1274,3)
    assert {p["source_action"] for p in t.damage_parts(18,520,2)}=={815}
    assert t.skill_damage(4,580,4)["burst_damage"]==1084


def test_damage_pose_zero_trigger_conditional_reaction_and_miss():
    for a in (530,531):
        parts=t.damage_parts(5,a,1,sequence=1,pose=12)
        assert len(parts)==1 and parts[0]["base_damage"]==1600
        assert parts[0]["hit_damage"]==1760
        assert t.damage_pose(5,a,1,2)["base_damage"] is None
        assert t.skill_damage(5,a,1)["burst_damage"] is None
    assert t.counter_damage(5,530,1,"B","strike",0,57)["burst_damage"]==1760
    assert t.counter_damage(5,530,1,"B","control",0,57)["burst_damage"] is None
    assert t.damage_trial(5,1,2,1,"B",False,"calibrate")["burst_damage"] is None
    # Genuine successful non-damaging throws: hit counter, hurt pose and
    # recovery, not merely HP that never changed.
    for a in (525,526):
        item=t.skill_damage(5,a,1)
        assert item.field("burst_damage")==t.Field(0.,True,"native")
        assert item["hit_count"]==1
    assert t.skill_damage(5,500,0)["burst_damage"] is None
    assert t.damage_by_input(11,0,0,4,"B")["burst_damage"]==1260
    assert not t.skill_damage(5,530,0,weather=9).known_mask.any()
    assert not t.damage_parts(5,530,0,weather=9)
    assert not t.damage_by_input(5,1,2,0,"B",weather=9).known_mask.any()
    assert not t.damage_trial(5,1,2,0,"B",False,"missing").known_mask.any()


def test_price_rules_have_witnesses_and_never_override_exceptions():
    verified={tuple(link[:4]) for link in t._META["damage_enabled"] if any(link[4])}
    assert verified
    for k in t.DAMAGE_PART_V15:
        c,a,lv,src,seq,pose=k
        p=t.DAMAGE_PART_V15[k]
        if lv>0 and p.source("hit_damage")=="both":
            assert (c,(a-500)//5,src,p["base_damage"]) in verified
    # Observed Reimu exception: do not multiply 200 into 220 at Lv1.
    object_prices=t.damage_parts(0,545,1,source_action=821)
    assert object_prices and all(p["base_damage"]==200 for p in object_prices)
    assert all(p.field("hit_damage")==t.Field(200.,True,"native") for p in object_prices)
    assert (0,9,821,200) not in verified


def test_no_promotion_from_unconfirmed_prices_or_active_tail():
    assert t.HIT_METHOD[t.skill_damage(5,520,4)["hit_method"]]=="validated_level_rule"
    assert t.HIT_METHOD[t.skill_damage(0,545,1)["hit_method"]]=="native_override"
    assert t.HIT_METHOD[t.skill_damage(5,520,0)["hit_method"]]=="nominal_lv0"
    for lv in (1,2,3,4):
        assert t.skill_damage(0,545,lv)["hit_damage"]==200
    cases=t.DAMAGE_TRIAL_V15
    pending=[cases[k] for k in cases if cases[k]["active_at_cut"] and cases[k]["observed_loss"]]
    assert pending and all(not row.known("burst_damage") for row in pending)
    for k in t.DAMAGE_INPUT_V15:
        grade=t.DAMAGE_INPUT_V15[k]
        if grade.known("burst_damage"):
            amounts={cases[(*k,p)]["burst_damage"] for p in range(len(t.DAMAGE_PROFILES))}
            assert amounts-{None}=={grade["burst_damage"]}
    # These had been assigned file-only single-hit values in the aggregate.
    assert t.skill(6,506,1)["damage"]==440
    assert t.skill_damage(13,500,0)["base_damage"]==450
    assert t.skill_damage(13,500,0)["burst_damage"]==776
    assert t.skill(17,525,1)["damage"]==1430


def test_damage_holdout_against_frozen_prices(audit):
    rows=audit("damage-verify.json")
    assert "damage-verify" not in t.DAMAGE_PROFILES
    assert audit("version.json")["sha256"]==t.tables_sha256()
    assert {r["case"]["ch"] for r in rows if r["case"]["check"]=="repeat"}==set(range(20))
    assert any(r["case"]["check"]=="intermediate" for r in rows)
    bad=[(r["index"],r["status"],r["expected"],r["actual"]) for r in rows if r["status"]!="correct"]
    assert not bad,bad


def test_variable_burst_does_not_publish_a_lucky_or_average_total():
    for sky in (False,True):
        item=t.damage_by_input(4,1,1,4,"B",sky)
        assert item["hit_damage"]==280
        assert item["burst_damage"] is None and item["hit_count"] is None
        trials=[t.damage_trial(4,1,1,4,"B",sky,label) for label in t.DAMAGE_PROFILES
                if label.startswith("damage-focus")]
        assert len(trials)==6 and len({trial["burst_damage"] for trial in trials})>1
    assert t.skill_damage(19,502,2)["hit_damage"]==240
    assert t.skill_damage(19,502,2)["burst_damage"] is None
    assert all("verify" not in p for p in t.DAMAGE_PROFILES)


def test_decision_p99(audit):
    p=audit("latency.json")
    assert p["unit"]=="ms" and p["p99"]<=.3 and p["calls"]>=10000


def test_replay_guard_gate(audit):
    g=audit("guard-replay.json")
    assert g["matches"]==2148
    assert {r["ch"] for r in g["by_source"]}==set(range(20))
    assert not [r for r in g["by_source"] if r["n"]>=20 and r["fraction"]<.99]


@pytest.mark.parametrize("ch,n",[(5,52),(18,76),(4,5),(11,5),(12,5),(17,5)])
def test_independent_skill_gate(audit,ch,n):
    rows=[r for r in audit("skills.json") if r["key"][0]==ch]
    assert len(rows)==n
    assert all(len(r["cells"])==6 for r in rows)
    bad=[r["key"] for r in rows if not r["ok"]]
    assert not bad,(ch,len(bad),bad[:5])


def test_four_role_condition_matched_levels(audit):
    data=audit("skills.json")
    for c in (4,11,12,17):
        subset=[r for r in data if r["key"][0]==c]
        assert {r["key"][-1] for r in subset}==set(range(5))
        assert all(r["paired_ok"] for r in subset)


@pytest.mark.parametrize("ch",(5,18))
def test_native_guard_gate(audit,ch):
    rows=[r for r in audit("guard-native.json") if r["case"]["ch"]==ch]
    assert set(r["case"]["mode"] for r in rows)=={"stand","crouch","air"}
    bad=Counter(r["status"] for r in rows if r["status"]!="correct")
    assert not bad,bad

