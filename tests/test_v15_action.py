"""V15 task 02. Optional local receipts: set V15_ACTION_AUDIT."""
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from soku_ai import protocol as w, perception_v15 as p, v15_action as a
from soku_ai.v14_action import CHORDS_V14

NEUTRAL = (a.NONE,5,0,1)


def view(t=0, char=5, **override):
    data = dict.fromkeys(p.FIELD_CLOCKS,0)
    data.update({"t": t, "me.character": char, "me.face":1, "me.action":0, "me.hitstop":0,
                 "me.spirit":1000,"me.skills":bytes([0]*4+[255]*12),
                 "can_cancel_now":False,"opp.action":0,"me.sanae_cd":(0,0),"revealed":(),
                 "contact":False,"tau":max(t-12,-1)})
    data.update(override)
    return p.ActorView(data)


def nxt(ex, char=5, **override):
    return view(ex.state.tick+1,char,**override)


@pytest.mark.parametrize("char",range(20))
def test_static_20(char):
    disabled = (set() if char==4 else {"22"} if char in (0,7,8)
                else {"623"} if char==11 else {"421"})
    root = a.questions(view(char=char),a.State()).ask()
    assert root.name=="prefix"
    assert set(root.choices) == set(a.MOTIONS)-disabled
    assert len(root.mask()) == 11 and sum(root.mask())==len(root.choices)


def test_only_actor_view_and_valid_conditional_paths():
    with pytest.raises(TypeError):
        a.questions({},a.State())
    ex = a.Executor()
    q = ex.plan(view())
    assert q.ask(("236",)) is None
    assert q.ask((a.NONE,)).choices == tuple(range(1,10))
    assert q.ask((a.NONE,7)).choices == CHORDS_V14+(32,40)
    assert q.ask((a.NONE,7,40)).choices == (1,2,3,4,5,6,8)
    for bad in [(),("421",),("236","B"),(a.NONE,5,31,2),(a.NONE,2,1,7)]:
        with pytest.raises(ValueError):
            ex.step(view(),bad)
        assert ex.snapshot() == a.State()


@pytest.mark.parametrize("char", [5,18,19,4])
@pytest.mark.parametrize("motion",tuple(a.SKILL))
@pytest.mark.parametrize("finish",("B","C"))
def test_all_physical_wait_limits(char,motion,finish):
    if motion=="421" and char!=4:
        with pytest.raises(ValueError):
            a.Executor().step(view(0,char),(motion,))
        return
    limit = {("623",19):10, ("22",19):11}.get((motion,char),13)
    assert a.max_wait(char,motion) == limit
    for n in range(1,limit+1):
        ex = a.Executor()
        keys = [ex.step(nxt(ex,char),(motion,)).key]
        assert ex.plan(nxt(ex,char)).root is None
        keys.append(ex.step(nxt(ex,char)).key)
        for _ in range(n-1):
            keys.append(ex.step(nxt(ex,char),(a.WAIT,)).key)
        snap = ex.snapshot()
        keys.append(ex.step(nxt(ex,char),(finish,)).key)
        first,mid,end = a.SKILL[motion]
        assert [a.direction(k,1) for k in keys] == [first]+[mid]*n+[end]
        assert not any(b for _,_,b in keys[:-1])
        assert keys[-1][2] == (2 if finish=="B" else 4)
    ex.restore(snap)
    ex.step(nxt(ex,char),(a.WAIT,))
    assert ex.state.motion == a.NONE
    assert ex.plan(nxt(ex,char)).root.name=="prefix"
    for f in ("B","C"):
        with pytest.raises(ValueError):
            ex.step(nxt(ex,char),(f,))


@pytest.mark.parametrize("name,index", [("623",0),("214",1)])
def test_cd_masks_at_start_and_finish_only(name,index):
    def cold(n):
        return {"me.sanae_cd":(n,0) if not index else (0,n)}
    for current,previous,available in ((0,0,True),(1,1,True),(2,2,False),(2,3,True),
                                       (10,10,False),(15,16,True),(16,17,False),(110,111,False)):
        ex = a.Executor()
        ex.step(nxt(ex,15,**cold(previous)),NEUTRAL)
        q = ex.plan(nxt(ex,15,**cold(current)))
        assert (name in q.root.choices)==available
        assert ("214" if name=="623" else "623") in q.root.choices
        for d in (4,6):
            for btn in (4,32,40):
                assert q.ask((a.NONE,d,btn,1)) is None
    ex = a.Executor()
    ex.step(nxt(ex,15),(name,))
    ex.step(nxt(ex,15))
    for n in (3,2,1,0):
        v = nxt(ex,15,**cold(n))
        assert all((k in ex.plan(v).root.choices) == (n<=1) for k in ("B","C"))
        ex.step(v,(a.WAIT,))


def test_drop_during_stop_and_no_extra_neutral():
    ex = a.Executor()
    stop = {"me.hitstop":9, "me.action":300, "opp.action":12}
    ex.step(nxt(ex,**stop),("214",))
    ex.step(nxt(ex,**stop))
    frozen = ex.snapshot()
    v = nxt(ex,**{**stop,"me.hitstop":7,"tau":99,"me.frame":21})
    assert ex.plan(v).root.choices == (a.WAIT,"B","C")
    with pytest.raises(ValueError):
        ex.step(v,(a.DROP,4,0,3))
    for event in ({"revealed":(0,2,0)},{"opp.action":300},{"me.action":321},{"me.hitstop":0},
                  {"me.face":-1},{"contact":True}):
        ex.restore(frozen)
        v = nxt(ex,**{**stop,**event})
        assert a.DROP in ex.plan(v).root.choices
        assert ex.plan(v).ask((a.DROP,)).name=="stick"
        assert ex.step(v,(a.DROP,4,0,3)).key == (-v["me.face"],0,0)
        assert ex.state.hold_left==2 and ex.state.motion==a.NONE


@pytest.mark.parametrize("before,after,event",[
    ({},{"contact":True},"contact"), ({},{"revealed":(1,1,0)},"reveal"),
    ({"me.hitstop":1},{},"thaw"), ({},{"can_cancel_now":True},"cancel"),
    ({"me.y":2.},{},"land"), ({},{"me.action":150},"stun"),
    ({"me.action":312},{},"end"), ({},{"opp.action":301},"opp"),
    ({},{"me.action":603,"me.sequence":1},"spell_stage")])
def test_hold_whitelist_edges(before,after,event):
    ex = a.Executor(control_stages={(5,603,1)})
    ex.step(nxt(ex,**before),(a.NONE,6,8,8))
    q = ex.plan(nxt(ex,**after))
    assert event in q.edges
    assert q.ask().name == "prefix"
    ex.step(nxt(ex,**after),NEUTRAL)


def test_no_hold_interrupt_by_tau_pose_or_unlisted_stage():
    ex = a.Executor(control_stages={(5,603,1)})
    for t in range(26):
        v = nxt(ex,**{"tau":t*3,"age":12-t%10, "me.frame":t, "me.pose":t, "me.action":603,
                      "me.sequence":0 if t<5 else 2, "me.face":1 if t<5 else -1})
        plan = ex.plan(v)
        assert not plan.edges
        assert bool(plan.root)==(t%8==0)
        assert ex.step(v,(a.NONE,5,8,8) if t%8==0 else ()).key==(0,0,8)


def test_swap_repair_and_no_ttl_reset():
    for motion in ("236","623","214","421","22"):
        ex = a.Executor()
        ex.step(nxt(ex,4),(motion,))
        ex.step(nxt(ex,4))
        def rev():
            return nxt(ex,4,**{"me.face":-1})
        if motion!="22":
            assert "B" not in ex.plan(rev()).root.choices
            ex.step(rev(),(a.WAIT,))
            if motion in ("623","421"):
                assert ex.plan(rev()).root is None
                ex.step(rev())
        assert ex.state.sent in (2,3,4)
        assert ex.step(rev(),("B",)).key == a.key(a.SKILL[motion][-1],2,-1)


@pytest.mark.parametrize("n",range(1,65))
def test_rollback_all_offsets(n):
    ex = a.Executor()
    snapshots,rows = [],[]
    for t in range(80):
        v = nxt(ex)
        snap = ex.snapshot()
        plan = ex.plan(v)
        ans = (() if not plan.root else
               (("C",) if t%5==4 and "C" in plan.root.choices else (a.WAIT,))
               if plan.root.name=="finish" else ("236",))
        if plan.root and plan.root.name=="finish" and "C" not in plan.root.choices:
            with pytest.raises(ValueError):
                ex.step(v,("C",))
            assert ex.snapshot()==snap
        rows.append((v,ans,ex.step(v,ans)))
        snapshots.append(snap)
    last = ex.snapshot()
    old = ex.rewind(n)
    assert ex.state == snapshots[-n]
    for (v,ans,step),ticket in zip(rows[-n:],old,strict=True):
        assert ex.replay_sent(v,ticket).key == step.key
    assert ex.state==last
    ex.restore(snapshots[-n])
    assert all(ex.step(v,ans)==step for v,ans,step in rows[-n:])
    assert ex.state==last
    with pytest.raises(ValueError):
        ex.rewind(65)


def recording(keys, *, ch=5, onsets=None, exchange=True, slots=None, front=65535,
              cancel=None, stop=None):
    rows, acts = [], []
    for t,(x,y,btn) in enumerate(keys):
        move = (onsets or {}).get(t,300 if exchange else 0)
        acts.append(move)
        me = w.Fighter(character=ch,kx=x,ky=y,buttons=btn,action=move,cards=(front,)+(65535,)*4)
        f = w.Frame(t+1,21,(me,w.Fighter(character=0,face=-1)),match_state=2)
        tail = bytearray(160)
        if slots is not None:
            import struct
            struct.pack_into("<ii",tail,12,*slots)
        e = w.ExtFighter(frame=t,tail=bytes(tail),tail_len=80,
                         hitstop=(stop or {}).get(t,0),frame_flags=32 if cancel and t>=cancel else 0)
        rows.append((f,w.Ext(t+1,players=(e,w.ExtFighter()))))
    return rows,a.Demo(ch,acts,keys,[1]*len(acts),[True]*len(acts),[front]*len(acts))


def roundtrip(rows,d):
    r = a.label_episode(rows,0,d)
    y = list(a.validate_replay(rows,0,d,r))
    assert len(y)==len(d.keys)-1
    return r,y


def test_k0_press_alignment_and_canonical_prefix_not_teacher_forcing():
    # Delayed real engine recognition + C on a slot that may report a B ID.
    ks = [a.ZERO]*18+[a.key(2,0,1)]*4+[a.key(3,0,1)]*3+[a.key(6,4,1)]+[a.ZERO]*19
    rows,d = recording(ks,onsets={28:500},exchange=False)
    r,y = roundtrip(rows,d)
    m, = r.accepted
    assert (m.first,m.decision,m.s,m.p,m.e,m.button)==(18,17,18,25,28,4)
    assert r.labels[17].answers==("236",)
    assert r.labels[18].answers==()
    assert all(r.labels[t].answers==(a.WAIT,) for t in range(19,24))
    assert r.labels[24].answers==("C",)
    assert y[24][2].key==a.key(6,4,1)
    assert y[17][0]["prefix"]==()
    assert y[19][0]["prefix"]==(2,3)
    assert ks[19] == a.key(2,0,1)   # raw still holding the first beat
    assert y[25][0]["btn_held_frames"][2]==1
    assert all(y[t][0]["btn_held_frames"][2]==0 for t in range(25))


def test_shift_clips_until_exactly_last_legal_tick():
    ks = [a.ZERO]*20+[a.key(2,0,1)]*21+[a.key(1,0,1)]*3+[a.key(4,2,1)]+[a.ZERO]*3
    r,y = roundtrip(*recording(ks,onsets={44:540},exchange=False))
    m, = r.accepted
    assert (m.first,m.s,m.p)==(20,30,44)
    assert y[43][2].heads==("B",)


def test_motion_negative_only_near_exchange_and_explicit_failure_is_direct():
    ks = [a.ZERO]*18+[a.key(d,0,1) for d in (2,1,1,4)]+[a.ZERO]*20
    r,y = roundtrip(*recording(ks))
    assert r.accepted[0].kind=="abandon"
    # 02B: wait through the final human direction; drop on LEAVING it.
    assert y[19][2].heads==y[20][2].heads==(a.WAIT,)
    assert y[21][2].heads==(a.DROP,5,0,1)
    for rows,d in (recording(ks,exchange=False),recording(ks,stop={20:4,21:3})):
        r,y = roundtrip(rows,d)
        assert not r.accepted
        assert [step.key for _,_,step in y] == ks[1:]
    ks[21] = a.key(4,2,1)
    r,y = roundtrip(*recording(ks))
    assert not r.accepted and [step.key for _,_,step in y]==ks[1:]


def test_unknown_or_masked_skill_not_invented():
    ks = [a.ZERO]*18+[a.key(d,0,1) for d in (6,2,2)]+[a.key(3,2,1)]+[a.ZERO]*20
    r,y = roundtrip(*recording(ks,ch=15,onsets={21:540},slots=(99,0)))
    assert not r.accepted and r.rejected[21]=="prefix_mask"
    assert all(row[2].key==ks[i+1] for i,row in enumerate(y))
    r,y = roundtrip(*recording(ks,ch=11))
    assert not r.accepted


def test_skill_card_is_not_motion_and_ambiguous_chord_is_not_guessed():
    ks = [a.ZERO]*20+[a.key(5,32,1)]+[a.ZERO]*10
    r,y = roundtrip(*recording(ks,onsets={20:500},front=100))
    assert r.skill_cards==(20,) and not r.accepted
    ks[20] = a.key(6,6,1)
    r,y = roundtrip(*recording(ks,onsets={20:500}))
    assert r.rejected[20]=="both_bc_edges"
    assert r.labels[19].literal==ks[20] and not r.labels[19].answers
    assert y[19][2].key==ks[20]


def test_rising_cancel_splits_true_wait_and_preserves_unrepresentable_bits():
    ks = [a.ZERO]*24 + [a.key(2,1,1)]*2 + [a.key(4,63,1)] + [a.ZERO]*18
    r,y = roundtrip(*recording(ks,onsets={i:400 for i in range(len(ks))},cancel=19))
    assert "cancel" in y[19][2].events
    assert y[19][2].heads==(a.NONE,5,0,4)
    assert r.true_delays==((20,24,"cancel"),)
    assert r.labels[25].literal==ks[26]
    assert len(a.CHORDS)==14 and 63 not in a.CHORDS
    assert [step.key for _,_,step in y]==ks[1:]


def test_no_future_inputs_in_predecision_surface():
    ks = [a.ZERO]*16 + [a.key(2,0,1)]*3 + [a.key(3,0,1)]*5 + [a.key(6,2,1)] + [a.ZERO]*20
    rows,d = recording(ks,onsets={25:500})
    r,expected = roundtrip(rows,d)
    for t in range(len(expected)):
        future = ks[:t+1]+[a.key(1,63,1)]*(len(ks)-t-1)
        changed,_ = recording(future,onsets={25:500})
        # Past executed actions stay fixed; even today's answer can differ.
        past = r.labels[:t]
        actual = list(a.replay_labels(changed,0,past+(r.labels[t],)))
        assert actual[-1][0].bits()==expected[t][0].bits()
        assert actual[-1][1].signature()==expected[t][1].signature()
        assert actual[-1][1].edges==expected[t][1].edges

@pytest.fixture(scope="module")
def evidence():
    path = os.environ.get("V15_ACTION_AUDIT")
    if not path:
        pytest.skip("set V15_ACTION_AUDIT for private engine and recording evidence")
    return Path(path)


def load_cases(folder):
    def read(file):
        return json.loads(file.read_text(encoding="utf-8"))
    manifest = read(folder/"manifest.json")
    rows = [read(f) for f in folder.glob("*.json") if f.name!="manifest.json"]
    assert sorted(v["case"] for v in rows)==sorted(manifest["jobs"])
    for row in rows:
        # Bridge echo on the very same resulting frame, not one input later.
        assert all(keys[1]==keys[11] for keys in row["history"])
    return rows


def test_all_native_programs_match_current_executor(evidence):
    # For the old compact movement/cancel traces, obtain pre-tick cues
    # from a second native replay of the identical program. A guessed
    # cancel=False would turn a verified 5A cancel into an unknown recovery.
    rerun={tuple(row["case"]):row for row in load_cases(evidence/"native-public")}
    assert len(rerun)==32
    for directory in ("native-final","cast","guard","limits"):
        for trial in load_cases(evidence/"original"/directory):
            ch = trial["case"][0]
            ex = a.Executor()
            prev = None
            if directory=="native-final":
                extra=rerun[tuple(trial["case"])]
                assert extra["ok"] and [x[:12] for x in extra["history"]]==[x[:12] for x in trial["history"]]
                trial=extra
            for tick in trial["history"]:
                fields={} if prev is None else {
                    "me.action": prev[4], "me.face": prev[6], "me.hitstop":prev[7],
                    "contact":prev[0]==trial["first_contact"],"revealed":tuple(prev[10])}
                if len(tick)>12:
                    before=tick[12]
                    fields.update({"me."+k:x for k,x in before.items() if "me."+k in p.FIELD_CLOCKS})
                    fields["me.skills"]=bytes(before["skills"])
                    fields["can_cancel_now"]=before["cancel"]
                    fields["contact"]=before["contact"]
                v = view(tick[0],ch,**fields)
                issued = ex.step(v,tuple(tick[3]))
                assert issued.key == tuple(tick[1])
                prev = tick


def test_native_skill_and_boundary_controls(evidence):
    rows = load_cases(evidence/"original/cast")
    assert len(rows)==224
    for r in rows:
        char,_,motion,button,n = r["case"]
        assert r["ok"] and r["skill"][0]==r["finish"]==1+max(1,n)
        assert a.SKILL_SLOT_MOTION[char][(r["skill"][1]-500)//20]==motion
        assert r["history"][r["finish"]][1][2]==a.BC[button]
    outer = load_cases(evidence/"original/limits")
    assert len(outer)==32 and all(r["skill"] is None for r in outer)


def test_native_movement_cancel_turn_guard(evidence):
    rows = load_cases(evidence/"original/native-final")
    assert len(rows)==32 and all(r["ok"] for r in rows)
    for r in rows:
        _, mode, m, _, wanted = r["case"]
        if mode in ("ground","air"):
            assert wanted in a.MOVE_IDS[m] and any(t[4]==wanted for t in r["history"])
        if mode=="turn":
            assert r["arm"]<r["flip"]<r["finish"] and r["skill"][0]==r["finish"]
        if mode in ("cancel","drop"):
            assert (r["first_contact"],r["reveal"],r["finish"])==(6,15,16)
    for r in load_cases(evidence/"original/guard"):
        assert r["ok"] and r["skill"] is None and r["finish"]<r["guard_ready"]<=r["guard"]
        assert r["history"][r["finish"]][1]==[-1,0,0]
        assert r["history"][r["guard"]][8]==10000


def test_mask_census(evidence):
    record = json.loads((evidence/"mask-final.json").read_text(encoding="utf-8"))
    assert record["matches"]==2148 and len(record["by_char"])==20
    assert not record["violations"]
    s = record["by_char"]["15"]
    assert s["start_checks"]==s["press_checks"]==s["onset_checks"]==s["god_calls"]>0


def test_fixed_history(evidence):
    record = json.loads((evidence/"history-final.json").read_text(encoding="utf-8"))
    assert record["errors"]==0 and record["counts"]["changed_sent_vs_human"]>0
    assert record["counts"]["restores"]>0 and record["counts"]["finish_queries"]>0


@pytest.mark.parametrize("char",(5,18))
def test_recorded_replay(evidence,char):
    record = json.loads((evidence/"recordings.json").read_text(encoding="utf-8"))
    rows = record["matches"][str(char)]
    assert len(rows)==(241 if char==5 else 423)
    assert len({(r["match"],r["side"]) for r in rows})==len(rows)
    for row in rows:
        # JSON sparse counters omit absent cohorts, not a lost test result.
        raw = row["counts"]
        if raw["v15"]:
            assert "false_positive" in raw and "skill_ticks" in raw
        if raw.get("cancel_edges"):
            assert "cancel_during_hold" in raw
        n = Counter(raw)
        assert n["ordinary_error"]==n["false_positive"]==n["cancel_during_hold"]==0
        assert n.get("prefix_not_in_view",0)==0
        assert n["skill_ticks"]+n["ordinary"]+n["abandon_ticks"]+1==n["frames"]
        assert n["abandon_exit_error"]==0
        assert n["true"]==n["v15"]+len(row["missing"])
        assert len({s[2] for s in row["skills"]})==n["v15"]


@pytest.mark.parametrize("char",(5,18))
def test_coverage_no_regression(evidence,char):
    record = json.loads((evidence/"recordings.json").read_text(encoding="utf-8"))
    total = record["summary"][str(char)]["counts"]
    assert total["v15"] >= .95*total["true"]
    assert total["v15"] >= total["v14"]

def test_prefix_history_is_owned_by_executor_not_a_previous_raw_stick():
    ex = a.Executor()
    ex.step(nxt(ex),(a.NONE,4,8,1))
    ex.step(nxt(ex),("236",))
    # Even a supplied view with a stray 4,2 or human held counts must not
    # tell the policy a different story from the recorded emissions.
    junk = {"prefix":(4,2), "prefix_frames":17, "btn_held_frames":(9,)*6}
    v = ex.inputs(nxt(ex,**junk))
    assert v["prefix"]==(2,) and v["prefix_frames"]==1
    assert v["btn_held_frames"]==(0,)*6
    ex.step(v)
    v = ex.inputs(nxt(ex,**junk))
    assert v["prefix"]==(2,3) and v["prefix_frames"]==2
    ex.step(v,("B",))
    v = ex.inputs(nxt(ex,**junk))
    assert v["prefix"]==() and v["btn_held_frames"]==(0,1,0,0,0,0)


def test_issued_key_replay_survives_changed_facing_and_new_interrupt():
    ex = a.Executor()
    v = nxt(ex)
    first = ex.step(v,(a.NONE,6,8,4))
    second = ex.step(nxt(ex))
    tape = ex.rewind(2)
    corrected = {"me.face":-1, "contact":True}
    assert ex.replay_sent(nxt(ex,**corrected),tape[0]).key==first.key
    assert ex.replay_sent(nxt(ex,**corrected),tape[1]).key==second.key
    assert ex.inputs(nxt(ex))["btn_held_frames"][3]==2


def test_bad_finish_is_rejected_by_replay():
    ks = [a.ZERO]*15+[a.key(d,0,1) for d in (2,1,1)]+[a.key(4,2,1)]+[a.ZERO]*16
    rows,d = recording(ks,onsets={18:540},exchange=False)
    r,_ = roundtrip(rows,d)
    entries = list(r.labels)
    entries[17] = a.Label(("C",))
    with pytest.raises(ValueError,match="wrong skill finish"):
        list(a.validate_replay(rows,0,d,r._replace(labels=tuple(entries))))


def test_real_suffix_intervention_fixed_history(evidence):
    r = json.loads((evidence/"suffix-final.json").read_text(encoding="utf-8"))
    for k in ("before","parked"):
        assert r["counts"][k+".n"] == r["counts"][k+".fixed_equal"] > 0
    assert all(test["reinferred_equal"] for test in r["checks"] if test["identical_receipts"])


# ---- Task 02B ---------------------------------------------------------------

def prepare(ch, prior, motion, wait=1, face=1, **v):
    ex = a.Executor()
    frame = lambda: nxt(ex,ch,**{"me.face":face,**v})
    for d in prior:
        ex.step(frame(),(a.NONE,int(d),0,1))
    ex.step(frame(),(motion,))
    ex.step(frame())
    for _ in range(wait-1):
        ex.step(frame(),(a.WAIT,))
    return ex,frame()


@pytest.mark.parametrize("char",(5,18))
@pytest.mark.parametrize("face",(-1,1))
@pytest.mark.parametrize("intervening","5412")
@pytest.mark.parametrize("wait",(1,5,12))
def test_last_six_boundary_exact(char,face,intervening,wait):
    # Long hold isolates skill timing from the dash edge timer.
    for distance in (14,15):
        prior="6"*20+intervening*(distance-2-wait)
        ex,v = prepare(char,prior,"236",wait,face)
        q=ex.plan(v)
        assert a.WAIT in q.root.choices and a.DROP in q.root.choices
        assert q.clean_wait == int(distance==14)
        for name in ("B","C"):
            assert (name in q.root.choices)==(distance==15)
            if distance==14:
                with pytest.raises(ValueError):
                    ex.step(v,(name,))


@pytest.mark.parametrize("char",(5,18))
def test_hint_and_delay_are_not_the_same_as_ground_rule(char):
    ex = a.Executor()
    ex.step(nxt(ex,char),(a.NONE,6,0,1))
    assert ex.plan(nxt(ex,char)).clean_wait==1
    ex.step(nxt(ex,char),("236",))
    ex.step(nxt(ex,char))
    for delay in range(12,-1,-1):
        q=ex.plan(nxt(ex,char))
        assert q.clean_wait==delay
        assert ("B" in q.root.choices)==(delay==0)
        if delay:
            ex.step(nxt(ex,char),(a.WAIT,))
    # Static and actor-conditional logic do not add a cooldown to other chars.
    assert "C" in ex.plan(nxt(ex,0)).root.choices


@pytest.mark.parametrize("char",(5,18))
def test_time_of_recognition_and_air(char):
    ex,v=prepare(char,"6"+"2"*7,"236",1,**{"me.action":300,"can_cancel_now":True})
    assert ex.plan(v).clean_wait==5
    for hs in (4,5,6):
        now=p.ActorView({**v,"me.hitstop":hs})
        q=ex.plan(now)
        assert q.clean_wait==5 and ("B" in q.root.choices)==(hs>=5)
        assert a.DROP not in q.root.choices or q.edges or ex.state.prev.hitstop==0
    airborne=p.ActorView({**v,"me.action":9,"me.y":94.})
    assert ex.plan(airborne).clean_wait==5
    # Air 236 avoids a rival ground DP, but Youmu's own 236 becomes a shot.
    assert ("C" in ex.plan(airborne).root.choices)==(char==18)
    if char==18:
        early=p.ActorView({**v,"me.action":410,"me.frame":18,"can_cancel_now":False})
        assert "B" in ex.plan(early).root.choices
        late=p.ActorView({**early,"me.frame":19})
        assert "B" not in ex.plan(late).root.choices


@pytest.mark.parametrize("char",(5,18))
def test_dash_prefix_and_finish(char):
    for ds,blocked in (("65",True),("655",True),("665",True),("6"*14+"5",False),
                       ("66",False),("35",False),("6666333635",True)):
        ex=a.Executor()
        for d in ds:
            ex.step(nxt(ex,char),(a.NONE,int(d),0,1))
        assert ("623" not in ex.plan(nxt(ex,char)).root.choices)==blocked
        assert "623" in ex.plan(nxt(ex,char,**{"me.action":300})).root.choices
    for m,end,issued in (("236","66","666666665"),("214","44","455")):
        ex,v=prepare(char,issued,m)
        assert a.conflict(v,ex.state,"B").predicted==end
        assert not set(ex.plan(v).root.choices).intersection(("B","C"))
        assert ex.step(v,(a.DROP,4,0,1)).key==(-1,0,0)
    # A diagonal doesn't reset the horizontal axis timer.
    assert a._dash_before("44111452111","4")
    assert not a._dash_before("4444441114521111","4")


def test_character_priority_and_abandon_history():
    for char in (5,18):
        ex=a.Executor()
        ex.step(nxt(ex,char),("214",))
        ex.step(nxt(ex,char))
        ex.step(nxt(ex,char),(a.DROP,4,0,1))
        saved=ex.snapshot()
        for m in ("236","22"):
            ex.restore(saved)
            ex.step(nxt(ex,char),(m,))
            ex.step(nxt(ex,char))
            v=nxt(ex,char)
            assert ("B" in ex.plan(v).root.choices)==(char==18 and m=="236")
            assert a.DROP in ex.plan(v).root.choices
        ex,v=prepare(char,"236","214")
        assert ("B" in ex.plan(v).root.choices)==(char==5)
        ex,v=prepare(char,"623","22")
        assert a.conflict(v,ex.state,"C").predicted=="623"


def test_history_is_bounded_physical_and_replayable():
    ex,v=prepare(5,"5555555555555555555555556","236",5)
    before=ex.snapshot()
    assert len(before.history)==16 and before.history[-1]==a.key(3,0,1)
    assert ex.plan(v).clean_wait==8
    assert ex.plan(p.ActorView({**v,"opp.action":300,"me.hitstop":8})).clean_wait==8
    ex.step(v,(a.WAIT,))
    after=ex.snapshot()
    ticket,=ex.rewind(1)
    assert ex.state==before
    ex.replay_sent(v,ticket)
    assert ex.state==after


def test_charge_repress_is_a_real_key_not_an_implicit_clear():
    ex,v=prepare(18,"65552","236",1,**{"me.action":410,"me.frame":35,"can_cancel_now":True})
    assert "C" not in ex.plan(v).root.choices
    ex=a.Executor()
    for d,b in ((6,0),(5,0),(5,0),(5,0),(2,4)):
        ex.step(nxt(ex,18),(a.NONE,d,b,1))
    ex.step(nxt(ex,18),("236",))
    ex.step(nxt(ex,18))
    assert "C" in ex.plan(nxt(ex,18,**{"me.action":410,"me.frame":35})).root.choices


@pytest.mark.parametrize("motion",("236","623","214","22"))
def test_human_slow_abandon_waits_until_direction_exit(motion):
    f,mid,last = a.SKILL[motion]
    ks=[a.ZERO]*20+[a.key(d,0,1) for d in [f]*4+[mid]*3+[last]*2]
    ks+=[a.key(7,1,1)]+[a.ZERO]*22
    record,rows=roundtrip(*recording(ks))
    span,=record.accepted
    assert (span.first,span.s,span.p)==(20,20,29)
    assert rows[19][2].heads==(motion,) and not rows[20][2].heads
    assert all(rows[i][2].heads==(a.WAIT,) for i in range(21,28))
    assert rows[28][2].heads==(a.DROP,7,1,1)
    assert rows[28][2].key==ks[29]
    assert rows[28][0]["prefix"]==(f,mid)
    assert rows[29][0]["prefix"]==()
    assert rows[20][2].key!=ks[21]


@pytest.mark.parametrize("action",(0,5,56,150,161,201))
def test_never_turn_defense_or_walking_into_abandon(action):
    ks=[a.ZERO]*18+[a.key(d,0,1) for d in (2,2,2,1,1,4,4)]+[a.ZERO]*23
    r,rows=roundtrip(*recording(ks,onsets={i:action for i in range(len(ks))}))
    assert not r.accepted and not r.negatives
    assert [row[2].key for row in rows]==ks[1:]


def test_long_abandon_shift_does_not_move_drop():
    ks=[a.ZERO]*20+[a.key(d,0,1) for d in [2]*8+[1]*6+[4]*8]+[a.key(5,8,1)]+[a.ZERO]*23
    r,rows=roundtrip(*recording(ks))
    x,=r.accepted
    assert (x.first,x.s,x.p)==(20,28,42)
    assert rows[x.p-1][2].heads==(a.DROP,5,8,1)
    assert rows[x.p-1][0]["prefix_frames"]==14
    assert not r.rejected


def test_no_negative_if_a_button_edge_precedes_exit():
    ks=[a.ZERO]*20+[a.key(2,0,1),a.key(1,0,1)]+[a.key(4,0,1)]*26+[a.ZERO]*18
    ks[41]=a.key(4,4,1)
    r,trace=roundtrip(*recording(ks))
    assert not r.accepted and r.negatives[20][1]=="later_trigger"
    assert [z.key for _,_,z in trace]==ks[1:]

@pytest.mark.parametrize("ch",(5,18))
def test_02b_reference_negative_coverage_and_exact_exit(evidence,ch):
    import hashlib
    record = json.loads((evidence/"recordings.json").read_text(encoding="utf-8"))
    assert record["source"]==hashlib.sha256(Path(a.__file__).read_bytes()).hexdigest()
    den = 669 if ch==5 else 1179
    counts = Counter()
    for row in record["matches"][str(ch)]:
        n = Counter(row["counts"])
        taken = 0
        for first,s,p,m,status in row["negatives"]:
            assert p>s and s==max(first,p-1-a.max_wait(ch,m))
            counts[status]+=1
            if status=="accepted":
                taken+=1
        assert taken==n["abandon"] and n["abandon_exit_error"]==0
    assert sum(counts.values())==den
    assert counts["accepted"]*5>=4*den


@pytest.mark.parametrize("ch",(5,18))
def test_no_new_filtered_human_positives(evidence,ch):
    def identities(path):
        doc=json.loads(path.read_text(encoding="utf-8"))
        return {(r["match"],r["side"],p,e,k,m,b) for r in doc["matches"][str(ch)]
                for _,p,e,k,m,b,_ in r["skills"]}
    previous=identities(evidence.parent/"action-b/replay.json")
    assert len(previous)==(2976 if ch==5 else 2307)
    actual=identities(evidence/"recordings.json")
    exempt=_shot_first(evidence,ch)
    assert not (exempt&actual)
    assert previous-exempt==actual, (len(previous-exempt-actual),len(actual-previous))


def _shot_first(evidence,ch):
    # The only exemption authorized by 02D, fixed from 02C evidence
    # rather than inferred from whatever the current run didn't recover.
    seen=json.loads((evidence.parent/"action-c/audit-misses.json").read_text(encoding="utf-8"))["events"]
    exc={(r["match"],r["side"],r["p"],r["e"],r["action"],r["motion"],a.BC[r["button"]])
         for r in seen if r["character"]==ch and r["earlier"]=="shot_first"}
    assert len(exc)==(33 if ch==5 else 0)
    return exc


@pytest.mark.parametrize("ch",(5,18))
def test_no_large_action_holes(evidence,ch):
    from soku_ai.wire_cache import RawWireCache
    cache=RawWireCache(Path(__file__).resolve().parents[2]/"soku-ai/data/cache/shards_v3_raw")
    def identities(file):
        return {(v["match"],v["side"],p,e,action,m,b)
                for v in json.loads(file.read_text(encoding="utf-8"))["matches"][str(ch)]
                for _,p,e,action,m,b,_ in v["skills"]}
    prev=identities(evidence.parent/"action-b/replay.json")-_shot_first(evidence,ch)
    now=identities(evidence/"recordings.json")
    total,lost=Counter(),Counter()
    waking=0
    for item in prev:
        match,side,p,_,_,m,_=item
        offset=cache.shard_for(match)["frame_start"]
        before=int(cache.p_u16[offset+p-1,side,0])
        total[before,m]+=1
        lost[before,m]+=item not in now
        if 197<=before<=199 and m!="22":
            waking+=1
            assert item in now,item
    assert waking==(35 if ch==5 else 26)
    assert not {k:(lost[k],n) for k,n in total.items() if n>=2 and 5*lost[k]>=2*n}


def conflict_results(root,ch):
    import hashlib
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"]==hashlib.sha256(Path(a.__file__).read_bytes()).hexdigest()
    data=[]
    for lane in root.glob("lane-*.jsonl"):
        for line in lane.read_text(encoding="utf-8").splitlines():
            r=json.loads(line)
            if r["char"]==ch:
                data.append(r)
    assert len(data)==manifest["requested"][str(ch)]
    return data


@pytest.mark.parametrize("ch",(5,18))
def test_random_allowed_native_identity(evidence,ch):
    rows=conflict_results(evidence/"random-02d",ch)
    admitted=[r for r in rows if r["allowed"]]
    assert len(admitted)>=2000
    assert all(r["m"]==r["actual"] and r["lag"] is not None for r in admitted)
    assert {r["m"] for r in admitted}=={"236","214","22","623"}
    assert {r["button"] for r in admitted}=={"B","C"}
    assert all(r["world"][-1][2]==a.BC[r["button"]] for r in rows)
    assert all(0<=r["clean_wait"]<=15 for r in rows)
    for tag in ("walk","crouch","dash","jump","mix","drop","cancel"):
        assert any(r["tag"]==tag for r in admitted)
    for guard in (False,True):
        clips=[r for r in admitted if r["tag"]=="cancel" and r["guard"]==guard]
        assert any(r["finish"][2]>0 and r["lag"]>0 for r in clips)
        assert all(r["contact"] and (150<=r["contact"][1]<=166)==guard for r in clips)
    blocked=[r for r in rows if not r["prefix_ok"]]
    assert blocked and all([len(r["pre"]),200] in r["transitions"] for r in blocked)


@pytest.mark.parametrize("ch",(5,18))
def test_full_native_conflict_grid(evidence,ch):
    rows=conflict_results(evidence/"grid-02d",ch)
    for tag,n in (("held",240),("gap",252),("given_up",256)):
        cases=[r for r in rows if r["tag"]==tag]
        assert len(cases)==n
        assert all(not r["allowed"] or r["actual"]==r["m"] for r in cases)
    held=[r for r in rows if r["tag"]=="held" and r["m"]=="236" and set(r["pre"])=={"6"}]
    assert len(held)==12 and all(not r["allowed"] and r["actual"]=="623" for r in held)
    for r in rows:
        if r["tag"]=="gap" and r["pre"] in ("666666665","6666666655") and r["w"]==1:
            assert not r["allowed"] and [r["p"],200] in r["transitions"]
        if r["tag"]=="cancel" and "6" in r["pre"]:
            gap=r["p"]+r["lag"]-r["pre"].rfind("6")
            assert r["actual"]==("623" if gap<=14 else "236")
            assert r["allowed"]==(gap>=15)
    extra=[r for r in rows if r["tag"].startswith("random_")]
    assert all(not r["allowed"] or r["m"]==r["actual"] for r in extra)
    forced=[r for r in extra+conflict_results(evidence/"random-02d",ch)
            if r["prefix_ok"] and not r["allowed"]]
    assert len(forced)>=300
    assert all(r["world"][-1][2]==a.BC[r["button"]] for r in forced)

# ---- Task 02C ---------------------------------------------------------------

@pytest.mark.parametrize("ch,alt,available",[
    (5,0,()),(5,1,()),(5,2,("22",)),
    (18,0,("236","214","22")),(18,1,("623","214")),(18,2,("22","214")),
])
@pytest.mark.parametrize("level",(1,4))
def test_air_table_per_equipped_slot(ch,alt,available,level):
    for slot,m in a.SKILL_SLOT_MOTION[ch].items():
        # Change one slot at a time. Other slots keep their defaults.
        skills=bytearray([0]*4+[255]*12)
        skills[slot]=255
        skills[slot+4*alt]=level
        ex,v=prepare(ch,"",m,**{"me.y":180,"me.action":9,"me.skills":bytes(skills)})
        assert a.equipped_variant(v,m)==alt
        assert a.air_capable(v,m)==(m in available)
        assert set(ex.plan(v).root.choices)==({a.WAIT,a.DROP,"B","C"} if m in available
                                             else {a.WAIT,a.DROP})
        for missing in (None,bytes([255]*16)):
            assert not a.air_capable(p.ActorView({**v,"me.skills":missing}),m)


@pytest.mark.parametrize("ch,m",((5,"214"),(18,"623")))
@pytest.mark.parametrize("action",[6,7,8,9,71,180,181,202,203,208,209,210,211,212,
                                   214,306,309,404,414,416,500,561])
def test_no_air_shot_in_jumps_stun_dash_or_recovery(ch,m,action):
    ex,v=prepare(ch,"",m)
    for y in ((0,150) if action in (6,7,8,208,209,210,211,212) else (150,)):
        tick=p.ActorView({**v,"me.action":action,"me.y":y,"me.frame":3})
        assert a.conflict(tick,ex.state,"B").reason=="air_unavailable"
        assert ex.plan(tick).root.choices==(a.WAIT,a.DROP)
        for button in a.BC:
            with pytest.raises(ValueError):
                ex.step(tick,(button,))


def test_descent_is_not_itself_a_landing_guarantee():
    ex,v=prepare(5,"","22",**{"me.action":306,"me.frame":25,"me.y":11,"me.vy":-12})
    assert "B" in ex.plan(v).root.choices
    for fields in ({"me.y":30},{"me.action":9},{"me.frame":41},{"me.vy":1},{"can_cancel_now":True},
                   {"me.hitstop":4},{"me.action":202}):
        assert "C" not in ex.plan(p.ActorView({**v,**fields})).root.choices


@pytest.mark.parametrize("char",(5,18))
def test_direction_competition_and_own_expiry_use_release_clock(char):
    ex,v=prepare(char,"6"+"2"*7,"236")
    for act,finish in ((50,10),(150,9),(152,21)):
        for lag in (4,5):
            s=p.ActorView({**v,"me.action":act,"me.frame":finish-lag})
            assert a.recognition_window(s,a.cues(s))==(lag,lag)
            assert ("B" in ex.plan(s).root.choices)==(lag==5)
    for act in (70,180,199,302,501,550):
        s=p.ActorView({**v,"me.action":act})
        assert not set(ex.plan(s).root.choices).intersection(a.BC)
    # Hitting a different move is not the only failure: the chosen 2
    # must still exist when the button is consumed after hitstop.
    ex,v=prepare(char,"","214",10,**{"me.action":300,"can_cancel_now":True})
    for hs in (3,4):
        s=p.ActorView({**v,"me.hitstop":hs})
        decision=a.conflict(s,ex.state,"B")
        assert decision.reason==("" if hs==3 else "own_expired")
        assert ("C" in ex.plan(s).root.choices)==(hs==3)
    s=p.ActorView({**v,"me.action":180,"can_cancel_now":False})
    if char==5:
        assert a.conflict(s,ex.state,"B")==a.Resolution(None,"own_may_expire",4)
    else:
        assert "B" in ex.plan(s).root.choices


@pytest.mark.parametrize("char",(5,18))
def test_resource_and_no_pending_dash_through_recovery(char):
    ex,v=prepare(char,"","236",**{"me.action":200,"me.frame":5})
    for spirit in (6,60,70,110,128,170,199,200):
        state=p.ActorView({**v,"me.spirit":spirit})
        assert ("C" in ex.plan(state).root.choices)==(spirit>=200)
    ex,v=prepare(char,"656","623")
    for act in (180,300,521):
        s=p.ActorView({**v,"me.action":act})
        assert a.conflict(s,ex.state,"B").reason=="pending_66"
    ex,v=prepare(char,"45","214")
    for act in (201,203,400,560):
        s=p.ActorView({**v,"me.action":act,"me.y":0 if act!=203 else 280})
        assert "C" not in ex.plan(s).root.choices


def test_actor_side_only_and_unavailable_dp_does_not_win():
    ex,v=prepare(18,"6","236",**{"me.action":9,"me.y":190,"me.vy":-1})
    assert "B" in ex.plan(v).root.choices
    for act in (0,50,150,201,300,401,520,690):
        u=p.ActorView({**v,"opp.action":act,"opp.face":-1,"opp.x":400,
                       "opp.y":50,"opp.spirit":1,"opp.skills":None})
        assert ex.plan(u).signature()==ex.plan(v).signature()
    # Equip alt 1 DP without changing the 236 slot.
    levels=bytes([255,0,0,0,1]+[255]*11)
    s=p.ActorView({**v,"me.skills":levels})
    assert a.conflict(s,ex.state,"B").reason=="priority_623"


def test_stopped_body_and_blue_sky_no_circular_recast():
    ex,v=prepare(5,"","236",**{"me.action":500,"me.frame":36})
    assert a.conflict(v,ex.state,"B").reason=="body_stopped"
    s=p.ActorView({**v,"me.frame":37,"can_cancel_now":True})
    assert a.conflict(s,ex.state,"B").reason=="same_skill_chain"


def test_shift_keeps_real_first_beat_and_button_not_future_e():
    k=[a.ZERO]*18+[a.key(2,0,1)]*2+[a.key(1,0,1)]*12+[a.key(4,2,1)]+[a.ZERO]*9
    for e in (33,34):
        record,trace=roundtrip(*recording(k,onsets={e:540},exchange=False,stop={31:1}))
        span,=record.accepted
        assert record.expiry_shifts==((32,18,19),)
        assert (span.first,span.s,span.p,span.e)==(18,19,32,e)
        assert trace[17][2].key==trace[18][2].key==k[18]
        assert trace[18][2].heads==("214",) and trace[31][2].key==k[32]
    k[19]=a.key(1,0,1)
    record,trace=roundtrip(*recording(k,onsets={33:540},exchange=False,stop={31:1}))
    assert record.rejected[33]=="conflict_own_expired" and not record.expiry_shifts
    assert [step.key for _,_,step in trace]==k[1:]

def test_first_attack_edge_cannot_be_paid_back_by_later_success():
    from scripts.v15_action_probe import result24
    assert result24((9,1),[(1,404,0),(2,500,0)])==(1,404)
    assert result24((410,2),[(2,410,3),(4,410,0)])==(4,410)
    assert result24((150,0),[(1,0,0),(3,202,0),(7,540,0)])==(3,202)
    assert result24((500,0),[(5,500,1),(15,0,0)])==(None,None)


def test_air_calibration_all_versions_vs_replay(evidence):
    # The native calibration *forces* every proposal. Don't count which
    # commands an earlier mask admitted; score what the engine recognized.
    matrix=Counter()
    for path in (evidence/"air-table").glob("lane-*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row=json.loads(line)
            _,variant,level=row["loadout"].split(":")
            ch,m=row["char"],row["m"]
            in_air=row["tag"]!="ground"
            assert (row["finish"][3]>0)==in_air
            if not in_air or int(variant) in a.AIR_VARIANTS[ch][m]:
                assert row["actual"]==m and 500<=row["action"]<600
                assert (row["action"]-500)%20//5==int(variant)
            else:
                assert 400<=row["action"]<500
            matrix[ch,m,variant,level,row["button"],row["w"],row["tag"]]+=1
    assert len(matrix)==864 and set(matrix.values())=={1}
    windows=json.loads((evidence/"census.json").read_text(encoding="utf-8"))["windows"]
    assert len(windows)==5283
    for row in windows:
        if row["recognized"]["y"]>0:
            assert row["variant"] in a.AIR_VARIANTS[row["pressed"]["character"]][row["motion"]]


@pytest.mark.parametrize("directory,expected",[("default-final",5),("arena",2)])
def test_development_errors_blocked_by_final_mask(evidence,directory,expected):
    # Replay only the public fields and the physically emitted keys, never
    # the outcome or the actual (potentially result-gated) action.
    blocked=0
    for path in (evidence.parent/"action-c"/directory).glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            item=json.loads(line)
            if item["result"]!="wrong" or item["forced"] or item["window"]!=24:
                continue
            pre=item["pre"]
            fields={"me."+k:value for k,value in pre.items() if "me."+k in p.FIELD_CLOCKS}
            fields["me.skills"]=bytes(fields["me.skills"])
            fields["can_cancel_now"]=pre["cancel"]
            v=view(**fields)
            s=a.State(motion=item["m"],sent=item["sent"],facing=item["face"],
                      history=tuple(map(tuple,item["keys"])))
            assert not set(a.questions(v,s).root.choices).intersection(a.BC)
            blocked+=1
    assert blocked==expected


def _duel_receipts(folder,ch):
    import hashlib
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"]==hashlib.sha256(Path(a.__file__).read_bytes()).hexdigest()
    lanes=list(folder.glob(f"{ch}-*.jsonl"))
    assert len(lanes)==manifest["lanes"]//2
    guard_frames=0
    for path in lanes:
        lane=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        stats=Counter(lane["stats"])
        assert lane["seed"]==manifest["seed"]+317*int(path.stem.split("-")[1])
        assert stats["frames"]>=manifest["frames"]
        assert stats["ask.drop"]>0 and stats["foe_attack"]>0
        guard_frames+=stats["foe_guard"]
        count=Counter()
        for line in path.read_text(encoding="utf-8").splitlines():
            r=json.loads(line)
            assert r["pre"]["character"]==ch
            assert not r["reason"] or r["forced"]
            assert 1<=r["window"]<=24
            if manifest["loadout"]:
                index=4*manifest["loadout"]
                assert r["pre"]["skills"][index:index+4]==[1]*4
            # Score the first new qualifying action independently.
            before,seq=r["a"],r["seq"]
            actual=trigger=None
            for k,b,q in r["changes"]:
                assert 1<=k<=r["window"]
                if (b!=before or q<seq) and (400<=b<600 or 200<=b<=203):
                    actual,trigger=b,k
                    break
                before,seq=b,q
            assert (r["actual"],r["trigger"])==(actual,trigger)
            right=actual and a.SKILL_SLOT_MOTION[ch].get((actual-500)//20)==r["m"]
            assert r["result"]==("right" if right else "wrong" if actual else "none")
            kind="censored" if r["window"]<24 else "forced" if r["forced"] else "allowed"
            count[kind]+=1
            yield r
        assert all(count[k]==stats[k] for k in ("censored","allowed","forced"))
    # Guard is an outcome, not a scripted bot action. Check that the
    # opposing character actually guarded in the sample, not in every seed.
    assert guard_frames>=150


@pytest.mark.parametrize("ch",(5,18))
@pytest.mark.parametrize("part,minimum",[("fight-final",4000),("alt1-final",1000),("alt2-final",1000)])
def test_fight_no_wrong_move(evidence,ch,part,minimum):
    all_rows=list(_duel_receipts(evidence/part,ch))
    rows=[r for r in all_rows if r["window"]==24]
    assert len(rows)>=minimum and not any(r["forced"] for r in all_rows)
    assert set(r["m"] for r in rows)==set(a.SKILL_SLOT_MOTION[ch].values())
    if part=="fight-final":
        groups=Counter(r["group"] for r in rows)
        for key in ("free","mobility","hit","guard","tech","melee_other","melee_cancel","shot","skill"):
            assert groups[key]>=150,(key,groups)
        assert sum(r["y"]>0 for r in rows)>=150
        assert sum(r["y"]==0 for r in rows)>=150
        assert sum(200<=r["a"]<=203 for r in rows)>=150
    bad=[(r["t"],r["m"],r["actual"]) for r in all_rows if r["result"]=="wrong"]
    assert not bad


@pytest.mark.parametrize("ch",(5,18))
def test_denials_actually_forced_and_followed(evidence,ch):
    rows=[r for r in _duel_receipts(evidence/"forced-02d",ch) if r["forced"] and r["window"]==24]
    assert len(rows)>=300
    assert all(r["reason"] or r["face"]!=r["pre"]["face"] for r in rows)
    assert all(any(r["group"]==group for r in rows) for group in ("skill","hit","guard","mobility"))


def test_utsuho_2b_not_2c_release():
    # A buffered 214C on 2B f10 was recognized four ticks later as
    # 236C. Dating from the 2C cancel frame incorrectly aged the 2 out.
    ex,v=prepare(18,"222233366","214",face=-1,**{"me.action":402,"me.frame":10})
    assert a.recognition_window(v,a.cues(v))==(4,4)
    assert a.conflict(v,ex.state,"C")==a.Resolution("236","priority_236",4)
    assert not set(ex.plan(v).root.choices).intersection(a.BC)
    later=p.ActorView({**v,"me.action":412})
    assert a.recognition_window(later,a.cues(later))==(8,8)
    assert "C" in ex.plan(later).root.choices


@pytest.mark.parametrize("seq,y",[(2,.7),(2,20.1),(4,12.7)])
def test_low_flight_can_shoot_before_landing(seq,y):
    ex,v=prepare(5,"","22",**{"me.action":214,"me.y":y,"me.vy":-14.5,
                              "me.sequence":seq,"me.frame":5})
    assert a.conflict(v,ex.state,"B").reason=="air_unavailable"
    assert ex.plan(v).root.choices==(a.WAIT,a.DROP)


def test_brake_does_not_retrigger_old_dash_or_resurrect_pre_dash_prefix():
    for m,prior,w in (("623","656",12),("214","66",13)):
        ex,v=prepare(5,prior,m,w,**{"me.action":200,"me.frame":4})
        land=p.ActorView({**v,"me.action":204,"me.frame":0})
        assert a.conflict(land,ex.state,"B").reason=="brake_consumed"
    ex,v=prepare(5,"656555","214",7,**{"me.action":200,"me.frame":3})
    assert "B" in ex.plan(p.ActorView({**v,"me.action":204,"me.frame":0})).root.choices
    # Not all recovery is braking.
    assert a.conflict(p.ActorView({**v,"me.action":180}),ex.state,"C").reason=="pending_66"


def test_307_grounded_recovery_still_needs_final_tick():
    ex,v=prepare(5,"","22",13,**{"me.action":307,"me.sequence":1,"me.frame":16})
    assert a.conflict(v,ex.state,"B")==a.Resolution(None,"own_expired",1)
    assert "C" in ex.plan(p.ActorView({**v,"me.frame":17})).root.choices

# ---- Task 02D: wake clock, orientation receipts, and selective expiry --------

def wake_view(ex,ch,action,seq,frame,face=1,side=-1,**more):
    t=ex.state.tick+1
    return view(t,ch,**{"me.action":action,"me.sequence":seq,"me.frame":frame,
        "me.face":face,"me.x":620.,"tau":t-12,"age":12,
        "opp.x":620.+side*300,"opp.vx":0.,**more})


@pytest.mark.parametrize("ch,a0,seq,f,expected",[
    (5,197,3,7,1),(5,198,3,8,1),(5,199,0,20,-1),(5,199,0,21,1),
    (18,197,1,39,-1),(18,197,2,0,1),(18,198,1,34,-1),
    (18,199,0,14,-1),(18,199,0,15,1)])
def test_wake_key_frame_never_replaces_visible_body(ch,a0,seq,f,expected):
    ex=a.Executor(a.State(tick=40))
    v=wake_view(ex,ch,a0,seq,f)
    assert a.command_face(v,ex.plan(v).now)==expected
    assert ex.plan(v).now.face==1
    assert ex.step(v,("623",)).key==a.key(6,0,expected)
    ex=a.Executor(a.State(tick=40))
    assert ex.step(v,(a.NONE,6,0,1)).key==a.key(6,0,1)
    absent=p.ActorView({**v,"tau":-1,"opp.x":None})
    assert a.command_face(absent,a.cues(absent))==1
    assert a.command_face(p.ActorView({**v,"tau":v["t"]}),a.cues(v))==1


@pytest.mark.parametrize("ch,action,seq,fr,lag",[
    (5,197,3,8,0),(5,197,1,32,9),(5,199,0,18,6),
    (18,197,1,38,6),(18,198,2,2,2),(18,199,0,15,4)])
def test_wake_release_clock_competes_with_6_not_observation_time(ch,action,seq,fr,lag):
    ex=a.Executor(a.State(tick=40))
    v=wake_view(ex,ch,action,seq,fr,side=1)
    assert a.recognition_window(v,a.cues(v))==(lag,lag)
    for age in (14-lag,15-lag):
        before="6"*16+"2"*(age-3)
        ex2,_=prepare(ch,before,"236",1)
        state=wake_view(ex2,ch,action,seq,fr,side=1)
        r=a.conflict(state,ex2.state,"C")
        assert ("C" in ex2.plan(state).root.choices)==(age+lag>14),r


def test_utsuho_pre_turn_623_and_restore():
    ex=a.Executor(a.State(tick=70))
    keys=[]
    for i in range(10):
        v=wake_view(ex,18,197,1,30+i,face=-1,side=1,**{"me.vx":15.0})
        ans=("623",) if not i else () if i==1 else (a.WAIT,) if i<9 else ("C",)
        keys.append(ex.step(v,ans).key)
    assert a.issued_directions(keys,1)==(6,2,3)
    assert a.issued_directions(keys,-1)==(4,2,1)
    last=ex.snapshot()
    notes=ex.rewind(10)
    for i,note in enumerate(notes):
        v=wake_view(ex,18,197,1,30+i,face=-1,side=1,**{"me.vx":15.0})
        assert ex.replay_sent(v,note).key==keys[i]
    assert ex.snapshot()==last


def test_buffered_quarter_circle_is_not_a_bare_six():
    def run(prev):
        ex=a.Executor(a.State(tick=50))
        for k,x in enumerate("66522223666"):
            v=wake_view(ex,18,199,0,3+k,side=1)
            ex.step(v,(a.NONE,int(x),prev if k==10 else 0,1))
        for j in range(5):
            v=wake_view(ex,18,199,0,14+j,side=1)
            ex.step(v,("236",) if not j else () if j==1 else (a.WAIT,))
        return ex.plan(wake_view(ex,18,199,0,19,side=1)).root.choices
    assert "C" in run(4) and "B" not in run(4)
    assert set(run(0)).isdisjoint(a.BC)


@pytest.mark.parametrize("ch,act,seq,frame,cmd,wait,more",[
    (5,540,0,51,"22",7,{}),(5,541,0,59,"22",5,{}),(5,200,0,3,"623",6,{}),
    (18,306,0,21,"22",6,{"me.y":99.,"me.vy":-20.}),
    (18,220,2,5,"623",6,{"me.y":100.,"me.frame_flags":52}),
    (18,222,2,4,"623",9,{"me.y":190.,"me.frame_flags":52}),
    (18,306,0,28,"236",11,{"me.y":35.,"me.vy":-24.,"me.vx":-12.})])
def test_recovered_fight_windows(ch,act,seq,frame,cmd,wait,more):
    fixed={"me.action":act,"me.sequence":seq,"me.frame":frame,**more}
    if cmd=="623" and ch==18:
        fixed["me.skills"]=bytes([255,0,0,0,1]+[255]*11)
    if cmd=="236":
        fixed["me.skills"]=bytes([0,255,0,0,255,1]+[255]*10)
    ex,v=prepare(ch,"",cmd,wait)
    u=p.ActorView({**v,**fixed})
    assert set(ex.plan(u).root.choices).issuperset(a.BC)
    if act==306 and cmd=="236":
        assert not a.air_capable(u,cmd)
        assert "C" not in ex.plan(p.ActorView({**u,"me.y":100.})).root.choices


def test_certain_vs_possible_expiry_and_late_shot():
    ex,v=prepare(18,"","22",8)
    j=p.ActorView({**v,"me.action":306,"me.frame":20,"me.y":65.,"me.vy":-14.})
    assert "B" in ex.plan(j).root.choices
    stopped=p.ActorView({**j,"me.hitstop":6})
    assert a.conflict(stopped,ex.state,"B").reason=="own_expired"
    ex,v=prepare(18,"","22",13)
    j=p.ActorView({**v,"me.action":306,"me.y":36.,"me.frame":14,"me.vy":-15.})
    assert a.conflict(j,ex.state,"B").reason=="own_may_expire"
    assert "B" not in ex.plan(j).root.choices


def test_recognition_checks_e_minus_one_not_pressed_or_result_side():
    ks=[a.ZERO]*24+[a.key(6,0,1),a.key(2,0,1),a.key(3,4,1)]+[a.ZERO]*10
    frames,d=recording(ks,onsets={30:520},exchange=False)
    d.faces[30]=-1
    valid,_=roundtrip(frames,d)
    assert valid.accepted[0].motion=="623"
    d.faces[29]=-1
    bad,_=roundtrip(frames,d)
    assert not bad.accepted and bad.rejected[30]=="recognition_direction"
    with pytest.raises(ValueError,match="wrong skill finish"):
        list(a.validate_replay(frames,0,d,valid))


def test_isolation_after_tau(evidence):
    import hashlib
    proof=json.loads((evidence/"isolation-final.json").read_text(encoding="utf-8"))
    assert proof["source"]==hashlib.sha256(Path(a.__file__).read_bytes()).hexdigest()
    assert all(r["changed"]==r["age"]>0 and r["view"] and r["mask"] for r in proof["rows"])
    assert sum(197<=r["a"]<=199 for r in proof["rows"])>=61


def test_native_wake_timing_controls(evidence):
    def slurp(name):
        for f in (evidence/name).glob("*.jsonl"):
            yield from map(json.loads,f.read_text(encoding="utf-8").splitlines())
    cnt=Counter()
    for r in slurp("turn-controls"):
        if r["window"]<24 or not r["trigger"]:
            continue
        i=r["origin"]+r["trigger"]
        old=r["track"][i-1][3]
        new=r["track"][i][3]
        if r["a"]==197:
            assert (r["face0"]*(-1 if r["inverted"] else 1)==old)==(r["result"]=="right")
            cnt["same" if old!=new else "prior" if old!=r["face0"] else "other"]+=1
    assert cnt["same"]>0 and cnt["prior"]>0
    counts=Counter((r["variant"],r["got"])for r in slurp("wake-double"))
    assert counts=={(0,"236"):24,(1,"236"):24,(2,"623"):24,(3,"623"):24}


@pytest.mark.parametrize("ch",(5,18))
def test_wake_fights(evidence,ch):
    import hashlib
    folder=evidence/"wake-final"
    meta=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    assert meta["source"]==hashlib.sha256(Path(a.__file__).read_bytes()).hexdigest()
    assert not meta["force"]
    rows=[r for path in folder.glob(f"{ch}-*.jsonl")
          for r in map(json.loads,path.read_text(encoding="utf-8").splitlines()) if r["window"]==24]
    assert all(not r["forced"] and not r["calibration"] and not r["reason"] for r in rows)
    assert len(rows)>=600 and {r["a"] for r in rows}=={197,198,199}
    assert sum(abs(r["visible_x"]-r["public_x"])<=60 for r in rows)>=200
    assert {"press","jump","still"}.issubset({r["mode"] for r in rows})
    cross=turned=jump=0
    for r in rows:
        assert r["track"][r["origin"]-r["view_t"]+r["tau"]][6]==r["visible_x"]
        lead=r["lead"]+r["track"][r["origin"]+1:r["origin"]+1+(r["trigger"] or 24)]
        sign=lambda sample:sample[6]-sample[4]
        cross+=sign(lead[0])*sign(lead[-1])<0
        turned+=r["seen_face"]!=lead[-1][3]
        jump+=any(sign(x)*sign(y)<=0 and min(x[7],y[7])>0 for x,y in zip(lead,lead[1:]))
    assert cross>=100 and turned>=100 and jump>=100,(cross,turned,jump)
    assert not [r["t"] for r in rows if r["result"]=="wrong"]


def test_all_labels_really_issue_the_motion(evidence):
    from itertools import groupby
    record=json.loads((evidence/"recordings.json").read_text(encoding="utf-8"))
    special={}
    for ch,items in record["matches"].items():
        for v in items:
            for skill,physical in zip(v["skills"],v["issued"],strict=True):
                s,p0,e,_,m,b,_=skill
                p1,e1,press,face,after,seq=physical
                assert (p1,e1,len(seq))==(p0,e,p0-s+1)
                assert seq[-1][2]==b and all(k[2]==0 for k in seq[:-1])
                edges=tuple(k for k,_ in groupby(5+x*face-3*y for x,y,_ in seq))
                assert edges==a.SKILL[m]
                if (v["match"],p0) in (("1285437",6076),("1435505",16300)):
                    special[v["match"]]=(press,face,after,edges)
    assert special==dict.fromkeys(("1285437","1435505"),(-1,1,1,(6,2,3)))

def test_wake_crossing_with_delayed_velocity_is_not_a_guaranteed_flip():
    ex=a.Executor(a.State(tick=40))
    for fr in (7,8,9):
        v=wake_view(ex,18,199,0,fr,side=1,**{"opp.x":735.+8*(9-fr),"opp.vx":8.})
        if fr<9:
            ex.step(v,("214",) if fr==7 else ())
    # Opponent still to the right in the delayed sample, but moving
    # toward us fast enough to pass us before the turn.
    assert a.conflict(v,ex.state,"C").reason=="turn_closing"
    steady=p.ActorView({**v,"opp.vx":0.})
    assert "C" in ex.plan(steady).root.choices
    assert "B" in ex.plan(p.ActorView({**v,"me.frame":15})).root.choices


@pytest.mark.parametrize("action,fr,wait,cmd",[(561,5,11,"214"),(560,6,11,"214"),
                                               (560,3,8,"236"),(561,1,6,"22")])
def test_utsuho_skill_recovery_still_has_late_shot_risk(action,fr,wait,cmd):
    ex,v=prepare(18,"",cmd,wait)
    sample=p.ActorView({**v,"me.action":action,"me.sequence":3,"me.frame":fr,"me.y":270.})
    assert a.conflict(sample,ex.state,"C").reason=="own_may_expire"
    assert set(ex.plan(sample).root.choices)=={a.WAIT,a.DROP}


def test_long_bare_dash_not_forward_d_and_recovery_not_linked():
    ex,v=prepare(5,"25","623",13)
    v=p.ActorView({**v,"me.action":200,"me.sequence":1,"me.frame":3})
    assert a.conflict(v,ex.state,"B").reason=="dash_consumed"
    ex=a.Executor()
    for _ in range(2):
        ex.step(nxt(ex),(a.NONE,6,8,1))
    ex.step(nxt(ex),("623",))
    ex.step(nxt(ex))
    for _ in range(12):
        ex.step(nxt(ex),(a.WAIT,))
    assert "C" in ex.plan(v).root.choices
    ex,v=prepare(5,"66662542555522","214")
    v=p.ActorView({**v,"me.action":404,"me.sequence":1,"me.frame":19,
                   "me.frame_flags":33,"can_cancel_now":True})
    assert a.conflict(v,ex.state,"B").reason=="dash_44"


def test_new_body_and_button_masks_do_not_see_immediate_state():
    # Counterfactuals here use real sensor history, not two identical
    # ActorView dictionaries. The two histories differ strictly after tau.
    streams=(p.PerceptionV15(),p.PerceptionV15())
    agents=(a.Executor(),a.Executor())
    for t in range(30):
        for side,(ob,ex) in enumerate(zip(streams,agents,strict=True)):
            hidden=side and t>17
            op=w.Fighter(character=5,action=304 if hidden else 0,
                         x=930 if hidden else 172,vx=-17 if hidden else 0,face=-1)
            own=w.Fighter(character=18,x=668,face=1,action=197,sequence=1)
            frame=w.Frame(t+1,21,(own,op),match_state=2)
            ext=w.Ext(t+1,players=(w.ExtFighter(frame=t+10),w.ExtFighter()))
            v=ex.inputs(ob.step(frame,ext,sent=(ex.state.last,a.ZERO)))
            if t==29:
                assert v["tau"]==17
                assert v["opp.x"]==172
                continue
            ex.step(v,NEUTRAL if t<27 else ("623",) if t==27 else ())
    x,y=(ex.inputs(ob.view()) for ob,ex in zip(streams,agents,strict=True))
    assert x.bits()==y.bits()
    assert agents[0].plan(x).signature()==agents[1].plan(y).signature()
    assert agents[0].step(x,("B",)).key==agents[1].step(y,("B",)).key==(-1,1,2)


def test_new_66_inside_braking_and_post_plunge_competitor():
    ex,v=prepare(5,"3255555551656","214",2,**{"me.action":204,"me.frame":29})
    assert a.conflict(v,ex.state,"B").reason=="pending_66"
    # Alt2 22 can be cast in air. A 236 completed earlier is ground
    # only, but can still win once j2A reaches the floor.
    ex,v=prepare(5,"555222223336","22",3,face=-1)
    v=p.ActorView({**v,"me.action":308,"me.frame":12,"me.y":30.5,
                   "me.skills":bytes([255]*8+[1]*4+[255]*4)})
    assert a.air_capable(v,"22") and not a.air_capable(v,"236")
    assert a.conflict(v,ex.state,"B").reason=="priority_236"

# 03A part 0. Do not change either sign of the boundary without checking
# the actual positive recordings as well as the counterexamples.
@pytest.mark.parametrize("fr,y,vy,cmd,button", [
    (37,5.6,-16.0,"623","B"), (37,6.4,-15.2,"22","C"),
    (38,5.6,-15.2,"623","B")])
def test_03a_terminal_ja_is_not_a_floor_lock(fr,y,vy,cmd,button):
    ex,v=prepare(5,"",cmd,**{"me.action":306,"me.frame":fr,"me.y":y,"me.vy":vy})
    assert button not in ex.plan(v).root.choices
    assert "B" in ex.plan(p.ActorView({**v,"me.frame":36})).root.choices


@pytest.mark.parametrize("move",(208,209,210))
@pytest.mark.parametrize("seq,frame,wait",[(0,4,1),(1,0,2)])
def test_03a_early_hj_214c(move,seq,frame,wait):
    ex,v=prepare(18,"","214",wait)
    u=p.ActorView({**v,"me.action":move,"me.sequence":seq,"me.frame":frame,"me.y":16.*seq})
    assert ex.plan(u).root.choices==(a.WAIT,"B",a.DROP)
    assert "C" in ex.plan(p.ActorView({**u,"me.sequence":1,"me.frame":1,"me.y":32.})).root.choices


def test_03a_no_new_missing_from_02d(evidence):
    def events(file):
        data=json.loads(file.read_text(encoding="utf-8"))
        return {(ch,r["match"],r["side"],*x[1:6]) for ch,rv in data["matches"].items()
                for r in rv for x in r["skills"]}
    before=events(evidence.parent/"action-d/recordings.json")
    assert len(before)==5210
    assert not before-events(evidence/"recordings.json")










