"""V15 03A. Offline lockstep and corpus receipts. No training or live I/O.

Controls are separate cold matches; p1 and p2 actions are not patched.
After the initial Trial marker only documented physical inputs are sent.
See also --mode replay (no game) and --mode check (read-only comparison).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"python"),str(ROOT/"scripts")]
import v15_leak_scan as sensor
from soku_ai import protocol as wire
from soku_ai.skill_table import SKILL_SLOT_MOTION,skill_slot
from soku_ai.v15_action import AIR_VARIANTS, SKILL, key
from soku_ai.trial_l5_native import tick, IMMUTABLE, DLL

ZERO=(0,0,0)
SPOTS={4:4,11:0,12:0,17:1}
BASE={300:(5,1),301:(5,1),302:(6,1),303:(2,1),304:(3,1),305:(6,1),
      306:(5,1),307:(6,1),308:(2,1),309:(8,1),310:(2,1),311:(2,1),
      320:(5,1),321:(5,1),322:(5,1),323:(5,1),330:(4,1),
      400:(5,2),401:(6,2),402:(2,2),403:(3,2),404:(5,2),405:(6,2),406:(2,2),
      408:(6,2),409:(4,2),410:(5,4),411:(6,4),412:(2,4),413:(4,4),
      414:(5,4),415:(6,4),416:(2,4),418:(6,4)}
AIR_NORMAL={306,307,308,309,310,404,405,406,409,414,415,416}
DASH_NORMAL={305,408,418}
POSES=("stand","crouch","air")


def save(p,document):
    with p.open("x",encoding="utf-8") as f:
        json.dump(document,f,ensure_ascii=False,allow_nan=False,indent=1)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def stance(block):
    if 150<=block<=153 or 159<=block<=162:
        return "stand"
    if 154<=block<=157 or 163<=block<=166:
        return "crouch"
    if block==158:
        return "air"
    return None


def skill_cases():
    for ch in (5,18):
        for slot,m in SKILL_SLOT_MOTION[ch].items():
            for alt in range(3):
                for lv in (int(bool(alt)),4):
                    for air in (False,True):
                        if air and alt not in AIR_VARIANTS[ch][m]:
                            continue
                        for button in (2,4):
                            yield dict(ch=ch,slot=slot,m=m,alt=alt,lv=lv,air=air,button=button,
                                       want=500+slot*20+alt*5+air*2+int(button==4))
    for ch,slot in SPOTS.items():
        for lv in range(5):
            yield dict(ch=ch,slot=slot,m=SKILL_SLOT_MOTION[ch][slot],alt=0,lv=lv,air=False,
                       button=2,want=500+slot*20)


def normal_cases():
    for ch in (5,18):
        # Include aliases even if there is no independent input for them.
        for move,(d,b) in BASE.items():
            if (ch==18 and move in (311,323,413)) or (ch==5 and move in (310,403,409)):
                continue
            charge=move in (302,304) or (move==301 and ch==18)
            for held in range(1+charge):
                yield dict(ch=ch,want=move,d=d,button=b,held=bool(held),air=move in AIR_NORMAL)


def cases(kind):
    if kind=="steer":
        # Cross-check Aya's explicit CV1 steering on individual public
        # phases. Perturb only that sequence, never an earlier one.
        for seq in [None,*range(10)]:
            for d in ((5,5) if seq is None else (1,2,3,4,6,7,8,9)):
                yield dict(ch=11,card=206,want=606,air=False,button=32,
                           mode="steer",steer=d,stage=seq,length=840)
        return
    if kind=="angles":
        # Additional reach tests; originals stay in the comparison.
        for j in normal_cases():
            c,a=j["ch"],j["want"]
            profile={
                (5,305):(235,60,3),(5,306):(71,155,2),(5,308):(75,90,9),
                (5,309):(61,304,6),(5,402):(192,150,3),(5,416):(189,140,8),
                (5,415):(189,145,8),(5,412):(230,137,3),(18,301):(192,50,3),
                (18,306):(140,161,2),(18,309):(98,353,4),(18,402):(134,365,3),
                (18,400):(263,74,3),(18,401):(302,77,3),(18,404):(363,180,4),
                (18,405):(355,180,4),(18,411):(166,85,3),(18,412):(196,141,3),
                (18,415):(325,142,5),(18,414):(299,142,5)
            }.get((c,a))
            if profile:
                gap,oy,lift=profile
                for mode in POSES:
                    yield dict(j,mode=mode,gap=gap,oy=oy if mode=="air" else 0,lift=lift)
        for j in skill_cases():
            c,a=j["ch"],j["want"]
            if j["lv"]>1:continue
            gap={(5,540):196,(5,541):203,(5,545):225,(5,546):224,(5,550):241,(5,551):393,
                (5,560):139,(5,561):175,(18,560):332,(18,561):334,(18,562):337,(18,563):336,
                (18,522):212,(18,523):211,(18,525):148}.get((c,a))
            if gap:
                for mode in POSES:
                    yield dict(j,mode=mode,gap=gap,oy=107 if mode=="air" else 0)
        return
    if kind=="counter-time":
        for j in cases("counter"):
            if j["source"]=="control" or j['ch']==13:continue
            spell="card" in j
            if j["source"]=="strike":
                for delay in ((38,42,47,52) if spell else (0,2,5,11)):
                    yield dict(j,response=delay)
            else:
                for delay in ((32,39,43) if spell else (0,4)):
                    for gap in (95,150,210):
                        yield dict(j,response=delay,gap=gap)
        return
    if kind=="survey":
        # Pack all slots of a character; the two focal characters
        # already have individual low/max-level probes.
        for lv in (0,4,1,2,3):
            for alt in range(3):
                if alt and lv==0:continue
                for ch in range(20):
                    if ch in (5,18) and lv in (int(bool(alt)),4):continue
                    yield dict(ch=ch,lv=lv,alt=alt,mode="survey",want=0)
        return
    if kind=="normal-data":
        for j in normal_cases():
            # Whiffs or a body-only normal string with a stationary target.
            yield dict(j,mode="open" if j["want"] in range(320,324) else "empty",
                       gap=149 if j["want"]==301 else 54)
        return
    if kind in ("range-data","range-check"):
        # Distances are controlled conditions, not move labels. Keep the
        # original near misses and score this identical second pair separately.
        for j in skill_cases():
            ch,a=j["ch"],j["want"]
            gap={5:{506:220,510:270,550:300,551:340},
                 18:{526:380,545:300,546:500,561:300},
                 12:{500:320}}.get(ch,{}).get(a)
            if gap:
                for mode in ("open","stand"):
                    yield dict(j,mode=mode,gap=gap)
            if ch==12 or (ch==18 and a in (561,562) and j["lv"]==4):
                yield dict(j,mode="empty",far_x=557)
            if ch==18 and 550<=a<=553:
                yield dict(j,mode="empty",length=3000)
        return
    if kind=="guard-extra":
        for j in normal_cases():
            c,a=j["ch"],j["want"]
            if a not in (301,302,303,305,306,307,308,309,310,311,320,321,322,323,402,408,410,411,412,414,415,416):
                continue
            if a==310 and c!=18:continue
            for mode in POSES:
                gap=(148 if c==18 else 116) if a in (301,311) else 124 if a==305 else 45
                yield dict(j,mode=mode,gap=gap,oy=(105 if j["air"] else 14) if mode=="air" else 0,
                           x=1150 if 320<=a<=323 else 500,lift=5 if a==310 else 1)
        for j in skill_cases():
            if j["ch"] not in AIR_VARIANTS or j["lv"]>1:continue
            gap={5:{506:220,510:280,550:300,551:350},18:{526:380,545:300,546:500,561:300}}.get(j["ch"],{}).get(j["want"])
            if gap:
                for mode in POSES:
                    yield dict(j,mode=mode,gap=gap,oy=90 if mode=="air" else 0)
        return
    for job in skill_cases():
        if kind=="pilot":
            if job["lv"]!=int(bool(job["alt"])) or job["button"]!=2:
                continue
            if job["ch"] in (5,18) and (job["alt"] or job["air"]):
                continue
            for mode in ("empty","open","stand"):
                yield dict(**job,mode=mode)
        elif kind in ("calibrate","repeat"):
            for mode in ("empty","open","stand"):
                yield dict(**job,mode=mode)
        elif kind=="defense" and job["ch"] in (5,18) and job["lv"]<2:
            for mode in ("crouch","air"):
                yield dict(**job,mode=mode)
        elif kind in ("levels","level-hits") and job["ch"] in (5,18) and job["lv"]==4:
            for lv in range(1+int(bool(job["alt"])),4):
                for mode in (("open","stand") if kind=="level-hits" else ("empty","open","stand")):
                    yield dict(job,lv=lv,mode=mode)
    if kind=="defense":
        for job in normal_cases():
            for mode in POSES:
                yield dict(**job,mode=mode)
    elif kind=="effects":
        for ch,ids in ((5,(202,205,206,207,212)),(18,(203,204,205,206,211,212,214))):
            for cid in ids:
                for rep in range(2):
                    yield dict(ch=ch,card=cid,want=400+cid,air=False,button=32,mode="effect",rep=rep)
    elif kind=="counter":
        for ch,slot,alt in ((0,2,2),(2,3,1),(5,1,2),(13,1,0)):
            for btn in (2,4):
                for source in ("control","strike","shot"):
                    yield dict(ch=ch,slot=slot,m=SKILL_SLOT_MOTION[ch][slot],alt=alt,
                        lv=int(bool(alt)),air=False,button=btn,want=500+20*slot+5*alt+int(btn==4),
                        mode="counter",source=source)
        for source in ("control","strike","shot"):
            yield dict(ch=5,card=208,want=608,air=False,button=32,mode="counter",source=source)


def prepare(job,folder):
    ch=job["ch"]
    k=len(SKILL_SLOT_MOTION[ch])
    skills=[0]*k+[255]*(16-k)
    if job["mode"]=="survey":
        skills=[255]*16
        skills[k*job["alt"]:k*(job["alt"]+1)]=[job["lv"]]*k
    if "slot" in job:
        skills[job["slot"]]=255
        skills[job["slot"]+k*job["alt"]]=job["lv"]
    mode=job["mode"]
    d=1 if ch==0 else 0
    gap=job.get("gap",110 if job["want"] in (301,311) else
                154 if job["want"] in DASH_NORMAL else 57)
    ox=500+gap
    oy=50 if mode=="air" else 0
    if mode in ("empty","effect","survey"):
        ox,oy=job.get("far_x",1170),960
    p1x=job.get("x",500)
    if p1x!=500 and mode not in ("empty","effect"):
        ox=p1x+gap
    oy=job.get("oy",oy)
    hand=[job["card"]]+[0]*4 if "card" in job else []
    setup=[1,ch,d,6,21,int(mode=="crouch"),0,0,0,1,1,p1x,ox,oy,len(hand),*hand,*skills]
    marker=folder/"l5-ready.txt"
    marker.unlink(missing_ok=True)
    (folder/"l5-state.txt").write_text(" ".join(map(str,setup))+"\n",encoding="ascii")
    return d,marker,bytes(skills),hand


def inputs(job):
    air=job["air"]
    p=job["want"]
    if air:
        yield from [(0,-1,0)]*4
        yield from [ZERO]*job.get("lift",3)
    if "m" in job:
        u,v,w=SKILL[job["m"]]
        yield key(u,0,1)
        yield key(v,0,1)
        yield key(w,job["button"],1)
    elif "card" in job:
        yield 0,0,32
    else:
        if p in DASH_NORMAL:
            yield from [(1,0,0),ZERO]+[(1,0,0)]*6
        if 320<=p<=323:
            for _ in range(65):
                yield 0,0,1
                yield 0,0,0
            return
        yield from [key(job["d"],job["button"],1)]*(50 if job.get("held") or p==310 else 1)


def _defense(mode,who):
    if mode in POSES:
        return (-who.face,int(mode=="crouch"),0)
    return ZERO


def physical(job,base,lane):
    from soku_ai.env import HeadlessBattleEnv
    import psutil
    d,marker,levels,hand=prepare(job,base/f"runtime_headless_worker{lane}")
    deck=((job["card"],)*4+tuple(i for i in range(4) for _ in range(4))) if hand else None
    env=HeadlessBattleEnv("selfplay",worker=lane,port=26330+lane,p1_char=job["ch"],
                          p2_char=d,delay=0,delay_min=0,ext=True,p1_deck=deck)
    try:
        env.reset()
        psutil.Process(env.proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        for _ in range(880):
            if marker.exists():
                break
            tick(env,ZERO)
        if not marker.exists() or int(marker.read_text().split()[0])!=env.current.seq:
            raise ValueError("Trial marker")
        f,e=env.current,env.current_ext
        if e.players[0].skills!=levels or f.weather!=21 or (hand and list(f.players[0].cards)!=hand):
            raise ValueError("initial state")
        mode=job["mode"]
        guard=mode in POSES
        for _ in range(20):
            f,e=tick(env,ZERO,_defense(mode,f.players[1]))
        start=dict(x=f.players[0].x,opp_x=f.players[1].x,y=f.players[1].y,
                   opp=f.players[1].action,skills=list(levels))
        old={(o.id,o.action) for o in e.objects[0]}
        program=list(inputs(job))
        target=job["want"]
        actual=None
        frames=[]
        objects={}
        interactions=[]
        touched=False
        tail=[]
        for i in range(job.get("length",2400 if mode=="effect" else 460)):
            k1=program[i] if i<len(program) else ZERO
            if (actual is not None and mode=="steer" and f.players[0].action==target
                    and f.players[0].sequence==job["stage"]):
                k1=key(job["steer"],0,f.players[0].face)
            if actual is not None and (320<=target<=323 or job.get("held") and i>66):
                k1=ZERO
            k2=_defense(mode,f.players[1])
            if mode=="counter":
                # Attack only after startup. Read-only observations of
                # real contact are needed in addition to an invulnerability bit.
                dly=job.get("response",8 if job.get("source")=="strike" else 0)
                if i==len(program)-1+dly:
                    k2=(0,0,{"control":0,"strike":1,"shot":2}[job["source"]])
            prev=f
            f,e=tick(env,k1,k2)
            me,opp=f.players
            obs,defender=e.players
            if (me.kx,me.ky,me.buttons)!=k1:
                raise RuntimeError("wire echo")
            if actual is None:
                if "m" in job and 500<=me.action<600 and i>=len(program)-1:
                    actual=me.action
                elif "card" in job and 600<=me.action<690:
                    actual=me.action
                elif "m" not in job and "card" not in job and me.action==target:
                    actual=target
                elif i>len(program)+60:
                    break
                if actual is None:
                    continue
                origin=me.x
                origin_y=me.y
                face=me.face
                onset=i
                old={(o.id,o.action) for o in e.objects[0] if (o.id,o.action) in old}
            fid=len(frames)
            if mode=="effect" and job["ch"]==5 and obs.tail_len>=74:
                import struct
                value=struct.unpack_from("<h",obs.tail,0x8d6-0x890)[0]
                if not tail or value!=tail[-1][1]:
                    tail.append([fid,value])
            current=[]
            for obj in e.objects[0]:
                identity=obj.id,obj.action
                if identity in old:
                    # A persistent half-ghost (899) may be armed by 22
                    # even though its object identity predates the cast.
                    if not obj.n_attack:
                        continue
                    old.remove(identity)
                info=objects.setdefault(identity,dict(id=len(objects),a=obj.action,start=fid,
                    start_seq=me.sequence,active=[],contacts=[],stop=fid))
                if fid>info["stop"]+1:
                    # An address can be reused. Split non-contiguous lifetimes.
                    objects[(obj.id,obj.action,-len(objects))]=info
                    info=objects[identity]=dict(id=len(objects),a=obj.action,start=fid,
                        start_seq=me.sequence,active=[],contacts=[],stop=fid)
                info["stop"]=fid
                if obj.n_attack:
                    info["active"].append([fid,obj.attack_flags,obj.collision_limit])
                    if job.get("object_pose"):
                        info.setdefault("poses",{})[str(fid)]=[obj.sequence,obj.pose]
                    for left,top,right,bottom in obj.attack[:obj.n_attack]:
                        extent=(max((left-origin)*face,(right-origin)*face),
                                -top-origin_y,bottom+origin_y)
                        if "reach" in info:
                            extent=tuple(map(max,info["reach"],extent))
                        info["reach"]=extent
                if obj.collision_type in (1,2,7):
                    current.append([obj.action, obj.attack_flags,obj.collision_type])
                    if not info["contacts"] or info["contacts"][-1][1]!=obj.collision_type:
                        info["contacts"].append([fid,obj.collision_type])
            before=prev.players[1]
            if (opp.hp!=before.hp or opp.spirit!=before.spirit or
                    (50<=opp.action<=166 and opp.action!=before.action)):
                if opp.hp<before.hp or opp.spirit<before.spirit or stance(opp.action):
                    interactions.append([fid,opp.action,opp.hp-before.hp,opp.spirit-before.spirit,
                                         me.action,me.sequence,obs.attack_flags,obs.n_attack,current])
                if 50<=opp.action<=166 or opp.hp<before.hp:
                    touched=True
            frames.append([me.action,me.sequence,me.pose,obs.frame,obs.frame_flags,obs.attack_flags,
                           obs.n_attack,obs.hitstop,me.hp,me.hits,me.damage,opp.action,opp.hp,opp.spirit,
                           opp.max_spirit,round((me.x-origin)*face,3),round(me.y,3),
                           [list(b) for b in obs.attack[:obs.n_attack]]])
            if f.match_state!=2:
                break
            if (mode!="effect" and fid>=155 and me.action<300 and
                    not any(o["stop"]==fid for o in objects.values()) and
                    not 50<=opp.action<=166):
                break
        ok=bool(actual is not None and ("m" not in job or
                (actual-500)//5==(target-500)//5) and
                ("card" not in job or actual in (target,target+50)))
        return dict(case=job,ok=ok,start=start,actual=actual,program=program,
                    origin=[origin,origin_y,face] if actual is not None else None,
                    trigger=onset if actual is not None else None,frames=frames,objects=list(objects.values()),
                    contacts=interactions,tail=tail,contact=touched,end=f.match_state)
    finally:
        env.close(abandon=True)


def warm_survey(job,base,lane):
    """One cold Trial per loadout. Each slot/button is then actually
    issued. A missed command never proves that the other pose is illegal.
    This run cannot establish damage: the target is parked far above P1.
    """
    from soku_ai.env import HeadlessBattleEnv
    import psutil
    ch,lv,alt=job["ch"],job["lv"],job["alt"]
    folder=base/f"runtime_headless_worker{lane}"
    enemy,marker,levels,_=prepare(job,folder)
    env=HeadlessBattleEnv("selfplay",worker=lane,port=26330+lane,p1_char=ch,
                          p2_char=enemy,delay=0,delay_min=0,ext=True)
    events=[]
    try:
        env.reset()
        psutil.Process(env.proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        for _ in range(880):
            if marker.exists():break
            tick(env,ZERO)
        if (not marker.exists() or int(marker.read_text().split()[0])!=env.current.seq
                or env.current_ext.players[0].skills!=levels):
            raise RuntimeError("bad survey setup")
        f,e=env.current,env.current_ext
        rest=job.get("pending")
        for air in ((False,True) if not rest else (True,False)):
            slots=list(SKILL_SLOT_MOTION[ch].items())
            for slot,m in (slots if not rest else reversed(slots)):
                for btn in (2,4):
                    if rest and [slot,btn,air] not in rest:
                        continue
                    j=dict(ch=ch,slot=slot,m=m,alt=alt,lv=lv,air=air,button=btn,
                           want=500+slot*20+alt*5+air*2+int(btn==4),mode="empty")
                    calm=0
                    for _ in range(490):
                        p=f.players[0]
                        if f.match_state!=2 or f.players[1].hp!=10000:
                            return dict(case=job,events=events,stop="target_changed")
                        steer=1 if p.x<410 else -1 if p.x>685 else 0
                        calm=calm+1 if (not steer and p.action<=3 and not p.y and p.spirit>=600
                           and p.face==1 and e.players[0].skills==levels) else 0
                        if calm>=24:break
                        f,e=tick(env,(steer,0,0),ZERO)
                    if calm<24:
                        events.append(dict(case=j,ok=False,actual=None,reason="not_neutral"))
                        continue
                    old={o.id for o in e.objects[0]}
                    program=list(inputs(j))
                    frames=[]
                    born={}
                    found=None
                    y0=None
                    at=None
                    for i in range(250):
                        k=program[i] if i<len(program) else ZERO
                        if i==len(program)-1:y0=f.players[0].y
                        f,e=tick(env,k,ZERO)
                        p,o=f.players
                        ef=e.players[0]
                        if (p.kx,p.ky,p.buttons)!=k:raise RuntimeError("input echo")
                        if f.match_state!=2:
                            return dict(case=job,events=events,stop="ended")
                        if found is None:
                            if p.action<500 or p.action>=600:
                                if i>len(program)+16:break
                                continue
                            if y0 is None:break
                            found=p.action
                            at=i
                            origin=[p.x,p.y,p.face]
                            if ((found-500)//5!=(j["want"]-500)//5 or bool(y0>0)!=air
                                    or ef.skills[slot+len(SKILL_SLOT_MOTION[ch])*alt]!=lv):
                                break
                        t=len(frames)
                        for ob in e.objects[0]:
                            if ob.id in old:continue
                            obj=born.setdefault((ob.id,ob.action),dict(id=len(born),a=ob.action,active=[],start=t))
                            obj["stop"]=t
                            if not ob.n_attack:continue
                            obj["active"].append((t,ob.attack_flags,ob.collision_limit))
                            for l,top,right,bot in ob.attack[:ob.n_attack]:
                                x0,y,face=origin
                                reach=(max((l-x0)*face,(right-x0)*face),-top-y,bot+y)
                                obj["reach"]=tuple(map(max,obj["reach"],reach)) if "reach" in obj else reach
                        frames.append([p.action,p.sequence,p.pose,ef.frame,ef.frame_flags,ef.attack_flags,
                              ef.n_attack,ef.hitstop,p.hp,p.hits,p.damage,o.action,o.hp,o.spirit,o.max_spirit,
                              round(p.x-origin[0],3),round(p.y,3),list(ef.attack[:ef.n_attack])])
                        if t>=105 and p.action<300 and not any(z["stop"]==t for z in born.values()):break
                    events.append(dict(case=j,ok=bool(frames),actual=found,trigger=at,y_before=y0,
                                     frames=frames,origin=origin if frames else None,objects=list(born.values()),
                                     contact=o.hp!=10000 or any(50<=x[11]<=166 for x in frames),end=f.match_state))
        return dict(case=job,events=events,stop="complete")
    finally:
        env.close(abandon=True)


def damage_cases(root,kind):
    """Target only actual input routes missing an unguarded burst measurement.

    A positive PAT pose is not sufficient to know how many times it connects.
    Use the original neutral survey to aim the dummy, not the held-out repeats.
    Each trial starts a private match at 10000 HP. No memory writes mid-move.
    """
    sys.path.insert(0,str(ROOT/"tools"))
    from build_tables_v15 import probe_files,key_for,metrics,active_at_cut
    if kind=="damage-focus":
        # Fresh controls, not scored holdouts. Each Lv4 spread pattern
        # must get its own profile; never average different hit counts.
        for trial in range(6):
            for air,a,gap in ((False,525,97),(True,527,135)):
                yield dict(ch=4,slot=1,alt=1,button=2,air=air,lv=4,want=a,
                           m="22",mode="open",gap=gap,expect=a,length=620,
                           object_pose=True,trial=trial)
        # 19/502 has measured reach 64..96 at Lv0..3, not 135.
        # Keep Lv2 entirely out of this calibration.
        for lv in (0,1,3):
            yield dict(ch=19,slot=0,alt=0,button=2,air=True,lv=lv,want=502,
                       m="214",mode="open",gap=60,expect=502,length=620,object_pose=True)
        return
    if kind=="damage-tail":
        pending={}
        for name in ("calibrate","range-data","level-hits","damage-endpoints",
                     "damage-targets","damage-mids"):
            for r in probe_files(root/name):
                j=r["case"]
                if r["ok"] and j["mode"]=="open" and "damage" in metrics(r) and active_at_cut(r):
                    pending[key_for(j)]=dict(j,expect=r["actual"],length=6000,object_pose=True)
        yield from pending.values()
        return
    measured=set()
    routes={}
    for folder in ("calibrate","range-data","level-hits","survey","survey-rest"):
        for r in probe_files(root/folder):
            j=r["case"]
            if not r["ok"] or "slot" not in j:continue
            k=key_for(j)
            if j["mode"]=="open" and metrics(r).get("damage",0)>0:
                measured.add(k)
            if j["mode"]!="empty":continue
            a=r["actual"]
            body=[box for f in r["frames"] if f[0]==a for box in f[17]]
            objects=[o for o in r["objects"] if any(p[1]&0x9e for p in o["active"])]
            if not (body or objects):continue
            gap=135 if j["air"] else 97
            if body:
                # Absolute screen boxes, y is negative above the floor.
                left,_,right,_=next((b for b in body if b[3]>=-85),body[0])
                gap=max(52,min(630,round((left+right)/2-r["origin"][0])))
            gap={(5,551):453,(18,561):460,(12,500):320}.get((k[0],a),gap)
            if k[0]==5 and a in (525,526):
                gap=68
            routes[k]=dict(ch=k[0],slot=k[1],alt=k[2],button=k[3],air=bool(k[4]),
                           lv=k[5],want=j["want"],m=j["m"],mode="open",gap=gap,
                           expect=a,length=620)
    if kind=="damage-mids":
        # A single projectile price is not the price of the volley. Only
        # revisit routes with native multi-hit evidence or a change in
        # contact across levels. Do not sweep stable single-hit routes.
        history=defaultdict(dict)
        for label in ("damage-endpoints","damage-targets"):
            for r in probe_files(root/label):
                j=r["case"]
                if not r["ok"] or j["expect"]!=r["actual"]:continue
                k=key_for(j)
                count=metrics(r).get("hit_count",0)
                history[k[:-1]][k[-1]]=count,j["gap"],r["actual"]
        for k,j in sorted(routes.items()):
            # Original 57/340 dummy misses the far landing, and Utsuho's
            # delayed shots may cross the original dummy above its head.
            if k[0]==5 and j["expect"]==551 and k[-1] in (2,3) and k not in measured:
                yield dict(j,gap=453,object_pose=True)
                continue
            if k[0]==18 and j["expect"]==561 and k not in measured:
                yield dict(j,gap=335,object_pose=True)
                continue
            if k in measured or k[-1] in (int(bool(k[2])),4):continue
            samples=history[k[:-1]]
            if k[-1] in samples:continue
            counts={v[0] for v in samples.values()}
            if not counts or max(counts)==0 or counts=={1}:continue
            hits=[(abs(lv-k[-1]),lv,gap) for lv,(n,gap,a) in samples.items()
                  if n and a==j["expect"]]
            if hits:yield dict(j,gap=min(hits)[2],object_pose=True)
        return
    if kind=="damage-targets":
        # One representative per substitution where a single price does
        # not resolve the total. Re-aim missed projectiles independently.
        edges=defaultdict(dict)
        extra={}
        for r in probe_files(root/"damage-endpoints"):
            j=r["case"]
            if not r["ok"] or j["expect"]!=r["actual"]:continue
            k=key_for(j)
            m=metrics(r)
            edges[k[:-1]][k[-1]]=m.get("hit_count")
            if "damage" in m or k[-1]==4:continue
            reach=max((o["reach"][0] for o in r["objects"] if o.get("reach")),default=0)
            if reach>185:
                gap=min(600,max(170,round(reach*.78)))
                if abs(j["gap"]-gap)<60:gap=225
                extra[k]=dict(j,gap=gap,object_pose=True)
        middle={}
        for stem,scores in sorted(edges.items()):
            if not any(scores.values()):continue
            diff=len(set(scores.values()))>1
            multi=max(n or 0 for n in scores.values())>1
            if not diff and not multi:continue
            for lv in (2,3,1):
                k=(*stem,lv)
                if lv<=int(bool(k[2])) or k in measured or k not in routes:continue
                score=(diff,multi,max(n or 0 for n in scores.values()))
                if k[:3] not in middle or middle[k[:3]][0]<score:
                    middle[k[:3]]=score,k
                break
        for _,k in middle.values():
            extra[k]=dict(routes[k],object_pose=True)
        # Source 821 contradicted the normal multiplier. Collect its
        # remaining exact prices, not a speculative fixed/dynamic rule.
        for k,j in routes.items():
            if k[:3]==(0,2,1) and k[-1] in (2,3):
                extra[k]=dict(j,object_pose=True)
        yield from (job for k,job in sorted(extra.items()))
        return
    for k in sorted(routes,key=lambda k:(k[-1]==4,k[1:],k[0])):
        if k in measured:continue
        if k[-1] in (int(bool(k[2])),4):
            yield routes[k]


def damage_holdout(root):
    """Select held-out trials without inspecting their outcomes. Freeze
    both a repeat and a new intermediate level per character if possible."""
    from soku_ai import tables_v15 as tab
    if "damage-focus" in tab.DAMAGE_PROFILES:
        # Reuse the first frozen plan verbatim, including both difficult
        # cases. No sample substitution after auditing the spread pattern.
        original=json.loads((root/"damage-verify"/"manifest.json").read_text(encoding="utf-8"))
        if original["mode"]!="damage-verify" or original["table"]!=digest(root/"damage-release.npz"):
            raise ValueError("wrong first holdout")
        yield from original["jobs"]
        yield dict(ch=19,slot=0,alt=0,button=2,air=True,lv=2,want=502,m="214",mode="open",
                   gap=60,expect=502,length=620,object_pose=True,check="intermediate")
        return
    for ch in range(20):
        options=[]
        for k in tab.DAMAGE_INPUT_V15:
            c,s,v,b,air,lv=k
            if c!=ch:continue
            row=tab.DAMAGE_INPUT_V15[k]
            if not row["burst_damage"]:continue
            single=row["hit_count"]==1 and row["hit_damage"]==row["burst_damage"]
            mids=[l for l in (2,3,1) if l>int(bool(v))
                  and tab.DAMAGE_INPUT_V15[(*k[:-1],l)]["burst_damage"] is None
                  and tab.DAMAGE_INPUT_V15[(*k[:-1],l)]["hit_damage"] is not None]
            for profile in tab.DAMAGE_PROFILES:
                sample=tab.damage_trial(c,s,v,lv,b,air,profile)
                if sample["burst_damage"]!=row["burst_damage"]:continue
                options.append((not single,not bool(mids),bool(air),-lv,k,sample["gap"],mids))
                break
        if not options:continue
        _,_,_,_,(c,s,v,b,air,lv),gap,mids=min(options)
        for level in [lv,*mids[:1]]:
            a=tab.skill_by_input(c,s,v,level,b,air)["action"]
            yield dict(ch=c,slot=s,alt=v,button=b,air=bool(air),lv=level,m=SKILL_SLOT_MOTION[c][s],
                       mode="open",want=500+20*s+5*v+air*2+int(b==4),expect=int(a),
                       gap=gap,length=620,object_pose=True,check="repeat" if lv==level else "intermediate")


def lane_run(args):
    base,out,lane,jobs=args
    os.environ.update(SOKU_AI_ROOT=str(base),SOKU_L5_TEST="1")
    for number,job in jobs:
        sensor.low_priority(base)
        record=warm_survey(job,base,lane) if job["mode"]=="survey" else physical(job,base,lane)
        name=out/f"{number:05d}.json"
        with name.open("x",encoding="utf-8") as f:
            json.dump(record,f,separators=(",",":"),allow_nan=False)
        if "events" in record:print(number,record["stop"],len(record["events"]),flush=True)
        else:print(number,record["ok"],record["actual"],len(record["contacts"]),flush=True)


def native(args):
    if args.mode=="damage-verify":
        plan=list(damage_holdout(args.out.parent))
    elif args.mode in ("damage-edges","damage-targets","damage-mids","damage-tail","damage-focus"):
        plan=list(damage_cases(args.out.parent,args.mode))
    elif args.mode=="survey-rest":
        # A tracking shot may have reached the high dummy before all
        # commands ran. Keep every original result; dispatch only untried keys.
        plan=[]
        folder=args.out.parent/"survey"
        initial=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))["jobs"]
        for n,job in enumerate(initial):
            r=json.loads((folder/f"{n:05d}.json").read_text(encoding="utf-8"))
            if r["case"]!=job: raise ValueError("survey identity")
            tested={(e["case"]["slot"],e["case"]["button"],e["case"]["air"]) for e in r["events"]}
            pending=[[s,b,y] for s in SKILL_SLOT_MOTION[job["ch"]] for b in (2,4)
                     for y in (False,True) if (s,b,y) not in tested]
            if pending:plan.append(dict(job,pending=pending))
    else:
        plan=list(cases(args.mode))
    if not plan or not 1<=args.workers<=12:
        raise ValueError("empty or invalid run")
    dest=args.out
    todo=list(enumerate(plan))
    meta=dict(mode=args.mode,jobs=plan,dll=digest(DLL),
              probe=digest(Path(__file__)),workers=args.workers)
    if args.mode=="damage-verify":
        from soku_ai import tables_v15 as tab
        meta["table"]=tab.tables_sha256()
    if args.resume:
        prior=json.loads((dest/"manifest.json").read_text(encoding="utf-8"))
        if any(meta.get(k)!=prior.get(k) for k in ("jobs","mode","dll","table")):
            raise ValueError("different trial plan or DLL")
        for number,job in todo:
            path=dest/f"{number:05d}.json"
            if path.exists() and json.loads(path.read_text(encoding="utf-8"))["case"]!=job:
                raise ValueError("receipt identity")
        todo=[(i,j) for i,j in todo if not (dest/f"{i:05d}.json").exists()]
        if not todo:return
        save(dest/f"resume-{len(todo)}-{time.time_ns()}.json",dict(
             probe=meta["probe"],workers=args.workers,pending=[i for i,_ in todo]))
    else:
        dest.mkdir(parents=True,exist_ok=False)
        save(dest/"manifest.json",meta)
    with sensor.private_worker(args.native,dest):
        base=Path(os.environ["SOKU_AI_ROOT"])
        src=base/"runtime_headless"
        def copy(p,q):
            if Path(p).relative_to(src).as_posix() in IMMUTABLE:
                os.link(p,q)
            else:
                shutil.copyfile(p,q)
        work=[]
        for lane in range(1,min(len(todo),args.workers)+1):
            shutil.copytree(src,base/f"runtime_headless_worker{lane}",copy_function=copy)
            work.append((base,dest,lane,todo[lane-1::args.workers]))
        with ProcessPoolExecutor(len(work)) as pool:
            list(pool.map(lane_run,work))

# Extraction is intentionally independent of guard predictions. No use of
# defender outcome to pick a matching attack or to fill in a missing flag.
def _replay_init(cache,ext):
    global WIRE,EXT
    sensor.low_priority()
    WIRE=sensor.RawWireCache(cache)
    EXT=ext


def _replay_shard(s):
    x,y=s["frame_start"],s["frame_end"]
    u=WIRE.p_u16[x:y]
    meta=WIRE.frame_meta[x:y]
    hp=WIRE.p_i16[x:y]
    position=WIRE.p_f32[x:y]
    has=(EXT/(s["stem"]+".npz")).is_file()
    if has:
        r=sensor.Replay(WIRE,EXT,s)
        data=np.frombuffer(r.data,np.uint8)
        idx=np.asarray(r.offsets[:-1],np.int64)+wire.HEADER.size+wire.EXT_HEAD.size
    events=[]
    starts=Counter()
    follow=Counter()
    for i in (0,1):
        j=1-i
        ch=s[f"p{i+1}_char"]
        a=u[:,i,0]
        target=u[:,j,0]
        live=meta[:,5]==2
        begin=(a[1:]>=300)&(a[1:]<700)&live[1:]&(a[1:]!=a[:-1])
        for t in np.flatnonzero(begin)+1:
            starts[ch,int(a[t]),int(position[t-1,i,1]>0)]+=1
        in_guard=(target>=150)&(target<=166)
        first=target[1:]!=target[:-1]
        same=(u[1:,j,2]<u[:-1,j,2])|((u[1:,j,2]==u[:-1,j,2])&(u[1:,j,3]<u[:-1,j,3]))
        if has:
            # Frame, image, flags, attack flags, hitstop.
            hs=data[idx+j*wire.EXT_PLAYER.size+16].astype(np.int16)
            same|=(hs[1:]>hs[:-1])
            # Sequence transitions with observed long button holds,
            # saved for diagnostics; a hold alone doesn't prove charge.
            seq=u[:,i,1]
            buttons=WIRE.p_i8[x:y,i,4]
            for t in np.flatnonzero((a[1:]==a[:-1])&(seq[1:]!=seq[:-1])&
                        (a[1:]>=300)&(a[1:]<700)&live[1:])+1:
                if t>=8 and np.all((buttons[t-8:t]&7)!=0):
                    follow[ch,int(a[t]),int(seq[t-1]),int(seq[t])]+=1
        guard=live[1:] & in_guard[1:] & (first|same)
        hurt=live[1:] & (~in_guard[1:]) & (hp[1:,j,0]<hp[:-1,j,0]) & (target[1:]>=50)&(target[1:]<=149)
        for t in np.flatnonzero(guard|hurt)+1:
            stance_id=int(target[t])
            kind="guard" if guard[t-1] else "hit"
            candidates=set()
            if has:
                def read(h):
                    lo,hi=r.offsets[h:h+2]
                    return wire.decode_ext(int(WIRE.frame_seq[x+h]),r.data[lo+wire.HEADER.size:hi])
                e=read(t)
                b=e.players[i]
                contacts=[o for o in e.objects[i] if o.collision_type==(2 if kind=="guard" else 1)]
                if contacts:
                    prev={o.id:o for o in read(t-1).objects[i]}
                    for ob in contacts:
                        old=prev.get(ob.id)
                        if old is not None and old.action==ob.action and old.collision_type==ob.collision_type:
                            if ob.collision_limit>=old.collision_limit:
                                continue
                        # A post-collision effect can inherit the latch but
                        # have NO attack. Look at its previous active pose,
                        # never at the receiver's right/wrong guard bit.
                        src=ob if ob.n_attack else old
                        if src is not None and src.n_attack and src.action==ob.action:
                            candidates.add((1,src.action,src.sequence,src.pose,src.image&65535,src.attack_flags))
                if b.n_attack and (b.hitstop or not candidates):
                    candidates.add((0,int(a[t]),int(u[t,i,1]),int(u[t,i,2]),b.image&65535,b.attack_flags))
            k=next(iter(candidates)) if len(candidates)==1 else None
            events.append([int(t),i,ch,int(a[t]),int(u[t,i,1]),int(u[t,i,2]),kind,stance_id,
                           int(position[t-1,j,1]>0),int(target[t-1]),int(meta[t,0]),len(candidates),k])
    return dict(stem=s["stem"],ext=has,n=y-x,events=events,chars=[s["p1_char"],s["p2_char"]],
                starts=[[*key,n] for key,n in sorted(starts.items())],
                held=[[*key,n] for key,n in sorted(follow.items())])


def replay(args):
    c=sensor.RawWireCache(args.cache)
    args.out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(args.workers,initializer=_replay_init,initargs=(args.cache,args.ext)) as pool:
        with (args.out/"events.jsonl").open("x",encoding="utf-8") as f:
            for n,d in enumerate(pool.map(_replay_shard,c.shards),1):
                f.write(json.dumps(d,separators=(",",":"))+"\n")
                if not n%200:
                    print(n,len(c.shards),flush=True)
    save(args.out/"manifest.json",dict(n=len(c.shards),sha=digest(args.out/"events.jsonl"),
          columns="t side attacker owner_move owner_seq owner_pose kind response defender_prev_air defender_prev_move weather n_sources [object,action,sequence,pose,image,aflags]"))


def _assets(s):
    """Only engine observations, never the result of a block. Natural
    appearance of an object is evidence, NOT proof that the actor has
    already hit anybody. Attribute only new object identities.
    """
    if not (EXT/(s["stem"]+".npz")).exists():
        return {"stem":s["stem"],"missing":True}
    r=sensor.Replay(WIRE,EXT,s)
    start=s["frame_start"]
    end=s["frame_end"]
    u=r.u
    clocks=WIRE.frame_meta[start:end]
    buttons=WIRE.p_i8[start:end,:,4]
    pos=WIRE.p_f32[start:end,:,1]
    hp=WIRE.p_i16[start:end]
    data=r.data
    offsets=r.offsets
    flags_count=Counter()
    links=Counter()
    levels=[]
    ability=Counter()
    bad=0
    from struct import Struct
    actor_head=Struct("<4Ih4B")

    def objects(t,side):
        base=offsets[t]+wire.HEADER.size
        _,_,_,_,flags,_,_,n0,n1=wire.EXT_HEAD.unpack_from(data,base)
        if flags&wire.EXT_TRUNCATED:
            return None
        obj=wire.EXT_OBJECT3 if flags&wire.EXT_OBJ_V3 else (
            wire.EXT_OBJECT2 if flags&wire.EXT_OBJ_V2 else wire.EXT_OBJECT)
        off=base+wire.EXT_MIN
        seen={}
        for idx in range(n0+(n1 if side else 0)):
            v=obj.unpack_from(data,off)
            na,nh=min(5,v[13]),min(5,v[14])
            if (idx>=n0)==bool(side):
                seen[v[0]]=(v[9],v[8],bool(na))
            off+=obj.size+16*(nh+na+(v[16]&((1<<na)-1)).bit_count())
        if off>offsets[t+1]:
            raise ValueError((s["stem"],t,"object offset"))
        return seen

    for i in (0,1):
        c=s[f"p{i+1}_char"]
        m=u[:,i,0]
        edges=np.flatnonzero(np.r_[True,m[1:]!=m[:-1],True])
        n=len(SKILL_SLOT_MOTION[c])
        for t,q in zip(edges[:-1],edges[1:]):
            a=int(m[t])
            if not t or not 300<=a<690 or not r.live[t]:continue
            if 300<=a<400:
                if len(set(u[t:q,i,1].tolist()))>1:
                    long=0
                    for j in range(t,q):
                        if buttons[j,i]&1:long+=1
                        else:break
                    if long>=10:
                        ability[c,a,int(u[t,i,1]),int(np.max(u[t:q,i,1]))]+=1
                continue
            slot=skill_slot(a)
            alt=(a-500)%20//5
            valid=slot is not None and slot<n and alt<3
            p0=offsets[t]+wire.HEADER.size+wire.EXT_HEAD.size+i*wire.EXT_PLAYER.size
            lv=(wire.EXT_PLAYER.unpack_from(data,p0)[83][alt*n+slot] if valid else 255)
            if lv==255 or not int(alt!=0)<=lv<=4:valid=False
            if valid and clocks[t,0]==9:lv=4
            source=objects(t-1,i)
            if source is None:continue
            stamps={}
            active=[]
            inv=[]
            preexisting=False
            armor=0
            stopped=False
            for j in range(t,min(t+240,q)):
                f=actor_head.unpack_from(data,offsets[j]+wire.HEADER.size+wire.EXT_HEAD.size+i*wire.EXT_PLAYER.size)
                stopped |= bool(f[4])
                if f[2]&128:armor+=1
                if f[2]&0x6000==0x6000:inv.append(j-t)
                if f[5] and f[3]&0x9e:
                    active.append(j-t)
                    flags_count[c,a,int(u[j,i,1]),int(u[j,i,2]),f[3]]+=1
                group=objects(j,i)
                if group is None:
                    bad+=1
                    stopped=True
                    break
                live_obj=False
                for oid,(kind,af,hb) in group.items():
                    if not hb or not af&0x9e:continue
                    if oid in source and source[oid][0]==kind and not (kind==899 and not source[oid][2]):
                        preexisting=True
                        continue
                    live_obj=True
                    if (oid,kind) not in stamps:
                        stamps[oid,kind]=j-t
                        links[c,a,int(u[j,i,1]),kind,af]+=1
                if live_obj and (not active or active[-1]!=j-t):
                    active.append(j-t)
            if not valid:continue
            sky=int(pos[t-1,i]>0)
            btn=None
            for j in range(t,max(t-13,0),-1):
                b=int(buttons[j,i])&~int(buttons[j-1,i])
                if b&32:break
                if b&6:
                    if b&6 in (2,4):btn=b&6
                    break
            # A skill can finish AFTER its body. For a projectile move
            # don't claim active length/recovery or count from a cut trace.
            fields={}
            if (q<r.n and q-t<=240 and m[q]<50 and r.live[q] and not stopped
                    and not preexisting and clocks[t,0] in (9,21) and np.all(clocks[t:q,0]==clocks[t,0])):
                fields["armor_frames"]=armor
                if active:
                    fields.update(startup=active[0],invul_startup=sum(j<active[0] for j in inv))
                    if not stamps:
                        fields.update(active=len(active),recovery=int(q-t-1-active[-1]),
                                      invul_active=sum(j in active for j in inv))
            levels.append([c,a,lv,sky,btn,fields])
    return dict(stem=s["stem"],truncated=bad,levels=levels,
                flags=[[*k,n]for k,n in sorted(flags_count.items())],
                charged_candidates=[[*k,n]for k,n in sorted(ability.items())],
                spawns=[[*k,n]for k,n in sorted(links.items())])


def assets(args):
    cache=sensor.RawWireCache(args.cache)
    args.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(args.workers,initializer=_replay_init,initargs=(args.cache,args.ext))as pool:
        with (args.out/"poses.jsonl").open("x",encoding="utf-8")as f:
            for i,r in enumerate(pool.map(_assets,cache.shards)):
                f.write(json.dumps(r,separators=(",",":"),default=int)+"\n")
                if not i%150:print(i,flush=True)
    save(args.out/"manifest.json",dict(n=len(cache.shards),sha=digest(args.out/"poses.jsonl")))


def _status(row,stance_name):
    if not row.known(stance_name):
        return None
    if row[stance_name]:
        return "right"
    if stance_name=="air" or (row.known("stand") and row.known("crouch")
                             and not row["stand"] and not row["crouch"]):
        return "hit"
    return "wrong"


def check_replays(tables,path,cache):
    """No contact-time attack flags or response IDs are lookup keys."""
    from soku_ai.wire_cache import RawWireCache
    raw=RawWireCache(cache)
    all_events=Counter()
    lines=defaultdict(Counter)
    owners=defaultdict(Counter)
    classes=Counter()
    residual=[]
    stale=[]
    unattributed=[]
    matches=set()
    frames=0
    for line in path.read_text(encoding="utf-8").splitlines():
        d=json.loads(line);stem=d["stem"]
        sh=raw.shard_for(stem)
        if sh["frame_end"]-sh["frame_start"]!=d["n"]:raise ValueError(stem)
        matches.add(stem);frames+=d["n"]
        for t,i,c,owner,osq,pose,kind,answer,air,previous,wx,num,source in d["events"]:
            if kind!="guard":continue
            all_events["raw"]+=1
            u=sh["frame_start"]+t
            if (wx==13 and previous==answer
                and raw.p_i16[u,1-i,0]<raw.p_i16[u-1,1-i,0]
                and tuple(raw.p_u16[u,1-i,2:4])>=tuple(raw.p_u16[u-1,1-i,2:4])):
                # A new hitstop may occur IN an old guard animation under
                # Typhoon. HP loss + no pose restart is not a new block.
                all_events["typhoon_held_pose"]+=1
                stale.append([stem,t,c,owner,answer,int(raw.p_i16[u-1,1-i,0]-raw.p_i16[u,1-i,0])])
                continue
            if source is None:
                all_events["ambiguous" if num else "no_source"]+=1
                unattributed.append([stem,t,i,c,owner,answer,num])
                continue
            obj,a,seq,p,img,af=source
            key=c,a
            if obj:
                row=tables.guard_object(c,a,sequence=seq,pose=p,image=img,
                          owner_action=owner,owner_sequence=osq,weather=wx)
            else:
                row=tables.guard(c,a,seq,p,weather=wx)
            actual="right" if answer<=158 else "wrong"
            category=stance(answer)
            pred=_status(row,category)
            status="unknown" if pred is None else "correct" if pred==actual else "mismatch"
            all_events[status]+=1
            lines[key][status]+=1
            owners[c,owner][status]+=1
            classes[category+"."+actual+"."+status]+=1
            if status!="correct":
                residual.append(dict(match=stem,t=t,source_side=i,ch=c,owner=owner,owner_seq=osq,
                    action=a,seq=seq,pose=p,image=img,weather=wx,stance=category,source_flags=af,
                    guard=answer,expected=pred,actual=actual,status=status))
    def report(groups):
        return [dict(ch=c,action=a,n=sum(n.values()),counts=n,
                     fraction=n["correct"]/sum(n.values())) for (c,a),n in sorted(groups.items())]
    groups=report(lines)
    return dict(matches=len(matches),frames=frames,counts=all_events,by_stance=classes,
        by_source=groups,by_owner=report(owners),typhoon_continuations=stale,
        unattributed=unattributed,unattributed_columns="stem t attacking_side char owner_action response n_sources",
        below_99=[g for g in groups if g["n"]>=20 and g["fraction"]<.99],exceptions=residual)


def native_guard(tables,r):
    j=r["case"];ch=j["ch"];mode=j["mode"]
    obs=dict(case=j,action=r["actual"])
    if not r["ok"]:return dict(obs,status="not_executed")
    for i,frame in enumerate(r["frames"]):
        response=frame[11]
        posture=stance(response)
        if not posture and not 50<=response<150:continue
        # Strings can start while the dummy is still in the *previous*
        # blockstun. Require a fresh contact instead of scoring that pose.
        if 320<=j["want"]<=323:
            if i==0 or (response==r["frames"][i-1][11] and
               not (frame[6] and frame[7]>r["frames"][i-1][7])):continue
        if posture and posture!=mode:
            return dict(obs,status="different_stance",observed=posture,frame=i)
        # The body and objects can differ. Select by actual public segment
        # and source id, NEVER by the held-out guard answer/AF bits.
        contact=next((z for z in r["contacts"] if z[0]==i),None)
        sources=set(a for a,_,_ in (contact[8] if contact else ()))
        if len(sources)>1:return dict(obs,status="ambiguous",objects=sorted(sources))
        if sources:
            source=next(iter(sources))
            row=tables.guard(ch,source)
        else:
            source=frame[0]
            row=tables.guard(ch,source,frame[1],frame[2])
            if not row.known(mode):
                row=tables.guard(ch,r["actual"])
        expected=_status(row,mode)
        if expected=="wrong" and row["guard_crush"]==1:
            expected="crush"
        actual="crush" if response in (143,145) else "hit" if not posture else "right" if response<=158 else "wrong"
        status="unknown" if not expected else "correct" if actual==expected else "mismatch"
        return dict(obs,status=status,source=source,seq=frame[1],pose=frame[2],frame=i,
                    response=response,actual=actual,expected=expected)
    return dict(obs,status="no_contact")


def check_native(tables,root):
    from build_tables_v15 import probe_files,metrics,key_for
    from collections import defaultdict
    cases=defaultdict(dict)
    guards=[]
    for folder in ("repeat","defense","range-check","guard-extra","angles"):
        if not (root/folder).is_dir():continue
        for r in probe_files(root/folder):
            j=r["case"]
            if folder in ("repeat","range-check"):
                k=key_for(j)
                info=cases[k]
                c,slot,variant,button,sky,lv=k
                want=tables.skill_by_input(c,slot,variant,lv,button,sky)
                paired=tables.measured_condition(c,slot,variant,lv,button,sky,int(folder=="range-check"))
                info["key"]=k
                info["expected_action"]=want["action"]
                info.setdefault("ids",[]).append(r["actual"])
                if not r["ok"] or r["actual"]!=want["action"]:
                    info["execution_error"]=True
                for name,value in metrics(r).items():
                    if name not in ("startup","active","recovery","damage","spirit_dmg","hit_count"):continue
                    target=want[name]
                    tol=1 if name in ("startup","active","recovery") else 0
                    status="unknown" if target is None else ("correct" if abs(value-target)<=tol else "mismatch")
                    specific=paired[name]
                    paired_status="unknown" if specific is None else ("correct" if abs(value-specific)<=tol else "mismatch")
                    info.setdefault("measurements",[]).append(dict(origin=folder,name=name,value=value,
                                expected=target,tolerance=tol,status=status,
                                paired_expected=specific,paired_status=paired_status))
            if (j["mode"] in POSES and j["ch"] in AIR_VARIANTS and
                    ("lv" not in j or j["lv"]==int(j["alt"]!=0))):
                guards.append(dict(origin=folder,**native_guard(tables,r)))
    for k,info in cases.items():
        checks=info.get("measurements",[])
        cells={}
        for name in ("startup","active","recovery","damage","spirit_dmg","hit_count"):
            results=[x["status"] for x in checks if x["name"]==name]
            cells[name]="mismatch" if "mismatch" in results else "correct" if "correct" in results else "unknown"
        info["cells"]=cells
        info["ok"]=not info.get("execution_error") and all(v=="correct" for v in cells.values())
        info["paired_ok"]=bool(not info.get("execution_error") and
                              {x["name"] for x in checks}==set(cells) and
                              all(x["paired_status"]=="correct" for x in checks))
    return list(cases.values()),guards


def check_damage(tables,root):
    """Never feed these receipts back into calibration. A fresh grade is
    scored on one isolated first hit, not on cumulative combo damage."""
    from build_tables_v15 import probe_files,_first_debit,_trial_metrics
    folder=root/("damage-final-verify" if "damage-focus" in tables.DAMAGE_PROFILES else "damage-verify")
    meta=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if (meta["mode"]!="damage-verify" or meta["table"]!=tables.tables_sha256()
            or meta["dll"]!=digest(DLL) or folder.name in tables.DAMAGE_PROFILES):
        raise ValueError("damage holdout identity")
    if folder.name=="damage-final-verify" and meta["jobs"]!=list(damage_holdout(root)):
        raise ValueError("held-out plan changed")
    records=[]
    for i,r in enumerate(probe_files(folder)):
        j=r["case"]
        c,s,v,lv,b,sky=(j[x] for x in ("ch","slot","alt","lv","button","air"))
        price=tables.damage_by_input(c,s,v,lv,b,sky)
        same=r["ok"] and r["actual"]==j["expect"]
        sample=_trial_metrics(r) if same else {}
        first=_first_debit(r)[1] if same else None
        metric="burst_damage" if j["check"]=="repeat" else "hit_damage"
        actual=sample.get("burst_damage") if metric=="burst_damage" else first
        expect=price[metric]
        if j["check"]=="intermediate" and price.known("burst_damage"):
            raise ValueError("intermediate already measured")
        status=("wrong_route" if not same else "unknown" if actual is None or expect is None
                else "correct" if actual==expect else "mismatch")
        records.append(dict(index=i,case=j,action=r["actual"],metric=metric,expected=expect,
                            first=first,actual=actual,status=status,**sample))
    return records



def latency(tables,count=10000):
    """One complete lookup workload, no rendering or feature assembly."""
    import psutil
    proc=psutil.Process()
    if hasattr(proc,"cpu_affinity"):
        proc.cpu_affinity([proc.cpu_affinity()[0]])
    actions=list(tables.SKILL_TABLE_V15)
    objects=list(tables.TABLES["guard_link"])
    def decision(i):
        # 2 fighters x five slots + five skill cards + action envelope;
        # 56 public object queries, common card and weather.
        for base in (i,i+113):
            c,a,lv=actions[base%len(actions)]
            for slot in range(5):
                tables.skill_by_input(c,slot,0,lv,"B",False)
                tables.damage_by_input(c,slot,0,lv,"B",False)
                tables.input_delta(c,slot,0,lv,"B",False,replace_with=1)
            tables.skill(c,a,lv)
            tables.skill_damage(c,a,lv)
            tables.damage_parts(c,a,lv)
            tables.skill(c,a,lv,sequence=0)
            tables.guard(c,a,weather=13 if i%10==0 else None)
            tables.spawned_attacks(c,a)
            tables.posture(c,a)
            tables.is_counter_action(c,a)
            tables.counter_windows(c,a)
            tables.guard_segments(c,a)
            tables.control(c,a,0)
            tables.effects(c,a)
            tables.system_card(i%21)
            tables.weather(i%22)
        for k in range(i,i+56):
            c,a,owner,seq,image=objects[k%len(objects)]
            tables.guard_object(c,a,image=image,owner_action=owner,owner_sequence=seq,
                                weather=13 if i%10==0 else None)
    for i in range(1000):decision(i)
    ns=[]
    for i in range(count):
        start=time.perf_counter_ns()
        decision(i)
        ns.append(time.perf_counter_ns()-start)
    values=np.percentile(ns,[50,95,99,100])/1e6
    return dict(calls=count,unit="ms",p50=values[0],p95=values[1],p99=values[2],maximum=values[3],
                passed=bool(values[2]<=.3),affinity=proc.cpu_affinity() if hasattr(proc,"cpu_affinity") else None)


def check(args):
    sys.path.insert(0,str(ROOT/"tools"))
    from soku_ai import tables_v15 as tables
    folder=args.out
    folder.mkdir(exist_ok=False,parents=True)
    games=folder.parent
    result=check_replays(tables,games/"corpus/events.jsonl",args.cache)
    save(folder/"guard-replay.json",result)
    data,guard=check_native(tables,games)
    save(folder/"version.json",dict(sha256=tables.tables_sha256(),probe=digest(Path(__file__))))
    save(folder/"skills.json",data)
    save(folder/"guard-native.json",guard)
    if (games/"damage-verify").is_dir():
        rows=check_damage(tables,games)
        save(folder/"damage-verify.json",rows)
        print("held-out damage",Counter((r["metric"],r["status"]) for r in rows))
    print("guard replay",result["counts"],"below",len(result["below_99"]))
    print("native",Counter(x["status"] for x in guard))
    print("skill",Counter(x["ok"] for x in data))
    perf=latency(tables)
    save(folder/"latency.json",perf)
    print(perf)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("pilot","calibrate","repeat","defense","effects","levels","counter","replay","check","assets","range-data","range-check","guard-extra","normal-data","survey","level-hits","counter-time","angles","steer","survey-rest","damage-edges","damage-targets","damage-mids","damage-tail","damage-focus","damage-verify"))
    parser.add_argument("--native",type=Path,default=ROOT.parent/"ft-youmu-cornerfix-1218/root/runtime_headless_worker28")
    parser.add_argument("--cache",type=Path,default=ROOT.parent/"soku-ai/data/cache/shards_v3_raw")
    parser.add_argument("--ext",type=Path,default=ROOT.parent/"soku-ai/data/ext_corpus_v2")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--resume",action="store_true",help="only fill missing damage receipts for an identical plan")
    args=parser.parse_args()
    sensor.low_priority()
    if args.resume and not args.mode.startswith("damage-"):
        parser.error("resume is restricted to damage tests")
    if args.out.exists() and not args.resume:
        raise FileExistsError(args.out)
    if args.mode=="replay":
        replay(args)
    elif args.mode=="assets":
        assets(args)
    elif args.mode=="check":
        check(args)
    else:
        native(args)


if __name__=="__main__":
    main()

