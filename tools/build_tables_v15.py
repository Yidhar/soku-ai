"""Build public V15.03A lookups from the local 1.10a archive and probe receipts.

Usage: python -B tools/build_tables_v15.py --game-dir ... --evidence ... --out ...
Check the printed SHA in tables_v15.py when intentionally rebuilding.
No game executable, checkpoint, network or simulator is needed by this step.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"python"),str(ROOT/"tools")]
from soku_ai.skill_table import SKILL_SLOT_MOTION,skill_slot
from soku_ai import weather_table as w
from soku_ai.v15_action import AIR_VARIANTS
from soku_ai import tables_v14 as v14
from build_script_ai_frames import ARCHIVES,NAMES
from build_tables_v13 import _csv_decrypt
import soku_dat
import soku_pat

FILE,NATIVE=1,2
PHYS="startup active recovery reach_fwd reach_up reach_down invul_startup invul_active armor_frames damage spirit_dmg hit_count proj_count has_air_act".split()
G="stand crouch air grazable guard_crush overhead low_only air_unblockable ground_unblockable true_unblockable command_grab".split()
ST="can_ground can_air launch hit_ground hit_air hit_type otg_capable".split()
DMG="base_damage hit_damage burst_damage hit_count".split()
SCHEMA={
    "slot":("char slot","valid motion"),
    "card":("char card","kind cost slot variant declared_air"),
    "skill":("char action level",PHYS),
    "condition":("char slot variant button air level profile",PHYS),
    "input":("char slot variant button air level",PHYS+["action","legal"]),
    "damage":("char action level",DMG+["hit_method"]),
    "damage_input":("char slot variant button air level",DMG+["hit_method"]),
    "damage_pose":("char source sequence pose","base_damage boxed attack_flags first end"),
    "damage_part":("char action level source sequence pose",
                   "source_action sequence pose base_damage hit_damage hit_method"),
    "damage_trial":("char slot variant button air level profile",
                    "action gap height frames first_hit_damage observed_loss active_at_cut burst_damage hit_count"),
    "damage_counter":("char action level button response delay gap",
                      "first_hit_damage burst_damage hit_count"),
    "stage":("char action level sequence",PHYS),
    "pattern":("char action sequence",PHYS+["frames","loop","melee_invul","shot_invul"]),
    "guard":("char action",G),
    "guard_image":("char action image",G),
    "guard_link":("char object owner sequence image",G),
    "guard_seq":("char action sequence",G),
    "guard_pose":("char action sequence pose",G),
    "guard_part":("char action sequence part",["sequence","part","first","end","body"]+G),
    "posture":("char action",ST),
    "spawn":("char action sequence object",["object","matches",*G]),
    "counter":("char action","counter counter_type guard_point"),
    "counter_span":("char action sequence part","sequence first end counter_type strike projectile"),
    "control":("char action sequence","controllable steerable followup charge release"),
    "system":("card","cost permanent usable_in_guard invincible knockback spirit_restore time_stop dash_cancel damage_reduce regen barrier projectile guard_crush draw_two speed_up destroy pushback guard_cancel toggle_weather heal trap armor attack_up defense_down stack third_use quake"),
    "effect":("char action object","object lifetime span observed_span first_delay interval simultaneous observations"),
    "wave":("char action object number","offset simultaneous_onsets until_next"),
    "weather":("weather",["ceiling","near_start","near_end",*w.EFFECTS_V14]),
}
SCHEMA={k:dict(keys=key.split(),cols=cols.split() if isinstance(cols,str) else cols)
        for k,(key,cols) in SCHEMA.items()}


class DB:
    def __init__(self):
        self.tables={name:{} for name in SCHEMA}
        self.conflicts=[]
        self.notes=[]
        self.meta=dict(version="V15.03A",tables=SCHEMA,system_purpose={},
                       provenance={"1":"file","2":"native incl. recordings","3":"both"})
    def row(self,name,*k):
        if len(k)!=len(SCHEMA[name]["keys"]):
            raise ValueError((name,k))
        return self.tables[name].setdefault(k,{})

    def put(self,name,k,src,values):
        r=self.row(name,*k)
        for field,x in values.items():
            if field not in SCHEMA[name]["cols"]:
                raise KeyError((name,field))
            if x is None:
                continue
            x=float(x)
            if not np.isfinite(x):
                raise ValueError("non-finite evidence")
            if field in r:
                value,previous=r[field]
                if value==x:
                    r[field]=(x,previous|src)
                    continue
                if previous&src:
                    raise ValueError(("conflicting evidence needs explicit resolution",name,k,field,value,x))
                self.conflicts.append(dict(table=name,key=k,field=field,
                    file=value if src==NATIVE else x,native=x if src==NATIVE else value))
                if src!=NATIVE:
                    continue
            r[field]=(x,src)

    def export(self,out):
        arrays={}
        coverage={}
        arrays["meta"]=np.frombuffer(json.dumps(self.meta,sort_keys=True,ensure_ascii=False).encode(),np.uint8)
        for name,schema in SCHEMA.items():
            table=self.tables[name]
            keys=sorted(table)
            cols=schema["cols"]
            shape=(len(keys),len(cols))
            values=np.full(shape,np.nan,np.float64)
            source=np.zeros(shape,np.uint8)
            for i,k in enumerate(keys):
                for field,(x,origin) in table[k].items():
                    j=cols.index(field)
                    values[i,j]=x
                    source[i,j]=origin
            arrays[name+"_keys"]=np.asarray(keys,np.int32).reshape(-1,len(schema["keys"]))
            arrays[name+"_values"]=values
            arrays[name+"_source"]=source
            arrays[name+"_known"]=source!=0
            coverage[name]=dict(rows=len(keys),unknown={k:int(np.sum(source[:,j]==0))
                                                       for j,k in enumerate(cols)})
        with tempfile.NamedTemporaryFile(dir=out.parent,delete=False) as f:
            np.savez_compressed(f,**arrays)
            tmp=Path(f.name)
        os.replace(tmp,out)
        return coverage


def archives(directory):
    files={}
    for archive in ARCHIVES:
        path=directory/archive
        if not path.exists():continue
        idx=soku_dat.read_index(path)
        for n in (*NAMES,"common"):
            for k in (f"data/character/{n}/{n}.pat",f"data/csv/{n}/spellcard.cv1"):
                if k in idx and k not in files:
                    files[k]=archive,soku_dat.read_file(path,idx[k])
    patterns={};cards={}
    for ch,n in [*enumerate(NAMES),(-1,"common")]:
        if ch>=0:
            patterns[ch]=soku_pat.parse(files[f"data/character/{n}/{n}.pat"][1])
        data=files[f"data/csv/{n}/spellcard.cv1"][1]
        rows=csv.reader(io.StringIO(_csv_decrypt(data).decode("cp932","replace")))
        for row in rows:
            if row and row[0].strip().isdigit():
                cards[ch,int(row[0])]=(row[1],int(row[2]),int(row[3]),"".join(row[4].split()))
    return patterns,cards,{k:[archive,hashlib.sha256(raw).hexdigest()] for k,(archive,raw) in files.items()}


def guard_data(af):
    # b1, b2, b3 describe the three legal postures. A dummy zero-flag
    # box doesn't establish unblockability. b19 is an independent flag.
    if not af&0x9e:
        return {}
    stand,low,air=(bool(af&n) for n in (2,4,8))
    grab=bool(af&128)
    return dict(stand=stand,crouch=low,air=air,grazable=bool(af&0x400000),
                guard_crush=bool(af&0x80000),command_grab=grab,
                overhead=stand and not low,low_only=low and not stand,
                air_unblockable=not air,ground_unblockable=air and not (stand or low),
                true_unblockable=not(stand or low or air) and not grab)


def consensus(rows,cols):
    if not rows:return {}
    return {c:rows[0][c] for c in cols if c in rows[0] and
            all(c in v and v[c]==rows[0][c] for v in rows)}


def spans(sequence):
    offset=0
    for p,f in enumerate(sequence["frames"]):
        length=f["duration"]
        if length:yield offset,offset+length,p,f
        offset+=length


def pattern_stats(seq):
    pieces=list(spans(seq))
    if not pieces:return dict(loop=bool(seq["loop"]))
    n=pieces[-1][1]
    stats=dict(frames=n,loop=bool(seq["loop"]))
    active=[(s,e,f) for s,e,_,f in pieces if f["attack"]]
    for name,bits in (("armor_frames",0x80),("melee_invul",0x2000),("shot_invul",0x4000)):
        stats[name]=sum(e-s for s,e,_,f in pieces if f["fflags"]&bits)
    if not active:
        return stats
    boxes=[b for _,_,f in active for b in f["attack"]]
    stats.update(startup=active[0][0],active=sum(e-s for s,e,_ in active),
                 reach_fwd=max(b[2] for b in boxes),reach_up=max(-b[1] for b in boxes),
                 reach_down=max(b[3] for b in boxes),
                 damage=active[0][2]["damage"],spirit_dmg=active[0][2]["spirit_damage"],
                 invul_startup=sum(e-s for s,e,_,f in pieces
                     if e<=active[0][0] and f["fflags"]&0x6000==0x6000),
                 invul_active=sum(e-s for s,e,f in active if f["fflags"]&0x6000==0x6000))
    if not seq["loop"]:
        stats["recovery"]=n-active[-1][1]
    return stats


def merge_parts(seq,which):
    sections=[]
    for start,end,p,f in spans(seq):
        desc=which(f)
        if not desc:continue
        if sections and start==sections[-1][1] and desc==sections[-1][-1]:
            sections[-1][1]=end
        else:
            sections.append([start,end,desc])
    return sections


def counter_mask(f):
    flags=f["fflags"]
    # Strike heights 15..17. 18 is the separate invShoot reaction flag.
    typ=int(bool(flags&0x38000))+2*int(bool(flags&0x40000))
    return dict(strike=bool(typ&1),projectile=bool(typ&2),counter_type=typ) if typ else {}


def record_damage_poses(db,base,seq,stats):
    # A trigger often has a zero-damage box before the actual strike.
    # A multi-power sequence has no single scalar.
    stats.pop("damage",None)
    powers=set()
    for first,end,p,f in spans(seq):
        if not f["aflags"]&0x9e:continue
        if not f["damage"] and not (base[1]<600 and f["attack"] and f["aflags"]&128):continue
        db.put("damage_pose",(*base,p),FILE,dict(
            base_damage=f["damage"],boxed=bool(f["attack"]),
            attack_flags=f["aflags"],first=first,end=end))
        if f["attack"] and f["damage"]:powers.add(f["damage"])
    if len(powers)==1:stats["damage"]=next(iter(powers))


def pattern_rows(db,patterns):
    names={};by_image=defaultdict(list)
    for ch,actions in sorted(patterns.items()):
        for act,ss in sorted(actions.items()):
            if not 300<=act<2000:continue
            action_flags=[]
            gp=False
            types=set()
            for s,seq in enumerate(ss):
                base=ch,act,s
                stats=pattern_stats(seq)
                if 500<=act<600 or 800<=act<1000:
                    record_damage_poses(db,base,seq,stats)
                db.put("pattern",base,FILE,stats)
                names[base]=stats
                guard=[]
                for start,end,p,f in spans(seq):
                    if f["fflags"]&512:gp=True
                    # Runtime object code may build boxes dynamically (e.g.
                    # 18/803). Its PAT still supplies the guard bits. Do
                    # not treat a box-less fighter's inactive poses this way.
                    if not f["attack"] and act<800:continue
                    part=guard_data(f["aflags"])
                    if not part:continue
                    db.put("guard_pose",(*base,p),FILE,part)
                    by_image[ch,act,f["image"]+85].append(part)
                    guard.append(part)
                action_flags+=guard
                db.put("guard_seq",base,FILE,consensus(guard,G))
                for segment,(a,b,props) in enumerate(merge_parts(seq,
                        lambda f:guard_data(f["aflags"]) if f["attack"] or act>=800 else {})):
                    db.put("guard_part",(*base,segment),FILE,
                           dict(props,sequence=s,part=segment,first=a,end=b,body=act))
                if 500<=act<700:
                    for part,(a,b,props) in enumerate(merge_parts(seq,counter_mask)):
                        types.add(props["counter_type"])
                        db.put("counter_span",(*base,part),FILE,dict(props,first=a,end=b,sequence=s))
            db.put("guard",(ch,act),FILE,consensus(action_flags,G))
            if 500<=act<700:
                db.put("counter",(ch,act),FILE,dict(guard_point=gp,
                      counter=True if types else None,
                      counter_type=next(iter(types)) if len(types)==1 else None))
            db.row("posture",ch,act)
    for key,parts in by_image.items():
        db.put("guard_image",key,FILE,consensus(parts,G))
    return names

# Semantics in common/spellcard.cv1. Set positive facts only; absence
# from the description is not proof that an effect is impossible.
SYSTEM=(
    "knockback invincible","spirit_restore","time_stop","dash_cancel","permanent damage_reduce",
    "permanent regen","barrier","projectile","guard_crush","draw_two","permanent speed_up",
    "destroy","usable_in_guard pushback","usable_in_guard guard_cancel invincible",
    "toggle_weather","heal","trap","armor","permanent attack_up defense_down",
    "stack third_use","quake")
PURPOSE=("escape","spirit_restore","time_stop","cancel_into_dash","permanent_damage_reduction",
         "spirit_regeneration","projectile_shield","homing_attack","crush","draw_two","movement_speed",
         "destroy_front_card","guard_push","invulnerable_guard_counter","start_or_end_weather",
         "heal","ground_trap","super_armor","trade_defense_for_attack","third_use_buff","earthquake")
# Explicit text semantics, not a search for any occurrence of "counter".
# Key: character, card ID. Sequence-specific bindings below only.
HOLD={(0,100),(1,102),(3,108),(4,113),(6,105),(6,109),(8,107),(12,110),(16,100),(13,103),(13,106),(14,106),(18,102),(18,110)}
BRANCH={(5,102),(11,110)}
STEER={(3,208),(11,206),(7,106),(8,107),(13,110)}
GUARD_INSTALL={(13,208)}
def card_and_weather(db,cards):
    for ch in range(20):
        for slot in range(5):
            m=SKILL_SLOT_MOTION[ch].get(slot)
            db.put("slot",(ch,slot),NATIVE,dict(valid=m is not None,motion=int(m) if m else None))
    for (ch,cid),(name,kind,cost,text) in cards.items():
        if ch==-1:
            if cid not in range(21):raise ValueError("unexpected system card")
            db.put("system",(cid,),FILE,dict(cost=cost,**{n:1 for n in SYSTEM[cid].split()}))
            db.meta["system_purpose"][cid]=PURPOSE[cid]
        db.put("card",(ch,cid),FILE,dict(kind=kind,cost=cost))
        if 100<=cid<200:
            n=len(SKILL_SLOT_MOTION[ch])
            slot=(cid-100)%n
            alt=(cid-100)//n
            db.put("card",(ch,cid),FILE,dict(slot=slot,variant=alt))
            idx=v14.card_row(ch,cid)
            if idx:
                # This flag concerns playing the CARD, not executing its
                # motion. No inference from b/c suffix for mixed aliases.
                db.put("card",(ch,cid),FILE,dict(declared_air=int(v14.CARD_HAS_AIR_ACT_V14[idx])))
    if len(db.tables["system"])!=21 or sum(100<=k[1]<200 for k in cards)!=243:
        raise ValueError("incomplete CV1 set")
    for wx in range(w.CLEAR+1):
        fact=dict(zip(w.EFFECTS_V14,w.EFFECT_TABLE_V14[wx].tolist()))
        db.put("weather",(wx,),NATIVE,fact)
        # Same PUBLIC near-zone definitions as the V15 observer. Expose
        # no end threshold for a concealed Aurora or for clear skies.
        cap=int(w.WEATHER_MAX_COUNTER[wx])
        if wx!=w.CLEAR:
            db.put("weather",(wx,),NATIVE,
                   dict(ceiling=cap,near_start=800,near_end=cap//5 if wx!=w.AURORA else None))


def parse_replays(db,path):
    starts=Counter();hit=defaultdict(set)
    images=defaultdict(set)
    links=defaultdict(set)
    with path.open(encoding="utf-8") as f:
        for line in f:
            doc=json.loads(line)
            for c,a,air,n in doc["starts"]:
                starts[c,a,air]+=n
            for _,_,c,owner,seq,_,k,b,air,previous,wx,n,event in doc["events"]:
                if k!="hit" or not event or wx==13:continue
                obj,a,s,p,im,af=event
                if a<300:continue
                if obj and guard_data(af):
                    # Use only the attacking object's flags from non-guard
                    # contacts. Never infer a stance from a defender label.
                    images[c,a,im].add(af)
                    if 300<=owner<700:
                        links[c,a,owner,seq,im].add(af)
                if previous in (97,98,99):
                    # A hit during a floor bounce is not automatic proof
                    # of a downed-state attack.
                    continue
                hit[c,a].add(int(air))
    for key,flags in images.items():
        db.put("guard_image",key,NATIVE,consensus([guard_data(x) for x in flags],G))
    for key,flags in links.items():
        db.put("guard_link",key,NATIVE,consensus([guard_data(x) for x in flags],G))
    return starts,hit


def file_controls(db,patterns,cards):
    for c,acts in patterns.items():
        for a,ss in sorted(acts.items()):
            if not 300<=a<700:continue
            cid=None
            if 500<=a<600 and skill_slot(a) in SKILL_SLOT_MOTION[c] and (a-500)%20//5<=2:
                cid=100+skill_slot(a)+len(SKILL_SLOT_MOTION[c])*((a-500)%20//5)
            if 600<=a<690:cid=a-(450 if a>=650 else 400)
            for s,part in enumerate(ss):
                props={}
                if (c,cid) in HOLD and s==0:
                    props["charge"]=True
                if (c,cid) in BRANCH and s in (0,1):
                    props["followup"]=True
                if (c,cid)==(11,206) and a==606 and s==6:
                    # CV1 explicitly describes horizontal input raising
                    # pursuit height. The sequence binding is from the
                    # directional native sweep (checked by steer_evidence).
                    props["steerable"]=True
                if (c,cid) in STEER-{(11,206)} and part["loop"]:
                    props["steerable"]=True
                if s==0 and len(ss)>1 and a in (301,302,304) and any(
                        f["aflags"]&0x80000 for f in ss[1]["frames"]):
                    props["charge"]=True
                if s==1 and a in (301,302,304) and any(
                        f["aflags"]&0x80000 for f in part["frames"]):
                    props["release"]=True
                if props:props["controllable"]=True
                db.put("control",(c,a,s),FILE,props)


def skill_rows(db,patterns,nominal,starts):
    for c,acts in patterns.items():
        for a,ss in acts.items():
            if not 500<=a<600:continue
            slot=skill_slot(a)
            alt=(a-500)%20//5
            if slot not in SKILL_SLOT_MOTION[c] or alt>=3:continue
            minimum=int(alt!=0)
            m=SKILL_SLOT_MOTION[c][slot]
            airborne=(alt in AIR_VARIANTS[c][m] if c in AIR_VARIANTS else None)
            if airborne is None and starts[c,a,1]:
                airborne=True
            for lv in range(minimum,5):
                # The PAT is a nominal physical template, not five
                # independently observed levels. Do not replicate it to Lv4.
                base=nominal[c,a,0]
                raw={k:x for k,x in base.items() if k in PHYS} if (
                    lv==minimum and len(ss)==1 and not base["loop"] and "startup" in base) else {}
                raw.pop("damage",None)  # Never promote a PAT pose into a whole-move HP loss.
                db.put("skill",(c,a,lv),FILE,raw)
                db.put("skill",(c,a,lv),NATIVE,dict(has_air_act=airborne))
                for seq in range(len(ss)):
                    fields=nominal[c,a,seq] if lv==minimum else {}
                    db.put("stage",(c,a,lv,seq),FILE,{k:x for k,x in fields.items() if k in PHYS and k!="damage"})
                    db.put("stage",(c,a,lv,seq),NATIVE,dict(has_air_act=airborne))
        for slot,m in SKILL_SLOT_MOTION[c].items():
            for alt in range(3):
                for button in (2,4):
                    for air in (False,True):
                        for lv in range(int(alt!=0),5):
                            key=(c,slot,alt,button,air,lv)
                            db.row("input",*key)
                            if c in AIR_VARIANTS:
                                valid=alt in AIR_VARIANTS[c][m]
                                db.put("input",key,NATIVE,dict(legal=not air or valid,has_air_act=valid))


def posture_rows(db,patterns,starts,hit,routing):
    for (c,a) in list(db.tables["posture"]):
        possible=set(hit[c,a])
        fields={}
        if a<800:
            for air,n in ((0,"can_ground"),(1,"can_air")):
                if starts[c,a,air]:fields[n]=True
        if (c,a) in routing:
            # Family-level permissions. 'input' retains actual per-button
            # action IDs, including the shared grounded/air 505/506.
            fields.update(routing[c,a])
        if 500<=a<600 and c in AIR_VARIANTS and skill_slot(a) in SKILL_SLOT_MOTION[c]:
            m=SKILL_SLOT_MOTION[c][skill_slot(a)]
            alt=(a-500)%20//5
            if alt<3:
                fields.update(can_ground=True,can_air=alt in AIR_VARIANTS[c][m])
                if not fields["can_air"]:fields["launch"]=1
        if 0 in possible:fields["hit_ground"]=True
        if 1 in possible:fields["hit_air"]=True
        if possible=={0,1}:fields["hit_type"]=3
        db.put("posture",(c,a),NATIVE,fields)

def probe_files(folder):
    meta=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    for i,job in enumerate(meta["jobs"]):
        path=folder/f"{i:05}.json"
        if not path.exists():
            raise ValueError(f"missing receipt {path}")
        rec=json.loads(path.read_text(encoding="utf-8"))
        if rec["case"]!=job:
            raise ValueError("receipt identity")
        if "events" in rec:
            yield from rec["events"]
        else:
            yield rec


def key_for(job):
    return job["ch"],job["slot"],job["alt"],job["button"],int(job["air"]),job["lv"]


def _confirmed_zero_throw(frames):
    """Not a whiff: attack box, throw flag, one new combo hit, hurt
    reaction and recovery, with both damage and lost HP exactly zero."""
    if not frames or frames[-1][0]!=0 or frames[-1][11]!=0:return False
    if any(p[12]!=10000 or p[10] or p[9]>1 for p in frames):return False
    return any(not frames[t-1][9] and p[9]==1 and p[6] and p[5]&128
               and 50<=p[11]<150 for t,p in enumerate(frames[1:-30],1))


def metrics(r):
    """Reference dummy protocol. Empty = projected contact envelope at
    clear weather, including delayed objects; open = realized burst. These
    are observations, not theoretical maxima or estimates from another Lv."""
    if not r["ok"]:return {}
    f=r["frames"]
    mode=r["case"]["mode"]
    acts=r["actual"]
    if not f or r["end"]!=2:return {}
    ret={}
    if mode=="empty" and not r["contact"]:
        end=next((i for i,k in enumerate(f) if k[0]!=acts),None)
        if end is None:return {}
        body=f[:end]
        hit={i for i,k in enumerate(body) if k[6]}
        # 899 remains present between attacks: its zero-flag cosmetic
        # boxes must neither extend active time nor censor the last pose.
        objects=[o for o in r["objects"] if any(p[1]&0x9e for p in o["active"])]
        obj_hit={p[0] for o in objects for p in o["active"] if p[1]&0x9e}
        active=hit|obj_hit
        ret["armor_frames"]=sum(bool(k[4]&0x80) for k in body)
        ret["proj_count"]=len(objects)
        if active:
            first=min(active);last=max(active)
            ret["startup"]=first
            ret["invul_startup"]=sum(k[4]&0x6000==0x6000 for k in body[:first])
            reaches=[]
            x,y,face=r["origin"]
            for i in hit:
                for l,t,right,bottom in body[i][17]:
                    reaches.append([max((right-x)*face,(l-x)*face),-t-y,bottom+y])
            reaches.extend(o["reach"] for o in objects if "reach" in o)
            complete=all(o["stop"]<len(f)-1 or (o["a"]==899 and
                         max(p[0] for p in o["active"] if p[1]&0x9e)<len(f)-2)
                         for o in objects)
            if complete:
                ret.update(active=len(active),recovery=max(0,end-last-1),
                    invul_active=sum(i<end and body[i][4]&0x6000==0x6000 for i in active))
                if reaches:
                    ret.update(zip(PHYS[3:6],map(max,zip(*reaches))))
    elif mode=="open":
        # No hit is not evidence that a skill does zero damage.
        if any(50<=k[11]<150 for k in f) and min(k[12] for k in f)<10000:
            ret.update(damage=10000-min(k[12] for k in f),hit_count=max(k[9] for k in f))
            if ret["hit_count"]==0:
                ret.pop("hit_count")
        elif _confirmed_zero_throw(f):
            ret.update(damage=0,hit_count=1)
    elif mode in ("stand","crouch","air"):
        blocked=[a for a in r["contacts"] if 150<=a[1]<=166]
        if blocked:
            ret["spirit_dmg"]=sum(max(-k[3],0) for k in blocked)
    return ret


def observed_guards(r):
    # Never label a block from the defender's answer.
    return [guard_data(k[5]) for k in r["frames"] if k[0]==r["actual"] and k[6] and k[5]]+[
        guard_data(v[1]) for o in r["objects"] for v in o["active"] if v[1]]


def wave_stats(records):
    """Onsets of *different bodies* and rearming of one body are not
    the same clock. Require identical waves on independent casts."""
    by=defaultdict(list)
    for record in records:
        groups=defaultdict(Counter)
        for ob in record["objects"]:
            first=next((i for i,af,_ in ob["active"] if af&0x9e),None)
            if first is not None and 800<=ob["a"]<1000:
                groups[ob["a"]][first]+=1
        for key,series in groups.items():
            by[key].append(tuple(sorted(series.items())))
    for oid,examples in by.items():
        if len(examples)<2:continue
        for number in range(min(map(len,examples))):
            samples=[dict(offset=v[number][0],simultaneous_onsets=v[number][1],
                         until_next=v[number+1][0]-v[number][0] if number+1<len(v) else None)
                     for v in examples]
            agreed=consensus(samples,SCHEMA["wave"]["cols"])
            if "offset" not in agreed:break
            yield oid,number,agreed


def obj_stats(records):
    """One entry per owner action and object family. Ignore visual
    particles of the same id. Truncated lifetimes are lower bounds only.
    'simultaneous' concerns distinct coexisting attack-bearing identities,
    not a second copy of the same spell cast or an effect sprite."""
    by_id=defaultdict(list)
    for r in records:
        groups=defaultdict(list)
        for ob in r["objects"]:
            if not 800<=ob["a"]<1000:continue
            live=[p for p,flags,count in ob["active"] if flags&0x9e]
            if live:groups[ob["a"]].append((ob,live))
        for oid,instances in groups.items():
            by_id[oid].append((r,instances))
    for oid,batch in by_id.items():
        life=[];delays=[];span=[];gaps=[]
        simultaneous=False
        censored=False
        lower=[]
        for r,instances in batch:
            first=min(o["start"] for o,_ in instances)
            end=max(o["stop"] for o,_ in instances)
            lower.append(end-first+1)
            if end==len(r["frames"])-1:censored=True
            if not r["contact"] and end<len(r["frames"])-1:
                span.append(end-first+1)
            for o,live in instances:
                delays.append(live[0]-o["start"])
                if o["stop"]<len(r["frames"])-1 and not r["contact"]:
                    life.append(o["stop"]-o["start"]+1)
                edges=[live[0]]+[j for i,j in zip(live,live[1:]) if j>i+1]
                gaps.extend(b-a for a,b in zip(edges,edges[1:]))
                if any(other is not o and max(other["start"],o["start"])<=min(other["stop"],o["stop"])
                       for other,_ in instances):
                    simultaneous=True
        def invariant(xs):
            return xs[0] if len(xs)>=2 and len(set(xs))==1 else None
        yield oid,dict(object=oid,observations=len(batch),first_delay=invariant(delays),
                       lifetime=None if censored else invariant(life),
                       span=None if censored else invariant(span),observed_span=max(lower),
                       interval=invariant(gaps),simultaneous=True if simultaneous else None)


def _stage_observation(batch):
    """A stage is identified by the actual action sequence. Do not fold
    several visits to a looping sequence into one invented duration."""
    observed=defaultdict(list)
    for r in batch:
        if r["case"]["mode"]!="empty" or r["contact"]:continue
        rows=[]
        for t,k in enumerate(r["frames"]):
            if k[0]!=r["actual"]:break
            rows.append(k)
        if len(rows)==len(r["frames"]):continue
        for seq in sorted({a[1] for a in rows}):
            indices=[i for i,z in enumerate(rows) if z[1]==seq]
            if not indices or len(indices)!=indices[-1]-indices[0]+1:continue
            block=rows[indices[0]:indices[-1]+1]
            active=[i for i,z in enumerate(block) if z[6]]
            data={"armor_frames":sum(bool(x[4]&128)for x in block)}
            if active:
                data.update(startup=active[0],active=len(active),recovery=len(block)-active[-1]-1,
                    invul_startup=sum(k[4]&0x6000==0x6000 for k in block[:active[0]]),
                    invul_active=sum(block[i][4]&0x6000==0x6000 for i in active))
            observed[seq].append(data)
    return observed


def supplement_controls(db,patterns):
    # These are command-level CV1 facts, not inferred from a long
    # animation. Unknown phase remains unknown when the file doesn't say.
    for (ch,a,seq),row in db.tables["control"].items():
        if a in (320,321,322,323) and seq==0 and a+1 in patterns[ch]:
            db.put("control",(ch,a,seq),FILE,dict(followup=True,controllable=True))
        if ch==5 and a in (540,541) and seq in (0,1):
            db.put("control",(ch,a,seq),FILE,dict(followup=True,controllable=True))


def ingest(db,patterns,folders):
    measured=defaultdict(list)
    by_action=defaultdict(list)
    routings=defaultdict(lambda:defaultdict(set))
    effects=defaultdict(list)
    obj_guards=defaultdict(list)
    body_guards=defaultdict(list)
    links=defaultdict(set)
    rejected=[]
    for folder in folders:
        for r in probe_files(folder):
            j=r["case"];ch=j["ch"];a=r["actual"]
            if not r["ok"]:
                rejected.append(dict(folder=folder.name,case=j,actual=a))
                continue
            if j["mode"]=="effect":
                effects[ch,a].append(r)
                continue
            if "slot" in j:
                measured[key_for(j)].append(r)
                if j["mode"]=="empty" and ch in AIR_VARIANTS:
                    effects[ch,a].append(r)
                routings[ch,j["slot"],j["alt"]][j["air"]].add(a)
            for o in r["objects"]:
                if not o["active"]:continue
                for _,af,_ in o["active"]:
                    if af:
                        obj_guards[ch,o["a"]].append(guard_data(af))
                links[ch,a].add(o["a"])
            body_guards[ch,a].extend(observed_guards(r))
    per_stage=defaultdict(list)
    for key,batch in measured.items():
        ids={r["actual"] for r in batch}
        if len(ids)!=1:continue
        for seq,parts in _stage_observation(batch).items():
            per_stage[key[0],next(iter(ids)),key[-1],seq].extend(parts)
    for k,samples in sorted(per_stage.items()):
        db.put("stage",k,NATIVE,consensus(samples,PHYS))
    routing={}
    for (c,slot,alt),sides in routings.items():
        for airborne,ids in sides.items():
            for a in ids:
                info=routing.setdefault((c,a),{})
                info["can_air" if airborne else "can_ground"]=True
                if len(sides)==2:
                    info["launch"]=4 if sides[0]&sides[1] else 3
    for key,batch in measured.items():
        c,slot,alt,b,air,lv=key
        actuals={r["actual"] for r in batch}
        if len(actuals)!=1:
            db.notes.append(dict(issue="ambiguous_route",key=key,actions=sorted(actuals)))
            continue
        a=next(iter(actuals))
        obs={"action":a,"legal":True}
        if c in AIR_VARIANTS:
            obs["has_air_act"]=alt in AIR_VARIANTS[c][SKILL_SLOT_MOTION[c][slot]]
        elif routings[c,slot,alt].get(True):
            obs["has_air_act"]=True
        vals=defaultdict(set)
        for r in batch:
            for field,value in metrics(r).items():
                vals[field].add(value)
        for field,numbers in vals.items():
            if len(numbers)==1:
                obs[field]=next(iter(numbers))
            else:
                db.notes.append(dict(issue="unstable_field",key=key,field=field,values=sorted(numbers)))
        db.put("input",key,NATIVE,obs)
        by_action[c,a,lv].append(obs)
    # Per-action fallbacks must not select B over C or the grounded
    # over the airborne variant when the two have different costs.
    for key,profiles in by_action.items():
        same=consensus(profiles,PHYS)
        for field in PHYS:
            if len(profiles)>1 and field not in same and any(field in v for v in profiles):
                db.row("skill",*key).pop(field,None)
                db.notes.append(dict(issue="shared_action",key=key,field=field))
        db.put("skill",key,NATIVE,same)
    for votes in (obj_guards,body_guards):
        for key,parts in votes.items():
            common=consensus(parts,G)
            db.put("guard",key,NATIVE,common)
    for (ch,a),batch in effects.items():
        for oid,n,values in wave_stats(batch):
            db.put("wave",(ch,a,oid,n),NATIVE,values)
        for oid,stats in obj_stats(batch):
            db.put("effect",(ch,a,oid),NATIVE,stats)
        timers=[max(v for _,v in r["tail"]) for r in batch if r.get("tail") and r["tail"][-1][1]==0]
        if ch==5 and a in (602,605):
            dur=timers[0] if len(timers)>=2 and len(set(timers))==1 and timers[0]>0 else None
            db.put("effect",(ch,a,-1),NATIVE,dict(lifetime=dur,observations=len(timers)))
    db.meta["links"]=[[*k,sorted(v)] for k,v in sorted(links.items())]
    return routing,rejected,set(by_action)

def add_fieldscan(db,folder,protected):
    """Conservative cross-match consensus. Never derive guard bits from
    correct/wrong outcomes or propagate nominal damage to other levels."""
    src=folder/"poses.jsonl"
    if hashlib.sha256(src.read_bytes()).hexdigest()!=json.loads((folder/"manifest.json").read_text())["sha"]:
        raise ValueError("field scan digest")
    incidence=defaultdict(set)
    routed=defaultdict(set)
    levels=defaultdict(set)
    witnesses=defaultdict(set)
    flags=defaultdict(set)
    routes=defaultdict(set)
    for line in src.read_text(encoding="utf-8").splitlines():
        doc=json.loads(line);stem=doc["stem"]
        for c,a,lv,air,b,fields in doc.get("levels",()):
            if b and c not in AIR_VARIANTS:
                key=c,skill_slot(a),(a-500)%20//5,b,air,lv
                routes[key].add(a);routed[key].add(stem)
            for name,value in fields.items():
                key=c,a,lv,name
                levels[key].add(value)
                witnesses[key].add(stem)
        for c,a,s,obj,af,n in doc.get("spawns",()):
            key=c,a,s,obj
            flags[key].add(af)
            incidence[key].add(stem)
    for (c,a,lv,name),values in levels.items():
        if (c,a,lv) in protected:continue
        if len(values)==1 and len(witnesses[c,a,lv,name])>=2:
            db.put("skill",(c,a,lv),NATIVE,{name:next(iter(values))})
    for key,ids in routes.items():
        if len(ids)!=1 or len(routed[key])<2:continue
        c,slot,alt,b,air,lv=key
        action=next(iter(ids))
        if (c,action,lv) in protected or "action" in db.row("input",*key):continue
        db.put("input",key,NATIVE,dict(action=action,legal=True,
                                     has_air_act=True if air else None))
    # Owner -> object links observed on at least two different matches.
    # Reject a property on which contributing observations disagree.
    linked=defaultdict(list)
    phased=defaultdict(list)
    for (c,a,s,obj),seen in sorted(flags.items()):
        support=len(incidence[c,a,s,obj])
        if support<2:continue
        props=consensus([guard_data(af) for af in seen],G)
        if not props:continue
        db.put("spawn",(c,a,s,obj),NATIVE,dict(props,object=obj,matches=support))
        # A system card and Youmu's autonomous delayed copy can be
        # present during an unrelated shot. Retain their own keys, do
        # not promote them to that shot's intrinsic startup class.
        if obj>=1000 or (c==5 and obj==899 and not 560<=a<=573):continue
        linked[c,a].append(props)
        phased[c,a,s].append(props)
    for key,parts in phased.items():
        if not db.row("guard_seq",*key):
            db.put("guard_seq",key,NATIVE,consensus(parts,G))
    for key,parts in linked.items():
        if not db.row("guard",*key):
            db.put("guard",key,NATIVE,consensus(parts,G))
    db.meta["scan_sha256"]=hashlib.sha256(src.read_bytes()).hexdigest()


def add_public_routes(db,patterns):
    # A calibrated shared ID must not be silently attributed to B.
    # For other roles use measured PAT onset variants only at the
    # corresponding level; no copying through unknown equipment.
    for key,row in db.tables["input"].items():
        if "action" not in row:continue
        c,slot,v,b,air,lv=key
        if c in AIR_VARIANTS or c in (4,11,12,17) and b==2 and v==0 and not air:continue
        if "legal" not in row or not row["legal"][0]:continue
        a=int(row["action"][0])
        sample=db.tables["skill"].get((c,a,lv),{})
        for col,pair in sample.items():
            if col not in row:row[col]=pair
    # A full hit on the floor and a full hit in the air are positive
    # evidence. The inverse (not seeing a hit) proves nothing.
    for k,row in db.tables["posture"].items():
        if "launch" not in row and "can_ground" in row and "can_air" in row:
            if row["can_ground"][0] and row["can_air"][0]:
                db.put("posture",k,NATIVE,dict(launch=4))
    for c,mm in patterns.items():
        for a in mm:
            if not 300<=a<700:continue
            if 300<=a<=420 and a not in (399,409,419,420):
                # Nominal command identities explicitly defined in Action.hpp.
                ground={300,301,302,303,304,305,311,320,321,322,323,324,330,331,332,400,401,402,403,407,408,410,411,412,413,418}
                air={306,307,308,309,325,404,405,406,414,415,416,417}
                if a in ground|air:
                    facts=db.row("posture",c,a)
                    if not (facts.get("can_air",(0,))[0] and a in ground or
                            facts.get("can_ground",(0,))[0] and a in air):
                        db.put("posture",(c,a),FILE,
                            dict(can_ground=a in ground,can_air=a in air,launch=2 if a in air else 1))
            if c==11 and a in (540,541,542,543,545,546,547,548,603,653):
                # CV1 102,106,203 explicitly say 空中専用.
                db.put("posture",(c,a),FILE,dict(can_ground=False,can_air=True,launch=2))


def counter_evidence(db,folder):
    events=[]
    for r in probe_files(folder):
        if not r["ok"]:continue
        j=r["case"];c,a=j["ch"],r["actual"]
        frames=r["frames"]
        if j["source"]=="control":
            typ=0
            for index,f in enumerate(frames):
                if f[0]!=a:break
                typ|=int(bool(f[4]&0x38000))+2*int(bool(f[4]&0x40000))
            if typ:
                db.put("counter",(c,a),NATIVE,dict(counter_type=typ,counter=True))
                indices=[i for i,f in enumerate(frames) if f[0]==a and f[1]==0 and f[4]&0x78000]
                if indices and len(indices)==indices[-1]-indices[0]+1:
                    db.put("counter_span",(c,a,0,0),NATIVE,
                           dict(sequence=0,first=indices[0],end=indices[-1]+1,counter_type=typ,
                                strike=bool(typ&1),projectile=bool(typ&2)))
        events.append(dict(ch=c,action=a,case=j["source"],gap=j.get("gap",57),
                           response=j.get("response"),branch=max(f[1] for f in frames if f[0]==a),
                           hp_lost=10000-min(k[8] for k in frames),dummy_lost=10000-min(k[12] for k in frames)))
    return events


def conditional_profiles(db,folders):
    # Ranges are distinct conditions; never replace a miss in one
    # situation with a zero, or another situation's hit count.
    candidates=defaultdict(list)
    for profile,name in enumerate(("calibrate","range-data")):
        if name not in folders:continue
        for r in probe_files(folders[name]):
            if not r["ok"]:continue
            j=r["case"]
            key=(*key_for(j),profile)
            values=metrics(r)
            if j["mode"]=="open" and not _trial_metrics(r):
                values.pop("damage",None)
                values.pop("hit_count",None)
            candidates[key].append(values)
    for k,measurements in candidates.items():
        found={}
        for name in PHYS:
            values={v[name] for v in measurements if name in v}
            if len(values)==1:found[name]=next(iter(values))
        db.put("condition",k,NATIVE,found)


# Damage has three units. PAT stores unscaled attack properties *per pose*,
# HP loss is measured *per cast*. Repeated active poses are not extra hits.
# In particular a single price in a PAT does NOT imply a single-hit move.
def _armed_links(r):
    """Only a new, attack-bearing object on this exact skill/level.
    Replays that associate an object without a grade are not grade evidence.
    """
    for ob in r["objects"]:
        oid=ob["a"]
        if not 800<=oid<1000:continue
        if oid==899 and r["case"]["ch"]==5 and not 560<=r["actual"]<=573:continue
        for _,flags,_ in ob["active"]:
            if flags&0x9e:yield oid,flags


def _first_debit(r):
    """Two simultaneous hits are not one measurement of a pose's power."""
    for t,f in enumerate(r["frames"]):
        loss=10000-f[12]
        if loss>0:
            # A counter's non-damaging capture can add a hit first.
            # Require a separate frame, zero prior HP loss and an exact
            # +1 counter change, not a simultaneous two-hit debit.
            prior=r["frames"][t-1] if t else None
            capture=(r["case"]["mode"]=="counter" and prior and
                     prior[10]==0 and prior[9]>0 and f[9]==prior[9]+1)
            if (f[9]==1 or capture) and f[10]==loss:
                return t,loss
            break
    if _confirmed_zero_throw(r["frames"]):
        return next(t for t,p in enumerate(r["frames"]) if p[9]),0
    return None,None


def _first_sources(r,t):
    """Actual attack identity, independent of amount. No damage-based
    closest-match guessing. The object can leave its box on contact."""
    f=r["frames"][t]
    if f[0]==r["actual"] and f[6]:
        yield f[0],f[5],f[1],f[2]
    for ob in r["objects"]:
        if not 800<=ob["a"]<1000:continue
        if any(u==t and flag==1 for u,flag in ob["contacts"]):
            for u,flags,_ in ob["active"]:
                if t-1<=u<=t and flags&0x9e:
                    seq,pose=ob.get("poses",{}).get(str(u),(-1,-1))
                    if seq<0 or pose<0:seq=pose=None
                    yield ob["a"],flags,seq,pose


def _damage_index(db):
    # A dynamically-created box is legal evidence only if the object
    # family AND its active flags were seen in a controlled trial.
    body=defaultdict(list)
    obj=defaultdict(list)
    for key,row in db.tables["damage_pose"].items():
        c,a,s,p=key
        flags=int(row["attack_flags"][0])
        if a<800:
            if row["boxed"][0]:body[c,a].append(key)
        else:
            # Include ALL poses compatible with a witnessed active flag.
            # 4/815 has the same flags on a dynamic 500 and a boxed 400.
            obj[c,a,flags].append(key)
    return body,obj


def _power(db,pose):
    return int(db.tables["damage_pose"][pose]["base_damage"][0])


def _first_prices(db,r,objects,t):
    c=r["case"]["ch"]
    prices=set()
    for source,af,s,p in _first_sources(r,t):
        if s is not None:
            pk=c,source,s,p
            entry=db.tables["damage_pose"].get(pk)
            if entry and (entry["boxed"][0] or source>=800) and entry["attack_flags"][0]==af:
                prices.add((source,_power(db,pk)))
        else:
            for pk in objects.get((c,source,af),()):
                prices.add((source,_power(db,pk)))
    return sorted(prices)


def _price_family(c,a,source,price):
    # Never pool two substitutions, characters or different sources.
    # B/C that generate the very same named object can share its price.
    return c,(a-500)//5,source,price


def _scaled(price,level):
    amount,rem=divmod(price*(10+level),10)
    return None if rem else amount  # no guessed rounding


def _common_price(rows,col):
    if not rows or any(col not in row for row in rows):return None
    vals={r[col][0] for r in rows}
    if len(vals)!=1:return None
    return next(iter(vals)),int(np.bitwise_or.reduce([r[col][1] for r in rows]))


def _summarize_prices(out,rows,cols):
    for name in cols:
        val=_common_price(rows,name)
        if val is not None:out[name]=val


def active_at_cut(r):
    """Do not turn a truncated orbit/mine into a known lifetime total.
    Youmu's 899 persists between commands even after returning to idle."""
    last=len(r["frames"])-1
    for o in r["objects"]:
        if o["stop"]!=last:continue
        live=[i for i,af,_ in o["active"] if af&0x9e]
        if not live:continue
        if r["case"]["ch"]==5 and o["a"]==899 and max(live)<last-2:continue
        return True
    return False


def _trial_metrics(r):
    """Reference burst at given geometry, not theoretical maximum.
    Include delayed objects. Do not count a miss, KO, or cut-off hit.
    """
    j=r["case"]
    # An induced counter can establish a conditional price only.
    if not r["ok"] or j["mode"] not in ("open","counter"):return {}
    m=metrics(dict(r,case=dict(j,mode="open")))
    if "damage" not in m or active_at_cut(r):return {}
    if r["actual"]!=j.get("expect",r["actual"]):return {}
    f=r["frames"]
    if (r["start"]["opp"]!=0 or f[0][12]!=10000 or f[-1][12]<=0
            or f[-1][0]>=300 or 50<=f[-1][11]<167 or f[-1][7]
            or any(150<=p[11]<=166 for p in f)):return {}
    losses=[-p[2] for p in r["contacts"] if p[2]<0]
    if sum(losses)!=m["damage"]:return {}
    return dict(burst_damage=m["damage"],hit_count=m.get("hit_count"))


def _trials_for_damage(db,folders,objects):
    by_input=defaultdict(set)
    trials=defaultdict(list)
    confirmed=defaultdict(set)
    blocked=set()
    observed=defaultdict(set)
    ledger=[]
    labels=[p.name for p in folders]
    db.meta["damage_profiles"]=labels
    for profile,folder in enumerate(folders):
        for number,r in enumerate(probe_files(folder)):
            j=r["case"]
            if j["mode"]=="open" and "expect" in j and (not r["ok"] or j["expect"]!=r["actual"]):
                db.notes.append(dict(issue="damage_route",profile=folder.name,number=number,
                                     key=key_for(j),expected=j["expect"],actual=r["actual"]))
                continue
            if not r["ok"] or "slot" not in j or j["mode"] not in ("empty","open","counter"):continue
            k=key_for(j)
            c,slot,alt,button,air,lv=k
            a=r["actual"]
            if not (500<=a<600 and (a-500)//5==4*slot+alt and
                    (c,a,lv) in db.tables["skill"] and j.get("expect",a)==a):continue
            if j["mode"]!="empty" and r["start"]["skills"][slot+alt*len(SKILL_SLOT_MOTION[c])]!=lv:
                raise ValueError(("bad level",folder,number,k))
            counter=j["mode"]=="counter"
            if counter and not db.row("counter",c,a).get("counter",(0,))[0]:continue
            by_input[k,a].update(_armed_links(r))
            if j["mode"]=="empty":continue
            data=_trial_metrics(r)
            t,debit=_first_debit(r)
            snap=dict(action=a,gap=r["start"]["opp_x"]-r["start"]["x"],
                      height=r["start"]["y"],frames=len(r["frames"]),
                      observed_loss=metrics(dict(r,case=dict(j,mode="open"))).get("damage"),
                      active_at_cut=active_at_cut(r),first_hit_damage=debit,**data)
            if counter:
                trigger={"control":0,"strike":1,"shot":2}[j["source"]]
                response=j.get("response",8 if trigger==1 else 0)
                ck=c,a,lv,button,trigger,response,j.get("gap",57)
                db.put("damage_counter",ck,NATIVE,dict(first_hit_damage=debit,**data))
            else:
                label=folder.name
                if j.get("trial",0):
                    label+=f":{j['trial']}"
                    if label not in labels:labels.append(label)
                db.put("damage_trial",(*k,labels.index(label)),NATIVE,snap)
                if data:trials[k].append((a,data))
            prices=_first_prices(db,r,objects,t) if debit is not None else []
            status="no_isolated_debit"
            if debit is not None:
                status="unresolved_source"
                if len(prices)==1:
                    src,price=prices[0]
                    group=_price_family(c,a,src,price)
                    observed[c,a,lv,src,price].add(debit)
                    expect=_scaled(price,lv)
                    if expect==debit:
                        confirmed[group].add(lv)
                        status="match"
                    else:
                        blocked.add(group)
                        status="mismatch"
                        db.notes.append(dict(issue="skill_scaling",key=k,source=src,
                                             nominal=price,calculated=expect,measured=debit))
                elif prices:status="ambiguous_source"
            ledger.append(dict(folder=folder.name,number=number,key=k,prices=prices,mode=j["mode"],
                               status=status,**snap))
    return by_input,trials,confirmed,blocked,observed,ledger


def build_damage(db,folders):
    """Separate nominal per-hit values from empirical whole-cast results.
    A formula is enabled by an isolated nonzero-grade witness of this
    specific power, never by observing a total divisible by its hit count.
    """
    body,objects=_damage_index(db)
    by_input,trials,confirmed,blocked,debits,ledger=_trials_for_damage(db,folders,objects)
    enabled={key for key,levels in confirmed.items() if any(levels)}-blocked
    routed=defaultdict(list)
    for k,row in db.tables["input"].items():
        if "action" in row and row.get("legal",(0,))[0]:
            routed[k[0],int(row["action"][0]),k[-1]].append(k)
        db.row("damage_input",*k)
    for key in db.tables["skill"]:
        c,a,lv=key
        # Many zero-valued grab boxes only start a damaging script.
        # A PAT zero is NOT evidence that the throw deals zero.
        body_poses={p for p in body[c,a] if _power(db,p)>0 or
                    debits.get((c,a,lv,a,0))=={0}}
        source_poses=set(body_poses)
        per_input={}
        for k in routed[key]:
            poses=set(body_poses)
            for oid,af in by_input[k,a]:
                poses.update(objects.get((c,oid,af),()))
            per_input[k]=poses
            source_poses.update(poses)
        parts={}
        stages=defaultdict(list)
        for pose in sorted(source_poses):
            _,src,seq,p=pose
            power=_power(db,pose)
            pk=(*key,src,seq,p)
            provenance=FILE if src==a else FILE|NATIVE
            db.put("damage_part",pk,provenance,dict(
                source_action=src,sequence=seq,pose=p,base_damage=power))
            group=_price_family(c,a,src,power)
            direct=debits.get((c,a,lv,src,power),set())
            if group in blocked and len(direct)==1:
                # Some scripts (e.g. Reimu 821) do not scale normally.
                # On a contradiction, only a measurement of this exact
                # action/level/source/power may supply an amount.
                db.put("damage_part",pk,NATIVE,dict(hit_damage=next(iter(direct)),hit_method=3))
            elif group not in blocked and (lv==0 or group in enabled):
                # Level 0 is the PAT reference. Higher levels require a
                # validated rule and retain file+engine provenance.
                scaled=_scaled(power,lv)
                if scaled is not None:
                    db.put("damage_part",pk,provenance if not lv and not direct else FILE|NATIVE,
                           dict(hit_damage=scaled,hit_method=1 if not lv else 2))
            parts[pose]=db.row("damage_part",*pk)
            if src==a:stages[seq].append(parts[pose])
        for seq,entries in stages.items():
            result=_common_price(entries,"hit_damage")
            if result:db.row("stage",*key,seq)["damage"]=result
        total=db.row("damage",*key)
        _summarize_prices(total,list(parts.values()),DMG[:2])
        if "hit_damage" in total:_summarize_prices(total,list(parts.values()),["hit_method"])
        profiles=[]
        for k in routed[key]:
            rec=db.row("damage_input",*k)
            entries=[parts[p] for p in per_input[k]]
            _summarize_prices(rec,entries,DMG[:2])
            if "hit_damage" in rec:_summarize_prices(rec,entries,["hit_method"])
            observed=[d for actual,d in trials[k] if actual==a]
            if observed:
                db.put("damage_input",k,NATIVE,consensus(observed,DMG[2:]))
                for col in DMG[2:]:
                    if len({v.get(col) for v in observed})>1:
                        db.notes.append(dict(issue="variable_burst",key=k,field=col,
                                             values=[v.get(col) for v in observed]))
            profiles.append(rec)
        # A shared action cannot select the outcome of a hidden B/C, air
        # version or other branch. Missing evidence also breaks consensus.
        _summarize_prices(total,profiles,DMG[2:])
    for name,reference in (("skill","damage"),("input","damage_input")):
        for key,row in db.tables[name].items():
            info=db.tables[reference][key]
            for old,new in (("damage","burst_damage"),("hit_count","hit_count")):
                row.pop(old,None)
                if new in info:row[old]=info[new]
    db.meta["damage_rule"]="PAT * (10 + level) / 10; exact, isolated positive-grade witness; burst native only"
    db.meta["damage_enabled"]=[[*key,sorted(confirmed[key])] for key in sorted(enabled)]
    db.meta["damage_blocked"]=[list(key) for key in sorted(blocked)]
    return ledger


def damage_report(dest,db,ledger):
    """Keep one denominator for before/after; disclose multi-price moves
    and reference misses instead of turning all unresolved rows into zero."""
    prices=db.tables["damage"]
    inputs=db.tables["damage_input"]
    linked=defaultdict(set)
    body=defaultdict(set)
    objs=defaultdict(set)
    for k,row in db.tables["damage_part"].items():
        (body if k[3]<800 else objs)[k[:3]].add(int(row["base_damage"][0]))
        linked[k[:3]].add(int(row["base_damage"][0]))
    attempts=defaultdict(list)
    for r in ledger:
        if r["mode"]=="open":
            attempts[r["key"][0],r["action"],r["key"][-1]].append(r)
    def status(k):
        if "burst_damage" in prices[k]:return "measured"
        if any("burst_damage" in r for r in attempts[k]):return "variant_or_condition"
        if any(r["active_at_cut"] and r["observed_loss"] is not None for r in attempts[k]):
            return "active_at_cut"
        return "no_valid_hit" if attempts[k] else "not_measured"
    def counts(batch):
        return {field:sum(field in row for row in batch) for field in DMG}|{"keys":len(batch)}
    any_grade={k[:3] for k,v in db.tables["damage_part"].items() if "hit_damage" in v}
    data=dict(by_character={c:counts([row for k,row in prices.items() if k[0]==c])
                            for c in range(20)},by_action=counts(list(prices.values())),
              by_input=counts(list(inputs.values())),
              with_graded_part=len(any_grade),
              method=Counter(int(v["hit_method"][0]) for v in prices.values() if "hit_method" in v),
              price_keys=Counter("body+object" if body[k] and objs[k] else
                                 "body" if body[k] else "object" if objs[k] else
                                 "none" for k in prices),
              nominal=Counter("none" if not linked[k] else "one" if len(linked[k])==1
                              else "several" for k in prices),
              burst=Counter(status(k) for k in prices),
              first=Counter(r["status"] for r in ledger),
              enabled=len(db.meta["damage_enabled"]),blocked=db.meta["damage_blocked"],
              rejected=[n for n in db.notes if n["issue"]=="damage_route"],
              profiles=db.meta["damage_profiles"])
    (dest/"damage-summary.json").write_text(json.dumps(data,indent=1),encoding="utf-8")
    with (dest/"damage-ledger.jsonl").open("w",encoding="utf-8") as f:
        for item in ledger:
            f.write(json.dumps(item,separators=(",",":"))+"\n")
    with (dest/"damage.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        columns=DMG+["hit_method"]
        fields=[n+s for n in columns for s in ("","_known","_source")]
        writer.writerow(["char","name","action","level",*fields,"body_prices",
                         "object_prices","burst_status"])
        for k,row in sorted(prices.items()):
            cells=[]
            for col in columns:
                value,origin=row.get(col,(None,0))
                cells.extend([int(value) if origin else "",int(bool(origin)),
                              ("","file","native","both")[origin]])
            prices_in=lambda x:"|".join(map(str,sorted(x[k])))
            writer.writerow([k[0],NAMES[k[0]],*k[1:],*cells,prices_in(body),prices_in(objs),status(k)])
    lines=["# 03A · 分级伤害与实测扣血", "",
           "分母为原有的角色、动作 ID、合法表等级键，不按是否测到命中删行。下列均为已知格数。",
           "单值列只合并一致的段。多候选查 damage_part；同一姿态持续多帧不能重复累加。", "",
           "|角色|键数|基础单段|逐级单段|实测整招|段数|整招未知率|",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for c,d in [*data["by_character"].items(),(None,data["by_action"])]:
        name=f"{c} {NAMES[c]}" if c is not None else "合计"
        cells="|".join(str(d[k]) for k in DMG)
        lines.append(f"|{name}|{d['keys']}|{cells}|{1-d['burst_damage']/d['keys']:.2%}|")
    lines+=["","## 逐级单段规则的反例（实测优先，不向其他等级复制）","",
            "|档案 / 编号|角色、槽、改技、按钮、空中、等级|动作|来源|基础|计算|实测首个单段|",
            "|---|---|---:|---:|---:|---:|---:|"]
    for r in ledger:
        if r["status"]!="mismatch":continue
        oid,v=r["prices"][0]
        lines.append(f"|{r['folder']}/{r['number']:05}|{r['key']}|{r['action']}|{oid}|"
                     f"{v}|{_scaled(v,r['key'][-1])}|{r['first_hit_damage']}|")
    (dest/"DAMAGE.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def coverage_report(dest,db,coverage):
    lines=["# 03A · 各表逐列未知率","",
           "分母是该表实际建档的键，不含不存在的查询键；无效键所有数值均未知。"+
           "‘已知’按单元格统计；文件+实机表示一致或联合派生（含实机绑定对象及经实测验证的倍率）。游戏 PAT、CV1、系统/指令常量归文件；"+
           "受控游戏和游戏回放归实机。天气位和上限沿用 weather_table 的既有口径，临近点是观察器规则。",""]
    for key,spec in SCHEMA.items():
        data=db.tables[key];n=len(data)
        lines.extend([f"## {key} · {n} 行", "", "主键："+" / ".join(spec["keys"]), "",
                      "|列|未知 / 总数|未知率|仅文件|仅实机|两者|", "|---|---:|---:|---:|---:|---:|"])
        for col in spec["cols"]:
            stats=Counter(r[col][1] for r in data.values() if col in r)
            missing=n-sum(stats.values())
            assert missing==coverage[key]["unknown"][col]
            pct=f"{missing/n:.3%}" if n else "—"
            lines.append(f"|{col}|{missing}/{n}|{pct}|{stats[1]}|{stats[2]}|{stats[3]}|")
        lines.append("")
    (dest/"UNKNOWN.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    conflicts=["# 文件与实机的同键冲突","",
               "有实机读数时选实机值；实机之间不一致的字段不择优，另见 build.json 的 notes。","",
               "|表|键|列|文件|实机（采用）|","|---|---|---|---:|---:|"]
    for row in db.conflicts:
        conflicts.append(f'|{row["table"]}|{"/".join(map(str,row["key"]))}|{row["field"]}|{row["file"]:g}|{row["native"]:g}|')
    (dest/"CONFLICTS.md").write_text("\n".join(conflicts)+"\n",encoding="utf-8")


def steer_evidence(db,folder):
    # Outcome damage is stochastic on identical neutral input. Compare
    # the motion itself, not the damage or the later knockdown.
    values={}
    for r in probe_files(folder):
        j=r["case"]
        if j["stage"] not in (None,6):continue
        if not r["ok"] or r["actual"]!=606:raise ValueError("unverified steering")
        series=[t[16] for t in r["frames"] if t[0:2]==[606,6]]
        values.setdefault(j["steer"],[]).append(series[9]-series[0])
    if set(values)!=set(range(1,10)) or len(values[5])!=2:
        raise ValueError("missing direction")
    for d in range(1,10):
        if not all((a<0 if d in (2,5,8) else a>0) for a in values[d]):
            raise ValueError("ambiguous steering")
    db.put("control",(11,606,6),NATIVE,dict(steerable=True,controllable=True))
    return values


def generate(args):
    if len(args.profile)!=len(set(args.profile)):
        raise ValueError("duplicate native profile; use distinct controls")
    if set(args.profile)&{"repeat","range-check","defense","guard-extra","angles"} or any(
            d.startswith("damage-") for d in args.profile):
        raise ValueError("held-out matches may not calibrate the table")
    damage_modes={"damage-endpoints":"damage-edges","damage-targets":"damage-targets",
                  "damage-mids":"damage-mids","damage-tail":"damage-tail","damage-focus":"damage-focus"}
    if len(set(args.damage_profile))!=len(args.damage_profile) or any(
            name not in damage_modes for name in args.damage_profile):
        raise ValueError("unknown, held-out or repeated damage profile")
    if args.audit.exists():
        raise FileExistsError(args.audit)
    pats,cards,archive_info=archives(args.game_dir)
    if set(pats)!=set(range(20)):
        raise ValueError("20 character archives required")
    db=DB()
    db.meta["archive"]=archive_info
    card_and_weather(db,cards)
    nominal=pattern_rows(db,pats)
    file_controls(db,pats,cards)
    supplement_controls(db,pats)
    if (args.evidence/"steer").is_dir():
        db.meta["aya_direction_dy9"]=steer_evidence(db,args.evidence/"steer")
    path=args.evidence/"corpus/events.jsonl"
    starts,hit=parse_replays(db,path)
    skill_rows(db,pats,nominal,starts)
    folders=[args.evidence/name for name in args.profile]
    routing,misses,protected=ingest(db,pats,folders)
    add_fieldscan(db,args.evidence/"fieldscan",protected)
    posture_rows(db,pats,starts,hit,routing)
    add_public_routes(db,pats)
    conditional_profiles(db,{d.name:d for d in folders})
    db.meta["inputs"]=args.profile
    evidence=[]; damage_folders=[d for d in folders if d.name not in {"normal-data","effects"}]
    for label in ("counter","counter-time"):
        path=args.evidence/label
        if path.is_dir() and len(list(path.glob("[0-9]*.json")))==len(json.loads((path/"manifest.json").read_text(encoding="utf-8"))["jobs"]):
            evidence.extend(counter_evidence(db,path))
            damage_folders.append(path)
    damage_folders.extend(args.evidence/name for name in args.damage_profile)
    manifests={d.name:json.loads((d/"manifest.json").read_text(encoding="utf-8"))
               for d in damage_folders}
    if len({m["dll"] for m in manifests.values()})!=1:raise ValueError("different trial DLLs")
    for name in args.damage_profile:
        if manifests[name]["mode"]!=damage_modes[name]:
            raise ValueError("not a damage calibration manifest")
    if any(m["mode"] in {"damage-verify","repeat","range-check","defense","guard-extra","angles"}
           for m in manifests.values()):
        raise ValueError("held-out damage receipt")
    ledger=build_damage(db,damage_folders)
    db.meta["native_inputs"]={d.name:hashlib.sha256((d/"manifest.json").read_bytes()).hexdigest() for d in folders}
    db.meta["damage_inputs"]={d.name:hashlib.sha256((d/"manifest.json").read_bytes()).hexdigest()
                              for d in damage_folders}
    db.meta["damage_revision"]=1
    cov=db.export(args.out)
    sha=hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.audit.mkdir(exist_ok=False,parents=True)
    coverage_report(args.audit,db,cov)
    damage_report(args.audit,db,ledger)
    facts=dict(digest=sha,coverage=cov,conflicts=db.conflicts,notes=db.notes,
               missing_native=misses,archive=archive_info,columns=SCHEMA,counter=evidence)
    (args.audit/"build.json").write_text(json.dumps(facts,ensure_ascii=False,indent=1),encoding="utf-8")
    print(sha,{k:v['rows'] for k,v in cov.items()},"conflicts",len(db.conflicts),"missing",len(misses))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-dir",type=Path,required=True)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--profile",nargs="*",default=["calibrate","range-data","normal-data","effects","survey","level-hits","survey-rest"])
    p.add_argument("--damage-profile",nargs="*",default=["damage-endpoints","damage-targets","damage-mids","damage-tail","damage-focus"],
                   help="additional unguarded controls; independent checks never calibrate")
    p.add_argument("--out",type=Path,default=ROOT/"python/soku_ai/tables_v15.npz")
    p.add_argument("--audit",type=Path,required=True)
    generate(p.parse_args())

