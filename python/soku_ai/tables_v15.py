"""V15 phase 03A: public, read-only move knowledge. Not a feature assembler.

Pass ONLY an action, sequence, pose, equipment, level and weather that are
already public on the caller's clock. In particular no hidden P2 inputs,
future branches, unrevealed substitutions, or true Aurora weather. There
is deliberately no API taking a Frame / Ext or peeking at a live match.

A missing key produces an all-unknown row. A missing scalar is None; it is
not a false boolean. Numeric views carry both a boolean mask and provenance
(1 = file, 2 = engine observation, 3 = both, including a file value with
an engine-validated multiplier or object link). All frame spans are half open.
The 14 physical columns stay fixed. skill(...).damage is a measured burst;
skill_damage / damage_by_input separate it from nominal and graded hits.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple
import numpy as np

TABLES_V15_SHA256 = "19cc43c85b1f887a2118229d8b173d517e4406842c486d3a95f8737b6a401188"
FILE, NATIVE, BOTH = 1, 2, 3
SOURCES = (None, "file", "native", "both")
PHYSICAL = ("startup","active","recovery","reach_fwd","reach_up","reach_down",
            "invul_startup","invul_active","armor_frames","damage","spirit_dmg",
            "hit_count","proj_count","has_air_act")
GUARD_CLASSES = ("overhead","low_only","air_unblockable","ground_unblockable",
                 "true_unblockable","command_grab")
COUNTER_TYPE = MappingProxyType({1:"strike",2:"projectile",3:"both"})
POSTURE_TYPE = MappingProxyType({1:"ground_only",2:"air_only",3:"both_distinct",4:"both_shared"})
TARGET_TYPE = MappingProxyType({1:"hits_ground_only",2:"hits_air_only",3:"hits_both",4:"otg_capable"})


class Field(NamedTuple):
    value: float | None
    known: bool
    source: str | None

    def __bool__(self):
        if not self.known:
            raise ValueError("unknown field has no truth value")
        return bool(self.value)


class Row:
    __slots__=("columns","values","known_mask","source_codes")

    def __init__(self,columns,values,known,source):
        self.columns=columns
        self.values=values
        self.known_mask=known
        self.source_codes=source

    def __getitem__(self,name):
        j=self.columns[name]
        return float(self.values[j]) if self.known_mask[j] else None

    def known(self,name):
        return bool(self.known_mask[self.columns[name]])

    def source(self,name):
        return SOURCES[self.source_codes[self.columns[name]]]

    def field(self,name):
        return Field(self[name],self.known(name),self.source(name))

    def as_dict(self):
        return {k:self.field(k) for k in self.columns}


class Table:
    __slots__=("name","keys","columns","_index","_rows","unknown","_arrays")

    def __init__(self,name,schema,z):
        self.name=name
        self.keys=tuple(schema["keys"])
        self.columns=MappingProxyType({c:i for i,c in enumerate(schema["cols"])})
        k,v,b,s=(z[name+"_"+tag] for tag in ("keys","values","known","source"))
        if (k.shape!=(len(v),len(self.keys)) or v.shape!=(len(k),len(self.columns))
                or b.dtype!=np.bool_ or b.shape!=v.shape or s.shape!=v.shape
                or np.any(s>3) or not np.array_equal(b,s!=0)
                or not np.all(np.isfinite(v[b])) or not np.all(np.isnan(v[~b]))):
            raise ValueError("invalid field validity/source for "+name)
        idx={tuple(x):i for i,x in enumerate(k.tolist())}
        if len(idx)!=len(k):
            raise ValueError("duplicate key in "+name)
        self._index=MappingProxyType(idx)
        self._arrays=(v,b,s)
        for a in self._arrays:
            a.flags.writeable=False
        self._rows={}
        self.unknown=_derived(self.columns,np.full(len(self.columns),np.nan),np.zeros(len(self.columns),np.uint8))

    def __len__(self):
        return len(self._index)

    def __iter__(self):
        return iter(self._index)

    def __contains__(self,key):
        return (key if isinstance(key,tuple) else (key,)) in self._index

    def __getitem__(self,key):
        if not isinstance(key,tuple):
            key=(key,)
        i=self._index.get(key)
        if i is None:
            return self.unknown
        r=self._rows.get(i)
        if r is None:
            v,b,s=self._arrays
            r=self._rows[i]=Row(self.columns,v[i],b[i],s[i])
        return r

    def lookup(self,*public_key):
        return self[public_key]


def _derived(columns,v,s):
    b=s!=0
    for a in (v,b,s):
        a.flags.writeable=False
    return Row(columns,v,b,s)


def _load(path,sha):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError("tables_v15.npz SHA256 mismatch")
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        meta=json.loads(z["meta"].tobytes().decode("utf-8"))
        if meta["version"]!="V15.03A":
            raise ValueError("unexpected V15 schema")
        tables={k:Table(k,v,z) for k,v in meta["tables"].items()}
    return MappingProxyType(tables),meta


TABLES,_META=_load(Path(__file__).with_suffix(".npz"),TABLES_V15_SHA256)
SKILL_TABLE_V15=TABLES["skill"]
SKILL_INPUT_V15=TABLES["input"]
GUARD_CLASS_V15=TABLES["guard"]
POSTURE_LIMIT_V15=TABLES["posture"]
SYSTEM_CARD_SEMANTICS_V15=TABLES["system"]
WEATHER_V15=TABLES["weather"]
COUNTER_V15=TABLES["counter"]
CONTROL_V15=TABLES["control"]
EFFECTS_V15=TABLES["effect"]
SLOT_VALID=tuple(tuple(bool(TABLES["slot"][c,k]["valid"]) for k in range(5)) for c in range(20))
SYSTEM_PURPOSE=MappingProxyType({int(k):v for k,v in _META["system_purpose"].items()})
if tuple(SKILL_TABLE_V15.columns)!=PHYSICAL:
    raise ValueError("unexpected skill column order")


def _groups(table,n):
    groups={}
    for k in table:
        groups.setdefault(k[:n],[]).append(k)
    return {k:tuple(v) for k,v in groups.items()}


_GUARD_PARTS=_groups(TABLES["guard_part"],2)
_COUNTER_PARTS=_groups(TABLES["counter_span"],2)
_EFFECT_PARTS=_groups(EFFECTS_V15,2)
_SPAWN_PARTS=_groups(TABLES["spawn"],2)
_WAVES=_groups(TABLES["wave"],3)

if _META.get("damage_revision")!=1:
    raise ValueError("unversioned damage semantics")
HIT_METHOD=MappingProxyType({1:"nominal_lv0",2:"validated_level_rule",3:"native_override"})
DAMAGE_V15=TABLES["damage"]
DAMAGE_INPUT_V15=TABLES["damage_input"]
DAMAGE_POSE_V15=TABLES["damage_pose"]
DAMAGE_PART_V15=TABLES["damage_part"]
DAMAGE_TRIAL_V15=TABLES["damage_trial"]
DAMAGE_PROFILES=tuple(_META["damage_profiles"])
_DAMAGE_PARTS=_groups(DAMAGE_PART_V15,3)


def skill_damage(char,action_id,level,*,weather=None):
    """Consensus by public action and level, never a guess about B/C.

    base_damage: one distinct nominal PAT price, not an average of poses.
    hit_damage: validated, unprorated single-hit price at effective level.
    burst_damage: observed unguarded HP loss in the reference drill only;
    hit_count: peak native combo counter, not a count of PAT poses.
    For non-uniform attacks query damage_parts instead of summing poses.
    """
    lv=effective_level(level,weather)
    if lv is None or (char,action_id,level) not in DAMAGE_V15:
        return DAMAGE_V15.unknown
    return DAMAGE_V15[char,action_id,lv]


def damage_by_input(char,slot,variant,level,button,air=False,*,weather=None):
    b={"B":2,"C":4}.get(button,button)
    lv=effective_level(level,weather)
    if lv is None or (char,slot,variant,b,air,level) not in DAMAGE_INPUT_V15:
        return DAMAGE_INPUT_V15.unknown
    return DAMAGE_INPUT_V15[char,slot,variant,b,air,lv]


@lru_cache(maxsize=8192)
def damage_parts(char,action_id,level,*,weather=None,source_action=None,sequence=None,pose=None):
    """All compatible attack poses, NOT a prediction of which one will hit.
    Use the public source action (body or object) to disambiguate a sequence.
    Adjacent poses, loops, mutually exclusive branches and objects may share
    a price. Never sum these rows to predict an opponent's future damage.
    """
    lv=effective_level(level,weather)
    if lv is None or (char,action_id,level) not in DAMAGE_V15:return ()
    if source_action is None and (sequence is not None or pose is not None):
        source_action=action_id
    return tuple(DAMAGE_PART_V15[k] for k in _DAMAGE_PARTS.get((char,action_id,lv),())
                 if (source_action is None or k[3]==source_action)
                 and (sequence is None or k[4]==sequence)
                 and (pose is None or k[5]==pose))


def damage_pose(char,source_action,sequence,pose):
    """Literal PAT pose. boxed=False alone does NOT prove a real attack."""
    return DAMAGE_POSE_V15[char,source_action,sequence,pose]


def damage_trial(char,slot,variant,level,button,air,profile):
    """One fixed neutral dummy setup; a whiff has no numeric damage."""
    b={"B":2,"C":4}.get(button,button)
    if profile not in DAMAGE_PROFILES:return DAMAGE_TRIAL_V15.unknown
    return DAMAGE_TRIAL_V15[char,slot,variant,b,air,level,DAMAGE_PROFILES.index(profile)]


def counter_damage(char,action_id,level,button,response,delay,gap):
    """A triggered parry under an explicit public drill condition, NOT open damage."""
    b={"B":2,"C":4}.get(button,button)
    trigger={"control":0,"strike":1,"shot":2}.get(response)
    return TABLES["damage_counter"][char,action_id,level,b,trigger,delay,gap]


def effective_level(permanent_level,weather=None):
    """Only pass revealed weather; None means query permanent stats."""
    if not isinstance(permanent_level,(int,np.integer)) or not 0<=permanent_level<=4:
        return None
    return 4 if weather==9 else int(permanent_level)


def skill(char,action_id,level,*,weather=None,sequence=None):
    """Whole move by public action. Ambiguous aliases have only consensus
    fields. With 'sequence', damage is the common graded price of the
    specified body phase, not a sum of branches or an observed burst."""
    lv=effective_level(level,weather)
    if (char,action_id,level) not in SKILL_TABLE_V15:
        return TABLES["stage"].unknown if sequence is not None else SKILL_TABLE_V15.unknown
    if sequence is not None:
        return TABLES["stage"][char,action_id,lv,sequence]
    return SKILL_TABLE_V15[char,action_id,lv]


def skill_by_input(char,slot,variant,level,button,air=False,*,weather=None):
    """Explicit input variant (button 'B'/'C' or 2/4), never infer the
    hidden opponent button from a shared action ID."""
    b={"B":2,"C":4}.get(button,button)
    if (char,slot,variant,b,air,level) not in SKILL_INPUT_V15:
        return SKILL_INPUT_V15.unknown
    return SKILL_INPUT_V15[char,slot,variant,b,air,effective_level(level,weather)]


def measured_condition(char,slot,variant,level,button,air,profile):
    """Only for reproducing calibration. 0=standard, 1=alternate distance.
    Selection must not use a future hit, guard or opponent's hidden key."""
    b={"B":2,"C":4}.get(button,button)
    return TABLES["condition"][char,slot,variant,b,air,level,profile]


def _delta(old,new):
    cols=SKILL_TABLE_V15.columns
    n=len(cols)
    mask=old.known_mask[:n] & new.known_mask[:n]
    provenance=np.where(mask,old.source_codes[:n] | new.source_codes[:n],0).astype(np.uint8)
    return _derived(cols,new.values[:n]-old.values[:n],provenance)


@lru_cache(maxsize=8192)
def upgrade_delta(char,action_id,level,*,weather=None):
    if effective_level(level) is None or (char,action_id,level) not in SKILL_TABLE_V15:
        return SKILL_TABLE_V15.unknown
    return _delta(skill(char,action_id,level,weather=weather),
                  skill(char,action_id,min(level+1,4),weather=weather))


@lru_cache(maxsize=8192)
def replacement_delta(char,old_action,old_level,new_action,new_level=1,*,weather=None):
    if (char,old_action,old_level) not in SKILL_TABLE_V15 or (char,new_action,new_level) not in SKILL_TABLE_V15:
        return SKILL_TABLE_V15.unknown
    if (old_action-500)//20!=(new_action-500)//20:
        raise ValueError("replacement must be in the same skill slot")
    return _delta(skill(char,old_action,old_level,weather=weather),
                  skill(char,new_action,new_level,weather=weather))


@lru_cache(maxsize=4096)
def input_delta(char,slot,variant,level,button,air=False,*,replace_with=None,weather=None):
    if effective_level(level) is None:
        return SKILL_TABLE_V15.unknown
    target=variant if replace_with is None else replace_with
    new_level=min(4,level+1) if target==variant else 1
    return _delta(skill_by_input(char,slot,variant,level,button,air,weather=weather),
                  skill_by_input(char,slot,target,new_level,button,air,weather=weather))


@lru_cache(maxsize=8192)
def guard(char,action_id,sequence=None,pose=None,*,weather=None):
    """No sequence: information available at startup. Disagreeing stages
    are unknown at root. Weather changes blockability, not move identity."""
    if sequence is None:
        row=GUARD_CLASS_V15[char,action_id]
    elif pose is None:
        row=TABLES["guard_seq"][char,action_id,sequence]
    else:
        row=TABLES["guard_pose"][char,action_id,sequence,pose]
    if weather!=13 or not row.known_mask.any():
        return row
    values=row.values.copy()
    src=row.source_codes.copy()
    for name in ("stand","crouch","air"):
        j=row.columns[name]
        values[j]=0
        src[j]=NATIVE
    return _derived(row.columns,values,src)


def guard_segments(char,action_id,sequence=None):
    parts=TABLES["guard_part"]
    return tuple(parts[k] for k in _GUARD_PARTS.get((char,action_id),())
                 if sequence is None or k[2]==sequence)


@lru_cache(maxsize=16384)
def guard_object(char,object_id,*,image=None,owner_action=None,owner_sequence=None,
                 sequence=None,pose=None,weather=None):
    """Only public object and owner fields. Old recordings have no object
    sequence. An image shared by two moves is NOT a unique pose."""
    if sequence is not None and sequence>=0:
        return guard(char,object_id,sequence,pose,weather=weather)
    if image is None:
        return guard(char,object_id,weather=weather)
    key=char,object_id,owner_action,owner_sequence,image
    if key in TABLES["guard_link"]:
        r=TABLES["guard_link"][key]
    elif (char,object_id,image) in TABLES["guard_image"]:
        r=TABLES["guard_image"][char,object_id,image]
    else:
        return guard(char,object_id,weather=weather)
    if weather!=13 or not r.known_mask.any():
        return r
    values=r.values.copy()
    src=r.source_codes.copy()
    for label in ("stand","crouch","air"):
        idx=r.columns[label]
        values[idx]=0
        src[idx]=NATIVE
    return _derived(r.columns,values,src)


def control(char,action_id,sequence):
    return CONTROL_V15[char,action_id,sequence]


def system_card(card_id):
    return SYSTEM_CARD_SEMANTICS_V15[card_id]


def activation(char,slot,variant,button,air):
    """Return an observed input route, never guess B/C from the PAT suffix."""
    return skill_by_input(char,slot,variant,int(variant!=0),button,air)


def tables_sha256():
    return TABLES_V15_SHA256


def spawned_attacks(char,action_id,sequence=None):
    """Observed object families first armed during this already public
    animation, not a claim that they are currently present or guaranteed."""
    tab=TABLES["spawn"]
    return tuple(tab[k] for k in _SPAWN_PARTS.get((char,action_id),())
                 if sequence is None or k[2]==sequence)


def posture(char,action_id):
    return POSTURE_LIMIT_V15[char,action_id]


def is_counter_action(char,action_id):
    return COUNTER_V15[char,action_id].field("counter")


def counter_windows(char,action_id):
    return tuple(TABLES["counter_span"][k] for k in _COUNTER_PARTS.get((char,action_id),()))


def is_steerable_or_followup(char,action_id,sequence):
    return CONTROL_V15[char,action_id,sequence].field("controllable")


def effects(char,action_id):
    return tuple(EFFECTS_V15[k] for k in _EFFECT_PARTS.get((char,action_id),()))


def trigger_waves(char,action_id,object_id):
    """Offsets relative to observed owner action onset. An unknown next
    event is None, never a fabricated zero-tick cooldown."""
    tab=TABLES["wave"]
    return tuple(tab[k] for k in _WAVES.get((char,action_id,object_id),()))


def weather(weather_id):
    return WEATHER_V15[weather_id]

