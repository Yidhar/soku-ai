"""V15 command grammar, one physical executor and its inverse replay teacher.

K=0: after observing the state at index t a decision emits the key consumed
on transition t -> t+1. s, p, e are physical indices, not policy indices.
Only the offline matcher may inspect demonstrations or recognition events.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import NamedTuple

from .perception_v15 import ActorView, HISTORY, PerceptionV15, body_exception
from .skill_table import SKILL_SLOT_MOTION
from .v14_action import CHORDS_V14

NONE, WAIT, DROP = "none", "wait", "drop"
SKILL = {"236": (2, 3, 6), "623": (6, 2, 3), "214": (2, 1, 4),
         "22": (2, 5, 2), "421": (4, 2, 1)}
MOVE = {"66": ((6,0),(5,0),(6,0)), "44": ((4,0),(5,0),(4,0)),
        "HJ7": ((7,8),), "HJ8": ((8,8),), "HJ9": ((9,8),)}
MOTIONS = (NONE, *SKILL, *MOVE)
FINISH = (WAIT, "B", "C", DROP)
STICKS = tuple(range(1,10))
CHORDS = CHORDS_V14 + (32, 40)
HOLDS = (1,2,3,4,5,6,8)
DOMAINS = {"prefix":MOTIONS, "finish":FINISH, "stick":STICKS, "chord":CHORDS, "hold":HOLDS}
BC = {"B":2, "C":4}
ZERO = (0,0,0)
PAD = {i: ((i-1)%3-1, 1-(i-1)//3) for i in STICKS}
MOTION_FOR = {
    c: tuple(m for m in MOTIONS if m not in SKILL or m in slots.values())
    for c, slots in SKILL_SLOT_MOTION.items()
}
GODS = {"623":0, "214":1}
MOVE_IDS = {"66":(200,202,206), "44":(201,203,207),
            "HJ7":(210,), "HJ8":(208,211), "HJ9":(209,212)}
# Optional public (char, action, sequence) whitelist. Until the move table
# exists an unknown spell stage must not silently interrupt every hold.
Key = tuple[int,int,int]


def max_wait(char, motion):
    """Physical ticks at the penultimate direction, INCLUDING its first tick."""
    if char == 19:
        return {"623":10, "22":11}.get(motion,13)
    return 13


def key(d, bits, face):
    x, y = PAD[d]
    return (face*x, y, bits)


def direction(k, face):
    return 5+k[0]*face-3*k[1]


class Cues(NamedTuple):
    action: int
    sequence: int
    face: int
    hitstop: int
    air: bool
    cancel: bool
    opp_action: int | None
    cd: tuple | None
    frame: int = 0
    seen_x: float | None = None
    seen_tick: int = -1


def cues(v):
    if not isinstance(v, ActorView):
        raise TypeError("executor requires an ActorView")
    return Cues(v["me.action"],v["me.sequence"],-1 if v["me.face"] == -1 else 1,
                v["me.hitstop"] or 0, (v["me.y"] or 0) > 0, bool(v["can_cancel_now"]),
                v["opp.action"],v["me.sanae_cd"],v["me.frame"] or 0,
                v["opp.x"] if v["tau"] is not None and 0<=v["tau"]<v["t"] else None,
                v["tau"] if v["tau"] is not None else -1)


def events(v, prev, now, control_stages=()):
    """Only public, discrete edges. No interrupt on age, pose ticks or tau."""
    out = []
    if v["contact"]:
        out.append("contact")
    if v["revealed"]:
        out.append("reveal")
    if prev is not None:
        a, b = prev.action, now.action
        if prev.hitstop and not now.hitstop:
            out.append("thaw")
        if now.cancel and not prev.cancel:
            out.append("cancel")
        if (prev.air and not now.air) or (b in (10,215) and a != b):
            out.append("land")
        if 50 <= b <= 166 and a != b:
            out.append("stun")
        if a != b and (a >= 300 or (50 <= a <= 226 and b < 50)):
            out.append("end")
        if now.opp_action is not None and now.opp_action != prev.opp_action:
            out.append("opp")
        if (600 <= b < 690 and (a != b or prev.sequence != now.sequence)
                and (v["me.character"],b,now.sequence) in control_stages):
            out.append("spell_stage")
    return tuple(out)


@dataclass(frozen=True, slots=True)
class State:
    """Everything here is a consequence of past visible frames and commands."""
    tick: int = -1
    prev: Cues | None = None
    last: Key = ZERO
    motion: str = NONE
    sent: int = 0        # total prefix ticks sent, never reset by side switch
    facing: int = 1
    need_middle: bool = False
    hold_left: int = 0
    control_stages: frozenset = frozenset()
    prefix: tuple = ()   # issued beats ONLY, not the motion name or future suffix
    held: tuple = (0,)*6
    history: tuple = ()  # last 16 world key triples; never cleared by DROP


def actor_input(v: ActorView, state: State):
    """The model sees only keys actually emitted through the executor.

    Perception accepts sent= to handle the wire. Its generic physical suffix
    matcher cannot see macro boundaries (e.g. a 4 before a new 2,3).
    The executor knows these boundaries even on a forced or aborted tick.
    """
    if not isinstance(v,ActorView) or v["t"] != state.tick+1:
        raise ValueError("view and command history are not aligned")
    if (v["prefix"] == state.prefix and v["prefix_frames"] == state.sent
            and v["btn_held_frames"] == state.held):
        return v
    return ActorView({**v, "prefix":state.prefix, "prefix_frames":state.sent,
                      "btn_held_frames":state.held})


class Head(NamedTuple):
    name: str
    choices: tuple

    def mask(self):
        return tuple(x in self.choices for x in DOMAINS[self.name])


DIRECT = (Head("stick", STICKS), Head("chord", CHORDS), Head("hold", HOLDS))


@dataclass(frozen=True, slots=True)
class Plan:
    """Autoregressive query. A forced tick has no heads, not a fictitious WAIT."""
    root: Head | None
    now: Cues
    edges: tuple
    forced: str = ""
    clean_wait: int = 0

    def ask(self, answers=()):
        if not answers:
            return self.root
        if self.root is None or answers[0] not in self.root.choices:
            raise ValueError("masked root choice")
        if answers[0] not in (NONE,DROP):
            if len(answers) != 1:
                raise ValueError("extraneous heads")
            return None
        if len(answers) > 4:
            raise ValueError("extraneous direct heads")
        for idx, value in enumerate(answers[1:]):
            if value not in DIRECT[idx].choices:
                raise ValueError(f"masked {DIRECT[idx].name}")
        return DIRECT[len(answers)-1] if len(answers) <= 3 else None

    def signature(self):
        """All paths, including conditional direct heads, before any answer."""
        if self.root is None:
            return (self.forced,self.clean_wait)
        heads = (self.root,)+DIRECT if (NONE in self.root.choices or DROP in self.root.choices) else (self.root,)
        return (self.clean_wait, *((h.name,h.mask()) for h in heads))


def _ready(char, motion, now, prev, *, start):
    if char != 15 or motion not in GODS:
        return True
    if now.cd is None:
        return False
    i = GODS[motion]
    value = now.cd[i]
    if value <= 1:
        return True
    if not start or value > max_wait(char,motion)+2:
        return False
    # At t+14 the last eligible command observes at best cd(t)-14.
    # A stalled or rising timer is not a forecast of availability.
    return prev is not None and prev.cd is not None and prev.cd[i] > value



# 02B: empirical, character-local input resolution. Directions are interpreted
# in the current facing from the LAST PHYSICAL keys, never from Demo/labels.
# No match tables, target state, future recognition frame or command queue.
_PRIORITY = {5: ("623", "214", "236", "22"),
             18: ("623", "236", "214", "22")}
# First cancellable frame counters for the neutral shots in the warm
# timing sweep. Valid for the first sequence only (the counter can reset).


class Resolution(NamedTuple):
    predicted: str | None
    reason: str
    lag: int


def _dash_before(ds, d):
    """A cardinal and an intervening neutral are necessary. The 13-tick
    timer dates the first held horizontal axis, including its diagonals.
    E.g. 4441114 is one axis run, not a fresh 4 at its end."""
    j = ds.rfind(d)
    if j < 0 or "5" not in ds[j+1:]:
        return False
    axis = "147" if d=="4" else "369"
    while j and ds[j-1] in axis:
        j -= 1
    return len(ds)-j <= 13


@lru_cache(maxsize=4096)
def _dirs(history, face):
    return "".join(str(direction(k,face)) for k in history)


@lru_cache(maxsize=4096)
def _after_trigger(history, face):
    # A new B/C during the shot consumes the earlier motion. Its own
    # direction can still be the first held beat of the next command.
    for i in range(len(history)-1,0,-1):
        if history[i][2] & ~history[i-1][2] & 6:
            return _dirs(history[i:],face)
    return _dirs(history,face)


def _contains(ds, command):
    # Native direction buffer is ordered but does not require adjacency.
    i = ds.find(command[0])
    if i < 0:
        return False
    j = ds.find(command[1],i+1)
    return j>=0 and ds.find(command[2],j+1)>=0


def _winner(char, ds, motion, lag=0, *, dash=True, air=False):
    """ds ends immediately BEFORE the proposed finish. Ignore old
    directions that will expire before recognition, not just before press."""
    if char not in _PRIORITY or motion not in SKILL:
        return Resolution(motion,"",lag)
    end = str(SKILL[motion][-1])
    if dash and end in "46" and _dash_before(ds,end):
        return Resolution(end*2,"dash_"+end*2,lag)
    recent = ds[-(14-lag):] if lag < 14 else ""
    for candidate in _PRIORITY[char]:
        if candidate == motion:
            break
        if air and (candidate=="623" or char==5):
            continue
        if _contains(recent+end,candidate):
            return Resolution(candidate,"priority_"+candidate,lag)
    return Resolution(motion,"",lag)


def _prefix_dash(char, now, history):
    return (char in _PRIORITY and (0 <= now.action <= 10 or
            now.action in (180,181,204,208,209,210,211,212,214))
            and _dash_before(_dirs(history,now.face),"6"))


# Native high-altitude B/C probes, indexed by physical command rather
# than action suffix (notably Utsuho's air 623 alt1 is 505/506).
# Values are the legal skill-card variants, not levels.
AIR_VARIANTS = {
    5:  {"236":(), "623":(), "214":(), "22":(2,)},
    18: {"623":(1,), "236":(0,), "22":(0,2), "214":(0,1,2)},
}
_JUMPS = (6,7,8,208,209,210,211,212)
_WINDOW = 14
_BUFFER = 12
_SHOT_OPEN = {
    5:  {400:20,401:13,402:14,404:15,406:15,410:15,411:23,412:19},
    # 2B opens at 14 (f10 + four waiting ticks); 2C opens at 18.
    18: {400:15,401:23,402:14,404:15,405:23,406:15,410:23,411:22,412:18,
         414:23,415:22,416:22},
}
# Only unambiguous ends. A sequence is NOT necessarily a move's end.
_SKILL_END = {
    5: {(500,0):48,(520,3):18,(521,3):18,(540,0):53,(541,0):62,
        (560,3):14,(561,3):14},
    18:{(500,2):22,(501,2):22,(520,3):29,(521,3):32,(522,3):29,(523,3):29,
        (540,2):39,(541,2):39,(542,2):39,(543,2):39,(545,2):49,
        (560,3):9,(561,3):9,(562,3):9,(563,3):9},
}


def equipped_variant(v, m):
    char=v["me.character"]
    levels=v["me.skills"]
    if char not in AIR_VARIANTS or m not in AIR_VARIANTS[char] or not levels:
        return None
    slot=next(i for i,name in SKILL_SLOT_MOTION[char].items() if name==m)
    return next((j for j in range(3) if slot+4*j<len(levels) and levels[slot+4*j]!=255),None)


def air_capable(v,m):
    char=v["me.character"]
    return char in AIR_VARIANTS and equipped_variant(v,m) in AIR_VARIANTS[char].get(m,())


def _airborne(v):
    a=v["me.action"]
    return (v["me.y"] or 0)>0 or (a in _JUMPS and v["me.sequence"]==0)


def _floor_window(v, now):
    """Conservative lower/upper bound for a locked aerial animation reaching
    the floor before it can shoot. No exception for free jump/fall/air-tech:
    even a very low altitude can yield a shot *before* a ground skill.
    """
    a,seq=now.action,now.sequence
    y,vy=v["me.y"],v["me.vy"]
    if not now.air or not y or y<=0 or now.hitstop:
        return None
    ch=v["me.character"]
    fr=v["me.frame"] or 0
    if ch==5 and a==308 and seq==0 and fr>=10:
        # j2A's plunge does not start at the top of sequence 0.
        travel=int((y+39.99999)//40)
        ticks=max(0,13-fr)+travel
        if ticks<=10:
            return max(1,ticks-1),ticks+2
    if vy is None or vy>=0:
        return None
    import math
    slow=max(1,math.ceil(y/-vy))
    fast=max(1,math.ceil((math.sqrt(vy*vy+2*y)+vy)-1e-6))
    if slow>_BUFFER:
        return None
    if a==306 and not now.cancel and fr>=(18 if ch==5 else 13):
        # On Youmu's last poses the shot opens *before* floor physics.
        # Even y < -vy isn't a guarantee (02D: f37/38 -> 406/416).
        if ch==5 and fr>=37:
            return None
        # A descending jA can still chain into a shot without the
        # generic contact bit. Multi-tick extrapolation is not a lock.
        if slow!=1:
            return None
        end=(42 if ch==5 else 55)-fr
        # An active jA can hit now, and a nearly finished jA can
        # unlock a shot before physics processes the floor.
        if slow+2<end:
            return fast,slow
    if ch==5 and a in (404,406,415):
        if (seq==0 and fr+slow<=15) or (a==415 and seq in (1,2)
                and slow<=4 and fr+slow+2 < (16 if seq==1 else 32)):
            return fast,slow
    # Flight 214 is NOT locked. Even at y < 1 it can fire an air shot
    # immediately, then enter the desired ground skill on the next tick.
    return None


def _clock(v):
    """Use pose within the public animation if a wire-only clip lacks frame."""
    frame=v["me.frame"] or 0
    if frame or not (v["me.pose"] or v["me.sub"]):
        return frame
    from .game_knowledge import knowledge
    key=v["me.character"],v["me.action"],v["me.sequence"]
    n=knowledge().pose_seq_remaining(*key,0,0)
    left=knowledge().pose_seq_remaining(*key,v["me.pose"],v["me.sub"])
    return n-left if 0<left<=n<=200 else 0


def command_face(v,now):
    """Basis for a physical skill, not an update to the visible body.

    On Youmu's moving wake the first eligible input precedes the turn.
    Utsuho turns at sequence 2 instead, five ticks before resolving. On
    stationary wake there is a turn inside sequence 0 for both characters.
    Only forecast a turn which has not yet been displayed. No extrapolated
    enemy state, hidden side, outcome clock or future recognition frame.
    """
    a,ch=now.action,v["me.character"]
    if ch not in _PRIORITY or not 197<=a<=199:
        return now.face
    x=v["me.x"]
    if x is None or v["tau"] is None or not 0<=v["tau"]<v["t"]:
        return now.face
    if a==199:
        if _clock(v)>=(21 if ch==5 else 15):
            return now.face
    elif ch==18 and now.sequence==1:
        # The last moving pose is f39. vx is relative to our own face.
        x+=max(0,39-_clock(v))*(v["me.vx"] or 0)*now.face
    else:
        return now.face
    ox=v["opp.x"]
    if ox is None or ox==x:
        return now.face
    return 1 if ox>x else -1


def _approaching_turn(v,now,prev):
    """Only hold a directional 199 finish if the last two public samples
    actually show closing motion reaching us before the internal turn.
    Never derive the velocity sign from the opponent's real-time face.
    """
    if now.action!=199 or not prev or prev.seen_x is None or now.seen_x is None:
        return False
    remaining=(21 if v["me.character"]==5 else 15)-_clock(v)
    dt=now.seen_tick-prev.seen_tick
    if remaining<=0 or dt<=0 or v["me.x"] is None:
        return False
    gap=now.seen_x-v["me.x"]
    rate=(now.seen_x-prev.seen_x)/dt
    speed=min(abs(rate),abs(v["opp.vx"] or 0.))
    return gap*rate<0 and abs(gap)<=speed*(v["t"]-now.seen_tick+remaining)


def recognition_window(v,now):
    """Inclusive possible recognition lags from the next physical tick.
    Only public local animation phase / hitstop. Never the enemy or e.
    """
    a,seq=now.action,now.sequence
    fr=_clock(v)
    ch=v["me.character"]
    hs=max(0,now.hitstop)

    def at(last):
        lag=hs+max(0,last-fr)
        return lag,lag

    if 0<=a<=5 or a in (9,10,200):
        return hs,hs
    if a in _JUMPS:
        return at(5) if seq==0 else (hs,hs)
    if a==214 and seq in (5,6):
        return hs,hs
    if a in (202,203) and seq>=1 and (v["me.frame_flags"] or 0)&32:
        return hs,hs
    if a in (50,56,62,51,57,63,52,58,64):
        return at((10,17,24)[(a-50)%6])
    if 150<=a<=158:
        end=19 if a==158 else (9,15,21,27)[(a-150)%4]
        return at(end)
    if 159<=a<=166:
        return at((11,19,27,31)[(a-159)%4])
    if a in (197,198,199):
        if a==199:
            return at(24 if ch==5 else 19)
        if seq==(3 if ch==5 else 2):
            return at(8 if ch==5 else 4)
        if seq==1:
            return at(41 if ch==5 else 44)
        if seq==0:
            return at(56 if ch==5 else 54)
    if a==201:
        if ch==5:
            return at(28)
        if seq==3:
            return at(10)
    if a==204:
        return at(5 if ch==18 else 0)
    if ch==18 and a in (220,222):
        # Border escape: by the airborne, actionable sequence the
        # skill can resolve immediately; do not assume 12 more ticks.
        if seq==2 and (v["me.frame_flags"] or 0)&32:
            return hs,hs
        if seq==1 and (v["me.frame_flags"] or 0)&16:
            return at(21 if a==220 else 16)
    if a==215 and ch==5:
        return at(11)
    if ch==5 and a==690 and seq==1:
        # The 48-tick final animation ends at frame 47.
        return at(47)
    if ch==5 and a==307 and seq==1:
        return at(17)
    if 300<=a<400:
        if now.cancel:
            return hs,hs
        from .game_knowledge import knowledge
        if not now.air and seq==0:
            rem=knowledge().pose_seq_remaining(ch,a,seq,v["me.pose"],v["me.sub"])
            total=knowledge().pose_seq_remaining(ch,a,seq,0,0)
            if 0<total<=200 and fr<total:
                rem=min(rem,total-fr) if rem>=0 else total-fr
            if rem>0:
                # Before contact a cancel may still open. Recovery and
                # future contact can never be inferred from enemy state.
                return hs,min(_BUFFER,hs+rem-1)
    if 400<=a<500:
        if now.cancel:
            return hs,hs
        if seq==0 and a in _SHOT_OPEN[ch]:
            if fr==0 and (v["me.pose"] or v["me.sub"]):
                # Old wire-only replays do not have ExtFighter.frame.
                return hs,_BUFFER
            return at(_SHOT_OPEN[ch][a])
        if ch==18 and seq==1 and a in (410,414):
            return at(19)
    if 500<=a<600:
        if now.cancel:
            return hs,hs
        if ch==5 and a in (540,541):
            if seq==1:
                return at(49)
            if seq==0:
                return at(53 if a==540 else 62)
        if (a,seq) in _SKILL_END[ch]:
            end=max(0,_SKILL_END[ch][a,seq]-fr)+hs
            # The current attack may branch or be held behind the own
            # result barrier. In particular do not age a prior 6 out early.
            return hs,max(hs,end)
    # If several openings are plausible, the mask must survive ALL
    # offsets, not simply the most convenient one.
    return hs,_BUFFER


def _pending_dash(ds,lag,*,brake_age=None):
    # A complete 66/44 can be queued even if the very last beat is 2/3.
    for i in range(len(ds)-1,0,-1):
        d=ds[i]
        if d not in "46" or ds[i-1]==d:
            continue
        # Only a 66 completed BEFORE this brake was consumed by it.
        # A new 66 keyed during 204 is an independent queued dash.
        if brake_age is not None and d=="6" and len(ds)-i>brake_age:
            continue
        before=ds[max(0,len(ds)+lag-14):i]
        if _dash_before(before,d):
            return d*2
    return None


def _wake_repeat(history, basis, button):
    """Repeated 236 after a completed, buffered 236 of the same button.

    Unlike a bare 6, that earlier finish does not start a new 623.
    Check the earlier turn and the new motion independently; do not
    discard an arbitrary directional history merely because B/C rose.
    """
    ds=_dirs(history,basis)
    for i in range(len(history)-1,0,-1):
        edge=history[i][2]&~history[i-1][2]&6
        if not edge:
            continue
        first=ds[max(0,len(ds)-14):i+1]
        second=ds[i+1:]
        if (edge==BC[button] and first.endswith("6") and _contains(first,"236")
                and not _contains(first,"623") and _contains(second+"6","236")):
            return second
        break
    return ds


def conflict(v, state, button):
    if button not in BC:
        raise ValueError("need B or C")
    now=cues(v)
    ch,m=v["me.character"],state.motion
    if ch not in _PRIORITY or m not in SKILL:
        return Resolution(m,"",0)
    a=now.action
    air=_airborne(v)
    landing=_floor_window(v,now) if air else None
    # Insufficient at submission: even a short wait for regeneration can
    # both eat the first beat and reverse the actor's facing. Never borrow
    # resource from an unobserved tick.
    if v["me.spirit"] is None or v["me.spirit"]<200:
        return Resolution(None,"dash_spirit" if a==200 else "spirit",0)
    if m!="22" and _approaching_turn(v,now,state.prev):
        return Resolution(None,"turn_closing",0)
    # Utsuho's HJ startup eats a short 214C. Don't suppress later
    # airborne 214, long buffers, B, or other commands.
    if (ch==18 and a in (208,209,210) and m=="214" and button=="C"
            and state.sent<=3 and (now.sequence==0 or
                                   (now.sequence==1 and now.frame==0))):
        return Resolution(None,"hj_short_214c",0)
    if (ch==5 and a==306 and now.air and not now.cancel and
            (v["me.attack_flags"] or 0)&0x20000 and not air_capable(v,m)):
        # A repeat-contact attack can still branch before floor physics,
        # even without a public cancel edge. Not an airborne skill slot.
        return Resolution(None,"repeat_contact",0)
    if m in ("214","236") and a in _JUMPS and not now.air and now.sequence>0:
        # Recovery may snap facing before consuming the saved quarter
        # circle. Without the opponent's current side both are possible.
        return Resolution(None,"turn_on_recovery",0)
    if a==10 and now.frame<=1 and any(k[2]&7 for k in state.history[-state.sent-1:]):
        return Resolution(None,"landing_consumed",0)
    # A just-issued A or D can consume the down transition at the joint
    # between jA / dash braking and a 252. It isn't a fresh first beat.
    if m=="22" and a in (204,306) and len(state.history)>state.sent:
        prior=state.history[-state.sent-1]
        # Horizontal D -> braking isn't the same as HJ -> landing.
        held_dash=(a==204 and prior[2]==8 and prior[1]>=0 and
                   any(k==(now.face,0,8) for k in state.history[-state.sent-4:-state.sent]))
        joined_ja=(ch==18 and a==306 and now.frame>=10 and prior[2]==1)
        if prior[2]&9 and not (held_dash or joined_ja):
            return Resolution(None,"joined_down",0)
    if (a in (202,203) and m=="22" and len(state.history)>state.sent
            and state.history[-state.sent-1][2]&8):
        return Resolution(None,"joined_down",0)
    if (ch==18 and a in (505,506) and now.sequence==3 and now.air
            and not now.cancel and m!="22"):
        # Alt DP's airborne recovery can auto-turn before an input
        # resolves. It isn't the fixed-facing wake transition.
        return Resolution(None,"skill_turn",0)
    if ((body_exception(ch,a,False) or a==0) and not air_capable(v,m) and
            any(y<0 for _,y,_ in state.history[-10:])):
        # The public body may still show the move before a jump. Even
        # an advancing frame counter alone cannot certify the ground here.
        return Resolution(None,"jump_uncertain",0)
    if (a>=500 and state.prev and not now.hitstop and state.prev.action==a
            and state.prev.sequence==now.sequence and state.prev.frame==now.frame
            and not state.prev.hitstop and now.frame>0):
        # Result-gated exception or stopped animation: the visible clock
        # did not advance. Never bypass it by looking up the raw body.
        return Resolution(None,"body_stopped",0)
    if air and not air_capable(v,m):
        # The two alt1 commands are still ground-only. Measured jA
        # buffers resolve on the floor, not while the fighter is aloft.
        low_ja=(ch==18 and a==306 and m in ("236","22") and not now.cancel
                     and now.sequence==0 and now.frame>=13 and not now.hitstop
                     and equipped_variant(v,m)==1 and (v["me.vy"] or 0)<0
                     and 0<v["me.y"]<=-2*v["me.vy"] and now.frame+2<55)
        if low_ja:
            lag=1 if v["me.y"]<=-v["me.vy"] else 2
            landing=(lag,lag)
        if landing is None:
            return Resolution(None,"air_unavailable",0)
        if not low_ja and m in ("214","236") and landing[1]>1 and abs(v["me.vx"] or 0)>0:
            return Resolution(None,"landing_turn",0)
        air=False
    if ch==5 and a==520 and now.sequence in (4,5):
        return Resolution(None,"skill_branch",0)
    if ch==5 and a in (540,541) and now.sequence==0 and not now.cancel and m!="214":
        if m!="22" or _contains(_dirs(state.history,now.face)[-14:],"214"):
            return Resolution("214","skill_followup",0)
    if 500<=a<600 and now.cancel and SKILL_SLOT_MOTION[ch].get((a-500)//20)==m:
        return Resolution(None,"same_skill_chain",0)
    if a in _JUMPS and now.sequence in (0,1):
        elapsed=(5 if now.sequence else 0)+(v["me.frame"] or 0)
        if state.sent>elapsed+1:
            return Resolution(None,"jump_consumed",0)
        # Down+A/D carried into take-off can consume the down transition
        # before the first airborne 22. Don't treat this as a clean jump.
        if m=="22" and any(y>0 and b&9 for _,y,b in state.history[-min(_BUFFER,elapsed+1):]):
            return Resolution(None,"jump_down_overlap",0)
    if a==200 and now.sequence in (0,1):
        elapsed=((6 if ch==5 else 10) if now.sequence else 0)+(v["me.frame"] or 0)
        if state.sent>elapsed+1:
            # A held forward+D establishes the dash independently of
            # 623. A long bare 6 buffered before 200 is not equivalent:
            # it can be consumed by the dash and leave a bare shot.
            held_d=(len(state.history)>state.sent and
                    state.history[-state.sent-1]==(now.face,0,8))
            if m!="623" or (state.sent>11 and not held_d):
                return Resolution(None,"dash_consumed",0)
    if ch==18 and a==201 and now.sequence<3:
        return Resolution(None,"backdash_lock",0)
    lo,hi=landing if landing else recognition_window(v,now)
    if (not now.air and a in (306,307,308,309,404,405,406,414,415,416)
            and not (ch==5 and a==307 and now.sequence==1)):
        # Touchdown can remove the remaining aerial recovery.
        lo=now.hitstop
        if now.sequence>0 or (v["me.vy"] or 0)<0:
            hi=now.hitstop
    if lo>_BUFFER or lo>hi:
        return Resolution(None,"recovery_locked",lo)
    hi=min(hi,_BUFFER)
    basis=command_face(v,now)
    ds=_dirs(state.history,basis)
    if a==204 and state.sent>now.frame+11:
        # Youmu can brake after eleven ticks of dash. An older opening
        # beat is not guaranteed to survive that dash, even if yet another
        # 6 preceded it. This is a consumption boundary, not ageing alone.
        held_d=(len(state.history)>state.sent and state.history[-state.sent-1]==(now.face,0,8))
        if (ch==5 and not (m=="623" and held_d and now.frame>=2)) or (
                ch!=5 and m=="623" and ds[-state.sent-1:-state.sent]!="6"):
            return Resolution(None,"brake_consumed",0)
    # A prior button can consume a completed skill command, but never
    # infer a reset from a button not actually issued by this executor.
    recent=ds
    if ch==18 and a==199 and lo==hi==0 and m=="236":
        recent=_wake_repeat(state.history,basis,button)
    if 400<=a<500:
        after=_after_trigger(state.history,now.face)
        # The B/C edge which *started* the current shot is not a
        # re-press. In particular a landing j2C does not consume an old 6.
        if len(after)<=now.frame:
            recent=after
    last=str(SKILL[m][-1])
    air_moves={k for k in _PRIORITY[ch] if air_capable(v,k)} if air else ()
    # Ground attack cancels are not free dash windows. A stored dash
    # becomes a risk at the end of recovery, not in a confirmed cancel.
    linked = (not now.air and 300<=a<500 and
              ((now.cancel and (v["me.frame_flags"] or 0)&32 and (v["me.frame"] or 0)>0)
               or (400<=a<500 and now.sequence==0 and
                   0<(v["me.frame"] or 0)<=_SHOT_OPEN[ch].get(a,0)+12)))
    if a in (404,405,406,414,415,416) and not now.air and now.sequence>0:
        # The recovery sequence can still show a cancel flag on the
        # first free dash tick. Don't bypass the stored 44/66 test.
        linked=False
    # A normal/shooting cancel is not an air dash. Do not extend this
    # exception to airborne skills (e.g. 523 -> 203) or free flight.
    if ch==18 and air and m=="214":
        linked |= ((a==307 and now.sequence==1 and now.cancel and now.hitstop>0) or
                   (a in (404,405,406,414,415,416) and now.sequence==0
                    and 0<now.frame<=_SHOT_OPEN[ch][a]+4 and not (v["me.frame_flags"] or 0)&0x200000))
    cmd="252" if m=="22" else m
    expires=None
    for lag in range(lo,hi+1):
        if a!=200 and not linked:
            retained=recent[max(0,len(recent)-14+lag):]
            if last in "46" and _dash_before(recent,last) and _dash_before(retained,last):
                return Resolution(last*2,"dash_"+last*2,lag)
            if a>=50 or a in (6,7,8,9,10):
                # A 200 -> 204 brake has already taken the old 66. Never
                # suppress a *new* dash completed by the proposed last key
                # (tested above), a 44, or any competing skill directions.
                braking=(a==204 and state.prev is not None and state.prev.action in (200,204)
                         and (ch==5 or (ch==18 and now.frame>=state.sent and m=="623"
                             and any(k==(now.face,0,8) for k in state.history[:-state.sent]))))
                dash=_pending_dash(recent,lag,brake_age=now.frame if braking else None)
                if dash:
                    return Resolution(dash,"pending_"+dash,lag)
        available=recent[-(_WINDOW-lag):]+last
        if not _contains(available,cmd):
            if lag==lo:
                return Resolution(None,"own_expired",lag)
            # An earlier lag still contains this command. A different
            # buffered motion must never be allowed to win in its place.
            if expires is None:
                expires=lag
            for alt in _PRIORITY[ch]:
                if alt!=m and _contains(available,"252" if alt=="22" else alt):
                    return Resolution(alt,"priority_"+alt,lag)
            continue
        if 500<=a<600 and now.cancel:
            # Blue Sky: a previously consumed slot may be unavailable.
            # Never look at the private cancel counters to resolve a tie.
            for alt in _PRIORITY[ch]:
                if alt!=m and _contains(available,"252" if alt=="22" else alt):
                    return Resolution(None,"ambiguous_chain",lag)
        for alt in _PRIORITY[ch]:
            if alt==m:
                break
            # Air-legal *requested* skill does not imply the same for
            # competitors: a locked plunge can release on the ground.
            if air and landing is None and alt not in air_moves and (
                    (v["me.vy"] or 0)>=0 and a in _JUMPS or
                    (v["me.y"] or 0) > (abs(v["me.vy"] or 0)+lag+1)*(lag+1)):
                continue
            if _contains(available,alt):
                return Resolution(alt,"priority_"+alt,lag)
    if expires is not None:
        # An expired motion can fall through to a shot. The two ticks
        # after thaw are particularly risky. Only allow the measured
        # short-latch families; 560/561 still shoot even at +4..+9.
        if ch==18 and a in (53,70,180,181,214,306,307,309,330,401,410,411,412,
                            414,418,662,691) and expires>now.hitstop+2:
            return Resolution(m,"",lo)
        return Resolution(None,"own_may_expire",expires)
    return Resolution(m,"",lo)


def clean_wait(char, state):
    """One integer for the action input. Free: 236-at-once conflict flag.
    Committed: additional WAIT ticks for a clean buffer (0..15). This is
    deliberately just physical history, independent of the current victim,
    future eligibility, hitstop and predicted outcome. TTL is a separate mask.
    """
    if char not in _PRIORITY or not state.history:
        return 0
    return _wait_value(char,_after_trigger(state.history,state.facing),state.motion,state.need_middle)


@lru_cache(maxsize=8192)
def _wait_value(char,ds,m,middle):
    if m not in SKILL:
        return int(bool(_winner(char,ds+"23","236").reason))
    mid = str(SKILL[m][1])
    if middle:
        ds += mid
    for n in range(15):
        if not _winner(char,ds,m).reason:
            return n
        ds += mid
    return 15


def questions(v: ActorView, state: State) -> Plan:
    now = cues(v)
    if v["t"] != state.tick+1:
        raise ValueError("non-contiguous executor history; restore before rollback")
    edges = events(v,state.prev,now,state.control_stages)
    m, char = state.motion, v["me.character"]
    hint = clean_wait(char,state)
    if m in MOVE:
        return Plan(None,now,edges,"move",hint)
    if m in SKILL and state.sent <= max_wait(char,m)+1:
        if state.need_middle:
            return Plan(None,now,edges,"middle",hint)
        fresh = bool(edges or (state.prev and (
            state.prev.action != now.action or state.prev.face != now.face or
            state.prev.sequence != now.sequence or
            (bool(state.prev.hitstop) != bool(now.hitstop)))))
        ready = (_ready(char,m,now,state.prev,start=False)
                 and (command_face(v,now) == state.facing or m == "22"))
        if ready and char==18 and ((now.action==199 and m=="236") or
                                   (now.action in (208,209,210) and m=="214")):
            finish=tuple(b for b in BC if not conflict(v,state,b).reason)
        else:
            finish = ("B","C") if ready and not conflict(v,state,"B").reason else ()
        choices = (WAIT,) + finish + ((DROP,) if not now.hitstop or fresh else ())
        return Plan(Head("finish",choices),now,edges,clean_wait=hint)
    if state.hold_left and not edges:
        return Plan(None,now,edges,"hold",hint)
    options = MOTION_FOR[char]
    if char == 15:
        options = tuple(k for k in options if _ready(char,k,now,state.prev,start=True))
    if _prefix_dash(char,now,state.history):
        options = tuple(k for k in options if k!="623")
    return Plan(Head("prefix",options),now,edges,clean_wait=hint)


class Step(NamedTuple):
    key: Key
    heads: tuple
    events: tuple
    forced: str


class Receipt(NamedTuple):
    before: State
    after: State
    output: Step


def _emit(v, state, plan, answers):
    if plan.ask(answers) is not None:
        raise ValueError("missing answer")
    now = plan.now
    m = state.motion
    expired = max_wait(v["me.character"],m)+1
    basis=now.face
    motion, sent, middle, left = NONE, 0, False, 0
    if plan.forced == "hold":
        world, left = state.last, state.hold_left-1
    elif plan.forced == "move":
        world = key(*MOVE[m][state.sent],state.facing)
        if state.sent+1 < len(MOVE[m]):
            motion, sent = m, state.sent+1
    elif plan.forced == "middle" or answers[0] == WAIT:
        # The engine keeps world-space input. After a cross-up, re-emit
        # the mirrored penultimate beat; DP/421 also need a new first edge.
        basis=command_face(v,now)
        middle = basis != state.facing and m in ("623","421")
        world = key(SKILL[m][0 if middle else 1],0,basis)
        if state.sent < expired:
            motion, sent = m, state.sent+1
        else:
            middle = False
    elif answers[0] in (NONE, DROP):
        _, d, buttons, length = answers
        world, left = key(d,buttons,now.face), length-1
    elif answers[0] in BC:
        basis=command_face(v,now)
        world = key(SKILL[m][-1],BC[answers[0]],basis)
    elif answers[0] in SKILL:
        motion, sent, middle = answers[0], 1, True
        basis=command_face(v,now)
        world = key(SKILL[motion][0],0,basis)
    else:
        program = MOVE[answers[0]]
        world = key(*program[0],now.face)
        if len(program) > 1:
            motion, sent = answers[0], 1
    after = State(v["t"],now,world,motion,sent,basis,middle,left,state.control_stages)
    return after, Step(world,answers,plan.edges,plan.forced)


class Executor:
    def __init__(self, state=None, *, control_stages=()):
        self.state = state if state is not None else State(control_stages=frozenset(control_stages))
        self._ring = deque(maxlen=HISTORY)

    def snapshot(self):
        return self.state

    def restore(self,state):
        self.state = state
        self._ring.clear()

    def plan(self,v):
        return questions(v,self.state)

    def inputs(self,v):
        return actor_input(v,self.state)

    def _commit(self,after,step):
        held = tuple(self.state.held[i]+1 if step.key[2] & (1<<i) else 0 for i in range(6))
        prefix = ()
        if after.motion != NONE:
            beat = direction(step.key,after.facing)
            old = self.state.prefix if not after.need_middle else ()
            prefix = old if old and old[-1] == beat else old+(beat,)
        after = replace(after,held=held,prefix=prefix,history=self.state.history[-15:]+(step.key,))
        self._ring.append(Receipt(self.state,after,step))
        self.state = after
        return step

    def step(self, v, answers=()):
        plan = self.plan(v)
        return self._commit(*_emit(v,self.state,plan,tuple(answers)))

    def rewind(self,n):
        if not 1 <= n <= len(self._ring):
            raise ValueError("outside retained input history")
        receipts = tuple(self._ring.pop() for _ in range(n))[::-1]
        self.state = receipts[0].before
        return receipts

    def replay_sent(self, v, receipt):
        """Replay an already-sent key even when a corrected frame changes a mask."""
        if v["t"] != self.state.tick+1 or receipt.before.tick != self.state.tick:
            raise ValueError("wrong replay frame")
        return self._commit(replace(receipt.after, prev=cues(v)), receipt.output)


# ---- Offline inverse. Engine outcomes and demonstration keys are targets
# only. They are not reachable through State, Plan or the ActorView.
@dataclass(frozen=True, slots=True)
class MotionLabel:
    motion: str
    first: int                 # original physical direction edge
    s: int                     # executor's first physical tick
    p: int                     # physical finish/drop/last movement tick
    e: int                     # engine onset (-1 for an abandoned prefix)
    button: int = 0            # one REAL rising B or C; never inferred from ID
    kind: str = "skill"

    @property
    def decision(self):
        return self.s-1


class Demo(NamedTuple):
    char: int
    actions: tuple
    keys: tuple
    faces: tuple
    active: tuple
    front: tuple
    intro: tuple = ()     # same round's pre-fight buffer, not a previous KO


def _skill_start(motion, edges, keys, p, face):
    """Find a physical start, including held first beats and stick shortcuts.
    Use engine-confirmed *family* as an inverse constraint, not as an input.
    No press-minus-constant fallback if the origin is not supported.
    """
    path = [(i,direction(keys[i],face)) for i in edges if i <= p]
    if not path:
        return None
    # The first direction can already have been held before the input buffer.
    def match(d):
        n = len(d)
        for i in range(len(path)-n,-1,-1):
            if p-path[i+n-1][0]>12:
                break
            if tuple(z for _,z in path[i:i+n]) == d and path[i][0] <= p-2:
                return path[i][0]
        return None

    patterns = [SKILL[motion]]
    if motion == "623":
        patterns += [(6,3,2,3),(6,5,2,3)]
    first = max((t for pat in patterns if (t:=match(pat)) is not None), default=None)
    if first is not None:
        return first
    # A roll can have intervening beats. In particular the first 2 is
    # often BEFORE an incidental 6. Starting on the 3 instead manufactures
    # a spurious DP during normalization. Use the same ordered landmarks
    # as the native recognizer, before considering diagonal shortcuts.
    if motion in ("236","214"):
        end = p+1
        for digit in reversed(SKILL[motion]):
            end = next((i for i,d in reversed(path) if i<end and d==digit),None)
            if end is None or (end<p-14 and digit!=2):
                break
        else:
            # A long initial hold still supplies the first direction at
            # the edge of the buffer. A different command in between does
            # not: keep the ordered start only for a continuous first beat.
            if end>=p-14 or all(direction(keys[i],face)==2 for i in range(end,p-14)):
                return end
    # The game's directional buffer also accepts rolling through adjacent
    # diagonals. Require actual down/forward or down/release landmarks.
    for i in range(len(path)-2,-1,-1):
        s,d = path[i]
        if s > p-2 or p-path[i+1][0] > 16:
            continue
        suffix = [q for _,q in path[i+1:]]
        if motion == "22" and d in (1,2,3) and suffix[0] not in (1,2,3):
            if any(a in (1,2,3) for a in suffix[1:]):
                return s
        elif motion == "623" and d in (3,6,9) and 2 in suffix:
            if any(a in (3,6) for a in suffix[suffix.index(2)+1:]):
                return s
        elif motion == "421" and d in (1,4,7) and any(z in (1,2) for z in suffix):
            return s
        elif motion in ("236","214") and d in (1,2,3):
            target = (3,6) if motion == "236" else (1,4)
            if any(z in target for z in suffix):
                return s
    return None


def extract_skills(demo):
    """Separate skill-card activations from directional skill onsets.
    Index e counts the first 5xx in a skill slot, not its later stages.
    """
    char, acts, keys, faces, ok, front, _ = demo
    out, rejected, cards = [], {}, []
    edges = deque(maxlen=12)
    lo = 1
    for e in range(1,len(acts)):
        if not ok[e-1] and not (demo.intro and demo.intro[e-1]):
            edges.clear()
            lo = e+1
            continue
        if keys[e][:2] != keys[e-1][:2]:
            edges.append(e)
        a = acts[e]
        if not (ok[e-1] or ok[e]) or not 500 <= a < 600 or a//20 == acts[e-1]//20:
            continue
        slot = (a-500)//20
        motion = SKILL_SLOT_MOTION[char].get(slot)
        if not motion:
            rejected[e] = "unknown_slot"
            continue
        cid = 100 + slot + len(SKILL_SLOT_MOTION[char])*((a-500)%20//5)
        # Sp alone is not evidence of card use. Require matching front
        # skill card (variant AND slot) and the action actually starting.
        sp = next((k for k in range(e,max(e-16,lo-1),-1)
                   if keys[k][2] & ~keys[k-1][2] & 32),None)
        if sp is not None and cid in (front[sp-1],front[e-1]):
            cards.append(e)
            continue
        p = next((k for k in range(e,max(e-13,lo-1),-1)
                  if keys[k][2] & ~keys[k-1][2] & 6),None)
        if p is None:
            rejected[e] = "no_bc_edge"
            continue
        button = keys[p][2] & ~keys[p-1][2] & 6
        if button not in (2,4):
            rejected[e] = "both_bc_edges"
            continue
        if sp is not None and sp>=p:
            rejected[e] = "conflicting_spell"
            continue
        raw = _skill_start(motion, edges, keys, p, faces[p-1])
        if raw is None and faces[e] != faces[p-1]:
            raw = _skill_start(motion, edges, keys, p, faces[e])
        if raw is None:
            rejected[e] = "no_motion_origin"
            continue
        start = max(raw,p-1-max_wait(char,motion))
        # Do not normalize away the charge/re-press that actually cleared
        # a stale command. Keep it as a literal Direct decision, and start
        # the new buffer on the following tick. No button is synthesized.
        if 400<=acts[p-1]<500 and motion in ("236","214"):
            triggered = next((h for h in range(p-3,start-1,-1)
                              if keys[h][2] & ~keys[h-1][2] & 6 and keys[h][1]==1),None)
            if triggered is not None:
                start = max(start,triggered+1)
        if start < lo or start > p-2 or (out and start<=out[-1].p):
            rejected[e] = "overlap"
            continue
        out.append(MotionLabel(motion,raw,start,p,e,button))
    return out, rejected, cards


def _segments(demo, positives):
    """Offer exact dash/HJ programs and negative examples. Admission still
    requires the same real executor, including event and cooldown masks.
    """
    ch, acts, keys, faces, ok, _, _ = demo
    intervals = {x.s:x for x in positives}
    protected = {i for x in positives for i in range(x.s,x.p+1)}
    for e in range(1,len(acts)):
        if not ok[e-1] or acts[e]==acts[e-1]:
            continue
        for motion, ids in MOVE_IDS.items():
            if acts[e] not in ids:
                continue
            for last in range(e,max(e-13,0),-1):
                start = last-len(MOVE[motion])+1
                if start < 1 or any(i in protected or not ok[i-1] for i in range(start,last+1)):
                    continue
                if all(keys[start+j]==key(d,b,faces[start-1]) for j,(d,b) in enumerate(MOVE[motion])):
                    intervals[start] = MotionLabel(motion,start,start,last,e,kind="move")
                    protected.update(range(start,last+1))
                    break
    # Do not reserve territory for discarded negatives. An earlier accepted
    # span owns its DROP tick; by increasing leave time this is earliest-finish
    # interval scheduling. Real skills and exact moves always take precedence.
    negative, skipped = {}, {}
    for span in abandon_candidates(demo):
        if not 300 <= acts[span.first-1] < 600:
            continue  # no neutral navigation, block switches or optional stun-only set
        negative[span.first] = span
        if any(i in protected for i in range(span.s,span.p+1)):
            skipped[span.first] = "positive_or_move"
        elif span.s in intervals:
            skipped[span.first] = "overlap"
        elif any(keys[i][2] & ~keys[i-1][2] & 38 for i in range(span.s,span.p)):
            skipped[span.first] = "later_trigger"
        elif not all(ok[i-1] for i in range(span.s,span.p+1)):
            skipped[span.first] = "round_boundary"
        elif keys[span.p][2] not in CHORDS:
            skipped[span.first] = "unsupported_drop"
        else:
            intervals[span.s] = span
    return intervals,negative,skipped


def abandon_candidates(demo):
    """Denominator from abandon.py: two transitions into a complete
    command, then a distinct exit t3. No B/C/Sp EDGE in [s, t2+16].
    A human may hold the first beat 1..8f and the second 1..13f.
    """
    reverse = {SKILL[m]:m for m in SKILL_SLOT_MOTION[demo.char].values()}
    keys = demo.keys
    directions = [direction(k,f) for k,f in zip(keys,demo.faces)]
    edges = [i for i in range(1,len(keys)) if directions[i]!=directions[i-1]]
    for s,t1,t2,leave in zip(edges,edges[1:],edges[2:],edges[3:]):
        if s<2 or not demo.active[s] or t1-s>8 or t2-t1>13:
            continue
        m = reverse.get((directions[s],directions[t1],directions[t2]))
        if not m or any(keys[j][2] & ~keys[j-1][2] & 38
                        for j in range(s,min(len(keys),t2+17))):
            continue
        start = max(s,leave-max_wait(demo.char,m)-1)
        yield MotionLabel(m,s,start,leave,-1,kind="abandon")
@dataclass(frozen=True, slots=True)
class Label:
    """Answers for one observed tick. literal has *no* policy targets."""
    answers: tuple = ()
    literal: Key | None = None


class Record(NamedTuple):
    labels: tuple                 # indexed by observation: [s-1], [p-1]
    accepted: tuple
    rejected: dict
    skill_cards: tuple
    skipped: dict
    true_delays: tuple
    negatives: dict
    expiry_shifts: tuple = ()


def _ask_direct(world, plan, hold=1, root=NONE):
    if world[2] not in CHORDS:
        # Keep the demonstration's exact physical input on the wire. There is
        # deliberately no fifteenth model action and no target on this frame.
        return Label(literal=world)
    return Label((root, direction(world,plan.now.face), world[2], hold))


def _drive(executor, v, plan, label):
    if label.literal is not None:
        if (label.answers or plan.root is None or plan.root.name != "prefix" or
                label.literal[2] in CHORDS or label.literal[:2] not in PAD.values()
                or not 0 <= label.literal[2] < 64):
            raise ValueError("literal replay is only for unsupported demonstration chords")
        return executor._commit(State(v["t"],plan.now,label.literal,control_stages=executor.state.control_stages),
                                Step(label.literal,(),plan.edges,"literal"))
    return executor._commit(*_emit(v,executor.state,plan,label.answers))


def _observe(stream, packet, side, world):
    # No raw demonstration directions or pressed buttons go into prefix/held
    # history, not even on frames without a decision.
    f, ext = packet
    return stream.step(f,ext,sent=(world,ZERO) if not side else (ZERO,world))


def replay_labels(packets, side, labels, *, delay=12, control_stages=()):
    """The sole source of model-side BC views. Yield PRE-answer view, plan
    and actual emitted step. No access to future labels or match metadata.
    """
    actor, stream = Executor(control_stages=control_stages), PerceptionV15(side,delay)
    world = ZERO
    it = iter(packets)
    for label in labels:
        v = actor.inputs(_observe(stream,next(it),side,world))
        query = actor.plan(v)
        step = _drive(actor,v,query,label)
        world = step.key
        yield v, query, step


def _attacking(v):
    a = v["me.action"]
    return a is not None and 300 <= a < 600


def issued_directions(keys, face):
    """World keys reduced to physical direction edges in ONE fixed basis."""
    result=[]
    for k in keys:
        d=direction(k,face)
        if not result or result[-1]!=d:
            result.append(d)
    return tuple(result)


def _try_span(actor, stream, packets, demo, side, v, span):
    """Speculative compilation on a fork of the REAL executor + perception.
    Reject the whole span, not just the finish, when the replay cannot fit.
    """
    if span.kind == "abandon" and not _attacking(v):
        return "shift_outside_attack"
    ex = Executor(actor.snapshot())
    obs = PerceptionV15(side)
    obs.restore(stream.snapshot())
    result = []
    for i in range(span.s,span.p+1):
        plan = ex.plan(v)
        if span.kind=="abandon" and 50 <= plan.now.action <= 166:
            return "entered_stun"
        if i == span.s:
            if not plan.root or plan.root.name != "prefix" or span.motion not in plan.root.choices:
                if span.motion=="623" and _prefix_dash(demo.char,plan.now,ex.state.history):
                    return "conflict_prefix_66"
                return "prefix_mask"
            label = Label((span.motion,))
        elif span.kind == "move":
            if plan.root:
                return "short_move"
            label = Label()
        elif i == span.p:
            if not plan.root or plan.root.name != "finish":
                return "forced_at_press"
            if span.kind == "abandon":
                if DROP not in plan.root.choices:
                    return "drop_mask"
                label = _ask_direct(demo.keys[i],plan,root=DROP)
            else:
                name = "B" if span.button==2 else "C"
                if name not in plan.root.choices:
                    if command_face(v,plan.now)!=ex.state.facing and span.motion!="22":
                        return "finish_mask"  # pre-existing task 02 turn
                    reason = conflict(v,ex.state,name).reason
                    if reason:
                        return "conflict_"+reason
                    return "finish_mask"
                label = Label((name,))
        elif plan.root is None:
            label = Label()
        elif plan.root.name == "finish":
            label = Label((WAIT,))
        else:
            return "expired"
        sent = _drive(ex,v,plan,label).key
        if (span.kind=="move" or (span.kind=="abandon" and i==span.p)) and sent!=demo.keys[i]:
            return "movement_change"
        if span.kind == "skill" and i==span.p and sent[2]!=span.button:
            return "wrong_button"
        if span.kind=="skill" and i==span.p:
            # Offline rejection ONLY, after issuing all physical keys.
            # The basis for recognition at e is the facing BEFORE the
            # transition, not the facing in the resulting skill pose.
            emitted=ex.state.history[-(span.p-span.s+1):]
            if issued_directions(emitted,demo.faces[span.e-1])!=SKILL[span.motion]:
                return "recognition_direction"
        result.append(label)
        if i < span.p:
            v = ex.inputs(_observe(obs,packets[i],side,sent))
    return result


def _run_lengths(keys, stops):
    # Duration targets have lookahead; availability and interrupts never do.
    runs = [1]*len(keys)
    for i in range(len(keys)-2,0,-1):
        if keys[i] == keys[i+1] and i+1 not in stops:
            runs[i] = min(8,runs[i+1]+1)
    return runs


def label_episode(packets, side, demo: Demo, *, delay=12, control_stages=()):
    """Inverse targets for a continuous recording, independent of weight files.
    packets is an indexable collection of (Frame, Ext). Demo may be extracted
    from a raw cache but is used exclusively for offline target construction.
    """
    if len(packets) != len(demo.keys) or not len(packets):
        raise ValueError("one physical key per frame required")
    skills, misses, cards = extract_skills(demo)
    starts,negative,excluded = _segments(demo,skills)
    actor, stream = Executor(control_stages=control_stages), PerceptionV15(side,delay)
    runs = _run_lengths(demo.keys,starts)
    labels, accepted, skipped, delays = [], [], {}, []
    expiry_shifts = []
    world = ZERO
    wait_from = None
    for i in range(1,len(packets)):
        v = actor.inputs(_observe(stream,packets[i-1],side,world))
        plan = actor.plan(v)
        if i in negative and not _attacking(v):
            excluded.setdefault(i,"not_visible_attack")
        if i in starts:
            span = starts[i]
            if span.kind=="abandon" and len(labels)>i-1:
                excluded.setdefault(span.first,"overlap")
            if span.kind=="abandon" and span.first in excluded:
                program=excluded[span.first]
            else:
                program = _try_span(actor,stream,packets,demo,side,v,span)
            if isinstance(program,str):
                if (span.kind=="skill" and program in ("conflict_own_expired","conflict_own_may_expire",
                        "conflict_joined_down","conflict_dash_consumed","conflict_brake_consumed",
                        "conflict_jump_consumed","conflict_landing_consumed","recognition_direction") and
                        i+2<span.p and i+1 not in starts and
                        demo.keys[i][:2]==demo.keys[i+1][:2] and
                        direction(demo.keys[i],command_face(v,plan.now))==SKILL[span.motion][0]):
                    # Keep one more REAL held first beat (Direct), then
                    # re-try the identical executor. No new direction, no
                    # change to p, no read of e for timing. Never do this
                    # after a distinct direction. Preserve the actual
                    # previous buttons (e.g. a held D followed by release).
                    starts[i+1]=replace(span,s=i+1)
                    runs[i]=1
                    expiry_shifts.append((span.p,i,i+1))
                elif span.kind=="skill":
                    misses[span.e] = program
                elif span.kind=="abandon":
                    excluded[span.first]=program
                else:
                    skipped[i] = program
            else:
                if len(labels) != i-1:
                    raise ValueError("overlapping programs")
                labels.extend(program)
                accepted.append(span)
        if len(labels) == i-1:
            if plan.root is None:
                labels.append(Label())
            else:
                duration = 6 if runs[i]==7 else runs[i]
                labels.append(_ask_direct(demo.keys[i],plan,duration))
        step = _drive(actor,v,plan,labels[i-1])
        world = step.key
        # Count true delays from the first legal idle tick, not from a
        # previous human button release occurring during startup or hitstop.
        a = v["me.action"]
        airborne = (v["me.y"] or 0)>0 and a < 50
        free = airborne or 200 <= a <= 214
        ready = (v["can_cancel_now"] or free) and not v["me.hitstop"]
        if not demo.active[i-1] or not ready:
            wait_from = None
        elif world[2] or (step.heads and step.heads[0] in MOVE):
            if wait_from and i-wait_from[0]>=3:
                delays.append((wait_from[0],i,wait_from[1]))
            wait_from = None
        elif not wait_from or "cancel" in plan.edges:
            wait_from = (i, "cancel" if v["can_cancel_now"] else "free")
    ledger = {i:(span,excluded.get(i,"accepted")) for i,span in negative.items()}
    return Record(tuple(labels),tuple(accepted),misses,tuple(cards),skipped,tuple(delays),ledger,
                  tuple(expiry_shifts))


def validate_replay(packets, side, demo, record, *, delay=12, control_stages=()):
    """Replay from empty state, validating every level and conditional choice.
    Yield only after checking it. Never reconstruct the state from human keys.
    """
    if len(record.labels) != len(demo.keys)-1:
        raise ValueError("incomplete replay")
    spans = {s.s:s for s in record.accepted}
    skill = None
    issued = []
    negative = None
    replay = replay_labels(packets,side,record.labels,delay=delay,control_stages=control_stages)
    for i, (v,plan,step) in enumerate(replay,1):
        if i in spans:
            span = spans[i]
            if step.heads != (span.motion,):
                raise ValueError(f"wrong start {i}")
            if span.kind=="skill":
                skill = span
                issued = []
            if span.kind=="abandon":
                negative=span
        if negative:
            if i==negative.p:
                if (step.heads[0]!=DROP or step.key!=demo.keys[i] or
                        v["prefix_frames"]!=i-negative.s):
                    raise ValueError(f"wrong drop {i}")
                negative=None
            elif i>negative.s and (step.heads not in ((),(WAIT,)) or step.key[2]):
                raise ValueError(f"bad abandoned prefix {i}")
        elif skill:
            issued.append(step.key)
            if i==skill.p:
                slot = (demo.actions[skill.e]-500)//20
                rising = demo.keys[i][2] & ~demo.keys[i-1][2] & 6
                if (step.heads not in (("B",),("C",)) or step.key[2]!=rising or
                    step.key[2]!=skill.button or SKILL_SLOT_MOTION[demo.char].get(slot)!=skill.motion or
                    v["prefix"]!=SKILL[skill.motion][:2] or v["prefix_frames"]!=i-skill.s or
                    issued_directions(issued,demo.faces[skill.e-1])!=SKILL[skill.motion]):
                    raise ValueError(f"wrong skill finish {i}")
                skill = None
            elif i>skill.s and (step.heads not in ((),(WAIT,)) or step.key[2]):
                raise ValueError(f"bad in-flight frame {i}")
        elif step.key != demo.keys[i]:
            raise ValueError(f"ordinary key mismatch {i}")
        yield v, plan, step
    if skill is not None or negative is not None:
        raise ValueError("incomplete motion")



