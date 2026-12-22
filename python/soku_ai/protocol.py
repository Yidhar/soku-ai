"""Wire v3. No native padding, implicit byte order or pickle."""
from dataclasses import dataclass, astuple, replace
from struct import Struct

HEADER, HELLO, CONTROL, INPUT, PREFIX, PLAYER, OBJECT = map(Struct, (
    "<IHHII", "<BBH", "<B", "<bbB", "<6Hi3B", "<4fbB4Hh4Hh5H2HbbBhB3HB", "<6f4Bh"))
DUAL_INPUT = Struct("<bbBbbB")
FRAME_SIZE = PREFIX.size + 2*PLAYER.size
MAGIC, VERSION, CAP = 0x554B4F53, 3, 128
assert [s.size for s in (HEADER, HELLO, CONTROL, INPUT, PREFIX, PLAYER, OBJECT)] == [16,4,1,3,19,65,30]

@dataclass(frozen=True)
class Fighter:
    x:float=0; y:float=0; vx:float=0; vy:float=0
    face:int=1; character:int=0; action:int=0; sequence:int=0; pose:int=0; sub:int=0
    hp:int=10000; spirit:int=1000; untech:int=0; limit:int=0; air:int=0; flight:int=0
    cards:tuple=(65535,)*5
    hits:int=0; damage:int=0; kx:int=0; ky:int=0; buttons:int=0; graze_timer:int=0; graze_frame:int=0
    max_spirit:int=1000; spirit_regen_delay:int=0; time_with_broken_orb:int=0; ground_dash_count:int=0

@dataclass(frozen=True)
class Object:
    x:float; y:float; vx:float; vy:float; w:float; h:float
    owner:int; alive:int; graze:int; collision:int; graze_count:int=0

@dataclass(frozen=True)
class Frame:
    seq:int; weather:int; players:tuple; objects:tuple=()
    displayed_weather:int=0; weather_counter:int=0; scene_id:int=0; sub_mode:int=0
    match_state:int=0; current_round:int=0; p1_wins:int=0; p2_wins:int=0

# Extension packet (kind 6). The bridge sends one after every frame packet, and only when the game was started with
# SOKU_BRIDGE_EXT=1 (its handshake then carries EXT_FLAG in the mode byte): what the th123_ai tool reads from game
# memory and the v3 frame does not hold, as raw values (script_ai interprets them). Layout = cpp/soku_bridge/wire.hpp:
# ExtHead, ExtPlayer[2], then for P1 and P2 their objects (at most EXT_OBJ_CAP each), each an ExtObj followed by its
# hurt boxes, attack boxes and one more box per set bit of attack_rot. Never part of a shard.
# ExtHead.flags bit 0 (EXT_OBJ_V2, bridges built from 2026-12-11 on): every ExtObj carries 8 more bytes, the object's
# collision state (GameObjectBase +0x190 collisionType, +0x194 collisionLimit, +0x1B8 / +0x1BC their values of the
# previous frame) and GameObject +0x394 grazeCounter / +0x396 projectile-hit counter. Without the bit (data/ext_corpus_v1)
# the records are the 48-byte v1 layout and those fields decode as 0.
# ExtHead.flags bit 1 (EXT_NET, bridges built from 2026-12-12 on, netplay scenes 13 / 14 with a net object only): an
# 8-byte ExtNet block after the last object record (Ext.net, None without it): giuroll's input delay, frames simulated
# on guessed remote input, deepest rollback and rollback count since the previous frame packet, stall ticks since the
# previous frame packet, giuroll presence (bit 0 loaded, bit 1 rollback callbacks registered) and whether this side
# hosts. Decoders from before it reject such packets ("ext object span"): deploy the DLL together with this file.
# ExtHead.flags bit 2 (EXT_CONFIRMED, only with EXT_NET; bridges whose giuroll rollback callbacks are registered): 5 more
# bytes after ExtNet, the frame C of the oldest save giuroll still holds after the tick (every input before C is
# confirmed: the state at the start of C is final) and the number of kind-7 packets that follow (ExtNet.confirmed_frame
# / confirmed_count). Kind 7 (CONFIRMED_KIND, same seq): one confirmed snapshot each (ConfirmedFrame), for every frame
# confirmed since the previous frame packet, oldest first, C last; `frame_ext` reads them into Ext.confirmed.
# ExtHead.flags bit 3 (EXT_TRUNCATED) only appears in a snapshot's extension body: object records were cut to fit.
# Frame numbers are the game's frame counter (Ext.time), continuous over a match: the state of a frame packet whose
# packet has time F is the state at the start of frame F, the same instant a snapshot of frame F holds. When giuroll
# raises its delay during a rollback, a frame packet can repeat the previous packet's time with a corrected state.
# ExtHead.flags bit 4 (EXT_V14 = 0x10): appended at the end of the kind-6 payload (after object records, and after
# ExtNet / ExtConfirmed when present), two fixed-size ExtPlayerV14 records [P1, P2] (62 bytes each, 124 bytes total).
# Carries V14 Actor-fair HUD/visual/skill/flight/charge fields plus CTDE Critic-only internal timers (clearly
# separated; Actor must NEVER read CTDE-only fields). Older packets without EXT_V14 decode with Ext.v14 = None.
EXT_KIND, EXT_FLAG, EXT_OBJ_CAP, EXT_OBJ_V2, EXT_NET = 6, 0x80, 512, 0x01, 0x02
EXT_LEGACY_OBJ_CAP = 256
# A wide writer marks kind 6 when either player crosses 256. Ordinary
# packets and the V3 object layout are unchanged. This is not EXT_TRUNCATED.
EXT_WIDE_OBJECTS = 0x40
EXT_CONFIRMED, EXT_TRUNCATED, EXT_V14, EXT_OBJ_V3, CONFIRMED_KIND = 0x04, 0x08, 0x10, 0x20, 7
EXT_HEAD, EXT_PLAYER, EXT_OBJECT, EXT_OBJECT2, EXT_OBJECT3, EXT_BOX, EXT_NETB, EXT_CONFB, EXT_PLAYER_V14 = map(Struct, (
    "<I4B4H", "<4Ih4B60ih2Bf2H3f5H16s2h2H2f3H2B8i160s", "<I4f4IH2hb5B", "<I4f4IH2hb5BBbBb2h",
    "<I4f4IH2hb5BBbBb2h2H", "<4i", "<4BH2B", "<IB", "<3Bhfh16sBh2f3hiB5Bhfh"))
assert [s.size for s in (EXT_HEAD, EXT_PLAYER, EXT_OBJECT, EXT_OBJECT2, EXT_OBJECT3, EXT_BOX, EXT_NETB, EXT_CONFB, EXT_PLAYER_V14)] == [
    16, 528, 48, 56, 60, 16, 8, 5, 62]
EXT_MIN = EXT_HEAD.size + 2*EXT_PLAYER.size
EXT_MAX = (EXT_MIN + 2*EXT_OBJ_CAP*(EXT_OBJECT3.size + 15*EXT_BOX.size)
           + EXT_NETB.size + EXT_CONFB.size + 2*EXT_PLAYER_V14.size)
CONFIRMED_HEAD = Struct("<2I")   # kind 7: frame, frame body length; then the frame body and the extension body
_NO_BOXES = ((0,0,0,0),)*5

@dataclass(frozen=True)
class ExtFighter:
    """One player. Offsets are relative to the player object (th123_ai's SWRSAddr.ini, 1.10a)."""
    frame:int=0                      # +0x144 u32: frames since the motion began
    image:int=0                      # [+0x150]+0x0A, 4 bytes as the tool reads them (image id in the low 16 bits)
    frame_flags:int=0                # [+0x150]+0x4C
    attack_flags:int=0               # [+0x150]+0x50
    hitstop:int=0                    # +0x196 i16
    n_attack:int=0; n_hurt:int=0     # +0x1CB / +0x1CC
    hurt_rot:int=0; attack_rot:int=0 # bit i: the pointer at +0x334+4i / +0x320+4i is not null
    hurt:tuple=_NO_BOXES             # +0x1D0: (left, top, right, bottom) x 5, as stored
    attack:tuple=_NO_BOXES           # +0x220
    attack_rot_box:tuple=_NO_BOXES   # the 16 bytes behind the +0x320 pointer of each attack box (zeros if null)
    time_stop:int=0                  # +0x4A8 i16
    correction:int=0                 # +0x4AD u8
    card_count:int=0                 # +0x5E6 u8: full cards of the gauge
    combo_rate:float=1.0             # +0x4B0
    combo_limit:int=0                # +0x4B8 u16
    card_gauge:int=0                 # +0x5E4 u16: 0..499 towards the next card
    speed_power:float=1.0            # +0x4D0
    attack_power:float=1.0           # +0x530
    defense_power:float=1.0          # +0x534
    card_cost:tuple=(65535,)*5       # cost stored with each card of the hand (65535: no card)
    skills:bytes=bytes(16)           # +0x6C4: level per skill id, 0xFF = not available
    sor_timer:int=0; heal_timer:int=0            # +0x526 / +0x528 i16
    grimoires:int=0; fans:int=0                  # +0x560 / +0x834 u16
    dolls:float=0.0; rod:float=0.0               # +0x840 / +0x844 (floats in the game)
    dragon_star:int=0; drops:int=0; drop_timer:int=0   # +0x84E / +0x850 / +0x852 u16
    key_valid:int=0                  # 0: no keymap manager (COM), 1: read from it, 2: the bridge's own input
    tail_len:int=0                   # bytes of `tail` that exist for this character
    keys:tuple=(0,)*8                # key manager -> keymap manager +0x38: x axis, y axis, A, B, C, D, AB, BC counters
    tail:bytes=bytes(160)            # +0x890..: the character-specific part of the object, zero padded

@dataclass(frozen=True)
class ExtObject:
    """One object of a player's object list (+0x6F8), in list order; boxes as stored in the object."""
    id:int=0                         # address of the object: unique while it lives
    x:float=0; y:float=0; vx:float=0; vy:float=0
    frame:int=0; image:int=0; frame_flags:int=0; attack_flags:int=0
    action:int=0; hp:int=0; hitstop:int=0; direction:int=0
    n_attack:int=0; n_hurt:int=0; hurt_rot:int=0; attack_rot:int=0
    active:int=0                     # +0x34C != 0, the condition for being in Frame.objects
    hurt:tuple=(); attack:tuple=()
    attack_rot_box:tuple=()          # one per set bit of attack_rot, lowest bit first
    # EXT_OBJ_V2 only (0 in v1 packets):
    collision_type:int=0             # +0x190: 0 none, 1 hit, 2 blocked, 3, 4 bullet clash (high density), 5,
                                     # 6 grazed, 7 armored, 8 bullet clash (same density); set by the last contact
    collision_limit:int=0            # +0x194 (signed char): contacts this object may still make; 0 = used up
    prev_collision_type:int=0        # +0x1B8: collision_type of the previous frame
    prev_collision_limit:int=0       # +0x1BC: collision_limit of the previous frame
    graze_counter:int=0              # GameObject +0x394 (the frame packet's Object.graze_count)
    projectile_hits:int=0            # GameObject +0x396 (SokuLib: otherProjectileHit)
    # EXT_OBJ_V3 only (-1 in v1/v2 packets):
    sequence:int=-1                  # AnimationObject::frameState.sequenceId (+0x13E u16)
    pose:int=-1                      # AnimationObject::frameState.poseId (+0x140 u16)

@dataclass(frozen=True)
class ExtNet:
    """Netplay state of the frame (ExtHead.flags & EXT_NET; cpp/soku_bridge/wire.hpp ExtNet)."""
    local_delay:int=0                # giuroll input delay (net object +0x80)
    spec_frames:int=0                # saved rollback states - 1: frames simulated on guessed remote input
    rollback_depth:int=0             # deepest rollback since the previous frame packet (frames; 0 = none)
    rollbacks:int=0                  # rollbacks since the previous frame packet
    stall_ticks:int=0                # scene ticks without a simulated frame since the previous frame packet
    giuroll:int=0                    # bit 0 giuroll.dll loaded, bit 1 rollback callbacks registered
    is_host:int=0                    # 1 = server / P1
    confirmed_frame:int=0            # EXT_CONFIRMED: frame C of the oldest save giuroll holds (the state at its start is final)
    confirmed_count:int=0            # EXT_CONFIRMED: kind-7 packets that follow

@dataclass(frozen=True)
class ExtPlayerV14:
    """Per-player V14 extension fields (ExtHead.flags & EXT_V14; cpp/soku_bridge/wire.hpp ExtPlayerV14).
    Strictly partitioned into Actor-fair fields (HUD/visual/public) and CTDE Critic-only fields (ZERO Actor access)."""
    # --- Actor-fair fields (HUD / visual / public) ---
    deck_remaining:int=0                  # +0x5C0 u8: deckInfo.deck.size (0..20 HUD count ONLY, NEVER undrawn card IDs)
    hand_card_used:int=0                  # +0x60C u8: hand.handCardUsed (used/discarded count)
    has_spotlight:int=0                   # +0x4CD u8: Calm weather spotlight visual indicator (0/1)
    confusion_timer:int=0                 # +0x524 i16: confusionDebuffTimer (frames; visual confusion state)
    magic_potion_timer:float=0.0          # +0x848 f32: magicPotionTimeLeft (frames; verified th123.exe 0x4864d7/0x488ce0:
                                          #             starts at 360.0f on use, decrements by 1.0f/frame while adding +10 spirit/frame)
    stopwatch_timer:int=0                 # +0x84C i16: stopwatchTimeLeft (frames; verified th123.exe 0x485fe9: starts at 50)
    skill_levels_raw:bytes=bytes(16)      # +0x6A4 u8[16]: effectiveSkillLevel (distinct from +0x6C4 skills; includes Sprinkle Lv4!)
    charged_attack:int=0                  # +0x7F4 u8: chargedAttack (0/1; guard-crush 6A/3A charge telegraph)
    red_hp:int=0                          # +0x498 i16: redHP (0..10000; HUD recoverable red HP)
    flight_speed:float=0.0                # +0x7DC f32: flightSpeed (px/frame; true +0x7DC bypassing Player.hpp +0x10 bug)
    flight_angle:float=0.0                # +0x7E0 f32: flightAngle (DEGREES -180..+180; verified th123.exe 0x48a615; true +0x7E0)
    # --- CTDE Critic-only fields (ZERO Actor access; training/SMDP-only!) ---
    melee_invul_timer:int=0               # +0x51C i16: CTDE-only
    grab_invul_timer:int=0                # +0x51E i16: CTDE-only
    projectile_invul_timer:int=0          # +0x520 i16: CTDE-only
    superarmor_damage_taken:int=0         # +0x188 i32: CTDE-only (unsigned int in SokuLib CharacterManager.hpp:149)
    skill_cancel_count:int=0              # +0x4C8 u8: CTDE-only (int clamped 0..255)
    skill_cancels_used:tuple=(0,0,0,0,0)  # +0x800 u8[5]: CTDE-only (bool[5] at true +0x800, bypassing +0x10 bug)
    river_mist_counter:int=0              # +0x4D4 i16: CTDE-only
    river_mist_speed:float=0.0            # +0x74C f32: CTDE-only (riverMistAdditionalSpeed)
    spell_stop_counter:int=0              # +0x4A6 i16: CTDE-only / SMDP freeze dt=0

EXT_V14_ACTOR_FAIR_FIELDS = (
    "deck_remaining", "hand_card_used", "has_spotlight", "confusion_timer",
    "magic_potion_timer", "stopwatch_timer", "skill_levels_raw",
    "charged_attack", "red_hp", "flight_speed", "flight_angle",
)
EXT_V14_CTDE_ONLY_FIELDS = (
    "melee_invul_timer", "grab_invul_timer", "projectile_invul_timer",
    "superarmor_damage_taken", "skill_cancel_count", "skill_cancels_used",
    "river_mist_counter", "river_mist_speed", "spell_stop_counter",
)

@dataclass(frozen=True)
class Ext:
    seq:int
    time:int=0                       # 0x008985D8 u32: the game's frame counter
    stage:int=0                      # 0x008971CE u8: loaded stage (the tool's stage_number)
    stage2:int=0                     # 0x00899D0C u8: selected stage
    bgm:int=0                        # 0x00899D0D u8
    flags:int=0
    players:tuple=(ExtFighter(),ExtFighter())
    objects:tuple=((),())            # per player, at most EXT_OBJ_CAP each
    object_totals:tuple=(0,0)        # length of each object list in the game
    net:object=None                  # ExtNet (flags & EXT_NET) or None
    confirmed:tuple=()               # ConfirmedFrame snapshots that followed this packet (frame_ext), oldest first
    v14:object=None                  # (ExtPlayerV14, ExtPlayerV14) when flags & EXT_V14, else None

@dataclass(frozen=True)
class ConfirmedFrame:
    """A confirmed snapshot (kind 7): the frame packet and extension packet contents of game frame `frame` as the
    bridge saw them when giuroll saved that frame, with every input before it confirmed. `state.seq` / `ext.seq`
    are the seq of the frame packet they arrived with; `ext.time` == `frame`."""
    frame:int
    state:object                     # Frame
    ext:object                       # Ext (no net block)
    @property
    def truncated(self): return bool(self.ext.flags&EXT_TRUNCATED)

def _ext_boxes(o):
    nh,na=min(o.n_hurt,5),min(o.n_attack,5)
    return nh,na,[k for k in range(na) if o.attack_rot>>k&1]

def encode_ext(e):
    if len(e.players)!=2 or len(e.objects)!=2 or any(len(o)>EXT_OBJ_CAP for o in e.objects): raise ValueError("ext cardinality")
    data=bytearray(EXT_HEAD.pack(e.time,e.stage,e.stage2,e.bgm,e.flags,*e.object_totals,*map(len,e.objects)))
    for p in e.players:
        v=astuple(p)
        data.extend(EXT_PLAYER.pack(*v[:9],*(c for g in v[9:12] for b in g for c in b),*v[12:21],*v[21],*v[22:34],*v[34],v[35]))
    for objs in e.objects:
        for o in objs:
            nh,na,rot=_ext_boxes(o)
            if (len(o.hurt),len(o.attack),len(o.attack_rot_box))!=(nh,na,len(rot)): raise ValueError("ext object boxes")
            v=astuple(o)
            if e.flags&EXT_OBJ_V3:
                data.extend(EXT_OBJECT3.pack(*v[:18],*v[21:27],max(0,v[27])&0xFFFF,max(0,v[28])&0xFFFF))
            elif e.flags&EXT_OBJ_V2:
                data.extend(EXT_OBJECT2.pack(*v[:18],*v[21:27]))
            else:
                data.extend(EXT_OBJECT.pack(*v[:18]))
            for b in (*o.hurt,*o.attack,*o.attack_rot_box): data.extend(EXT_BOX.pack(*b))
    if bool(e.flags&EXT_NET)!=(e.net is not None) or (e.flags&EXT_CONFIRMED and not e.flags&EXT_NET):
        raise ValueError("ext net block")
    if e.net is not None:
        n=e.net
        data.extend(EXT_NETB.pack(n.local_delay,n.spec_frames,n.rollback_depth,n.rollbacks,n.stall_ticks,n.giuroll,n.is_host))
        if e.flags&EXT_CONFIRMED: data.extend(EXT_CONFB.pack(n.confirmed_frame,n.confirmed_count))
    if bool(e.flags&EXT_V14)!=(e.v14 is not None):
        raise ValueError("ext v14 block")
    if e.v14 is not None:
        if len(e.v14)!=2: raise ValueError("ext v14 cardinality")
        for p14 in e.v14:
            if len(p14.skill_levels_raw)!=16 or len(p14.skill_cancels_used)!=5:
                raise ValueError("ext v14 field length")
            data.extend(EXT_PLAYER_V14.pack(
                p14.deck_remaining, p14.hand_card_used, p14.has_spotlight, p14.confusion_timer,
                p14.magic_potion_timer, p14.stopwatch_timer, p14.skill_levels_raw,
                p14.charged_attack, p14.red_hp, p14.flight_speed, p14.flight_angle,
                p14.melee_invul_timer, p14.grab_invul_timer, p14.projectile_invul_timer,
                p14.superarmor_damage_taken, p14.skill_cancel_count, *p14.skill_cancels_used,
                p14.river_mist_counter, p14.river_mist_speed, p14.spell_stop_counter))
    return packet(EXT_KIND,e.seq,data)

def decode_ext(seq,data):
    if not EXT_MIN<=len(data)<=EXT_MAX: raise ValueError("ext size")
    time,stage,stage2,bgm,flags,t0,t1,n0,n1=EXT_HEAD.unpack_from(data)
    if max(n0,n1)>EXT_OBJ_CAP or n0>t0 or n1>t1: raise ValueError("ext object count")
    ps=[]
    for offset in (EXT_HEAD.size,EXT_HEAD.size+EXT_PLAYER.size):
        v=EXT_PLAYER.unpack_from(data,offset)
        boxes=[tuple(tuple(v[9+20*g+4*i:13+20*g+4*i]) for i in range(5)) for g in range(3)]
        ps.append(ExtFighter(*v[:9],*boxes,*v[69:78],v[78:83],*v[83:95],v[95:103],v[103]))
    pos=EXT_MIN; objects=[]
    rec=EXT_OBJECT3 if flags&EXT_OBJ_V3 else (EXT_OBJECT2 if flags&EXT_OBJ_V2 else EXT_OBJECT)
    for n in (n0,n1):
        objs=[]
        for _ in range(n):
            if pos+rec.size>len(data): raise ValueError("ext object span")
            v=rec.unpack_from(data,pos); pos+=rec.size
            o=ExtObject(*v[:18],(),(),(),*v[18:])
            nh,na,rot=_ext_boxes(o); count=nh+na+len(rot)
            if pos+count*EXT_BOX.size>len(data): raise ValueError("ext object span")
            b=[EXT_BOX.unpack_from(data,pos+EXT_BOX.size*i) for i in range(count)]; pos+=count*EXT_BOX.size
            objs.append(replace(o,hurt=tuple(b[:nh]),attack=tuple(b[nh:nh+na]),attack_rot_box=tuple(b[nh+na:])) if count else o)
        objects.append(tuple(objs))
    net=None
    if flags&EXT_CONFIRMED and not flags&EXT_NET: raise ValueError("ext confirmed without net")
    if flags&EXT_NET:
        if pos+EXT_NETB.size>len(data): raise ValueError("ext net span")
        net=ExtNet(*EXT_NETB.unpack_from(data,pos)); pos+=EXT_NETB.size
        if flags&EXT_CONFIRMED:
            if pos+EXT_CONFB.size>len(data): raise ValueError("ext net span")
            net=replace(net,**dict(zip(("confirmed_frame","confirmed_count"),EXT_CONFB.unpack_from(data,pos))))
            pos+=EXT_CONFB.size
    v14=None
    if flags&EXT_V14:
        if pos+2*EXT_PLAYER_V14.size>len(data): raise ValueError("ext v14 span")
        p14s=[]
        for _ in range(2):
            v=EXT_PLAYER_V14.unpack_from(data,pos); pos+=EXT_PLAYER_V14.size
            p14s.append(ExtPlayerV14(*v[:16], v[16:21], *v[21:]))
        v14=tuple(p14s)
    if pos!=len(data): raise ValueError("ext object span")
    return Ext(seq,time,stage,stage2,bgm,flags,tuple(ps),tuple(objects),(t0,t1),net,(),v14)

def encode_confirmed(seq,c):
    """Kind-7 packet of a ConfirmedFrame (the bridge's layout; for tests and tools)."""
    fb=encode(replace(c.state,seq=seq))[HEADER.size:]
    eb=encode_ext(replace(c.ext,seq=seq))[HEADER.size:]
    return packet(CONFIRMED_KIND,seq,CONFIRMED_HEAD.pack(c.frame,len(fb))+fb+eb)

def decode_confirmed(seq,data):
    if len(data)<CONFIRMED_HEAD.size: raise ValueError("short confirmed snapshot")
    frame,fl=CONFIRMED_HEAD.unpack_from(data)
    a=CONFIRMED_HEAD.size
    if a+fl>len(data): raise ValueError("confirmed snapshot span")
    e=decode_ext(seq,data[a+fl:])
    if e.flags&(EXT_NET|EXT_CONFIRMED) or e.time!=frame: raise ValueError("confirmed snapshot ext")
    return ConfirmedFrame(frame,decode(seq,data[a:a+fl]),e)

def packet(kind, seq, payload):
    return HEADER.pack(MAGIC,VERSION,kind,len(payload),seq)+payload

def encode(f):
    if len(f.objects)>CAP or len(f.players)!=2: raise ValueError("frame cardinality")
    data=bytearray(PREFIX.pack(f.weather,len(f.objects),f.displayed_weather,f.weather_counter,
        f.scene_id,f.sub_mode,f.match_state,f.current_round,f.p1_wins,f.p2_wins))
    for p in f.players:
        v=astuple(p)
        data.extend(PLAYER.pack(*v[:16],*v[16],*v[17:]))
    for o in f.objects: data.extend(OBJECT.pack(*astuple(o)))
    return packet(2,f.seq,data)

def decode(seq,data):
    if len(data)<FRAME_SIZE: raise ValueError("short frame")
    w,n,*meta=PREFIX.unpack_from(data)
    if n>CAP or len(data)!=FRAME_SIZE+OBJECT.size*n: raise ValueError("object span")
    ps=[]
    for offset in (PREFIX.size,PREFIX.size+PLAYER.size):
        v=PLAYER.unpack_from(data,offset)
        ps.append(Fighter(*v[:16],v[16:21],*v[21:]))
    return Frame(seq,w,tuple(ps),tuple(Object(*o) for o in OBJECT.iter_unpack(data[FRAME_SIZE:])),*meta)

def exact(sock,n):
    b=bytearray()
    while len(b)<n:
        part=sock.recv(n-len(b))
        if not part: raise EOFError("bridge disconnected")
        b.extend(part)
    return bytes(b)

def receive(sock):
    m,v,k,n,seq=HEADER.unpack(exact(sock,16))
    if (m,v)!=(MAGIC,VERSION) or k not in (1,2,3,4,5,EXT_KIND,CONFIRMED_KIND): raise ValueError("bad header")
    if k==EXT_KIND:
        if not EXT_MIN<=n<=EXT_MAX: raise ValueError("bad size")
    elif k==CONFIRMED_KIND:
        if not CONFIRMED_HEAD.size+FRAME_SIZE+EXT_MIN<=n<=CONFIRMED_HEAD.size+FRAME_SIZE+CAP*OBJECT.size+EXT_MAX:
            raise ValueError("bad size")
    elif (k==2 and not FRAME_SIZE<=n<=FRAME_SIZE+CAP*OBJECT.size) or (k!=2 and n!={1:4,3:3,4:1,5:6}[k]): raise ValueError("bad size")
    return k,seq,exact(sock,n)

def frame(sock):
    k,s,b=receive(sock)
    if k!=2: raise ValueError("expected frame")
    return decode(s,b)

def frame_ext(sock,history=None):
    """A frame and the extension packet that follows it (a bridge whose handshake carried EXT_FLAG). With
    EXT_CONFIRMED the confirmed snapshots that follow are read too: Ext.confirmed. `history` (ConfirmedHistory):
    also add them to it."""
    f=frame(sock)
    k,s,b=receive(sock)
    if k!=EXT_KIND or s!=f.seq: raise ValueError("expected extension packet")
    e=decode_ext(s,b)
    if e.flags&EXT_CONFIRMED and e.net.confirmed_count:
        snaps=[]
        for _ in range(e.net.confirmed_count):
            k,s2,b=receive(sock)
            if k!=CONFIRMED_KIND or s2!=f.seq: raise ValueError("expected confirmed snapshot")
            snaps.append(decode_confirmed(s2,b))
        e=replace(e,confirmed=tuple(snaps))
    if history is not None: history.push(e)
    return f,e

class ConfirmedHistory:
    """The confirmed snapshots of the current match by frame number (the last `maxlen` frames). `push` an Ext
    (frame_ext's); a frame number lower than the newest one kept starts a new match (the history is cleared).
    `confirmed`: C of the newest packet (None before one with EXT_CONFIRMED)."""
    def __init__(self,maxlen=64):
        self.maxlen=int(maxlen); self.frames={}; self.confirmed=None; self.newest=None
    def clear(self):
        self.frames.clear(); self.confirmed=None; self.newest=None
    def push(self,e):
        if e is None or e.net is None or not e.flags&EXT_CONFIRMED: return
        for c in e.confirmed:
            if self.newest is not None and c.frame<self.newest: self.clear()
            self.frames[c.frame]=c; self.newest=c.frame
        if self.newest is not None and e.net.confirmed_frame<self.newest: self.clear()
        self.confirmed=e.net.confirmed_frame
        if len(self.frames)>self.maxlen:
            for k in sorted(self.frames)[:len(self.frames)-self.maxlen]: del self.frames[k]
    def get(self,frame):
        """ConfirmedFrame of `frame`, None when it is not (or no longer) kept or not confirmed yet."""
        return self.frames.get(frame)
    def at_most(self,frame):
        """The newest kept snapshot of a frame <= `frame` (None: none)."""
        ks=[k for k in self.frames if k<=frame]
        return self.frames[max(ks)] if ks else None

def handshake(sock,ext=False):
    """-> (mode, side). ext=True: the bridge must announce extension packets (EXT_FLAG); without it a bridge that
    announces them is refused like any other unknown mode."""
    k,_,b=receive(sock)
    if k!=1: raise ValueError("expected handshake")
    mode,side,cap=HELLO.unpack(b)
    if ext:
        if not mode&EXT_FLAG:
            raise ValueError("bridge sends no extension packets (soku_bridge.dll too old, or SOKU_BRIDGE_EXT is not 1)")
        mode&=~EXT_FLAG
    if mode>4 or side>1 or cap!=CAP: raise ValueError("incompatible capabilities")
    return mode,side
