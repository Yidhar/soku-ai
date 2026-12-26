"""V15 perception only. Single clock transition for replay, live and resimulation.

Frame numbers below are offsets in an uninterrupted stream of native ticks.
Capture is the sensor boundary. Contact ownership is distinct from outcome.
The frame, extension, sealed outcomes and rewind states are NOT Actor inputs.
Only ActorView crosses that boundary. No policy, labels or value-network fields.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import marshal
from operator import attrgetter
import random
from types import MappingProxyType

from . import protocol as wire, tail4
from .weather_table import (AURORA, CLEAR, CLOUDY, MOUNTAIN_VAPOR, TYPHOON,
                            WEATHER_MAX_COUNTER, weather_features_v14_one)

CONFIRM = 9
AURORA_DELAY = 60
HISTORY = 64
MAX_LAG = 14
BLUE_SKY = 3
UNKNOWN, HIT, BLOCK = 0, 1, 2


class Clock(str, Enum):
    NOW = "self_now"
    TAU = "tau"
    RESULT = "result"


# No dict(vars(frame)), copying of opaque wire records or fallback clock.
# RESULT for self means "now except behind my oldest outgoing contact".
# TAU still respects both players' barriers. Compound fields are calculated
# after selecting their operands, e.g. no delayed act + present collision flag.
_FIGHTER = (
    "x y vx vy face action sequence pose sub hp spirit untech limit air flight hits damage "
    "graze_timer graze_frame max_spirit spirit_regen_delay time_with_broken_orb ground_dash_count"
).split()
_EXT = (
    "frame image frame_flags attack_flags hitstop n_attack n_hurt hurt_rot attack_rot hurt "
    "attack attack_rot_box time_stop correction card_count combo_rate combo_limit card_gauge "
    "speed_power attack_power defense_power skills sor_timer heal_timer grimoires fans dolls "
    "rod dragon_star drops drop_timer"
).split()
_HUD = (
    "deck_remaining hand_card_used has_spotlight confusion_timer magic_potion_timer "
    "stopwatch_timer skill_levels_raw charged_attack red_hp flight_speed flight_angle"
).split()
OBJECT_FIELDS = tuple((
    "x y vx vy frame image frame_flags attack_flags action hp hitstop direction n_attack "
    "n_hurt hurt_rot attack_rot active hurt attack attack_rot_box collision_type "
    "collision_limit graze_counter projectile_hits "
    "sequence pose"
).split())  # NEVER include id (a process address)
_WEATHER = (
    "w_vis disp_vis weather_counter is_forecasting is_weather_active progress remaining "
    "near_weather_start near_weather_end weather_counter_vel active_effects forecast_effects"
).split()
_SHARED = _FIGHTER + _EXT + _HUD + [
    "cards", "card_cost", "hand_hidden", "front_cost", "front_ready", "objects",
]
BODY_FIGHTER = tuple("x y vx vy face action sequence pose sub air flight ground_dash_count graze_frame".split())
BODY_EXT = tuple(("frame image frame_flags attack_flags hitstop n_attack n_hurt hurt_rot "
                  "attack_rot hurt attack attack_rot_box time_stop").split())
BODY_HUD = ("flight_speed", "flight_angle", "charged_attack")
BODY_FIELDS = BODY_FIGHTER + BODY_EXT + BODY_HUD
_SELF_NOW = ("t", "contact", "me.character", "btn_held_frames", "prefix", "prefix_frames",
             "me.tail4", "me.sanae_cd", "my_action_frame", "can_cancel_now", "frames_in_cancel_win",
             *("me."+k for k in BODY_FIELDS))
_RESULT = ("result_t", "revealed", "match_state", "current_round", "p1_wins", "p2_wins",
           *_WEATHER, *("me."+k for k in _SHARED if k not in BODY_FIELDS))
_DELAYED = ("tau", "age", "d_react", "opp.character", "opp.tail4", "opp.sanae_cd",
            "opp_switch_age", "estimate_xy", "uncertainty_xy", "enemy_object_xy")


def _registry():
    fields = {}
    for clock, names in (
        (Clock.NOW, _SELF_NOW),
        (Clock.RESULT, _RESULT),
        (Clock.TAU, (*_DELAYED, *("opp."+k for k in _SHARED))),
    ):
        for name in names:
            if name in fields:
                raise ValueError("duplicate field: "+name)
            fields[name] = clock
    return MappingProxyType(fields)


FIELD_CLOCKS = _registry()
OBJECT_CLOCKS = MappingProxyType({
    f"{who}.objects.{key}": FIELD_CLOCKS[who+".objects"]
    for who in ("me", "opp") for key in OBJECT_FIELDS
})


def field_clock(key: str, *, character=None) -> Clock:
    if key == "me.tail4.2" and character == 5:
        return Clock.RESULT
    if key in OBJECT_CLOCKS:
        return OBJECT_CLOCKS[key]
    return FIELD_CLOCKS[key]


class ActorView(Mapping):
    """Closed immutable field map; values are scalars, bytes and tuples only."""
    __slots__ = ("_data",)

    def __init__(self, data):
        if data.keys() != FIELD_CLOCKS.keys():
            raise KeyError(data.keys() ^ FIELD_CLOCKS.keys())
        self._data = MappingProxyType(data)

    def __getitem__(self, key):
        return self._data[key]

    def get(self, key, default=None):
        return self[key]  # unknown fields never default, including optional ones

    def __iter__(self):
        return iter(FIELD_CLOCKS)

    def __len__(self):
        return len(FIELD_CLOCKS)

    def bits(self) -> bytes:
        # v2: IEEE doubles (including signed zero), no object identity references.
        # Compare all fields in registry order, not repr(), a tolerance or just a hash.
        return marshal.dumps(tuple(self._data[name] for name in FIELD_CLOCKS), 2)


@dataclass(frozen=True, slots=True)
class SensorFrame:
    frame: wire.Frame
    ext: wire.Ext
    keys: tuple                  # actually sent, world x/y + six physical buttons
    contact: bool
    sealed: tuple                # per attacker, NOT readable until the due tick
    sources: tuple = (False, False)  # raw edge by attacker, never HIT vs BLOCK
    projectile: tuple = (False, False)


def sense(frame, ext, previous=None, *, sent=None) -> SensorFrame:
    """Reduce observable contact edges to one bit. Repeated nonzero object
    collision state is a latch, not a fresh event on every tick. All edges
    at the same instant have the same deadline, including trades.
    """
    if frame.seq != ext.seq:
        raise ValueError("frame/extension mismatch")
    if previous is not None and frame.seq != previous.frame.seq + 1:
        raise ValueError("gap or rollback: restore the preceding snapshot first")
    if sent is None:
        sent = tuple((p.kx, p.ky, p.buttons) for p in frame.players)
    out = [UNKNOWN, UNKNOWN]
    sources = [False, False]
    projectile = [False, False]
    for i in (0, 1):
        p, q = frame.players[i], frame.players[1-i]
        qe = ext.players[1-i]
        old = previous.frame.players if previous else None
        last_q = old[1-i] if old else None
        hit = 50 <= q.action <= 96 or q.action in (100, 143, 145)
        block = 150 <= q.action <= 166
        # Fighter collision_type isn't on Wire v3. Use the union of contact
        # transitions. No "hit-only" channel or strength/timing from hitstop.
        touched = False
        if last_q is not None:
            old_e = previous.ext.players[1-i]
            touched = (hit or block) and (
                not (50 <= last_q.action <= 166) or qe.hitstop > old_e.hitstop
                or (qe.frame < old_e.frame and qe.hitstop > 0)
                or q.hp < last_q.hp or (block and q.spirit < last_q.spirit))
            touched |= (p.hits > old[i].hits or p.damage > old[i].damage
                        or (50 <= q.action <= 166 and q.hp < last_q.hp))
        elif hit or block:
            touched = True
        # prev_collision_* in the engine can be stale through hitstop and
        # uninitialized before the first collision. Compare adjacent packets.
        latched = {o.id: o for o in previous.ext.objects[i] if o.collision_type} if previous else {}
        for obj in ext.objects[i]:
            before = latched.get(obj.id)
            if obj.collision_type and (not before or obj.action != before.action
                                       or obj.collision_type != before.collision_type
                                       or obj.collision_limit < before.collision_limit):
                sources[i] = projectile[i] = True
                if obj.collision_type in (HIT, BLOCK):
                    out[i] = obj.collision_type
        if touched:
            sources[i] = True
            if hit or block:
                out[i] = HIT if hit else BLOCK
    return SensorFrame(frame, ext, tuple(tuple(k) for k in sent), any(sources), tuple(out),
                       tuple(sources), tuple(projectile))


@dataclass(frozen=True, slots=True)
class _Weather:
    real: int = CLEAR
    display: int = CLEAR
    counter: int = 0
    since: int = -1

    @property
    def blind(self):
        # During unknown Aurora, don't encode which hand/price/timer rule applies.
        return self.real in (MOUNTAIN_VAPOR, AURORA)


def _weather(last, frame, tick):
    active_aurora = frame.displayed_weather == AURORA and 0 <= frame.weather < CLEAR
    if not active_aurora:
        return _Weather(frame.weather, frame.displayed_weather, frame.weather_counter)
    start = last.since if last.since >= 0 else tick
    if tick - start < AURORA_DELAY:
        return _Weather(AURORA, AURORA, 0, start)
    return _Weather(frame.weather, frame.weather, frame.weather_counter, start)


def _weather_fields(w, counters):
    active, forecast, _, remaining, progress, *rules = weather_features_v14_one(
        w.real, w.display, w.counter, aurora_mask=False)
    n = len(rules)//2
    return dict(w_vis=w.real, disp_vis=w.display, weather_counter=w.counter,
                is_forecasting=bool(forecast), is_weather_active=bool(active),
                progress=progress, remaining=remaining,
                near_weather_start=bool(forecast and 800 <= w.counter <= 999),
                near_weather_end=bool(active and w.real != AURORA and
                                      w.counter <= .2*float(WEATHER_MAX_COUNTER[w.real])),
                weather_counter_vel=counters[-1]-counters[0] if len(counters) == 9 else None,
                active_effects=tuple(rules[:n]), forecast_effects=tuple(rules[n:]))


def _timers(sample, side, object_sample):
    if sample is None:
        return None, None
    e = sample.ext.players[side]
    char = sample.frame.players[side].character
    objects = object_sample.ext.objects[side] if object_sample else ()
    values = tuple(tail4.live_v14(char, e, objects))
    cd = None
    if char == 15 and e.tail_len >= 20:
        cd = tuple(max(0, int.from_bytes(e.tail[i:i+4], "little", signed=True))
                   for i in (12, 16))
    return values, cd


# Native pairs differ in randomly placed cosmetic particles *before*
# the dummy has provided a different input. Exact pose whitelist only:
# no filtering by owner/action alone, no dropping attack or hurt boxes.
_PARTICLES = frozenset((
    (5, 899, 1, 382), (18, 810, 2, 252),
    (5, 813, 0, 382), (5, 817, 4, 662), (5, 823, 3, 218),
    (5, 856, 2, 667), (5, 857, 4, 662),
    (18, 800, 7, 211), (18, 803, 3, 188), (18, 816, 7, 307),
    (18, 817, 2, 307), (18, 820, 6, 271), (18, 821, 9, 307),
    (18, 826, 2, 186), (18, 851, 9, 211), (18, 851, 11, 211),
    (18, 855, 2, 274), (18, 862, 2, 274), (18, 862, 7, 307),
    (5, 818, 2, 382), (18, 821, 5, 287), (18, 821, 6, 274),
    (18, 859, 3, 493), (18, 856, 2, 274),
))


def _objects(sample, side):
    ch = sample.frame.players[side].character
    for obj in sample.ext.objects[side]:
        if not (obj.n_attack or obj.n_hurt) and (
            ch, obj.action, obj.sequence, obj.image & 65535
        ) in _PARTICLES:
            continue
        yield obj


_RESULT_FIGHTER = tuple(k for k in _FIGHTER if k not in BODY_FIGHTER)
_RESULT_EXT = tuple(k for k in _EXT if k not in BODY_EXT)
_RESULT_HUD = tuple(k for k in _HUD if k not in BODY_HUD)


_pull = lru_cache(maxsize=None)(lambda names: attrgetter(*names))      # one C call for a tuple of fields
_object_row = attrgetter(*OBJECT_FIELDS)


def _columns(row, sample, side, fighter, ext, extra):
    if sample is None:
        row.update(dict.fromkeys((*fighter, *ext, *extra)))
        return
    p, e = sample.frame.players[side], sample.ext.players[side]
    row.update(zip(fighter, _pull(fighter)(p)))
    row.update(zip(ext, _pull(ext)(e)))
    hud = sample.ext.v14[side] if sample.ext.v14 is not None else None
    row.update((k, getattr(hud, k) if hud is not None else None) for k in extra)


def _body(body, result, side, weather, blind):
    """Select each source *before* extracting any columns. The two clocks
    coincide on defense and outside contact; opponent always uses tau twice.
    """
    row = {}
    _columns(row, body, side, BODY_FIGHTER, BODY_EXT, BODY_HUD)
    if body is not None:
        row["image"] &= 65535
        # Off flight, this storage can be scratch (5|606 writes random
        # effects here even before contact). Keep actual world speed above.
        if row["action"] != 214 and not row["flight"]:
            row["flight_speed"] = row["flight_angle"] = None
    _columns(row, result, side, _RESULT_FIGHTER, _RESULT_EXT, _RESULT_HUD)
    if result is None:
        row.update(dict.fromkeys(("cards", "card_cost", "hand_hidden", "front_cost", "front_ready", "objects")))
        return row
    if weather.real == AURORA:
        row["skill_levels_raw"] = row["has_spotlight"] = None
    p, e = result.frame.players[side], result.ext.players[side]
    cid, price = p.cards[0], e.card_cost[0]
    cost = None if blind or cid == 65535 or price == 65535 else (
        price - int(weather.real == CLOUDY and cid >= 200 and price > 1))
    # Pinning just the contacting object is insufficient: 18|800 emits
    # different sibling objects on hit vs guard before c+9.
    row.update(hand_hidden=blind, cards=None if blind else p.cards,
               card_cost=None if blind else e.card_cost, front_cost=cost,
               front_ready=None if cost is None else e.card_count >= cost,
               objects=tuple(map(_object_row, _objects(result, side))))
    return row


def _projection(p, age):
    # Fighter and object speed.x are both facing-relative.
    n = max(0, age)
    x = p.x + p.vx*p.face*n
    y = max(0., p.y + p.vy*n - .3*n*(n+1))
    return (x, y), (12.*n, 12.*n + .3*n*n)


def _buttons(keys, held):
    return tuple(held[i]+1 if keys & (1 << i) else 0 for i in range(6))


# Only a physically sent, still unfinished prefix. No target motion ID,
# direction history tensor, pending queue or future button.
_STARTS = (2, 4, 6)
_PAIRS = ((2, 1), (2, 3), (6, 2), (4, 2), (2, 5), (6, 5), (4, 5))


def _prefix(old, age, keys, face):
    x, y, buttons = keys
    d = 5+x*face-3*y
    if buttons & 7:
        return (), 0
    if old and old[-1] == d:
        # Represent what was sent, not whether the engine will accept it.
        return old, age+1
    if len(old) == 1 and (old[0], d) in _PAIRS:
        return (old[0], d), age+1
    return ((d,), 1) if d in _STARTS else ((), 0)


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Private immutable resimulation state. Never pass this to the Actor."""
    side: int
    base: int
    delay: int
    rng: tuple | None
    t: int = -1
    tau: int = -1
    result_t: int = -1
    body_t: int = -1
    history: tuple = ()
    pending: tuple = ()
    revealed: tuple = ()
    last_hit: int = -1
    wx: _Weather = _Weather()
    opp_wx: _Weather = _Weather()
    counters: tuple = ()
    opp_switch: int = -1
    held: tuple = (0,)*6
    prefix: tuple = ()
    prefix_frames: int = 0
    touched: bool = False
    cancel_frames: int = 0
    contact: bool = False
    last_blind: int = -1
    body_exceptions: tuple = ()

    def at(self, i):
        if i == -1:
            return None
        if not self.t-len(self.history) < i <= self.t:
            raise IndexError(i)
        return self.history[i-self.t-1]


def _chase(s, t, barrier, delay, hit_at, wx):
    """Read exactly one previously published opponent state, never a candidate
    endpoint. Count *all* elapsed ticks against untech (even hitstop)."""
    target = max(s.tau, t-delay)
    if (s.tau >= 0 and hit_at >= 0 and wx.real not in (TYPHOON, AURORA)
            and s.opp_wx.real not in (TYPHOON, AURORA)):
        if s.tau < hit_at:
            # At disclosure t=c+9, every intervening index <c has age >=10.
            # No peeking at the target's untech, including on a 3-tick jump.
            return min(barrier, max(target, min(s.tau+3, hit_at)))
        op = s.at(s.tau).frame.players[1-s.side]
        if 50 <= op.action <= 96 and op.untech > t-s.tau:
            target = max(target, min(s.tau+3, t-2))
    return min(target, barrier)


def _switch(prev, cur, side):
    a, b = prev.frame.players[side].cards, cur.frame.players[side].cards
    return a[0] != b[0] and sorted(a) == sorted(b)


# Complement is the exception list. Native contact pairs, keyed on the
# attack *before* contact. 5|600/603/606 and 18|608/610 differ. 18|605/655
# hit only after recovery in this capture, so their in-move states are not
# certified. Never infer safety from a card ID, input alias or victim pose.
BODY_PROVED = MappingProxyType({
    5: frozenset((
        300,301,302,303,304,305,306,307,308,309,311,320,321,322,323,330,
        400,401,402,404,406,408,410,411,412,414,415,416,418,
        505,506,510,511,520,521,540,541,545,546,550,551,560,561,565,566,570,571,572,573,
        601,604,607,612,
    )),
    18: frozenset((
        300,301,302,303,304,305,306,307,308,309,320,321,322,330,
        400,401,402,404,405,406,408,410,411,412,414,415,416,418,
        500,501,505,506,520,521,522,523,525,526,530,531,540,541,542,543,
        545,546,550,551,552,553,560,561,562,563,565,566,567,568,
        600,601,603,604,606,607,609,612,613,650,653,659,662,
    )),
})


def body_exception(char, move, projectile):
    if not 300 <= move < 700:
        return False
    if char in BODY_PROVED:
        return move not in BODY_PROVED[char]
    return move >= 500 and not projectile


def _transition(s: Snapshot, sample: SensorFrame):
    me, foe, t = s.side, 1-s.side, s.t+1
    history = s.history[-(MAX_LAG+1):]+(sample,)

    def at(i):
        return history[i-t-1] if i >= 0 else None

    pending, released, last_hit = s.pending, (), s.last_hit
    if pending and pending[0]+CONFIRM == t:
        c, pending = pending[0], pending[1:]
        result = at(c).sealed
        released = (c, result[me], result[foe])
        last_hit = c if result[me] == HIT else -1
    # Guard and hit can change the cadence of subsequent projectiles.
    # Announce the leading edge, not the intra-burst rhythm. Every contact
    # still gets its own deadline and a barrier (including hidden repeats).
    outgoing = sample.sources[me]
    incoming = sample.sources[foe]
    own_start = next((c for c in pending if at(c).sources[me]), None)
    announce = outgoing and own_start is None
    contact = incoming or announce
    exceptions = tuple(c for c in s.body_exceptions if c+CONFIRM > t)
    if sample.contact:
        pending += (t,)
    if outgoing:
        if own_start is None:
            own_start = t
        # A hit-specific transition can change action on the contact frame.
        # Use the public pre-contact move, never a branch encoded by the hit.
        before = at(s.body_t) if s.body_t >= 0 else sample
        attacker = before.frame.players[me]
        if body_exception(attacker.character, attacker.action, sample.projectile[me]):
            exceptions += (t,)
    barrier = own_start-1 if own_start is not None else t
    body_t = exceptions[0]-1 if exceptions else t
    wx, delay, rng, last_blind = s.wx, s.delay, s.rng, s.last_blind
    for i in range(s.result_t+1, barrier+1):
        f = at(i).frame
        wx = _weather(wx, f, i)
        if wx.blind:
            last_blind = i
        if i and f.current_round != at(i-1).frame.current_round:
            last_hit = -1
            if rng is not None:
                r = random.Random(0)
                r.setstate(rng)
                delay = min(MAX_LAG, max(10, s.base+r.randint(-1, 1)))
                rng = r.getstate()
    counters = s.counters[-8:]+(wx.counter,)
    tau = _chase(s, t, pending[0]-1 if pending else t, delay, last_hit, wx)
    opp_wx, switched = s.opp_wx, s.opp_switch
    for i in range(s.tau+1, tau+1):
        f = at(i).frame
        next_wx = _weather(opp_wx, f, i)
        if opp_wx.blind or next_wx.blind or not i or f.current_round != at(i-1).frame.current_round:
            switched = -1
        elif _switch(at(i-1), at(i), foe):
            switched = i
        opp_wx = next_wx

    visible = at(body_t)
    prev = at(s.body_t)
    # Use the facing at submission, not a hidden turn on this tick.
    face = prev.frame.players[me].face if prev else (1 if not me else -1)
    keys = sample.keys[me]
    prefix, frames = _prefix(s.prefix, s.prefix_frames, keys, face)
    held = _buttons(keys[2], s.held)
    touched = s.touched
    cancel = 0
    if visible is not None:
        a, ext = visible.frame.players[me].action, visible.ext.players[me]
        same = prev is not None and prev.frame.players[me].action == a
        if not same:
            touched = False
        touched |= announce
        # Conservative generic attack-cancel signal. A hit/block distinction
        # never participates. No skill-cancel counter or other CTDE bit.
        normal = 300 <= a < 400 and touched
        shoot = 400 <= a < 500
        special = 500 <= a < 600 and wx.real == BLUE_SKY
        if (normal or shoot or special) and (ext.frame_flags & 0x20):
            cancel = 1+(s.cancel_frames if same else 0)
    return Snapshot(side=me, base=s.base, delay=delay, rng=rng, t=t, tau=tau,
                    result_t=barrier, body_t=body_t, body_exceptions=exceptions,
                    history=history, pending=pending, revealed=released,
                    last_hit=last_hit, wx=wx, opp_wx=opp_wx, counters=counters,
                    opp_switch=switched, held=held, prefix=prefix, prefix_frames=frames,
                    touched=touched, cancel_frames=cancel, contact=contact, last_blind=last_blind)


def _view(s):
    now, own, opp = s.at(s.t), s.at(s.result_t), s.at(s.tau)
    i, j = s.side, 1-s.side
    age = s.t-s.tau if opp else None
    timers, cd = _timers(now, i, own)
    if now.frame.players[i].character == 5 and s.result_t != s.t:
        # 22B/C starts the phantom bind CD only on a hit (at c+1).
        # It is a result field; don't withhold the other three timers.
        old, _ = _timers(own, i, own)
        timers = (*timers[:2], old[2] if old else None, timers[3])
    opp_timers, opp_cd = _timers(opp, j, opp)
    own_row = _body(s.at(s.body_t), own, i, s.wx, s.wx.blind)
    # Vapor can start AND end before tau reaches its first tick. Looking
    # just at the endpoints would resurrect a hand that has been shuffled.
    blind = s.wx.blind or s.opp_wx.blind or s.tau <= s.last_blind
    other_row = _body(opp, opp, j, s.wx, blind)
    if s.opp_wx.real == AURORA:
        other_row["skill_levels_raw"] = other_row["has_spotlight"] = None
    xy, err = _projection(opp.frame.players[j], age) if opp else (None, None)
    obj_xy = (tuple((o.x + age*o.vx*((o.direction > 0)-(o.direction < 0)), max(0., o.y + age*o.vy)) for o in _objects(opp, j))
              if opp else None)
    data = {"t": s.t, "contact": s.contact, "me.character": now.frame.players[i].character,
            "btn_held_frames": s.held, "prefix": s.prefix, "prefix_frames": s.prefix_frames,
            "me.tail4": timers, "me.sanae_cd": cd,
            "result_t": s.result_t, "revealed": s.revealed, "my_action_frame": own_row["frame"],
            "can_cancel_now": s.cancel_frames > 0, "frames_in_cancel_win": s.cancel_frames,
            "tau": s.tau, "d_react": s.delay, "age": age,
            "opp.character": opp.frame.players[j].character if opp else None,
            "opp.tail4": opp_timers, "opp.sanae_cd": opp_cd,
            "opp_switch_age": None if s.opp_switch < 0 or other_row["hand_hidden"] else s.t-s.opp_switch,
            "estimate_xy": xy, "uncertainty_xy": err, "enemy_object_xy": obj_xy}
    for k in ("match_state", "current_round", "p1_wins", "p2_wins"):
        data[k] = getattr(own.frame, k) if own else None
    data.update(_weather_fields(s.wx, s.counters))
    data.update(("me."+k, v) for k, v in own_row.items())
    data.update(("opp."+k, v) for k, v in other_row.items())
    return ActorView(data)


class PerceptionV15:
    """One observer. Fixed delay for deterministic fixtures, seed for match
    sampling + round jitter. start a fresh observer at each new match.
    """

    def __init__(self, side=0, d_react=12, *, seed=None):
        if side not in (0, 1) or d_react not in range(10, MAX_LAG+1):
            raise ValueError("invalid side/reaction delay")
        rng = None
        if seed is not None:
            r = random.Random(seed)
            d_react, rng = r.randint(10, MAX_LAG), r.getstate()
        self._state = Snapshot(side, d_react, d_react, rng)
        self._ring = deque(maxlen=HISTORY)

    def snapshot(self):
        return self._state

    def restore(self, state: Snapshot):
        if state.side != self._state.side:
            raise ValueError("wrong observer")
        self._state = state
        self._ring.clear()

    def rewind(self, frames):
        if not 1 <= frames <= len(self._ring):
            raise ValueError("rollback outside retained history")
        for _ in range(frames):
            self._state = self._ring.pop()

    def advance(self, sample: SensorFrame):
        """Allow streaming without building unused views. See sense() for wire input."""
        s = self._state
        if s.t >= 0 and sample.frame.seq != s.history[-1].frame.seq+1:
            raise ValueError("non-contiguous sensor frames")
        new = _transition(s, sample)
        self._ring.append(s)
        self._state = new

    def view(self):
        if self._state.t < 0:
            raise ValueError("empty stream")
        return _view(self._state)

    def step(self, frame, ext, *, sent=None):
        s = self._state
        self.advance(sense(frame, ext, s.at(s.t), sent=sent))
        return self.view()


def offline(frames, side=0, d_react=12, *, seed=None):
    """Yield views of consecutive (Frame, Ext) or (Frame, Ext, actual_pair_of_keys)."""
    observer = PerceptionV15(side, d_react, seed=seed)
    for f, e, *keys in frames:
        yield observer.step(f, e, sent=keys[0] if keys else None)

