"""V15 network inputs from the public view. One code path for replay and live.

The only inputs are an ActorView, the Executor's Plan for that view, static
tables and what earlier ActorViews left behind (FState). There is no function
here that takes a Frame, an Ext or a perception Snapshot.

Every column is declared next to the code that fills it: name, the view fields
it may depend on, normalisation, and the column that says whether it is known.
An unknown value is 0 with its known column at 0. Clocks are derived from the
perception registry, never typed by hand. Columns that only the native V14
packet can fill (recordings lack it) are marked native: the network has to
start them at zero weight, see NATIVE_ONLY.

Everything is in my facing frame: a mirrored fight gives the same numbers.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache
import hashlib
import json
import math
from typing import NamedTuple

import numpy as np

from . import card_legality_v14 as CL14
from . import live_v14 as L
from . import tables_v14 as T4
from . import tables_v15 as T
from . import v15_action as X
from .assemble_v14 import SKILL_SLOT_MOTION_OH, pb_own_priority, pt_to_quad_dist_one, slow_evt_one
from .features_v13 import flags as FL, geometry as GEO
from .game_knowledge import ACTION_DESC_NAMES, FIGHTER_AFLAG_BITS, FIGHTER_DYN_NAMES, FIGHTER_FFLAG_BITS_V14
from .game_knowledge import KB_PER_FIGHTER_V14, N_ACTIONS, NA, PROXY_ATK_COLS_V14, knowledge
from .object_triggers import FC_ACT, FC_DIM, FC_FRAME, FC_LV0, FC_TS, FC_VIS, TS_MAX, refine_proxy_triggers
from .opponent_profile_v14 import OPP_PROFILE_DIM, OPP_PROFILE_NAMES, _SideTracker, _get_class_lut, _get_hit_tag_lut
from .perception_v15 import BLOCK, FIELD_CLOCKS, HISTORY, HIT, MAX_LAG, OBJECT_FIELDS, _HUD
from .weather_table import AURORA, CLEAR, CLOUDY, EFFECTS_V14, SUN_SHOWER, TYPHOON

SCHEMA = "v15.features.1"
WIDTH = 1280.0
E_CAP, B_CAP, I_CAP = 10, 12, 6
PROFILE_EVERY = 60     # the slow opponent profile is re-read this often and on slow events
SLOW_EVERY = 4
SPRINKLE, DIAMOND_DUST = 9, 15
SPELL_CAP = 1200       # an activated spell of unknown length is forgotten after this many frames
INSTALL_AGE = 60       # an object alive this long counts as an installation whatever it is
# Portraits, auras, weather and card-flash pictures: no box, no life, no contact in 240 matches.
DECOR = frozenset((950, 951, 970, 981, 990, 996, 998, 999, 1110, 1260))
_O = {k: i for i, k in enumerate(OBJECT_FIELDS)}
(_X, _Y, _VX, _VY, _FRAME, _IMAGE, _FFLAGS, _AFLAGS, _ACTION, _HP, _HITSTOP, _DIR, _NA, _NH, _AROT,
 _ACTIVE, _ATTACK, _AROTBOX, _CTYPE, _CLIMIT, _GRAZE, _PHITS) = (_O[k] for k in (
    "x y vx vy frame image frame_flags attack_flags action hp hitstop direction n_attack n_hurt attack_rot "
    "active attack attack_rot_box collision_type collision_limit graze_counter projectile_hits").split())


# ---------------------------------------------------------------- registry
class Col(NamedTuple):
    block: str
    index: int
    name: str
    sources: tuple        # ActorView fields, or plan / state names listed in EXTRA_SOURCES
    norm: str
    known: str            # name of the column with the known bit, "" if always known

    @property
    def clocks(self):
        return tuple(sorted({EXTRA_SOURCES.get(s) or FIELD_CLOCKS[s].value for s in self.sources}))

    @property
    def native(self):
        return bool(self.sources) and all(s.partition(".")[2] in _HUD for s in self.sources)


EXTRA_SOURCES = {"plan.root": "self_now", "plan.forced": "self_now", "plan.clean_wait": "self_now"}
REGISTRY: dict[str, list] = {}


def declare(block, text, who="", tag=""):
    """One line per group: 'names | sources | norm | known'. A source starting with '.' belongs to `who`."""
    cols = REGISTRY.setdefault(block, [])
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        names, src, norm, known = (p.strip() for p in (line+" | | | ").split("|")[:4])
        sources = []
        for s in src.split():
            s = who+s if s.startswith(".") else s
            if s not in FIELD_CLOCKS and s not in EXTRA_SOURCES:
                raise KeyError(f"unregistered source {s} for {block}")
            if s not in sources:
                sources.append(s)
        for n in names.split():
            if any(c.name == tag+n for c in cols):
                raise KeyError(f"duplicate column {block}.{tag+n}")
            cols.append(Col(block, len(cols), tag+n, tuple(sources), norm, tag+known if known else ""))
    return cols


def _names(prefix, items):
    return " ".join(f"{prefix}{i}" for i in items)


GUARD_COLS = tuple(T.GUARD_CLASS_V15.columns)
CORR = _names("corr", range(8))
SCALE14 = np.array((60, 60, 60, 640, 320, 320, 30, 30, 30, 3000, 400, 10, 10, 1), np.float32)


# ------------------------------------------------------------ scalar helpers
def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _f(v):
    return v if v is not None and math.isfinite(v) else 0.0


def _lg(v):
    return math.log1p(v)/4.0 if v and v > 0 and math.isfinite(v) else 0.0


_aflags = lru_cache(maxsize=4096)(FL.attack_flag_features_one)


def _pairs(row, columns):
    """Known values then their mask; an unknown value is exactly 0."""
    return tuple(0.0 if row[c] is None else float(row[c]) for c in columns), tuple(
        float(row.known(c)) for c in columns)


# --------------------------------------------------------------- fighters
_FKEYS = tuple((
    "action sequence pose sub frame x y vx vy air flight graze_frame ground_dash_count hitstop n_attack n_hurt "
    "time_stop attack_flags hurt charged_attack flight_speed flight_angle "
    "hp spirit max_spirit spirit_regen_delay time_with_broken_orb untech limit graze_timer hits damage correction "
    "card_count card_gauge combo_rate combo_limit speed_power attack_power defense_power sor_timer heal_timer "
    "grimoires fans dolls rod dragon_star drops drop_timer "
    "red_hp confusion_timer magic_potion_timer stopwatch_timer has_spotlight deck_remaining hand_card_used "
    "tail4 sanae_cd").split())
_ME = tuple("me."+k for k in _FKEYS)
_OP = tuple("opp."+k for k in _FKEYS)


def _declare_fighter(block, w):
    ego = ".face me.face" if w == "opp" else ""
    pose = ".action .sequence .pose .sub .frame" if w == "opp" else ".action .sequence .pose .sub"
    declare(block, f"""
    body_known | .action | 1 if the body is visible |
    y | .y | /1000 | body_known
    vx | .vx {ego} | my forward, /16, clip 4 | body_known
    vy | .vy | /16, clip 4 | body_known
    airborne | .y | y > 0 | body_known
    air | .air | clip 0..3 | body_known
    flight | .flight | /300, clip 2 | body_known
    graze_frame | .graze_frame | clip 0..1 | body_known
    ground_dash | .ground_dash_count | /5, clip 2 | body_known
    seq_frame | .frame | /120, clip 2 | body_known
    action_age | .action | frames since the visible action changed, /120, clip 2 | body_known
    hitstop | .hitstop | /30, clip 2 | body_known
    n_attack | .n_attack | /5 | body_known
    n_hurt | .n_hurt | /5 | body_known
    time_stop | .time_stop | /120, clip 2 | body_known
    {_names("af_", FL.FLAG_COLS)} | .attack_flags | bit | body_known
    hurt_w hurt_h | .hurt .n_hurt | /128 | body_known
    hurt_top | .hurt .n_hurt .y | (top - y)/256 | body_known
    soft_kd | .action | 97, 98 | body_known
    hard_kd | .action .untech w_vis | 88, 89, or a soft knock-down that cannot tech | body_known
    grabbed | .action | 100..114 | body_known
    charged_known | .charged_attack | known bit |
    charged | .charged_attack | 0/1 | charged_known
    fly_known | .flight_speed | known bit |
    fly_speed | .flight_speed | /20, clip 2 | fly_known
    result_known | .hp | 1 if the result clock has started |
    hp | .hp | /10000 | result_known
    spirit | .spirit | over 1000 is a broken-orb sentinel and reads 0, /1000 | result_known
    max_spirit | .max_spirit | /1000 | result_known
    regen_delay | .spirit_regen_delay | /120, clip 2 | result_known
    broken_orb | .time_with_broken_orb | /4800, clip 1.5 | result_known
    untech_inf | .untech | >= 16384 | result_known
    untech | .untech | min(200)/200 | result_known
    limit | .limit | /100, clip 2 | result_known
    graze_timer | .graze_timer | /2, clip 2 | result_known
    hits | .hits | /50, clip 2 | result_known
    damage | .damage | /10000, clip 2 | result_known
    {CORR} | .correction | bit | result_known
    card_count | .card_count | /5 | result_known
    card_gauge | .card_gauge | /500, clip 1 | result_known
    combo_rate | .combo_rate | clip 0..2 | result_known
    combo_limit | .combo_limit | /100, clip 3 | result_known
    speed_power | .speed_power | clip 3 | result_known
    attack_power | .attack_power | clip 3 | result_known
    defense_power | .defense_power | clip 3 | result_known
    sor_timer | .sor_timer | /600, clip -1..2 | result_known
    heal_timer | .heal_timer | /600, clip -1..2 | result_known
    grimoires | .grimoires | log1p/4 | result_known
    fans | .fans | log1p/4 | result_known
    dolls | .dolls | log1p/4 | result_known
    rod | .rod | log1p/4 | result_known
    dragon_star | .dragon_star | log1p/4 | result_known
    drops | .drops | log1p/4 | result_known
    drop_timer | .drop_timer | log1p/4 | result_known
    hud_known | .red_hp | known bit |
    red_hp | .red_hp | /10000 | hud_known
    confusion | .confusion_timer | /300, clip 2 | hud_known
    potion | .magic_potion_timer | /600, clip 2 | hud_known
    stopwatch | .stopwatch_timer | /300, clip 2 | hud_known
    deck_left | .deck_remaining | /20 | hud_known
    cards_used | .hand_card_used | /20, clip 2 | hud_known
    spotlight_known | .has_spotlight | known bit |
    spotlight | .has_spotlight | 0/1 | spotlight_known
    tail_known | .tail4 | known bit |
    tail0 tail1 tail3 | .tail4 | character timers, tail4_v14 | tail_known
    tail2_known | .tail4 | known bit |
    tail2 | .tail4 | character timer, tail4_v14 | tail2_known
    god_known | .sanae_cd | Sanae only, known bit |
    god_k god_s | .sanae_cd | /510, /390 | god_known
    god_k_ready god_s_ready | .sanae_cd | countdown <= 1 | god_known
    {_names("act_", ACTION_DESC_NAMES)} | .action | game_knowledge action row | body_known
    {_names("dyn_", FIGHTER_DYN_NAMES)} | {pose} | game_knowledge pose row | body_known
    {_names("ff", FIGHTER_FFLAG_BITS_V14)} | {pose} | pose frame flag | body_known
    {_names("paf", FIGHTER_AFLAG_BITS)} | {pose} | pose attack flag | body_known
    {" ".join(PROXY_ATK_COLS_V14)} | {pose} | puppet attack telegraph | body_known
    """, who=w)


_declare_fighter("self", "me")
_declare_fighter("opp", "opp")
_NF = len(REGISTRY["self"])
_KN = knowledge()
_AMAT = tuple(tuple(r) for r in _KN.action_matrix.tolist())
_ZERO_STATIC = (0.0,)*(NA+KB_PER_FIGHTER_V14)


@lru_cache(maxsize=65536)
def _pose_row(char, act, seq, pose, sub, frame, exact):
    row = _KN.fighter_rows_v14(((True, char, act, seq, pose, sub, exact, frame, not exact),))[0]
    return _AMAT[char*N_ACTIONS+min(act, N_ACTIONS-1)]+tuple(row.tolist())


def _hurt(boxes, n, y):
    if not n:
        return 0.0, 0.0, 0.0
    l = t = math.inf
    r = b = -math.inf
    for x0, y0, x1, y1 in boxes[:n]:
        l, r = min(l, x0, x1), max(r, x0, x1)
        t, b = min(t, y0, y1), max(b, y0, y1)
    return (r-l)/128.0, (b-t)/128.0, (-t-y)/256.0


def _fighter(v, keys, char, side, age, w_vis):
    """side: +1 when this fighter's forward is mine. Same function for both fighters."""
    (act, seq, pose, sub, frame, x, y, vx, vy, air, flight, graze_frame, dash, hitstop, na, nh, stop, aflags, hurt,
     charged, fly_v, fly_a, hp, spirit, max_spirit, regen, broken, untech, limit, graze, hits, damage, corr,
     cards, gauge, rate, climit, spd, atk, dfn, sor, heal, grim, fans, dolls, rod, dragon, drops, dropt,
     red, confusion, potion, watch, spot, deck, used, tail, cd) = [v[k] for k in keys]
    if act is None:
        out = [0.0]*_N_BODY
    else:
        soft = act == 97 or act == 98
        out = [1.0, y/1000.0, _c(vx*side/16.0, -4.0, 4.0), _c(vy/16.0, -4.0, 4.0), 1.0 if y > 0 else 0.0,
               _c(float(air), 0.0, 3.0), _c(flight/300.0, -2.0, 2.0), _c(float(graze_frame), 0.0, 1.0),
               _c(dash/5.0, 0.0, 2.0), _c(frame/120.0, 0.0, 2.0), _c(age/120.0, 0.0, 2.0), _c(hitstop/30.0, 0.0, 2.0),
               na/5.0, nh/5.0, _c(stop/120.0, 0.0, 2.0), *_aflags(aflags),
               *_hurt(hurt, min(nh, 5), y), 1.0 if soft else 0.0,
               1.0 if act in (88, 89) or (soft and ((untech or 0) >= 16384 or w_vis == DIAMOND_DUST)) else 0.0,
               1.0 if 100 <= act <= 114 else 0.0]
    out += (0.0, 0.0) if charged is None else (1.0, float(bool(charged)))
    out += (0.0, 0.0) if fly_v is None else (1.0, _c(_f(fly_v)/20.0, -2.0, 2.0))
    if hp is None:
        out += [0.0]*_N_RESULT
    else:
        out += (1.0, hp/10000.0, 0.0 if spirit > 1000 or spirit < 0 else spirit/1000.0, max_spirit/1000.0,
                _c(regen/120.0, 0.0, 2.0), _c(broken/4800.0, 0.0, 1.5), 1.0 if untech >= 16384 else 0.0,
                _c(untech, 0, 200)/200.0, _c(limit/100.0, 0.0, 2.0), _c(graze/2.0, 0.0, 2.0),
                _c(hits/50.0, 0.0, 2.0), _c(damage/10000.0, 0.0, 2.0),
                *(float(corr >> i & 1) for i in range(8)), cards/5.0, _c(gauge/500.0, 0.0, 1.0),
                _c(_f(rate), 0.0, 2.0), _c(climit/100.0, 0.0, 3.0), _c(_f(spd), 0.0, 3.0), _c(_f(atk), 0.0, 3.0),
                _c(_f(dfn), 0.0, 3.0), _c(sor/600.0, -1.0, 2.0), _c(heal/600.0, -1.0, 2.0),
                _lg(grim), _lg(fans), _lg(dolls), _lg(rod), _lg(dragon), _lg(drops), _lg(dropt))
    if red is None:
        out += (0.0,)*7
    else:
        out += (1.0, _c(red/10000.0, 0.0, 1.0), _c(confusion/300.0, 0.0, 2.0), _c(_f(potion)/600.0, 0.0, 2.0),
                _c(watch/300.0, 0.0, 2.0), _c(deck/20.0, 0.0, 1.0), _c(used/20.0, 0.0, 2.0))
    out += (0.0, 0.0) if spot is None else (1.0, float(bool(spot)))
    if tail is None:
        out += (0.0,)*6
    else:
        out += (1.0, tail[0], tail[1], tail[3], 0.0 if tail[2] is None else 1.0, tail[2] or 0.0)
    out += (0.0,)*5 if cd is None else (1.0, _c(cd[0]/510.0, 0.0, 1.0), _c(cd[1]/390.0, 0.0, 1.0),
                                       float(cd[0] <= 1), float(cd[1] <= 1))
    # My own pose clock is exact; the opponent's `frame` is what the picture shows.
    out += _ZERO_STATIC if act is None else _pose_row(char, act, seq, pose, sub, frame if side else 0, True)
    return out


_N_BODY = [c.name for c in REGISTRY["self"]].index("charged_known")
_N_RESULT = [c.name for c in REGISTRY["self"]].index("hud_known")-[c.name for c in REGISTRY["self"]].index("result_known")

declare("self", """
can_cancel | can_cancel_now | 0/1
cancel_frames | frames_in_cancel_win | /30, clip 2
back_wall | me.x me.face | distance to the wall behind me /1280 | body_known
front_wall | me.x me.face | distance to the wall ahead /1280 | body_known
near_wall | me.x | /640 | body_known
contact | contact | an exchange starts this frame, outcome sealed
result_lag | t result_t | (t - result_t)/16
told_hit told_block | revealed | my attack, released this frame
took_hit took_block | revealed | their attack, released this frame
""")

# ------------------------------------------------- commands already sent
_FINISH = X.FINISH
_ROOTS = ("prefix", "finish", "move", "middle", "hold")
_BEAT1, _BEAT2 = (2, 4, 6), (1, 2, 3, 5)
declare("prefix", f"""
{_names("held", range(6))} | btn_held_frames | frames held, log1p/log1p(120), clip 1
{_names("down", range(6))} | btn_held_frames | held now
{_names("beat1_", _BEAT1)} | prefix | first direction already sent
{_names("beat2_", _BEAT2)} | prefix | second direction already sent
sent | prefix_frames | /16
left | prefix prefix_frames me.character | frames the last beat can still wait, /16
clean_wait | plan.clean_wait | /15
{_names("root_", _ROOTS)} | plan.root plan.forced | what the executor asks this frame
{_names("can_", _FINISH)} | plan.root | legal last beats
""")
_LOG120 = math.log1p(120.0)
_BY_BEATS = {s[:2]: m for m, s in X.SKILL.items()}
_LG_HELD = tuple(min(1.0, math.log1p(i)/_LOG120) for i in range(121))


def _prefix_row(v, plan, char):
    held, beats, sent = v["btn_held_frames"], v["prefix"], v["prefix_frames"]
    out = [_LG_HELD[min(n, 120)] for n in held]
    out += [1.0 if n else 0.0 for n in held]
    out += [float(bool(beats) and beats[0] == d) for d in _BEAT1]
    out += [float(len(beats) > 1 and beats[1] == d) for d in _BEAT2]
    m = _BY_BEATS.get(tuple(beats)) if len(beats) == 2 else None
    left = max(0, X.max_wait(char, m)+1-sent) if m else 0
    root = plan.root.name if plan.root is not None else plan.forced
    choices = plan.root.choices if root == "finish" else ()
    out += (_c(sent/16.0, 0.0, 2.0), left/16.0, plan.clean_wait/15.0)
    out += [1.0 if root == r else 0.0 for r in _ROOTS]
    out += [1.0 if c in choices else 0.0 for c in _FINISH]
    return out


# ------------------------------------------ the opponent's clock and front card
declare("opp", """
tau_known | tau | an opponent frame is visible
age | age | (t - tau)/16 | tau_known
est_dx | estimate_xy me.x me.face | extrapolated to now, my forward /1280 | tau_known
est_dy | estimate_xy me.y | extrapolated to now /1000 | tau_known
err_x | uncertainty_xy | /1280 | tau_known
err_y | uncertainty_xy | /1000 | tau_known
hand_hidden | opp.hand_hidden | vapor or unknown aurora | tau_known
front_known | opp.front_cost | known bit
front_cost | opp.front_cost | /5 | front_known
front_ready | opp.front_ready | 0/1 | front_known
front_counter | opp.cards opp.front_ready opp.hand_hidden | parry card in front and ready | front_known
front_swallow | opp.cards opp.front_ready opp.hand_hidden | card 13 in front and ready | front_known
front_guard | opp.cards opp.front_ready opp.hand_hidden | usable in guard and ready | front_known
front_invul | opp.cards opp.front_ready opp.hand_hidden | invincible start and ready | front_known
switch_known | opp_switch_age | known bit
switch_age | opp_switch_age | frames since the front card last changed /60, clip 4 | switch_known
switch_recent | opp_switch_age | 1 - age/30, clip 0 | switch_known
defending | opp.action | 150..166 on the visible clock | body_known
waking | opp.action | 97..99, 197..199 | body_known
stunned | opp.action | 50..114, 143, 145 | body_known
teching | opp.action | 180, 181, 197, 198 | body_known
""")
_WAKE = frozenset((97, 98, 99, 197, 198, 199))
_TECH = frozenset((180, 181, 197, 198))


@lru_cache(maxsize=4096)
def _front(char, cid):
    row = T4.card_row(char, cid)
    parry = cid >= 200 and T.COUNTER_V15[char, cid+400]["counter"] == 1.0
    return float(parry), float(cid == 13), float(T4.CARD_USABLE_IN_GUARD_V14[row]), float(T4.CARD_INVINCIBLE_V14[row])


def _opp_extra(v, face, char):
    if v["opp.x"] is None:
        return [0.0]*21
    (ex, ey), (ux, uy) = v["estimate_xy"], v["uncertainty_xy"]
    x, y = v["me.x"], v["me.y"]
    out = [1.0, v["age"]/16.0, (ex-x)*face/WIDTH, (ey-y)/1000.0, _c(ux/WIDTH, 0.0, 2.0), _c(uy/1000.0, 0.0, 2.0),
           1.0 if v["opp.hand_hidden"] else 0.0]
    cost, ready, hand = v["opp.front_cost"], v["opp.front_ready"], v["opp.cards"]
    if cost is None:
        out += (0.0,)*7
    else:
        out += (1.0, cost/5.0, 1.0 if ready else 0.0)
        out += _front(char, hand[0]) if ready else (0.0,)*4
    sw = v["opp_switch_age"]
    out += (0.0,)*3 if sw is None else (1.0, min(sw/60.0, 4.0), max(0.0, 1.0-sw/30.0))
    a = v["opp.action"]
    out += (float(150 <= a <= 166), float(a in _WAKE), float(50 <= a <= 114 or a in (143, 145)), float(a in _TECH))
    return out


# ------------------------------------------------------------- relations
declare("rel", """
known | opp.x | an opponent frame is visible
dx | opp.x me.x me.face | seen position, my forward /1280 | known
dy | opp.y me.y | seen /1000 | known
adx | opp.x me.x | /1280 | known
dist | opp.x opp.y me.x me.y | /1280 | known
est_adx | estimate_xy me.x | extrapolated /1280 | known
rvx | opp.vx opp.face me.vx me.face | closing speed, my forward /16, clip 4 | known
rvy | opp.vy me.vy | /16, clip 4 | known
i_face | opp.x me.x me.face | I look at them | known
i_face_est | estimate_xy me.x me.face | I look at where they should be now | known
they_face | opp.x me.x opp.face | they look at me | known
their_wall | opp.x me.face | room behind them on my forward side /1280 | known
their_near_wall | opp.x | /640 | known
low_orb | opp.spirit | under one orb | known
crush_near | opp.spirit opp.action | under 250 while guarding | known
my_crush_near | me.spirit me.action | under 250 while guarding
sun_danger | w_vis is_weather_active me.action opp.action opp.x me.x | wrong guard breaks under sun shower
my_combo | me.hits | /30, clip 2
their_combo | opp.hits | /30, clip 2 | known
my_rounds their_rounds my_point their_point | p1_wins p2_wins | rounds won /2 and match point
round | current_round | /2
fighting | match_state | state 2
""")
declare("rel", """
i_attack | me.n_attack | an attack box is out
they_attack | opp.n_attack | an attack box is out | known
hurt_gap hurt_gx hurt_gy | me.hurt me.n_hurt opp.attack opp.n_attack opp.attack_rot opp.attack_rot_box | my body to their box /320, clip -1..3 | known
hit_gap hit_gx hit_gy | me.attack me.n_attack me.attack_rot me.attack_rot_box opp.hurt opp.n_hurt | my box to their body /320, clip -1..3 | known
""")
_RADAR = [f"{s}_{g}_{c}" for s in ("near", "above", "front", "back") for g in ("graze", "solid")
          for c in ("edge", "eta", "high", "low", "count")]
_OBJ_SRC = ".objects .x .y"
_ENEMY_SRC = " ".join("opp.objects age time_stop me.x me.y me.vx me.vy me.face".split()).replace("time_stop", "opp.time_stop")
declare("rel", f"""
{" ".join(_RADAR)} | {_ENEMY_SRC} | live enemy boxes by sector: nearness, 1-eta/60, stand / crouch need, count/4
enemy_n enemy_cut | {_ENEMY_SRC} opp.character opp.action opp.sequence opp.pose opp.frame opp.skills opp.x opp.y w_vis me.action me.sequence me.pose me.frame me.time_stop me.skills | objects /16, objects past the cap /8
own_n own_cut | me.objects | objects /16, objects past the cap /8
own_near own_near_dx | me.objects estimate_xy me.face | nearest own box or carrier to them: nearness, my forward /1280
""")
_FAR = GEO.FAR


class _Boxes(NamedTuple):
    """The five fields the box helper reads."""
    n_hurt: int
    hurt: tuple
    n_attack: int
    attack: tuple
    attack_rot: int
    attack_rot_box: tuple


def _boxes(v, w):
    return _Boxes(*(v[w+k] for k in ("n_hurt", "hurt", "n_attack", "attack", "attack_rot", "attack_rot_box")))


def _rel(v, side, face):
    mx, my, ma, msp = v["me.x"], v["me.y"], v["me.action"], v["me.spirit"]
    ox = v["opp.x"]
    my_low = float(msp is not None and (msp < 250 or msp > 1000) and 150 <= ma <= 166)
    sun = v["is_weather_active"] and v["w_vis"] == SUN_SHOWER
    p1, p2 = v["p1_wins"], v["p2_wins"]
    won, lost = (p2, p1) if side else (p1, p2)
    won, lost = won or 0, lost or 0
    tailpart = [_c(won/2.0, 0.0, 1.0), _c(lost/2.0, 0.0, 1.0), float(won >= 1), float(lost >= 1),
                _c((v["current_round"] or 0)/2.0, 0.0, 1.0), float(v["match_state"] == 2)]
    combo = _c((v["me.hits"] or 0)/30.0, 0.0, 2.0)
    if ox is None:
        return [0.0]*15+[my_low, float(bool(sun) and 150 <= ma <= 166), combo, 0.0]+tailpart+[
            float(v["me.n_attack"] > 0)]+[0.0]*7
    oy, oa, osp, of = v["opp.y"], v["opp.action"], v["opp.spirit"], (-1.0 if v["opp.face"] < 0 else 1.0)
    dx, dy = (ox-mx)*face, oy-my
    ex = v["estimate_xy"][0]
    low = osp < 200 or osp > 1000
    out = [1.0, dx/WIDTH, dy/1000.0, abs(dx)/WIDTH, math.hypot(dx, dy)/WIDTH, abs(ex-mx)/WIDTH,
           _c((v["opp.vx"]*of*face-v["me.vx"])/16.0, -4.0, 4.0), _c((v["opp.vy"]-v["me.vy"])/16.0, -4.0, 4.0),
           float(dx > 0), float((ex-mx)*face > 0), float((mx-ox)*of > 0),
           (WIDTH-ox if face > 0 else ox)/WIDTH, min(ox, WIDTH-ox)/640.0, float(low),
           float((osp < 250 or osp > 1000) and 150 <= oa <= 166), my_low,
           float(bool(sun) and (150 <= ma <= 166 or (300 <= oa < 400 and abs(dx) < 320.0))),
           combo, _c(v["opp.hits"]/30.0, 0.0, 2.0)]+tailpart
    if v["me.n_attack"] or v["opp.n_attack"]:
        b = GEO.fighter_box_features_one(_boxes(v, "me."), _boxes(v, "opp."))
        out += b[:2]
        out += [_c(z/320.0, -1.0, 3.0) for z in b[2:]]
    else:
        out += (0.0, 0.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0)
    return out


# ------------------------------------------------- how it has to be guarded
_POSTURE = tuple(c for c in T.POSTURE_LIMIT_V15.columns if c != "hit_type")
_CONTROL = tuple(T.CONTROL_V15.columns)
_BODY_SRC = "opp.character opp.action opp.sequence opp.pose w_vis"
declare("guard", f"""
known | opp.action | an opponent frame is visible
from_pose from_seq from_action | {_BODY_SRC} | which table level answered
{_names("body_", GUARD_COLS)} | {_BODY_SRC} | what their current move demands | known
{_names("body_k_", GUARD_COLS)} | {_BODY_SRC} | known bits
{_names("shot_", GUARD_COLS)} | {_BODY_SRC} | what the object this move will spawn demands
{_names("shot_k_", GUARD_COLS)} | {_BODY_SRC} | known bits
near_known | {_ENEMY_SRC} | a live enemy object exists
near_eta near_edge | {_ENEMY_SRC} | 1 - eta/60, 1 - edge/640 | near_known
{_names("near_", GUARD_COLS)} | {_ENEMY_SRC} {_BODY_SRC} | what the nearest live object demands | near_known
{_names("near_k_", GUARD_COLS)} | {_ENEMY_SRC} {_BODY_SRC} | known bits
{_names("pos_", _POSTURE)} | opp.character opp.action | where the move works and hits
{_names("pos_k_", _POSTURE)} | opp.character opp.action | known bits
{_names("ctl_", _CONTROL)} | opp.character opp.action opp.sequence | steerable, followup, charge
{_names("ctl_k_", _CONTROL)} | opp.character opp.action opp.sequence | known bits
parry_known parry parry_open parry_strike parry_shot | opp.character opp.action opp.sequence opp.frame | parry move, its window is open now, what it catches
no_guard | w_vis | revealed typhoon
{_names("mine_", GUARD_COLS)} | me.character me.action me.sequence me.pose w_vis | what my current move demands
{_names("mine_k_", GUARD_COLS)} | me.character me.action me.sequence me.pose w_vis | known bits
""")
_NG = len(GUARD_COLS)
_ZG = (0.0,)*(2*_NG)


@lru_cache(maxsize=65536)
def _guard_body(char, act, seq, pose, wx):
    for level, row in enumerate((T.guard(char, act, seq, pose, weather=wx), T.guard(char, act, seq, weather=wx),
                                 T.guard(char, act, weather=wx))):
        if row.known_mask.any():
            a, b = _pairs(row, GUARD_COLS)
            return tuple(float(i == level) for i in range(3))+a+b
    return (0.0,)*3+_ZG


@lru_cache(maxsize=65536)
def _guard_static(char, act, seq):
    spawn = T.spawned_attacks(char, act, seq) or T.spawned_attacks(char, act)
    a, b = _pairs(spawn[0], GUARD_COLS) if spawn else ((0.0,)*_NG, (0.0,)*_NG)
    p, pk = _pairs(T.posture(char, act), _POSTURE)
    c, ck = _pairs(T.control(char, act, seq), _CONTROL)
    return a+b, p+pk+c+ck


@lru_cache(maxsize=16384)
def _parry(char, act):
    f = T.is_counter_action(char, act)
    wins = tuple((int(w["sequence"]), w["first"], w["end"], w["strike"], w["projectile"])
                 for w in T.counter_windows(char, act))
    return float(f.known), float(f.known and bool(f.value)), wins


@lru_cache(maxsize=65536)
def _guard_obj(char, obj, image, owner, seq, wx):
    a, b = _pairs(T.guard_object(char, obj, image=image, owner_action=owner, owner_sequence=seq, weather=wx), GUARD_COLS)
    return a+b


def _guard(v, near, my_char, op_char):
    wx = TYPHOON if v["w_vis"] == TYPHOON else None      # a forecast never shows up in w_vis
    a = v["opp.action"]
    if a is None:
        out = [0.0]*(1+3+4*_NG+3+2*_NG+2*len(_POSTURE)+2*len(_CONTROL)+5)
    else:
        seq = v["opp.sequence"]
        shot, rest = _guard_static(op_char, a, seq)
        out = [1.0, *_guard_body(op_char, a, seq, v["opp.pose"], wx), *shot]
        if near is None:
            out += (0.0,)*(3+2*_NG)
        else:
            eta, edge, obj, image = near
            out += (1.0, 1.0-_c(eta/60.0, 0.0, 1.0), 1.0-_c(edge/640.0, 0.0, 1.0))
            out += _guard_obj(op_char, obj, image, a, seq, wx)
        out += rest
        known, parry, wins = _parry(op_char, a)
        live = [w for w in wins if w[0] == seq and w[1] is not None and w[1] <= v["opp.frame"] < w[2]] if wins else ()
        out += (known, parry, float(bool(live)), float(any(w[3] for w in live)), float(any(w[4] for w in live)))
    out.append(float(wx is not None))
    ma = v["me.action"]
    out += _guard_body(my_char, ma, v["me.sequence"], v["me.pose"], wx)[3:]
    return out


# -------------------------------------------------------- weather, every frame
declare("weather", f"""
known | w_vis | the result clock has started
forecasting | is_forecasting | 0/1 | known
active | is_weather_active | 0/1 | known
hidden | w_vis | aurora not told yet | known
progress | progress | forecast /999 | known
remaining | remaining | by this weather's own ceiling | known
near_start | near_weather_start | 800..999 of a forecast | known
near_end | near_weather_end | last fifth | known
near_start_deep | weather_counter is_forecasting | (counter - 800)/199, clip 0..1 | known
vel_known | weather_counter_vel | eight frames of history
vel | weather_counter_vel | counter change over 8 frames /12, clip 4 | vel_known
{_names("now_", EFFECTS_V14)} | active_effects | rule of the active weather | known
{_names("next_", EFFECTS_V14)} | forecast_effects | rule of the forecast weather | known
""")


def _weather_row(v):
    if v["w_vis"] is None:
        return [0.0]*len(REGISTRY["weather"])
    vel, n = v["weather_counter_vel"], v["weather_counter"]
    fc = v["is_forecasting"]
    return [1.0, float(fc), float(v["is_weather_active"]), float(v["w_vis"] == AURORA), float(v["progress"]),
            float(v["remaining"]), float(v["near_weather_start"]), float(v["near_weather_end"]),
            _c((n-800)/199.0, 0.0, 1.0) if fc else 0.0, 0.0 if vel is None else 1.0,
            0.0 if vel is None else _c(vel/12.0, -4.0, 4.0), *v["active_effects"], *v["forecast_effects"]]


# ------------------------------------------------ slow context: skills, profile
_KIT = ("valid", "equipped", "alt0", "alt1", "alt2", "level", *T.PHYSICAL, *("k_"+c for c in T.PHYSICAL))
for _w in ("me", "opp"):
    for _k in range(5):
        declare("kit", f"""
        {" ".join(_KIT)} | {_w}.character {_w}.skills w_vis | slot {_k}: legal, seen, variant, level/4, 14 attributes and known bits
        """, tag=f"{_w}{_k}_")
declare("profile", f"""
{" ".join(OPP_PROFILE_NAMES)} | tau opp.action opp.x opp.y opp.character me.action me.x me.y me.hits opp.hits match_state current_round p1_wins p2_wins w_vis | habits over the match, re-read every {PROFILE_EVERY} frames and on slow events
""")
_ZERO_KIT = np.zeros(5*len(_KIT), np.float32)
_ZERO_KIT.flags.writeable = False


def _equipped(char, skills, sprinkle):
    """[(variant, level)] per slot; exactly one variant is present in the engine's array."""
    ns = 5 if char == 4 else 4
    out = []
    for s in range(ns):
        got = [(j, skills[j*ns+s]) for j in range(3) if skills[j*ns+s] != 0xFF]
        out.append((got[-1][0], 4 if sprinkle else min(got[-1][1], 4)) if got else None)
    return tuple(out)


@lru_cache(maxsize=4096)
def _kit(char, skills, sprinkle):
    out = np.zeros((5, len(_KIT)), np.float32)
    for s, e in enumerate(_equipped(char, skills, sprinkle)):
        out[s, 0] = T.SLOT_VALID[char][s]
        if e is None:
            continue
        out[s, 1] = out[s, 2+e[0]] = 1.0
        out[s, 5] = e[1]/4.0
        row = T.skill(char, 500+20*s+5*e[0], e[1])
        k = row.known_mask[:14]
        out[s, 6:20] = np.clip(np.where(k, row.values[:14], 0.0)/SCALE14, -4.0, 4.0)
        out[s, 20:34] = k
    out = out.reshape(-1)
    out.flags.writeable = False
    return out


# ------------------------------------------------------------------- cards
_CARD_DYN = ("valid", "masked", "cost_known", "cost", "ready", "same_up", "changes_skill", "slot_level", "at_max",
             "m236", "m623", "m214", "m22", "m421", "parry_card", "front")
_CARD_COLS = (*("sem_"+n for n in T4.CARD_SEM_V14_NAMES), *_CARD_DYN, *("d_"+c for c in T.PHYSICAL),
              *("dk_"+c for c in T.PHYSICAL), "usable")
_CS = T4.CARD_STATIC_DIM
for _w in ("me", "opp"):
    _hand = f"{_w}.cards {_w}.card_cost {_w}.hand_hidden {_w}.card_count {_w}.character {_w}.skills w_vis"
    for _k in range(5):
        declare("cards", f"""
        {" ".join(_CARD_COLS[:-1])} | {_hand} | hand slot {_k}
        usable | {_hand} {_w}.action {_w}.y {_w}.frame_flags {_w}.hitstop | could be used in this state
        """, tag=f"{_w}{_k}_")
_NC = len(_CARD_COLS)
_SEM = np.asarray(T4.card_sem_for_variant("v14.1"), np.float32)


@lru_cache(maxsize=8192)
def _hand(char, cards, costs, skills, wx):
    """Everything about a hand that does not depend on the body's state this frame."""
    rows = np.zeros((5, _NC), np.float32)
    ids, ready = [0]*5, [False]*5
    held = sum(c < T4.NO_CARD for c in cards)
    sprinkle = wx == SPRINKLE
    kit = _equipped(char, skills, False)
    ns = len(kit)
    for k, cid in enumerate(cards):
        if cid >= T4.NO_CARD:
            continue
        ci = ids[k] = T4.card_row(char, cid)
        r = rows[k]
        r[:_CS] = _SEM[ci]
        cost = 0 if cid == 12 else costs[k]
        known = cost < T4.NO_CARD
        if known:
            cost -= wx == CLOUDY and cid >= 200 and cost > 1
            ready[k] = cost <= held
        slot, var = int(T4.CARD_SLOT_V14[ci]), int(T4.CARD_VARIANT_V14[ci])
        up = change = level = top = 0.0
        d = r[_CS+16:_CS+44]
        if T4.CARD_KIND_V14[ci] == 1 and 0 <= slot < ns and var >= 0:
            r[_CS+9:_CS+14] = SKILL_SLOT_MOTION_OH[char, slot]
            if kit[slot] is not None:
                old, lv = kit[slot]
                level = (4 if sprinkle else lv)/4.0
                a0, a1 = 500+20*slot+5*old, 500+20*slot+5*var
                w = SPRINKLE if sprinkle else None
                if old == var:
                    up, top = float(lv < 4), float(lv >= 4)
                    row = T.upgrade_delta(char, a0, lv, weather=w)
                else:
                    change = 1.0
                    row = T.replacement_delta(char, a0, lv, a1, 1, weather=w)
                m = row.known_mask[:14]
                d[:14] = np.clip(np.where(m, row.values[:14], 0.0)/SCALE14*3.0, -4.0, 4.0)
                d[14:] = m
        r[_CS:_CS+9] = (1.0, 0.0, known, cost/5.0 if known else 0.0, ready[k], up, change, level, top)
        r[_CS+14] = cid >= 200 and T.COUNTER_V15[char, cid+400]["counter"] == 1.0
        r[_CS+15] = k == 0
    rows.flags.writeable = False
    return rows, tuple(ids), tuple(ready), tuple(c < T4.NO_CARD for c in cards)


@lru_cache(maxsize=16)
def _hidden_hand(n):
    rows = np.zeros((5, _NC), np.float32)
    rows[:n, _CS] = rows[:n, _CS+1] = 1.0
    if n:
        rows[0, _CS+15] = 1.0
    rows.flags.writeable = False
    return rows


def _cards(v, w, char, wx, out, base):
    hand = v[w+"cards"]
    if hand is None:
        n = v[w+"card_count"]
        if n is None:
            out[base:base+5] = 0.0
        else:
            out[base:base+5] = _hidden_hand(_c(n, 0, 5))
        return (0,)*5
    rows, ids, ready, valid = _hand(char, hand, v[w+"card_cost"], v[w+"skills"], wx if wx in (SPRINKLE, CLOUDY) else None)
    out[base:base+5] = rows
    act = v[w+"action"]
    if act is not None and any(ready):
        use = CL14.card_legality_hand_one(act, v[w+"y"], v[w+"frame_flags"], v[w+"hitstop"], True, hand, ids, ready, False)
        for k in range(5):
            if use[k]:
                out[base+k, _NC-1] = 1.0
    return ids


# ------------------------------------------------------------- one object
_TOKEN = f"""
active | .objects | in play
{_names("g_", ("boxed", "dx", "dy", "w", "h", "edge", "vx", "vy", "closing", "eta"))} | GEO | attack box relative to me
{_names("p_", ("dx", "dy", "dist", "closing", "eta"))} | GEO | origin relative to me
{_names("to_", ("dx", "dy", "dist", "near"))} | GEO estimate_xy | origin relative to where they should be now
rot | .objects | a rotated box
axis_x axis_y | .objects me.face | direction of the longest rotated edge
n_attack n_hurt | .objects | /5
hp | .objects | log1p/4
hitstop | .objects | /30, clip 2
graze_n shot_n | .objects | /8, clip 2
live | .objects | can still touch
touching | GEO | the box covers me
seq_age | .objects | frame counter of its current motion /360, clip 2
age | .objects CLK | frames since it was first seen /600, clip 2
{_names("contacts_", ("known", "left", "none", "hit", "block", "clash", "graze", "other"))} | .objects | what it has touched
{_names("af_", FL.FLAG_COLS)} | .objects | attack flag bit
{_names("kn_", ("known", "until", "ahead", "waiting"))} | .objects .character | pose table: frames to its next box
{_names("ac_", ("p_hit", "dormant", "eta"))} | .objects .character | how often this object ever arms
{_names("tr_", ("armed", "eta", "none", "live", "auto", "owner", "anim", "prox"))} | .objects TRG | trap and puppet rules
melee | .objects .character | drawn as part of a body attack
{_names("gd_", GUARD_COLS)} | .objects OWN w_vis | what it demands
{_names("gk_", GUARD_COLS)} | .objects OWN w_vis | known bits
"""


def _declare_objects(block, w, cap):
    """Which object sits in a row depends on the ranking, so every column also lists what ranks them."""
    foe = "opp." if w == "me" else "me."
    clk = "result_t" if w == "me" else "opp.time_stop tau age"
    geo = f".objects {clk} me.x me.y me.vx me.vy me.face"
    trg = (f".character .action .sequence .pose .frame .time_stop .skills .x .y w_vis tau {foe}action "
           f"{foe}sequence {foe}pose {foe}frame {foe}time_stop {foe}skills {foe}x {foe}y {foe}character")
    rank = ".character me.x estimate_xy" if w == "me" else f"{geo} {trg}"
    for i in range(cap):
        text = "\n".join(
            "|".join([p[0], f" {p[1]} {rank} ", *p[2:]]) for p in (x.split("|") for x in _TOKEN.strip().splitlines()))
        text = text.replace("GEO", geo).replace("CLK", clk).replace("OWN", ".character .action .sequence").replace("TRG", trg)
        declare(block, text, who=w, tag=f"{i}_")
    return len(REGISTRY[block])//cap


_ND = _declare_objects("obj_e", "opp", E_CAP)
_declare_objects("obj_b", "me", B_CAP)
_TRIG_NONE = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
_ACTMAP, _P_GLOBAL, (_GMAP, _GCODE, _MELEE, _), (_RULES, _RULE_KEYS) = L._ensure_obj_tables(_KN)
_MELEE = _MELEE or frozenset()
_OBJ_ROW = T4._obj_act_dict().get
_PROXY = frozenset(((3 << 16) | 849, (4 << 16) | 848, (19 << 16) | 989))
_BODY_DY, _ETA_NONE = L._BODY_DY, L._ETA_NONE
_SECT_NEAR, _SECT_ABOVE, _SECT_DX, _EDGE_FAR = L._SPEC_NEAR, L._SPEC_ABOVE, L._SPEC_ABOVE_DX, L._EDGE_EMPTY
_CT_INDEX = L._CT_INDEX


def _obj_id(char, act):
    if act == 1016:
        return T4.OBJ_ACT_FROZEN_FROG
    if act == 1020:
        return T4.OBJ_ACT_CATFISH
    return _OBJ_ROW((char << 16) | (act & 0xFFFF), 0)


class _Geo(NamedTuple):
    """First pass over an object: enough to sort, count and warn."""
    x: float
    y: float
    vx: float
    boxed: bool
    rot: bool
    box: tuple
    ax: tuple
    dx: float
    dy: float
    edge: float
    closing: float
    eta: float
    live: bool


def _geometry(o, lag, me, enemy):
    mx, my, mvx, mvy, face = me
    n = min(o[_NA], 5, len(o[_ATTACK]))
    d = o[_DIR]
    sgn = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
    ovx, ovy = o[_VX]*sgn, o[_VY]     # object speed is facing-relative like a fighter's
    # A frozen object stays where it was seen; otherwise dead-reckon to now.
    sx, sy = (ovx*lag, ovy*lag) if lag and not o[_HITSTOP] else (0.0, 0.0)
    x, y = o[_X]+sx, o[_Y]+sy
    if y < 0.0 <= o[_Y]:
        sy, y = -o[_Y], 0.0
    vx = ovx*face
    body = my+_BODY_DY
    if n <= 0:
        return _Geo(x, y, vx, False, False, (0, 0, 0, 0), (0.0, 0.0), 0.0, 0.0, math.hypot(x-mx, y-body), 0.0,
                    _ETA_NONE, False)
    arot, rb, boxes = o[_AROT], o[_AROTBOX], o[_ATTACK]
    l = t = math.inf
    r = b = -math.inf
    near, longest, ax, k = math.inf, 0, (0, 0), 0
    any_rot = bool(arot) and bool(rb)
    for i in range(n):
        l0, t0, r0, b0 = boxes[i]
        if arot >> i & 1 and k < len(rb):
            p1x, p1y, p2x, p2y = rb[k]
            k += 1
            for qx, qy in ((p1x, p1y), (p2x, p2y)):
                if qx*qx+qy*qy > longest:
                    longest, ax = qx*qx+qy*qy, (qx, qy)
            xs, ys = (l0, l0+p1x, l0+p1x+p2x, l0+p2x), (t0, t0+p1y, t0+p1y+p2y, t0+p2y)
            xl, xr, yt, yb = min(xs), max(xs), min(ys), max(ys)
            near = min(near, pt_to_quad_dist_one(mx-sx, -body+sy, float(l0), float(t0), float(p1x), float(p1y),
                                                 float(p2x), float(p2y)))
        else:
            xl, xr = (l0, r0) if l0 <= r0 else (r0, l0)
            yt, yb = (t0, b0) if t0 <= b0 else (b0, t0)
            if any_rot:
                near = min(near, math.hypot(max(xl+sx-mx, mx-xr-sx, 0.0), max(yt-sy+body, -body-yb+sy, 0.0)))
        l, r, t, b = min(l, xl), max(r, xr), min(t, yt), max(b, yb)
    l, r, t, b = l+sx, r+sx, t-sy, b-sy       # box y grows downwards
    cx, cy = .5*(l+r), -.5*(t+b)
    dx, dy = (cx-mx)*face, cy-my
    edge = near if k else math.hypot(max(l-mx, mx-r, 0.0), max(-b-body, body+t, 0.0))
    ddy = cy-body
    closing = -(dx*(vx-mvx)+ddy*(ovy-mvy))/max(1.0, math.hypot(dx, ddy)) if sgn else 0.0
    af, ct = o[_AFLAGS], o[_CTYPE]
    live = bool(enemy and o[_ACTIVE] and af and (
        o[_CLIMIT] > 0 or ct == 0 or (af & 0x20000 and (ct in (1, 2, 7) or (ct == 6 and not af & 0x10000)))))
    if edge <= 0.0:
        eta = 0.0
    elif live and edge < 240.0 and closing <= 1.0:
        eta = edge/12.0
    else:
        eta = edge/closing if closing > 0.0 else _ETA_NONE
    return _Geo(x, y, vx, True, k > 0, (l, t, r, b), ax if longest else (0.0, 0.0), dx, dy, edge, closing, eta, live)


def _radar(geos, objs):
    cell = [_EDGE_FAR, _ETA_NONE, 0.0, 0.0, 0.0]*8
    near = None
    for g, o in zip(geos, objs):
        if not g.live:
            continue
        af = o[_AFLAGS]
        s = 0 if g.edge < _SECT_NEAR else 1 if g.dy > _SECT_ABOVE and abs(g.dx) < _SECT_DX else 2 if g.dx >= 0 else 3
        i = 5*(2*s+(0 if af >> 22 & 1 else 1))
        cell[i] = min(cell[i], g.edge)
        cell[i+1] = min(cell[i+1], g.eta)
        cell[i+2] = max(cell[i+2], 2.0 if af >> 4 & 1 else float(af >> 1 & 1 and not af >> 2 & 1))
        cell[i+3] = max(cell[i+3], 1.5 if af >> 19 & 1 else float(af >> 2 & 1 and not af >> 1 & 1))
        cell[i+4] += 1.0
        if near is None or (g.eta, g.edge) < near[:2]:
            near = (g.eta, g.edge, o[_ACTION], o[_IMAGE] & 0xFFFF)
    for i in range(0, 40, 5):
        cell[i] = 1.0-_c(cell[i]/_EDGE_FAR, 0.0, 1.0)
        cell[i+1] = 1.0-_c(cell[i+1]/60.0, 0.0, 1.0)
        cell[i+4] = min(1.0, cell[i+4]/4.0)
    return cell, near


_pose_slow = lru_cache(maxsize=65536)(_KN.object)


def _pose_of(char, o):
    info = _GMAP.get((char << 40) | (o[_ACTION] << 20) | (o[_IMAGE] & 0xFFFF))
    if info is None:
        return 0.0, 0.0, 0.0, 0.0
    start, first, loop = info
    if loop > 0:
        f = o[_FRAME]
        code = _GCODE[start+(f if f < first else first+(f-first) % loop)]
        if code >= 0:
            return 1.0, (code >> 2)/60.0, float(code >> 1 & 1), float(code & 1)
        if code == -1:
            return 0.0, 0.0, 0.0, 0.0
    return _pose_slow(char, o[_ACTION], o[_IMAGE] & 0xFFFF, o[_FRAME], o[_FFLAGS], o[_AFLAGS])


def _activation(char, o):
    r = _ACTMAP.get((char << 16) | o[_ACTION])
    if r is None:
        return _P_GLOBAL, 0.0, 0.0
    p, p50, p90, countdown = r
    if o[_NA] == 0 and p >= 0.5 and o[_FRAME] < p90:
        return p, 1.0, _c((p50-o[_FRAME])/60.0, 0.0, 2.0) if countdown else 0.0
    return p, 0.0, 0.0


def _triggers(v, sides, w_vis):
    """Trap / puppet rules for the few object kinds that have them, both seats in one table call.

    sides: (character, objects, geometry) of me, then of them. Returns per seat {index: 8 columns} and
    the set of indices whose timing the puppet table owns.
    """
    pick = [(s, i, ch, o, g) for s, (ch, objs, geos) in enumerate(sides) for i, (o, g) in enumerate(zip(objs, geos))
            if ((ch << 16) | o[_ACTION]) in _RULE_KEYS or (s and ((ch << 16) | o[_ACTION]) in _PROXY)]
    if not pick:
        return ({}, {}), (frozenset(), frozenset())
    F, xy = np.zeros((2, FC_DIM), np.int64), np.zeros((2, 2))
    for s, w in enumerate(("me.", "opp.")):
        if v[w+"action"] is None:
            continue
        F[s, FC_VIS] = 1
        F[s, FC_ACT:FC_ACT+3] = v[w+"action"], v[w+"sequence"], v[w+"pose"]
        F[s, FC_FRAME] = v[w+"frame"]
        F[s, FC_TS] = _c(v[w+"time_stop"], 0, TS_MAX)
        xy[s] = v[w+"x"], v[w+"y"]
        if v[w+"skills"] is not None:
            lv = [e[1] if e else 0 for e in _equipped(sides[s][0], v[w+"skills"], w_vis == SPRINKLE)]
            F[s, FC_LV0:FC_LV0+len(lv)] = lv
    raw = np.array([(1, ch, o[_ACTION], o[_IMAGE] & 0xFFFF, o[_FRAME], o[_NA], o[_NH], o[_FFLAGS], o[_AFLAGS],
                     0, 0, 0, 0, int(g.rot), o[_DIR], o[_CTYPE], o[_CLIMIT]) for _, _, ch, o, g in pick], np.int64)
    io = np.array([p[0] for p in pick], np.int64)
    pos = np.array([(p[3][_X], p[3][_Y]) for p in pick])
    t3 = _RULES.evaluate_ctx(raw, (F, xy, io, 1-io, pos))
    kind = np.clip(np.rint(t3[:, 2]*5.0).astype(np.int64), 0, 5)
    full = np.zeros((len(pick), 8))
    full[:, :2] = t3[:, :2]
    full[np.arange(len(pick)), 2+kind] = 1.0
    managed = np.zeros(len(pick), bool)
    if any(p[0] and ((p[2] << 16) | p[3][_ACTION]) in _PROXY for p in pick):
        gl = np.array([(0, 0, 0, 0, int(g.rot), o[_DIR], int(bool(o[_ACTIVE])), o[_NA], o[_CTYPE], o[_CLIMIT])
                       for _, _, _, o, g in pick], np.int64)
        managed = np.asarray(refine_proxy_triggers(full, gl, io == 0, raw[:, 1], raw[:, 2], raw[:, 3], raw[:, 4],
                                                   raw[:, 7], raw[:, 8], F[io], xp=np))
    rows, held = ({}, {}), (set(), set())
    for (s, i, *_), row, m in zip(pick, full.tolist(), managed.tolist()):
        rows[s][i] = tuple(row)
        if m:
            held[s].add(i)
    return rows, held


def _token(o, g, me, foe, char, owner, age, trig, wx):
    mx, my, mvx, mvy, face = me
    dx, dy = (g.x-mx)*face, g.y-my
    bdy = dy-_BODY_DY
    dist = math.hypot(dx, bdy)
    clos = -(dx*(g.vx-mvx)+bdy*(o[_VY]-mvy))/dist if dist > 0.0 and o[_DIR] else 0.0
    if g.boxed:
        l, t, r, b = g.box
        geo = (1.0, _c(g.dx/WIDTH, -3.0, 3.0), _c(g.dy/1000.0, -3.0, 3.0), min(abs(r-l)/128.0, 8.0),
               min(abs(b-t)/128.0, 8.0), min(g.edge/WIDTH, 3.0), _c(g.vx/32.0, -3.0, 3.0), _c(o[_VY]/32.0, -3.0, 3.0),
               _c(g.closing/32.0, -3.0, 3.0), 1.0-_c(g.eta/60.0, 0.0, 1.0))
    else:
        geo = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, _c(g.vx/32.0, -3.0, 3.0), _c(o[_VY]/32.0, -3.0, 3.0), 0.0, 0.0)
    if foe is None:
        rel = (0.0, 0.0, 0.0, 0.0)
    else:
        fx, fy = g.x-foe[0], g.y-foe[1]-_BODY_DY
        fd = math.hypot(fx, fy)
        rel = (_c(fx*face/WIDTH, -2.0, 2.0), _c(fy/1000.0, -2.0, 2.0), min(fd/WIDTH, 2.0), max(0.0, 1.0-fd/250.0))
    ax, ay = g.ax[0]*face, -g.ax[1]
    if ax or ay:
        n = math.hypot(ax, ay)
        n = -n if ax < 0 or (ax == 0 and ay < 0) else n
        ax, ay = ax/n, ay/n
    ct = [0.0]*6
    ct[_CT_INDEX.get(o[_CTYPE], 5)] = 1.0
    act, image = o[_ACTION], o[_IMAGE] & 0xFFFF
    return (float(bool(o[_ACTIVE])), *geo, _c(dx/WIDTH, -3.0, 3.0), _c(dy/1000.0, -3.0, 3.0), min(dist/WIDTH, 3.0),
            _c(clos/32.0, -3.0, 3.0), 1.0-_c(dist/clos/60.0, 0.0, 1.0) if clos > 0.0 else 0.0, *rel,
            float(g.rot), ax, ay, min(o[_NA], 5)/5.0, min(o[_NH], 5)/5.0, _lg(o[_HP]), _c(o[_HITSTOP]/30.0, 0.0, 2.0),
            _c(o[_GRAZE]/8.0, 0.0, 2.0), _c(o[_PHITS]/8.0, 0.0, 2.0), float(g.live), float(g.boxed and g.edge <= 0.0),
            _c(o[_FRAME]/360.0, 0.0, 2.0), min(age/600.0, 2.0), 1.0, _c(o[_CLIMIT], 0, 8)/8.0, *ct,
            *_aflags(o[_AFLAGS]), *_pose_of(char, o), *_activation(char, o), *trig,
            float((char, act) in _MELEE), *_guard_obj(char, act, image, owner[0], owner[1], wx))


# ------------------------------------- installations, followed one by one
class Inst(NamedTuple):
    """One object followed across visible frames. No engine id is available or used."""
    action: int
    x: float
    y: float
    vx: float
    vy: float
    born: int             # tick of its own clock when first seen
    owner: int            # owner's action when it appeared
    onset: int            # tick when that action began
    frame: int            # the engine's counter inside its current sequence


def _in_order(pair):
    """Keep the longest run of pairs that respects the list order; undo the others."""
    ks = [k for k, j in enumerate(pair) if j >= 0]
    if all(pair[a] < pair[b] for a, b in zip(ks, ks[1:])):
        return
    size, back = {}, {}
    for i, k in enumerate(ks):
        size[k], back[k] = 1, None
        for h in ks[:i]:
            if pair[h] < pair[k] and size[h] >= size[k]:
                size[k], back[k] = size[h]+1, h
    k, keep = max(ks, key=size.get), set()
    while k is not None:
        keep.add(k)
        k = back[k]
    for k in ks:
        if k not in keep:
            pair[k] = -1


def follow(old, objs, tick, dt, owner, onset):
    """Which old object is which new one. The engine keeps its list in order and appends at the end.

    In this order: its own frame counter went on by dt, or, when most of the list is frozen by hitstop or time
    stop, nothing about it changed; the counter lags or restarted with a new sequence. The last is told from a new object by the list: whatever
    stands before a survivor is a survivor too, and behind the last survivor only a near object counts.
    """
    if dt == 0 and len(old) == len(objs):
        return old
    n, m = len(old), len(objs)
    pair, used = [-1]*m, set()
    if n and m:
        stay = {(q.action, q.frame, q.x, q.y) for q in old}
        went = {(q.action, q.frame+dt) for q in old}
        froze = sum((o[_ACTION], o[_FRAME], o[_X], o[_Y]) in stay for o in objs)
        froze = froze and froze > sum((o[_ACTION], o[_FRAME]) in went for o in objs)

        def unchanged():
            at = {}
            for j, q in enumerate(old):
                if j not in used:
                    at.setdefault((q.action, q.frame, q.x, q.y), []).append(j)
            for k, o in enumerate(objs):
                c = pair[k] < 0 and at.get((o[_ACTION], o[_FRAME], o[_X], o[_Y]))
                if c:
                    pair[k] = c.pop(0)
                    used.add(pair[k])

        def went_on():
            at, left = {}, {}
            for j, q in enumerate(old):
                if j not in used:
                    at.setdefault((q.action, q.frame+dt), []).append(j)
            for k, o in enumerate(objs):
                if pair[k] < 0:
                    key = o[_ACTION], o[_FRAME]
                    left[key] = left.get(key, 0)+1
            for k, o in enumerate(objs):
                if pair[k] >= 0:
                    continue
                x, y, key = o[_X], o[_Y], (o[_ACTION], o[_FRAME])
                cand = at.get(key)
                if cand:                            # all equally old: keep the order and leave out the farthest
                    spare = max(0, len(cand)-left[key])
                    hit = cand[0]
                    if spare:
                        hit = min(cand[:spare+1],
                                  key=lambda j: abs(x-old[j].x-old[j].vx*dt)+abs(y-old[j].y-old[j].vy*dt))
                    at[key] = cand[cand.index(hit)+1:]
                    pair[k] = hit
                    used.add(hit)
                left[key] -= 1

        if froze:
            unchanged()
        went_on()
        if -1 in pair:
            _in_order(pair)
            used = {j for j in pair if j >= 0}
            unchanged()
            _in_order(pair)
            used = {j for j in pair if j >= 0}
            slack, lo = 48.0+8.0*dt, 0
            for k, o in enumerate(objs):
                if pair[k] >= 0:
                    lo = pair[k]+1
                    continue
                if len(used) == n:
                    break
                a, x, y = o[_ACTION], o[_X], o[_Y]
                hi = next((j for j in pair[k+1:] if j >= 0), None)      # None: nobody behind it survived
                best = 1e9
                for j in range(lo, n if hi is None else hi):
                    q = old[j]
                    if q.action != a:
                        continue
                    off = min(max(abs(x-q.x), abs(y-q.y)), max(abs(x-q.x-q.vx*dt), abs(y-q.y-q.vy*dt)))
                    if tick-q.born >= INSTALL_AGE:       # what has lived long is likelier to live on than a trail
                        off *= 0.25
                    if hi is None and off > slack:
                        continue
                    if off < best:
                        best, pair[k] = off, j
                if pair[k] >= 0:
                    used.add(pair[k])
                    lo = pair[k]+1
    out = []
    for o, j in zip(objs, pair):
        d = o[_DIR]
        vx = o[_VX]*(1.0 if d > 0 else -1.0 if d < 0 else 0.0)
        if j >= 0:
            born, who, since = old[j].born, old[j].owner, old[j].onset
        else:
            born, who, since = tick-min(o[_FRAME], max(0, dt-1)), owner, onset
        out.append(Inst(o[_ACTION], o[_X], o[_Y], vx, o[_VY], born, who, since, o[_FRAME]))
    return tuple(out)


@lru_cache(maxsize=4096)
def _effect(char, owner, obj):
    key = (char, owner, obj)
    if key not in T.EFFECTS_V15:
        return None, None, (), False
    r = T.EFFECTS_V15[key]
    waves = tuple(sorted(w["offset"] for w in T.trigger_waves(char, owner, obj) if w["offset"] is not None))
    return r["lifetime"], r["observed_span"], waves, (r["lifetime"] or r["observed_span"] or 0) >= 90


@lru_cache(maxsize=4096)
def _spell_life(char, act):
    return _effect(char, act, -1)[0]


_INST = """
present | .objects CLK | an installation
source_known | .objects .character .action | the effect table knows where it came from | present
age | .objects CLK | frames since it appeared /600, clip 4 | present
since_cast | .objects CLK .action | frames since that move began /600, clip 4 | present
left_known | .objects CLK .character .action | lifetime is in the table | present
left | .objects CLK .character .action | frames left /600, clip 0..4 | left_known
next_known | .objects CLK .character .action | a later trigger is in the table | present
next | .objects CLK .character .action | frames to the next trigger /120, clip 4 | next_known
dx dy | .objects me.x me.y me.face | relative to me /1280, /1000 | present
tdx | .objects estimate_xy me.face | relative to them /1280 | present
armed | .objects | has an attack box | present
hp | .objects | log1p/4 | present
"""
for _w in ("me", "opp"):
    for _k in range(I_CAP):
        declare("install", _INST.replace("CLK", "result_t" if _w == "me" else "tau"), who=_w, tag=f"{_w}{_k}_")
    declare("install", """
    more | .objects .character .action CLK | installations past the cap /4
    spell_known | .action CLK match_state current_round p1_wins p2_wins | a spell was cast and may still run
    spell_age | .action CLK match_state current_round p1_wins p2_wins | /600, clip 2 | spell_known
    spell_left_known | .action .character CLK match_state current_round p1_wins p2_wins | its length is in the table | spell_known
    spell_left | .action .character CLK match_state current_round p1_wins p2_wins | /600 | spell_left_known
    """.replace("CLK", "result_t t" if _w == "me" else "tau"), who=_w, tag=f"{_w}_")
_NI = len(REGISTRY["install"])//2


def _installs(insts, objs, char, tick, me, foe, ids):
    out, n = [], 0
    mx, my, face = me[0], me[1], me[4]
    for q, o in zip(insts, objs):
        life, _, waves, long = _effect(char, q.owner, q.action)
        age = tick-q.born
        if not o[_ACTIVE] or not (long or age >= INSTALL_AGE):
            continue
        n += 1
        if n > I_CAP:
            continue
        ids.append(_obj_id(char, q.action))
        cast = tick-q.onset
        nxt = next((w-cast for w in waves if w >= cast), None)
        out += (1.0, float((char, q.owner, q.action) in T.EFFECTS_V15), min(age/600.0, 4.0), min(cast/600.0, 4.0),
                float(life is not None), 0.0 if life is None else _c((life-age)/600.0, 0.0, 4.0),
                float(nxt is not None), 0.0 if nxt is None else min(nxt/120.0, 4.0),
                _c((q.x-mx)*face/WIDTH, -3.0, 3.0), _c((q.y-my)/1000.0, -3.0, 3.0),
                0.0 if foe is None else _c((q.x-foe[0])*face/WIDTH, -3.0, 3.0), float(o[_NA] > 0), _lg(o[_HP]))
    k = min(n, I_CAP)
    ids += [0]*(I_CAP-k)
    out += [0.0]*(_N_INST*(I_CAP-k))
    out.append(min(max(0, n-I_CAP)/4.0, 10.0))
    return out


_N_INST = sum(len(x.split("|")[0].split()) for x in _INST.strip().splitlines())


# ------------------------------------------------------- state across frames
class FState(NamedTuple):
    """All that earlier views leave behind. Immutable; the profile is a cloned tuple."""
    t: int = -1
    tau: int = -1
    result_t: int = -1
    body: tuple = ()               # my (action, sequence, x, y, onset) for the last MAX_LAG+2 ticks
    fights: tuple = ()             # (match_state, round key) on the result clock, same length
    me_hits: int = 0
    op_act: int = -1
    op_hits: int = 0
    op_onset: int = 0
    op_seen: bool = False
    mine: tuple = ()
    theirs: tuple = ()
    my_spell: tuple = (0, 0)       # (card id, tick)
    op_spell: tuple = (0, 0)
    tracker: tuple | None = None
    held: tuple = (0.0,)*OPP_PROFILE_DIM
    held_at: int = -PROFILE_EVERY
    slow_at: int = -SLOW_EVERY
    kit_key: tuple = ()


INT_BLOCKS = {
    "chars": ("me.character", "opp.character"),
    "acts": ("me.character me.action", "opp.character opp.action"),
    "weather_id": ("w_vis is_weather_active", "disp_vis"),
    "spell_id": ("me.action me.character t match_state current_round p1_wins p2_wins",
                 "opp.action opp.character tau match_state current_round p1_wins p2_wins"),
    "card_id": ("me.cards me.character me.hand_hidden",)*5+("opp.cards opp.character opp.hand_hidden",)*5,
    "obj_e_id": ("",)*E_CAP, "obj_b_id": ("",)*B_CAP, "install_id": ("",)*(2*I_CAP),
}
N_IDS = {"chars": 21, "acts": T4.N_ACT, "weather_id": 23, "spell_id": T4.N_CARD, "card_id": T4.N_CARD,
         "obj_e_id": T4.N_OBJ_ACT, "obj_b_id": T4.N_OBJ_ACT, "install_id": T4.N_OBJ_ACT}
FLAGS = ("slow_event", "slow_step", "kit_changed", "round_start")
SLOW_INPUTS = ("chars", "kit", "weather_id", "spell_id", "profile")    # all that the cached FiLM may read
SHAPES = {"self": (len(REGISTRY["self"]),), "prefix": (len(REGISTRY["prefix"]),), "opp": (len(REGISTRY["opp"]),),
          "rel": (len(REGISTRY["rel"]),), "guard": (len(REGISTRY["guard"]),), "weather": (len(REGISTRY["weather"]),),
          "kit": (len(REGISTRY["kit"]),), "profile": (OPP_PROFILE_DIM,), "cards": (10, _NC),
          "obj_e": (E_CAP, _ND), "obj_b": (B_CAP, _ND), "install": (len(REGISTRY["install"]),)}
NATIVE_ONLY = {b: tuple(c.index for c in cols if c.native) for b, cols in REGISTRY.items() if any(c.native for c in cols)}


def _spell(old, act, prev, tick, char, new_round):
    if new_round:
        old = (0, 0)
    if 600 <= act < 700 and not 600 <= prev < 700:
        return act-400, tick
    if old[0]:
        life = _spell_life(char, old[0]+400)
        if tick-old[1] >= (life if life is not None else SPELL_CAP):
            return 0, 0
    return old


def _spell_row(spell, tick, char):
    if not spell[0]:
        return (0.0,)*4
    life, age = _spell_life(char, spell[0]+400), tick-spell[1]
    return (1.0, min(age/600.0, 2.0), float(life is not None), 0.0 if life is None else max(0.0, life-age)/600.0)


class FeaturesV15:
    """Call step(view, plan) once per tick, in order. A fresh one (or reset()) for every match."""

    def __init__(self, side=0):
        self.side = side
        self._cls, self._hit = _get_class_lut()[0], _get_hit_tag_lut()
        self.reset()

    def reset(self):
        self._tracker = _SideTracker()
        self._state = FState(tracker=self._tracker.clone_state())
        self._ring = deque(maxlen=HISTORY)

    def snapshot(self):
        return self._state

    def restore(self, state):
        self._state = state
        self._tracker.restore_state(state.tracker)
        self._ring.clear()

    def rewind(self, n):
        if not 1 <= n <= len(self._ring):
            raise ValueError("rollback outside retained history")
        for _ in range(n):
            self._state = self._ring.pop()
        self._tracker.restore_state(self._state.tracker)

    def step(self, v, plan):
        s = self._state
        t, tau, rt = v["t"], v["tau"], v["result_t"]
        if t != s.t+1:
            raise ValueError("views must arrive one tick at a time")
        me_char, face = v["me.character"], -1.0 if v["me.face"] == -1 else 1.0
        op_char = v["opp.character"]
        seen = op_char is not None
        wx, active = v["w_vis"], bool(v["is_weather_active"])
        ma, mx, my = v["me.action"], v["me.x"], v["me.y"]
        oa = v["opp.action"] if seen else -1

        # My body, tick by tick, so that a delayed picture meets the me of that same moment.
        last = s.body[-1] if s.body else None
        onset = last[4] if last and last[0] == ma else t
        body = s.body[-MAX_LAG-1:]+((ma, v["me.sequence"], mx, my, onset),)
        now = (v["match_state"], (v["current_round"], v["p1_wins"], v["p2_wins"]))
        fights = (s.fights+(now,)*(rt-s.result_t))[-MAX_LAG-2:]
        old_round = s.fights[-1] if s.fights else None
        new_round = old_round is None or old_round[1] != now[1] or (old_round[0] != 2 and now[0] == 2)

        tracker = self._tracker
        for i in range(s.tau+1, tau+1):
            a, _, x, y, _ = body[i-t-1]
            ms, rk = fights[i-rt-1]
            tracker.step(ms, rk, a, x, y, oa, op_char, v["opp.x"], v["opp.y"], v["opp.face"] != 0,
                         self._cls, self._hit, w_vis=wx if wx is not None else CLEAR)

        op_onset = s.op_onset if s.op_seen and oa == s.op_act else tau
        my_spell = _spell(s.my_spell, ma, last[0] if last else -1, t, me_char, new_round)
        op_spell = _spell(s.op_spell, oa, s.op_act, tau, op_char, new_round) if seen else s.op_spell

        my_objs = tuple(o for o in v["me.objects"] or () if o[_ACTION] not in DECOR)
        op_objs = tuple(o for o in v["opp.objects"] or () if o[_ACTION] not in DECOR)
        own = body[rt-t-1] if rt >= 0 else body[-1]
        mine = follow(s.mine, my_objs, rt, rt-s.result_t, own[0], own[4])
        theirs = follow(s.theirs, op_objs, tau, tau-s.tau, oa, op_onset)

        hits, op_hits = v["me.hits"] or 0, (v["opp.hits"] or 0) if seen else 0
        event = slow_evt_one(ma, hits, last[0] if last else -1, s.me_hits, oa, op_hits, s.op_act, s.op_hits,
                             seen, s.op_seen, new_round)
        slow = event or t-s.slow_at >= SLOW_EVERY
        held, held_at = s.held, s.held_at
        if event or t-held_at >= PROFILE_EVERY:
            held, held_at = tracker.to_tuple(), t

        # ---- blocks
        out = {}
        me = (mx, my, v["me.vx"], v["me.vy"], face)
        est = v["estimate_xy"] if seen else None
        side_o = 1.0 if (v["opp.face"] or 1) > 0 else -1.0
        told = v["revealed"]
        rec = _fighter(v, _ME, me_char, 1.0, t-onset, wx)
        rec += (float(v["can_cancel_now"]), min(v["frames_in_cancel_win"]/30.0, 2.0),
                (mx if face > 0 else WIDTH-mx)/WIDTH, (WIDTH-mx if face > 0 else mx)/WIDTH, min(mx, WIDTH-mx)/640.0,
                float(v["contact"]), (t-rt)/16.0)
        rec += (float(told[1] == HIT), float(told[1] == BLOCK), float(told[2] == HIT), float(told[2] == BLOCK)
                ) if told else (0.0,)*4
        out["self"] = np.array(rec, np.float32)
        out["prefix"] = np.array(_prefix_row(v, plan, me_char), np.float32)
        rec = _fighter(v, _OP, op_char, side_o*face, tau-op_onset, wx) if seen else [0.0]*_NF
        out["opp"] = np.array(rec+_opp_extra(v, face, op_char), np.float32)

        guard_wx = TYPHOON if wx == TYPHOON else None
        rel = _rel(v, self.side, face)
        lag = 0 if not seen or v["opp.time_stop"] else v["age"]
        e_ids, b_ids, i_ids = [0]*E_CAP, [0]*B_CAP, []
        obj_e = np.zeros((E_CAP, _ND), np.float32)
        obj_b = np.zeros((B_CAP, _ND), np.float32)
        near = None
        my_geos = [_geometry(o, 0, me, False) for o in my_objs]
        op_geos = [_geometry(o, lag, me, True) for o in op_objs]
        (my_trig, trig), (_, managed) = _triggers(v, ((me_char, my_objs, my_geos), (op_char, op_objs, op_geos)), wx)
        if op_objs:
            geos = op_geos
            radar, near = _radar(geos, op_objs)
            order = []
            for i, (o, g) in enumerate(zip(op_objs, geos)):
                tr = trig.get(i, _TRIG_NONE)
                if g.live:
                    tier = 0
                elif i not in managed and (tr[0] > .5 or tr[1] > 0.0):
                    tier = 1
                elif i not in managed and o[_ACTIVE] and (_activation(op_char, o)[1] or _pose_of(op_char, o)[2]):
                    tier = 2
                else:
                    tier = 3 if o[_ACTIVE] and (o[_NH] > 0 or tau-theirs[i].born >= INSTALL_AGE) else 4
                order.append((tier, g.eta if tier == 0 else 0.0, g.edge, i))
            order.sort()
            owner = (oa, v["opp.sequence"])
            for k, (*_, i) in enumerate(order[:E_CAP]):
                obj_e[k] = _token(op_objs[i], geos[i], me, est, op_char, owner, tau-theirs[i].born,
                                  trig.get(i, _TRIG_NONE), guard_wx)
                e_ids[k] = _obj_id(op_char, op_objs[i][_ACTION])
            rel += radar
            rel += (min(len(op_objs)/16.0, 4.0), min(max(0, len(op_objs)-E_CAP)/8.0, 4.0))
        else:
            rel += (0.0,)*42
        if my_objs:
            geos = my_geos
            order, best = [], None
            for i, (o, g) in enumerate(zip(my_objs, geos)):
                act = _activation(me_char, o)
                pose = _pose_of(me_char, o)
                pri = pb_own_priority(me_char, o[_ACTION], o[_IMAGE] & 0xFFFF, o[_NA], o[_NH], o[_HP], o[_CTYPE],
                                      o[_CLIMIT], o[_AFLAGS], act[1] > .5 or pose[2] > .5, pose[3] > .5)
                pri = (4 if not o[_ACTIVE] else int(pri))
                d = math.hypot(g.x-est[0], g.y-est[1]-_BODY_DY) if est else abs(g.x-mx)
                order.append((pri, d, i))
                if pri <= 2 and est and (best is None or d < best[0]):
                    best = (d, (g.x-est[0])*face)
            order.sort()
            owner = own[:2]
            for k, (*_, i) in enumerate(order[:B_CAP]):
                obj_b[k] = _token(my_objs[i], geos[i], me, est, me_char, owner, rt-mine[i].born,
                                  my_trig.get(i, _TRIG_NONE), guard_wx)
                b_ids[k] = _obj_id(me_char, my_objs[i][_ACTION])
            rel += (min(len(my_objs)/16.0, 4.0), min(max(0, len(my_objs)-B_CAP)/8.0, 4.0))
            rel += (0.0, 0.0) if best is None else (max(0.0, 1.0-best[0]/320.0), _c(best[1]/WIDTH, -2.0, 2.0))
        else:
            rel += (0.0,)*4
        out["rel"] = np.array(rel, np.float32)
        out["obj_e"], out["obj_b"] = obj_e, obj_b
        out["guard"] = np.array(_guard(v, near, me_char, op_char), np.float32)
        out["weather"] = np.array(_weather_row(v), np.float32)

        inst = _installs(mine, my_objs, me_char, rt, me, est, i_ids)
        inst += _spell_row(my_spell, t, me_char)
        if seen:
            inst += _installs(theirs, op_objs, op_char, tau, me, est, i_ids)
            inst += _spell_row(op_spell, tau, op_char)
        else:
            inst += (0.0,)*_NI
            i_ids += [0]*I_CAP
        out["install"] = np.array(inst, np.float32)

        cards = np.empty((10, _NC), np.float32)
        ids = _cards(v, "me.", me_char, wx, cards, 0)
        ids += _cards(v, "opp.", op_char, wx, cards, 5)
        out["cards"] = cards

        sprinkle = wx == SPRINKLE
        ms, os = v["me.skills"], v["opp.skills"]
        kit_key = (me_char, ms, op_char, os, sprinkle)
        disp = v["disp_vis"]
        wid = (0, 0) if wx is None else ((_c(wx, 0, 21) if active else 21)+1, _c(disp, 0, 21)+1)
        sid = (T4.card_row(me_char, my_spell[0]) if my_spell[0] else 0,
               T4.card_row(op_char, op_spell[0]) if op_spell[0] else 0)
        key = (kit_key, wid, sid, held)
        out["kit"] = np.concatenate((_ZERO_KIT if ms is None else _kit(me_char, ms, sprinkle),
                                     _ZERO_KIT if os is None else _kit(op_char, os, sprinkle)))
        out["profile"] = np.array(held, np.float32)
        out["chars"] = np.array((me_char+1, op_char+1 if seen else 0), np.int64)
        out["acts"] = np.array((T4.act_row(me_char, ma), T4.act_row(op_char, oa) if seen else 0), np.int64)
        out["weather_id"] = np.array(wid, np.int64)
        out["spell_id"] = np.array(sid, np.int64)
        out["card_id"] = np.array(ids, np.int64)
        out["obj_e_id"], out["obj_b_id"] = np.array(e_ids, np.int64), np.array(b_ids, np.int64)
        out["install_id"] = np.array(i_ids, np.int64)
        out["flags"] = np.array((event, slow, key != s.kit_key, new_round), np.bool_)

        self._ring.append(s)
        self._state = FState(t, tau, rt, body, fights, hits, oa, op_hits, op_onset, seen, mine, theirs, my_spell,
                             op_spell, tracker.clone_state(), held, held_at, t if slow else s.slow_at, key)
        return out


# --------------------------------------------------------------- the export
def registry():
    """Every float column and id with its clock. `sha256` pins the layout to a checkpoint."""
    blocks = {b: [dict(name=c.name, sources=list(c.sources), clocks=list(c.clocks), norm=c.norm, known=c.known,
                       native_only=c.native) for c in cols] for b, cols in REGISTRY.items()}
    body = dict(schema=SCHEMA, shapes={k: list(s) for k, s in SHAPES.items()}, ids=N_IDS, flags=list(FLAGS),
                slow_inputs=list(SLOW_INPUTS), tables=[T.tables_sha256(), T4.tables_sha256_for_variant("v14.1")],
                caps=dict(enemy=E_CAP, own=B_CAP, install=I_CAP), blocks=blocks)
    text = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {**body, "sha256": hashlib.sha256(text.encode()).hexdigest()}


SCHEMA_SHA256 = registry()["sha256"]
