"""th123_ai Lua scripts as a frame-synchronous opponent.

The community tool th123_ai is an external program that reads the game's memory and plays one side by running
Lua 5.1 scripts (one coroutine step per game frame). This module is its "core" re-hosted in our training loop:
the same scripts run in-process on a sandboxed Lua 5.1 state (lupa), are fed from our `protocol.Frame`s and
return the keys to send for the next frame. The external program is never started.

    ai = ScriptAI("third_party/th123ai/script/05_youmu_main.ai", side=1)
    kx, ky, buttons = ai.step(true_frame)                    # once per game frame, world keys

    predict = make_script_predictor("third_party/th123ai/script/05_youmu_main.ai")
    action, state = predict(true_frame, 1, state)            # action = (direction, buttons, 0, 0): one frame

What the scripts read (document.txt lists it) comes from three sources:
  * the frame itself (positions, speeds, actions, hp, spirit, hand, weather, combo counters, objects),
  * a static table built from the game's own pattern files and keyed by (character, action, sequence, pose):
    frame flags, attack flags, hurt/attack boxes, image id and the hitstop a connecting pose causes
    (tools/build_script_ai_frames.py -> script_ai_frames.npz),
  * estimates for what neither holds (hitstop countdown, card gauge, skill levels, special timers, object
    details); each is described where it is computed and listed in MISSING_BRIDGE_FIELDS.

The last two are stand-ins for memory the tool reads and the frame does not carry. A game started with
SOKU_BRIDGE_EXT=1 (HeadlessBattleEnv(ext=True)) sends exactly that memory in an extension packet per frame
(protocol.Ext); pass it along and the script gets the real values, interpreted the way the tool does it
(section "the tool's view of the extension packet" below):

    views, info = env.reset()                                # HeadlessBattleEnv("selfplay", ..., ext=True)
    kx, ky, buttons = ai.step(info["critic"], info["ext_now"])   # the undelayed packet (info["ext"] is the
    action, state = predict(info["critic"], 1, state, info["ext_now"])   # delayed one for a learner's view)

Without it (ext=None, the default) everything is as before.

Timing, measured on recorded matches of the genuine tool (scripts/script_ai_openloop.py): the tool runs its
script exactly once per game frame, key_event holds a key for two frames, and its keys reach the game zero or one
frame later than ours do (about half of the key changes each). Fed the frames of those matches, this port sends
the same keys as the tool on 91% of the fight frames of the first rounds. After the first KO the genuine tool
stopped sending input for a long time in all three matches; the port has no such pause.
"""
from __future__ import annotations

import math
import random
import struct
from collections import Counter, deque
from pathlib import Path

import numpy as np

from .cards import card_cost
from .protocol import Frame

__all__ = ["ScriptAI", "ScriptError", "FrameTable", "make_script_predictor", "script_com_predictor",
           "default_script", "SCRIPT_DECKS", "MISSING_BRIDGE_FIELDS"]

ROOT = Path(__file__).resolve().parents[2]
# Run-time data, both next to this module so they travel with the package (python/soku_ai/ on every machine):
#   script_ai_frames.npz   static frame-data table (tools/build_script_ai_frames.py)
#   th123ai_scripts.zip    the tool's Lua scripts under ASCII entry names (tools/pack_th123ai_scripts.py); the
#                          files have Shift-JIS names that do not survive every copy tool, an archive does.
# SCRIPT_DIR is the unpacked copy of a development checkout; it is used when the archive is absent, and by
# anyone who passes a script path explicitly.
FRAME_TABLE_PATH = Path(__file__).with_name("script_ai_frames.npz")
BUNDLE_PATH = Path(__file__).with_name("th123ai_scripts.zip")
SCRIPT_DIR = ROOT / "third_party" / "th123ai" / "script"

CHAR_NAMES = ("reimu", "marisa", "sakuya", "alice", "patchouli", "youmu", "remilia", "yuyuko", "yukari", "suika",
              "udonge", "aya", "komachi", "iku", "tenshi", "sanae", "chirno", "meirin", "utsuho", "suwako")
CHAR_NAMES_JP = ("霊夢", "魔理沙", "咲夜", "アリス", "パチュリー", "妖夢", "レミリア", "幽々子", "紫", "萃香",
                 "優曇華", "文", "小町", "衣玖", "天子", "早苗", "チルノ", "美鈴", "空", "諏訪子")
# The scripts the tool's own launcher (all_stand_by.ai) starts per character.
DEFAULT_SCRIPTS = {c: f"{c:02d}_{n}_main.ai" for c, n in enumerate(CHAR_NAMES)}
DEFAULT_SCRIPTS[9] = "09_suica_main.ai"

# Decks the script authors recommend (their notes next to the scripts), as card ids. The Youmu deck is the one
# the genuine tool played in the recorded matches.
SCRIPT_DECKS = {
    5: (0, 0, 12, 13, 13, 18, 18, 18) + (102,) * 4 + (103,) * 4 + (108,) * 4,     # 05_youmu_main: sample deck 1
    15: (0,) * 4 + (7,) * 4 + (12,) * 4 + (13,) * 4 + (18,) * 4,                   # 15_sanae_main: sample deck
    18: (100,) * 4 + (212,) * 4 + (214,) * 4 + (12,) * 4 + (18,) * 4,              # 18_utsuho_main: sample deck
}

EMPTY_CARD = 65535
NO_WEATHER, AURORA, SEIRAN = 21, 19, 11           # 11 (mountain vapour) hides the hand: card ids read as -1
WALL_LEFT, WALL_RIGHT = 40.0, 1240.0

# Extra per-frame fields a bit-exact port needs from the bridge (offsets from the tool's SWRSAddr.ini, 1.10a;
# "player" = the character object reached through SWRS_ADDR_PBATTLEMGR 0x008985E4 -> +0x0C / +0x10). They are not
# in the v3 frame; the bridge's extension packet (protocol.Ext) carries all of them. Two notes from reading the
# tool itself (th123_ai.exe ver0.93): stage_number is the byte at SWRS_ADDR_STAGENUMBER 0x008971CE (it never reads
# STAGENUMBER2), and the image is read as 4 bytes at [player+0x150]+0x0A.
MISSING_BRIDGE_FIELDS = (
    ("hitstop", "player+0x196 u16 (SWRS_ADDR_HITSTOPOFS)", "my_hitstop / enemy_hitstop countdown"),
    ("frame_count", "player+0x144 u32 (SWRS_ADDR_FRAMECOUNTOFS)", "my_frame / enemy_frame"),
    ("frame_flags", "[player+0x150]+0x4C u32 (IMAGESTRUCTOFS, FRAMEFLAGSOFS)", "get_fflags (static table used)"),
    ("attack_flags", "[player+0x150]+0x50 u32 (ATTACKFLAGSOFS)", "get_aflags (static table used)"),
    ("image", "[player+0x150]+0x0A u16 (IMAGENUMBEROFS)", "my_img / enemy_img (static table used)"),
    ("hurt_boxes", "player+0x1CC u8 count, player+0x1D0 5 x int[4] (HITAREACOUNTOFS, HITAREA2OFS)", "get_hitarea"),
    ("attack_boxes", "player+0x1CB u8 count, player+0x220 5 x int[4] (ATTACKAREACOUNTOFS, ATTACKAREA2OFS)",
     "get_attackarea"),
    ("time_stop", "player+0x4A8 u16 (TIMESTOPOFS)", "my_timestop / enemy_timestop"),
    ("correction", "player+0x4AD u8 (CORRECTIONOFS)", "my_correction / get_correction"),
    ("combo_rate", "player+0x4B0 f32 (COMBORATEOFS)", "my_rate / enemy_rate"),
    ("combo_limit", "player+0x4B8 u16 (COMBOLIMITOFS)", "my_limit / enemy_limit (victim's realLimit used)"),
    ("speed_power", "player+0x4D0 f32 (SPEEDPOWEROFS)", "my_speed_power"),
    ("attack_power", "player+0x530 f32 (ATTACKPOWEROFS)", "my_attack_power"),
    ("defense_power", "player+0x534 f32 (DEFENSEPOWEROFS)", "my_defense_power"),
    ("card_gauge", "player+0x5E4 u16, player+0x5E6 u8 (CARDGAUGEOFS, CARDCOUNTOFS)", "my_spell / enemy_spell"),
    ("skill_levels", "player+0x6C4 16 bytes (SKILLLEVELMAPOFS)", "get_skill_lv"),
    ("special_timers", "player+0x526 0x528 0x560 0x834 0x840 0x844 0x84E 0x850 0x852 0x890 0x892 0x898 0x89A "
                       "0x89C 0x8A0 0x8B2 0x8B4 0x8B6 0x8D6 0x924", "get_special_data(0..27)"),
    ("objects", "object list at player+0x6F8 (OBJLISTMGR): per object action+0x13C, hp+0x184, image, "
                "frame+0x144, unique pointer, all attack/hurt boxes, both flag words, direction+0x104",
     "get_obj_data / get_obj_attackarea / get_obj_hitarea / get_opt_xy"),
    ("stage_bgm", "0x00899D0C u8, 0x00899D0D u8 (STAGENUMBER2, BGMNUMBER)", "stage_number / bgm_number"),
    ("battle_time", "0x008985D8 u32 (TIMECOUNT)", "battle_time (frame.seq used)"),
)

# Frame-table row columns.
(R_DURATION, R_IMAGE, R_FFLAGS, R_AFLAGS, R_HIT_P, R_HIT_E, R_BLOCK_P, R_BLOCK_E, R_DAMAGE, R_PRORATION, R_LIMIT,
 R_OFFSET, R_LAST, R_LOOP, R_BOX, R_NBOX) = range(16)
FF_CH_ON_HIT = 0x40


class ScriptError(RuntimeError):
    """A Lua error raised by the script (message and Lua traceback, decoded from Shift-JIS)."""


class FrameTable:
    """(character, action, sequence, pose) -> static frame data of the game (see module docstring)."""

    _shared: dict = {}

    def __init__(self, path=FRAME_TABLE_PATH):
        self.path = Path(path)
        self._chars: dict = {}
        self._npz = None

    @classmethod
    def shared(cls, path=FRAME_TABLE_PATH):
        path = Path(path)
        if path not in cls._shared:
            cls._shared[path] = cls(path)
        return cls._shared[path]

    def _char(self, char):
        got = self._chars.get(char)
        if got is None:
            if self._npz is None:
                self._npz = np.load(self.path)
            try:
                keys = self._npz[f"c{char}_key"].tolist()
                rows = self._npz[f"c{char}_row"].tolist()
                boxes = [tuple(b) for b in self._npz[f"c{char}_box"].tolist()]
            except KeyError:
                keys, rows, boxes = [], [], []
            got = self._chars[char] = (dict(zip(keys, map(tuple, rows))), boxes)
        return got

    def row(self, char, action, sequence, pose):
        return self._char(char)[0].get(action << 32 | sequence << 16 | pose)

    def boxes(self, char, row):
        """-> (hurt boxes, attack boxes), each (left, top, right, bottom) relative to the character, x forward
        and y down as the game stores them."""
        if row is None:
            return (), ()
        start, n = row[R_BOX], row[R_NBOX]
        n_hurt, n_attack = n >> 8, n & 0xFF
        b = self._char(char)[1]
        return b[start:start + n_hurt], b[start + n_hurt:start + n_hurt + n_attack]


class _NoTable:
    """Stand-in when the frame table has not been built: no flags, no boxes."""

    def row(self, *a):
        return None

    def boxes(self, *a):
        return (), ()


def _skill_slots(char):
    return 5 if char == 4 else 4


# ---------------------------------------------------------------------- the tool's view of the extension packet
# How th123_ai.exe (ver0.93) turns the memory it reads into what scripts see; taken from its code, value by value.
# protocol.Ext holds the raw memory. Everything here is used only when ScriptAI.step is given an Ext.
_F32 = struct.Struct("<f")
_I16 = struct.Struct("<h")
_I32 = struct.Struct("<i")
TAIL_BASE = 0x890                                    # ExtFighter.tail starts at this offset of the player object


def _f32(v):
    """Round to single precision (the tool stores differences in a float before it truncates them)."""
    return _F32.unpack(_F32.pack(v))[0]


def _s8(v):
    return v - 256 if v & 0x80 else v


def _s32(v):
    return v - 0x100000000 if v & 0x80000000 else v


def _float_ok(v):
    """The tool's check on floats it reads (rate and the three powers): finite and either 0 or not tiny;
    otherwise it keeps the value of the frame before."""
    if v != v or v in (math.inf, -math.inf):
        return False
    bits = _I32.unpack(_F32.pack(v))[0]
    return bits == 0 or (bits >> 23) & 0xFF >= 0x6C


def _to_int(v):
    """C float -> int conversion as the tool does it (truncation; out of range gives a negative number)."""
    return int(v) if v == v and abs(v) < 2147483648.0 else -2147483648


def _tool_boxes(e, x, y, compact):
    """-> (hurt boxes, attack boxes) of a player or object as the tool has them before it turns y over:
    (left, top, right, bottom), y growing downwards. Next to the boxes the object keeps one pointer per box.
    Hurt box: with a non-null pointer the tool adds the position to the stored box. Attack box: with a non-null
    pointer it reads the 16 bytes behind the pointer instead of the box and adds the position to those.
    `compact`: attack_rot_box holds only the boxes with a pointer (objects) instead of five slots (players)."""
    hurt = []
    for i in range(min(e.n_hurt, 5)):
        left, top, right, bottom = e.hurt[i]
        if e.hurt_rot >> i & 1:
            left, top, right, bottom = int(left + x), int(top - y), int(right + x), int(bottom - y)
        hurt.append((left, top, right, bottom))
    attack = []
    k = 0
    for i in range(min(e.n_attack, 5)):
        if e.attack_rot >> i & 1:
            left, top, right, bottom = e.attack_rot_box[k if compact else i]
            k += 1
            left, top, right, bottom = int(left + x), int(top - y), int(right + x), int(bottom - y)
        else:
            left, top, right, bottom = e.attack[i]
        attack.append((left, top, right, bottom))
    return hurt, attack


def _keys_held(keys):
    """get_key_stat2 for keys 0..9 from the eight counters of the game's key map (x axis, y axis, A, B, C, D,
    AB, BC; an axis counts negative for left / up)."""
    h, v = keys[0], keys[1]
    return (0 if v > 0 else -v, 0 if v < 0 else v, 0 if h > 0 else -h, 0 if h < 0 else h, *keys[2:8])


class _RealObject:
    """One object of a player's list as the tool holds it."""

    __slots__ = ("o", "hurt", "attack")

    def __init__(self, o):
        self.o = o
        self.hurt, self.attack = _tool_boxes(o, o.x, o.y, True)

    def data(self):
        """get_obj_data: id, x, y, hp, image, frame, x speed, y speed, unique id, attack boxes, hurt boxes
        (ver0.93 stops here), frame flags, attack flags (the two the document adds)."""
        o = self.o
        return (o.action - 65536 if o.action & 0x8000 else o.action, o.x, o.y, o.hp, _s32(o.image), _s32(o.frame),
                o.vx, o.vy, _s32(o.id), _s8(o.n_attack), _s8(o.n_hurt), o.frame_flags, o.attack_flags)


class _RealPlayer:
    """One player of one frame as the tool holds it: protocol.ExtFighter + the Fighter of the frame."""

    __slots__ = ("e", "p", "objects", "total", "hurt", "attack", "held", "rate", "powers", "spell")

    def __init__(self, e, p, objects, total, track, seiran):
        self.e, self.p = e, p
        self.objects = [_RealObject(o) for o in objects]
        self.total = total                               # objects in the game's list (we may hold fewer)
        self.hurt, self.attack = _tool_boxes(e, p.x, p.y, False)
        self.held = _keys_held(e.keys)
        floats = (e.combo_rate, e.attack_power, e.defense_power, e.speed_power)
        track.real_floats = tuple(v if _float_ok(v) else old for v, old in zip(floats, track.real_floats))
        self.rate, self.powers = track.real_floats[0], track.real_floats[1:]
        # Card gauge as the tool reports it: 500 per full card plus the part towards the next one; 0 under
        # mountain vapour (weather 11), which hides the hand.
        self.spell = 0 if seiran else e.card_count * 500 + e.card_gauge

    def tail16(self, offset):
        return _I16.unpack_from(self.e.tail, offset - TAIL_BASE)[0]

    def tail32(self, offset):
        return _I32.unpack_from(self.e.tail, offset - TAIL_BASE)[0]

    def cost(self, num):
        """Cost stored with the num-th card of the hand, -1 without a card."""
        c = self.e.card_cost[num]
        return -1 if c == 65535 else c

    def find_object(self, action, images):
        for r in self.objects:
            if r.o.action == action and r.o.image in images:
                return r.o
        return None

    def special(self, n):
        """get_special_data(n) for this player (the caller has already swapped the players for n == 9).
        Timers of a character are -1 for every other character; a stored -1 reads as 0."""
        e, char = self.e, self.p.character

        def timer(owner, offset):
            if char != owner:
                return -1
            v = self.tail16(offset)
            return 0 if v == -1 else v

        def count(v, most):
            return v if 0 <= v <= most else 0

        if n == 0:
            return timer(2, 0x890)                       # Sakuya's World
        if n == 1:
            return timer(2, 0x892)                       # Private Square
        if n == 2:
            return timer(0, 0x8B4)                       # Fantasy Nature, frames left
        if n == 3:
            return timer(5, 0x8D6)                       # Youmu's clone
        if n == 4:
            return 0 if e.heal_timer == -1 else e.heal_timer
        if n == 5:
            return timer(1, 0x892)                       # Orreries Sun
        if n == 6:
            return timer(4, 0x890)                       # Philosopher's Stone
        if n == 7:                                       # Udonge's medicine: an int 0..3, else a float holding it
            if char != 10:
                return -1
            v = self.tail32(0x8A0)
            if 0 <= v <= 3:
                return v
            return count(_to_int(_F32.unpack_from(e.tail, 0x8A0 - TAIL_BASE)[0]), 3)
        if n == 8:                                       # Fantasy Nature, lit orbs
            if char != 0:
                return -1
            v = self.tail16(0x8B6)
            return v if v >= 1 else 0
        if n == 9:
            return 0 if e.sor_timer == -1 else e.sor_timer
        if n == 10:
            return timer(14, 0x924)                      # Tenshi's State of Enlightenment
        if n == 11:
            return timer(10, 0x898)
        if n == 12:
            return timer(10, 0x89A)
        if n in (13, 14):                                # Jellyfish Princess: frames left / hp left, from its object
            if char != 4:
                return -1
            o = self.find_object(0x358, (0x154, 0x1B4))
            if o is None:
                return 0
            return 601 - _s32(o.frame) if n == 13 else o.hp + 3001
        if n == 15:
            return timer(9, 0x892)                       # Missing Purple Power
        if n == 16:                                      # Udonge's gas cloud, from its object
            if char != 10:
                return -1
            o = self.find_object(0x35A, (0xF0, 0x15F))
            return 0 if o is None else 601 - _s32(o.frame)
        if n == 17:
            return count(_to_int(e.rod), 4)
        if n == 18:
            return count(_to_int(e.dolls), 4)
        if n == 19:
            return count(e.fans, 4)
        if n == 20:
            return count(e.grimoires, 4)
        if n == 21:
            return count(e.drops, 3)
        if n == 22:
            return e.drop_timer
        if n == 23:
            return e.dragon_star
        if n in (24, 25):                                # Sanae: frames until Kanako / Suwako is available again
            if char != 15:
                return -1
            return max(self.tail32(0x89C if n == 24 else 0x8A0), 0)
        if n == 26:
            return timer(10, 0x8B2)
        if n == 27:
            return timer(4, 0x8A0)                       # Diamond Hardness
        if n == 28:
            return e.keys[0]                             # one past the tool's table: its copy of the x-axis counter
        return -1

    def option(self, num):
        """get_opt_xy: the num-th "attachment" (Alice's dolls, Youmu's half ghost, Komachi's spirits)."""
        if not 0 <= num < len(self.objects):
            return None
        char, left, i = self.p.character, num + 1, 0
        while left > 0 and i < len(self.objects):
            o = self.objects[i].o
            if char == 3:
                if _s8(o.n_attack) == 0 and o.action == 0x325 and o.image != 0xDD:
                    left -= 1
            elif char == 5:
                if left != 1:
                    return None
                if o.action == 0x383:
                    left -= 1
            elif char == 12:
                if o.action == 0x357:
                    left -= 1
                if o.action in (0x321, 0x354):
                    left -= 1
            else:
                return None
            if left <= 0:
                break
            i += 1
        if left != 0 or i >= len(self.objects):
            return None
        o = self.objects[i].o
        return o.x, o.y


def _object_distances(x, objects):
    """-> (obj_dis, obj_dis2): distance in x from `x` to the nearest attack box / nearest object of `objects`."""
    obj_dis = obj_dis2 = 10000
    for r in objects:
        d = int(abs(_f32(x - r.o.x)))
        if d < obj_dis2:
            obj_dis2 = d
        for left, _top, right, _bottom in r.attack:
            if left < x < right:
                obj_dis = 1
                continue
            d = int(abs(_f32(left - x)))
            other = abs(_f32(right - x))
            if other < d:
                d = int(other)
            if d < obj_dis:
                obj_dis = d
    return obj_dis, obj_dis2


class _Track:
    """What the tool reads for one player and our frame does not carry, rebuilt from consecutive true frames."""

    def __init__(self):
        self.reset_match()

    def reset_match(self):
        self.prev = None                 # previous Fighter
        self.row = None                  # frame-table row of the current pose
        self.frame = 0                   # the tool's my_frame: ticks since the motion (action, sequence) began
        self.advanced = True
        self.entered_stun = False
        self.hitstop = 0
        self.limit_shown = 0
        self.correction = 0
        self.rate = 1.0
        self.char = None
        self.levels = None               # skill id (0..14) -> level, -1 = not available
        self.used = Counter()            # card id -> uses this match
        self.hold = [0] * 10             # frames each key has been held (get_key_stat2)
        self.hit_now = False
        self._prev_row = None
        self.real_floats = (0.0, 0.0, 0.0, 0.0)   # with an Ext: last valid rate, attack / defence / speed power

    def advance(self, p, table, consecutive):
        """Update from the current Fighter `p`. `consecutive` is False on the first frame or after a gap."""
        prev = self.prev if consecutive else None
        if self.char != p.character:
            self.char = p.character
            n = _skill_slots(p.character)
            self.levels = [0] * n + [-1] * (15 - n)
            self.used = Counter()
        self.row = row = table.row(p.character, p.action, p.sequence, p.pose)
        offset = row[R_OFFSET] if row else 0
        if prev is None:
            self.frame, self.advanced, self.entered_stun = offset + p.sub, True, False
        else:
            same_motion = prev.action == p.action and prev.sequence == p.sequence
            self.advanced = not (same_motion and prev.pose == p.pose and prev.sub == p.sub)
            if not same_motion:
                self.frame = offset + p.sub
            elif self.advanced:
                wrapped = (p.pose, p.sub) < (prev.pose, prev.sub)
                looped = wrapped and self._prev_row is not None and self._prev_row[R_LAST] and self._prev_row[R_LOOP]
                # A looping motion keeps counting (the tool's counter runs on while standing or walking);
                # going back to an earlier pose otherwise means the same action was started again.
                self.frame = offset + p.sub if wrapped and not looped else self.frame + 1
            restarted = prev.action != p.action or (
                (p.sequence, p.pose, p.sub) == (0, 0, 0) and (prev.sequence, prev.pose, prev.sub) != (0, 0, 0))
            # Struck (hp fell while in a hit state) or blocked (a guard state began or began again). Moving on
            # inside a hit state (wall bounce, landing, lying down) is not a new hit.
            self.entered_stun = restarted and (
                150 <= p.action < 180 or (50 <= p.action < 150 and p.hp < prev.hp))
            self._cards(prev, p)
        self._prev_row = row
        # Keys as the game registered them (world directions): up, down, left, right, A, B, C, D, AB, BC.
        b = p.buttons
        held = (p.ky < 0, p.ky > 0, p.kx < 0, p.kx > 0, b & 1, b & 2, b & 4, b & 8, b & 16, b & 32)
        self.hold = [h + 1 if k else 0 for h, k in zip(self.hold, held)]
        slot_var = _skill_action(p.action, p.character)
        if slot_var is not None:
            self._equip(*slot_var, raise_level=False)
        self.prev = p

    def _cards(self, prev, p):
        """A card leaving the front of the hand was used: skill cards raise their skill's level (and replace
        the other skills of that slot); the stacking system cards are counted for get_special_data."""
        n_prev = sum(c != EMPTY_CARD for c in prev.cards)
        n_cur = sum(c != EMPTY_CARD for c in p.cards)
        if n_prev == 0 or n_cur >= n_prev or tuple(p.cards[:n_cur]) != tuple(prev.cards[n_prev - n_cur:n_prev]):
            return
        card = prev.cards[0]
        self.used[card] += 1
        if 100 <= card < 115:
            n = _skill_slots(p.character)
            var, slot = divmod(card - 100, n)
            self._equip(slot, var, raise_level=True)

    def _equip(self, slot, var, raise_level):
        n = _skill_slots(self.char)
        ident = var * n + slot
        if ident >= 15:
            return
        for other in range(slot, 15, n):
            if other != ident:
                self.levels[other] = -1
        if raise_level:
            self.levels[ident] = min(max(self.levels[ident], 0) + 1, 4)
        elif self.levels[ident] < 0:
            self.levels[ident] = 1         # seen in use without having seen the card: at least level 1


def _skill_action(action, char):
    """(slot, variant) of a skill action id (500 + 20 * slot + 5 * variant + B/C/air offset), else None."""
    if 500 <= action < 600:
        slot, rem = divmod(action - 500, 20)
        var = rem // 5
        if slot < _skill_slots(char) and var <= 2:
            return slot, var
    return None


_GLOBALS = (
    "front", "back", "u_front", "d_front", "u_back", "d_back", "dis", "dis_x", "dis_y", "dis2",
    "my_act", "enemy_act", "weather", "weather2", "weather_time", "my_char", "enemy_char", "my_hp", "enemy_hp",
    "my_rei", "enemy_rei", "my_rmax", "enemy_rmax", "my_rei_stop", "enemy_rei_stop", "my_spell", "enemy_spell",
    "my_combo", "enemy_combo", "my_dam", "enemy_dam", "my_limit", "enemy_limit", "my_rate", "enemy_rate",
    "x", "ex", "y", "ey", "obj_dis", "obj_dis2", "my_obj_n", "enemy_obj_n", "my_card", "enemy_card",
    "my_air", "enemy_air", "my_frame", "enemy_frame", "battle_time", "is_card_use", "my_dir", "enemy_dir",
    "is_dir_front", "my_hitstop", "enemy_hitstop", "my_xspeed", "enemy_xspeed", "my_yspeed", "enemy_yspeed",
    "my_img", "enemy_img", "my_hitarea_n", "enemy_hitarea_n", "my_attackarea_n", "enemy_attackarea_n",
    "my_correction", "enemy_correction", "is_th105", "is_th123", "my_attack_power", "enemy_attack_power",
    "my_defense_power", "enemy_defense_power", "my_speed_power", "enemy_speed_power", "my_timestop",
    "enemy_timestop", "stage_number", "bgm_number", "fflags", "aflags", "my_fflags", "enemy_fflags",
    "my_aflags", "enemy_aflags", "my_win_count", "enemy_win_count", "my_act_block", "enemy_act_block",
)

_PRELUDE = r"""
local host, cfg = ...
local G = _G
local type, tostring, tonumber, select, unpack, error, pairs, setmetatable, getmetatable, rawget =
      type, tostring, tonumber, select, unpack, error, pairs, setmetatable, getmetatable, rawget
local floor, min, fmt, concat, tremove = math.floor, math.min, string.format, table.concat, table.remove
local co_create, co_resume, co_status, co_yield = coroutine.create, coroutine.resume, coroutine.status, coroutine.yield
local traceback, sethook = debug.traceback, debug.sethook
local real_open, real_loadstring, io_type = io.open, loadstring, io.type
local os_time, os_clock, os_date, os_difftime = os.time, os.clock, os.date, os.difftime

----------------------------------------------------------------------------------------------- key state
-- 0 up 1 down 2 left 3 right 4 A 5 B 6 C 7 D 8 AB (card switch) 9 BC (card use); 10..13 are diagonals.
local OPPOSITE = {[0] = 1, [1] = 0, [2] = 3, [3] = 2}
local DIAGONAL = {[10] = {1, 2}, [11] = {1, 3}, [12] = {0, 2}, [13] = {0, 3}}
local logical, sent = {}, {}                -- what the script set / what has reached the game
for i = 0, 9 do logical[i] = 0; sent[i] = 0 end
local now, key_delay = 0, 0
local pending, npending = {}, 0             -- {due frame, key, state} in the order they were issued

local function emit(key, state)
    logical[key] = state
    if key_delay <= 0 then
        sent[key] = state
    else
        npending = npending + 1
        pending[npending] = {now + key_delay, key, state}
    end
end

local function keynum(key)
    key = tonumber(key)
    if not key then return nil end
    key = floor(key)
    if key < 0 or key > 13 then return nil end
    return key
end

local function key_on(key)
    key = keynum(key)
    if not key then return end
    local d = DIAGONAL[key]
    if d then key_on(d[1]); key_on(d[2]); return end
    local o = OPPOSITE[key]
    if o and logical[o] ~= 0 then emit(o, 0) end
    if logical[key] == 0 then emit(key, 1) end
end

local function key_off(key)
    key = keynum(key)
    if not key then return end
    local d = DIAGONAL[key]
    if d then key_off(d[1]); key_off(d[2]); return end
    local o = OPPOSITE[key]
    if o and logical[o] ~= 0 then emit(o, 0) end
    if logical[key] ~= 0 then emit(key, 0) end
end

local function key_reset()
    for i = 0, 9 do
        if logical[i] ~= 0 then emit(i, 0) end
    end
end

local function set_key_delay(n)
    n = tonumber(n) or 0
    if n < 0 then n = 0 end
    key_delay = floor(n)
    G.key_delay = key_delay
end

local function flush_keys()
    if npending > 0 then
        local keep = 0
        for i = 1, npending do
            local e = pending[i]
            if e[1] <= now then sent[e[2]] = e[3] else keep = keep + 1; pending[keep] = e end
        end
        for i = keep + 1, npending do pending[i] = nil end
        npending = keep
    end
    local mask, bit = 0, 1
    for i = 0, 9 do
        if sent[i] ~= 0 then mask = mask + bit end
        bit = bit + bit
    end
    return mask
end

local yield = co_yield
local function wait(n)
    n = tonumber(n) or 0
    for _ = 1, n do yield() end
end
local function key_event(key)
    key_on(key); yield(); yield()
    key_off(key); yield(); yield()
end
local function key_event2(key1, key2)
    key_on(key1); key_on(key2); yield(); yield()
    key_off(key1); key_off(key2); yield(); yield()
end
local function dashing() local a = G.my_act; return a == 200 or a == 202 end
local function dash()
    if dashing() then return end
    local f = G.front
    key_off(f); yield(); key_on(f); yield(); key_off(f); yield(); key_on(f)
    local n = 0
    while not dashing() and n < 120 do yield(); n = n + 1 end
end
local function dattack()
    dash(); key_event(4); key_reset()
end

-- command("AA(10)A(5)236B"): digits are numpad directions relative to `front` (held until the next digit),
-- letters press a button for two frames, (n) waits n frames.
local BUTTON = {A = 4, B = 5, C = 6, D = 7}
local function numpad(d)
    key_off(0); key_off(2)
    local f = G.front
    local b = OPPOSITE[f]
    if d == 1 or d == 4 or d == 7 then key_on(b) elseif d == 3 or d == 6 or d == 9 then key_on(f) end
    if d <= 3 then key_on(1) elseif d >= 7 then key_on(0) end
end
local function command(s)
    s = tostring(s)
    local i, n = 1, #s
    while i <= n do
        local c = s:sub(i, i)
        local d = tonumber(c)
        if c == "(" then
            local j = s:find(")", i, true) or n
            wait(tonumber(s:sub(i + 1, j - 1)) or 0)
            i = j
        elseif d and d >= 1 then
            numpad(d); yield()
        elseif BUTTON[c:upper()] then
            local b = BUTTON[c:upper()]
            key_on(b); yield(); yield(); key_off(b)
        end
        i = i + 1
    end
    key_off(0); key_off(2)
end

------------------------------------------------------------------------------------------- micro threads
local threads = {}
local budget, BUDGET = 0, cfg.budget
local function hook()
    budget = budget - 1
    if budget < 0 then error("script ran " .. BUDGET .. " million instructions in one frame without yield()", 2) end
end
local function spawn(f)
    local co = co_create(f)
    if BUDGET > 0 then sethook(co, hook, "", 1000000) end
    threads[#threads + 1] = co
    return co
end
local function create_thread(f, ...)
    local name = f
    if type(f) == "string" then f = rawget(G, f) end
    if type(f) ~= "function" then error("create_thread: '" .. tostring(name) .. "' is not a function", 2) end
    local n, args = select("#", ...), {...}
    spawn(function() return f(unpack(args, 1, n)) end)
end

----------------------------------------------------------------------------------- restricted libraries
local function denied(name)
    return function() error(name .. " is not available", 2) end
end

local print_sink = host.print
local function to_line(...)
    local n = select("#", ...)
    local t = {}
    for i = 1, n do t[i] = tostring((select(i, ...))) end
    return concat(t, "\t")
end
if print_sink then
    G.print = function(...) print_sink(to_line(...)) end
else
    G.print = function() end
end

-- io.open / io.lines / io.input / io.output take a NUMBER n and mean script_data/<n>.dat (document.txt).
-- Without a scratch directory the files live in memory for the lifetime of this Lua state.
local MODES = {r = true, w = true, a = true, ["r+"] = true, ["w+"] = true, ["a+"] = true, rb = true, wb = true,
               ab = true, ["r+b"] = true, ["w+b"] = true, ["a+b"] = true, ["rb+"] = true, ["wb+"] = true, ["ab+"] = true}
local function data_id(n)
    if type(n) ~= "number" or n ~= n or n < 0 or n >= 2147483648 then return nil end
    return fmt("%d", floor(n))
end

local vfiles = {}
local VFile = {}
VFile.__index = VFile
local function vflat(node)
    if node.n > 1 then node.parts = {concat(node.parts)}; node.n = 1 end
    return node.parts[1] or ""
end
local function vopen(id, mode)
    local m, plus = mode:sub(1, 1), mode:find("+", 1, true) ~= nil
    local node = vfiles[id]
    if m == "r" then
        if not node then return nil, "script_data/" .. id .. ".dat: No such file or directory", 2 end
    elseif m == "w" or not node then
        node = {parts = {}, n = 0, size = 0}
        vfiles[id] = node
    end
    return setmetatable({node = node, pos = 0, append = m == "a", rd = m == "r" or plus, wr = m ~= "r" or plus,
                         open = true}, VFile)
end
local function vcheck(f)
    if type(f) ~= "table" or not f.open then error("attempt to use a closed file", 3) end
end
function VFile:close() vcheck(self); self.open = false; return true end
function VFile:flush() vcheck(self); return self end
function VFile:setvbuf() vcheck(self); return true end
function VFile:seek(whence, offset)
    vcheck(self)
    whence, offset = whence or "cur", tonumber(offset) or 0
    local base = whence == "set" and 0 or whence == "end" and self.node.size or self.pos
    if whence ~= "set" and whence ~= "cur" and whence ~= "end" then error("bad argument #1 to 'seek'", 2) end
    local p = floor(base + offset)
    if p < 0 then return nil, "Invalid argument", 22 end
    self.pos = p
    return p
end
function VFile:write(...)
    vcheck(self)
    if not self.wr then return nil, "Bad file descriptor", 9 end
    local node = self.node
    for i = 1, select("#", ...) do
        local v = select(i, ...)
        if type(v) == "number" then v = fmt("%.14g", v)
        elseif type(v) ~= "string" then error("bad argument #" .. i .. " to 'write' (string expected)", 2) end
        if self.append or self.pos >= node.size then
            if not self.append and self.pos > node.size then v = ("\0"):rep(self.pos - node.size) .. v end
            node.n = node.n + 1; node.parts[node.n] = v
            node.size = node.size + #v; self.pos = node.size
        else
            local s = vflat(node)
            s = s:sub(1, self.pos) .. v .. s:sub(self.pos + #v + 1)
            node.parts, node.n, node.size = {s}, 1, #s
            self.pos = self.pos + #v
        end
    end
    return true
end
local function vread1(self, s, what)
    local pos = self.pos
    if what == "*n" then
        local a, b = s:find("^%s*[+-]?%d+%.?%d*[eE]?[+-]?%d*", pos + 1)
        if not a then a, b = s:find("^%s*[+-]?%.%d+[eE]?[+-]?%d*", pos + 1) end
        local v = a and tonumber((s:sub(a, b):gsub("^%s+", "")))
        if not v then return nil end
        self.pos = b
        return v
    elseif what == "*a" then
        self.pos = #s
        return s:sub(pos + 1)
    elseif what == "*l" then
        if pos >= #s then return nil end
        local e = s:find("\n", pos + 1, true)
        self.pos = e or #s
        return s:sub(pos + 1, (e or #s + 1) - 1)
    elseif type(what) == "number" then
        if pos >= #s then return what == 0 and "" or nil end
        self.pos = min(pos + what, #s)
        return s:sub(pos + 1, self.pos)
    end
    error("bad argument to 'read' (invalid format)", 3)
end
function VFile:read(...)
    vcheck(self)
    if not self.rd then return nil, "Bad file descriptor", 9 end
    local s, n = vflat(self.node), select("#", ...)
    if n == 0 then return vread1(self, s, "*l") end
    local out = {}
    for i = 1, n do
        out[i] = vread1(self, s, (select(i, ...)))
        if out[i] == nil then return unpack(out, 1, i) end
    end
    return unpack(out, 1, n)
end
function VFile:lines()
    vcheck(self)
    return function() return self:read("*l") end
end

local function open_data(n, mode)
    local id = data_id(n)
    if not id then return nil, "only numeric file ids are allowed (script_data/<number>.dat)", 22 end
    if mode == nil then mode = "r" end
    if type(mode) ~= "string" or not MODES[mode] then return nil, "invalid mode", 22 end
    if cfg.scratch then return real_open(cfg.scratch .. "/" .. id .. ".dat", mode) end
    return vopen(id, mode)
end
local default_in, default_out
G.io = {
    open = open_data,
    lines = function(n)
        local f = n ~= nil and open_data(n, "r") or default_in
        if not f then error("io.lines: cannot open file", 2) end
        return function()
            local l = f:read("*l")
            if l == nil and n ~= nil then f:close() end
            return l
        end
    end,
    input = function(n)
        if n ~= nil then
            local f, err = open_data(n, "r")
            if not f then error(err, 2) end
            default_in = f
        end
        return default_in
    end,
    output = function(n)
        if n ~= nil then
            local f, err = open_data(n, "w")
            if not f then error(err, 2) end
            default_out = f
        end
        return default_out
    end,
    read = function(...) if default_in then return default_in:read(...) end return nil end,
    write = function(...)
        if default_out then return default_out:write(...) end
        if print_sink then print_sink(to_line(...)) end
        return true
    end,
    close = function(f) f = f or default_out; if f then return f:close() end end,
    type = function(f)
        if type(f) == "userdata" then return io_type(f) end
        if type(f) == "table" and getmetatable(f) == VFile then return f.open and "file" or "closed file" end
        return nil
    end,
    popen = denied("io.popen"),
}

local DATE_OK = "aAbBcdHIjmMpSUwWxXyYZ%"
G.os = {
    time = os_time, clock = os_clock, difftime = os_difftime,
    date = function(f, t)
        f = f == nil and "%c" or tostring(f)
        local body = f:gsub("^!", "")
        if body:sub(1, 2) == "*t" then return os_date(f, t) end
        local i = 1
        while true do
            local p = body:find("%", i, true)
            if not p then break end
            local c = body:sub(p + 1, p + 1)
            if c == "" or not DATE_OK:find(c, 1, true) then error("os.date: invalid format", 2) end
            i = p + 2
        end
        return os_date(f, t)
    end,
    execute = denied("os.execute"), exit = denied("os.exit"), getenv = denied("os.getenv"),
    remove = denied("os.remove"), rename = denied("os.rename"), setlocale = denied("os.setlocale"),
    tmpname = denied("os.tmpname"),
}
G.debug = {traceback = traceback}
G.package = {loaded = {}}
G.module, G.dofile, G.loadfile, G.load, G.python, G.newproxy = nil, nil, nil, nil, nil, nil
G.coroutine = nil       -- not among the libraries the tool offers (base, string, table, math, debug, io, os)
G.string.dump = nil
G.loadstring = function(s, name)
    if type(s) ~= "string" then error("bad argument #1 to 'loadstring' (string expected)", 2) end
    if s:byte(1) == 27 then return nil, "binary chunks are not allowed" end
    return real_loadstring(s, name)
end

local rand, randint, seed = host.rand, host.randint, host.seed
G.math.random = function(m, n)
    if m == nil then return rand() end
    m = floor(tonumber(m) or error("bad argument #1 to 'random' (number expected)", 2))
    if n == nil then
        if m < 1 then error("bad argument #1 to 'random' (interval is empty)", 2) end
        return randint(1, m)
    end
    n = floor(tonumber(n) or error("bad argument #2 to 'random' (number expected)", 2))
    if m > n then error("bad argument #2 to 'random' (interval is empty)", 2) end
    return randint(m, n)
end
G.math.randomseed = function(s) seed(tonumber(s) or 0) end

------------------------------------------------------------------------------------------------- require
local read_source = host.read_source
local current_dir = ""
local function require(name)
    local code, chunk, dir = read_source(tostring(name), current_dir)
    if not code then error("require: cannot open '" .. tostring(name) .. "'", 2) end
    local f, err = real_loadstring(code, chunk)
    if not f then error(err, 0) end
    local saved = current_dir
    current_dir = dir
    f()
    current_dir = saved
end

----------------------------------------------------------------------------------------------- engine API
local function wrap(name)
    local f = host[name]
    return function(...) return f(...) end
end
for _, name in pairs({"get_skill_lv", "get_card_id", "get_obj_data", "get_card_cost", "get_card_cost2", "get_opt_xy",
                      "get_deck_list", "get_key_stat2", "get_key_map2", "get_real_key_stat", "get_special_data",
                      "get_obj_attackarea", "get_attackarea", "get_obj_hitarea", "get_hitarea", "get_correction",
                      "get_version", "get_fflags", "get_aflags"}) do
    G[name] = wrap(name)
end
local host_data_delay, host_weather_delay = host.set_data_delay, host.set_weather_delay
local data_delay, weather_delay = 0, 300
local function set_data_delay(n)
    data_delay = floor(tonumber(n) or 0)
    if data_delay < 0 then data_delay = 0 end
    G.data_delay = data_delay
    host_data_delay(data_delay)
end
local function set_weather_delay(n)
    weather_delay = floor(tonumber(n) or 0)
    G.weather_delay = weather_delay
    host_weather_delay(weather_delay)
end
G.yield, G.wait, G.dash, G.dattack, G.command = yield, wait, dash, dattack, command
G.key_on, G.key_off, G.key_reset, G.key_event, G.key_event2 = key_on, key_off, key_reset, key_event, key_event2
G.set_key_delay, G.set_data_delay, G.set_weather_delay = set_key_delay, set_data_delay, set_weather_delay
G.create_thread, G.require = create_thread, require
G.get_key_stat = function(n)
    n = tonumber(n)
    return n and logical[floor(n)] or 0
end
G.get_key_map = function() return unpack(logical, 0, 9) end
for i, name in pairs({"ACT_UP", "ACT_DOWN", "ACT_LEFT", "ACT_RIGHT", "ACT_A", "ACT_B", "ACT_C", "ACT_D", "ACT_AB",
                      "ACT_BC", "ACT_DLEFT", "ACT_DRIGHT", "ACT_ULEFT", "ACT_URIGHT"}) do
    G[name] = i - 1
end
G.TAG_MY, G.TAG_ENEMY = 0, 1
G.key_delay, G.data_delay, G.weather_delay = 0, 0, 300

-------------------------------------------------------------------------------------------- frame stepping
local refresh = real_loadstring(cfg.refresh, "=refresh")()
local finished = false

local function begin()
    -- Assigning key_delay / data_delay / weather_delay has the effect of the set_* call (document.txt).
    if G.key_delay ~= key_delay then set_key_delay(G.key_delay) end
    if G.data_delay ~= data_delay then set_data_delay(G.data_delay) end
    if G.weather_delay ~= weather_delay then set_weather_delay(G.weather_delay) end
end

local function step(...)
    begin()
    refresh(...)
    if finished then return -1 end
    budget = BUDGET
    local i = 1
    while i <= #threads do
        local co = threads[i]
        local ok, err = co_resume(co)
        if not ok then
            finished = true
            return nil, traceback(co, tostring(err))
        end
        if co_status(co) == "dead" then
            if i == 1 then finished = true; break end    -- main() returned: the tool exits with it
            tremove(threads, i)
        else
            i = i + 1
        end
    end
    local mask = flush_keys()
    now = now + 1
    if finished then return -1 end
    return mask
end

local function start(main_script)
    spawn(function()
        require(main_script)
        local main = rawget(G, "main")
        if type(main) ~= "function" then error("the script defines no main()", 0) end
        return main()
    end)
end

return {step = step, start = start,
        keys = function() return unpack(logical, 0, 9) end,
        threads = function() return #threads end}
"""


def _deny_attribute(obj, name, is_setting):
    raise AttributeError("access to Python objects is not allowed from scripts")


def read_script_source(path):
    """Script bytes as Lua should see them: Shift-JIS as is; a UTF-8 BOM is dropped and UTF-16 is transcoded to
    Shift-JIS (the encoding the string literals of every other file use)."""
    return _lua_source(Path(path).read_bytes())


def _lua_source(data):
    """See read_script_source."""
    if data[:3] == b"\xef\xbb\xbf":
        return data[3:]
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16").encode("cp932", "replace")
    return data


class ScriptBundle:
    """th123ai_scripts.zip: index.json = [[entry, file name], ...] and the files under those ASCII entry names.
    A flat directory, looked up by the bytes a script writes in require()."""

    _shared: dict = {}

    def __init__(self, path=BUNDLE_PATH):
        import json
        import zipfile
        self.path = Path(path)
        self._zip = zipfile.ZipFile(self.path)
        self.names = {}
        self._keys = {}
        self._data = {}
        for entry, name in json.loads(self._zip.read("index.json").decode("utf8")):
            self.names[entry] = name
            for key in _name_keys(name):
                self._keys.setdefault(key, entry)

    @classmethod
    def shared(cls, path=BUNDLE_PATH):
        path = Path(path)
        if path not in cls._shared:
            cls._shared[path] = cls(path)
        return cls._shared[path]

    def entry(self, name):
        """Entry of a file given as text or as the bytes of a script, else None."""
        if isinstance(name, str):
            return next((self._keys[k] for k in sorted(_name_keys(name)) if k in self._keys), None)
        parts = [part for part in name.replace(b"\\", b"/").split(b"/") if part not in (b"", b".")]
        return self._keys.get(parts[0].lower()) if len(parts) == 1 else None

    def read(self, entry):
        data = self._data.get(entry)
        if data is None:
            data = self._data[entry] = self._zip.read(entry)
        return data


def _name_keys(name):
    """Byte spellings under which a script may refer to the on-disk file `name`. The files were extracted on a
    non-Japanese Windows, so a Shift-JIS name can sit on disk as its GBK misreading."""
    out = set()
    for enc in ("cp932", "gbk", "utf-8"):
        try:
            out.add(name.encode(enc).lower())
        except UnicodeError:
            pass
    return out


def default_script(character):
    """The tool's own script for a character: a bare name when the packed archive is there (the same content on
    every machine), else the file of the development checkout."""
    name = DEFAULT_SCRIPTS[int(character)]
    return Path(name) if BUNDLE_PATH.is_file() else SCRIPT_DIR / name


def _lua_module():
    """A Lua 5.1 runtime of lupa: PUC Lua 5.1 (the language of the tool) or, where a wheel lacks it, LuaJIT,
    which implements the same language version."""
    import importlib
    last = None
    for name in ("lua51", "luajit21", "luajit20"):
        try:
            return importlib.import_module("lupa." + name)
        except ImportError as exc:
            last = exc
    raise ImportError(f"no Lua 5.1 runtime in lupa ({last}); pip install lupa")


class ScriptAI:
    """One th123_ai script playing `side` (0 = P1, 1 = P2) of one match.

    step(frame) must be called once per game frame with the TRUE frame (the tool reads live memory); it returns
    the world keys (x, y, buttons) for the next frame: x -1 left / +1 right, y -1 up / +1 down, buttons as in
    protocol.Fighter.buttons. Create a new instance per match; rounds of a match run through the same instance,
    as they do in the tool.

    step(frame, ext) with the extension packet of that frame (protocol.Ext, info["ext"] of an environment
    created with ext=True) gives the script the game's real values where step(frame) has to estimate them.

    stage_number / bgm_number: what the script sees; None (the default) is the game's own value when an Ext is
    given and 0 otherwise.
    """

    def __init__(self, script, side=1, *, seed=None, stage_number=None, bgm_number=None, scratch_dir=None,
                 frame_table=None, print_sink=None, max_instructions=200_000_000, box_y_up=True,
                 button_mask=0):
        lua51 = _lua_module()                       # Lua 5.1, the language version of the tool
        self._lua_error = lua51.LuaError
        self.bundle = self._main = None
        if Path(script).is_file():
            self.script = Path(script).resolve()
            self.root = self.script.parent
        else:                                       # a bare name: a script of the packed archive
            bundle = ScriptBundle.shared() if BUNDLE_PATH.is_file() else None
            self._main = bundle.entry(Path(script).name) if bundle is not None else None
            if self._main is None or Path(script).parent != Path("."):
                raise FileNotFoundError(str(script))
            self.bundle, self.script, self.root = bundle, Path(bundle.names[self._main]), None
        if side not in (0, 1):
            raise ValueError("side")
        self.side = side
        self.stage_number = None if stage_number is None else int(stage_number)
        self.bgm_number = None if bgm_number is None else int(bgm_number)
        self.box_y_up = bool(box_y_up)
        self.button_mask = int(button_mask) & 63     # buttons that never reach the game (a dead key binding)
        self.rng = random.Random(seed)
        if frame_table is None:
            frame_table = FrameTable.shared() if FRAME_TABLE_PATH.is_file() else _NoTable()
        self.table = frame_table
        self.print_sink = print_sink
        self.frames = 0
        self.finished = False
        self.last_seq = None
        self.keys = (0, 0, 0)
        self._tracks = (_Track(), _Track())         # me, enemy
        self._objects = ([], [])                    # per frame: (mine, enemy) lists of (Object, uid, age)
        self._object_memory = {}
        self._next_uid = 1
        self._data_delay, self._data_delay_blank, self._enemy_history = 0, 0, deque(maxlen=64)
        self._weather_delay = 300
        self._frame = None
        self._real = None                           # (me, enemy) as _RealPlayer while the frame came with an Ext
        self.ext_frames = 0                         # frames stepped with an Ext
        self._dirs = {}
        scratch = None
        if scratch_dir is not None:
            scratch = Path(scratch_dir).resolve() / "script_data"
            scratch.mkdir(parents=True, exist_ok=True)
        self.scratch = scratch
        self.lua = lua51.LuaRuntime(encoding="latin-1", source_encoding="latin-1", unpack_returned_tuples=True,
                                    register_eval=False, register_builtins=False,
                                    attribute_filter=_deny_attribute)
        host = {name[6:]: getattr(self, name) for name in dir(self) if name.startswith("_host_")}
        if print_sink is None:
            del host["print"]
        params = ",".join(f"a{i}" for i in range(len(_GLOBALS)))
        body = " ".join(f"G.{n}=a{i}" for i, n in enumerate(_GLOBALS))
        cfg = dict(budget=max(int(max_instructions) // 1_000_000, 0) if max_instructions else 0,
                   refresh=f"local G=_G return function({params}) {body} end",
                   scratch=_native_path(scratch) if scratch else None)
        api = self.lua.execute("return function(...) " + _PRELUDE + " end")(
            self.lua.table_from(host), self.lua.table_from(cfg))
        self._step, self._start, self._keys = api["step"], api["start"], api["keys"]
        self._started = False

    # ------------------------------------------------------------------------------------------ stepping
    def step(self, frame: Frame, ext=None):
        """Advance the script by one game frame; returns (x, y, buttons) to send for the next frame.
        `ext`: the extension packet of this frame, if the game sends them (see the class docstring)."""
        if self.finished:
            self.last_seq = frame.seq
            return 0, 0, 0
        values = self._observe(frame, ext)
        try:
            if not self._started:
                self._started = True
                self._start(sorted(_name_keys(self.script.name))[0].decode("latin-1"))
            mask = self._step(*values)
        except self._lua_error as exc:
            mask = (None, str(exc))
        if isinstance(mask, tuple):                  # (nil, message and Lua traceback of the failed thread)
            self.finished = True
            self.keys = (0, 0, 0)
            raise ScriptError(_decode(mask[1]))
        self.frames += 1
        if mask < 0:                                 # main() returned: the tool would exit and release the keys
            self.finished = True
            self.keys = (0, 0, 0)
            return self.keys
        self.keys = (bool(mask & 8) - bool(mask & 4), bool(mask & 2) - bool(mask & 1),
                     (mask >> 4) & ~self.button_mask)
        return self.keys

    def key_states(self):
        """The script-side state of the ten keys (up, down, left, right, A, B, C, D, AB, BC)."""
        return tuple(int(v) for v in self._keys())

    # ------------------------------------------------------------------------------------- frame -> state
    def _observe(self, f, ext=None):
        if ext is not None and ext.seq != f.seq:
            raise ValueError(f"extension packet of frame {ext.seq} given with frame {f.seq}")
        side = self.side
        me, en = f.players[side], f.players[1 - side]
        tm, te = self._tracks
        consecutive = self.last_seq is not None and f.seq == self.last_seq + 1 and tm.prev is not None
        self.last_seq = f.seq
        self._frame = f
        prev_me, prev_en, prev_rows = tm.prev, te.prev, (tm.row, te.row)
        tm.advance(me, self.table, consecutive)
        te.advance(en, self.table, consecutive)
        tm.hit_now = te.hit_now = False
        if not consecutive:
            tm.hitstop = te.hitstop = 0
        else:
            self._hitstop(tm, te, me, en, prev_me, prev_rows[1])
            self._hitstop(te, tm, en, me, prev_en, prev_rows[0])
            for t in (tm, te):
                if not t.hit_now and t.hitstop > 0:
                    # Hitstop freezes the animation: it is over as soon as the pose advances again, and it has
                    # at least one frame left while it does not. The value on the frame of the hit is the full
                    # duration (checked against the tool: one more or one less agrees worse).
                    t.hitstop = 0 if t.advanced else max(t.hitstop - 1, 1)
        self._track_objects(f, consecutive)
        if ext is None:
            self._real = None
            return self._values(f, me, en, tm, te)
        seiran = f.weather == SEIRAN
        self._real = (_RealPlayer(ext.players[side], me, ext.objects[side], ext.object_totals[side], tm, seiran),
                      _RealPlayer(ext.players[1 - side], en, ext.objects[1 - side], ext.object_totals[1 - side],
                                  te, seiran))
        self.ext_frames += 1
        return self._real_values(f, ext, self._values(f, me, en, tm, te, _s32(self._real[1].e.frame)))

    def _real_values(self, f, ext, values):
        """The globals of this frame with every estimated one replaced by what the tool computes from `ext`."""
        v = dict(zip(_GLOBALS, values))
        rm, re_ = self._real
        me = rm.p
        obj_dis, obj_dis2 = _object_distances(me.x, re_.objects)
        cost = rm.cost(0)
        if f.weather == 2 and cost > 1:
            cost -= 1
        n_cards = sum(c != EMPTY_CARD for c in me.cards)
        v.update(
            my_spell=rm.spell, enemy_spell=re_.spell,
            my_limit=rm.e.combo_limit, enemy_limit=re_.e.combo_limit, my_rate=rm.rate, enemy_rate=re_.rate,
            obj_dis=obj_dis, obj_dis2=obj_dis2, my_obj_n=rm.total, enemy_obj_n=re_.total,
            my_frame=_s32(rm.e.frame), battle_time=_s32(ext.time),   # enemy_frame: _values, through the data delay
            is_card_use=bool(f.weather != SEIRAN and n_cards >= 1 and 1 <= cost <= rm.spell // 500),
            my_hitstop=rm.e.hitstop, enemy_hitstop=re_.e.hitstop,
            my_img=_s32(rm.e.image), enemy_img=_s32(re_.e.image),
            my_hitarea_n=_s8(rm.e.n_hurt), enemy_hitarea_n=_s8(re_.e.n_hurt),
            my_attackarea_n=_s8(rm.e.n_attack), enemy_attackarea_n=_s8(re_.e.n_attack),
            my_correction=_s8(rm.e.correction), enemy_correction=_s8(re_.e.correction),
            my_attack_power=rm.powers[0], enemy_attack_power=re_.powers[0],
            my_defense_power=rm.powers[1], enemy_defense_power=re_.powers[1],
            my_speed_power=rm.powers[2], enemy_speed_power=re_.powers[2],
            my_timestop=rm.e.time_stop, enemy_timestop=re_.e.time_stop,
            stage_number=_s8(ext.stage) if self.stage_number is None else self.stage_number,
            bgm_number=_s8(ext.bgm) if self.bgm_number is None else self.bgm_number,
            fflags=rm.e.frame_flags, aflags=rm.e.attack_flags, my_fflags=rm.e.frame_flags,
            enemy_fflags=re_.e.frame_flags, my_aflags=rm.e.attack_flags, enemy_aflags=re_.e.attack_flags,
        )
        return tuple(v[name] for name in _GLOBALS)

    def _hitstop(self, a, d, pa, pd, prev_a, prev_d_row):
        """Attacker `a` against defender `d`: when the defender has just entered a hit or guard state, both
        freeze for the hitstop the attacker's connecting pose carries in the game's frame data (attacker /
        defender, on hit / on block). A hit that no melee pose explains (a projectile) only marks the defender
        as frozen for this frame; the countdown above keeps it at >= 1 while the freeze lasts."""
        new_hit = pa.hits != prev_a.hits and pa.hits > 0
        if not (d.entered_stun or new_hit):
            return
        blocked = 150 <= pd.action < 180
        row = a.row
        if blocked:
            a.limit_shown = 0
        elif new_hit:
            a.limit_shown = pd.limit
            # Counter hit: the victim's previous pose had the "counter hit when struck" frame flag.
            a.correction = 32 if prev_d_row is not None and prev_d_row[R_FFLAGS] & FF_CH_ON_HIT else 0
            if pa.hits == 1:
                a.rate = 1.0
            if row is not None and row[R_PRORATION]:
                a.rate *= row[R_PRORATION] / 1000.0
        if pa.action >= 300 and row is not None and row[R_NBOX] & 0xFF:
            a.hitstop, d.hitstop = (row[R_BLOCK_P], row[R_BLOCK_E]) if blocked else (row[R_HIT_P], row[R_HIT_E])
            a.hit_now = d.hit_now = True
        elif d.entered_stun and not d.hit_now:
            d.hitstop = max(d.hitstop, 1)
            d.hit_now = True

    def _track_objects(self, f, consecutive):
        """Give the opponent's and our objects a stable id and an age by matching them to the previous frame
        (the frame has no object identity): nearest object of the same owner and box size within the distance
        it can have moved."""
        old = self._object_memory if consecutive else {}
        memory, mine, theirs = {}, [], []
        for o in f.objects:
            key = (o.owner, o.w, o.h)
            group = old.get(key)
            best = None
            if group:
                reach = (abs(o.vx) + abs(o.vy) + 12.0) * 1.5
                best_d = reach
                for i, (po, _uid, _age) in enumerate(group):
                    dist = abs(po.x - o.x) + abs(po.y - o.y)
                    if dist <= best_d:
                        best, best_d = i, dist
            if best is None:
                uid, age = self._next_uid, 0
                self._next_uid += 1
            else:
                _po, uid, age = group.pop(best)
                age += 1
            entry = (o, uid, age)
            memory.setdefault(key, []).append(entry)
            (mine if o.owner == self.side else theirs).append(entry)
        self._object_memory = memory
        self._objects = (mine, theirs)

    def _values(self, f, me, en, tm, te, enemy_frame_real=None):
        side = self.side
        dx = en.x - me.x
        right = dx > 0 or (dx == 0 and me.face >= 0)
        front, back = (3, 2) if right else (2, 3)
        u_front, d_front, u_back, d_back = (13, 11, 12, 10) if right else (12, 10, 13, 11)
        dis = math.floor(abs(dx))
        dis_y = math.floor(abs(me.y - en.y))
        dis2 = math.floor(math.sqrt(dis * dis + dis_y * dis_y))
        weather = f.weather
        if f.displayed_weather == AURORA and weather != NO_WEATHER and not 1000 - self._weather_delay > f.weather_counter:
            weather = AURORA                         # the aurora's real effect is not readable yet
        hidden = f.weather == SEIRAN
        my_n = sum(c != EMPTY_CARD for c in me.cards)
        en_n = sum(c != EMPTY_CARD for c in en.cards)
        my_card = -1 if hidden or me.cards[0] == EMPTY_CARD else me.cards[0]
        en_card = -1 if hidden or en.cards[0] == EMPTY_CARD else en.cards[0]
        is_card_use = my_card >= 0 and my_n >= self._cost(me, 0, cloudy=True)
        mine, theirs = self._objects
        obj_dis = obj_dis2 = 10000
        for o, _uid, _age in theirs:
            d = math.floor(abs(o.x - me.x))
            obj_dis2 = min(obj_dis2, d)
            if o.w > 0 and o.h > 0:
                obj_dis = min(obj_dis, d)
        enemy_frame = te.frame if enemy_frame_real is None else enemy_frame_real
        self._enemy_history.append((en.action, enemy_frame))
        enemy_act = en.action
        if self._data_delay:
            if self._data_delay_blank > 0:
                self._data_delay_blank -= 1
                enemy_act = enemy_frame = 0
            elif len(self._enemy_history) > self._data_delay:
                enemy_act, enemy_frame = self._enemy_history[-1 - self._data_delay]
            else:
                enemy_act = enemy_frame = 0
        mrow, erow = tm.row, te.row
        mff, maf = (mrow[R_FFLAGS] & 0xFFFFFFFF, mrow[R_AFLAGS] & 0xFFFFFFFF) if mrow else (0, 0)
        eff, eaf = (erow[R_FFLAGS] & 0xFFFFFFFF, erow[R_AFLAGS] & 0xFFFFFFFF) if erow else (0, 0)
        wins = (f.p1_wins, f.p2_wins)
        return (
            front, back, u_front, d_front, u_back, d_back, dis, dis, dis_y, dis2,
            me.action, enemy_act, weather, f.displayed_weather, f.weather_counter, me.character, en.character,
            me.hp, en.hp, me.spirit, en.spirit, me.max_spirit, en.max_spirit, me.spirit_regen_delay,
            en.spirit_regen_delay,
            0 if hidden else my_n * 500, 0 if hidden else en_n * 500,
            me.hits, en.hits, me.damage, en.damage, tm.limit_shown, te.limit_shown, tm.rate, te.rate,
            me.x, en.x, me.y, en.y, obj_dis, obj_dis2, len(mine), len(theirs), my_card, en_card,
            me.air, en.air, tm.frame, enemy_frame, f.seq, is_card_use, me.face, en.face,
            dx * me.face >= 0, tm.hitstop, te.hitstop, me.vx, en.vx, me.vy, en.vy,
            mrow[R_IMAGE] if mrow else 0, erow[R_IMAGE] if erow else 0,
            mrow[R_NBOX] >> 8 if mrow else 0, erow[R_NBOX] >> 8 if erow else 0,
            mrow[R_NBOX] & 0xFF if mrow else 0, erow[R_NBOX] & 0xFF if erow else 0,
            tm.correction, te.correction, False, True, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0,
            self.stage_number or 0, self.bgm_number or 0, mff, maf, mff, eff, maf, eaf,
            wins[side], wins[1 - side], me.sequence, en.sequence,
        )

    def _cost(self, p, num, cloudy):
        """Cost of the player's num-th card in cards (system and skill cards 1, spell cards 1..5); cloudy
        weather (2) makes spell cards one cheaper."""
        cost = card_cost(p.character, p.cards[num])
        if cloudy and self._frame.weather == 2 and cost > 1:
            cost -= 1
        return cost

    # ------------------------------------------------------------------------------ engine API (host side)
    def _player(self, player):
        f = self._frame
        return f.players[self.side if not player else 1 - self.side]

    def _track(self, player):
        return self._tracks[1 if player else 0]

    def _host_print(self, text):
        self.print_sink(_decode(text))

    def _host_rand(self):
        return self.rng.random()

    def _host_randint(self, a, b):
        return self.rng.randint(int(a), int(b))

    def _host_seed(self, s):
        self.rng.seed(int(s))

    def _host_read_source(self, name, current_dir):
        name = self._substitute(name.encode("latin-1"))
        if self.bundle is not None:
            entry = self.bundle.entry(name)
            if entry is None:
                return None
            shown = sorted(_name_keys(self.bundle.names[entry]))[0].decode("latin-1")
            return _lua_source(self.bundle.read(entry)).decode("latin-1"), "@" + shown, ""
        path = self._resolve(name, current_dir.encode("latin-1"))
        if path is None:
            return None
        rel = path.relative_to(self.root)
        chunk = "@" + str(rel).replace("\\", "/").encode("cp932", "replace").decode("latin-1")
        directory = str(rel.parent).replace("\\", "/") if rel.parent != Path(".") else ""
        return read_script_source(path).decode("latin-1"), chunk, directory.encode("utf-8").decode("latin-1")

    def _substitute(self, name):
        """%c1 / %c2 / %C1 / %C2 in a required name: own and opponent character (document.txt)."""
        f = self._frame
        if f is not None and b"%" in name:
            mine, theirs = f.players[self.side].character, f.players[1 - self.side].character
            for token, table, who in ((b"%c1", CHAR_NAMES, mine), (b"%c2", CHAR_NAMES, theirs),
                                      (b"%C1", CHAR_NAMES_JP, mine), (b"%C2", CHAR_NAMES_JP, theirs)):
                if token in name:
                    name = name.replace(token, table[who].encode("cp932"))
        return name

    def _resolve(self, name, current_dir):
        """Find a required file by the bytes the script wrote, inside the script directory only."""
        parts = [p for p in name.replace(b"\\", b"/").split(b"/") if p not in (b"", b".")]
        if not parts or b".." in parts or b":" in name:
            return None
        starts = [self.root]
        if current_dir:
            starts.insert(0, self.root / current_dir.decode("utf-8", "replace"))
        for start in starts:
            path = start
            for part in parts:
                path = self._dir_index(path).get(part.lower()) if path is not None and path.is_dir() else None
                if path is None:
                    break
            if path is not None and path.is_file():
                resolved = path.resolve()
                if self.root == resolved or self.root in resolved.parents:
                    return resolved
        return None

    def _dir_index(self, directory):
        index = self._dirs.get(directory)
        if index is None:
            index = self._dirs[directory] = {}
            for p in directory.iterdir():
                for key in _name_keys(p.name):
                    index.setdefault(key, p)
        return index

    def _host_get_skill_lv(self, player=0, skill=0):
        """Level of skill id 0..14 (card id - 100): defaults start at 0, others at -1; using a skill card
        raises its skill and removes the other skills of that input (tracked from the hands we see)."""
        skill = _int(skill)
        if self._real is not None:
            return _s8(self._real[1 if player else 0].e.skills[skill]) if 0 <= skill < 15 else -1
        levels = self._track(player).levels
        return levels[skill] if levels is not None and 0 <= skill < 15 else -1

    def _host_get_card_id(self, player=0, num=0):
        num = _int(num)
        if not 0 <= num <= 4 or self._frame.weather == SEIRAN:
            return -1
        card = self._player(player).cards[num]
        return -1 if card == EMPTY_CARD else card

    def _host_get_card_cost(self, player=0, num=0, cloudy=False):
        num = _int(num)
        p = self._player(player)
        if not 0 <= num <= 4 or self._frame.weather == SEIRAN or p.cards[num] == EMPTY_CARD:
            return -1
        if self._real is not None:
            cost = self._real[1 if player else 0].cost(num)
            return cost - 1 if cloudy and self._frame.weather == 2 and cost > 1 else cost
        return self._cost(p, num, cloudy)

    def _host_get_card_cost2(self, player=0, num=0):
        return self._host_get_card_cost(player, num, True)

    def _host_get_obj_data(self, player=0, num=0):
        """id, x, y, hp, image, frame, x speed, y speed, unique id, attack boxes, hurt boxes, fflags, aflags.
        The frame carries position, speed and the size of the first attack box only: id and image are -1, hp
        0, frame is the number of frames we have tracked the object, the unique id is ours."""
        num = _int(num)
        if self._real is not None:
            objs = self._real[1 if player else 0].objects
            return objs[num].data() if 0 <= num < len(objs) else None
        objs = self._objects[1 if player else 0]
        if not 0 <= num < len(objs):
            return None
        o, uid, age = objs[num]
        live = o.w > 0 and o.h > 0
        return (-1, o.x, o.y, 0, -1, age, o.vx, o.vy, uid, int(live), 0, 0, (0x400000 if o.graze else 0))

    def _real_object_box(self, player, num, n, attack):
        objs = self._real[1 if player else 0].objects
        num, n = _int(num), _int(n)
        if not 0 <= num < len(objs):
            return None
        boxes = objs[num].attack if attack else objs[num].hurt
        return self._box(*boxes[n]) if 0 <= n < len(boxes) else None

    def _host_get_obj_attackarea(self, player=0, num=0, n=0):
        if self._real is not None:
            return self._real_object_box(player, num, n, True)
        objs = self._objects[1 if player else 0]
        num = _int(num)
        if not 0 <= num < len(objs) or _int(n) != 0:
            return None
        o = objs[num][0]
        if not (o.w > 0 and o.h > 0):
            return None
        # Only the size of the box is known: it is centred on the object.
        return self._box(o.x - o.w / 2, -(o.y + o.h / 2), o.x + o.w / 2, -(o.y - o.h / 2))

    def _host_get_obj_hitarea(self, player=0, num=0, n=0):
        if self._real is not None:
            return self._real_object_box(player, num, n, False)
        return None

    def _host_get_opt_xy(self, player=0, num=0):
        if self._real is not None:
            return self._real[1 if player else 0].option(_int(num))
        return None

    def _box(self, left, top, right, bottom):
        """The game keeps boxes with y growing downwards (top < bottom, -152 is above the feet). Scripts use
        the values with `y` (growing upwards), so by default the port returns top = height of the upper edge."""
        return (left, -top, right, -bottom) if self.box_y_up else (left, top, right, bottom)

    def _areas(self, player, attack):
        p, t = self._player(player), self._track(player)
        hurt, atk = self.table.boxes(p.character, t.row)
        return p, (atk if attack else hurt)

    def _area(self, player, n, attack):
        if self._real is not None:
            r = self._real[1 if player else 0]
            boxes, n = (r.attack if attack else r.hurt), _int(n)
            return self._box(*boxes[n]) if 0 <= n < len(boxes) else None
        p, boxes = self._areas(player, attack)
        n = _int(n)
        if not 0 <= n < len(boxes):
            return None
        left, top, right, bottom = boxes[n]
        if p.face >= 0:
            wl, wr = p.x + left, p.x + right
        else:
            wl, wr = p.x - right, p.x - left
        return self._box(int(wl), int(top - p.y), int(wr), int(bottom - p.y))

    def _host_get_hitarea(self, player=0, n=0):
        return self._area(player, n, False)

    def _host_get_attackarea(self, player=0, n=0):
        return self._area(player, n, True)

    def _host_get_fflags(self, player=0, flag=0):
        if self._real is not None:
            return bool(self._real[1 if player else 0].e.frame_flags & _int(flag) & 0xFFFFFFFF)
        row = self._track(player).row
        return bool(row is not None and row[R_FFLAGS] & _int(flag) & 0xFFFFFFFF)

    def _host_get_aflags(self, player=0, flag=0):
        if self._real is not None:
            return bool(self._real[1 if player else 0].e.attack_flags & _int(flag) & 0xFFFFFFFF)
        row = self._track(player).row
        return bool(row is not None and row[R_AFLAGS] & _int(flag) & 0xFFFFFFFF)

    def _host_get_correction(self, player=0, flag=0):
        if self._real is not None:
            return bool(_s8(self._real[1 if player else 0].e.correction) & _int(flag))
        return bool(self._track(player).correction & _int(flag))

    # get_special_data: which character owns each value, and the system card whose uses we can count.
    _SPECIAL_OWNER = {0: 2, 1: 2, 2: 0, 3: 5, 5: 1, 6: 4, 7: 10, 8: 0, 10: 14, 11: 10, 12: 10, 13: 4, 14: 4,
                      15: 9, 16: 10, 24: 15, 25: 15, 26: 10, 27: 4}
    _SPECIAL_CARD = {17: 18, 18: 4, 19: 10, 20: 5}

    def _host_get_special_data(self, player=0, n=0):
        """Character-specific timers are not in our frames: 0 (inactive) for the character that owns the value,
        -1 for everyone else as in the tool. The stacking system cards (control rod 17, substitute doll 18,
        tengu fan 19, grimoire 20) are counted from the card uses we see."""
        n = _int(n)
        if self._real is not None:
            # As the tool: values 0..28 of players 0 / 1; the Sword of Rapture timer (9) is kept by the victim.
            if player not in (0, 1) or not 0 <= n <= 28:
                return -1
            who = 1 if player else 0
            return self._real[1 - who if n == 9 else who].special(n)
        if not 0 <= n <= 27:
            return -1
        owner = self._SPECIAL_OWNER.get(n)
        if owner is not None:
            return 0 if self._player(player).character == owner else -1
        card = self._SPECIAL_CARD.get(n)
        if card is not None:
            return self._track(player).used[card]
        return 0

    def _host_get_key_stat2(self, player=0, n=0):
        n = _int(n)
        if self._real is not None:
            return self._real[1 if player else 0].held[n] if 0 <= n <= 9 else -1
        return self._track(player).hold[n] if 0 <= n <= 9 else 0

    def _host_get_key_map2(self, player=0):
        if self._real is not None:
            return tuple(self._real[1 if player else 0].held)
        return tuple(self._track(player).hold)

    def _host_get_real_key_stat(self, vk=0):
        return 0                                     # no keyboard: nothing is ever pressed

    def _host_get_deck_list(self, player=0):
        return None                                  # "not supported in Hisoutensoku" (document.txt)

    def _host_get_version(self):
        return "ver0.86a"

    def _host_set_data_delay(self, n):
        self._data_delay = self._data_delay_blank = max(0, min(_int(n), 60))

    def _host_set_weather_delay(self, n):
        self._weather_delay = _int(n)


def _native_path(path):
    """A directory path as the bytes the C runtime of the Lua library opens files with."""
    import locale
    import os
    text = str(path).replace("\\", "/")
    encoding = "mbcs" if os.name == "nt" else (locale.getpreferredencoding(False) or "utf-8")
    try:
        return text.encode(encoding).decode("latin-1")
    except UnicodeError:
        raise ValueError(f"scratch directory is not representable in the system code page: {text}") from None


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return 0


def _decode(text):
    try:
        return text.encode("latin-1").decode("cp932", "replace")
    except UnicodeError:
        return text


_PROBED = {}


def script_com_predictor(character, seed=None, *, require_table=True, **options):
    """The scripted stand-in for the built-in COM of `character` as player 2 of one match: (predict, None), or
    (None, reason) when that character's script cannot be used here (lupa or the data files missing, a script
    that fails while loading); the caller then plays the built-in COM. Each character is tried once per process
    by loading its script on a synthetic first frame."""
    character = int(character)
    if character not in _PROBED:
        reason = None
        try:
            if require_table and not FRAME_TABLE_PATH.is_file():
                raise FileNotFoundError(f"{FRAME_TABLE_PATH.name} is missing")
            from .protocol import Fighter
            first = Frame(1, NO_WEATHER, (Fighter(x=480.0, face=1, character=(character + 1) % 20),
                                          Fighter(x=800.0, face=-1, character=character)),
                          displayed_weather=NO_WEATHER)
            ScriptAI(default_script(character), 1, seed=0, **options).step(first)
        except Exception as exc:  # noqa: BLE001 - any failure means "no script for this character here"
            reason = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"[:300]
        _PROBED[character] = reason
    if _PROBED[character] is not None:
        return None, _PROBED[character]
    return make_script_predictor(default_script(character), 1, on_error="restart", seed=seed, **options), None


_DIR_INDEX = {(0, 0): 0, (-1, 1): 1, (0, 1): 2, (1, 1): 3, (-1, 0): 4, (1, 0): 5, (-1, -1): 6, (0, -1): 7, (1, -1): 8}


def make_script_predictor(script_path=None, side=None, *, on_error="raise", **options):
    """A predictor with the calling convention of policy.make_predictor: predict(frame, side, state) ->
    (action, state), action = (direction 0..8, buttons 0..63, intent 0, hold index 0), i.e. exactly one frame
    of raw world input for Macro.tick. Differences from a model predictor:

      * `frame` must be the TRUE current frame (info["critic"]), not the delayed fair view;
      * the script state belongs to the match, not the round: passing state=None on a later frame of the same
        match (as callers do at round starts) continues the running script, a frame counter that restarts
        (a new match) starts a fresh one;
      * `script_path=None` picks the tool's own script for the character found in the first frame;
      * predict(frame, side, state, ext) passes the extension packet of that frame on to ScriptAI.step
        (real values instead of estimates); predict.ext_frames counts the frames that had one.

    on_error: "raise" (ScriptError propagates), "restart" (reload the script, as F12 does in the tool) or
    "stop" (neutral inputs for the rest of the match). predict.errors collects the messages."""
    if on_error not in ("raise", "restart", "stop"):
        raise ValueError("on_error")
    live = {}

    def new(frame, s):
        script = script_path if script_path is not None else default_script(frame.players[s].character)
        return ScriptAI(script, s, **options)

    def predict(frame, side_=None, state=None, ext=None):
        s = side if side_ is None else side_
        if s is None:
            raise ValueError("side")
        ai = state if state is not None else live.get(s)
        if ai is None or ai.side != s or ai.last_seq is None or frame.seq != ai.last_seq + 1:
            ai = new(frame, s)
        live[s] = ai
        predict.ai = ai
        if ext is not None:
            predict.ext_frames += 1
        try:
            kx, ky, buttons = ai.step(frame, ext)
        except ScriptError as exc:
            predict.errors.append(str(exc))
            if on_error == "raise":
                raise
            kx = ky = buttons = 0
            if on_error == "restart":
                fresh = new(frame, s)
                fresh.last_seq = frame.seq
                ai = live[s] = fresh
        return (_DIR_INDEX[(kx, ky)], buttons, 0, 0), ai

    predict.errors = []
    predict.ext_frames = 0
    predict.ai = None
    predict.is_script = True
    predict.script = script_path
    predict.character = None
    predict.delay = predict.delay_min = 0
    predict.input_delay = 0
    predict.hold_durations = (1,)
    predict.interruptible = False
    predict.v8_mode = False
    predict.expose_opp_cards = True
    return predict
