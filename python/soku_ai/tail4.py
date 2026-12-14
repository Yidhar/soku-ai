"""Tail4_v2 and Tail4_v14: four independent character-specific fighter inputs per side from ExtFighter.tail (+0x890).

Slot 0 is the main mechanism indicator except for Reisen (third timer).
Slot 1/2 are mechanism-specific clipped timers or a presence flag; slot 3 is the counter or variant.
No raw padding read; every offset is verified against SokuLib CharacterManager.hpp / Player.hpp (1.10a).

V14 (`tail4_v14`) extends `tail4_v2` (14 characters, untouched for V13 compat) to 19 characters (all except
Komachi `12`, whose souls live in `persistent_pe`) using binary-verified `th123.exe` (1.10a) + SokuLib offsets:
  - Sakuya    (2): +s3 0x894 i16/300 (Special Stopwatch cid=209)
  - Alice     (3): +s1 0x890 i16/3 (Seeker Wire/Doll SP charges), +s2 0x8BC u8/1 (Hourai/SP active launch)
  - Patchouli (4): +s3 0x8A2 i16/360 (Jellyfish Princess cid=206)
  - Youmu     (5): +s0 0x8D1 u8/1 (half-phantom busy/attacking; s3 still gated on s1>0)
  - Remilia   (6): s1 0x890 i16/600 (milleniumVampireTime)
  - Yuyuko    (7): s3 0x8A0 i16/4 (resurrectionButterfliesUsed)
  - Suika     (9): +s2 0x890 i16/600 (Oni Binding cid=204)
  - Aya      (11): +s2 0x892 i16/450 (Tengu Newspaper cid=207 2.0x speed buff; NEVER read uninit +0x897)
  - Iku      (13): +s2 0x89E i16/600 (Veils Like Time cid=208 guard-cancel install)
  - Cirno    (16): s1 0x890 i32/180 (Freeze Atmosphere cid=210)
  - Meiling  (17): s1 0x890 i32/720 (Tiger Power cid=109 / Inner Power cid=211)
  - Utsuho   (18): s1 visor_live(objects 18|863 im 368..376), s2 0x8A4 i32/255 (Abyss Nova; NEVER read Story +0x8A0)
  - Suwako   (19): s0 0x898 i32/4 (Mishaguji cond), s1 0x8A0 i32/540, s2 0x8A4 i32/120 (Mishaguji buff), s3 0x894 i32/3
"""
from __future__ import annotations

import math
from struct import unpack_from

import numpy as np

BASE = 0x890
WIDTH = 4
SCHEMA = "tail4_v2"
SCHEMA_V14 = "tail4_v14"
SLOTS = ("state_or_timer3", "primary", "secondary", "variant_or_stack")

# (slot, absolute player offset, normalization denominator, struct format char)
FIELDS = {
    0: ((1, 0x8B4, 900, "h"), (3, 0x8B6, 7, "h")),
    1: ((1, 0x892, 600, "h"),),
    2: ((1, 0x890, 300, "h"), (2, 0x892, 300, "h")),
    3: ((3, 0x892, 4, "h"),),
    4: ((1, 0x890, 1200, "h"), (2, 0x8A0, 720, "h")),
    5: ((1, 0x8D6, 600, "h"), (2, 0x8D4, 300, "h"), (3, 0x8D8, 1, "B")),
    8: ((3, 0x8A8, 2, "h"),),
    9: ((1, 0x892, 480, "h"),),
    10: ((0, 0x8B2, 420, "h"), (1, 0x898, 3, "h"), (2, 0x89A, 3, "h"), (3, 0x8A0, 3, "i")),
    11: ((1, 0x894, 300, "h"),),
    13: ((1, 0x89C, 900, "h"),),
    14: ((1, 0x924, 900, "h"), (2, 0x91A, 510, "h"), (3, 0x920, 4, "h")),
    15: ((1, 0x89C, 510, "i"), (2, 0x8A0, 390, "i")),
    19: ((1, 0x8A0, 540, "h"), (3, 0x894, 3, "h")),
}
assert len(FIELDS) == 14 and all(len(set(v[0] for v in f)) == len(f) for f in FIELDS.values())

FIELDS_V14 = {
    **FIELDS,
    2:  ((1, 0x890, 300, "h"), (2, 0x892, 300, "h"), (3, 0x894, 300, "h")),                 # Sakuya: +Special Stopwatch
    3:  ((1, 0x890, 3, "h"), (2, 0x8BC, 1, "B"), (3, 0x892, 4, "h")),                       # Alice: +Seeker/SP, +Hourai launch
    4:  ((1, 0x890, 1200, "h"), (2, 0x8A0, 720, "h"), (3, 0x8A2, 360, "h")),                # Patchouli: +Jellyfish Princess
    5:  ((0, 0x8D1, 1, "B"), (1, 0x8D6, 600, "h"), (2, 0x8D4, 300, "h"), (3, 0x8D8, 1, "B")),  # Youmu: +phantom busy
    6:  ((1, 0x890, 600, "h"),),                                                            # Remilia: Millennium Vampire
    7:  ((3, 0x8A0, 4, "h"),),                                                              # Yuyuko: Resurrection Butterfly
    9:  ((1, 0x892, 480, "h"), (2, 0x890, 600, "h")),                                       # Suika: +Oni Binding
    11: ((1, 0x894, 300, "h"), (2, 0x892, 450, "h")),                                       # Aya: +Tengu Newspaper 2x speed
    13: ((1, 0x89C, 900, "h"), (2, 0x89E, 600, "h")),                                       # Iku: +Veils Like Time
    16: ((1, 0x890, 180, "i"),),                                                            # Cirno: Freeze Atmosphere
    17: ((1, 0x890, 720, "i"),),                                                            # Meiling: Tiger/Inner Power
    18: ((2, 0x8A4, 255, "i"),),                                                            # Utsuho: s1=visor_live, s2=Abyss Nova
    19: ((0, 0x898, 4, "i"), (1, 0x8A0, 540, "i"), (2, 0x8A4, 120, "i"), (3, 0x894, 3, "i")),  # Suwako: +Mishaguji cond/buff
}
assert len(FIELDS_V14) == 19 and all(len(set(v[0] for v in f)) == len(f) for f in FIELDS_V14.values())

_SCHEMAS = {SCHEMA: FIELDS, SCHEMA_V14: FIELDS_V14}
_ITEM_SIZE = {"B": 1, "h": 2, "i": 4}


def _fields_for(schema: str):
    if schema not in _SCHEMAS:
        raise ValueError(f"unknown tail4 schema {schema!r}; expected one of {tuple(_SCHEMAS)}")
    return _SCHEMAS[schema]


# 0x8B8 is not used as "mine present"; use the observed carrier itself, never outside observation lag.
def mine_live(objects) -> bool:
    return any(o.active and o.action == 817 and (o.image & 65535) == 196 and o.n_attack == 0 for o in objects)


# Utsuho Nuclear Heat Visor (cid=213, act=613 -> obj 18|863 animated ring im=368..376, both active & dormant).
def visor_live(objects) -> bool:
    return any(o.active and o.action == 863 and 368 <= (o.image & 65535) <= 376 for o in objects)


def live(ch, player, objects=(), schema: str = SCHEMA) -> list[float]:
    fields_map = _fields_for(schema)
    out = [0.0, 0.0, 0.0, 0.0]
    if ch not in fields_map or player is None or not 0 < player.tail_len <= min(160, len(player.tail)):
        return out
    for slot, addr, cap, ty in fields_map[ch]:
        i = addr - BASE
        if i + _ITEM_SIZE[ty] > player.tail_len:
            continue
        v = unpack_from("<" + ty, player.tail, i)[0]
        if ch == 10 and slot == 3 and not 0 <= v <= 3:
            f = unpack_from("<f", player.tail, i)[0]
            v = int(f) if math.isfinite(f) and 0 <= f < 4 else 0
        if ch == 5 and slot == 3:
            v = int(v == 1)
        out[slot] = min(max(v, 0), cap) / cap
    if schema == SCHEMA_V14:
        if ch == 0:
            out[0] = float(out[1] > 0)
            if not out[0]:
                out[3] = 0.0
            out[2] = float(mine_live(objects))
        elif ch == 5:
            # s0 holds +0x8D1 half-phantom busy flag; s3 clone variant still gated on s1 > 0
            if out[1] <= 0.0:
                out[3] = 0.0
        elif ch == 18:
            out[1] = float(visor_live(objects))
            out[0] = float(any(out[1:]))
        elif ch not in (10, 19):
            out[0] = float(any(out[1:]))
        return out
    if ch in (0, 5):
        out[0] = float(out[1] > 0)
        if not out[0]:
            out[3] = 0.0
    elif ch == 19:
        code = round(3 * out[3])
        out[0] = float(out[1] > 0)
        out[2] = float(bool(code & 2))
        out[3] = float(bool(code & 1))
    elif ch != 10:
        out[0] = float(any(out[1:]))
    if ch == 0:
        out[2] = float(mine_live(objects))
    return out


def live_v14(ch, player, objects=()) -> list[float]:
    return live(ch, player, objects=objects, schema=SCHEMA_V14)


def decode(chars, raw, lengths, ok, mine=None, schema: str = SCHEMA, visor=None):
    fields_map = _fields_for(schema)
    chars = np.asarray(chars)
    dims = chars.shape
    lengths, raw, ok = np.asarray(lengths), np.asarray(raw, dtype=np.uint8), np.asarray(ok, bool)
    if raw.shape != dims + (160,) or lengths.shape != dims or ok.shape != dims:
        raise ValueError("Tail4 layout mismatch")
    valid = (ok & (lengths > 0) & (lengths <= 160)).reshape(-1)
    chars_flat = chars.reshape(-1)
    len_flat = lengths.reshape(-1)
    result = np.zeros((chars.size, 4), np.float32)
    flat = raw.reshape(-1, 160)
    mine_flat = None if mine is None else np.asarray(mine, bool).reshape(-1)
    visor_flat = None if visor is None else np.asarray(visor, bool).reshape(-1)
    for ch, fields in fields_map.items():
        rows = np.flatnonzero(valid & (chars_flat == ch))
        if not len(rows):
            continue
        lim = len_flat[rows]
        for slot, addr, cap, ty in fields:
            i = addr - BASE
            n = np.dtype("<" + ty).itemsize
            b = np.ascontiguousarray(flat[rows, i:i + n])
            v = b.view("<" + ty).ravel()
            if ch == 10 and slot == 3:
                f = b.view("<f4").ravel()
                f = np.where(np.isfinite(f) & (f >= 0) & (f < 4), f, 0)
                v = np.where((v >= 0) & (v <= 3), v, np.trunc(f))
            if ch == 5 and slot == 3:
                v = v == 1
            result[rows, slot] = np.clip(np.where(lim >= i + n, v, 0).astype(np.float64), 0, cap) / cap
        if schema == SCHEMA_V14:
            if ch == 0:
                result[rows, 0] = result[rows, 1] > 0
                result[rows, 3] *= result[rows, 0]
                if mine_flat is not None:
                    result[rows, 2] = mine_flat[rows]
            elif ch == 5:
                result[rows, 3] *= (result[rows, 1] > 0)
            elif ch == 18:
                if visor_flat is not None:
                    result[rows, 1] = visor_flat[rows]
                result[rows, 0] = (result[rows, 1:] > 0).any(axis=1)
            elif ch not in (10, 19):
                result[rows, 0] = (result[rows, 1:] > 0).any(axis=1)
        else:
            if ch in (0, 5):
                result[rows, 0] = result[rows, 1] > 0
                result[rows, 3] *= result[rows, 0]
            elif ch == 19:
                code = np.rint(result[rows, 3] * 3).astype(np.uint8)
                result[rows, 0] = result[rows, 1] > 0
                result[rows, 2] = (code & 2) != 0
                result[rows, 3] = (code & 1) != 0
            elif ch != 10:
                result[rows, 0] = (result[rows, 1:] > 0).any(axis=1)
            if ch == 0 and mine_flat is not None:
                result[rows, 2] = mine_flat[rows]
    return result.reshape(*dims, 4)


def decode_v14(chars, raw, lengths, ok, mine=None, visor=None):
    return decode(chars, raw, lengths, ok, mine=mine, schema=SCHEMA_V14, visor=visor)


def from_block(block, frames, sides, ok, schema: str = SCHEMA):
    x = block.x
    chars = block.cache.p_i8[frames, sides, 1]
    mine = np.zeros(chars.shape, bool)
    sel = np.flatnonzero((chars == 0) & ok)
    if len(sel):
        g, s = frames[sel], sides[sel]
        start = x.obj_start[g, s].astype(np.int64)
        count = x.obj_count[g, s].astype(np.int64)
        owners = np.repeat(np.arange(len(sel)), count)
        j = start[owners] + np.arange(len(owners)) - (np.cumsum(count) - count)[owners]
        matches = (x.o_active[j] != 0) & (x.o_action[j] == 817) & ((x.o_image[j] & 65535) == 196) & (x.o_n_attack[j] == 0)
        mine[sel[owners[matches]]] = True
    visor = None
    if schema == SCHEMA_V14:
        visor = np.zeros(chars.shape, bool)
        sel18 = np.flatnonzero((chars == 18) & ok)
        if len(sel18):
            g, s = frames[sel18], sides[sel18]
            start = x.obj_start[g, s].astype(np.int64)
            count = x.obj_count[g, s].astype(np.int64)
            owners = np.repeat(np.arange(len(sel18)), count)
            j = start[owners] + np.arange(len(owners)) - (np.cumsum(count) - count)[owners]
            im = x.o_image[j] & 65535
            matches = (x.o_active[j] != 0) & (x.o_action[j] == 863) & (im >= 368) & (im <= 376)
            visor[sel18[owners[matches]]] = True
    return decode(chars, x.p_tail[frames, sides], x.p_tail_len[frames, sides], ok, mine, schema=schema, visor=visor)


def from_block_v14(block, frames, sides, ok):
    return from_block(block, frames, sides, ok, schema=SCHEMA_V14)


def compact(block, schema: str = SCHEMA):
    out = np.empty((block.n_frames, 2, 4), np.float32)
    for i in range(0, len(out), 32768):
        frames = np.arange(i, min(i + 32768, len(out)))
        for side in range(2):
            out[frames, side] = from_block(block, frames, np.full(len(frames), side), block.x.ok[frames], schema=schema)
    return out


def compact_v14(block):
    return compact(block, schema=SCHEMA_V14)
