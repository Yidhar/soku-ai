"""Build V14 dense lookup tables (python/soku_ai/tables_v14.npz + tables_v14_cards.json) from local package data.

  python tools/build_tables_v14.py

Purely derived from local files (no game install needed):
  - python/soku_ai/tables_v13_cards.json  (482 real cards: 21 system, 243 skill, 218 spell; Card 12 cost = 0)
  - python/soku_ai/game_knowledge_v2.npz  (.pat actions & poses: 400+cid ground + 450+cid air -> 218/218 spells!)

Produces:
  - CARD_SEM_V14 [483, 62] float32 (row 0 = padding):
      0..2   type_system, type_skill, type_spell
      3..13  11 restored CARD_SEM cols (slot0..4, variant0..2, sys_permanent, sys_usable_in_guard, sys_invincible)
      14..20 7 split system-card buckets (escape_wu, guard_cancel, shield_armor, mobility_cancel, buff_heal,
             weather_toggle, offense_trap) covering 21/21 system cards
      21..35 15 spell .pat features auto-populated from game_knowledge_v2.npz (has_air_act, startup [unified
             pre-flash startup / 60 across all 218 spells], active, recovery, damage, spirit_dmg, reach_fwd,
             reach_up, reach_down, ff_invul_startup, ff_postflash_invul [seq==0 post-contiguous-flash invul/parry/gp],
             ff_armor [seq==0], has_attack, af_grazable, af_guard)
      36..39 4 spell usage category indicators:
             is_reversal_spell (seq==0 invul/armor/post-flash invul+parry+gp), is_buff_spell (verified Touhou 12.3
             buff/install/time-stop/shield/heal/utility spells), is_projectile_spell, is_melee_spell
      40..60 21 orthogonal system-card identity one-hots (sys_id_0..sys_id_20; 1 for matching system card, 0 otherwise)
      61     is_counter_spell (verified true hit-triggered counter/parry spells: Youmu 5|208 Rokkon)
  - CARD_META_V14 [483, 11] int16:
      [slot, variant, cost, card_kind, usable_in_guard, invincible, has_air_act, is_permanent, is_reversal,
       has_ground_act, is_counter]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "python" / "soku_ai"
sys.path.insert(0, str(HERE.parent / "python"))

from soku_ai.game_knowledge import ACTION_DESC_NAMES, P_AFLAGS, P_ATK, P_DUR, P_FFLAGS  # noqa: E402

SYS_BUCKETS = (
    "escape_wu",
    "guard_cancel",
    "shield_armor",
    "mobility_cancel",
    "buff_heal",
    "weather_toggle",
    "offense_trap",
)

# Partition all 21 system cards (0..20) cleanly across the 7 functional buckets.
SYS_BUCKET_BY_ID = {
    0: "escape_wu",        # 霊撃札: invincible close-range knockback barrier
    1: "buff_heal",        # マジックポーション: spirit regen & max spirit restore
    2: "mobility_cancel",  # ストップウォッチ: time stop / movement
    3: "mobility_cancel",  # 白楼剣: dash cancel
    4: "shield_armor",     # 身代わり人形: permanent damage reduction
    5: "buff_heal",        # グリモワール: permanent spirit regen up
    6: "shield_armor",     # 特注の日傘: bullet-blocking barrier
    7: "offense_trap",     # 人魂灯: homing ghost projectile
    8: "offense_trap",     # 左扇: guard-crush strike
    9: "buff_heal",        # 伊吹瓢: draw 2 cards
    10: "buff_heal",       # 天狗団扇: permanent speed up
    11: "offense_trap",    # 符蝕薬: destroys opponent front card on hit
    12: "guard_cancel",    # 宵越しの銭: 0-cost guard pushback
    13: "guard_cancel",    # 龍魚の羽衣: invincible guard cancel strike
    14: "weather_toggle",  # 緋想の剣: starts or ends weather
    15: "buff_heal",       # 病気平癒守: heal HP
    16: "offense_trap",    # 冷凍カエル: ground trip trap
    17: "shield_armor",    # 龍星: super armor buff
    18: "buff_heal",       # 制御棒: permanent attack up / defense down
    19: "buff_heal",       # 三粒の天滴: stackable 3-use buff
    20: "offense_trap",    # ナマズの大地震: earthquake attack
}

SYS_FLAGS = ("permanent", "usable_in_guard", "invincible")
SYS_FLAG_BY_ID = {
    0: ("invincible",),
    4: ("permanent",),
    5: ("permanent",),
    10: ("permanent",),
    12: ("usable_in_guard",),
    13: ("usable_in_guard", "invincible"),
    18: ("permanent",),
}

SPELL_PAT_COLS = (
    "spell_has_air_act",
    "spell_startup",
    "spell_active",
    "spell_recovery",
    "spell_damage",
    "spell_spirit_dmg",
    "spell_reach_fwd",
    "spell_reach_up",
    "spell_reach_down",
    "spell_ff_invul_startup",
    "spell_ff_postflash_invul",
    "spell_ff_armor",
    "spell_has_attack",
    "spell_af_grazable",
    "spell_af_guard",
)

SPELL_CAT_COLS = (
    "is_reversal_spell",
    "is_buff_spell",
    "is_projectile_spell",
    "is_melee_spell",
)

SYS_ID_COLS = tuple(f"sys_id_{i}" for i in range(21))
SPELL_COUNTER_COLS = ("is_counter_spell",)

SEM_NAMES_V14 = (
    ("type_system", "type_skill", "type_spell")
    + tuple(f"slot{i}" for i in range(5))
    + tuple(f"variant{i}" for i in range(3))
    + tuple(f"sys_{f}" for f in SYS_FLAGS)
    + tuple(f"sys_{b}" for b in SYS_BUCKETS)
    + SPELL_PAT_COLS
    + SPELL_CAT_COLS
    + SYS_ID_COLS
    + SPELL_COUNTER_COLS
)
assert len(SEM_NAMES_V14) == 62

META_NAMES_V14 = (
    "slot",
    "variant",
    "cost",
    "card_kind",
    "usable_in_guard",
    "invincible",
    "has_air_act",
    "is_permanent",
    "is_reversal",
    "has_ground_act",
    "is_counter",
)
assert len(META_NAMES_V14) == 11

_INVUL_MASK = (1 << 13) | (1 << 14)                         # meleeInvincible | projectileInvincible
_PARRY_GP_MASK = (1 << 9) | (1 << 15) | (1 << 16) | (1 << 17)  # guardPoint | invAirborne | invMidBlow | invLowBlow
_ARMOR_MASK = (1 << 7) | (1 << 8) | (1 << 9)                # superArmor | extendedArmor | guardPoint
_GRAZE_BIT = 1 << 10
_DESC_COL = {n: i for i, n in enumerate(ACTION_DESC_NAMES)}

# Verified Touhou 12.3 (1.10a) buff / install / time-stop / protective-shield / heal / weather-utility spell cards.
# (In th123.exe these effects are implemented in C++ character update code, so fighter .pat has_attack alone cannot
# distinguish them from projectile spells.)
BUFF_INSTALL_SPELLS = frozenset((
    (0, 219),   # Reimu: 「夢想天生」 Fantasy Heaven (900f 7-orb charge install)
    (1, 215),   # Marisa: 儀符「オーレリーズサン」 Orreries Sun (600f orbiting solar orbs install)
    (2, 201),   # Sakuya: 時符「プライベートスクウェア」 Private Square (300f time-slow buff)
    (2, 204),   # Sakuya: 「咲夜の世界」 Sakuya's World (300f full time-stop buff)
    (2, 209),   # Sakuya: 時符「咲夜特製ストップウォッチ」 Special Stopwatch (time-stop utility)
    (2, 211),   # Sakuya: 時符「イマジナリバーチカルタイム」 Imaginary Vertical Time (60f time-stop buff)
    (2, 212),   # Sakuya: 時計「ルナダイアル」 Luna Dial (time-stop utility)
    (4, 205),   # Patchouli: 火水木金土符「賢者の石」 Philosopher's Stone (1200f elemental install)
    (4, 206),   # Patchouli: 水符「ジェリーフィッシュプリンセス」 Jellyfish Princess (600f/360f barrier shield)
    (4, 207),   # Patchouli: 月木符「サテライトヒマワリ」 Satellite Sunflower (600f orbiting install)
    (4, 210),   # Patchouli: 日木符「フォトシンセシス」 Photosynthesis (spirit recharge self-buff)
    (5, 202),   # Youmu: 魂符「幽明の苦輪」 (600f clone install)
    (5, 205),   # Youmu: 魂魄「幽明求聞持聡明の法」 (600f upgraded clone install)
    (6, 208),   # Remilia: 「ミレニアムの吸血鬼」 Millennium Vampire (600f speed/aura install)
    (7, 219),   # Yuyuko: 「反魂蝶」 Resurrection Butterfly (stacking 0..4 install/revive buff)
    (9, 204),   # Suika: 酔夢「施餓鬼縛りの術」 Segaki Binding (600f spirit-drain curse install)
    (9, 205),   # Suika: 鬼神「ミッシングパープルパワー」 Missing Purple Power (480f giant-form install)
    (10, 205),  # Reisen: 「幻朧月睨(ルナティックレッドアイズ)」 Lunatic Red Eyes (stealth/illusion install)
    (10, 209),  # Reisen: 生薬「国士無双の薬」 Elixir of Peerless Strength (stacking permanent powerup)
    (10, 211),  # Reisen: 長視「赤月下(インフレアドムーン)」 Infrared Moon (420f invisibility/blur install)
    (11, 202),  # Aya: 逆風「人間禁制の道」 Road Untrodden by Humans (300f wind barrier install)
    (11, 207),  # Aya: 風符「天狗報即日限」 Tengu Newspaper (360/450f 2.0x speed-buff install)
    (13, 207),  # Iku: 羽衣「羽衣は空の如く」 (invul speed/mobility buff)
    (13, 208),  # Iku: 羽衣「羽衣は時の如く」 (600f [esi+0x89e]=0x258 guard-cancel install buff)
    (14, 206),  # Tenshi: 気符「無念無想の境地」 State of Enlightenment (900f superarmor+defense buff)
    (14, 209),  # Tenshi: 天気「緋想天促」 Weather Acceleration (weather-activation utility)
    (16, 210),  # Cirno: 凍符「フリーズアトモスフェア」 Freeze Atmosphere (180f freeze-aura install)
    (17, 211),  # Meiling: 気符「猛虎内勁」 Fierce Tiger Inner Power (chi attack-power self-buff)
    (18, 211),  # Utsuho: 制御「セルフトカマク」 Self Tokamak (spirit/card-gauge recharge self-buff)
    (18, 213),  # Utsuho: 遮光「核熱バイザー」 Nuclear Heat Visor (protective barrier shield)
    (18, 214),  # Utsuho: 「アビスノヴァ」 Abyss Nova (countdown nuclear aura install)
    (19, 212),  # Suwako: 蛙休「オールウェイズ冬眠できます」 Always Can Hibernate (invul HP-heal buff)
))
assert len(BUFF_INSTALL_SPELLS) == 32

# Authoritative th123.exe (1.10a) air-legal skill card IDs per character (113 air-legal / 130 strictly ground-only).
# Verified against all 20 air skill-card jump tables in th123.exe AND 24.13M frames (2,249/2,249 air casts inside, 0 outside).
# Ground casts are legal for all 243/243 skill cards (either immediate skill or 690 bare declare in useSystemCard 0x48a700).
AIR_LEGAL_SKILL_CARDS: dict[int, frozenset[int]] = {
    0:  frozenset((100, 101, 102, 104, 105, 106, 108, 111)),                 # Reimu (8/12)
    1:  frozenset((100, 102, 103, 104, 106, 107, 108, 110, 111)),            # Marisa (9/12)
    2:  frozenset((100, 102, 103, 106, 107, 110)),                           # Sakuya (6/12)
    3:  frozenset((101, 102, 104, 106, 107, 108)),                           # Alice (6/12)
    4:  frozenset((100, 105, 106, 107, 108, 111)),                           # Patchouli (6/15)
    5:  frozenset((111,)),                                                   # Youmu (1/12)
    6:  frozenset((103, 105, 107)),                                          # Remilia (3/12)
    7:  frozenset((100, 101, 102, 104, 108)),                                # Yuyuko (5/12)
    8:  frozenset((100, 102, 103, 105, 106, 108, 110, 111)),                 # Yukari (8/12)
    9:  frozenset((101, 102, 104, 106, 108)),                                # Suika (5/12)
    10: frozenset((104, 105, 107, 109, 111)),                                # Reisen (5/12)
    11: frozenset((100, 101, 102, 103, 104, 105, 106, 107, 109, 110, 111)),  # Aya (11/12)
    12: frozenset((102, 104)),                                               # Komachi (2/12)
    13: frozenset((103, 105, 107, 111)),                                     # Iku (4/12)
    14: frozenset((100, 101, 102, 105, 106, 111)),                           # Tenshi (6/12)
    15: frozenset((102, 103, 105, 106, 108, 110)),                           # Sanae (6/12)
    16: frozenset((100, 103, 105, 106, 108, 109, 111)),                      # Cirno (7/12)
    17: frozenset((108, 111)),                                               # Meiling (2/12)
    18: frozenset((101, 102, 103, 104, 107, 110, 111)),                      # Utsuho (7/12)
    19: frozenset((100, 102, 105, 106, 109, 110)),                           # Suwako (6/12)
}
assert sum(len(s) for s in AIR_LEGAL_SKILL_CARDS.values()) == 113

# Authoritative th123.exe (1.10a) spell ground/air overrides where .pat action presence (400+cid / 450+cid)
# differs from the actual character card-dispatch tables: (has_ground_act, has_air_act).
SPELL_GROUND_AIR_OVERRIDES: dict[tuple[int, int], tuple[bool, bool]] = {
    (11, 203): (False, True),   # Aya Macroburst: 0x680060[3] rejects ground; 0x67eb0e air pushes 603
    (1, 203):  (True, True),    # Marisa Dragon Meteor: 0x4d3cea air pushes 603
    (1, 205):  (True, True),    # Marisa Stardust Reverie: 0x4d3d02 air pushes 605
    (1, 207):  (True, True),    # Marisa Blazing Star: 0x4d3d1a air pushes 607
    (1, 211):  (True, True),    # Marisa Luminesce Strike: 0x4d3d4a air pushes 611
    (6, 206):  (True, True),    # Remilia Bad Lady Scramble: 0x59d2c8 air pushes 606
    (0, 219):  (True, False),   # Reimu Fantasy Heaven: .pat 669 unreachable in air handler
    (19, 208): (True, False),   # Suwako Mishaguji: 0x785119 requires standing ground pose 0
}

# Verified true hit-triggered counter/parry spells in Touhou 12.3 (th123.exe 1.10a + game_knowledge_v2.npz):
#   - (5, 208) Youmu 空観剣「六根清浄斬」: SOLE spell among all 218 with parry frameFlags bits 15/16/17
#     (seq=0 pose=6 dur=20f ff=0x38001 -> th123.exe:0x47b5d0 collisionType=3 counter slash).
#   - Verified NOT hit-triggered counters:
#     (13, 208) Iku Veils Like Time (600f guard-cancel install buff, th123.exe:0x6970ec/0x69c738/0x69d710),
#     (3, 209)  Alice Tripwire (invul idle-doll activation reversal/setup),
#     (8, 205)  Yukari Objective Border (4 screen-edge barrier beams projectile),
#     (12, 204) Komachi HP-swap (invul command grab, seq=0 atk=1),
#     (17, 208) Meiling Rainbow Taichi (expanding rainbow aura projectile wave).
COUNTER_SPELLS = frozenset((
    (5, 208),   # Youmu: 空観剣「六根清浄斬」
))


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _extract_spell_pat(kn, ch: int, cid: int) -> dict:
    """Derive all 15 .pat properties and 4 semantic category indicators for spell (ch, cid)."""
    ak = kn[f"c{ch}_akey"]
    ad = kn[f"c{ch}_adesc"]
    pk = kn[f"c{ch}_pkey"]
    po = kn[f"c{ch}_pose"]
    g_idx = np.nonzero(ak == (400 + cid))[0]
    a_idx = np.nonzero(ak == (450 + cid))[0]
    has_ground_pat = len(g_idx) > 0
    has_air_pat = len(a_idx) > 0
    if not (has_ground_pat or has_air_pat):
        raise ValueError(f"Spell ({ch}, {cid}) not found in game_knowledge_v2.npz (neither {400+cid} nor {450+cid})")

    act = (400 + cid) if has_ground_pat else (450 + cid)
    desc_row = ad[g_idx[0] if has_ground_pat else a_idx[0]]
    has_ground, has_air = SPELL_GROUND_AIR_OVERRIDES.get((ch, cid), (has_ground_pat, has_air_pat))
    d = lambda name: float(desc_row[_DESC_COL[name]])

    pm = (pk >> 32) == act
    p_rows = po[pm].astype(np.int64)
    seqs = (pk[pm] >> 16) & 0xFFFF
    n_seqs = len(set(seqs.tolist()))
    total_f = int(p_rows[:, P_DUR].sum())

    # P0-7 fix: Restrict superflash, startup invul, post-flash invul/parry/gp, and armor strictly to seq == 0
    # (never concatenate seq >= 1 hit cinematics and never hardcode +40f superflash length!).
    s0_mask = seqs == 0
    r0 = p_rows[s0_mask] if s0_mask.any() else p_rows
    ff0 = r0[:, P_FFLAGS] & 0xFFFFFFFF
    dur0 = r0[:, P_DUR]
    cum_t0 = np.cumsum(dur0) - dur0

    inv0 = (ff0 & _INVUL_MASK) != 0
    parry0 = (ff0 & _PARRY_GP_MASK) != 0
    arm0 = (ff0 & _ARMOR_MASK) != 0
    ff_invul_startup = 1.0 if (len(inv0) > 0 and bool(inv0[0])) else 0.0

    # Find the actual contiguous superflash invul block (>= 20f contiguous invul in seq == 0).
    flash_start_idx = None
    flash_end_idx = None
    i = 0
    while i < len(inv0):
        if inv0[i]:
            j = i
            while j < len(inv0) and inv0[j]:
                j += 1
            if int(dur0[i:j].sum()) >= 20:
                flash_start_idx, flash_end_idx = i, j
                break
            i = j
        else:
            i += 1

    # Unified pre-flash startup frames across ALL 218 spells (both has_attack==1 and has_attack==0):
    # frames in seq == 0 before superflash invul block begins (or before first >=20f pose, else seq == 0 total).
    if flash_start_idx is not None:
        pre_flash_f = int(cum_t0[flash_start_idx])
    else:
        long_p = np.nonzero(dur0 >= 20)[0]
        pre_flash_f = int(cum_t0[long_p[0]]) if len(long_p) > 0 else int(dur0.sum())

    # Post-flash invul / parry / guard-point strictly on seq == 0 poses AFTER the contiguous superflash ends.
    if flash_end_idx is not None:
        pf_mask = np.zeros(len(inv0), dtype=bool)
        pf_mask[flash_end_idx:] = inv0[flash_end_idx:] | parry0[flash_end_idx:]
        pf_inv_f = int(dur0[pf_mask].sum())
    else:
        pf_inv_f = int(dur0[parry0].sum())

    ff_postflash_invul = _clip(pf_inv_f / 30.0, 0.0, 1.0)
    ff_armor = 1.0 if bool(arm0.any()) else 0.0

    has_attack = 1.0 if d("has_attack") > 0.5 else 0.0
    # Unified spell_startup scale across all 218 spells: pre_flash_startup / 60.0 (clipped [0, 2]).
    startup = _clip(pre_flash_f / 60.0, 0.0, 2.0)
    if has_attack > 0.5:
        active = d("active")
        recovery = d("recovery") if d("recovery") > 0.0 else _clip(max(total_f, 1) / 60.0, 0.0, 2.0)
    else:
        active = 0.0
        recovery = _clip(max(total_f - pre_flash_f, 1) / 60.0, 0.0, 2.0)

    af_grazable = 1.0 if (d("af_grazable") > 0.5) else 0.0
    af_guard = 1.0 if (d("af_stand_guard") > 0.5 or d("af_crouch_guard") > 0.5 or d("af_mid") > 0.5) else 0.0

    # Semantic spell categories:
    # - is_reversal_spell: frame-0 invul, seq==0 armor, OR >=8f seq==0 post-flash invul/parry/guard-point (e.g. Youmu 208)
    # - mutually exclusive 3-way primary type: buff/install/utility vs melee vs projectile
    is_reversal = 1.0 if (ff_invul_startup > 0.5 or ff_armor > 0.5 or pf_inv_f >= 8) else 0.0
    is_buff = 1.0 if (ch, cid) in BUFF_INSTALL_SPELLS else 0.0
    is_melee = 1.0 if (is_buff < 0.5 and has_attack > 0.5 and af_grazable < 0.5) else 0.0
    is_projectile = 1.0 if (is_buff < 0.5 and is_melee < 0.5) else 0.0
    is_counter = 1.0 if (ch, cid) in COUNTER_SPELLS else 0.0

    return {
        "spell_has_air_act": 1.0 if has_air else 0.0,
        "spell_startup": startup,
        "spell_active": active,
        "spell_recovery": recovery,
        "spell_damage": d("damage"),
        "spell_spirit_dmg": d("spirit_damage"),
        "spell_reach_fwd": d("reach_fwd"),
        "spell_reach_up": d("reach_up"),
        "spell_reach_down": d("reach_down"),
        "spell_ff_invul_startup": ff_invul_startup,
        "spell_ff_postflash_invul": ff_postflash_invul,
        "spell_ff_armor": ff_armor,
        "spell_has_attack": has_attack,
        "spell_af_grazable": af_grazable,
        "spell_af_guard": af_guard,
        "is_reversal_spell": is_reversal,
        "is_buff_spell": is_buff,
        "is_projectile_spell": is_projectile,
        "is_melee_spell": is_melee,
        "is_counter_spell": is_counter,
        # Diagnostic metadata for tables_v14_cards.json
        "_pat_ground_act": (400 + cid) if has_ground_pat else None,
        "_pat_air_act": (450 + cid) if has_air_pat else None,
        "_pat_has_ground_act": bool(has_ground),
        "_pat_has_air_act": bool(has_air),
        "_pat_total_frames": total_f,
        "_pat_n_seqs": n_seqs,
        "_pat_pre_flash_frames": pre_flash_f,
        "_pat_postflash_invul_frames": pf_inv_f,
    }


def build(
    v13_cards_json: Path = PKG / "tables_v13_cards.json",
    kn_npz: Path = PKG / "game_knowledge_v2.npz",
    out_npz: Path = PKG / "tables_v14.npz",
    out_json: Path = PKG / "tables_v14_cards.json",
) -> tuple[int, int]:
    kn = np.load(kn_npz)
    act_keys = []
    for c in range(20):
        a = kn[f"c{c}_akey"]
        act_keys += [(c << 16) | int(x) for x in a[a < 800]]
    act_keys = np.asarray(sorted(set(act_keys)), dtype=np.int64)

    v13_data = json.loads(Path(v13_cards_json).read_text(encoding="utf-8"))
    raw_cards = sorted(v13_data["cards"], key=lambda r: r["key"])
    assert len(raw_cards) == 482, f"expected 482 cards, got {len(raw_cards)}"

    col = {n: i for i, n in enumerate(SEM_NAMES_V14)}
    n_rows = len(raw_cards) + 1
    sem = np.zeros((n_rows, len(SEM_NAMES_V14)), dtype=np.float32)
    meta = np.zeros((n_rows, len(META_NAMES_V14)), dtype=np.int16)
    meta[0] = (-1, -1, 0, -1, 0, 0, 0, 0, 0, 0, 0)  # row 0 = padding / empty

    out_cards = []
    spell_count = 0
    for row_idx, r in enumerate(raw_cards, start=1):
        rec = dict(r)
        ctype = int(r["type"])
        cid = int(r["id"])
        ch = int(r["char"])
        cost = 0 if (ctype == 0 and cid == 12) else int(r["cost"])
        rec["cost"] = cost

        sem[row_idx, ctype] = 1.0
        slot = -1
        variant = -1
        usable_in_guard = 0
        invincible = 0
        has_air_act = 0
        is_permanent = 0
        is_reversal = 0
        has_ground_act = 1
        is_counter = 0

        if ctype == 0:
            bucket = SYS_BUCKET_BY_ID[cid]
            flags = SYS_FLAG_BY_ID.get(cid, ())
            rec["bucket"] = bucket
            rec["flags"] = list(flags)
            sem[row_idx, col[f"sys_{bucket}"]] = 1.0
            sem[row_idx, col[f"sys_id_{cid}"]] = 1.0
            for f in flags:
                sem[row_idx, col[f"sys_{f}"]] = 1.0
            usable_in_guard = int("usable_in_guard" in flags)
            invincible = int("invincible" in flags)
            is_permanent = int("permanent" in flags)
            is_reversal = invincible
            # Verified via th123.exe:0x48a700 (useSystemCard) + all 20 chars' isGround (0x463530) callers:
            # - ALL 21 system cards are strictly ground-only (has_air_act = 0; 0/20 chars call useSystemCard in air).
            # - cid=12 (Yoi-goshi) and cid=13 (Ryugyo) are strictly guard-cancel ONLY (has_ground_act = 0, has_air_act = 0).
            has_air_act = 0
            has_ground_act = 0 if usable_in_guard else 1
        elif ctype == 1:
            slot = int(r["slot"])
            variant = int(r["variant"])
            sem[row_idx, col[f"slot{slot}"]] = 1.0
            sem[row_idx, col[f"variant{variant}"]] = 1.0
            # Verified via th123.exe 20 air skill-card jump tables + 24.13M frames:
            # All 243 skill cards are ground-legal (via skill or 690 declare); ONLY 113/243 are air-legal (130 ground-only).
            has_ground_act = 1
            has_air_act = int(cid in AIR_LEGAL_SKILL_CARDS[ch])
        elif ctype == 2:
            spell_count += 1
            sp = _extract_spell_pat(kn, ch, cid)
            for k in SPELL_PAT_COLS + SPELL_CAT_COLS + SPELL_COUNTER_COLS:
                sem[row_idx, col[k]] = float(sp[k])
            has_air_act = int(sp["spell_has_air_act"] > 0.5)
            has_ground_act = int(sp["_pat_has_ground_act"])
            invincible = int(sp["spell_ff_invul_startup"] > 0.5)
            is_reversal = int(sp["is_reversal_spell"] > 0.5)
            is_counter = int(sp["is_counter_spell"] > 0.5)
            rec["spell_pat"] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in sp.items()}
        else:
            raise ValueError(f"Unknown card type {ctype}")

        meta[row_idx] = (
            slot, variant, cost, ctype, usable_in_guard, invincible,
            has_air_act, is_permanent, is_reversal, has_ground_act, is_counter,
        )
        out_cards.append(rec)

    assert spell_count == 218, f"expected 218 spells, got {spell_count}"
    card_keys = np.asarray([int(r["key"]) for r in out_cards], dtype=np.int64)
    assert (np.diff(card_keys) > 0).all()

    np.savez(
        out_npz,
        act_keys=act_keys,
        card_keys=card_keys,
        card_sem_v14=sem,
        card_sem_v14_names=np.asarray(SEM_NAMES_V14),
        card_meta_v14=meta,
        card_meta_v14_names=np.asarray(META_NAMES_V14),
        card_cost=meta[:, 2].astype(np.int64),
    )
    Path(out_json).write_text(
        json.dumps(
            dict(
                version="tables_v14",
                source="tools/build_tables_v14.py: tables_v13_cards.json + game_knowledge_v2.npz",
                n_act=int(len(act_keys)),
                n_cards=len(out_cards),
                card_static_dim=len(SEM_NAMES_V14),
                sem_names=list(SEM_NAMES_V14),
                meta_names=list(META_NAMES_V14),
                cards=out_cards,
            ),
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return len(act_keys), len(out_cards)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v13-cards", default=str(PKG / "tables_v13_cards.json"))
    p.add_argument("--knowledge", default=str(PKG / "game_knowledge_v2.npz"))
    p.add_argument("--out", default=str(PKG / "tables_v14.npz"))
    p.add_argument("--json", default=str(PKG / "tables_v14_cards.json"))
    a = p.parse_args()
    n_act, n_cards = build(Path(a.v13_cards), Path(a.knowledge), Path(a.out), Path(a.json))
    print(json.dumps({"act_rows": n_act, "card_rows": n_cards, "card_static_dim": len(SEM_NAMES_V14)}))


if __name__ == "__main__":
    main()
