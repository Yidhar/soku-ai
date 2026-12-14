"""Build V14 dense lookup tables (python/soku_ai/tables_v14.npz + tables_v14_cards.json) from local package data.

  python tools/build_tables_v14.py

Purely derived from local files (no game install needed):
  - python/soku_ai/tables_v13_cards.json  (482 real cards: 21 system, 243 skill, 218 spell; Card 12 cost = 0)
  - python/soku_ai/game_knowledge_v2.npz  (.pat actions & poses: 400+cid ground + 450+cid air -> 218/218 spells!)

Produces:
  - CARD_SEM_V14 [483, 40] float32 (row 0 = padding):
      0..2   type_system, type_skill, type_spell
      3..13  11 restored CARD_SEM cols (slot0..4, variant0..2, sys_permanent, sys_usable_in_guard, sys_invincible)
      14..20 7 split system-card buckets (escape_wu, guard_cancel, shield_armor, mobility_cancel, buff_heal,
             weather_toggle, offense_trap) covering 21/21 system cards
      21..35 15 spell .pat features auto-populated from game_knowledge_v2.npz (has_air_act, startup, active,
             recovery, damage, spirit_dmg, reach_fwd, reach_up, reach_down, ff_invul_startup, ff_postflash_invul,
             ff_armor, has_attack, af_grazable, af_guard)
      36..39 4 spell usage category indicators derived purely from .pat flags (zero hand-hardcoded lists!):
             is_reversal_spell, is_buff_spell, is_projectile_spell, is_melee_spell
  - CARD_META_V14 [483, 9] int16:
      [slot, variant, cost, card_kind, usable_in_guard, invincible, has_air_act, is_permanent, is_reversal]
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

SEM_NAMES_V14 = (
    ("type_system", "type_skill", "type_spell")
    + tuple(f"slot{i}" for i in range(5))
    + tuple(f"variant{i}" for i in range(3))
    + tuple(f"sys_{f}" for f in SYS_FLAGS)
    + tuple(f"sys_{b}" for b in SYS_BUCKETS)
    + SPELL_PAT_COLS
    + SPELL_CAT_COLS
)
assert len(SEM_NAMES_V14) == 40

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
)
assert len(META_NAMES_V14) == 9

_INVUL_MASK = (1 << 13) | (1 << 14)                 # meleeInvincible | projectileInvincible
_ARMOR_MASK = (1 << 7) | (1 << 8) | (1 << 9)        # superArmor | extendedArmor | guardPoint
_GRAZE_BIT = 1 << 10
_DESC_COL = {n: i for i, n in enumerate(ACTION_DESC_NAMES)}


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _extract_spell_pat(kn, ch: int, cid: int) -> dict:
    """Derive all 15 .pat properties and 4 category indicators for spell (ch, cid) strictly from game_knowledge_v2."""
    ak = kn[f"c{ch}_akey"]
    ad = kn[f"c{ch}_adesc"]
    pk = kn[f"c{ch}_pkey"]
    po = kn[f"c{ch}_pose"]
    g_idx = np.nonzero(ak == (400 + cid))[0]
    a_idx = np.nonzero(ak == (450 + cid))[0]
    has_ground = len(g_idx) > 0
    has_air = len(a_idx) > 0
    if not (has_ground or has_air):
        raise ValueError(f"Spell ({ch}, {cid}) not found in game_knowledge_v2.npz (neither {400+cid} nor {450+cid})")

    act = (400 + cid) if has_ground else (450 + cid)
    desc_row = ad[g_idx[0] if has_ground else a_idx[0]]
    d = lambda name: float(desc_row[_DESC_COL[name]])

    pm = (pk >> 32) == act
    p_rows = po[pm].astype(np.int64)
    seqs = (pk[pm] >> 16) & 0xFFFF
    n_seqs = len(set(seqs.tolist()))
    ff = p_rows[:, P_FFLAGS] & 0xFFFFFFFF
    af = p_rows[:, P_AFLAGS] & 0xFFFFFFFF
    dur = p_rows[:, P_DUR]
    total_f = int(dur.sum())
    cum_t = np.cumsum(dur) - dur

    inv_poses = (ff & _INVUL_MASK) != 0
    arm_poses = (ff & _ARMOR_MASK) != 0
    ff_invul_startup = 1.0 if (len(ff) > 0 and bool(inv_poses[0])) else 0.0

    # Identify superflash invul block (>= 20f contiguous invul) to measure pre-flash startup & post-flash invul.
    inv_idx = np.nonzero(inv_poses)[0]
    pre_flash_f = 0
    flash_end_t = 45
    if len(inv_idx) > 0:
        start = int(inv_idx[0])
        cur_dur = int(dur[start])
        for k in range(1, len(inv_idx)):
            if int(inv_idx[k]) == int(inv_idx[k - 1]) + 1:
                cur_dur += int(dur[int(inv_idx[k])])
            else:
                if cur_dur >= 20:
                    break
                start = int(inv_idx[k])
                cur_dur = int(dur[start])
        if cur_dur >= 20:
            pre_flash_f = int(cum_t[start])
            flash_end_t = pre_flash_f + 40
    pf_inv_f = int(dur[(cum_t >= flash_end_t) & inv_poses].sum())
    ff_postflash_invul = _clip(pf_inv_f / 30.0, 0.0, 1.0)
    ff_armor = 1.0 if bool(arm_poses.any()) else 0.0

    has_attack = 1.0 if d("has_attack") > 0.5 else 0.0
    if has_attack > 0.5:
        startup = d("startup")
        active = d("active")
        recovery = d("recovery") if d("recovery") > 0.0 else _clip(max(total_f, 1) / 60.0, 0.0, 2.0)
    else:
        startup = _clip(pre_flash_f / 60.0, 0.0, 2.0)
        active = 0.0
        recovery = _clip(max(total_f - pre_flash_f, 1) / 60.0, 0.0, 2.0)

    af_grazable = 1.0 if (d("af_grazable") > 0.5) else 0.0
    af_guard = 1.0 if (d("af_stand_guard") > 0.5 or d("af_crouch_guard") > 0.5 or d("af_mid") > 0.5) else 0.0

    # Purely .pat-derived usage categories (zero hand-hardcoded card ID lists!)
    is_reversal = 1.0 if (ff_invul_startup > 0.5 or ff_armor > 0.5 or pf_inv_f >= 8) else 0.0
    is_melee = 1.0 if (has_attack > 0.5 and af_grazable < 0.5) else 0.0
    is_buff = 1.0 if (has_attack < 0.5 and n_seqs == 1 and total_f <= 70) else 0.0
    is_projectile = 1.0 if (is_melee < 0.5 and is_buff < 0.5) else 0.0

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
        # Diagnostic metadata for tables_v14_cards.json
        "_pat_ground_act": (400 + cid) if has_ground else None,
        "_pat_air_act": (450 + cid) if has_air else None,
        "_pat_total_frames": total_f,
        "_pat_n_seqs": n_seqs,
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
    meta[0] = (-1, -1, 0, -1, 0, 0, 0, 0, 0)  # row 0 = padding / empty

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

        if ctype == 0:
            bucket = SYS_BUCKET_BY_ID[cid]
            flags = SYS_FLAG_BY_ID.get(cid, ())
            rec["bucket"] = bucket
            rec["flags"] = list(flags)
            sem[row_idx, col[f"sys_{bucket}"]] = 1.0
            for f in flags:
                sem[row_idx, col[f"sys_{f}"]] = 1.0
            usable_in_guard = int("usable_in_guard" in flags)
            invincible = int("invincible" in flags)
            is_permanent = int("permanent" in flags)
            is_reversal = invincible
        elif ctype == 1:
            slot = int(r["slot"])
            variant = int(r["variant"])
            sem[row_idx, col[f"slot{slot}"]] = 1.0
            sem[row_idx, col[f"variant{variant}"]] = 1.0
        elif ctype == 2:
            spell_count += 1
            sp = _extract_spell_pat(kn, ch, cid)
            for k in SPELL_PAT_COLS + SPELL_CAT_COLS:
                sem[row_idx, col[k]] = float(sp[k])
            has_air_act = int(sp["spell_has_air_act"] > 0.5)
            invincible = int(sp["spell_ff_invul_startup"] > 0.5)
            is_reversal = int(sp["is_reversal_spell"] > 0.5)
            rec["spell_pat"] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in sp.items()}
        else:
            raise ValueError(f"Unknown card type {ctype}")

        meta[row_idx] = (slot, variant, cost, ctype, usable_in_guard, invincible, has_air_act, is_permanent, is_reversal)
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
