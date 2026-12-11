"""Build the dense, collision-free lookup tables of the v13 model (python/soku_ai/tables_v13.npz + tables_v13_cards.json).

  python tools/build_tables_v13.py --game-dir D:/thsoku/soku-ai/runtime_headless_worker25

Everything is derived from the game's own files (read only):
  act    (character, action) pairs of the fighters' own actions (< 800) from the characters' .pat files, as recorded
         in python/soku_ai/game_knowledge_v2.npz (c{c}_akey). Row 0 = padding / unknown, rows 1.. in (char, action)
         order. Every character has its own rows, so the same action id of two characters (e.g. skill 520) never
         shares a row.
  cards  the card lists of data/csv/<char>/spellcard.cv1 and data/csv/common/spellcard.cv1 (th123a.dat; decrypted
         with the game's csv XOR stream), giving id, name, type (0 system, 1 skill, 2 spell) and cost. System cards
         are shared by all characters (one row each); skill and spell cards get one row per (character, id).
         Skill cards: slot = (id - 100) % n_slots, variant = (id - 100) // n_slots (n_slots 5 for Patchouli, 4 for
         the others; the same convention object_triggers.slot_levels / ext skills bytes use).
  card_sem  per card row: type one-hot (3), cost / 5, skill slot one-hot (5), skill variant one-hot (3), system card
         function one-hot (SYS_FUNCS) and three system flags. The system function labels are the only hand labels;
         each one is read off the card's own description text in common/spellcard.cv1 (kept in the json).
The object-action table (890 rows) is python/soku_ai/obj_action_index_v1.json (rev 2 of v12), reused as is.
"""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import soku_dat  # noqa: E402

PKG = HERE.parent / "python" / "soku_ai"
CSV_DIRS = ("reimu", "marisa", "sakuya", "alice", "patchouli", "youmu", "remilia", "yuyuko", "yukari", "suika",
            "udonge", "aya", "komachi", "iku", "tenshi", "sanae", "chirno", "meirin", "utsuho", "suwako")
N_SLOTS = {4: 5}

# System card function, one per common card id, from the card's description text (spellcard.cv1, column 4).
SYS_FUNCS = ("defense_escape", "spirit", "mobility", "attack_buff", "defense_buff", "projectile", "crush_attack",
             "card_draw", "speed_buff", "card_destroy", "guard_pushback", "guard_cancel", "weather", "heal", "trap",
             "armor", "special_stack", "earthquake", "bullet_shield")
SYS_FUNC = {
    0: "defense_escape",   # 霊撃札: barrier around the user knocks close enemies away, invincible
    1: "spirit",           # マジックポーション: spirit recovers fast, max spirit restored
    2: "mobility",         # ストップウォッチ: stops time, a movement card
    3: "mobility",         # 白楼剣: cancels the current motion into a dash
    4: "defense_buff",     # 身代わり人形: takes part of the damage, permanent, stacks
    5: "spirit",           # グリモワール: spirit regeneration permanently faster, stacks
    6: "bullet_shield",    # 特注の日傘: barrier that blocks shots
    7: "projectile",       # 人魂灯: a homing ghost that is not removed when the user is hit
    8: "crush_attack",     # 左扇: a strike that guard-crushes when blocked
    9: "card_draw",        # 伊吹瓢: draw two cards
    10: "speed_buff",      # 天狗団扇: movement speed permanently up, stacks
    11: "card_destroy",    # 符蝕薬: a strike that destroys the opponent's front card on hit
    12: "guard_pushback",  # 宵越しの銭: used while guarding, pushes the distance open (cost 0)
    13: "guard_cancel",    # 龍魚の羽衣: used while guarding, invincible strike that interrupts
    14: "weather",         # 緋想の剣: starts or ends the weather
    15: "heal",            # 病気平癒守: recovers health
    16: "trap",            # 冷凍カエル: freezes the ground, trips whoever steps on it
    17: "armor",           # 龍星: no flinching for a short time
    18: "attack_buff",     # 制御棒: attack permanently up, defence down
    19: "special_stack",   # 三粒の天滴: the third use has an effect
    20: "earthquake",      # ナマズの大地震: earthquake attack
}
SYS_FLAGS = ("permanent", "usable_in_guard", "invincible")
SYS_FLAG = {0: ("invincible",), 4: ("permanent",), 5: ("permanent",), 10: ("permanent",), 18: ("permanent",),
            12: ("usable_in_guard",), 13: ("usable_in_guard", "invincible")}
SEM_NAMES = (("type_system", "type_skill", "type_spell", "cost") + tuple(f"slot{i}" for i in range(5))
             + tuple(f"variant{i}" for i in range(3)) + tuple(f"sys_{f}" for f in SYS_FUNCS)
             + tuple(f"sys_{f}" for f in SYS_FLAGS))


def _csv_decrypt(b):
    a, s, out = 0x8B, 0x71, bytearray()
    for x in b:
        out.append(x ^ a)
        a = (a + s) & 0xFF
        s = (s + 0x95) & 0xFF
    return bytes(out)


def read_cards(dat):
    idx = soku_dat.read_index(dat)

    def rows(name):
        text = _csv_decrypt(soku_dat.read_file(dat, idx[f"data/csv/{name}/spellcard.cv1"])).decode("cp932", "replace")
        return [r for r in csv.reader(io.StringIO(text)) if r and r[0].strip().isdigit()]

    common = [dict(id=int(r[0]), name=r[1], type=int(r[2]), cost=int(r[3]), text=r[4]) for r in rows("common")]
    chars = {c: [dict(id=int(r[0]), name=r[1], type=int(r[2]), cost=int(r[3])) for r in rows(n)]
             for c, n in enumerate(CSV_DIRS)}
    return common, chars


def build(game_dir, out_npz, out_json):
    kn = np.load(PKG / "game_knowledge_v2.npz")
    act_keys = []
    for c in range(20):
        a = kn[f"c{c}_akey"]
        act_keys += [(c << 16) | int(x) for x in a[a < 800]]
    act_keys = np.asarray(sorted(set(act_keys)), dtype=np.int64)

    common, chars = read_cards(str(Path(game_dir) / "th123a.dat"))
    assert [r["id"] for r in common] == list(range(21)) and all(r["type"] == 0 for r in common)
    card_rows = [dict(key=(0xFFFF << 16) | r["id"], char=-1, **{k: r[k] for k in ("id", "name", "type", "cost")},
                      func=SYS_FUNC[r["id"]], flags=list(SYS_FLAG.get(r["id"], ())), text=r["text"])
                 for r in common]
    for c in range(20):
        ns = N_SLOTS.get(c, 4)
        for r in chars[c]:
            if r["type"] == 0:
                continue
            row = dict(key=(c << 16) | r["id"], char=c, **{k: r[k] for k in ("id", "name", "type", "cost")})
            if r["type"] == 1:
                k = r["id"] - 100
                assert 0 <= k < 3 * ns, (c, r)
                row.update(slot=k % ns, variant=k // ns, cost=1)
            card_rows.append(row)
    card_rows.sort(key=lambda r: r["key"])
    card_keys = np.asarray([r["key"] for r in card_rows], dtype=np.int64)
    sem = np.zeros((len(card_rows) + 1, len(SEM_NAMES)), dtype=np.float32)
    col = {n: i for i, n in enumerate(SEM_NAMES)}
    for i, r in enumerate(card_rows, start=1):
        sem[i, r["type"]] = 1.0
        sem[i, col["cost"]] = r["cost"] / 5.0
        if r["type"] == 1:
            sem[i, col[f"slot{r['slot']}"]] = 1.0
            sem[i, col[f"variant{r['variant']}"]] = 1.0
        if r["type"] == 0:
            sem[i, col[f"sys_{r['func']}"]] = 1.0
            for f in r["flags"]:
                sem[i, col[f"sys_{f}"]] = 1.0
    np.savez(out_npz, act_keys=act_keys, card_keys=card_keys, card_sem=sem,
             card_sem_names=np.asarray(SEM_NAMES), card_cost=np.asarray([0] + [r["cost"] for r in card_rows]))
    Path(out_json).write_text(json.dumps(dict(
        source="tools/build_tables_v13.py: game_knowledge_v2.npz (.pat actions) + th123a.dat spellcard.cv1",
        hand_labelled="system card func/flags only (from the card description text kept below)",
        n_act=int(len(act_keys)), n_cards=len(card_rows), cards=card_rows), ensure_ascii=False, indent=1),
        encoding="utf-8")
    return len(act_keys), len(card_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game-dir", default="D:/thsoku/soku-ai/runtime_headless_worker25")
    p.add_argument("--out", default=str(PKG / "tables_v13.npz"))
    p.add_argument("--json", default=str(PKG / "tables_v13_cards.json"))
    a = p.parse_args()
    print(json.dumps(dict(zip(("act_rows", "card_rows"), build(a.game_dir, a.out, a.json)))))


if __name__ == "__main__":
    main()
