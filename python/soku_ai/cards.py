"""Authoritative Touhou 12.3 (1.10a) card cost table and char-scoped card encoding.

All 20 character spellcard costs are extracted directly from th123a.dat
(`data/csv/<char>/spellcard.cv1` and `data/csv/common/spellcard.cv1`).
System cards (0..99) and skill cards (100..199) require 1 card in hand to use.
"""

CARD_VOCAB_SIZE = 3328  # 0=empty, 1..100=system(0..99), 101+char*160+(cid-100) for 100..255

# Valid system card IDs from data/csv/common/spellcard.cv1 (0..20).
SYSTEM_CARD_IDS: frozenset[int] = frozenset(range(21))

# Exact spellcard base costs (1..5) extracted from th123a.dat data/csv/<char>/spellcard.cv1.
SPELLCARD_COSTS: dict[int, dict[int, int]] = {
    0: {200: 2, 201: 5, 204: 2, 206: 4, 207: 3, 208: 1, 209: 2, 210: 4, 214: 3, 219: 5},  # reimu
    1: {200: 3, 202: 5, 203: 5, 204: 4, 205: 2, 206: 3, 207: 5, 208: 1, 209: 3, 211: 2, 212: 3, 214: 4, 215: 2, 219: 5},  # marisa
    2: {200: 2, 201: 3, 202: 3, 203: 4, 204: 5, 205: 4, 206: 2, 207: 2, 208: 3, 209: 4, 210: 4, 211: 3, 212: 3},  # sakuya
    3: {200: 1, 201: 2, 202: 2, 203: 3, 204: 4, 205: 4, 206: 2, 207: 4, 208: 3, 209: 2, 210: 4, 211: 5},  # alice
    4: {200: 3, 201: 2, 202: 2, 203: 5, 204: 4, 205: 5, 206: 3, 207: 3, 210: 3, 211: 3, 212: 4, 213: 5},  # patchouli
    5: {200: 2, 201: 3, 202: 2, 203: 5, 204: 4, 205: 5, 206: 3, 207: 4, 208: 5, 212: 3},  # youmu
    6: {200: 3, 201: 2, 202: 2, 203: 5, 204: 4, 205: 5, 206: 3, 207: 3, 208: 4, 209: 4},  # remilia
    7: {200: 2, 201: 1, 202: 2, 203: 4, 204: 5, 205: 4, 206: 2, 207: 4, 208: 3, 209: 5, 219: 3},  # yuyuko
    8: {200: 3, 201: 3, 202: 1, 203: 4, 204: 1, 205: 3, 206: 3, 207: 2, 208: 4, 215: 5},  # yukari
    9: {200: 2, 201: 2, 202: 2, 203: 5, 204: 4, 205: 4, 206: 1, 207: 4, 208: 5, 212: 3},  # suika
    10: {200: 1, 202: 3, 203: 3, 204: 4, 205: 5, 206: 1, 207: 3, 208: 2, 209: 3, 210: 3, 211: 2},  # reisen
    11: {200: 3, 201: 5, 202: 4, 203: 3, 205: 2, 206: 5, 207: 2, 208: 4, 211: 1, 212: 3},  # aya
    12: {200: 1, 201: 5, 202: 1, 203: 3, 204: 5, 205: 3, 206: 4, 207: 4, 211: 3},  # komachi
    13: {200: 1, 201: 3, 202: 3, 203: 3, 206: 2, 207: 4, 208: 1, 209: 3, 210: 5, 211: 4},  # iku
    14: {200: 2, 201: 2, 202: 3, 203: 5, 204: 4, 205: 5, 206: 4, 207: 5, 208: 3, 209: 3},  # tenshi
    15: {200: 2, 201: 2, 202: 4, 203: 2, 204: 3, 205: 5, 206: 3, 207: 4, 210: 5},  # sanae
    16: {200: 2, 201: 4, 202: 3, 203: 3, 204: 5, 205: 2, 206: 4, 207: 3, 208: 5, 210: 3, 213: 3},  # cirno
    17: {200: 2, 201: 4, 202: 3, 203: 5, 204: 3, 205: 5, 206: 2, 207: 3, 208: 4, 209: 5, 211: 4},  # meiling
    18: {200: 3, 201: 5, 203: 3, 204: 4, 205: 3, 206: 1, 207: 4, 208: 3, 209: 4, 210: 4, 211: 2, 212: 4, 213: 2, 214: 5},  # utsuho
    19: {200: 3, 201: 2, 202: 3, 203: 3, 204: 2, 205: 4, 206: 4, 207: 4, 208: 5, 209: 4, 212: 4},  # suwako
}


def card_cost(char_id: int, card_id: int) -> int:
    """Return base card cost in hand slots (0..5), or 0 for an empty slot or Card 12 (Yoi-goshi)."""
    cid = int(card_id)
    if cid < 0 or cid >= 65535:
        return 0
    if cid == 12:  # 宵越しの銭 (Yoi-goshi): guard-pushback system card, 0 cost in 1.10a
        return 0
    if cid < 200:
        return 1
    return SPELLCARD_COSTS.get(int(char_id), {}).get(cid, 5)


def char_scoped_card_id(char_id: int, card_id: int) -> int:
    """Map (char_id, card_id) into a collision-free [0, CARD_VOCAB_SIZE) embedding index."""
    cid = int(card_id)
    if cid < 0 or cid >= 65535:
        return 0
    if cid < 100:
        return 1 + cid
    ch = int(char_id)
    if 100 <= cid < 256 and 0 <= ch < 20:
        return 101 + ch * 160 + (cid - 100)
    return 0


def hand_card_features(char_id: int, cards: tuple[int, ...]) -> list[float]:
    """9-dim pure self-hand card type, cost, and castability features for v7."""
    valid = [int(c) for c in cards if 0 <= c < 65535]
    hand_count = len(valid)
    c0 = int(cards[0]) if cards else 65535
    c0_valid = 0 <= c0 < 65535
    c0_is_system = float(0 <= c0 < 100)
    c0_is_skill = float(100 <= c0 < 200)
    c0_is_spell = float(200 <= c0 < 65535)
    c0_cost = card_cost(char_id, c0) if c0_valid else 0
    c0_cost_norm = (c0_cost / 5.0) if c0_valid else 0.0
    c0_can_cast = float(c0_valid and hand_count >= c0_cost)
    spell_costs = [card_cost(char_id, c) for c in valid if 200 <= c < 65535]
    any_spell_castable = float(any(hand_count >= sc for sc in spell_costs))
    any_sys_in_hand = float(any(0 <= c < 100 for c in valid))
    min_spell_cost_norm = (min(spell_costs) / 5.0) if spell_costs else 0.0
    return [
        float(c0_valid),
        c0_is_system,
        c0_is_skill,
        c0_is_spell,
        c0_cost_norm,
        c0_can_cast,
        any_spell_castable,
        any_sys_in_hand,
        min_spell_cost_norm,
    ]
