import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_mod():
    spec = importlib.util.spec_from_file_location("apply_pro_decks", ROOT / "scripts/apply_pro_decks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pf_roundtrip_and_patch(tmp_path):
    mod = load_mod()
    header = bytes(range(mod.PF_HEADER_BYTES))
    orig_decks = {c: [[(c * 10 + s) % 210 for _ in range(20)] for s in range(4)] for c in range(20)}
    blob = mod.pack_pf(header, orig_decks)
    assert len(blob) == mod.PF_TOTAL_BYTES
    h2, d2 = mod.parse_pf(blob)
    assert h2 == header and d2 == orig_decks

    # Build a minimal manifest with 20 characters and verify top-ELO selection & patching
    manifest = tmp_path / "manifest.jsonl"
    lines = []
    for c in range(20):
        low_cards = [1] * 20
        high_cards = [12, 12, 13, 13, 100, 100, 104, 104, 104, 104, 200, 200, 201, 201, 202, 202, 203, 203, 204, c]
        lines.append(json.dumps({
            "id": 1000 + c, "serverCharacter": c, "serverCharacterName": f"c{c}",
            "serverUserElo": 1500.0, "serverCards": low_cards,
            "clientCharacter": c, "clientCharacterName": f"c{c}",
            "clientUserElo": 2100.0 + c, "clientCards": high_cards,
        }))
    manifest.write_text("\n".join(lines), encoding="utf-8")

    pro = mod.extract_pro_decks(manifest)
    assert pro[0][0]["elo"] == 2100.0
    assert pro[0][0]["cards"] == sorted([12, 12, 13, 13, 100, 100, 104, 104, 104, 104, 200, 200, 201, 201, 202, 202, 203, 203, 204, 0])
    assert pro[0][1]["elo"] == 1500.0

    pf = tmp_path / "profile1p.pf"
    pf.write_bytes(blob)
    mod.patch_pf_file(pf, pro, backup=True)
    assert (tmp_path / "profile1p.pf.orig").read_bytes() == blob
    h3, d3 = mod.parse_pf(pf.read_bytes())
    assert h3 == header
    assert d3[0][0] == pro[0][0]["cards"]
    assert d3[18][0] == pro[18][0]["cards"]


def test_usage_winrate_diversity_and_slot0_floor(tmp_path):
    mod = load_mod()
    # Deck A: high usage (6 sets) but low winrate (17% -> loses Slot 0 to Deck B)
    deck_a = [10] * 4 + [12] * 2 + [101] * 4 + [104] * 4 + [208] * 2 + [210] * 4
    # Deck B: solid usage (4 sets) and high winrate (75%), differs by >= 4 cards from A -> must take Slot 0
    deck_b = [12] * 2 + [101] * 4 + [104] * 4 + [110] * 3 + [208] * 1 + [209] * 2 + [210] * 4
    # Deck B2: micro-tweak of B (only 1 card changed) -> must be skipped by diversity filter!
    deck_b2 = [12] * 3 + [101] * 4 + [104] * 4 + [110] * 2 + [208] * 1 + [209] * 2 + [210] * 4
    # Deck C: 3 sets, 67% wr, distinct (>= 4 cards from A and B)
    deck_c = [12] * 3 + [104] * 3 + [109] * 4 + [201] * 2 + [209] * 4 + [210] * 4
    # Deck D: 2 sets, 100% wr, distinct
    deck_d = [0] * 2 + [13] * 4 + [105] * 4 + [108] * 4 + [203] * 4 + [204] * 2
    # Deck OneSetSpam: 10 games in ONE setId -> only 1 distinct set, must lose to multi-set decks
    deck_spam = [1] * 20

    lines = []
    rid = 1
    for c in range(20):
        def add(cards, elo, sid, won):
            nonlocal rid
            lines.append(json.dumps({
                "id": rid, "setId": sid,
                "serverCharacter": c, "serverCharacterName": f"c{c}",
                "serverUserElo": elo, "serverRounds": 2 if won else 0, "serverCards": cards,
                "clientCharacter": c, "clientCharacterName": f"c{c}",
                "clientUserElo": 1500.0, "clientRounds": 0 if won else 2, "clientCards": [2] * 20,
            }))
            rid += 1

        for s in range(6):
            add(deck_a, 1950.0, f"a_{c}_{s}", won=(s == 0))          # 6 sets, 17% wr
        for s in range(4):
            add(deck_b, 1960.0, f"b_{c}_{s}", won=(s != 0))          # 4 sets, 75% wr
        for s in range(4):
            add(deck_b2, 1960.0, f"b2_{c}_{s}", won=(s != 0))        # 4 sets, 75% wr, diff=1 vs B
        for s in range(3):
            add(deck_c, 1940.0, f"c_{c}_{s}", won=(s != 0))          # 3 sets, 67% wr
        for s in range(2):
            add(deck_d, 1930.0, f"d_{c}_{s}", won=True)              # 2 sets, 100% wr
        for _ in range(10):
            add(deck_spam, 1930.0, f"spam_{c}", won=True)            # 1 set, 10 games at same Elo as D

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(lines), encoding="utf-8")
    pro = mod.extract_pro_decks(manifest)

    slots = [d["cards"] for d in pro[0]]
    assert slots[0] == sorted(deck_b)          # Slot 0 prefers winrate >= 45% over low-wr high-set deck_a
    assert sorted(deck_b2) not in slots        # micro-tweak (diff=1) rejected
    assert sorted(deck_spam) not in slots      # single-set marathon does not beat multi-set decks
    for i in range(4):
        for j in range(i + 1, 4):
            assert mod.multiset_diff(slots[i], slots[j]) >= 4


def test_refuses_modifying_yidhar_gui_profile(tmp_path):
    import pytest
    mod = load_mod()
    gui_dir = tmp_path / "runtime_gui_fixed" / "profile"
    gui_dir.mkdir(parents=True)
    yidhar = gui_dir / "yidhar.pf"
    yidhar.write_bytes(b"\x00" * mod.PF_TOTAL_BYTES)
    with pytest.raises(PermissionError):
        mod.patch_pf_file(yidhar, {c: [{"cards": [0] * 20}] * 4 for c in range(20)})
