"""Training matches can draw any of a character's four tournament decks: the environment rewrites deck slot 1 of
the headless tree's profiles before the game starts (the match always plays slot 1)."""
import struct
import sys
from pathlib import Path

import pytest

from soku_ai import env as E

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from apply_pro_decks import parse_pf  # noqa: E402


def _blank_profile(path):
    deck = bytes([20]) + struct.pack("<20H", *range(20))
    path.write_bytes(bytes(E.PF_HEADER_BYTES) + deck * (20 * E.PF_DECK_SLOTS))
    return path


def test_pro_decks_cover_every_character_with_four_full_decks():
    decks = E.pro_decks()
    assert sorted(decks) == list(range(20))
    assert all(len(v) == 4 and all(len(d) == 20 for d in v) for v in decks.values())


def test_set_profile_deck_rewrites_only_slot_one_of_that_character(tmp_path):
    pf = _blank_profile(tmp_path / "profile1p.pf")
    cards = E.pro_decks()[18][3]
    E.set_profile_deck(pf, 18, cards)
    _, decks = parse_pf(pf.read_bytes())
    assert decks[18][0] == list(cards)
    assert all(decks[c][s] == list(range(20)) for c in range(20) for s in range(4) if (c, s) != (18, 0))
    stamp = pf.stat().st_mtime_ns
    E.set_profile_deck(pf, 18, cards)                 # same deck again: file left alone
    assert pf.stat().st_mtime_ns == stamp and not list(tmp_path.glob("*.tmp"))


def test_set_profile_deck_refuses_unknown_layouts(tmp_path):
    pf = tmp_path / "odd.pf"
    pf.write_bytes(b"\0" * 100)
    with pytest.raises(ValueError):
        E.set_profile_deck(pf, 0, E.pro_decks()[0][0])
    with pytest.raises(ValueError):
        E.set_profile_deck(_blank_profile(tmp_path / "p.pf"), 0, (1, 2, 3))


def test_match_decks_go_to_the_profile_each_player_reads(tmp_path):
    for name in ("yidhar.pf", "profile1p.pf", "profile2p.pf"):
        _blank_profile(tmp_path / name)
    (tmp_path / "yidhar.pf.orig").write_bytes(b"backup, not a profile in use")
    E.set_match_decks(tmp_path, (18, 2), (3, 1))
    slot1 = lambda name, char: parse_pf((tmp_path / name).read_bytes())[1][char][0]
    for name in ("yidhar.pf", "profile1p.pf"):          # player 1 (verified in a real match: it reads yidhar.pf)
        assert slot1(name, 18) == list(E.pro_decks()[18][3]) and slot1(name, 2) == list(range(20))
    assert slot1("profile2p.pf", 2) == list(E.pro_decks()[2][1]) and slot1("profile2p.pf", 18) == list(range(20))
    assert (tmp_path / "yidhar.pf.orig").read_bytes() == b"backup, not a profile in use"


def test_env_deck_choice_defaults_to_the_first_deck_and_is_validated():
    assert E.HeadlessBattleEnv("vscom", worker=24, p1_char=18, p2_char=3).decks == (0, 0)
    assert E.HeadlessBattleEnv("selfplay", worker=24, p1_char=18, p2_char=3, p1_deck=3, p2_deck=1).decks == (3, 1)
    with pytest.raises(ValueError):
        E.HeadlessBattleEnv("vscom", worker=24, p1_deck=4)


def test_headless_profiles_hold_the_tournament_decks_in_order():
    """`None` must mean "as before": slot k of the shipped profile is tournament deck k."""
    pf = ROOT / "runtime_headless" / "profile" / "profile1p.pf"
    if not pf.is_file():
        pytest.skip("no headless tree")
    _, decks = parse_pf(pf.read_bytes())
    for char in (0, 5, 18):
        assert [sorted(d) for d in decks[char][1:]] == [sorted(d) for d in E.pro_decks()[char][1:]]


def test_random_skill_deck_is_a_legal_deck_with_one_variant_per_skill_slot():
    import random
    from soku_ai.model import skill_card_slot_variant
    rng = random.Random(3)
    seen = set()
    for char in range(20):
        for _ in range(60):
            deck = E.random_skill_deck(char, rng)
            assert len(deck) == 20 and all(deck.count(c) <= 4 for c in deck)
            skills = [c for c in deck if 100 <= c < 200]
            sv = {skill_card_slot_variant(c, char) for c in skills}
            assert None not in sv
            slots = sorted(s for s, _ in sv)
            assert slots == sorted(set(slots)) and len(slots) >= 4      # every slot once, a single variant each
            others = [c for c in deck if not 100 <= c < 200]
            assert any(all(others.count(c) <= list(d).count(c) for c in set(others)) for d in E.pro_decks()[char])
            seen |= {(char, s, v) for s, v in sv}
    assert len({k for k in seen if k[2] > 0}) >= 160            # every alternative skill of every character turns up


def test_explicit_deck_is_written_for_player_two_only(tmp_path):
    import random
    p1, p2 = _blank_profile(tmp_path / 'yidhar.pf'), _blank_profile(tmp_path / 'profile2p.pf')
    deck = E.random_skill_deck(7, random.Random(1))
    E.set_match_decks(tmp_path, (18, 7), (2, deck))
    assert tuple(parse_pf(p2.read_bytes())[1][7][0]) == deck and tuple(parse_pf(p1.read_bytes())[1][18][0]) == E.pro_decks()[18][2]
    env = E.HeadlessBattleEnv('selfplay', worker=63, p1_char=18, p2_char=7, delay=4, delay_min=1, p2_deck=deck)
    assert env.decks == (0, deck)
    with pytest.raises(ValueError):
        E.HeadlessBattleEnv('selfplay', worker=63, p1_char=18, p2_char=7, delay=4, delay_min=1, p2_deck=(1, 2, 3))
