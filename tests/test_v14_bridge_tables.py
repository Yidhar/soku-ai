"""Comprehensive unit, ABI, fairness, and parity tests for V14 bridge, wire EXT_V14, cards, tables_v14,
weather_table V14, game_knowledge V14, tail4_v14, persistent_pe v14_all, and object_triggers_v14."""
from __future__ import annotations

import dataclasses
import struct
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import cards
from soku_ai import game_knowledge as gk
from soku_ai import object_triggers as ot
from soku_ai import persistent_pe as pe
from soku_ai import protocol as w
from soku_ai import tables_v13 as t13
from soku_ai import tables_v14 as t14
from soku_ai import tail4
from soku_ai import weather_table as wt

REPO = Path(__file__).resolve().parents[1]
BUILD_DIR = REPO / "build" / "native"
FIXTURE = BUILD_DIR / "wire_fixture.exe"


def _sample_v14_players():
    p0 = w.ExtPlayerV14(
        deck_remaining=14,
        hand_card_used=6,
        has_spotlight=1,
        confusion_timer=180,
        magic_potion_timer=240.5,
        stopwatch_timer=95,
        skill_levels_raw=bytes(i % 5 for i in range(16)),
        charged_attack=1,
        red_hp=8250,
        flight_speed=11.5,
        flight_angle=-45.0,
        melee_invul_timer=12,
        grab_invul_timer=8,
        projectile_invul_timer=-1,
        superarmor_damage_taken=1750,
        skill_cancel_count=3,
        skill_cancels_used=(1, 0, 1, 0, 1),
        river_mist_counter=420,
        river_mist_speed=-2.25,
        spell_stop_counter=45,
    )
    p1 = w.ExtPlayerV14(
        deck_remaining=20,
        hand_card_used=0,
        has_spotlight=0,
        confusion_timer=-1,
        magic_potion_timer=0.0,
        stopwatch_timer=0,
        skill_levels_raw=bytes([4] + [0] * 14 + [2]),
        charged_attack=0,
        red_hp=10000,
        flight_speed=0.0,
        flight_angle=135.0,
        melee_invul_timer=0,
        grab_invul_timer=15,
        projectile_invul_timer=30,
        superarmor_damage_taken=0,
        skill_cancel_count=1,
        skill_cancels_used=(0, 1, 0, 0, 0),
        river_mist_counter=-10,
        river_mist_speed=3.5,
        spell_stop_counter=0,
    )
    return (p0, p1)


# ---------------------------------------------------------------------------------------------------
# 1. C++ Bridge, Wire EXT_V14 & build_cache_blocks / blocks_v13 Round-Trip
# ---------------------------------------------------------------------------------------------------

def test_wire_v14_struct_sizes_fairness_partition_and_round_trip():
    assert w.EXT_V14 == 0x10
    assert w.EXT_PLAYER_V14.size == 62
    all_fields = {f.name for f in dataclasses.fields(w.ExtPlayerV14)}
    fair = set(w.EXT_V14_ACTOR_FAIR_FIELDS)
    ctde = set(w.EXT_V14_CTDE_ONLY_FIELDS)
    assert len(fair) == 11 and len(ctde) == 9
    assert {"charged_attack", "red_hp", "flight_speed", "flight_angle"}.issubset(fair)
    assert fair.isdisjoint(ctde)
    assert fair | ctde == all_fields

    v14_pair = _sample_v14_players()
    base_v1 = w.Ext(seq=9, time=500, stage=3, stage2=4, bgm=7, flags=0)
    raw_v1 = w.encode_ext(base_v1)
    dec_v1 = w.decode_ext(9, raw_v1[16:])
    assert dec_v1 == base_v1 and dec_v1.v14 is None

    # EXT_OBJ_V2 | EXT_V14 (no net)
    e_v14 = replace(base_v1, flags=w.EXT_OBJ_V2 | w.EXT_V14, v14=v14_pair)
    raw_v14 = w.encode_ext(e_v14)
    assert len(raw_v14) == len(raw_v1) + 2 * 62
    assert w.decode_ext(9, raw_v14[16:]) == e_v14

    # EXT_OBJ_V2 | EXT_NET | EXT_CONFIRMED | EXT_V14
    net = w.ExtNet(local_delay=2, spec_frames=4, rollback_depth=3, rollbacks=1, stall_ticks=5,
                   giuroll=3, is_host=1, confirmed_frame=495, confirmed_count=0)
    e_full = replace(base_v1, flags=w.EXT_OBJ_V2 | w.EXT_NET | w.EXT_CONFIRMED | w.EXT_V14, net=net, v14=v14_pair)
    raw_full = w.encode_ext(e_full)
    assert len(raw_full) == len(raw_v1) + 8 + 5 + 2 * 62
    assert w.decode_ext(9, raw_full[16:]) == e_full

    # Kind-7 ConfirmedFrame with EXT_V14
    snap = w.ConfirmedFrame(
        frame=500,
        state=w.Frame(9, 21, (w.Fighter(hp=9000), w.Fighter(hp=8500))),
        ext=e_v14,
    )
    pk7 = w.encode_confirmed(9, snap)
    assert w.decode_confirmed(9, pk7[16:]) == snap

    # Error handling
    with pytest.raises(ValueError, match="v14"):
        w.encode_ext(replace(base_v1, v14=v14_pair))                   # v14 without flag
    with pytest.raises(ValueError, match="v14"):
        w.encode_ext(replace(base_v1, flags=w.EXT_V14))                # flag without v14
    with pytest.raises(ValueError, match="v14"):
        w.encode_ext(replace(e_v14, v14=(v14_pair[0],)))               # wrong cardinality
    with pytest.raises(ValueError, match="v14"):
        w.decode_ext(9, raw_v14[16:-1])                                # truncated v14 block
    with pytest.raises(ValueError):
        w.decode_ext(9, raw_v14[16:] + b"\x00")                        # trailing garbage


@pytest.mark.skipif(not FIXTURE.is_file(), reason="native fixture not built")
def test_msvc_wire_fixture_ext_v14_and_ext_net_v14():
    for artifact in ("soku_bridge.dll", "soku_null.dll", "wire_fixture.exe", "null_fixture.exe"):
        assert (BUILD_DIR / artifact).is_file(), f"missing compiled artifact {artifact}"

    want_p0, want_p1 = _sample_v14_players()
    for cmd, expect_flags, expect_net in (
        ("ext-v14", w.EXT_OBJ_V2 | w.EXT_V14, False),
        ("ext-net-v14", w.EXT_OBJ_V2 | w.EXT_NET | w.EXT_CONFIRMED | w.EXT_V14, True),
    ):
        raw = subprocess.check_output([str(FIXTURE), cmd])
        assert w.HEADER.unpack_from(raw) == (w.MAGIC, 3, 6, len(raw) - 16, 0x12345678)
        e = w.decode_ext(0x12345678, raw[16:])
        assert e.flags == expect_flags
        assert (e.net is not None) == expect_net
        assert e.v14 == (want_p0, want_p1)
        assert w.encode_ext(e) == raw
        if expect_net:
            assert e.net == w.ExtNet(2, 5, 4, 3, 0x0102, 3, 1, 4321, 0)


def test_bridge_cpp_offsets_and_flight_timer_fix():
    src = (REPO / "cpp" / "soku_bridge" / "bridge.cpp").read_text(encoding="utf-8")
    # True flightTimer (+0x7D6) and grazeTimer (+0x522) read directly; never cast to buggy v2::Player::flightTimer
    assert "flightTimer" not in src.split("void capture(")[1].split("void extBoxes(")[0].replace("//", "") or \
        "reinterpret_cast<S::v2::Player&>(c).flightTimer" not in src
    assert "rd<i16>(raw,0x7D6)" in src
    assert "rd<i16>(raw,0x522)" in src
    # Verify all required V14 + P2-4 memory offsets and compile-time static_assert proofs
    for off in ("0x5C0", "0x60C", "0x4CD", "0x524", "0x848", "0x84C", "0x6A4",
                "0x7F4", "0x498", "0x7DC", "0x7E0",
                "0x51C", "0x51E", "0x520", "0x188", "0x4C8", "0x800", "0x4D4", "0x74C", "0x4A6"):
        assert off in src, f"missing offset {off} in bridge.cpp"
    for proof in (
        "offsetof(S::CharacterManager,chargedAttack)==0x7F4",
        "offsetof(S::v2::Player,redHP)==0x498",
        "offsetof(S::v2::Player,flightSpeed)-0x10==0x7DC",
        "offsetof(S::v2::Player,flightAngle)-0x10==0x7E0",
        "offsetof(S::v2::Player,chargedAttack)-0x10==0x7F4",
        "sizeof(S::KeyInput)==0x28",
    ):
        assert proof in src, f"missing static_assert proof {proof} in bridge.cpp"
    # Fairness check: bridge never reads undrawn deck card IDs (only scalar deck.size at +0x5C0)
    assert "deckInfo.deck[" not in src and "deckInfo.deck.at" not in src


def test_build_cache_blocks_ext_v14_and_legacy_round_trip(tmp_path):
    """P0-1 + P2-4 end-to-end round-trip: scripts/build_cache_blocks.py -> blocks_v13.Block
    covers EXT_V14, EXT_NET|EXT_CONFIRMED|EXT_V14, mixed v14/v2 blocks, AND legacy extcols_v1 blocks."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import build_cache_blocks as bcb  # noqa: E402
    from soku_ai import blocks_v13 as b13  # noqa: E402

    shards_dir = tmp_path / "shards"
    ext_dir = tmp_path / "ext"
    out_v14 = tmp_path / "out_v14"
    out_v1 = tmp_path / "out_v1"
    shards_dir.mkdir()
    ext_dir.mkdir()

    def _write_match(stem, frames, exts, p1_char=0, p2_char=5, pids=(101, 202)):
        wbuf = bytearray()
        woff = [0]
        for fr in frames:
            wbuf.extend(w.encode(fr))
            woff.append(len(wbuf))
        np.savez(
            shards_dir / f"{stem}.npz",
            wire=np.frombuffer(wbuf, dtype=np.uint8),
            offsets=np.asarray(woff, dtype=np.int64),
            match_id=stem,
            p1_char=p1_char,
            p2_char=p2_char,
            p1_elo=1800.0,
            p2_elo=1750.0,
            elo=1800,
            side=0,
            p1_pid=pids[0],
            p2_pid=pids[1],
            wire_version=w.VERSION,
            winner="p1",
            source_rep=f"{stem}.rep",
        )
        ebuf = bytearray()
        eoff = [0]
        for ex in exts:
            ebuf.extend(w.encode_ext(ex))
            eoff.append(len(ebuf))
        np.savez(
            ext_dir / f"{stem}.npz",
            ext=np.frombuffer(ebuf, dtype=np.uint8),
            offsets=np.asarray(eoff, dtype=np.int64),
        )

    v14_pair = _sample_v14_players()
    obj0 = w.ExtObject(
        id=0x11223344, x=500.0, y=40.0, vx=4.5, vy=-1.5, frame=12, image=314,
        frame_flags=0, attack_flags=0x42000E, action=849, hp=100, hitstop=0, direction=1,
        n_attack=1, n_hurt=1, hurt_rot=0, attack_rot=1, active=1,
        hurt=((490, -80, 510, 0),), attack=((500, -70, 540, -10),), attack_rot_box=((-5, -5, 5, 5),),
        collision_type=0, collision_limit=1, prev_collision_type=0, prev_collision_limit=1,
        graze_counter=0, projectile_hits=0,
    )
    ep0 = w.ExtFighter(frame=7, image=100, frame_flags=0x21, attack_flags=0, hitstop=2,
                       card_count=3, card_gauge=250, skills=bytes([0, 2, 4] + [255] * 13),
                       card_cost=(1, 2, 3, 65535, 65535), key_valid=1, tail_len=4)
    ep1 = w.ExtFighter(frame=15, image=200, frame_flags=0x01, attack_flags=0x400000, hitstop=0,
                       card_count=2, card_gauge=120, skills=bytes([1] + [255] * 15),
                       card_cost=(2, 4, 65535, 65535, 65535), key_valid=1, tail_len=4)

    # Match 1: EXT_OBJ_V2 | EXT_V14 (4 frames)
    f1 = [w.Frame(seq=i + 1, weather=0, players=(w.Fighter(x=400 + i, character=0, flight=15),
                                                 w.Fighter(x=800 - i, face=-1, character=5, flight=0))) for i in range(4)]
    e1 = [w.Ext(seq=i + 1, time=100 + i, stage=1, stage2=1, bgm=2, flags=w.EXT_OBJ_V2 | w.EXT_V14,
                players=(ep0, ep1), objects=((obj0,) if i == 1 else (), ()),
                object_totals=(1 if i == 1 else 0, 0), v14=v14_pair) for i in range(4)]
    _write_match("m01_v14", f1, e1, p1_char=0, p2_char=5)

    # Match 2: EXT_OBJ_V2 | EXT_NET | EXT_CONFIRMED | EXT_V14 (3 frames)
    net = w.ExtNet(local_delay=2, spec_frames=3, rollback_depth=1, rollbacks=1, stall_ticks=0,
                   giuroll=3, is_host=1, confirmed_frame=198, confirmed_count=0)
    f2 = [w.Frame(seq=i + 1, weather=13, players=(w.Fighter(x=500, character=3), w.Fighter(x=700, face=-1, character=18)))
          for i in range(3)]
    e2 = [w.Ext(seq=i + 1, time=200 + i, flags=w.EXT_OBJ_V2 | w.EXT_NET | w.EXT_CONFIRMED | w.EXT_V14,
                players=(ep0, ep1), objects=((), ()), object_totals=(0, 0), net=net, v14=v14_pair) for i in range(3)]
    _write_match("m02_net_v14", f2, e2, p1_char=3, p2_char=18)

    # Match 3: Legacy EXT_OBJ_V2 only (no EXT_V14, 3 frames)
    f3 = [w.Frame(seq=i + 1, weather=0, players=(w.Fighter(x=450, character=1), w.Fighter(x=750, face=-1, character=4)))
          for i in range(3)]
    e3 = [w.Ext(seq=i + 1, time=300 + i, flags=w.EXT_OBJ_V2, players=(ep0, ep1), objects=((), ()),
                object_totals=(0, 0), v14=None) for i in range(3)]
    _write_match("m03_legacy", f3, e3, p1_char=1, p2_char=4)

    # 1) Mixed block with EXT_V14 + EXT_NET|EXT_CONFIRMED|EXT_V14 + legacy -> format "extcols_v2"
    rep = bcb.build_block(REPO, "blk_v14", ["m01_v14", "m02_net_v14", "m03_legacy"],
                          shards_dir, ext_dir, out_v14, workers=1, nondet=set(), check=50)
    assert rep["format"] == b13.FORMAT_V2 and rep["has_v14"] is True
    assert rep["with_ext"] == 3 and rep["with_v14"] == 2 and rep["roundtrip_frames"] == 10

    blk = b13.Block(out_v14 / "blk_v14", mmap=False)
    assert blk.format == b13.FORMAT_V2 and blk.has_v14 is True and blk.x.has_v14 is True
    assert blk.x.v14_ok.tolist() == [True] * 7 + [False] * 3
    # Verify ALL 20 ExtPlayerV14 fields (including 4 new P2-4 fields) + zero-copy p_v14_* aliases
    for fname in b13.V14_PLAYER_FIELDS:
        arr = getattr(blk.x, "p_" + fname)
        alias = getattr(blk.x, "p_v14_" + fname)
        assert arr is alias
        for s in (0, 1):
            want = getattr(v14_pair[s], fname)
            if fname == "skill_levels_raw":
                want = np.frombuffer(want, dtype=np.uint8)
            assert np.array_equal(arr[0, s], np.asarray(want, dtype=arr.dtype)), f"mismatch on p_{fname}[0,{s}]"
            assert np.array_equal(arr[4, s], np.asarray(want, dtype=arr.dtype)), f"mismatch on net+v14 p_{fname}[4,{s}]"
            assert np.all(arr[7:, s] == 0), f"legacy match frames must be zero for p_{fname}"
    assert int(blk.x.p_charged_attack[0, 0]) == 1 and int(blk.x.p_charged_attack[0, 1]) == 0
    assert int(blk.x.p_red_hp[0, 0]) == 8250 and int(blk.x.p_red_hp[0, 1]) == 10000
    assert float(blk.x.p_flight_speed[0, 0]) == pytest.approx(11.5)
    assert float(blk.x.p_flight_angle[0, 0]) == pytest.approx(-45.0)
    assert float(blk.x.p_flight_angle[0, 1]) == pytest.approx(135.0)

    # 2) Pure legacy block -> format "extcols_v1" still loads cleanly in blocks_v13.Block!
    rep_v1 = bcb.build_block(REPO, "blk_v1", ["m03_legacy"],
                             shards_dir, ext_dir, out_v1, workers=1, nondet=set(), check=10)
    assert rep_v1["format"] == b13.FORMAT and rep_v1["has_v14"] is False
    blk_v1 = b13.Block(out_v1 / "blk_v1", mmap=False)
    assert blk_v1.format == b13.FORMAT and blk_v1.has_v14 is False and blk_v1.x.has_v14 is False
    assert blk_v1.x.v14_ok.shape == (3,) and not blk_v1.x.v14_ok.any()


# ---------------------------------------------------------------------------------------------------
# 2. Cards & tables_v14
# ---------------------------------------------------------------------------------------------------

def test_cards_yoi_goshi_cost_zero():
    for ch in range(20):
        assert cards.card_cost(ch, 12) == 0
        assert t14.CARD_COST_V14[t14.card_row(ch, 12)] == 0
    for sys_id in cards.SYSTEM_CARD_IDS:
        assert cards.card_cost(0, sys_id) == (0 if sys_id == 12 else 1)
    assert cards.card_cost(5, 65535) == 0
    # hand_card_features treats Card 12 as 0 cost and castable even with 1 card
    feats = cards.hand_card_features(5, (12, 65535, 65535, 65535, 65535))
    assert feats[0] == 1.0 and feats[1] == 1.0 and feats[4] == 0.0 and feats[5] == 1.0


def test_tables_v14_completeness_218_spells_11_restored_cols_and_rebuild(tmp_path):
    assert t14.N_CARD == 483 == t13.N_CARD
    assert t14.CARD_STATIC_DIM == 62
    assert t14.CARD_SEM_V14.shape == (483, 62)
    assert t14.CARD_SEM_V14.dtype == np.float32
    assert t14.CARD_META_V14.shape == (483, 11)
    assert t14.META_IS_COUNTER == 10
    assert t14.CARD_HAS_GROUND_ACT_V14.shape == (483,)
    assert t14.CARD_IS_COUNTER_V14.shape == (483,)
    assert t14.CARD_HAS_GROUND_ACT_V14[0] == 0                           # row 0 = padding
    assert t14.CARD_IS_COUNTER_V14[0] == 0                               # row 0 = padding
    assert not t14.CARD_SEM_V14[0].any()                                 # row 0 = padding
    assert np.array_equal(t14.CARD_KEYS, t13.CARD_KEYS)                  # identical row ids to V13

    col = t14.CARD_SEM_COL
    kinds = t14.CARD_KIND_V14[1:]
    sys_rows = np.nonzero(kinds == 0)[0] + 1
    skill_rows = np.nonzero(kinds == 1)[0] + 1
    spell_rows = np.nonzero(kinds == 2)[0] + 1
    assert (len(sys_rows), len(skill_rows), len(spell_rows)) == (21, 243, 218)

    # All 11 restored CARD_SEM columns match V13 exactly and are non-zero!
    restored_11 = (
        "slot0", "slot1", "slot2", "slot3", "slot4",
        "variant0", "variant1", "variant2",
        "sys_permanent", "sys_usable_in_guard", "sys_invincible",
    )
    v13_col = {n: i for i, n in enumerate(t13.CARD_SEM_NAMES)}
    for name in restored_11:
        v14_c = t14.CARD_SEM_V14[:, col[name]]
        v13_c = t13.CARD_SEM[:, v13_col[name]]
        assert v14_c.sum() > 0, f"restored column {name} is all-zero"
        assert np.array_equal(v14_c, v13_c), f"restored column {name} diverged from V13"

    # All 21/21 system cards hit exactly one split system bucket + 21 orthogonal sys_id_0..sys_id_20 one-hots
    bucket_cols = [col[f"sys_{b}"] for b in (
        "escape_wu", "guard_cancel", "shield_armor", "mobility_cancel", "buff_heal", "weather_toggle", "offense_trap"
    )]
    assert np.all(t14.CARD_SEM_V14[sys_rows][:, bucket_cols].sum(axis=1) == 1.0)
    sys_id_cols = [col[f"sys_id_{i}"] for i in range(21)]
    assert sys_id_cols == list(range(40, 61))
    sys_ordered = [t14.card_row(0, i) for i in range(21)]
    assert np.array_equal(t14.CARD_SEM_V14[sys_ordered][:, sys_id_cols], np.eye(21, dtype=np.float32))
    assert not t14.CARD_SEM_V14[skill_rows][:, sys_id_cols].any()
    assert not t14.CARD_SEM_V14[spell_rows][:, sys_id_cols].any()
    assert len({tuple(t14.CARD_SEM_V14[r].tolist()) for r in sys_ordered}) == 21  # every system card distinct!
    assert t14.CARD_SEM_V14[t14.card_row(0, 0), col["sys_escape_wu"]] == 1.0
    assert t14.CARD_SEM_V14[t14.card_row(0, 0), col["sys_invincible"]] == 1.0
    assert t14.CARD_SEM_V14[t14.card_row(0, 12), col["sys_guard_cancel"]] == 1.0
    assert t14.CARD_SEM_V14[t14.card_row(0, 12), col["sys_usable_in_guard"]] == 1.0
    assert t14.CARD_SEM_V14[t14.card_row(0, 13), col["sys_guard_cancel"]] == 1.0
    assert t14.CARD_SEM_V14[t14.card_row(0, 13), col["sys_usable_in_guard"]] == 1.0
    assert t14.CARD_SEM_V14[t14.card_row(0, 13), col["sys_invincible"]] == 1.0

    # Addendum A + Wave 2 (#2): verified ground/air/guard legality for ALL 21 system cards & 243 skills (th123.exe)
    for cid in range(21):
        r = t14.card_row(0, cid)
        if cid in (12, 13):
            assert t14.CARD_HAS_GROUND_ACT_V14[r] == 0
            assert t14.CARD_HAS_AIR_ACT_V14[r] == 0
            assert t14.CARD_USABLE_IN_GUARD_V14[r] == 1
        else:
            assert t14.CARD_HAS_GROUND_ACT_V14[r] == 1
            assert t14.CARD_HAS_AIR_ACT_V14[r] == 0
            assert t14.CARD_USABLE_IN_GUARD_V14[r] == 0
    assert np.all(t14.CARD_HAS_GROUND_ACT_V14[skill_rows] == 1)
    assert int(t14.CARD_HAS_AIR_ACT_V14[skill_rows].sum()) == 113
    # Spot-check key air-legal vs strictly ground-only skills from th123.exe
    assert t14.CARD_HAS_AIR_ACT_V14[t14.card_row(5, 111)] == 1    # Youmu sole air-legal skill
    assert t14.CARD_HAS_AIR_ACT_V14[t14.card_row(5, 100)] == 0    # Youmu 11/12 ground-only
    assert t14.CARD_HAS_AIR_ACT_V14[t14.card_row(12, 102)] == 1   # Komachi air-legal
    assert t14.CARD_HAS_AIR_ACT_V14[t14.card_row(12, 100)] == 0   # Komachi ground-only
    assert t14.CARD_HAS_AIR_ACT_V14[t14.card_row(11, 108)] == 0   # Aya sole ground-only skill
    assert t14.CARD_HAS_AIR_ACT_V14[t14.card_row(11, 100)] == 1   # Aya air-legal
    assert t14.CARD_HAS_AIR_ACT_V14[t14.card_row(4, 114)] == 0    # Patchouli 5th-slot skill ground-only

    # All 218/218 spells auto-populated and non-zero from game_knowledge_v2.npz!
    spell_pat_start = col["spell_has_air_act"]
    spell_pat_end = col["spell_af_guard"] + 1
    assert spell_pat_end - spell_pat_start == 15
    assert np.all(t14.CARD_SEM_V14[spell_rows, spell_pat_start:spell_pat_end].any(axis=1))
    assert np.all(t14.CARD_SEM_V14[spell_rows, col["spell_recovery"]] > 0.0)
    assert int(t14.CARD_SEM_V14[spell_rows, col["spell_has_air_act"]].sum()) == 61
    assert int(t14.CARD_HAS_AIR_ACT_V14[spell_rows].sum()) == 61
    # Every spell gets exactly one mutually-exclusive primary type among melee / projectile / buff
    cat3 = t14.CARD_SEM_V14[spell_rows][:, [col["is_melee_spell"], col["is_projectile_spell"], col["is_buff_spell"]]]
    assert np.all(cat3.sum(axis=1) == 1.0)
    # Iconic spell spot checks + P0-7 full semantic repair verification
    happou = t14.card_row(0, 206)  # Reimu Happou reversal
    assert t14.CARD_SEM_V14[happou, col["spell_ff_invul_startup"]] == 1.0
    assert t14.CARD_SEM_V14[happou, col["is_reversal_spell"]] == 1.0
    assert t14.CARD_INVINCIBLE_V14[happou] == 1 and t14.CARD_IS_REVERSAL_V14[happou] == 1
    assert t14.CARD_SEM_V14[happou, col["spell_startup"]] == pytest.approx(0.0)

    # P0-7 + Addendum A: Youmu 208 Rokkon (seq=0 pose=6 parry 0x38001) MUST be reversal == 1 AND is_counter_spell == 1!
    rokkon = t14.card_row(5, 208)
    assert col["is_counter_spell"] == 61
    assert t14.CARD_SEM_V14[rokkon, col["is_reversal_spell"]] == 1.0
    assert t14.CARD_IS_REVERSAL_V14[rokkon] == 1
    assert t14.CARD_SEM_V14[rokkon, col["is_counter_spell"]] == 1.0
    assert t14.CARD_IS_COUNTER_V14[rokkon] == 1
    assert int(t14.CARD_IS_COUNTER_V14.sum()) == 1
    assert int(t14.CARD_SEM_V14[:, col["is_counter_spell"]].sum()) == 1
    for neg_ch, neg_cid in ((13, 208), (3, 209), (8, 205), (12, 204), (17, 208), (0, 206)):
        nr = t14.card_row(neg_ch, neg_cid)
        assert t14.CARD_IS_COUNTER_V14[nr] == 0
        assert t14.CARD_SEM_V14[nr, col["is_counter_spell"]] == 0.0
    assert t14.CARD_SEM_V14[t14.card_row(13, 208), col["is_buff_spell"]] == 1.0  # Iku 600f guard-cancel install buff
    assert t14.CARD_SEM_V14[rokkon, col["spell_ff_postflash_invul"]] == pytest.approx(20.0 / 30.0)
    assert t14.CARD_SEM_V14[rokkon, col["spell_startup"]] == pytest.approx(5.0 / 60.0)

    # P0-7: Non-reversal spells & non-invul grabs MUST have is_reversal_spell == 0!
    for ch, cid in (
        (18, 200), (18, 201), (18, 214),  # Utsuho Mega/Giga Flare / Abyss Nova
        (4, 203),                         # Patchouli Royal Flare
        (1, 200), (1, 202), (1, 215),     # Marisa Master/Final Spark / Orreries
        (2, 201), (2, 204),               # Sakuya Private Square / Sakuya's World
        (9, 201), (9, 204), (9, 208),     # Suika non-invul grabs
        (12, 201), (14, 201), (17, 209),  # Komachi / Tenshi / Meiling non-invul grabs
    ):
        r = t14.card_row(ch, cid)
        assert t14.CARD_SEM_V14[r, col["is_reversal_spell"]] == 0.0, f"({ch},{cid}) falsely marked reversal"
        assert t14.CARD_IS_REVERSAL_V14[r] == 0

    # P0-7 + Wave 2 (#6): Buff / install / time-stop / utility spells MUST be is_buff_spell == 1 and is_projectile_spell == 0!
    for ch, cid in (
        (0, 219), (1, 215), (2, 201), (2, 204), (2, 209), (2, 211), (2, 212),
        (4, 205), (5, 202), (5, 205), (6, 208), (7, 219), (9, 204), (9, 205),
        (10, 209), (10, 211), (11, 202), (11, 207), (13, 207), (13, 208),
        (14, 206), (16, 210), (18, 211), (18, 214),
    ):
        r = t14.card_row(ch, cid)
        assert t14.CARD_SEM_V14[r, col["is_buff_spell"]] == 1.0, f"({ch},{cid}) must be is_buff_spell=1"
        assert t14.CARD_SEM_V14[r, col["is_projectile_spell"]] == 0.0, f"({ch},{cid}) must NOT be projectile"
    assert int(t14.CARD_SEM_V14[spell_rows, col["is_buff_spell"]].sum()) == 32

    # P0-7: Unified pre-flash spell_startup scale across has_attack==1 (Mirai 10f, Rokkon 5f) & has_attack==0 (Marisa 200 8f, Royal Flare 33f)
    mirai = t14.card_row(5, 203)   # Youmu Mirai Eigouzan melee spell
    assert t14.CARD_SEM_V14[mirai, col["spell_has_attack"]] == 1.0
    assert t14.CARD_SEM_V14[mirai, col["is_melee_spell"]] == 1.0
    assert t14.CARD_SEM_V14[mirai, col["spell_damage"]] == pytest.approx(2.0)
    assert t14.CARD_SEM_V14[mirai, col["spell_startup"]] == pytest.approx(10.0 / 60.0)
    assert t14.CARD_SEM_V14[t14.card_row(1, 200), col["spell_startup"]] == pytest.approx(8.0 / 60.0)
    assert t14.CARD_SEM_V14[t14.card_row(4, 203), col["spell_startup"]] == pytest.approx(33.0 / 60.0)

    # P0-7 + Addendum A + Wave 2 (#2/#3): Air-only spells Suwako 207 & Aya 203 have (g=0,a=1);
    # 8 verified th123.exe spell ground/air overrides; 19 neutral sys (1,0), 2 guard-only sys 12/13 (0,0), 243 skills (243g/113a).
    for (ch, cid), (eg, ea) in (
        ((19, 207), (0, 1)),
        ((11, 203), (0, 1)),
        ((1, 203), (1, 1)), ((1, 205), (1, 1)), ((1, 207), (1, 1)), ((1, 211), (1, 1)),
        ((6, 206), (1, 1)),
        ((0, 219), (1, 0)), ((19, 208), (1, 0)),
    ):
        r = t14.card_row(ch, cid)
        assert t14.CARD_HAS_GROUND_ACT_V14[r] == eg, f"({ch},{cid}) ground mismatch"
        assert t14.CARD_HAS_AIR_ACT_V14[r] == ea, f"({ch},{cid}) air mismatch"
        assert t14.CARD_SEM_V14[r, col["spell_has_air_act"]] == float(ea)
    assert int(t14.CARD_HAS_GROUND_ACT_V14[spell_rows].sum()) == 216
    assert int(t14.CARD_HAS_GROUND_ACT_V14[sys_rows].sum()) == 19
    assert int(t14.CARD_HAS_AIR_ACT_V14[sys_rows].sum()) == 0
    assert np.all(t14.CARD_HAS_GROUND_ACT_V14[skill_rows] == 1)
    assert int(t14.CARD_HAS_AIR_ACT_V14[skill_rows].sum()) == 113

    # Wave 2 (#8): V14 N_OBJ_ACT == 892 mapping 1016->890 & 1020->891 while V13 tables_v13 stays 890!
    assert t13.N_OBJ_ACT == 890 and t14.N_OBJ_ACT == 892
    assert t14.OBJ_ACT_FROZEN_FROG == 890 and t14.OBJ_ACT_CATFISH == 891
    for ch in (0, 5, 16, 19):
        assert t14.obj_act_row(ch, 1016) == 890 and int(t14.obj_act_index(ch, 1016)) == 890
        assert t14.obj_act_row(ch, 1020) == 891 and int(t14.obj_act_index(ch, 1020)) == 891
        assert t14.obj_act_row(ch, 1110) == 0 and int(t14.obj_act_index(ch, 1110)) == 0
    for ch, oact in ((0, 800), (3, 849), (5, 899), (14, 817), (19, 816), (-1, 800), (20, 800)):
        assert t14.obj_act_row(ch, oact) == int(t14.obj_act_index(ch, oact))

    # Scalar card_row / act_row == vectorized card_index / act_index
    for ch in (0, 4, 5, 18, 19):
        for cid in (0, 12, 13, 100, 104, 200, 206, 65535, -1):
            assert t14.card_row(ch, cid) == int(t14.card_index(ch, cid))
        for act in (0, 97, 197, 300, 500, 600, 799, 800, -1):
            assert t14.act_row(ch, act) == int(t14.act_index(ch, act))

    # Reproducibility: rebuilding via tools/build_tables_v14.py matches shipped tables_v14.npz bit-for-bit
    import sys
    sys.path.insert(0, str(REPO / "tools"))
    import build_tables_v14 as bt14  # noqa: E402
    out_npz = tmp_path / "tables_v14.npz"
    out_json = tmp_path / "tables_v14_cards.json"
    assert bt14.build(out_npz=out_npz, out_json=out_json) == (4921, 482)
    z = np.load(out_npz)
    assert np.array_equal(z["card_sem_v14"], t14.CARD_SEM_V14)
    assert np.array_equal(z["card_meta_v14"], t14.CARD_META_V14)


# ---------------------------------------------------------------------------------------------------
# 3. Weather V14
# ---------------------------------------------------------------------------------------------------

def test_weather_table_v14_split_effects_max_counter_and_aurora_fairness():
    # V13 backwards compat untouched
    assert len(wt.EFFECTS) == 18 and wt.EFFECT_TABLE.shape == (23, 18) and wt.WEATHER_DIM == 27
    # V14 split effects
    assert len(wt.EFFECTS_V14) == 21 and wt.EFFECT_TABLE_V14.shape == (23, 21) and wt.WEATHER_DIM_V14 == 47
    assert "other_effect" not in wt.EFFECTS_V14
    for wid, eff in ((1, "drizzle_spell_up"), (7, "snow_gauge_drain"), (17, "scorching_high_atk"),
                     (19, "aurora_unknown"), (20, "aurora_unknown")):
        idx = wt.EFFECTS_V14.index(eff)
        assert wt.EFFECT_TABLE_V14[wid, idx] == 1.0 and wt.EFFECT_TABLE_V14[wid].sum() == 1.0
    # Per-weather true max counters
    assert wt.WEATHER_MAX_COUNTER[wt.SPRING_HAZE] == 500.0
    assert wt.WEATHER_MAX_COUNTER[wt.TEMPEST] == 500.0
    assert wt.WEATHER_MAX_COUNTER[wt.SUN_SHOWER] == 750.0
    assert wt.WEATHER_MAX_COUNTER[wt.RIVER_MIST] == 750.0
    assert wt.WEATHER_MAX_COUNTER[wt.TYPHOON] == 750.0
    assert wt.WEATHER_MAX_COUNTER[0] == 999.0

    # Batch == scalar exact parity across all weathers & modes
    cases = [(w_, d_, c_) for w_ in (0, 1, 5, 7, 8, 10, 11, 12, 13, 17, 19, 20, 21)
             for d_, c_ in ((w_, 375), (19, 400), (8, 500))]
    ws, ds, cs = zip(*cases)
    for mask in (True, False):
        b = wt.weather_features_v14(ws, ds, cs, aurora_mask=mask)
        s = np.asarray([wt.weather_features_v14_one(w_, d_, c_, aurora_mask=mask) for w_, d_, c_ in cases],
                       dtype=np.float32)
        assert np.array_equal(b, s)

    # Typhoon & Tempest remaining normalized by true max counter (750 and 500)
    typh = wt.weather_features_v14_one(13, 13, 375, aurora_mask=True)
    temp = wt.weather_features_v14_one(10, 10, 250, aurora_mask=True)
    assert typh[3] == pytest.approx(0.5) and temp[3] == pytest.approx(0.5)

    # Adversarial Aurora fairness probe: actor-masked view must NOT leak copied weather via effects OR counter divisor!
    a_tempest = wt.weather_features_v14_one(10, 19, 400, aurora_mask=True)
    a_typhoon = wt.weather_features_v14_one(13, 19, 400, aurora_mask=True)
    a_sunny = wt.weather_features_v14_one(0, 19, 400, aurora_mask=True)
    assert a_tempest == a_typhoon == a_sunny
    assert a_tempest[5 + wt.EFFECTS_V14.index("aurora_unknown")] == 1.0
    assert a_tempest[5 + wt.EFFECTS_V14.index("no_block")] == 0.0
    # Critic unmasked view DOES see true copied weather and its true counter divisor
    c_typhoon = wt.weather_features_v14_one(13, 19, 375, aurora_mask=False)
    assert c_typhoon[2] == 1.0                                           # displayed_differs
    assert c_typhoon[3] == pytest.approx(375 / 750.0)
    assert c_typhoon[5 + wt.EFFECTS_V14.index("no_block")] == 1.0


# ---------------------------------------------------------------------------------------------------
# 4. Game Knowledge V14
# ---------------------------------------------------------------------------------------------------

def test_game_knowledge_v14_fflags_and_wakeup_helpers():
    kn = gk.knowledge()
    # V13 KB_PER_FIGHTER untouched; V14 KB_PER_FIGHTER_V14 = 34 (14 V13 + 6 clean non-redundant V14 extra fflags)
    assert gk.KB_PER_FIGHTER == 28 and gk.KB_PER_FIGHTER_V14 == 34
    assert len(gk.FIGHTER_FFLAG_EXTRA_V14_SPECS) == 6
    assert 8 not in gk.FIGHTER_FFLAG_BITS_V14 and 19 not in gk.FIGHTER_FFLAG_BITS_V14
    assert 16 not in gk.FIGHTER_FFLAG_BITS_V14 and 17 not in gk.FIGHTER_FFLAG_BITS_V14

    # P0-10: EVERY SINGLE V14 fighter fflag column must be active (>0 fighter poses) and pairwise distinct!
    fmask = ((kn.keys >> 32) & 0xFFFF) < 800
    ff_f = kn.rows[fmask, gk.P_FFLAGS].astype(np.int64) & 0xFFFFFFFF
    col_vecs = []
    for m in gk.FIGHTER_FFLAG_MASKS_V14:
        vec = (ff_f & m) != 0
        assert int(vec.sum()) > 0, f"dead V14 fighter fflag mask 0x{m:x}"
        col_vecs.append(vec)
    for i in range(len(col_vecs)):
        for j in range(i + 1, len(col_vecs)):
            assert not np.array_equal(col_vecs[i], col_vecs[j]), f"duplicate V14 fighter fflag columns {i} & {j}"

    # Batch == Python parity over 2000 random poses
    rng = np.random.default_rng(14)
    idx = rng.integers(0, len(kn.keys), 2000)
    ch, ac = kn.keys[idx] >> 48, (kn.keys[idx] >> 32) & 0xFFFF
    sq, po = (kn.keys[idx] >> 16) & 0xFFFF, kn.keys[idx] & 0xFFFF
    sub = rng.integers(0, 20, 2000)
    ef = rng.integers(0, 300, 2000)
    valid, exact, use = rng.random(2000) < 0.9, rng.random(2000) < 0.5, rng.random(2000) < 0.7
    v14_np = kn.fighter_v14(valid, ch, ac, sq, po, sub, exact, ef, use)
    v14_py = kn.fighter_rows_v14(list(zip(
        valid.tolist(), ch.tolist(), ac.tolist(), sq.tolist(), po.tolist(),
        sub.tolist(), exact.tolist(), ef.tolist(), use.tolist()
    )))
    assert v14_np.shape == (2000, 34) and np.array_equal(v14_np, v14_py)

    # Youmu 208 Rokkon parry pose (char=5, act=608, seq=0, pose=6, ff=0x38001) activates ff_parry_any!
    parry_col = 8 + len(gk.FIGHTER_FFLAG_BITS) + gk.FIGHTER_FFLAG_EXTRA_V14.index("ff_parry_any")
    y_np = kn.fighter_v14([True], [5], [608], [0], [6], [0], [True], [0], [False])
    y_py = kn.fighter_rows_v14([(True, 5, 608, 0, 6, 0, True, 0, False)])
    assert y_np[0, parry_col] == 1.0 and np.array_equal(y_np, y_py)

    # P0-5: obj_is_melee_ever (+ batch)
    for pair in ((3, 849), (3, 821), (15, 820), (4, 815), (16, 815), (10, 847)):
        assert kn.obj_is_melee_ever(*pair) == 1 and gk.obj_is_melee_ever(*pair) == 1
    for pair in ((0, 800), (1, 800), (1, 853), (7, 815), (10, 815), (18, 803), (3, 300), (-1, 849), (20, 849)):
        assert kn.obj_is_melee_ever(*pair) == 0 and gk.obj_is_melee_ever(*pair) == 0
    test_pairs = [(c, a) for c in (0, 1, 3, 4, 7, 10, 15, 16, 18, 19) for a in (300, 800, 803, 815, 820, 821, 847, 849, 853)]
    tc, ta = (np.array(x, dtype=np.int64) for x in zip(*test_pairs))
    got_b = kn.obj_is_melee_ever_batch(tc, ta)
    got_s = np.array([kn.obj_is_melee_ever(c, a) for c, a in test_pairs], dtype=np.uint8)
    assert np.array_equal(got_b, got_s) and np.array_equal(gk.obj_is_melee_ever_batch(tc, ta), got_s)

    # P0-9: wakeup_final_seq_remaining (+ batch) — ONLY final non-looping seq of 197/198/199!
    for c in range(20):
        # Strictly -1 on KD actions 97, 98, 99
        for kd_act in (97, 98, 99, 100, 300):
            for s in (0, 1, 2, 3):
                assert kn.wakeup_final_seq_remaining(c, kd_act, s, 0, 0) == -1
        # Strictly positive on final seq of 197/198/199 and -1 on ALL earlier seqs!
        for tech_act in (197, 198, 199):
            s_last = kn._wakeup_final_seq[(c, tech_act)]
            assert kn.wakeup_final_seq_remaining(c, tech_act, s_last, 0, 0) > 0
            for s in range(s_last):
                assert kn.wakeup_final_seq_remaining(c, tech_act, s, 0, 0) == -1
    # Explicit spot checks: Utsuho 18|197 (s0=10, s1=40, s2=6) & Reimu 0|197 (s0=13, s1=loop, s2=19)
    assert kn.wakeup_final_seq_remaining(18, 197, 0, 0, 0) == -1
    assert kn.wakeup_final_seq_remaining(18, 197, 1, 0, 0) == -1
    assert kn.wakeup_final_seq_remaining(18, 197, 2, 0, 0) == 6
    assert kn.wakeup_final_seq_remaining(0, 197, 0, 0, 0) == -1
    assert kn.wakeup_final_seq_remaining(0, 197, 1, 0, 0) == -1
    assert kn.wakeup_final_seq_remaining(0, 197, 2, 0, 0) == 19

    # Legacy wakeup_remaining_frames & pose_seq_remaining kept intact
    assert kn.pose_seq_remaining(18, 300, 0, 0, 0) == 32
    assert kn.pose_seq_remaining(18, 300, 0, 0, 4) == 28
    assert kn.wakeup_remaining_frames(18, 300, 0, 0, 0) == -1
    assert kn.wakeup_remaining_frames(18, 197, 0, 0, 0) == 56
    assert kn.wakeup_remaining_frames(18, 197, 1, 0, 0) == 46
    assert kn.wakeup_remaining_frames(18, 197, 2, 0, 0) == 6
    assert kn.wakeup_remaining_frames(0, 197, 0, 0, 0) == -1
    assert kn.wakeup_remaining_frames(0, 197, 1, 0, 0) == -1
    assert kn.wakeup_remaining_frames(0, 197, 2, 0, 0) == 19
    assert kn.wakeup_remaining_frames(0, 99, 2, 0, 0) == -1
    assert kn.wakeup_remaining_frames(0, 100, 0, 0, 0) == -1
    # Batch == scalar parity on pose_seq_remaining, wakeup_remaining_frames, AND wakeup_final_seq_remaining
    samples = [(c, a, s, 0, sb) for c in range(20) for a in (97, 98, 99, 197, 198, 199, 300)
               for s in (0, 1, 2, 3) for sb in (0, 1)]
    c_a, a_a, s_a, p_a, sb_a = (np.array(col, dtype=np.int64) for col in zip(*samples))
    b_pose = kn.pose_seq_remaining_batch(c_a, a_a, s_a, p_a, sb_a)
    s_pose = np.array([kn.pose_seq_remaining(*x) for x in samples], dtype=np.int32)
    assert np.array_equal(b_pose, s_pose)
    b_wu = kn.wakeup_remaining_frames_batch(c_a, a_a, s_a, p_a, sb_a)
    s_wu = np.array([kn.wakeup_remaining_frames(*x) for x in samples], dtype=np.int32)
    assert np.array_equal(b_wu, s_wu)
    b_wuf = kn.wakeup_final_seq_remaining_batch(c_a, a_a, s_a, p_a, sb_a)
    s_wuf = np.array([kn.wakeup_final_seq_remaining(*x) for x in samples], dtype=np.int32)
    assert np.array_equal(b_wuf, s_wuf)
    assert np.array_equal(gk.wakeup_final_seq_remaining_batch(c_a, a_a, s_a, p_a, sb_a), s_wuf)


# ---------------------------------------------------------------------------------------------------
# 5. Tail4 (v2 + v14)
# ---------------------------------------------------------------------------------------------------

def test_tail4_v2_and_v14_remilia_yuyuko_parity():
    assert len(tail4.FIELDS) == 14 and len(tail4.FIELDS_V14) == 19
    assert {6, 7, 16, 17, 18}.isdisjoint(tail4.FIELDS)
    assert {6, 7, 16, 17, 18}.issubset(tail4.FIELDS_V14)
    assert 12 not in tail4.FIELDS_V14

    # Remilia (char=6): 0x890 milleniumVampireTime (cap 600), tail_len=4
    rem_buf = bytearray(160)
    struct.pack_into("<h", rem_buf, 0x890 - tail4.BASE, 300)
    rem_ep = w.ExtFighter(tail_len=4, tail=bytes(rem_buf))
    assert tail4.live(6, rem_ep) == [0.0, 0.0, 0.0, 0.0]                  # v2 ignores char 6
    assert tail4.live_v14(6, rem_ep) == pytest.approx([1.0, 0.5, 0.0, 0.0])
    # Negative sentinel (-1) clamps to 0
    struct.pack_into("<h", rem_buf, 0x890 - tail4.BASE, -1)
    assert tail4.live_v14(6, w.ExtFighter(tail_len=4, tail=bytes(rem_buf))) == [0.0, 0.0, 0.0, 0.0]

    # Yuyuko (char=7): 0x8A0 resurrectionButterfliesUsed (cap 4), tail_len=28
    yuyu_buf = bytearray(160)
    struct.pack_into("<h", yuyu_buf, 0x8A0 - tail4.BASE, 3)
    yuyu_ep = w.ExtFighter(tail_len=28, tail=bytes(yuyu_buf))
    assert tail4.live(7, yuyu_ep) == [0.0, 0.0, 0.0, 0.0]                 # v2 ignores char 7
    assert tail4.live_v14(7, yuyu_ep) == pytest.approx([1.0, 0.0, 0.0, 0.75])

    # Wave 2 (#7): Spot checks for all 11 binary-verified tail4_v14 additions + v2 backward compat!
    # Utsuho (18): s1 = visor_live(18|863 im 368..376), s2 = +0x8A4/255 (i32), s0 = any(s1:)
    u_buf = bytearray(160)
    struct.pack_into("<i", u_buf, 0x8A0 - tail4.BASE, 600)                # Story Boss +0x8A0 MUST be ignored!
    struct.pack_into("<i", u_buf, 0x8A4 - tail4.BASE, 51)                 # Abyss Nova 51/255 = 0.2
    u_ep = w.ExtFighter(tail_len=24, tail=bytes(u_buf))
    assert tail4.live(18, u_ep) == [0.0, 0.0, 0.0, 0.0]                   # v2 untouched
    assert tail4.live_v14(18, u_ep, objects=()) == pytest.approx([1.0, 0.0, 0.2, 0.0])
    v_obj = (w.ExtObject(active=1, action=863, image=372, n_attack=3),)
    assert tail4.live_v14(18, w.ExtFighter(tail_len=24, tail=bytes(160)), objects=v_obj) == pytest.approx([1.0, 1.0, 0.0, 0.0])
    # Alice (3): +0x890/3 (h), +0x8BC/1 (B), +0x892/4 (h)
    a_buf = bytearray(160)
    struct.pack_into("<h", a_buf, 0x890 - tail4.BASE, 3)
    struct.pack_into("<B", a_buf, 0x8BC - tail4.BASE, 1)
    struct.pack_into("<h", a_buf, 0x892 - tail4.BASE, 2)
    a_ep = w.ExtFighter(tail_len=52, tail=bytes(a_buf))
    assert tail4.live(3, a_ep) == pytest.approx([1.0, 0.0, 0.0, 0.5])     # v2 untouched
    assert tail4.live_v14(3, a_ep) == pytest.approx([1.0, 1.0, 1.0, 0.5])
    # Youmu (5): s0 = +0x8D1 (B, half-phantom busy), s3 gated on s1 > 0 (not s0!)
    ym_buf = bytearray(160)
    struct.pack_into("<B", ym_buf, 0x8D1 - tail4.BASE, 1)
    struct.pack_into("<B", ym_buf, 0x8D8 - tail4.BASE, 1)                 # clone variant=1 while s1==0 -> s3 MUST be 0!
    ym_ep = w.ExtFighter(tail_len=92, tail=bytes(ym_buf))
    assert tail4.live(5, ym_ep) == [0.0, 0.0, 0.0, 0.0]                   # v2 untouched
    assert tail4.live_v14(5, ym_ep) == pytest.approx([1.0, 0.0, 0.0, 0.0])
    # Suwako (19): v2 bit-unpacks +0x894 into s2/s3; v14 packs +0x898/4, +0x8A0/540, +0x8A4/120, +0x894/3
    sw_buf = bytearray(160)
    struct.pack_into("<i", sw_buf, 0x898 - tail4.BASE, 2)
    struct.pack_into("<i", sw_buf, 0x8A0 - tail4.BASE, 270)
    struct.pack_into("<i", sw_buf, 0x8A4 - tail4.BASE, 60)
    struct.pack_into("<i", sw_buf, 0x894 - tail4.BASE, 3)
    sw_ep = w.ExtFighter(tail_len=24, tail=bytes(sw_buf))
    assert tail4.live(19, sw_ep) == pytest.approx([1.0, 0.5, 1.0, 1.0])   # v2 untouched
    assert tail4.live_v14(19, sw_ep) == pytest.approx([0.5, 0.5, 0.5, 1.0])
    # Cirno (16), Meiling (17), Aya (11 +0x892, uninit +0x897 ignored), Iku (13 +0x89E), Suika (9 +0x890), Sakuya (2 +0x894), Patchy (4 +0x8A2)
    c16_buf = bytearray(160); struct.pack_into("<i", c16_buf, 0, 90)
    assert tail4.live_v14(16, w.ExtFighter(tail_len=4, tail=bytes(c16_buf))) == pytest.approx([1.0, 0.5, 0.0, 0.0])
    m17_buf = bytearray(160); struct.pack_into("<i", m17_buf, 0, 360)
    assert tail4.live_v14(17, w.ExtFighter(tail_len=4, tail=bytes(m17_buf))) == pytest.approx([1.0, 0.5, 0.0, 0.0])
    ay_buf = bytearray(160); struct.pack_into("<h", ay_buf, 0x892 - tail4.BASE, 225); ay_buf[0x897 - tail4.BASE] = 0xFF
    assert tail4.live_v14(11, w.ExtFighter(tail_len=8, tail=bytes(ay_buf))) == pytest.approx([1.0, 0.0, 0.5, 0.0])
    ik_buf = bytearray(160); struct.pack_into("<h", ik_buf, 0x89E - tail4.BASE, 300)
    assert tail4.live_v14(13, w.ExtFighter(tail_len=24, tail=bytes(ik_buf))) == pytest.approx([1.0, 0.0, 0.5, 0.0])
    su_buf = bytearray(160); struct.pack_into("<h", su_buf, 0x890 - tail4.BASE, 300)
    assert tail4.live_v14(9, w.ExtFighter(tail_len=8, tail=bytes(su_buf))) == pytest.approx([1.0, 0.0, 0.5, 0.0])
    sk_buf = bytearray(160); struct.pack_into("<h", sk_buf, 0x894 - tail4.BASE, 150)
    assert tail4.live_v14(2, w.ExtFighter(tail_len=16, tail=bytes(sk_buf))) == pytest.approx([1.0, 0.0, 0.0, 0.5])
    pa_buf = bytearray(160); struct.pack_into("<h", pa_buf, 0x8A2 - tail4.BASE, 180)
    assert tail4.live_v14(4, w.ExtFighter(tail_len=24, tail=bytes(pa_buf))) == pytest.approx([1.0, 0.0, 0.0, 0.5])

    # Exact parity between live_v14 and decode_v14 across ALL 19 chars (including Reimu mine & Utsuho visor!)
    rng = np.random.default_rng(7)
    chars, raws, lens, oks, mines, visors = [], [], [], [], [], []
    ref = []
    for ch in sorted(tail4.FIELDS_V14):
        buf = bytearray(rng.integers(0, 256, 160, dtype=np.uint8).tobytes())
        tlen = 160
        if ch in (6, 16, 17):
            tlen = 4
            if ch == 6:
                struct.pack_into("<h", buf, 0, 450)
            else:
                struct.pack_into("<i", buf, 0, 120)
        elif ch == 7:
            tlen = 28
            struct.pack_into("<h", buf, 0x10, 2)
        elif ch == 10:
            struct.pack_into("<f", buf, 0x8A0 - tail4.BASE, 2.0)         # float union fallback
        elif ch == 18:
            tlen = 24
            struct.pack_into("<i", buf, 0x8A4 - tail4.BASE, 100)
        elif ch == 19:
            tlen = 24
            struct.pack_into("<i", buf, 0x898 - tail4.BASE, 3)
            struct.pack_into("<i", buf, 0x8A0 - tail4.BASE, 270)
            struct.pack_into("<i", buf, 0x8A4 - tail4.BASE, 60)
            struct.pack_into("<i", buf, 0x894 - tail4.BASE, 2)
        ep = w.ExtFighter(tail_len=tlen, tail=bytes(buf))
        if ch == 0:
            objs = (w.ExtObject(active=1, action=817, image=196, n_attack=0),)
        elif ch == 18:
            objs = (w.ExtObject(active=1, action=863, image=369, n_attack=0),)
        else:
            objs = ()
        ref.append(tail4.live_v14(ch, ep, objects=objs))
        chars.append(ch)
        raws.append(np.frombuffer(buf, dtype=np.uint8))
        lens.append(tlen)
        oks.append(True)
        mines.append(ch == 0)
        visors.append(ch == 18)
    dec = tail4.decode_v14(np.array(chars), np.stack(raws), np.array(lens), np.array(oks), np.array(mines), np.array(visors))
    assert np.allclose(dec, np.asarray(ref, dtype=np.float32), atol=1e-7)


# ---------------------------------------------------------------------------------------------------
# 6. Persistent PE (`carrier9_v1` & `v14_all`) + Object Triggers V14 (`10|847`)
# ---------------------------------------------------------------------------------------------------

def test_persistent_pe_carrier9_and_v14_all_numpy_torch_scalar_parity():
    assert len(pe.CARRIER9_PAIRS) == 9
    assert len(pe.VERIFIED) == 22
    assert len(pe.COLLISION_ONLY) == 7
    assert len(pe.STARTUP_CARRIERS_V14) == 6
    assert len(pe.WAVE2_CARRIERS_V14) == 16
    assert len(pe.SYS_CARRIERS_V14) == 2
    assert len(pe.V14_PAIRS) == 52

    # Construct synthetic object rows covering: base 9, 13 verified additions, 7 COLLISION_ONLY, Reisen 10|847,
    # P0-5/P2-4 expanded Alice 3|849 + 5 new verified startup carriers, and negative controls.
    cases = [
        # (own, active, na, ct, lim, char, act, im, old, frame, ff, af, hurt, exp_c9, exp_v14)
        (False, 1, 0, 0, 0,  0, 817, 196, False, 10, 0x1080000, 0x42080F, 0, True,  True),   # Reimu base
        (False, 1, 0, 0, 0,  3, 858, 315, False, 10, 0,         0,        0, True,  True),   # Alice base
        (False, 1, 0, 0, 1,  4, 827, 402, False, 10, 0,         0,        0, True,  True),   # Patchouli base
        (False, 1, 0, 0, 1,  3, 817, 337, False, 10, 0,         0,        0, False, True),   # blast_doll (13 pair)
        (False, 1, 0, 0, 0,  8, 851, 412, False, 10, 0,         0,        0, False, True),   # Yukari mark (13 pair)
        (False, 1, 0, 0, 0, 15, 825, 205, False, 10, 0x40,      0,        0, False, True),   # Sanae wind (13 pair)
        (False, 1, 0, 0, 0, 16, 821, 177, False, 10, 0,         0x400000, 0, False, True),   # Cirno ice (13 pair)
        (False, 1, 0, 0, 1,  9, 850, 387, False, 20, 0,         0,        0, False, True),   # Suika slow (13 pair)
        (False, 1, 0, 0, 0,  1, 802,  99, False,  5, 0,         0,        0, False, True),   # Marisa COLLISION_ONLY
        (False, 1, 0, 0, 0, 18, 821,  99, False,  5, 0,         0,        0, False, True),   # Utsuho COLLISION_ONLY
        (False, 1, 0, 2, 0, 18, 821,  99, False,  5, 0,         0,        0, False, False),  # COLLISION_ONLY spent ct!=0
        (False, 1, 0, 0, 0, 10, 847, 350, False, 15, 0,         0,        0, False, True),   # Reisen 10|847 ct==0
        (False, 1, 0, 2, 0, 10, 847, 777, False, 40, 0x20,      0,        1, False, True),   # Reisen 10|847 ct!=0 persists!
        (True,  1, 0, 0, 0, 10, 847, 350, False, 15, 0,         0,        0, False, False),  # own object never PE
        (False, 1, 1, 0, 0, 10, 847, 350, False, 15, 0,         0,        0, False, False),  # n_attack>0 already live
        (False, 1, 0, 0, 0, 10, 847, 350, True,  15, 0,         0,        0, False, False),  # already in old
        (False, 0, 0, 0, 0, 10, 847, 350, False, 15, 0,         0,        0, False, False),  # inactive
        # Alice 3|849 expanded Shanghai startup covering 100% of 301/302/304/307/408/418 (v14_all ONLY)
        (False, 1, 0, 0, 0,  3, 849, 314, False,  1, 0,         0x42000E, 0, False, True),   # 301/408 im=314 lim=0
        (False, 1, 0, 0, 1,  3, 849, 294, False,  3, 0,         0x42000E, 0, False, True),   # 302/307 im=294 lim=1
        (False, 1, 0, 0, 1,  3, 849, 316, False,  4, 0,         0x42000E, 0, False, True),   # 304 im=316 lim=1
        (False, 1, 0, 0, 0,  3, 849, 315, False,  2, 0,         0x42000E, 0, False, True),   # im=315 lim=0
        (False, 1, 0, 0, 0,  3, 849, 323, False, 15, 0x42,      0x404,    0, False, True),   # 418 (66C) real ff=0x42
        (False, 1, 0, 0, 0,  3, 849, 323, False, 20, 0,         0x404,    0, False, True),   # 418 (66C) ff=0 fr=20
        (False, 1, 0, 0, 0,  3, 849, 322, False,  5, 0x42,      0x404,    0, False, True),   # 418 im=322
        (False, 1, 0, 0, 0,  3, 849, 323, False, 21, 0x42,      0x404,    0, False, False),  # 418 frame > 20 excluded
        (False, 1, 0, 0, 0,  3, 849, 195, False,  5, 0x42,      0x404,    0, False, False),  # 418 spark im=195 excluded
        (False, 1, 0, 0, 0,  3, 849, 196, False,  1, 0,         0x42000E, 0, False, False),  # sparks im=196 excluded
        (False, 1, 0, 0, 0,  3, 849, 360, False,  1, 0,         0x42000E, 0, False, False),  # anchor im=360 excluded
        (False, 1, 0, 0, 0,  3, 849, 314, False,  9, 0,         0x42000E, 0, False, False),  # frame > 8 excluded
        (False, 1, 0, 1, 0,  3, 849, 314, False,  1, 0,         0x42000E, 0, False, False),  # ct != 0 excluded
        (False, 1, 0, 0, 2,  3, 849, 314, False,  1, 0,         0x42000E, 0, False, False),  # limit not in {0,1} excluded
        (False, 1, 0, 0, 0,  3, 849, 314, False,  1, 0,         0x42000E, 1, False, False),  # hurt != 0 excluded
        (False, 1, 0, 0, 0,  3, 849, 314, False,  1, 0x40,      0x42000E, 0, False, False),  # ff != 0 excluded
        (False, 1, 0, 0, 0,  3, 849, 314, False,  1, 0,         0,        0, False, False),  # af != 0x42000e excluded
        # New verified V14 startup carriers (never carrier9_v1, zero harmless sparkles!)
        (False, 1, 0, 0, 1,  3, 821, 316, False,  3, 0,         0x42000E, 0, False, True),   # Alice 3|821 startup
        (False, 1, 0, 0, 1,  3, 821, 196, False,  3, 0,         0x42000E, 0, False, False),  # Alice 3|821 spark excluded
        (False, 1, 0, 0, 0,  4, 815, 387, False,  5, 0,         0,        0, False, True),   # Patchouli 4|815 pre-eruption
        (False, 1, 0, 0, 0,  4, 815, 387, False,  5, 0,         0x830C0E, 0, False, False),  # Patchouli 4|815 debris excluded
        (False, 1, 0, 0, 5,  7, 815, 182, False, 10, 0x1C00000, 0x1410C0E, 0, False, True),  # Yuyuko 7|815 beam startup
        (False, 1, 0, 0, 5,  7, 815, 184, False, 12, 0,         0,        0, False, True),   # Yuyuko 7|815 warning line
        (False, 1, 0, 0, 5,  7, 815, 184, False, 25, 0,         0,        0, False, False),  # Yuyuko 7|815 post-fire excluded
        (False, 1, 0, 0, 10, 10, 815, 214, False, 1, 1,         0,        0, False, True),   # Reisen 10|815 beam startup
        (False, 1, 0, 0, 10, 10, 815, 261, False, 15, 1,        0,        0, False, True),   # Reisen 10|815 telegraph
        (False, 1, 0, 0, 10, 10, 815, 214, False, 6, 1,         0,        0, False, False),  # Reisen 10|815 fr>5 excluded
        (False, 1, 0, 0, 0, 18, 803, 187, False, 20, 0x1000000, 0x43000F, 0, False, True),   # Utsuho 18|803 sunball orb
        (False, 1, 0, 0, 0, 18, 803, 188, False, 10, 0,         0,        0, False, False),  # Utsuho 18|803 sparkles excluded!
        # Wave 2 (#8): 16 verified char pairs + 2 sys traps (*|1016, *|1020) + widened 9|815 & 3|858 (v14_all ONLY!)
        (False, 1, 0, 0, 1, 16, 1016,  31, False, 10, 0,        0xD20010, 0, False, True),   # *|1016 Frozen Frog unblockable trap
        (False, 1, 0, 0, 0,  0, 1016,  32, False, 10, 0,        0xD20004, 0, False, True),   # *|1016 Frozen Frog dormant (any char)
        (False, 1, 0, 0, 0,  5, 1020,  32, False, 10, 0,        0xC0040C, 0, False, True),   # *|1020 Catfish falling
        (False, 1, 0, 0, 0,  5, 1020,  57, False, 10, 0,        0,        0, False, False),  # *|1020 dust VFX excluded
        (False, 1, 0, 0, 0, 19,  816, 176, False,  5, 1,        0x400C0E, 0, False, True),   # Suwako 19|816 code-box ct=0
        (False, 1, 0, 1,-2, 19,  816, 175, False, 10, 1,        0x400C0E, 0, False, True),   # Suwako 19|816 code-box ct!=0 persists!
        (False, 1, 0, 2,-1, 19,  816, 172, False,  2, 1,        0x400C0E, 0, False, True),   # Suwako 19|816 code-box ct=2 persists!
        (False, 1, 0, 0, 1,  8,  801, 167, False, 10, 0,        0,        0, False, True),   # Yukari 8|801 90°-turn C-shot
        (False, 1, 0, 0, 0, 14,  817, 217, False, 10, 0,        0xC20C04, 0, False, True),   # Tenshi 14|817 keystone
        (False, 1, 0, 0, 0, 14,  817, 213, False, 10, 0,        0,        0, False, True),   # Tenshi 14|817 keystone alt
        (False, 1, 0, 0, 0, 14,  815, 216, False, 10, 0,        0,        0, False, True),   # Tenshi 14|815 keystone
        (False, 1, 0, 0, 0, 14,  811, 216, False, 10, 0,        0,        0, False, True),   # Tenshi 14|811 pillar marker
        (False, 1, 0, 0, 0,  4,  857, 753, False, 20, 0,        0,        0, False, True),   # Patchouli 4|857 Satellite Sunflower
        (False, 1, 0, 0, 0, 18,  863, 369, False, 20, 0,        0x43140E, 0, False, True),   # Utsuho 18|863 Visor dormant ring
        (False, 1, 0, 0, 0, 18,  863, 377, False, 20, 0,        0x43140E, 0, False, False),  # Utsuho 18|863 fadeout excluded
        (False, 1, 0, 0, 1,  2,  850, 196, False, 30, 0,        0,        0, False, True),   # Sakuya 2|850 stopped knife
        (False, 1, 0, 0, 0,  2,  860, 203, False, 30, 0,        0,        0, False, True),   # Sakuya 2|860 clock
        (False, 1, 0, 0, 0,  2,  860, 196, False, 30, 0x1C00000,0x41100E, 0, False, True),   # Sakuya 2|860 knife
        (False, 1, 0, 0, 1,  6,  816, 241, False, 10, 0x800000, 0x41040E, 0, False, True),   # Remilia 6|816 bat/ride
        (False, 1, 0, 0, 0,  6,  816, 241, False, 10, 0x800000, 0x430C0E, 0, False, True),   # Remilia 6|816 bat/ride alt
        (False, 1, 0, 0, 0,  5,  800, 382, False, 15, 0,        0,        0, False, True),   # Youmu 5|800 spawner
        (False, 1, 0, 0, 0,  5,  801, 382, False, 15, 0,        0,        0, False, True),   # Youmu 5|801 spawner
        (False, 1, 0, 0, 1,  5,  801, 204, False,  5, 0,        0,        0, False, True),   # Youmu 5|801 startup
        (False, 1, 0, 0, 1, 17,  802, 320, False,  5, 0x1C00000,0x43000F, 0, False, True),   # Meiling 17|802 2B chi shot
        (False, 1, 0, 0, 1, 16,  808, 168, False,  5, 0x1000040,0x41040F, 0, False, True),   # Cirno 16|808 2C ice
        (False, 1, 0, 0, 0, 16,  806, 161, False, 10, 1,        0,        0, False, True),   # Cirno 16|806 delayed mine
        (False, 1, 0, 0, 0, 16,  806, 165, False, 10, 0x1C00000,0x41000F, 0, False, True),   # Cirno 16|806 delayed mine alt
        (False, 1, 0, 0, 3,  7,  820, 180, False, 10, 0,        0,        0, False, True),   # Yuyuko 7|820 orbiting spirits
        (False, 1, 0, 0, 1,  9,  815, 218, False, 10, 0,        0,        0, False, True),   # Suika 9|815 widened im=218
        (False, 1, 0, 0, 1,  9,  815, 187, False, 10, 0,        0,        0, False, True),   # Suika 9|815 widened im=187
        (False, 1, 0, 0, 0,  3,  858, 196, False, 10, 0,        0x42000E, 0, False, True),   # Alice 3|858 widened im=196 (NOT carrier9!)
        (False, 1, 0, 0, 0,  3,  858, 360, False, 10, 0,        0x42000E, 0, False, True),   # Alice 3|858 widened im=360
        (False, 1, 0, 0, 0,  3,  858, 156, False, 10, 0,        0,        0, False, True),   # Alice 3|858 widened im=156
    ]
    N = len(cases)
    own = np.array([c[0] for c in cases], dtype=bool)
    raw = np.zeros((N, 10), dtype=np.int64)
    raw[:, 6] = [c[1] for c in cases]
    raw[:, 7] = [c[2] for c in cases]
    raw[:, 8] = [c[3] for c in cases]
    raw[:, 9] = [c[4] for c in cases]
    char = np.array([c[5] for c in cases], dtype=np.int64)
    act = np.array([c[6] for c in cases], dtype=np.int64)
    img = np.array([c[7] for c in cases], dtype=np.int64)
    old = np.array([c[8] for c in cases], dtype=bool)
    frame = np.array([c[9] for c in cases], dtype=np.int64)
    ff = np.array([c[10] for c in cases], dtype=np.int64)
    af = np.array([c[11] for c in cases], dtype=np.int64)
    hurt = np.array([c[12] for c in cases], dtype=np.int64)

    for setting, exp_idx in (("off", None), ("carrier9_v1", 13), ("v14_all", 14)):
        exp = np.zeros(N, dtype=bool) if exp_idx is None else np.array([c[exp_idx] for c in cases], dtype=bool)
        got_np = pe.extra_mask(own, raw, char, act, img, old, setting, frame=frame, ff=ff, af=af, hurt=hurt)
        got_pt = pe.extra_mask(
            torch.from_numpy(own), torch.from_numpy(raw), torch.from_numpy(char), torch.from_numpy(act),
            torch.from_numpy(img), torch.from_numpy(old), setting,
            frame=torch.from_numpy(frame), ff=torch.from_numpy(ff), af=torch.from_numpy(af), hurt=torch.from_numpy(hurt),
        ).numpy()
        got_py = np.array([
            pe.extra_one(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], setting, c[9], c[10], c[11], c[12])
            for c in cases
        ], dtype=bool)
        assert np.array_equal(got_np, exp), f"{setting} numpy mismatch"
        assert np.array_equal(got_pt, exp), f"{setting} torch mismatch"
        assert np.array_equal(got_py, exp), f"{setting} scalar mismatch"

    # admit preserves legacy priority (numpy == torch)
    samp = np.zeros(5, dtype=np.int64)
    edge = np.array([100.0, 200.0, 10.0, 20.0, 30.0], dtype=np.float32)
    old_m = np.array([True, True, False, False, False])
    ext_m = np.array([False, False, True, True, True])
    sel_np, rnk_np = pe.admit(samp, edge, old_m, ext_m, 1, 3, xp=np)
    sel_pt, rnk_pt = pe.admit(torch.from_numpy(samp), torch.from_numpy(edge), torch.from_numpy(old_m),
                              torch.from_numpy(ext_m), 1, 3, xp=torch)
    # Legacy items (0, 1) ALWAYS win even though extra item 2 is closer; cap=3 admits {0, 1, 2}
    assert sel_np.tolist() == [True, True, True, False, False]
    assert np.array_equal(sel_np, sel_pt.numpy()) and np.array_equal(rnk_np, rnk_pt.numpy())


def test_persistent_pe_own_setup_mask_and_scalar_parity():
    """Addendum A: own_setup_mask (numpy + torch) == own_setup_one across own verified setups & negative controls."""
    cases = [
        # (own, active, na, ct, lim, char, act, im, frame, ff, af, hurt, exp_c9, exp_v14)
        # Base 9 (carrier9_v1 + v14_all)
        (True,  1, 0, 0, 0,  0, 817, 196, 10, 0x1080000, 0x42080F, 0, True,  True),   # Reimu 0|817
        (True,  1, 0, 0, 0,  3, 805, 308, 10, 0,         0x42000E, 1, True,  True),   # Alice 3|805 placed doll
        (True,  1, 0, 0, 0,  3, 858, 315, 10, 0,         0,        0, True,  True),   # Alice 3|858 doll
        (True,  1, 0, 0, 1,  4, 827, 402, 10, 0,         0,        0, True,  True),   # Patchouli 4|827
        (True,  1, 0, 0, 0,  8, 822, 303, 10, 0,         0,        0, True,  True),   # Yukari 8|822
        (True,  1, 0, 0, 0,  8, 858, 303, 10, 0,         0,        0, True,  True),   # Yukari 8|858
        (True,  1, 0, 0, 0, 12, 827, 223, 10, 1,         0,        0, True,  True),   # Komachi 12|827 blue spirit
        (True,  1, 0, 0, 0, 12, 855, 223, 10, 1,         0,        0, True,  True),   # Komachi 12|855 spirit
        (True,  1, 0, 0, 0, 13, 817, 272, 10, 0,         0,        0, True,  True),   # Iku 13|817
        # v14_all additions
        (True,  1, 0, 0, 1,  3, 817, 337, 10, 0,         0,        0, False, True),   # Alice 3|817 blast doll
        (True,  1, 0, 0, 0,  3, 849, 314,  2, 0,         0x42000E, 0, False, True),   # Alice 3|849 Shanghai startup
        (True,  1, 0, 0, 1,  3, 821, 316,  3, 0,         0x42000E, 0, False, True),   # Alice 3|821 Hourai startup
        (True,  1, 0, 0, 0,  3, 815, 100,  5, 0,         0,        0, False, True),   # Alice 3|815 COLLISION_ONLY
        (True,  1, 0, 0, 0,  3, 853, 100,  5, 0,         0,        0, False, True),   # Alice 3|853 COLLISION_ONLY
        (True,  1, 0, 0, 0,  4, 815, 387,  5, 0,         0,        0, False, True),   # Patchouli 4|815
        (True,  1, 0, 0, 0,  8, 851, 412, 10, 0,         0,        0, False, True),   # Yukari 8|851 mark
        (True,  1, 0, 0, 0,  8, 820, 100,  5, 0,         0,        0, False, True),   # Yukari 8|820 COLLISION_ONLY
        (True,  1, 0, 0, 0, 12, 821, 311, 10, 1,         0,        0, False, True),   # Komachi 12|821 mist
        (True,  1, 0, 0, 0, 12, 861, 311, 10, 1,         0,        0, False, True),   # Komachi 12|861 mist
        (True,  1, 0, 0, 0, 15, 817, 414, 10, 1,         0,        0, False, True),   # Sanae 15|817
        (True,  1, 0, 0, 0, 15, 827, 467, 10, 0x40,      0,        2, False, True),   # Sanae 15|827 device
        (True,  1, 0, 0, 0, 15, 825, 205, 10, 0x40,      0,        0, False, True),   # Sanae 15|825 wind
        (True,  1, 0, 0, 0, 19, 805, 642, 10, 0,         0x41000F, 0, False, True),   # Suwako 19|805 frog
        (True,  1, 0, 0, 0, 19, 811, 155, 10, 1,         0,        0, False, True),   # Suwako 19|811 iron ring
        (True,  1, 0, 2, 0, 10, 847, 777, 40, 0x20,      0,        1, False, True),   # Reisen 10|847 clone ct!=0
        # Wave 2 own setups (Tenshi keystones, Patchy Sunflower, Utsuho Visor, Remilia 6|816, Suwako 19|816, *|1016, *|1020, Sakuya 2|860)
        (True,  1, 0, 0, 0, 14, 817, 217, 10, 0,         0xC20C04, 0, False, True),   # Tenshi 14|817 own keystone
        (True,  1, 0, 0, 0,  4, 857, 751, 10, 0,         0,        0, False, True),   # Patchouli 4|857 own Sunflower
        (True,  1, 0, 0, 0, 18, 863, 372, 10, 0,         0x43140E, 0, False, True),   # Utsuho 18|863 own Visor
        (True,  1, 0, 0, 1,  6, 816, 239, 10, 0x800000,  0x41040E, 0, False, True),   # Remilia 6|816 own bat/ride
        (True,  1, 0, 1,-2, 19, 816, 176, 10, 1,         0x400C0E, 0, False, True),   # Suwako 19|816 own code-box ct!=0
        (True,  1, 0, 0, 1, 16,1016,  31, 10, 0,         0xD20010, 0, False, True),   # *|1016 own Frozen Frog trap
        (True,  1, 0, 0, 0,  5,1020,  32, 10, 0,         0xC0040C, 0, False, True),   # *|1020 own Catfish
        (True,  1, 0, 0, 0,  2, 860, 202, 10, 0,         0,        0, False, True),   # Sakuya 2|860 own clock
        (True,  1, 0, 0, 0,  3, 858, 196, 10, 0,         0x42000E, 0, False, True),   # Alice 3|858 widened Hourai
        (True,  1, 0, 0, 1,  9, 815, 218, 10, 0,         0,        0, False, True),   # Suika 9|815 widened mini-Suika
        # Negative controls: enemy, inactive, n_attack>0, spent ct!=0, decorative sparkles
        (False, 1, 0, 0, 0,  3, 805, 308, 10, 0,         0x42000E, 1, False, False),  # enemy never own_setup
        (False, 1, 0, 0, 0, 10, 847, 350, 15, 0,         0,        0, False, False),  # enemy clone never own_setup
        (True,  0, 0, 0, 0,  3, 805, 308, 10, 0,         0x42000E, 1, False, False),  # inactive
        (True,  1, 1, 0, 0,  3, 805, 308, 10, 0,         0x42000E, 1, False, False),  # n_attack>0 (already live in is_setup)
        (True,  1, 0, 1, 0, 12, 827, 223, 10, 1,         0,        0, False, False),  # spent ct!=0
        (True,  1, 0, 0, 0,  3, 849, 196,  1, 0,         0x42000E, 0, False, False),  # spark im=196 excluded
        (True,  1, 0, 0, 0,  3, 849, 360,  1, 0,         0x42000E, 0, False, False),  # anchor im=360 excluded
        (True,  1, 0, 0, 0, 18, 803, 188, 10, 0,         0,        0, False, False),  # Utsuho sparkle excluded
    ]
    N = len(cases)
    own = np.array([c[0] for c in cases], dtype=bool)
    raw = np.zeros((N, 10), dtype=np.int64)
    raw[:, 6] = [c[1] for c in cases]
    raw[:, 7] = [c[2] for c in cases]
    raw[:, 8] = [c[3] for c in cases]
    raw[:, 9] = [c[4] for c in cases]
    char = np.array([c[5] for c in cases], dtype=np.int64)
    act = np.array([c[6] for c in cases], dtype=np.int64)
    img = np.array([c[7] for c in cases], dtype=np.int64)
    frame = np.array([c[8] for c in cases], dtype=np.int64)
    ff = np.array([c[9] for c in cases], dtype=np.int64)
    af = np.array([c[10] for c in cases], dtype=np.int64)
    hurt = np.array([c[11] for c in cases], dtype=np.int64)

    for setting, exp_idx in (("off", None), ("carrier9_v1", 12), ("v14_all", 13)):
        exp = np.zeros(N, dtype=bool) if exp_idx is None else np.array([c[exp_idx] for c in cases], dtype=bool)
        got_np = pe.own_setup_mask(own, raw, char, act, img, setting, frame=frame, ff=ff, af=af, hurt=hurt)
        got_pt = pe.own_setup_mask(
            torch.from_numpy(own), torch.from_numpy(raw), torch.from_numpy(char), torch.from_numpy(act),
            torch.from_numpy(img), setting,
            frame=torch.from_numpy(frame), ff=torch.from_numpy(ff), af=torch.from_numpy(af), hurt=torch.from_numpy(hurt),
        ).numpy()
        got_py = np.array([
            pe.own_setup_one(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], setting, c[8], c[9], c[10], c[11])
            for c in cases
        ], dtype=bool)
        assert np.array_equal(got_np, exp), f"own_setup {setting} numpy mismatch"
        assert np.array_equal(got_pt, exp), f"own_setup {setting} torch mismatch"
        assert np.array_equal(got_py, exp), f"own_setup {setting} scalar mismatch"

    with pytest.raises(ValueError):
        pe.own_setup_mask(own, raw, char, act, img, "bogus", frame=frame, ff=ff, af=af, hurt=hurt)
    with pytest.raises(ValueError):
        pe.own_setup_one(True, 1, 0, 0, 0, 3, 805, 308, "bogus")


def test_object_triggers_v14_reisen_847_window():
    tr1 = ot.trigger_rules()
    tr14 = ot.trigger_rules_v14()
    assert tr1.version == "object_triggers_v1"
    assert tr14.version == "object_triggers_v14"
    assert tr1.table["10|847"]["phases"] == {}

    F = np.zeros((2, ot.FC_DIM), dtype=np.int64)
    F[:, ot.FC_VIS] = 1
    Fxy = np.zeros((2, 2), dtype=np.float64)
    io, iop, oxy = np.array([0]), np.array([1]), np.zeros((1, 2), dtype=np.float64)

    for img in (350, 9999):  # both pattern image 350 and mirrored Reisen sprite image
        raw = np.array([[1, 10, 847, img, 12, 0, 0, 0, 0]], dtype=np.int64)
        # Reisen attacking (300, 412, 520, 604) -> armed=1.0, trigger_kind=0.6
        for act in (300, 412, 520, 604):
            F[0, ot.FC_ACT] = act
            out = tr14.evaluate(raw, F, Fxy, io, iop, oxy)
            assert tuple(out[0].tolist()) == pytest.approx((1.0, 0.0, 0.6))
        # Reisen idle/walking/blocking -> armed=0.0, trigger_kind=0.6
        for act in (0, 1, 150):
            F[0, ot.FC_ACT] = act
            out = tr14.evaluate(raw, F, Fxy, io, iop, oxy)
            assert tuple(out[0].tolist()) == pytest.approx((0.0, 0.0, 0.6))
