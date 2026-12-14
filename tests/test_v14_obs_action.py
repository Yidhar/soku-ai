"""Tests for V14 action space, fair actor-local interrupts, OpponentProfileV14, observation assembly, and CTDE fairness."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from soku_ai import assemble_v14 as A14
from soku_ai import model_v14 as M14
from soku_ai import ppo_v14 as P14
from soku_ai import protocol as w
from soku_ai import tables_v14 as T14
from soku_ai.env import DIR, Delay, Macro, delayed_ext
from soku_ai.game_knowledge import P_DUR, P_LOOP, P_OFF, P_TOTAL, knowledge
from soku_ai.opponent_profile_v14 import (
    OPP_PROFILE_DIM,
    OPP_PROFILE_NAMES,
    LiveOpponentProfileV14,
    profile_sequence_v14,
)
from soku_ai.v14_action import (
    AIR_COMBO_LOCK_ENABLED,
    BIT_B,
    BIT_C,
    BIT_D,
    BIT_SP,
    CHORDS_V14,
    INTENT_44,
    INTENT_66,
    INTENT_DIRECT,
    INTENT_USE_CARD,
    N_CHORD,
    N_INTENT,
    USE_D_BITS,
    bits_to_chord,
    build_labels_v14_arrays,
    decode_v14_action,
    interrupt_v14_reasons,
    label_intents_v14,
    should_interrupt_v14,
    should_interrupt_v14_batch,
    wakeup_remaining_frames_one,
)
from soku_ai.weather_table import AURORA, CLOUDY, MOUNTAIN_VAPOR, SUN_SHOWER, TYPHOON

ROOT = Path(__file__).resolve().parents[1]


# ---- Synthetic V14 Block builder matching blocks_v13.Block + EXT_V14 columns ------------------------------

def make_synthetic_v14_block(frames: list[w.Frame], exts: list[w.Ext | None]):
    """Build an in-memory Block compatible with `assemble_v14` & `assemble_critic_v14` from (Frame, Ext) lists."""
    F = len(frames)
    frame_seq = np.zeros(F, dtype=np.int32)
    frame_meta = np.zeros((F, 9), dtype=np.int32)
    p_f32 = np.zeros((F, 2, 4), dtype=np.float32)
    p_u16 = np.zeros((F, 2, 13), dtype=np.uint16)
    p_cards = np.full((F, 2, 5), 65535, dtype=np.uint16)
    p_i16 = np.zeros((F, 2, 3), dtype=np.int16)
    p_i8 = np.zeros((F, 2, 7), dtype=np.int8)

    ok = np.zeros(F, dtype=bool)
    flags = np.zeros(F, dtype=np.uint8)
    p_frame = np.zeros((F, 2), dtype=np.uint32)
    p_hitstop = np.zeros((F, 2), dtype=np.int16)
    p_n_attack = np.zeros((F, 2), dtype=np.uint8)
    p_n_hurt = np.zeros((F, 2), dtype=np.uint8)
    p_time_stop = np.zeros((F, 2), dtype=np.int16)
    p_card_count = np.zeros((F, 2), dtype=np.uint8)
    p_card_gauge = np.zeros((F, 2), dtype=np.uint16)
    p_combo_rate = np.ones((F, 2), dtype=np.float32)
    p_combo_limit = np.zeros((F, 2), dtype=np.uint16)
    p_speed_power = np.ones((F, 2), dtype=np.float32)
    p_attack_power = np.ones((F, 2), dtype=np.float32)
    p_defense_power = np.ones((F, 2), dtype=np.float32)
    p_sor_timer = np.zeros((F, 2), dtype=np.int16)
    p_heal_timer = np.zeros((F, 2), dtype=np.int16)
    p_grimoires = np.zeros((F, 2), dtype=np.uint16)
    p_fans = np.zeros((F, 2), dtype=np.uint16)
    p_dolls = np.zeros((F, 2), dtype=np.float32)
    p_rod = np.zeros((F, 2), dtype=np.float32)
    p_dragon_star = np.zeros((F, 2), dtype=np.uint16)
    p_drops = np.zeros((F, 2), dtype=np.uint16)
    p_drop_timer = np.zeros((F, 2), dtype=np.uint16)
    p_correction = np.zeros((F, 2), dtype=np.uint8)
    p_keys = np.zeros((F, 2, 8), dtype=np.int32)
    p_skills = np.full((F, 2, 16), 0xFF, dtype=np.uint8)
    p_frame_flags = np.zeros((F, 2), dtype=np.uint32)
    p_attack_flags = np.zeros((F, 2), dtype=np.uint32)
    p_hurt = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_attack = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_attack_rot = np.zeros((F, 2), dtype=np.uint8)
    p_attack_rot_box = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_card_cost = np.full((F, 2, 5), 65535, dtype=np.uint16)
    p_tail = np.zeros((F, 2, 160), dtype=np.uint8)
    p_tail_len = np.zeros((F, 2), dtype=np.uint8)

    # EXT_V14 fields (Actor-fair + CTDE-only)
    p_deck_remaining = np.zeros((F, 2), dtype=np.uint8)
    p_hand_card_used = np.zeros((F, 2), dtype=np.uint8)
    p_has_spotlight = np.zeros((F, 2), dtype=np.uint8)
    p_confusion_timer = np.zeros((F, 2), dtype=np.int16)
    p_magic_potion_timer = np.zeros((F, 2), dtype=np.float32)
    p_stopwatch_timer = np.zeros((F, 2), dtype=np.int16)
    p_melee_invul_timer = np.zeros((F, 2), dtype=np.int16)
    p_grab_invul_timer = np.zeros((F, 2), dtype=np.int16)
    p_projectile_invul_timer = np.zeros((F, 2), dtype=np.int16)
    p_superarmor_damage_taken = np.zeros((F, 2), dtype=np.int32)
    p_skill_cancel_count = np.zeros((F, 2), dtype=np.uint8)
    p_skill_cancels_used = np.zeros((F, 2, 5), dtype=np.uint8)
    p_river_mist_counter = np.zeros((F, 2), dtype=np.int16)
    p_river_mist_speed = np.zeros((F, 2), dtype=np.float32)
    p_spell_stop_counter = np.zeros((F, 2), dtype=np.int16)

    obj_start = np.zeros((F, 2), dtype=np.int64)
    obj_count = np.zeros((F, 2), dtype=np.int64)
    o_rows = []
    boxes = []

    for t, (fr, ex) in enumerate(zip(frames, exts)):
        frame_seq[t] = fr.seq
        frame_meta[t] = (
            fr.weather, fr.displayed_weather, fr.weather_counter,
            fr.scene_id, fr.sub_mode, fr.match_state,
            fr.current_round, fr.p1_wins, fr.p2_wins,
        )
        for s in (0, 1):
            pl = fr.players[s]
            p_f32[t, s] = (pl.x, pl.y, pl.vx, pl.vy)
            p_u16[t, s] = (
                pl.action, pl.sequence, pl.pose, pl.sub,
                pl.spirit, pl.untech, pl.limit, pl.air,
                pl.hits, pl.damage, pl.max_spirit, pl.spirit_regen_delay,
                pl.time_with_broken_orb,
            )
            p_cards[t, s] = pl.cards
            p_i16[t, s] = (pl.hp, pl.flight, pl.graze_timer)
            p_i8[t, s] = (
                pl.face, pl.character, pl.kx, pl.ky,
                pl.buttons, pl.graze_frame, pl.ground_dash_count,
            )
        if ex is None:
            continue
        ok[t] = True
        flags[t] = ex.flags
        for s in (0, 1):
            ep = ex.players[s]
            p_frame[t, s] = ep.frame
            p_hitstop[t, s] = ep.hitstop
            p_n_attack[t, s] = ep.n_attack
            p_n_hurt[t, s] = ep.n_hurt
            p_time_stop[t, s] = ep.time_stop
            p_card_count[t, s] = ep.card_count
            p_card_gauge[t, s] = ep.card_gauge
            p_combo_rate[t, s] = ep.combo_rate
            p_combo_limit[t, s] = ep.combo_limit
            p_speed_power[t, s] = ep.speed_power
            p_attack_power[t, s] = ep.attack_power
            p_defense_power[t, s] = ep.defense_power
            p_sor_timer[t, s] = ep.sor_timer
            p_heal_timer[t, s] = ep.heal_timer
            p_grimoires[t, s] = ep.grimoires
            p_fans[t, s] = ep.fans
            p_dolls[t, s] = ep.dolls
            p_rod[t, s] = ep.rod
            p_dragon_star[t, s] = ep.dragon_star
            p_drops[t, s] = ep.drops
            p_drop_timer[t, s] = ep.drop_timer
            p_correction[t, s] = ep.correction
            p_keys[t, s] = ep.keys
            p_skills[t, s] = np.frombuffer(ep.skills, dtype=np.uint8)
            p_frame_flags[t, s] = ep.frame_flags
            p_attack_flags[t, s] = ep.attack_flags
            p_hurt[t, s] = ep.hurt
            p_attack[t, s] = ep.attack
            p_attack_rot[t, s] = ep.attack_rot
            p_attack_rot_box[t, s] = ep.attack_rot_box
            p_card_cost[t, s] = ep.card_cost
            p_tail[t, s] = np.frombuffer(ep.tail, dtype=np.uint8)
            p_tail_len[t, s] = ep.tail_len
            if ex.v14 is not None:
                v14 = ex.v14[s]
                p_deck_remaining[t, s] = v14.deck_remaining
                p_hand_card_used[t, s] = v14.hand_card_used
                p_has_spotlight[t, s] = v14.has_spotlight
                p_confusion_timer[t, s] = v14.confusion_timer
                p_magic_potion_timer[t, s] = v14.magic_potion_timer
                p_stopwatch_timer[t, s] = v14.stopwatch_timer
                p_melee_invul_timer[t, s] = v14.melee_invul_timer
                p_grab_invul_timer[t, s] = v14.grab_invul_timer
                p_projectile_invul_timer[t, s] = v14.projectile_invul_timer
                p_superarmor_damage_taken[t, s] = v14.superarmor_damage_taken
                p_skill_cancel_count[t, s] = v14.skill_cancel_count
                p_skill_cancels_used[t, s] = v14.skill_cancels_used
                p_river_mist_counter[t, s] = v14.river_mist_counter
                p_river_mist_speed[t, s] = v14.river_mist_speed
                p_spell_stop_counter[t, s] = v14.spell_stop_counter

            obj_start[t, s] = len(o_rows)
            obj_count[t, s] = len(ex.objects[s])
            for eo in ex.objects[s]:
                bs = len(boxes)
                nh = min(int(eo.n_hurt), len(eo.hurt), 5)
                na = min(int(eo.n_attack), len(eo.attack), 5)
                nr = len(eo.attack_rot_box)
                for b in eo.hurt[:nh]:
                    boxes.append(b)
                for b in eo.attack[:na]:
                    boxes.append(b)
                for b in eo.attack_rot_box[:nr]:
                    boxes.append(b)
                o_rows.append((
                    eo.id, eo.x, eo.y, eo.vx, eo.vy, eo.frame, eo.image, eo.frame_flags, eo.attack_flags,
                    eo.action, eo.hp, eo.hitstop, eo.direction, eo.n_attack, eo.n_hurt, eo.attack_rot,
                    eo.active, eo.collision_type, eo.collision_limit, eo.graze_counter, eo.projectile_hits,
                    bs, nh, na, nr,
                ))

    E = len(o_rows)
    box_arr = np.asarray(boxes, dtype=np.int32).reshape(-1, 4) if boxes else np.zeros((1, 4), dtype=np.int32)
    def col(idx, dt):
        return np.asarray([r[idx] for r in o_rows], dtype=dt) if E else np.zeros(0, dtype=dt)

    x_ns = SimpleNamespace(
        ok=ok, flags=flags,
        p_frame=p_frame, p_hitstop=p_hitstop, p_n_attack=p_n_attack, p_n_hurt=p_n_hurt,
        p_time_stop=p_time_stop, p_card_count=p_card_count, p_card_gauge=p_card_gauge,
        p_combo_rate=p_combo_rate, p_combo_limit=p_combo_limit, p_speed_power=p_speed_power,
        p_attack_power=p_attack_power, p_defense_power=p_defense_power, p_sor_timer=p_sor_timer,
        p_heal_timer=p_heal_timer, p_grimoires=p_grimoires, p_fans=p_fans, p_dolls=p_dolls,
        p_rod=p_rod, p_dragon_star=p_dragon_star, p_drops=p_drops, p_drop_timer=p_drop_timer,
        p_correction=p_correction, p_keys=p_keys, p_skills=p_skills,
        p_frame_flags=p_frame_flags, p_attack_flags=p_attack_flags,
        p_hurt=p_hurt, p_attack=p_attack, p_attack_rot=p_attack_rot, p_attack_rot_box=p_attack_rot_box,
        p_card_cost=p_card_cost, p_tail=p_tail, p_tail_len=p_tail_len,
        p_deck_remaining=p_deck_remaining, p_hand_card_used=p_hand_card_used,
        p_has_spotlight=p_has_spotlight, p_confusion_timer=p_confusion_timer,
        p_magic_potion_timer=p_magic_potion_timer, p_stopwatch_timer=p_stopwatch_timer,
        p_melee_invul_timer=p_melee_invul_timer, p_grab_invul_timer=p_grab_invul_timer,
        p_projectile_invul_timer=p_projectile_invul_timer, p_superarmor_damage_taken=p_superarmor_damage_taken,
        p_skill_cancel_count=p_skill_cancel_count, p_skill_cancels_used=p_skill_cancels_used,
        p_river_mist_counter=p_river_mist_counter, p_river_mist_speed=p_river_mist_speed,
        p_spell_stop_counter=p_spell_stop_counter,
        obj_start=obj_start, obj_count=obj_count,
        o_id=col(0, np.uint32), o_x=col(1, np.float32), o_y=col(2, np.float32),
        o_vx=col(3, np.float32), o_vy=col(4, np.float32), o_frame=col(5, np.uint32),
        o_image=col(6, np.uint32), o_frame_flags=col(7, np.uint32), o_attack_flags=col(8, np.uint32),
        o_action=col(9, np.uint16), o_hp=col(10, np.int16), o_hitstop=col(11, np.int16),
        o_direction=col(12, np.int8), o_n_attack=col(13, np.uint8), o_n_hurt=col(14, np.uint8),
        o_attack_rot=col(15, np.uint8), o_active=col(16, np.uint8),
        o_collision_type=col(17, np.uint8), o_collision_limit=col(18, np.int8),
        o_graze_counter=col(19, np.int16), o_projectile_hits=col(20, np.int16),
        o_box_start=col(21, np.int64),
        o_box_n=np.asarray([[r[22], r[23], r[24]] for r in o_rows], dtype=np.int64) if E else np.zeros((0, 3), dtype=np.int64),
        box=box_arr,
    )
    cache_ns = SimpleNamespace(
        frame_seq=frame_seq, frame_meta=frame_meta,
        p_f32=p_f32, p_u16=p_u16, p_cards=p_cards, p_i16=p_i16, p_i8=p_i8,
    )

    class _Block:
        def __init__(self):
            self.cache = cache_ns
            self.x = x_ns
            self.matches = [dict(stem="syn0", frame_start=0, frame_end=F)]
            self.match_start = np.array([0], dtype=np.int64)
            self.match_end = np.array([F], dtype=np.int64)
            self.n_frames = F

        def match_of(self, g):
            return np.zeros_like(np.asarray(g, dtype=np.int64))

    return _Block()


# ---- 1. Unambiguous V14 Action Space & Macro Execution ----------------------------------------------------

def test_chords_v14_sp_free_and_exhaustive():
    assert N_INTENT == 9
    assert N_CHORD == 12
    assert CHORDS_V14 == (0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x09, 0x0A, 0x0C, 0x18, 0x05, 0x0D)
    assert all((c & BIT_SP) == 0 for c in CHORDS_V14)
    assert USE_D_BITS == (0x20, 0x28)
    assert AIR_COMBO_LOCK_ENABLED is False
    for idx, bits in enumerate(CHORDS_V14):
        assert bits_to_chord(bits) == idx
        assert bits_to_chord(bits | BIT_SP) == idx  # bit5 always stripped in chord mapper


def test_decode_v14_action_and_usecard_rising_edge_pulse():
    wd, b, it, h = decode_v14_action(INTENT_DIRECT, 4, 4, 1, 0, 3, face=1)
    assert (wd, b, it, h) == (4, 0x08, 0, 3)

    wd, b, it, h = decode_v14_action(INTENT_USE_CARD, 4, 0, 1, 0, 3, face=1)
    assert (wd, b, it, h) == (4, 0x28, 5, 0)

    wd_l, b_l, it_l, h_l = decode_v14_action(INTENT_USE_CARD, 4, 0, 0, 0, 2, face=-1)
    assert (wd_l, b_l, it_l, h_l) == (5, 0x20, 5, 0)

    m = Macro(hold_durations=(1, 2, 3, 4), interruptible=True, v14_mode=True)
    k0 = m.tick((4, 0x28, INTENT_USE_CARD, 3), face=1)
    assert k0 == (-1, 0, 0x28) and len(m.q) == 0
    # Consecutive UseCard while prev emitted bit5 == 1: release frame first keeping direction & D, then rising edge!
    k1 = m.tick((4, 0x28, INTENT_USE_CARD, 0), face=1)
    assert k1 == (-1, 0, 0x08) and len(m.q) == 1
    k2 = m.tick((0, 0, INTENT_DIRECT, 0), face=1)
    assert k2 == (-1, 0, 0x28) and len(m.q) == 0
    # Direct strictly strips bit5
    k3 = m.tick((4, 0x20 | 0x08, INTENT_DIRECT, 0), face=1)
    assert k3 == (-1, 0, 0x08)


def test_macro_44_preserves_guard_and_crossup_aborts_motion():
    for kwargs in (dict(v8_mode=True), dict(v14_mode=True)):
        m = Macro(hold_durations=(1, 2, 3, 4), interruptible=True, **kwargs)
        assert m.tick((4, 0, 0, 0), face=1) == (-1, 0, 0)
        seq = [m.tick((0, 0, INTENT_44, 0), face=1) for _ in range(3)]
        assert seq == [(-1, 0, 0), (0, 0, 0), (-1, 0, 0)]
        assert not m.q

    m = Macro(hold_durations=(1, 2, 3, 4), interruptible=True, v14_mode=True)
    k0 = m.tick((0, BIT_B, 1, 0), face=1)
    assert k0 == (0, 1, 0) and len(m.q) == 2 and m._in_motion
    k1 = m.tick((5, 0, INTENT_DIRECT, 0), face=-1)
    assert k1 == (1, 0, 0) and not m._in_motion and len(m.q) == 0


def test_broadened_66_44_dash_matcher_for_air_dashes():
    T = 20
    act, kx, ky, face, btns = [0] * T, [0] * T, [0] * T, [1] * T, [0] * T
    ok = [True] * (T - 1)
    kx[3], ky[3] = 1, -1
    kx[4], ky[4] = 1, -1
    kx[5], ky[5] = 0, 0
    kx[6], ky[6] = 0, 0
    kx[7], ky[7] = 1, 0
    act[8] = 202
    kx[12], ky[12] = -1, -1
    kx[13], ky[13] = -1, -1
    kx[14], ky[14] = 0, 0
    kx[15], ky[15] = 0, 0
    kx[16], ky[16] = -1, 0
    act[17] = 203
    lbl = label_intents_v14(act, kx, ky, face, btns, char=0, ok=ok)
    intents = [x[0] for x in lbl]
    assert INTENT_66 in intents and INTENT_44 in intents


# ---- 2. Fair Actor-Local Single-Edge Interrupts -----------------------------------------------------------

def test_should_interrupt_v14_three_edges_and_batch_parity():
    kn = knowledge()
    wu_char, wu_act, wu_seq = None, None, None
    for key, r in kn._row_of_key.items():
        ch = (key >> 48) & 0xFFFF
        ac = (key >> 32) & 0xFFFF
        sq = (key >> 16) & 0xFFFF
        if ch == 0 and ac in (197, 198, 199, 97, 98, 99) and r[P_LOOP] == 0 and r[P_TOTAL] >= 12:
            if kn.wakeup_remaining_frames(ch, ac, sq, key & 0xFFFF, 0) >= 12:
                wu_char, wu_act, wu_seq = ch, ac, sq
                break
    assert wu_act is not None
    # Walk every non-looping sequence of this wakeup animation to cover trailing seq chains too
    all_seq_rows = sorted(
        [( (key >> 16) & 0xFFFF, key & 0xFFFF, r) for key, r in kn._row_of_key.items()
         if (key >> 32) == ((wu_char << 16) | wu_act) and r[P_LOOP] == 0],
        key=lambda kv: (kv[0], kv[2][P_OFF]),
    )
    timeline = []
    for sq, ps, r in all_seq_rows:
        if sq < wu_seq:
            continue
        for sb in range(int(r[P_DUR])):
            timeline.append((sq, ps, sb))

    # 1. self_can_act_edge
    f0 = w.Fighter(character=0, action=300)
    f1 = w.Fighter(character=0, action=300)
    e0, e1 = w.ExtFighter(frame_flags=0x00, hitstop=0), w.ExtFighter(frame_flags=0x20, hitstop=0)
    assert interrupt_v14_reasons(f0, f1, e0, e1, 2, kn) == (True, False, False)
    assert should_interrupt_v14(f1, f1, e1, e1, 2, kn) is False

    # 2. self_hitstop_end
    fb = w.Fighter(character=0, action=155)
    assert interrupt_v14_reasons(fb, fb, w.ExtFighter(hitstop=4), w.ExtFighter(hitstop=3), 2, kn) == (False, True, False)
    assert interrupt_v14_reasons(fb, fb, w.ExtFighter(hitstop=3), w.ExtFighter(hitstop=2), 2, kn) == (False, False, False)
    fa = w.Fighter(character=0, action=305)
    assert interrupt_v14_reasons(fa, fa, w.ExtFighter(hitstop=1), w.ExtFighter(hitstop=0), 0, kn) == (False, True, False)
    fi = w.Fighter(character=0, action=0)
    assert should_interrupt_v14(fi, fi, w.ExtFighter(hitstop=4), w.ExtFighter(hitstop=3), 2, kn) is False

    # 3. self_wakeup_buffer_edge: fires strictly once at rem == K + 2
    for K in (0, 2, 4):
        fires = []
        prev_f, prev_e = w.Fighter(character=wu_char, action=0), w.ExtFighter(frame_flags=0, hitstop=0)
        for idx, (sq, ps, sb) in enumerate(timeline):
            cur_f = w.Fighter(character=wu_char, action=wu_act, sequence=sq, pose=ps, sub=sb)
            cur_e = w.ExtFighter(frame_flags=0, hitstop=0)
            r = interrupt_v14_reasons(prev_f, cur_f, prev_e, cur_e, K, kn)
            if r[2]:
                fires.append((idx, wakeup_remaining_frames_one(kn, wu_char, wu_act, sq, ps, sb)))
            prev_f, prev_e = cur_f, cur_e
        assert len(fires) == 1 and fires[0][1] == K + 2

    # Batch == scalar parity
    L = len(timeline) + 6
    actions = np.array([300, 300, 155, 155, 155, 0] + [wu_act] * len(timeline), dtype=np.int64)
    seqs = np.array([0] * 6 + [sq for sq, _, _ in timeline], dtype=np.int64)
    poses = np.array([0] * 6 + [ps for _, ps, _ in timeline], dtype=np.int64)
    subs = np.array([0] * 6 + [sb for _, _, sb in timeline], dtype=np.int64)
    ffs = np.zeros(L, dtype=np.int64); ffs[1] = 0x20
    hs = np.zeros(L, dtype=np.int64); hs[2], hs[3], hs[4] = 5, 3, 2
    ef = np.zeros(L, dtype=np.int64)
    eok = np.ones(L, dtype=bool)
    K = 2
    batch = should_interrupt_v14_batch(np.zeros(L, dtype=np.int64), actions, seqs, poses, subs, ffs, hs, ef, eok, K, kn)
    scalar = [False]
    for t in range(1, L):
        m0 = w.Fighter(character=0, action=int(actions[t - 1]), sequence=int(seqs[t - 1]), pose=int(poses[t - 1]), sub=int(subs[t - 1]))
        m1 = w.Fighter(character=0, action=int(actions[t]), sequence=int(seqs[t]), pose=int(poses[t]), sub=int(subs[t]))
        x0 = w.ExtFighter(frame_flags=int(ffs[t - 1]), hitstop=int(hs[t - 1]))
        x1 = w.ExtFighter(frame_flags=int(ffs[t]), hitstop=int(hs[t]))
        scalar.append(should_interrupt_v14(m0, m1, x0, x1, K, kn))
    assert np.array_equal(batch, np.asarray(scalar, dtype=bool))


def test_build_labels_v14_arrays_unambiguous_and_onset_masks():
    L = 14
    act = np.zeros(L + 1, dtype=np.int64)
    seq = np.zeros(L + 1, dtype=np.int64)
    pose = np.zeros(L + 1, dtype=np.int64)
    sub = np.zeros(L + 1, dtype=np.int64)
    kx = np.zeros(L + 1, dtype=np.int64)
    ky = np.zeros(L + 1, dtype=np.int64)
    btns = np.zeros(L + 1, dtype=np.int64)
    face = np.ones(L + 1, dtype=np.int64)

    kx[3] = -1; btns[3] = BIT_D | BIT_SP
    kx[4] = -1; btns[4] = BIT_D | BIT_SP
    kx[7] = 1; btns[7] = 0x05

    ff = np.full(L, 0x20, dtype=np.int64)
    ff[10:12] = 0x00; act[10:12] = 70
    hs = np.zeros(L, dtype=np.int64)
    eok = np.ones(L, dtype=bool)
    out = build_labels_v14_arrays(act, seq, pose, sub, kx, ky, btns, face, char=0, frame_flags=ff, hitstop=hs, ext_ok=eok)
    assert out["intent"][2] == INTENT_USE_CARD and out["use_d"][2] == 1 and out["dir"][2] == 4 and out["hold"][2] == 0
    assert out["intent"][3] == INTENT_DIRECT and out["chord"][3] == 4
    assert out["intent"][6] == INTENT_DIRECT and out["chord"][6] == 10 and out["dir"][6] == 5
    assert bool(out["dir_onset_mask"][2]) is True and bool(out["dir_onset_mask"][3]) is False
    assert bool(out["cancellable_window_mask"][2]) is True and bool(out["cancellable_window_mask"][10]) is False


# ---- 3. 48-Dim Causal OpponentProfileV14 ------------------------------------------------------------------

def test_opponent_profile_v14_dims_wakeup_197_198_199_gating_bo3_and_parity():
    assert OPP_PROFILE_DIM == 48 and len(OPP_PROFILE_NAMES) == 48
    frames = []

    def add(ms, rnd, w1, w2, a0, x0, y0, a1, x1, y1, repeat=1):
        for _ in range(repeat):
            frames.append(w.Frame(
                seq=len(frames) + 1, weather=21,
                players=(
                    w.Fighter(character=0, face=1, x=x0, y=y0, action=a0),
                    w.Fighter(character=5, face=-1, x=x1, y=y1, action=a1),
                ),
                match_state=ms, current_round=rnd, p1_wins=w1, p2_wins=w2,
            ))

    add(0, 0, 0, 0, 0, 400.0, 0.0, 197, 800.0, 0.0, repeat=5)
    add(1, 0, 0, 0, 0, 400.0, 0.0, 198, 800.0, 0.0, repeat=5)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 0, 700.0, 0.0, repeat=10)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 97, 700.0, 0.0, repeat=3)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 197, 650.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 0, 650.0, 0.0, repeat=3)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 603, 650.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 198, 720.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 0, 720.0, 0.0, repeat=15)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 199, 720.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 0, 720.0, 0.0, repeat=15)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 60, 700.0, 120.0, repeat=3)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 180, 680.0, 120.0, repeat=3)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 60, 700.0, 120.0, repeat=3)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 181, 740.0, 120.0, repeat=3)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 60, 700.0, 100.0, repeat=3)
    add(2, 0, 0, 0, 0, 400.0, 0.0, 97, 700.0, 0.0, repeat=3)
    add(2, 0, 0, 0, 0, 500.0, 0.0, 151, 600.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 500.0, 0.0, 0, 600.0, 0.0, repeat=2)
    add(2, 0, 0, 0, 0, 500.0, 0.0, 301, 600.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 500.0, 0.0, 152, 600.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 500.0, 0.0, 201, 650.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 500.0, 0.0, 155, 600.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 500.0, 0.0, 220, 650.0, 0.0, repeat=4)
    add(2, 0, 0, 0, 0, 500.0, 0.0, 302, 580.0, 0.0, repeat=2)
    add(2, 0, 0, 0, 55, 500.0, 0.0, 302, 580.0, 0.0, repeat=3)
    add(2, 0, 0, 0, 0, 500.0, 0.0, 0, 580.0, 0.0, repeat=2)
    add(2, 0, 0, 0, 143, 500.0, 0.0, 306, 580.0, 0.0, repeat=3)
    add(2, 0, 0, 0, 0, 300.0, 0.0, 405, 900.0, 0.0, repeat=2)
    add(2, 0, 0, 0, 60, 300.0, 0.0, 405, 900.0, 0.0, repeat=3)
    ko_start = len(frames)
    add(3, 1, 1, 0, 0, 400.0, 0.0, 197, 800.0, 0.0, repeat=10)
    r2_start = len(frames)
    add(2, 1, 1, 0, 0, 400.0, 0.0, 198, 700.0, 0.0, repeat=5)

    F = len(frames)
    ms = np.array([f.match_state for f in frames])
    cr = np.array([f.current_round for f in frames])
    w1 = np.array([f.p1_wins for f in frames])
    w2 = np.array([f.p2_wins for f in frames])
    act = np.array([[p.action for p in f.players] for f in frames])
    xs = np.array([[p.x for p in f.players] for f in frames])
    ys = np.array([[p.y for p in f.players] for f in frames])
    ch = np.array([[p.character for p in f.players] for f in frames])
    fc = np.array([[p.face for p in f.players] for f in frames])

    batch = profile_sequence_v14(ms, cr, w1, w2, act, xs, ys, ch, fc)
    assert batch.shape == (F, 2, 48) and batch.dtype == np.float32

    live = LiveOpponentProfileV14()
    live_out = np.zeros_like(batch)
    for t, fr in enumerate(frames):
        live.push(fr)
        live_out[t, 0] = live.vector(0)
        live_out[t, 1] = live.vector(1)
    assert float(np.abs(batch - live_out).max()) < 1e-5
    assert np.all(batch[:10] == 0.0)
    for t in range(ko_start, r2_start):
        assert np.array_equal(batch[t, 0], batch[ko_start - 1, 0])
    end_r1 = batch[ko_start - 1, 0]
    assert end_r1[24] > 0.0 and end_r1[25] > 0.0 and end_r1[26] > 0.0
    assert pytest.approx(end_r1[24] + end_r1[25] + end_r1[26], abs=1e-5) == 1.0
    assert end_r1[27] > 0.0 and pytest.approx(end_r1[28], abs=1e-5) == 1.0 - 0.80 ** 3
    assert end_r1[29] > 0.0 and end_r1[30] > 0.0 and end_r1[31] > 0.0
    assert end_r1[33] > 0.0 and end_r1[36] > 0.0 and end_r1[37] > 0.0
    assert end_r1[39] > 0.0 and end_r1[43] > 0.0 and end_r1[44] > 0.0
    assert pytest.approx(end_r1[47], abs=1e-5) == 0.5
    assert pytest.approx(batch[-1, 0, 47], abs=1e-5) == 1.0
    live.reset()
    assert np.all(live.vector(0) == 0.0)


# ---- 4. run_agent.py DecidedQueue fixes -------------------------------------------------------------------

def test_run_agent_decided_queue_right_pad_replace_last_and_k_shrink():
    spec = importlib.util.spec_from_file_location("run_agent_v14_q", ROOT / "scripts/run_agent.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)

    dq = ra.DecidedQueue(2)
    assert dq.pending() == ((0, 0, 0), (0, 0, 0))
    dq.push((1, 0, 1))
    assert dq.pending() == ((0, 0, 0), (1, 0, 1))
    dq.push((-1, 0, 2))
    assert dq.pending() == ((1, 0, 1), (-1, 0, 2))
    dq.rollback_last()
    assert dq.pending() == ((0, 0, 0), (1, 0, 1))
    dq.push((0, 1, 4))
    assert dq.pending() == ((1, 0, 1), (0, 1, 4))

    dq4 = ra.DecidedQueue(4)
    for k in ((1, 0, 1), (1, 0, 2), (1, 0, 4), (1, 0, 8)):
        dq4.push(k)
    dq4.sync_k(2)
    assert dq4.pending() == ((1, 0, 4), (1, 0, 8)) and dq4.last_executed == (1, 0, 2)
    dq4.sync_k(3)
    assert dq4.pending() == ((1, 0, 2), (1, 0, 4), (1, 0, 8))


# ---- 5. V14 Observation Assembly Fairness, Feature Fixes, MV Dual-Hand Mask, Delayed op_cards, CTDE -------

def test_assemble_v14_mv_dual_hand_mask_delayed_op_cards_and_zero_ctde_leakage():
    # Frame 0: Normal weather, P2 has cards (100, 200, 12, 65535, 65535)
    # Frame 3: P2 changes hand to (201, 202, 203, 204, 205), weather still Clear -> lag=3 actor MUST see frame 0 op_cards!
    # Frame 4: Mountain Vapor (w=11) -> actor MUST mask BOTH me_cards AND op_cards while Critic sees BOTH unmasked!
    # Frame 5: Aurora (disp=19, actual=TYPHOON=13) -> actor sees AURORA masked while Critic sees TYPHOON unmasked!
    v14_a = (
        w.ExtPlayerV14(
            deck_remaining=14, hand_card_used=2, has_spotlight=1, confusion_timer=60,
            magic_potion_timer=120.0, stopwatch_timer=90,
            melee_invul_timer=15, grab_invul_timer=10, projectile_invul_timer=20,
            superarmor_damage_taken=500, skill_cancel_count=2, skill_cancels_used=(1, 0, 1, 0, 0),
            river_mist_counter=45, river_mist_speed=3.5, spell_stop_counter=30,
        ),
        w.ExtPlayerV14(
            deck_remaining=11, hand_card_used=4, has_spotlight=0, confusion_timer=0,
            melee_invul_timer=25, grab_invul_timer=5, projectile_invul_timer=12,
            superarmor_damage_taken=1200, skill_cancel_count=3, skill_cancels_used=(0, 1, 0, 1, 1),
            river_mist_counter=-30, river_mist_speed=-2.0, spell_stop_counter=0,
        ),
    )
    ep0 = w.ExtFighter(frame=5, frame_flags=0x20, card_count=3, card_gauge=200, skills=bytes([4, 2, 0, 1] + [0xFF] * 12))
    ep1 = w.ExtFighter(frame=10, frame_flags=0x20, card_count=4, card_gauge=350, skills=bytes([1, 1, 1, 1] + [0xFF] * 12))
    cards_me = (100, 101, 200, 12, 65535)  # slot0=100(at lv4 cap!), slot1=101(upgrade lv2->3), slot2=spell, slot3=12(cost 0)
    cards_op_early = (100, 200, 13, 65535, 65535)
    cards_op_late = (201, 202, 203, 204, 205)

    frames, exts = [], []
    for t in range(6):
        wx = MOUNTAIN_VAPOR if t == 4 else (TYPHOON if t == 5 else 21)
        disp = MOUNTAIN_VAPOR if t == 4 else (AURORA if t == 5 else 21)
        op_c = cards_op_early if t < 3 else cards_op_late
        frames.append(w.Frame(
            seq=t + 1, weather=wx, displayed_weather=disp, weather_counter=500, match_state=2,
            current_round=1, p1_wins=1, p2_wins=0,
            players=(
                w.Fighter(x=400.0, y=0.0, face=1, character=5, action=155, hp=8000, spirit=200,
                          untech=16384, air=3, flight=150, graze_timer=2, time_with_broken_orb=2400, cards=cards_me),
                w.Fighter(x=700.0, y=0.0, face=-1, character=0, action=301, hp=9000, spirit=65530,
                          untech=50, air=2, flight=60, graze_timer=1, time_with_broken_orb=4800, cards=op_c),
            ),
        ))
        exts.append(w.Ext(seq=t + 1, time=100 + t, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep0, ep1), v14=v14_a))

    blk = make_synthetic_v14_block(frames, exts)

    # 1. Delayed op_cards: at g_me=3, g_opp=0, Actor MUST see cards_op_early (3 cards), NOT cards_op_late (5 cards)!
    xa = A14.assemble_v14(blk, [3], [0], g_opp=[0], ready=[True])
    assert "c_priv" not in xa and "priv" not in xa
    # Opponent slots are indices 5..9: early hand has 3 valid cards (5,6,7), empty (8,9)
    slot_valid_col = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("slot_valid")
    assert list(xa["card_slots"][0, 5:10, slot_valid_col]) == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert xa["card_idx"][0, 5] == T14.card_row(0, 100)
    assert xa["card_idx"][0, 8] == 0 and xa["card_idx"][0, 9] == 0

    # Check fixed fighter cols & rel cols on frame 3:
    fcol = {n: i for i, n in enumerate(A14.FIGHTER_COLS_V14)}
    assert pytest.approx(xa["self"][0, fcol["broken_orb"]], abs=1e-5) == 2400.0 / 4800.0
    assert xa["self"][0, fcol["is_untech_sentinel"]] == 1.0
    assert pytest.approx(xa["self"][0, fcol["untech_norm"]], abs=1e-5) == 1.0
    assert xa["self"][0, fcol["air"]] == 3.0  # unclipped 0..3!
    assert pytest.approx(xa["self"][0, fcol["flight"]], abs=1e-5) == 150.0 / 300.0
    assert pytest.approx(xa["self"][0, fcol["graze_timer"]], abs=1e-5) == 1.0  # 2 / 2.0
    assert xa["self"][0, fcol["has_spotlight"]] == 1.0
    # Check rel: osp=65530 wrapped negative -> treated as 0 -> opp_spirit_lt200 == 1.0; my_spirit=200 & blocking(155) -> my_crush=1.0
    rcol = {n: i for i, n in enumerate(A14.REL_COLS_V14)}
    assert xa["rel"][0, rcol["opp_spirit_lt200"]] == 1.0
    assert xa["rel"][0, rcol["my_spirit_lt250_blocking"]] == 1.0
    assert pytest.approx(xa["rel"][0, rcol["me_wins"]], abs=1e-5) == 0.5
    assert xa["rel"][0, rcol["is_match_point_me"]] == 1.0 and xa["rel"][0, rcol["is_match_point_opp"]] == 0.0
    assert pytest.approx(xa["rel"][0, rcol["round_idx"]], abs=1e-5) == 0.5

    # Check dynamic skill-slot alignment & Card 12 cost == 0:
    at_lv4_col = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("at_lv4_cap")
    up_col = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("is_same_var_upgrade")
    cost_col = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("cost")
    usable_col = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("usable_now")
    assert xa["card_slots"][0, 0, at_lv4_col] == 1.0     # Youmu cid 100 at lv4 cap!
    assert xa["card_slots"][0, 1, up_col] == 1.0         # Youmu cid 101 at lv2 -> upgrade!
    assert xa["card_slots"][0, 3, cost_col] == 0.0       # Card 12 Yoi-goshi cost == 0!
    assert xa["card_slots"][0, 3, usable_col] == 1.0     # Card 12 usable in blockstun 155!
    assert xa["card_slots"][0, 0, usable_col] == 0.0     # Skill card NOT usable in blockstun 155!

    # 2. Mountain Vapor (frame 4): Actor MUST mask BOTH me_cards (0..4) AND op_cards (5..9), preserving slot_valid=1 & card_count!
    mv_col = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("mv_masked")
    xa_mv = A14.assemble_v14(blk, [4], [0], g_opp=[4], ready=[True])
    assert np.all(xa_mv["card_idx"][0] == 0)  # ZERO card ID leakage on BOTH hands!
    assert list(xa_mv["card_slots"][0, 0:5, slot_valid_col]) == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert list(xa_mv["card_slots"][0, 5:10, slot_valid_col]) == [1.0, 1.0, 1.0, 1.0, 1.0]
    assert list(xa_mv["card_slots"][0, 0:5, mv_col]) == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert list(xa_mv["card_slots"][0, 5:10, mv_col]) == [1.0, 1.0, 1.0, 1.0, 1.0]
    # Static semantics and costs MUST be strictly 0.0 on BOTH hands under MV!
    assert np.all(xa_mv["card_slots"][0, :, : A14.CARD_STATIC_DIM] == 0.0)
    assert np.all(xa_mv["card_slots"][0, :, cost_col] == 0.0)
    # Card count in card_global preserved!
    assert xa_mv["card_global"][0, 1] == pytest.approx(3.0 / 5.0)
    assert xa_mv["card_global"][0, 5] == pytest.approx(4.0 / 5.0)

    # Critic MUST see UNMASKED hands under Mountain Vapor AND CTDE c_priv timers!
    xc_mv = A14.assemble_critic_v14(blk, [4], [0])
    assert xc_mv["card_idx"][0, 0] == T14.card_row(5, 100)
    assert xc_mv["card_idx"][0, 5] == T14.card_row(0, 201)
    assert np.all(xc_mv["card_slots"][0, :, mv_col] == 0.0)
    assert xc_mv["c_priv"].shape == (1, A14.C_PRIV_DIM)
    assert xc_mv["c_priv"][0, 0] == pytest.approx(15.0 / 60.0)   # me melee_invul_timer
    assert xc_mv["c_priv"][0, 13] == pytest.approx(25.0 / 60.0)  # op melee_invul_timer
    assert xc_mv["c_priv"][0, 12] == pytest.approx(30.0 / 60.0)  # me spell_stop_counter

    # 3. Aurora (frame 5): Actor sees AURORA (19+1=20) masked, Critic sees TYPHOON (13+1=14) unmasked!
    xa_au = A14.assemble_v14(blk, [5], [0], g_opp=[5], ready=[True])
    xc_au = A14.assemble_critic_v14(blk, [5], [0])
    assert int(xa_au["weather_ids"][0, 0]) == AURORA + 1
    assert int(xc_au["weather_ids"][0, 0]) == TYPHOON + 1

    # 4. Zero CTDE leakage: mutating ALL CTDE-only fields in block MUST NOT change Actor output by 1 bit!
    blk.x.p_melee_invul_timer[:] = 99
    blk.x.p_grab_invul_timer[:] = 88
    blk.x.p_projectile_invul_timer[:] = 77
    blk.x.p_superarmor_damage_taken[:] = 3000
    blk.x.p_skill_cancel_count[:] = 5
    blk.x.p_skill_cancels_used[:] = 1
    blk.x.p_river_mist_counter[:] = 250
    blk.x.p_river_mist_speed[:] = 12.0
    blk.x.p_spell_stop_counter[:] = 55
    xa2 = A14.assemble_v14(blk, [3], [0], g_opp=[0], ready=[True])
    for k in xa:
        assert np.array_equal(xa[k], xa2[k]), f"CTDE leakage detected in actor key {k!r}!"

    # 5. Verify PolicyV14 & CriticV14 forward pass cleanly with assemble_v14 / assemble_critic_v14 outputs!
    actor = M14.PolicyV14(aux=False).eval()
    critic = P14.CriticV14().eval()
    t_act = {k: torch.from_numpy(v) for k, v in xa.items() if k != "ext_ok"}
    t_act["extra"] = torch.zeros(1, A14.EXTRA, dtype=torch.float32)
    t_crit = {k: torch.from_numpy(v) for k, v in xc_mv.items() if k != "ext_ok"}
    with torch.inference_mode():
        feat, hf, hs, _ = actor.forward_step(t_act, torch.zeros(1, actor.d), torch.zeros(1, actor.d_slow))
        assert feat.shape == (1, actor.head_dim)
        vd, vn, hc = critic.step(t_crit)
        assert vd.shape == (1, 2) and hc.shape == (1, critic.d_c)


def test_pb_decorative_particle_downweighting_and_v14_all_pe():
    # Spawn 40 nearby purely decorative active particles + 4 farther own setups (with hurtbox/hp) ->
    # ALL 4 own setups MUST survive in E_BACK = 32!
    # Also spawn Reisen 10|847 unboxed clone (ct=1) -> MUST enter E_ENEMY via v14_all!
    decor = [
        w.ExtObject(
            id=100 + i, x=410.0 + i * 2.0, y=10.0, vx=0.0, vy=0.0, frame=5, image=50,
            frame_flags=0, attack_flags=0, action=899, hp=0, hitstop=0, direction=1,
            n_attack=0, n_hurt=0, active=1, collision_type=0, collision_limit=0,
        )
        for i in range(40)
    ]
    setups = [
        w.ExtObject(
            id=500 + i, x=900.0 + i * 20.0, y=20.0, vx=0.0, vy=0.0, frame=120, image=304,
            frame_flags=0x40, attack_flags=0, action=805, hp=100, hitstop=0, direction=1,
            n_attack=0, n_hurt=1, hurt=((890, -40, 910, 0),), active=1, collision_type=0, collision_limit=0,
        )
        for i in range(4)
    ]
    reisen_clone = w.ExtObject(
        id=900, x=600.0, y=0.0, vx=0.0, vy=0.0, frame=180, image=100,
        frame_flags=0, attack_flags=0, action=847, hp=0, hitstop=0, direction=-1,
        n_attack=0, n_hurt=0, active=1, collision_type=1, collision_limit=0,
    )
    f = w.Frame(
        seq=1, weather=21, match_state=2,
        players=(
            w.Fighter(x=400.0, y=0.0, face=1, character=3, action=0),
            w.Fighter(x=800.0, y=0.0, face=-1, character=10, action=0),
        ),
    )
    e = w.Ext(
        seq=1, time=10, flags=w.EXT_OBJ_V2,
        players=(w.ExtFighter(), w.ExtFighter()),
        objects=(tuple(decor + setups), (reisen_clone,)),
        object_totals=(44, 1),
    )
    blk = make_synthetic_v14_block([f], [e])
    xa = A14.assemble_v14(blk, [0], [0], g_opp=[0], ready=[True])
    # Reisen 10|847 clone admitted into PE!
    assert bool(xa["obj_e_mask"][0, 0]) is True
    age_col = A14.OBJ_COLS_V14.index("obj_age")
    assert xa["obj_e"][0, 0, age_col] == pytest.approx(180.0 / 360.0)
    # All 4 own setups ranked FIRST in PB (indices 0..3) ahead of all 40 closer decorative particles!
    assert int(xa["obj_b_mask"][0].sum()) == A14.E_BACK
    hp_col = A14.OBJ_COLS_V14.index("hp")
    for slot in range(4):
        assert xa["obj_b"][0, slot, hp_col] > 0.0
        assert xa["obj_b"][0, slot, age_col] == pytest.approx(120.0 / 360.0)


def test_delayed_ext_delays_v14_extension_fields():
    e0 = w.Ext(seq=1, time=1, flags=w.EXT_V14, v14=(w.ExtPlayerV14(deck_remaining=20), w.ExtPlayerV14(deck_remaining=19)))
    e1 = w.Ext(seq=2, time=2, flags=w.EXT_V14, v14=(w.ExtPlayerV14(deck_remaining=18), w.ExtPlayerV14(deck_remaining=15)))
    d_ready = delayed_ext(e1, e0, side=0, ready=True)
    assert d_ready.v14[0].deck_remaining == 18 and d_ready.v14[1].deck_remaining == 19
    d_warm = delayed_ext(e1, None, side=0, ready=False)
    assert d_warm.v14[0].deck_remaining == 18 and d_warm.v14[1].deck_remaining == 0
