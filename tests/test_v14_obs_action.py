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
    cancellable_window_mask_batch,
    decode_v14_action,
    interrupt_v14_reasons,
    label_intents_v14,
    shift_labels_v14_for_K,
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
    v14_ok = np.zeros(F, dtype=bool)
    p_deck_remaining = np.zeros((F, 2), dtype=np.uint8)
    p_hand_card_used = np.zeros((F, 2), dtype=np.uint8)
    p_has_spotlight = np.zeros((F, 2), dtype=np.uint8)
    p_confusion_timer = np.zeros((F, 2), dtype=np.int16)
    p_magic_potion_timer = np.zeros((F, 2), dtype=np.float32)
    p_stopwatch_timer = np.zeros((F, 2), dtype=np.int16)
    p_skill_levels_raw = np.zeros((F, 2, 16), dtype=np.uint8)
    p_charged_attack = np.zeros((F, 2), dtype=np.uint8)
    p_red_hp = np.zeros((F, 2), dtype=np.int16)
    p_flight_speed = np.zeros((F, 2), dtype=np.float32)
    p_flight_angle = np.zeros((F, 2), dtype=np.float32)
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
                v14_ok[t] = True
                v14 = ex.v14[s]
                p_deck_remaining[t, s] = v14.deck_remaining
                p_hand_card_used[t, s] = v14.hand_card_used
                p_has_spotlight[t, s] = v14.has_spotlight
                p_confusion_timer[t, s] = v14.confusion_timer
                p_magic_potion_timer[t, s] = v14.magic_potion_timer
                p_stopwatch_timer[t, s] = v14.stopwatch_timer
                p_skill_levels_raw[t, s] = np.frombuffer(v14.skill_levels_raw, dtype=np.uint8)
                p_charged_attack[t, s] = v14.charged_attack
                p_red_hp[t, s] = v14.red_hp
                p_flight_speed[t, s] = v14.flight_speed
                p_flight_angle[t, s] = v14.flight_angle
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
        v14_ok=v14_ok, has_v14=bool(v14_ok.any()),
        p_deck_remaining=p_deck_remaining, p_hand_card_used=p_hand_card_used,
        p_has_spotlight=p_has_spotlight, p_confusion_timer=p_confusion_timer,
        p_magic_potion_timer=p_magic_potion_timer, p_stopwatch_timer=p_stopwatch_timer,
        p_skill_levels_raw=p_skill_levels_raw, p_charged_attack=p_charged_attack,
        p_red_hp=p_red_hp, p_flight_speed=p_flight_speed, p_flight_angle=p_flight_angle,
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

def test_should_interrupt_v14_five_edges_and_batch_parity():
    kn = knowledge()
    # Pick a char=0 wakeup action (197/198/199) that has BOTH non-final seq(s) AND a final non-looping seq >= 12f
    wu_char, wu_act = 0, 197
    final_seq = kn._wakeup_final_seq[(wu_char, wu_act)]
    assert final_seq > 0  # Reimu 197 has seq 0, 1(loop), 2(final)
    all_seq_rows = sorted(
        [((key >> 16) & 0xFFFF, key & 0xFFFF, r) for key, r in kn._row_of_key.items()
         if (key >> 32) == ((wu_char << 16) | wu_act)],
        key=lambda kv: (kv[0], kv[2][P_OFF]),
    )
    timeline = []
    for sq, ps, r in all_seq_rows:
        for sb in range(int(r[P_DUR])):
            timeline.append((sq, ps, sb))

    # 1. self_can_act_edge
    f0 = w.Fighter(character=0, action=300)
    f1 = w.Fighter(character=0, action=300)
    e0, e1 = w.ExtFighter(frame_flags=0x00, hitstop=0), w.ExtFighter(frame_flags=0x20, hitstop=0)
    assert interrupt_v14_reasons(f0, f1, e0, e1, 2, kn) == (True, False, False, False, False)
    assert should_interrupt_v14(f1, f1, e1, e1, 2, kn) is False

    # 2. self_hitstop_end
    fb = w.Fighter(character=0, action=155)
    assert interrupt_v14_reasons(fb, fb, w.ExtFighter(hitstop=4), w.ExtFighter(hitstop=3), 2, kn) == (False, True, False, False, False)
    assert interrupt_v14_reasons(fb, fb, w.ExtFighter(hitstop=3), w.ExtFighter(hitstop=2), 2, kn) == (False, False, False, False, False)
    fa = w.Fighter(character=0, action=305)
    assert interrupt_v14_reasons(fa, fa, w.ExtFighter(hitstop=1), w.ExtFighter(hitstop=0), 0, kn) == (False, True, False, False, False)
    fi = w.Fighter(character=0, action=0)
    assert should_interrupt_v14(fi, fi, w.ExtFighter(hitstop=4), w.ExtFighter(hitstop=3), 2, kn) is False

    # 3. self_wakeup_buffer_edge: fires strictly ONCE on final non-looping seq of 197/198/199 (0 fires on 97/98 or non-final seqs!)
    # Verify ZERO fires on KD action 97 across all its sequences
    kd97_rows = sorted(
        [((key >> 16) & 0xFFFF, key & 0xFFFF, r) for key, r in kn._row_of_key.items()
         if (key >> 32) == ((wu_char << 16) | 97)],
        key=lambda kv: (kv[0], kv[2][P_OFF]),
    )
    prev_f, prev_e = w.Fighter(character=wu_char, action=0), w.ExtFighter()
    for sq, ps, r in kd97_rows:
        for sb in range(int(r[P_DUR])):
            cur_f = w.Fighter(character=wu_char, action=97, sequence=sq, pose=ps, sub=sb)
            assert interrupt_v14_reasons(prev_f, cur_f, prev_e, prev_e, 2, kn).wakeup_buffer_edge is False
            prev_f = cur_f

    for K in (0, 2, 4):
        fires = []
        prev_f, prev_e = w.Fighter(character=wu_char, action=97), w.ExtFighter(frame_flags=0, hitstop=0)
        for idx, (sq, ps, sb) in enumerate(timeline):
            cur_f = w.Fighter(character=wu_char, action=wu_act, sequence=sq, pose=ps, sub=sb)
            cur_e = w.ExtFighter(frame_flags=0, hitstop=0)
            r = interrupt_v14_reasons(prev_f, cur_f, prev_e, cur_e, K, kn)
            if r.wakeup_buffer_edge:
                fires.append((sq, wakeup_remaining_frames_one(kn, wu_char, wu_act, sq, ps, sb)))
            prev_f, prev_e = cur_f, cur_e
        assert len(fires) == 1 and fires[0] == (final_seq, K + 2), f"K={K}: expected single final-seq fire, got {fires}"

    # 4. landing_act_10_enter
    f_air = w.Fighter(character=0, action=9)
    f_land = w.Fighter(character=0, action=10)
    assert interrupt_v14_reasons(f_air, f_land, None, None, 0, kn) == (False, False, False, True, False)
    assert interrupt_v14_reasons(f_land, f_land, None, None, 0, kn) == (False, False, False, False, False)

    # 5. hitstun_entry_50_96
    f_neu = w.Fighter(character=0, action=0)
    f_hit = w.Fighter(character=0, action=65)
    f_hit2 = w.Fighter(character=0, action=70)
    assert interrupt_v14_reasons(f_neu, f_hit, None, None, 0, kn) == (False, False, False, False, True)
    assert interrupt_v14_reasons(f_hit, f_hit2, None, None, 0, kn) == (False, False, False, False, False)

    # Batch == scalar parity across all 5 edges
    L = len(timeline) + 9
    actions = np.array([300, 300, 155, 155, 155, 9, 10, 65, 0] + [wu_act] * len(timeline), dtype=np.int64)
    seqs = np.array([0] * 9 + [sq for sq, _, _ in timeline], dtype=np.int64)
    poses = np.array([0] * 9 + [ps for _, ps, _ in timeline], dtype=np.int64)
    subs = np.array([0] * 9 + [sb for _, _, sb in timeline], dtype=np.int64)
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
    ep0 = w.ExtFighter(frame=5, frame_flags=0x00, card_count=3, card_gauge=200, skills=bytes([4, 2, 0, 1] + [0xFF] * 12))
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


# ---- 6. V14 Audit Fixes: P0-3, P0-6, P0-8, P0-9, P0-10, P1-7, P2-1, P2-2, P2-4 ---------------------------

def test_p0_3_crossup_extra_pend_macro_hold_and_guardrail_134():
    # 1. gru_extra_v14 zeroes extra[:15] on face flip while keeping extra[15:] intact; batch == scalar parity
    f_flip = w.Frame(seq=2, weather=21, players=(
        w.Fighter(character=0, face=-1, kx=-1, ky=0, buttons=0x09),
        w.Fighter(character=1, face=1),
    ))
    ex_no_flip = A14.gru_extra_v14(f_flip, 0, ext_ok=1.0, K=3, lag=6, prev_face=-1)
    ex_flipped = A14.gru_extra_v14(f_flip, 0, ext_ok=1.0, K=3, lag=6, prev_face=1)
    assert ex_no_flip[0, :9].sum() == 1.0 and ex_no_flip[0, 9] == 1.0 and ex_no_flip[0, 12] == 1.0
    assert np.all(ex_flipped[0, :15] == 0.0)
    assert ex_flipped[0, 15] == 1.0 and ex_flipped[0, A14.EXTRA_K0 + 3] == 1.0
    assert ex_flipped[0, A14.EXTRA_LAG] == pytest.approx(6.0 / 8.0) and ex_flipped[0, A14.EXTRA_LAG_HI] == 1.0
    batch_ex = A14.gru_extra_v14_batch([-1, -1], [0, 0], [0x09, 0x09], [-1, -1], [1.0, 1.0], [3, 3], [6, 6], [-1, 1])
    np.testing.assert_array_equal(batch_ex[0], ex_no_flip[0])
    np.testing.assert_array_equal(batch_ex[1], ex_flipped[0])

    # 2. Pre-flip pend slots zeroed on crossup, post-flip slots preserved
    frames = [
        w.Frame(seq=t + 1, weather=21, match_state=2, players=(
            w.Fighter(character=0, face=(1 if t < 3 else -1), x=400.0),
            w.Fighter(character=1, face=(-1 if t < 3 else 1), x=500.0),
        ))
        for t in range(5)
    ]
    exts = [w.Ext(seq=t + 1, time=10 + t, flags=w.EXT_OBJ_V2) for t in range(5)]
    blk = make_synthetic_v14_block(frames, exts)
    pend = np.zeros((2, 8, 3), dtype=np.int64)
    pend[:, 0] = (-1, 0, 0x01)
    pend[:, 1] = (-1, 0, 0x02)
    # At g_me=3 (flip frame): K=2 -> both j=0 (decided t=1, face=+1) and j=1 (decided t=2, face=+1) are pre-flip -> zeroed!
    # At g_me=4 (1f post-flip): K=2 -> j=0 (decided t=2, face=+1) zeroed, j=1 (decided t=3, face=-1) kept!
    xa = A14.assemble_v14(blk, [3, 4], [0, 0], g_opp=[3, 4], ready=[True, True], K=[2, 2], pend=pend)
    c0, c1 = A14.pend_slot_col(0), A14.pend_slot_col(1)
    assert xa["pend"][0, A14.pend_k_col(2)] == 1.0
    assert np.all(xa["pend"][0, c0:c0 + 15] == 0.0) and np.all(xa["pend"][0, c1:c1 + 15] == 0.0)
    assert np.all(xa["pend"][1, c0:c0 + 15] == 0.0) and xa["pend"][1, c1:c1 + 15].sum() > 0.0

    # 3. Macro.tick Direct hold aborts on face flip (_hold_face defense-in-depth)
    m = Macro(hold_durations=(1, 2, 3, 4), interruptible=True, v14_mode=True)
    assert m.tick((4, 0, INTENT_DIRECT, 3), face=1) == (-1, 0, 0) and len(m.q) == 3
    # Facing flips +1 -> -1 without calling maybe_interrupt -> Direct hold MUST abort and emit new action!
    assert m.tick((5, 0x01, INTENT_DIRECT, 0), face=-1) == (1, 0, 0x01) and len(m.q) == 0

    # 4. Guardrail #134: dir_onset_mask keeps face[t] (un-reacted crossup holding old world-back is NOT 3x onset!)
    act = [0, 0, 0, 0]
    kx = [-1, -1, -1, 1]  # t=1 face flips +1 -> -1; at t=1->2 human still holds kx=-1 (un-reacted!), at t=2->3 reacts kx=+1
    ky = [0, 0, 0, 0]
    btns = [0, 0, 0, 0]
    face = [1, -1, -1, -1]
    lbl = build_labels_v14_arrays(act, [0]*4, [0]*4, [0]*4, kx, ky, btns, face, char=0)
    assert bool(lbl["dir_onset_mask"][1]) is False  # un-reacted mistake at t=1 (kx[1]==kx[2]==-1 under face[1]==-1)
    assert bool(lbl["dir_onset_mask"][2]) is True   # real reaction at t=2 (kx[2]=-1 -> kx[3]=+1 under face[2]==-1)


def test_p0_6_rotated_hurt_boxes_normalized_no_negative_height_or_vert_inversion():
    from soku_ai.features_v13 import geometry as GEO
    # Inverted screen hurt box (top=-10 > bottom=-120 AND left=450 > right=370)
    ep_rot = w.ExtFighter(
        n_hurt=1, hurt=((450, -10, 370, -120), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
        n_attack=1, attack=((380, -100, 440, -20), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
    )
    f = w.Frame(seq=1, weather=21, match_state=2, players=(
        w.Fighter(character=0, face=1, x=410.0, y=50.0, action=214),
        w.Fighter(character=1, face=-1, x=420.0, y=50.0, action=301),
    ))
    e = w.Ext(seq=1, time=1, flags=w.EXT_OBJ_V2, players=(ep_rot, ep_rot))
    blk = make_synthetic_v14_block([f], [e])
    xa = A14.assemble_v14(blk, [0], [0], g_opp=[0], ready=[True])
    fcol = {n: i for i, n in enumerate(A14.FIGHTER_COLS_V14)}
    rcol = {n: i for i, n in enumerate(A14.REL_COLS_V14)}
    assert xa["self"][0, fcol["hurt_w"]] == pytest.approx(80.0 / 128.0)
    assert xa["self"][0, fcol["hurt_h"]] == pytest.approx(110.0 / 128.0)
    assert xa["rel"][0, rcol["v_hurt_top_d"]] > xa["rel"][0, rcol["v_hurt_bot_d"]]
    # Fighter box overlap: boxes clearly overlap -> signed distance MUST be < 0 in both batch and scalar!
    fb_one = GEO.fighter_box_features_one(ep_rot, ep_rot)
    fb_bat = GEO.fighter_box_features(GEO.fighter_box_arrays([ep_rot]), GEO.fighter_box_arrays([ep_rot]))[0]
    assert fb_one[2] < 0.0 and fb_one[5] < 0.0
    np.testing.assert_allclose(fb_bat, fb_one, atol=1e-9)


def test_p0_8_usable_now_and_cancellable_window_shot_jump_and_suwako_207():
    # Suwako (char=19) air-only spell 207: grounded usable_now==0, airborne usable_now==1;
    # Shot attack 410 (hitstop=0, ff=0x41) and jump startup 8 (ff=0x1004) both legal!
    ep_shot = w.ExtFighter(frame_flags=0x41, hitstop=0, card_count=5, card_gauge=0)
    ep_jmp = w.ExtFighter(frame_flags=0x1004, hitstop=0, card_count=5, card_gauge=0)
    ep_idle = w.ExtFighter(frame_flags=0x20, hitstop=0, card_count=5, card_gauge=0)
    # Suwako cards: 207 (air-only spell), 200 (ground spell), 100 (skill)
    frames = [
        w.Frame(seq=1, weather=21, match_state=2, players=(
            w.Fighter(character=19, face=1, y=0.0, action=0, cards=(207, 200, 100, 100, 100)),
            w.Fighter(character=0, face=-1),
        )),
        w.Frame(seq=2, weather=21, match_state=2, players=(
            w.Fighter(character=19, face=1, y=80.0, action=0, cards=(207, 200, 100, 100, 100)),
            w.Fighter(character=0, face=-1),
        )),
        w.Frame(seq=3, weather=21, match_state=2, players=(
            w.Fighter(character=19, face=1, y=0.0, action=410, cards=(207, 200, 100, 100, 100)),
            w.Fighter(character=0, face=-1),
        )),
        w.Frame(seq=4, weather=21, match_state=2, players=(
            w.Fighter(character=19, face=1, y=0.0, action=8, cards=(207, 200, 100, 100, 100)),
            w.Fighter(character=0, face=-1),
        )),
    ]
    exts = [
        w.Ext(seq=1, time=1, flags=w.EXT_OBJ_V2, players=(ep_idle, ep_idle)),
        w.Ext(seq=2, time=2, flags=w.EXT_OBJ_V2, players=(ep_idle, ep_idle)),
        w.Ext(seq=3, time=3, flags=w.EXT_OBJ_V2, players=(ep_shot, ep_idle)),
        w.Ext(seq=4, time=4, flags=w.EXT_OBJ_V2, players=(ep_jmp, ep_idle)),
    ]
    blk = make_synthetic_v14_block(frames, exts)
    xa = A14.assemble_v14(blk, [0, 1, 2, 3], [0, 0, 0, 0], g_opp=[0, 1, 2, 3], ready=[True] * 4)
    ucol = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("usable_now")
    assert xa["card_slots"][0, 0, ucol] == 0.0  # Suwako 207 grounded -> NOT usable!
    assert xa["card_slots"][1, 0, ucol] == 1.0  # Suwako 207 airborne -> usable!
    assert xa["card_slots"][2, 1, ucol] == 1.0 and xa["card_slots"][2, 2, ucol] == 1.0  # 410 shot cancel legal!
    assert xa["card_slots"][2, 0, ucol] == 0.0  # Suwako 207 still air-only on grounded 410!
    assert xa["card_slots"][3, 0, ucol] == 1.0  # Jump-startup act=8 allows air-legal Suwako 207!
    cm = cancellable_window_mask_batch([0, 70, 410, 8], [0x20, 0x00, 0x41, 0x1004], [0, 0, 0, 0], [True] * 4)
    assert cm.tolist() == [True, False, True, True]


def test_p0_9_shift_labels_v14_for_K_alignment_and_double_shift_guard():
    L = 12
    act = np.zeros(L + 1, dtype=np.int64)
    seq = np.zeros(L + 1, dtype=np.int64)
    pose = np.zeros(L + 1, dtype=np.int64)
    sub = np.zeros(L + 1, dtype=np.int64)
    kx = np.zeros(L + 1, dtype=np.int64)
    ky = np.zeros(L + 1, dtype=np.int64)
    btns = np.zeros(L + 1, dtype=np.int64)
    face = np.array([1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int64)
    kx[7] = 1; btns[7] = BIT_D | BIT_SP  # execution frame u=6 (face[6]=-1, decision at t=3 had face[3]=+1!)
    act[6] = 10  # landing interrupt at execution frame u=6

    lab0 = build_labels_v14_arrays(act, seq, pose, sub, kx, ky, btns, face, char=0, K=0)
    lab3_a = shift_labels_v14_for_K(lab0, face, 3)
    lab3_b = build_labels_v14_arrays(act, seq, pose, sub, kx, ky, btns, face, char=0, K=3)
    for k in ("intent", "dir", "chord", "use_d", "skill_bc", "hold", "sup", "h_sup", "intr", "intr_v14_self"):
        np.testing.assert_array_equal(lab3_a[k], lab3_b[k], err_msg=f"K=3 mismatch on {k}")
    # Decision t=3 targets execution u=6: intent=UseCard, intr shifted identically, dir projected with face[3]=+1!
    assert lab3_a["intent"][3] == INTENT_USE_CARD and lab3_a["intr"][3] == lab0["intr"][6]
    wd, _, _, _ = decode_v14_action(lab3_a["intent"][3], lab3_a["dir"][3], 0, lab3_a["use_d"][3], 0, 0, int(face[3]))
    assert DIR[wd] == (1, 0)  # matches kx[7]=+1 world key!
    # Tail t >= L - 3 masked out
    assert not lab3_a["sup"][L - 3 :].any() and not lab3_a["h_sup"][L - 3 :].any()
    # Guard against accidental double-shifting
    with pytest.raises(ValueError, match="already shifted"):
        shift_labels_v14_for_K(lab3_a, face, 2)


def test_p0_10_p1_7_p2_1_p2_2_p2_4_features_and_causal_opp_hud():
    from soku_ai import rewards as REW

    # Rewards P0-10 grab vs knockdown
    assert REW.is_grabbed(100) and REW.is_grabbed(102) and REW.is_grabbed(107)
    assert REW.is_hitstun_chaseable(102) and REW.is_hitstun_chaseable(107)
    assert not REW.is_knockdown(102) and not REW.is_knockdown(100) and REW.is_knockdown(97)

    # Sprinkle skill_levels_raw (+0x6A4) -> Lv4 cap; card_gauge=530 clipped to 1.0; new ExtPlayerV14 fields;
    # P1-7 causal opp HUD; P2-1 smooth stationary wall geo_eta; P2-2 guard_requirement_v14!
    v14_p0 = w.ExtPlayerV14(
        deck_remaining=12, hand_card_used=3,
        skill_levels_raw=bytes([4, 4, 1, 0] + [0] * 12),  # slot 1 boosted base 2 -> eff 4 (Sprinkle!)
        charged_attack=1, red_hp=6500, flight_speed=12.0, flight_angle=-90.0,
    )
    ep0 = w.ExtFighter(frame_flags=0x20, card_count=4, card_gauge=530, skills=bytes([2, 2, 0, 1] + [0xFF] * 12))
    ep1 = w.ExtFighter(frame_flags=0x20, card_count=3, card_gauge=520, skills=bytes([1, 1, 1, 1] + [0xFF] * 12))
    wall_obj = w.ExtObject(
        id=7001, x=520.0, y=40.0, vx=0.0, vy=0.0, frame=5, image=100,
        frame_flags=0, attack_flags=0x10,  # bit4 = unblockable!
        action=849, hp=0, hitstop=0, direction=-1, n_attack=1, n_hurt=0,
        active=1, attack=((500, -100, 540, -20),), collision_type=0, collision_limit=1,
    )
    crush_obj = w.ExtObject(
        id=7002, x=200.0, y=40.0, vx=0.0, vy=0.0, frame=5, image=101,
        frame_flags=0, attack_flags=0x80000,  # bit19 = guardCrush!
        action=850, hp=0, hitstop=0, direction=1, n_attack=1, n_hurt=0,
        active=1, attack=((180, -100, 220, -20),), collision_type=0, collision_limit=1,
    )
    f0 = w.Frame(seq=1, weather=21, match_state=2, players=(
        w.Fighter(character=5, face=1, x=400.0, y=0.0, action=107, untech=0, cards=(100, 101, 200, 12, 65535)),
        w.Fighter(character=3, face=-1, x=700.0, y=0.0, action=88, hp=9000, spirit=800, hits=1),
    ))
    f1 = w.Frame(seq=2, weather=21, match_state=2, players=(
        w.Fighter(character=5, face=1, x=400.0, y=0.0, action=97, untech=16384, cards=(100, 101, 200, 12, 65535)),
        # Opponent HUD changed drastically on frame 1 (g_me=1), MUST NOT leak when g_opp=0!
        w.Fighter(character=3, face=-1, x=700.0, y=0.0, action=0, hp=2000, spirit=50, hits=12),
    ))
    e0 = w.Ext(seq=1, time=1, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep0, ep1),
               objects=((), (wall_obj, crush_obj)), v14=(v14_p0, w.ExtPlayerV14()))
    e1 = w.Ext(seq=2, time=2, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep0, ep1),
               objects=((), (wall_obj, crush_obj)), v14=(v14_p0, w.ExtPlayerV14()))
    blk = make_synthetic_v14_block([f0, f1], [e0, e1])
    xa = A14.assemble_v14(blk, [0, 1], [0, 0], g_opp=[0, 0], ready=[True, True])
    fcol = {n: i for i, n in enumerate(A14.FIGHTER_COLS_V14)}
    rcol = {n: i for i, n in enumerate(A14.REL_COLS_V14)}

    # Frame 0: me act=107 -> is_grabbed=1, is_hard_kd=0; opp act=88 -> is_hard_kd=1
    assert xa["self"][0, fcol["is_grabbed"]] == 1.0 and xa["self"][0, fcol["is_hard_kd"]] == 0.0
    assert xa["opp"][0, fcol["is_hard_kd"]] == 1.0
    # Frame 1: me act=97 & untech=16384 -> is_soft_kd=1 AND is_hard_kd=1
    assert xa["self"][1, fcol["is_soft_kd"]] == 1.0 and xa["self"][1, fcol["is_hard_kd"]] == 1.0
    # New ExtPlayerV14 P2-4 fields
    assert xa["self"][0, fcol["charged_attack"]] == 1.0
    assert xa["self"][0, fcol["red_hp"]] == pytest.approx(0.65)
    assert xa["self"][0, fcol["flight_speed"]] == pytest.approx(12.0 / 20.0)
    assert xa["self"][0, fcol["flight_angle"]] == pytest.approx(-90.0 / 180.0)
    # Sprinkle skill_levels_raw -> fighter skill_lv0/1 == 1.0 & cur_slot_lv == 1.0, while M8 upgrade/cap uses base +0x6C4 (lv=2 < 4)!
    at_lv4 = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("at_lv4_cap")
    up_col = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("is_same_var_upgrade")
    csl_col = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("cur_slot_lv")
    assert xa["self"][0, fcol["skill_lv0"]] == 1.0 and xa["self"][0, fcol["skill_lv1"]] == 1.0
    assert xa["card_slots"][0, 0, csl_col] == 1.0 and xa["card_slots"][0, 1, csl_col] == 1.0
    assert xa["card_slots"][0, 0, at_lv4] == 0.0 and xa["card_slots"][0, 1, at_lv4] == 0.0
    assert xa["card_slots"][0, 0, up_col] == 1.0 and xa["card_slots"][0, 1, up_col] == 1.0
    # card_gauge=530 clipped -> my_gauge == 1.0, my_gauge_rem == 0.0 (never negative!)
    assert xa["card_global"][0, 0] == 1.0 and xa["card_global"][0, 2] == 0.0
    assert xa["card_global"][0, 4] == 1.0 and xa["card_global"][0, 6] == 0.0
    # P1-7 causal opp HUD: at g_me=1, g_opp=0, opp hp/spirit/hits MUST come from f0 (9000, 800, 1), NOT f1 (2000, 50, 12)!
    assert xa["opp"][1, fcol["hp"]] == pytest.approx(0.9)
    assert xa["opp"][1, fcol["spirit"]] == pytest.approx(0.8)
    assert xa["rel"][1, rcol["opp_spirit_lt200"]] == 0.0
    assert xa["rel"][1, rcol["opp_combo_hits"]] == pytest.approx(1.0 / 30.0)
    # P2-1 smooth stationary wall geo_eta: wall_obj at edge=100px (<240, closing=0) -> eta=100/12 -> scaled > 0.8!
    eta_col = A14.OBJ_COLS_V14.index("geo_eta")
    melee_col = A14.OBJ_COLS_V14.index("obj_is_melee_ever")
    assert xa["obj_e"][0, 0, eta_col] == pytest.approx(1.0 - (100.0 / 12.0) / 60.0, abs=1e-4)
    assert xa["obj_e"][0, 0, melee_col] == 1.0  # Alice 3|849 obj_is_melee_ever == 1.0!
    # Wave A4.3 overhead/low radar split: near solid cell has unblockable wall_obj (hi_unblk=2.0, lo_crush=0.0);
    # behind solid cell has crush_obj (hi_unblk=0.0, lo_crush=1.5)!
    assert xa["rel"][0, rcol["near_solid_hi_unblk"]] == pytest.approx(2.0)
    assert xa["rel"][0, rcol["near_solid_lo_crush"]] == pytest.approx(0.0)
    assert xa["rel"][0, rcol["behind_solid_hi_unblk"]] == pytest.approx(0.0)
    assert xa["rel"][0, rcol["behind_solid_lo_crush"]] == pytest.approx(1.5)


def test_addendum_b_usable_now_guard_only_system_cards_and_guard_recovery():
    """Addendum B + #148 + Wave 2 M1/M2/M7/M9:
      - CARD_STATIC_DIM==62, CARD_SLOT_DIM==76, OBJ_DIM==69, REL_DIM_V14==78.
      - Guard-only `13` (Feather Robe) legal ONLY on right ground block 150..157 (strictly 0 on 158, 159..166, in_wu, etc.);
        `12` (Yoi-goshi) legal ONLY on 150..157 + grounded 158 (strictly 0 on airborne 158, 159..166, in_wu, etc.).
      - Final actionable guard-recovery (150..166 & ff&0x20) allows normal cards (`0`, skills, spells), keeping 12/13 guard-only.
      - ALL 3 card kinds obey CARD_HAS_GROUND_ACT_V14 & CARD_HAS_AIR_ACT_V14 (Youmu skill 100 ground-only, 111 air-legal!).
      - Projectile-skill cancel window covers 400..599 (even at hitstop==0).
      - Suwako 207 (air-only invul spell) strictly 0 on ground wakeup 197.
      - Exact parity across assemble_v14, LiveV14.features, and card-aware cancellable_window_mask_batch."""
    from soku_ai.live_v14 import LiveV14

    assert A14.CARD_STATIC_DIM == 62 and A14.CARD_SLOT_DIM == 76
    assert A14.OBJ_DIM == 70 and A14.REL_DIM_V14 == 86
    assert A14.GROUP_DIMS["card_slots"] == 76 and A14.GROUP_DIMS["obj"] == 70 and A14.GROUP_DIMS["rel"] == 86
    assert A14.CRITIC_GROUP_DIMS["card_slots"] == 76 and A14.CRITIC_GROUP_DIMS["obj"] == 70 and A14.CRITIC_GROUP_DIMS["rel"] == 86

    # Youmu (char=5): 12=Yoi-goshi, 13=Feather Robe, 0=Spirit Strike, 100=ground-only skill, 111=sole air-legal skill!
    hand = (12, 13, 0, 100, 111)
    # 13 contexts: (act, ff, hs, y, expected_usable_5)
    ctxs = [
        (155, 0x00,   0,  0.0, [1.0, 1.0, 0.0, 0.0, 0.0]),  # 0: right ground blockstun -> 12, 13
        (158, 0x00,   0,  0.0, [1.0, 0.0, 0.0, 0.0, 0.0]),  # 1: grounded 158 -> ONLY 12 (13 strictly 0!)
        (158, 0x00,   0, 60.0, [0.0, 0.0, 0.0, 0.0, 0.0]),  # 2: airborne 158 -> BOTH 12 & 13 strictly 0!
        (160, 0x00,   0,  0.0, [0.0, 0.0, 0.0, 0.0, 0.0]),  # 3: wrong-block 160 -> BOTH 12 & 13 strictly 0!
        (150, 0x20,   0,  0.0, [1.0, 1.0, 1.0, 1.0, 1.0]),  # 4: final right-block recovery (#148) -> guard | normal
        (160, 0x20,   0,  0.0, [0.0, 0.0, 1.0, 1.0, 1.0]),  # 5: final wrong-block recovery -> normal only (12/13=0)
        (197, 0x00,   0,  0.0, [0.0, 0.0, 1.0, 0.0, 0.0]),  # 6: ground wakeup -> 12/13 strictly 0 (even 13 invul!), 0=1
        (0,   0x20,   0,  0.0, [0.0, 0.0, 1.0, 1.0, 1.0]),  # 7: grounded neutral -> 12/13=0, sys/skills=1
        (0,   0x20,   0, 80.0, [0.0, 0.0, 0.0, 0.0, 1.0]),  # 8: airborne neutral -> sys=0, ground-only skill 100=0, 111=1!
        (301, 0x00,   5,  0.0, [0.0, 0.0, 1.0, 1.0, 1.0]),  # 9: grounded hitstop cancel -> 12/13=0, sys/skills=1
        (410, 0x41,   0,  0.0, [0.0, 0.0, 1.0, 1.0, 1.0]),  # 10: grounded shot cancel -> 12/13=0, sys/skills=1
        (520, 0x41,   0,  0.0, [0.0, 0.0, 1.0, 1.0, 1.0]),  # 11: projectile-skill 500..599 cancel (hs=0)!
        (8,   0x1004, 0,  0.0, [0.0, 0.0, 0.0, 0.0, 1.0]),  # 12: jump startup -> air_ok only -> ONLY 111=1!
    ]
    frames, exts = [], []
    for i, (act, ff, hs, y, _) in enumerate(ctxs):
        frames.append(w.Frame(seq=i + 1, weather=21, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=y, action=act, cards=hand),
            w.Fighter(character=19, face=-1, x=700.0, y=0.0, action=197, cards=(207, 13, 0, 100, 100)),
        )))
        exts.append(w.Ext(
            seq=i + 1, time=i + 1, flags=w.EXT_OBJ_V2 | w.EXT_V14,
            players=(
                w.ExtFighter(frame_flags=ff, hitstop=hs, card_count=5, card_gauge=0),
                w.ExtFighter(frame_flags=0x00, hitstop=0, card_count=5, card_gauge=0),
            ),
            v14=(w.ExtPlayerV14(), w.ExtPlayerV14()),
        ))

    blk = make_synthetic_v14_block(frames, exts)
    idx = list(range(len(ctxs)))
    xa = A14.assemble_v14(blk, idx, [0] * len(ctxs), g_opp=idx, ready=[True] * len(ctxs))
    ucol = A14.CARD_STATIC_DIM + A14.CARD_DYN_COLS.index("usable_now")

    lv = LiveV14()
    lv.new_segment()
    for i, (act, ff, hs, y, exp) in enumerate(ctxs):
        lv.push(frames[i], exts[i])
        xl = lv.features(0, lag=0, K=0, pending=())
        got_b = xa["card_slots"][i, :5, ucol].tolist()
        got_l = xl["card_slots"][0, :5, ucol].tolist()
        assert got_b == exp, f"ctx {i} (act={act},ff={hex(ff)},y={y}): batch {got_b} != {exp}"
        assert got_l == exp, f"ctx {i} (act={act},ff={hex(ff)},y={y}): live {got_l} != {exp}"
        np.testing.assert_allclose(xl["card_slots"][0], xa["card_slots"][i], atol=0.0)
        # Card-aware cancellable_window_mask_batch parity for every card in hand!
        cm = cancellable_window_mask_batch(
            [act] * 5, [ff] * 5, [hs] * 5, [True] * 5, char=[5] * 5, card_id=list(hand), y=[y] * 5,
        )
        assert cm.astype(float).tolist() == exp, f"ctx {i} card-aware cancel mask mismatch"

    # Suwako (char=19) air-only invul spell 207 & guard-only 13 strictly 0 on ground wakeup 197, while 0 (Spirit Strike) is 1!
    assert xa["card_slots"][0, 5, ucol] == 0.0  # opp slot0 = Suwako 207 on ground wakeup 197 -> 0.0!
    assert xa["card_slots"][0, 6, ucol] == 0.0  # opp slot1 = Feather Robe 13 on ground wakeup 197 -> 0.0!
    assert xa["card_slots"][0, 7, ucol] == 1.0  # opp slot2 = Spirit Strike Orb 0 on ground wakeup 197 -> 1.0!


def test_addendum_b_opp_rel_obj_geometry_own_setup_pb_summary_and_zero_ctde_leakage():
    """Addendum B:
      - 4-dim causal opp-relative object geometry (OBJ_DIM=69): exact values, zero on ~opp_known & active==0,
        strictly uses delayed g_opp in Actor vs lag=0 in Critic (zero future/CTDE leakage).
      - PB own-setup admission (PPE.own_setup_mask/one) puts Alice (3|805,817,858), Komachi (12|827,855,821,861),
        Suwako (19|805,811) into PB tier 0 ahead of >32 decorative own particles, sorted by dist_to_opp when opp_known.
      - 5-dim causal Own-Setup Summary in `rel` (REL_DIM_V14=78): own_setup_count works even when ~opp_known;
        opp-relative counts & nearest dx/dy/near strictly gated on opp_known & delayed g_opp in Actor.
      - Exact 0.00e+00 parity between assemble_v14 and LiveV14.features (and Critic!)."""
    import math
    from soku_ai.features_v13 import geometry as GEO
    from soku_ai.live_v14 import LiveV14

    rcol = {n: i for i, n in enumerate(A14.REL_COLS_V14)}
    ocol = {n: i for i, n in enumerate(A14.OBJ_COLS_V14)}
    assert ocol["opp_dx_ego"] == 65 and ocol["opp_dy"] == 66 and ocol["opp_dist"] == 67 and ocol["opp_near"] == 68 and ocol["oriented_edge"] == 69
    assert rcol["own_setup_count"] == 81 and rcol["nearest_own_setup_opp_near"] == 85

    # 35 decorative own particles (action=899, na=0, nh=0, hp=0, ff=0, af=0) placed right on top of self (small edge!)
    decor = [
        w.ExtObject(
            id=100 + j, x=300.0 + j * 1.0, y=10.0, vx=0.0, vy=0.0, frame=3, image=10,
            frame_flags=0, attack_flags=0, action=899, hp=0, hitstop=0, direction=1,
            n_attack=0, n_hurt=0, active=1, collision_type=0, collision_limit=0,
        )
        for j in range(35)
    ]
    # 3 Alice own carriers at different distances to delayed opp (x=900, y=0) vs lag=0 opp (x=420, y=0):
    #   far_doll  at x=350 (closest to self x=300, closest to lag=0 opp x=420, FAR from delayed opp x=900!)
    #   mid_blast at x=700 (200px from delayed opp -> within 250px!)
    #   near_mark at x=860, y=80 (closest to delayed opp x=900, y_body=50 -> odist=50px!)
    #   dead_doll active=0 at x=900 (MUST NOT count in own_setup_count, opp_geo MUST be 0!)
    alice_objs = tuple(decor) + (
        w.ExtObject(id=501, x=350.0, y=50.0, vx=0.0, vy=0.0, frame=5, image=308, frame_flags=0,
                    attack_flags=0x42000E, action=805, hp=0, hitstop=0, direction=1,
                    n_attack=0, n_hurt=0, active=1, collision_type=0, collision_limit=0),
        w.ExtObject(id=502, x=700.0, y=50.0, vx=0.0, vy=0.0, frame=5, image=337, frame_flags=0,
                    attack_flags=0, action=817, hp=0, hitstop=0, direction=1,
                    n_attack=0, n_hurt=0, active=1, collision_type=0, collision_limit=1),
        w.ExtObject(id=503, x=860.0, y=80.0, vx=0.0, vy=0.0, frame=5, image=314, frame_flags=0,
                    attack_flags=0, action=858, hp=0, hitstop=0, direction=1,
                    n_attack=0, n_hurt=0, active=1, collision_type=0, collision_limit=0),
        w.ExtObject(id=504, x=900.0, y=50.0, vx=0.0, vy=0.0, frame=5, image=314, frame_flags=0,
                    attack_flags=0, action=858, hp=0, hitstop=0, direction=1,
                    n_attack=0, n_hurt=0, active=0, collision_type=0, collision_limit=0),
    )
    ep = w.ExtFighter(frame=5, frame_flags=0x20, card_count=3)
    # Frame 0: opp at x=900, y=0; Frame 1: opp teleports to x=420, y=0 (tests delayed g_opp=0 vs lag=0 Critic!)
    f0 = w.Frame(seq=1, weather=21, match_state=2, players=(
        w.Fighter(character=3, face=1, x=300.0, y=0.0, action=0),
        w.Fighter(character=0, face=-1, x=900.0, y=0.0, action=0),
    ))
    f1 = w.Frame(seq=2, weather=21, match_state=2, players=(
        w.Fighter(character=3, face=1, x=300.0, y=0.0, action=0),
        w.Fighter(character=0, face=-1, x=420.0, y=0.0, action=0),
    ))
    e0 = w.Ext(seq=1, time=1, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep, ep),
               objects=(alice_objs, ()), v14=(w.ExtPlayerV14(), w.ExtPlayerV14()))
    e1 = w.Ext(seq=2, time=2, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep, ep),
               objects=(alice_objs, ()), v14=(w.ExtPlayerV14(), w.ExtPlayerV14()))
    blk = make_synthetic_v14_block([f0, f1], [e0, e1])

    # Case 1: Actor at g_me=1, g_opp=0, ready=True -> MUST use delayed opp (x=900, y=0), NOT lag=0 (x=420)!
    xa = A14.assemble_v14(blk, [1], [0], g_opp=[0], ready=[True])
    # Case 2: Actor at g_me=1, ready=False (~opp_known) -> own_setup_count == 3/8, opp-rel fields strictly 0.0!
    xa_unk = A14.assemble_v14(blk, [1], [0], g_opp=[0], ready=[False])
    # Case 3: Critic at g_me=1 (lag=0) -> sees lag=0 opp (x=420, y=0), so far_doll (x=350) is now nearest!
    xc = A14.assemble_critic_v14(blk, [1], [0])

    # LiveV14 parity for all 3 cases
    lv = LiveV14()
    lv.new_segment()
    lv.push(f0, e0)
    lv.push(f1, e1)
    la = lv.features(0, lag=1, K=0, pending=())
    la_unk = lv.features(0, lag=5, K=0, pending=())  # len(seg)=2 <= 5 -> ready=False!
    lc = lv.critic_features(0)
    for k in xa:
        if k == "slow_evt":
            continue
        np.testing.assert_allclose(la[k], xa[k], atol=0.0, err_msg=f"Actor parity mismatch on {k}")
        np.testing.assert_allclose(la_unk[k], xa_unk[k], atol=0.0, err_msg=f"~opp_known parity mismatch on {k}")
    for k in xc:
        np.testing.assert_allclose(lc[k], xc[k], atol=0.0, err_msg=f"Critic parity mismatch on {k}")

    # Verify Actor delayed g_opp=0 (x=900, y=0, body_y=50):
    #   PB slot 0 MUST be near_mark (860, 80 -> odist=50), slot 1 = mid_blast (700, 50 -> odist=200), slot 2 = far_doll (350, 50 -> odist=550)!
    od0 = math.hypot(860.0 - 900.0, 80.0 - (0.0 + GEO.BODY_DY))
    od1 = math.hypot(700.0 - 900.0, 50.0 - (0.0 + GEO.BODY_DY))
    od2 = math.hypot(350.0 - 900.0, 50.0 - (0.0 + GEO.BODY_DY))
    assert xa["obj_b"][0, 0, ocol["opp_dist"]] == pytest.approx(od0 / A14.X_MAX, abs=1e-5)
    assert xa["obj_b"][0, 1, ocol["opp_dist"]] == pytest.approx(od1 / A14.X_MAX, abs=1e-5)
    assert xa["obj_b"][0, 2, ocol["opp_dist"]] == pytest.approx(od2 / A14.X_MAX, abs=1e-5)
    assert xa["obj_b"][0, 0, ocol["opp_dx_ego"]] == pytest.approx((860.0 - 900.0) / A14.X_MAX, abs=1e-5)
    assert xa["obj_b"][0, 0, ocol["opp_dy"]] == pytest.approx((80.0 - GEO.BODY_DY) / 1000.0, abs=1e-5)
    assert xa["obj_b"][0, 0, ocol["opp_near"]] == pytest.approx(1.0 - od0 / 250.0, abs=1e-5)
    # 5-dim own-setup summary in Actor `rel`: count=3/8, near_count=2/4 (od0=50 & od1=200 < 250), nearest=near_mark!
    assert xa["rel"][0, rcol["own_setup_count"]] == pytest.approx(3.0 / 8.0)
    assert xa["rel"][0, rcol["own_setup_near_opp_count"]] == pytest.approx(2.0 / 4.0)
    assert xa["rel"][0, rcol["nearest_own_setup_opp_dx"]] == pytest.approx((860.0 - 900.0) / A14.X_MAX, abs=1e-5)
    assert xa["rel"][0, rcol["nearest_own_setup_opp_dy"]] == pytest.approx((80.0 - GEO.BODY_DY) / 1000.0, abs=1e-5)
    assert xa["rel"][0, rcol["nearest_own_setup_opp_near"]] == pytest.approx(1.0 - od0 / 250.0, abs=1e-5)

    # Verify ~opp_known: own_setup_count == 3/8 STILL available, ALL opp-relative obj cols & summary cols strictly 0.0!
    assert xa_unk["rel"][0, rcol["own_setup_count"]] == pytest.approx(3.0 / 8.0)
    assert xa_unk["rel"][0, rcol["own_setup_near_opp_count"]] == 0.0
    assert xa_unk["rel"][0, rcol["nearest_own_setup_opp_dx"]] == 0.0
    assert xa_unk["rel"][0, rcol["nearest_own_setup_opp_dy"]] == 0.0
    assert xa_unk["rel"][0, rcol["nearest_own_setup_opp_near"]] == 0.0
    assert np.all(xa_unk["obj_b"][0, :, 65:69] == 0.0)

    # Verify Critic lag=0 sees x=420 -> far_doll (x=350, y=50) is now slot 0 & nearest!
    od_c = math.hypot(350.0 - 420.0, 50.0 - (0.0 + GEO.BODY_DY))
    assert xc["rel"][0, rcol["own_setup_near_opp_count"]] == pytest.approx(1.0 / 4.0)
    assert xc["rel"][0, rcol["nearest_own_setup_opp_dx"]] == pytest.approx((350.0 - 420.0) / A14.X_MAX, abs=1e-5)
    assert xc["obj_b"][0, 0, ocol["opp_dist"]] == pytest.approx(od_c / A14.X_MAX, abs=1e-5)

    # Verify Komachi (12|827,855,821,861) & Suwako (19|805,811) own carriers also enter PB tier 0 + count!
    for ch, objs_c, exp_cnt in (
        (12, (
            w.ExtObject(id=601, x=750.0, y=50.0, frame=5, image=223, frame_flags=1, attack_flags=0, action=827, active=1, collision_type=0, collision_limit=0),
            w.ExtObject(id=602, x=800.0, y=50.0, frame=5, image=223, frame_flags=1, attack_flags=0, action=855, active=1, collision_type=0, collision_limit=0),
            w.ExtObject(id=603, x=820.0, y=50.0, frame=5, image=311, frame_flags=1, attack_flags=0, action=821, active=1, collision_type=0, collision_limit=0),
            w.ExtObject(id=604, x=840.0, y=50.0, frame=5, image=311, frame_flags=1, attack_flags=0, action=861, active=1, collision_type=0, collision_limit=0),
        ), 4),
        (19, (
            w.ExtObject(id=701, x=780.0, y=50.0, frame=5, image=642, frame_flags=0, attack_flags=0x41000F, action=805, active=1, collision_type=0, collision_limit=0),
            w.ExtObject(id=702, x=860.0, y=50.0, frame=5, image=154, frame_flags=1, attack_flags=0, action=811, active=1, collision_type=0, collision_limit=0),
        ), 2),
    ):
        fc = w.Frame(seq=1, weather=21, match_state=2, players=(
            w.Fighter(character=ch, face=1, x=300.0, y=0.0, action=0),
            w.Fighter(character=0, face=-1, x=900.0, y=0.0, action=0),
        ))
        ec = w.Ext(seq=1, time=1, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep, ep),
                   objects=(tuple(decor) + objs_c, ()), v14=(w.ExtPlayerV14(), w.ExtPlayerV14()))
        bc = make_synthetic_v14_block([fc], [ec])
        xb = A14.assemble_v14(bc, [0], [0], g_opp=[0], ready=[True])
        lvc = LiveV14(); lvc.new_segment(); lvc.push(fc, ec)
        xlc = lvc.features(0, lag=0, K=0, pending=())
        assert xb["rel"][0, rcol["own_setup_count"]] == pytest.approx(exp_cnt / 8.0)
        assert xb["rel"][0, rcol["own_setup_near_opp_count"]] == pytest.approx(exp_cnt / 4.0)
        # All exp_cnt setups MUST survive in PB slots 0..exp_cnt-1 despite 35 decorative objects!
        assert np.all(xb["obj_b"][0, :exp_cnt, ocol["opp_near"]] > 0.0)
        for k in xb:
            np.testing.assert_allclose(xlc[k], xb[k], atol=0.0, err_msg=f"char={ch} live parity mismatch on {k}")


def test_wave2_cosmetics_grabbed114_movement_dd_mv_sprinkle_and_sys_traps():
    """Wave 2 (#159 + #161 Option B) comprehensive verification with 0.00e+00 batch==live parity:
      - #1: Permanent cosmetics (15|996, 18|990, 19|990, 0|998) gated out of is_own_setup & rel[73..77].
      - #8: System traps 1016 (Frozen Frog -> 890) & 1020 (Catfish -> 891) match batch==live obj_act_row.
      - #9: Grabbed 100..114 (incl. 101 Remilia & 113 Utsuho/Meiling) across V14 + rewards; V9-V13 legacy untouched.
      - #10: action_class_v14(11)==1, (218/219)==4, (113)==6; postbs_jump_or_airdash & no-ext fallback_can.
      - #11: Diamond Dust (w_vis==15) sets is_hard_kd=1 on 97/98 untech<16384 (Aurora-fair!) & skips opp_profile gkd.
      - #12: Mountain Vapor (w==11) sets affordable=1 on occupied slots, usable_now=1 on slot 0 in legal contexts (0 in hitstun & slots 1..4), keeping identity/cost/static==0.
      - #13: Sprinkle (w_vis==9) boosts fighter/slot/trigger skills to Lv4 on legacy non-V14 blocks while at_lv4_cap/upgrade uses base +0x6C4."""
    from soku_ai import model as M_LEG
    from soku_ai import opp_pred as OP
    from soku_ai import rewards as REW
    from soku_ai.live_v14 import LiveV14
    from soku_ai.opponent_profile_v14 import profile_match_v14

    fcol = {n: i for i, n in enumerate(A14.FIGHTER_COLS_V14)}
    rcol = {n: i for i, n in enumerate(A14.REL_COLS_V14)}
    s_off = A14.CARD_STATIC_DIM
    aff_col = s_off + A14.CARD_DYN_COLS.index("affordable")
    usable_col = s_off + A14.CARD_DYN_COLS.index("usable_now")
    up_col = s_off + A14.CARD_DYN_COLS.index("is_same_var_upgrade")
    csl_col = s_off + A14.CARD_DYN_COLS.index("cur_slot_lv")
    lv4_col = s_off + A14.CARD_DYN_COLS.index("at_lv4_cap")
    mv_col = s_off + A14.CARD_DYN_COLS.index("mv_masked")
    cost_col = s_off + A14.CARD_DYN_COLS.index("cost")

    # #9 & #10: action_class_v14 vs preserved legacy action_class & model.is_grabbed (Option B)
    assert OP.action_class_v14(11) == 1 and OP.action_class(11) == 11
    assert OP.action_class_v14(218) == 4 and OP.action_class_v14(219) == 4 and OP.action_class(218) == 11
    assert OP.action_class_v14(101) == 6 and OP.action_class_v14(113) == 6 and OP.action_class_v14(114) == 6
    assert OP.action_class(113) == 11 and not M_LEG.is_grabbed(108)
    assert REW.is_grabbed(101) and REW.is_grabbed(113) and REW.is_grabbed(114) and not REW.is_grabbed(115)
    assert REW.is_hitstun_chaseable(113) and REW.is_in_hit_combo(113) and not REW.is_knockdown(101)

    # #10: No-ext fallback_can excludes 201 & 205 (and 219), includes 218
    cm_noext = cancellable_window_mask_batch([0, 200, 201, 205, 218, 219, 520])
    assert cm_noext.tolist() == [True, True, False, False, True, False, True]

    # #1: Permanent zero-attack cosmetics (Sanae 15|996, Utsuho 18|990, Suwako 19|990, Reimu 0|998) MUST NOT count as own setups!
    ep = w.ExtFighter(frame=5, frame_flags=0x20, card_count=4, skills=bytes([2, 4, 0, 1] + [0xFF] * 12))
    for ch, cos_act in ((15, 996), (18, 990), (19, 990), (0, 998)):
        cos_objs = tuple(
            w.ExtObject(id=800 + j, x=880.0, y=50.0, frame=100, image=10, frame_flags=0, attack_flags=0,
                        action=cos_act, hp=0, hitstop=0, direction=1, n_attack=0, n_hurt=0, active=1,
                        collision_type=0, collision_limit=0)
            for j in range(4)
        )
        fc = w.Frame(seq=1, weather=21, match_state=2, players=(
            w.Fighter(character=ch, face=1, x=400.0, y=0.0, action=0),
            w.Fighter(character=0, face=-1, x=900.0, y=0.0, action=0),
        ))
        ec = w.Ext(seq=1, time=1, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep, ep),
                   objects=(cos_objs, ()), v14=(w.ExtPlayerV14(), w.ExtPlayerV14()))
        bc = make_synthetic_v14_block([fc], [ec])
        xb = A14.assemble_v14(bc, [0], [0], g_opp=[0], ready=[True])
        lvc = LiveV14(); lvc.new_segment(); lvc.push(fc, ec)
        xlc = lvc.features(0, lag=0, K=0, pending=())
        assert xb["rel"][0, rcol["own_setup_count"]] == 0.0, f"{ch}|{cos_act} leaked into own_setup_count!"
        assert np.all(xb["rel"][0, 81:86] == 0.0)
        for k in xb:
            np.testing.assert_allclose(xlc[k], xb[k], atol=0.0, err_msg=f"{ch}|{cos_act} parity mismatch on {k}")

    # #8 + #9 + #11 + #12 + #13 combined multi-frame batch==live parity test:
    #   f0: Diamond Dust (w=15), me act=97 untech=50 -> is_hard_kd=1.0; opp act=113 -> is_grabbed=1.0
    #   f1: Aurora -> Diamond Dust (w=15, disp=19), me act=97 untech=50 -> Actor is_hard_kd=0.0 (Aurora-fair!), Critic is_hard_kd=1.0!
    #   f2: Mountain Vapor (w=11), me act=0 ff=0x20, 3 cards -> affordable=1.0 on 0..2, usable_now=1.0 ONLY on slot 0, static[:62]==0!
    #   f3: Mountain Vapor (w=11), me act=70 (hitstun) ff=0 -> affordable=1.0 on 0..2, usable_now=0.0 on ALL slots!
    #   f4: Sprinkle (w=9), legacy non-V14 ext (no EXT_V14!) -> fighter skill_lv0=1.0, cur_slot_lv=1.0, base-lv2 at_lv4_cap=0.0 & upgrade=1.0, base-lv4 at_lv4_cap=1.0!
    #       PLUS enemy Frozen Frog 1016 & own Catfish 1020 -> obj_act_index == 890 / 891 identically in batch & live!
    frog_en = w.ExtObject(id=910, x=550.0, y=0.0, frame=10, image=31, frame_flags=0, attack_flags=0xD20010,
                          action=1016, hp=0, hitstop=0, direction=-1, n_attack=0, n_hurt=0, active=1,
                          collision_type=0, collision_limit=1)
    visor_en = w.ExtObject(id=912, x=700.0, y=50.0, frame=12, image=369, frame_flags=0, attack_flags=0x43140E,
                           action=863, hp=0, hitstop=0, direction=-1, n_attack=0, n_hurt=0, active=1,
                           collision_type=0, collision_limit=0)
    catfish_own = w.ExtObject(id=911, x=850.0, y=20.0, frame=10, image=32, frame_flags=0, attack_flags=0xC0040C,
                              action=1020, hp=0, hitstop=0, direction=1, n_attack=0, n_hurt=0, active=1,
                              collision_type=0, collision_limit=0)
    ep_hs = w.ExtFighter(frame=5, frame_flags=0x00, card_count=3, skills=bytes([2, 4, 0, 1] + [0xFF] * 12))
    ep_u18 = w.ExtFighter(frame=5, frame_flags=0x20, card_count=3, tail=bytes(160), tail_len=64)
    frames = [
        w.Frame(seq=1, weather=15, displayed_weather=15, weather_counter=500, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=0.0, action=97, untech=50, cards=(100, 101, 200, 65535, 65535)),
            w.Fighter(character=18, face=-1, x=700.0, y=0.0, action=113, untech=0, cards=(100, 200, 65535, 65535, 65535)),
        )),
        w.Frame(seq=2, weather=15, displayed_weather=AURORA, weather_counter=500, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=0.0, action=97, untech=50, cards=(100, 101, 200, 65535, 65535)),
            w.Fighter(character=18, face=-1, x=700.0, y=0.0, action=101, untech=0, cards=(100, 200, 65535, 65535, 65535)),
        )),
        w.Frame(seq=3, weather=MOUNTAIN_VAPOR, displayed_weather=MOUNTAIN_VAPOR, weather_counter=500, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=0.0, action=0, cards=(205, 100, 101, 65535, 65535)),
            w.Fighter(character=18, face=-1, x=700.0, y=0.0, action=0, cards=(205, 65535, 65535, 65535, 65535)),
        )),
        w.Frame(seq=4, weather=MOUNTAIN_VAPOR, displayed_weather=MOUNTAIN_VAPOR, weather_counter=499, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=0.0, action=70, cards=(205, 100, 101, 65535, 65535)),
            w.Fighter(character=18, face=-1, x=700.0, y=0.0, action=0, cards=(205, 65535, 65535, 65535, 65535)),
        )),
        w.Frame(seq=5, weather=9, displayed_weather=9, weather_counter=500, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=0.0, action=0, cards=(100, 101, 200, 65535, 65535)),
            w.Fighter(character=18, face=-1, x=700.0, y=0.0, action=0, cards=(100, 200, 65535, 65535, 65535)),
        )),
    ]
    exts = [
        w.Ext(seq=1, time=1, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep, ep), v14=(w.ExtPlayerV14(), w.ExtPlayerV14())),
        w.Ext(seq=2, time=2, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep, ep), v14=(w.ExtPlayerV14(), w.ExtPlayerV14())),
        w.Ext(seq=3, time=3, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep, ep), v14=(w.ExtPlayerV14(), w.ExtPlayerV14())),
        w.Ext(seq=4, time=4, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ep_hs, ep), v14=(w.ExtPlayerV14(), w.ExtPlayerV14())),
        w.Ext(seq=5, time=5, flags=w.EXT_OBJ_V2, players=(ep, ep_u18), objects=((catfish_own,), (frog_en, visor_en))),  # legacy non-V14!
    ]
    blk = make_synthetic_v14_block(frames, exts)
    idx = list(range(len(frames)))
    ba = A14.assemble_v14(blk, idx, [0] * len(frames), g_opp=idx, ready=[True] * len(frames))
    bc = A14.assemble_critic_v14(blk, idx, [0] * len(frames))

    lv = LiveV14(); lv.new_segment()
    for i in idx:
        lv.push(frames[i], exts[i])
        la = lv.features(0, lag=0, K=0, pending=())
        lc = lv.critic_features(0)
        for k in ba:
            np.testing.assert_allclose(la[k], ba[k][i : i + 1], atol=0.0, err_msg=f"frame {i} actor mismatch on {k}")
        for k in bc:
            np.testing.assert_allclose(lc[k], bc[k][i : i + 1], atol=0.0, err_msg=f"frame {i} critic mismatch on {k}")

    # f0: Diamond Dust hard KD + opp 113 grabbed
    assert ba["self"][0, fcol["is_soft_kd"]] == 1.0 and ba["self"][0, fcol["is_hard_kd"]] == 1.0
    assert ba["opp"][0, fcol["is_grabbed"]] == 1.0 and ba["opp"][0, fcol["is_hard_kd"]] == 0.0
    # f1: Aurora->DD: Actor MUST NOT leak DD into is_hard_kd, Critic sees true DD! Opp 101 grabbed!
    assert ba["self"][1, fcol["is_hard_kd"]] == 0.0 and bc["self"][1, fcol["is_hard_kd"]] == 1.0
    assert ba["opp"][1, fcol["is_grabbed"]] == 1.0
    # f2: Mountain Vapor actionable -> affordable=1 on occupied 0..2, usable_now=1 ONLY on slot 0, identity/cost/static==0!
    assert ba["card_idx"][2].tolist() == [0] * 10
    assert np.all(ba["card_slots"][2, :, :s_off] == 0.0) and np.all(ba["card_slots"][2, :, cost_col] == 0.0)
    assert ba["card_slots"][2, :5, mv_col].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert ba["card_slots"][2, :5, aff_col].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert ba["card_slots"][2, :5, usable_col].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert ba["card_slots"][2, 5:10, usable_col].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    # f3: Mountain Vapor in hitstun (act=70, ff=0) -> affordable=1, usable_now=0 on ALL own slots!
    assert ba["card_slots"][3, :5, aff_col].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert ba["card_slots"][3, :5, usable_col].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    # Card-aware cancellable_window_mask_batch MV parity
    cm_mv = cancellable_window_mask_batch([0, 70], [0x20, 0x00], [0, 0], [True, True],
                                          char=[5, 5], card_id=[205, 205], mv_active=[True, True])
    assert cm_mv.tolist() == [True, False]
    # f4: Sprinkle legacy non-V14 fallback + base +0x6C4 upgrade/cap + system traps 1016/1020 -> 890/891!
    assert ba["self"][4, fcol["skill_lv0"]] == 1.0 and ba["self"][4, fcol["skill_lv1"]] == 1.0
    assert ba["card_slots"][4, 0, csl_col] == 1.0 and ba["card_slots"][4, 0, up_col] == 1.0 and ba["card_slots"][4, 0, lv4_col] == 0.0
    assert ba["card_slots"][4, 1, csl_col] == 1.0 and ba["card_slots"][4, 1, up_col] == 0.0 and ba["card_slots"][4, 1, lv4_col] == 1.0
    assert 890 in ba["obj_e_act"][4][ba["obj_e_mask"][4]].tolist()
    assert 891 in ba["obj_b_act"][4][ba["obj_b_mask"][4]].tolist()
    assert ba["rel"][4, rcol["own_setup_count"]] > 0.0  # Catfish 1020 recognized as own setup!
    # Utsuho (char=18) Nuclear Heat Visor (18|863 im=369) enters PE & sets tail4_v14 s0=s1=1.0 identically in batch & live!
    assert ba["opp"][4, fcol["tail4_0"]] == 1.0 and ba["opp"][4, fcol["tail4_1"]] == 1.0

    # #3: Wave 2 spell ground/air overrides: Aya (11,203) air-only, Marisa (1,203) both, Reimu (0,219) ground-only
    for ch_s, cid_s, exp_gnd, exp_air in ((11, 203, 0.0, 1.0), (1, 203, 1.0, 1.0), (0, 219, 1.0, 0.0)):
        fs = [
            w.Frame(seq=1, weather=21, match_state=2, players=(
                w.Fighter(character=ch_s, face=1, x=400.0, y=0.0, action=0, cards=(cid_s, 0, 0, 0, 0)),
                w.Fighter(character=0, face=-1, x=700.0, y=0.0, action=0),
            )),
            w.Frame(seq=2, weather=21, match_state=2, players=(
                w.Fighter(character=ch_s, face=1, x=400.0, y=80.0, action=0, cards=(cid_s, 0, 0, 0, 0)),
                w.Fighter(character=0, face=-1, x=700.0, y=0.0, action=0),
            )),
        ]
        ep5 = w.ExtFighter(frame=5, frame_flags=0x20, card_count=5)
        es = [w.Ext(seq=i + 1, time=i + 1, flags=w.EXT_OBJ_V2, players=(ep5, ep5)) for i in range(2)]
        b_s = make_synthetic_v14_block(fs, es)
        xs = A14.assemble_v14(b_s, [0, 1], [0, 0], g_opp=[0, 1], ready=[True, True])
        assert xs["card_slots"][0, 0, usable_col] == exp_gnd, f"({ch_s},{cid_s}) grounded mismatch"
        assert xs["card_slots"][1, 0, usable_col] == exp_air, f"({ch_s},{cid_s}) airborne mismatch"
        lv_s = LiveV14(); lv_s.new_segment()
        for ii in range(2):
            lv_s.push(fs[ii], es[ii])
            ls = lv_s.features(0, lag=0, K=0, pending=())
            assert ls["card_slots"][0, 0, usable_col] == xs["card_slots"][ii, 0, usable_col]

    # #11: opponent_profile_v14 skips forced 199 under Diamond Dust (w_vis==15) & counts act=11/218/219 + 113 hitsrc!
    pf = [
        w.Frame(seq=1, weather=15, displayed_weather=15, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=0.0, action=0),
            w.Fighter(character=19, face=-1, x=700.0, y=0.0, action=98),
        )),
        w.Frame(seq=2, weather=15, displayed_weather=15, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=0.0, action=0),
            w.Fighter(character=19, face=-1, x=700.0, y=0.0, action=199),  # forced DD 199 -> MUST NOT count in gkd!
        )),
        w.Frame(seq=3, weather=21, displayed_weather=21, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=0.0, action=0),
            w.Fighter(character=19, face=-1, x=700.0, y=0.0, action=155),
        )),
        w.Frame(seq=4, weather=21, displayed_weather=21, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=0.0, action=113),   # grabbed 113 -> hitsrc_mid_or_throw (col 41)!
            w.Fighter(character=19, face=-1, x=700.0, y=0.0, action=218), # Suwako 218 post-BS -> postbs_jump_or_airdash (col 35)!
        )),
    ]
    pblk = make_synthetic_v14_block(pf, [w.Ext(seq=i + 1, time=i + 1) for i in range(4)])
    p_bat = profile_match_v14(pblk, 0, 4)
    p_liv = LiveOpponentProfileV14()
    for i, f in enumerate(pf):
        p_liv.push(f)
        np.testing.assert_allclose(p_liv.vector(0), p_bat[i, 0], atol=1e-6)
    assert p_bat[1, 0, 28] == 0.0  # gkd_conf == 0.0 (DD forced 199 skipped!)
    assert p_bat[3, 0, 35] == pytest.approx(1.0)  # postbs_jump_or_airdash captured Suwako 218!
    assert p_bat[3, 0, 41] == pytest.approx(1.0)  # hitsrc_mid_or_throw captured grabbed 113!


def test_wave_a_abi_lock_legality_telegraph_be_radar_oriented_and_combo_aux():
    """Wave A closure checks:
      - card_legality_v14 4-way identity + Youmu 321/305 (can_act & hs==0) -> hitstop_cancel_card
      - body proxy-attack telegraph (KB_PER_FIGHTER_V14==38) on Alice 301/302/304/307, Patchouli 309, Suwako 303/304
      - Border Escape extra[27..30] idle=(0,0,0,0), D double-tap transitions, & LiveV14==assemble_v14 parity
      - overhead/low radar split + above_dx=300 + rotated quad oriented_edge>0 inside overlapping AABB (OBJ_DIM==70)
      - 5 combo aux heads present in PolicyV14(aux=True) and stripped in LiveStepV14."""
    from soku_ai import bc_v14 as BC14
    from soku_ai import card_legality_v14 as CL14
    from soku_ai import game_knowledge as gk
    from soku_ai import model_v14 as M14
    from soku_ai import object_triggers as OT
    from soku_ai.features_v13 import threat as TH
    from soku_ai.live_v14 import LiveV14

    from soku_ai import tables_v14 as T14
    # 1. card_legality_v14: Youmu 321/305 with can_act (ff&0x20) & hitstop==0 + 4-way exact identity
    cidx_203 = int(T14.card_row(5, 203))
    u_321, wc_321 = CL14.card_legality_one(321, 0.0, 0x20, 0, True, 203, cidx_203, True, False)
    assert u_321 and wc_321 == 4
    u_blk, wc_blk = CL14.card_legality_one(321, 0.0, 0x00, 0, True, 203, cidx_203, True, False)
    assert (not u_blk) and wc_blk == 0

    # 4-way parity across np / one / hand_one / torch
    hand5 = np.array([12, 13, 0, 100, 203], dtype=np.int64)
    cidx5 = np.array([int(T14.card_row(5, int(cid))) for cid in hand5], dtype=np.int64)
    np_out = CL14.card_legality_np(
        np.array([321, 155]), np.array([0.0, 0.0]), np.array([0x20, 0]), np.array([0, 0]), np.array([True, True]),
        np.array([hand5, hand5]), np.array([cidx5, cidx5]), np.ones((2, 5), dtype=bool), np.array([False, False]),
    )
    for row_i, (act_i, ff_i) in enumerate(((321, 0x20), (155, 0x00))):
        ho = CL14.card_legality_hand_one(act_i, 0.0, ff_i, 0, True, hand5.tolist(), cidx5.tolist(), [True] * 5, False)
        for si in range(5):
            u_one, _ = CL14.card_legality_one(act_i, 0.0, ff_i, 0, True, int(hand5[si]), int(cidx5[si]), True, False)
            assert ho[si] == u_one
            assert bool(np_out["usable_now"][row_i, si]) == u_one
        t_out = CL14.card_legality_torch(
            torch.tensor([act_i]),
            torch.tensor([0]),
            torch.tensor([bool(np_out["usable_now"][row_i, 0])]),
            me_frame_flags=torch.tensor([ff_i]),
            front_card_idx=torch.tensor([int(cidx5[0])]),
        )
        assert bool(t_out["hitstop_cancel_card"][0].item()) == bool(np_out["hitstop_cancel_card"][row_i, 0])
        assert bool(t_out["guard_cancel_card"][0].item()) == bool(np_out["guard_cancel_card"][row_i, 0])

    # 2. Body proxy-attack telegraph
    kn = gk.knowledge()
    assert gk.KB_PER_FIGHTER_V14 == 38
    for ch, act, expect in ((3, 302, True), (3, 307, True), (4, 309, True), (19, 303, True), (5, 0, False)):
        row = kn.fighter_v14([True], [ch], [act], [0], [0], [0], [False], [0], [False])[0]
        assert len(row) == 38
        if expect:
            assert row[34] == 1.0 and row[36] > 0.0, f"missing proxy telegraph for {ch}|{act}"
        else:
            assert row[34] == 0.0

    # 3. o_seq phase lookup in TriggerRules
    tr = OT.trigger_rules_v14()
    if tr._seq_phase:
        ch_t, ac_t, sq_t = next(iter(tr._seq_phase))
        raw_t = np.zeros((1, 9), dtype=np.int64)
        raw_t[0, 0] = 1
        raw_t[0, 1] = ch_t
        raw_t[0, 2] = ac_t
        ph_t, seq_hit = tr.phase_ids(raw_t, o_seq=np.array([sq_t], dtype=np.int64), return_seq_resolved=True)
        assert bool(seq_hit[0]) and int(ph_t[0]) == int(tr._seq_phase[(ch_t, ac_t, sq_t)])

    # 4. Border Escape D-tap state + rotated laser oriented_edge + above_dx=300 radar
    assert TH.SPEC_RADAR_V14["above_dx"] == 300.0 and len(TH.RADAR_COLS_V14) == 40
    st = A14.BE_INIT_STATE
    st_idle, bf_idle = A14.step_be_state_one(st, 0x00, 0)
    assert bf_idle == (0.0, 0.0, 0.0, 0.0)
    st1, bf1 = A14.step_be_state_one(st_idle, 0x08, 155)  # D press in blockstun
    assert bf1[0] == pytest.approx(1.0) and bf1[2] == 0.0 and bf1[3] == pytest.approx(0.5)
    st2, bf2 = A14.step_be_state_one(st1, 0x00, 155)       # D release -> armed!
    assert bf2[1] == pytest.approx(1.0) and bf2[2] == 1.0 and bf2[3] == pytest.approx(0.5)

    # Diagonal 45-deg thin laser: AABB covers [-100, -100, 100, 100] centered at (500, 100),
    # while player center is at (400, 150) — inside AABB but outside the 10px-thick diagonal beam!
    f_l = [
        w.Frame(seq=1, weather=21, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=100.0, action=155),
            w.Fighter(character=18, face=-1, x=750.0, y=0.0, action=0),
        )),
        w.Frame(seq=2, weather=21, match_state=2, players=(
            w.Fighter(character=5, face=1, x=400.0, y=100.0, action=155),
            w.Fighter(character=18, face=-1, x=750.0, y=0.0, action=0),
        )),
    ]
    e_l = [
        w.Ext(seq=1, time=1, flags=w.EXT_OBJ_V2 | w.EXT_V14 | w.EXT_OBJ_V3, players=(
            w.ExtFighter(frame_flags=0x00, card_count=5, hurt=((380, -200, 420, -100),)),
            w.ExtFighter(frame_flags=0x00, card_count=5),
        ), objects=((), (
            w.ExtObject(
                id=8801, x=500.0, y=100.0, vx=0.0, vy=0.0, frame=3, image=100,
                frame_flags=0, attack_flags=0x2,  # overhead
                action=851, hp=0, hitstop=0, direction=-1, n_attack=1, n_hurt=0, active=1,
                attack=((400, -200, 600, 0),), collision_type=0, collision_limit=1,
                sequence=0, pose=0,
            ),
            # High overhead hazard at dx=250 (detected by above_dx=300 V14 radar, missed by V13 200!)
            w.ExtObject(
                id=8802, x=650.0, y=350.0, vx=0.0, vy=0.0, frame=3, image=101,
                frame_flags=0, attack_flags=0x2,
                action=852, hp=0, hitstop=0, direction=-1, n_attack=1, n_hurt=0, active=1,
                attack=((630, -370, 670, -330),), collision_type=0, collision_limit=1,
                sequence=0, pose=0,
            ),
        )), v14=(w.ExtPlayerV14(), w.ExtPlayerV14())),
        w.Ext(seq=2, time=2, flags=w.EXT_OBJ_V2 | w.EXT_V14 | w.EXT_OBJ_V3, players=(
            w.ExtFighter(frame_flags=0x00, card_count=5, hurt=((380, -200, 420, -100),)),
            w.ExtFighter(frame_flags=0x00, card_count=5),
        ), objects=((), ()), v14=(w.ExtPlayerV14(), w.ExtPlayerV14())),
    ]
    blk_l = make_synthetic_v14_block(f_l, e_l)
    # Test pure 2D rotated quad helper directly for non-zero AABB difference:
    # 45-deg thin ribbon along y=x, width ~10px -> AABB covers (0..100, 0..100), point (0, 100) has AABB dist 0, quad dist > 50!
    d_diag = A14.pt_to_quad_dist_one(0.0, 100.0, -5.0, 5.0, 10.0, -10.0, 100.0, 100.0)
    assert d_diag > 50.0

    # Above cell at dx=250 detects overhead threat -> above_solid_hi_unblk == 1.0!
    xa_l = A14.assemble_v14(blk_l, [0], [0], g_opp=[0], ready=[True])
    rcol = {n: i for i, n in enumerate(A14.REL_COLS_V14)}
    assert xa_l["rel"][0, rcol["above_solid_hi_unblk"]] == pytest.approx(1.0)
    lv_l = LiveV14(); lv_l.new_segment(); lv_l.push(f_l[0], e_l[0])
    xl_l = lv_l.features(0, lag=0, K=0, pending=())
    np.testing.assert_allclose(xl_l["rel"], xa_l["rel"], atol=1e-6)
    np.testing.assert_allclose(xl_l["obj_e"], xa_l["obj_e"], atol=1e-6)

    # 5. LiveStepV14 strips combo aux heads while PolicyV14(aux=True) exposes them
    net_aux = M14.PolicyV14(d=32, ff=64, d_fuse=32, d_slow=16, d_skip=8, aux=True).eval()
    for k_c in ("combo_continue", "combo_finish", "combo_return", "oki_value", "cancel_branch"):
        assert k_c in M14.AUX and k_c in net_aux.aux
    live_step_eager = M14.LiveStepV14(net_aux)
    assert not hasattr(live_step_eager.actor, "aux") and not hasattr(live_step_eager.actor, "h_bullet")
    assert not any("aux" in nm for nm, _ in live_step_eager.named_parameters())
    step_mod = M14.make_live_step_v14(net_aux, flat_input=False, greedy=True, freeze=True)
    assert isinstance(step_mod, torch.jit.ScriptModule)


def test_wave_a7_audit_fixes_spent_extv3_calibrated_countdown_and_rotated_radar():
    """Verify Wave A7 fixes:
      1.2: Suwako 304 / 19|989 spent object (img=680, fr=13, coll=2, limit=0, o_seq=8, o_pose=7) has armed=0 & stays in PB under BOTH legacy and ExtObjV3 paths in assemble_v14 & LiveV14.
      1.4: Calibrated proxy startup countdowns (3|302 seq0=14f, seq1=20f; 4|309=11f; 19|303=12f; 19|304=16f) + np==py parity.
      1.6: 45-deg rotated narrow laser (AABB edge=0, quad edge>200) -> edge_inside=0, NOT in near radar, assemble_v14 == LiveV14."""
    from soku_ai import game_knowledge as gk
    from soku_ai.live_v14 import LiveV14

    # 1.4 Calibrated countdowns + exact np == py parity
    kn = gk.knowledge()
    cases = [
        (3, 302, 0, 14.0),
        (3, 302, 1, 20.0),
        (4, 309, 0, 11.0),
        (19, 303, 0, 12.0),
        (19, 304, 0, 16.0),
    ]
    for ch, ac, sq, exp_f in cases:
        v_np = kn.fighter_v14([True], [ch], [ac], [sq], [0], [0], [True], [0], [False])
        v_py = kn.fighter_rows_v14([(True, ch, ac, sq, 0, 0, True, 0, False)])
        np.testing.assert_array_equal(v_np, v_py)
        assert float(v_np[0, 34]) == 1.0
        assert float(v_np[0, 35]) == pytest.approx(exp_f / 60.0)

    # 1.2 Suwako 304 / 19|989 spent object (coll=2, limit=0, img=680, fr=13, o_seq=8, o_pose=7) stays out of PE!
    for use_v3 in (False, True):
        sq_o = 8 if use_v3 else -1
        po_o = 7 if use_v3 else -1
        flags = w.EXT_OBJ_V2 | w.EXT_V14 | (w.EXT_OBJ_V3 if use_v3 else 0)
        spent_obj = w.ExtObject(
            id=9001, x=520.0, y=20.0, vx=0.0, vy=0.0, frame=13, image=680,
            frame_flags=0, attack_flags=0, action=989, hp=0, hitstop=0, direction=1,
            n_attack=0, n_hurt=0, active=1, collision_type=2, collision_limit=0,
            sequence=sq_o, pose=po_o,
        )
        f_s = [
            w.Frame(seq=1, weather=21, match_state=2, players=(
                w.Fighter(character=5, face=1, x=400.0, y=0.0, action=158),
                w.Fighter(character=19, face=-1, x=600.0, y=0.0, action=304),
            )),
        ]
        e_s = [
            w.Ext(seq=1, time=1, flags=flags, players=(
                w.ExtFighter(frame=0, frame_flags=0x00, card_count=5),
                w.ExtFighter(frame=20, frame_flags=0x00, card_count=5),
            ), objects=((), (spent_obj,)), v14=(w.ExtPlayerV14(), w.ExtPlayerV14())),
        ]
        blk_s = make_synthetic_v14_block(f_s, e_s)
        xa_s = A14.assemble_v14(blk_s, [0], [0], g_opp=[0], ready=[True])
        lv_s = LiveV14(); lv_s.new_segment(); lv_s.push(f_s[0], e_s[0])
        xl_s = lv_s.features(0, lag=0, K=0, pending=())
        assert bool(xa_s["obj_e_mask"][0, 0]) is False, f"spent 19|989 leaked into PE (use_v3={use_v3})"
        assert bool(xl_s["obj_e_mask"][0, 0]) is False
        assert bool(xa_s["obj_b_mask"][0, 0]) is True and bool(xl_s["obj_b_mask"][0, 0]) is True
        np.testing.assert_allclose(xl_s["obj_b"], xa_s["obj_b"], atol=1e-6)

    # 1.6 Rotated beam whose AABB encloses player (400, -50) while actual diagonal quad is >200px away:
    # AABB is (350, -350, 960, 0 -> g_edge=0), rotated ribbon origin=(350, -350), p1=(600, 300), p2=(10, -20)
    rot_beam = w.ExtObject(
        id=9100, x=650.0, y=100.0, vx=0.0, vy=0.0, frame=3, image=100,
        frame_flags=0, attack_flags=0x2, action=851, hp=0, hitstop=0, direction=-1,
        n_attack=1, n_hurt=0, active=1,
        attack=((350, -350, 960, 0),),
        attack_rot=1,
        attack_rot_box=((600, 300, 10, -20),),
        collision_type=0, collision_limit=1, sequence=0, pose=0,
    )
    f_r = [w.Frame(seq=1, weather=21, match_state=2, players=(
        w.Fighter(character=5, face=1, x=400.0, y=0.0, action=0),
        w.Fighter(character=18, face=-1, x=800.0, y=0.0, action=0),
    ))]
    e_r = [w.Ext(seq=1, time=1, flags=w.EXT_OBJ_V2 | w.EXT_V14 | w.EXT_OBJ_V3, players=(
        w.ExtFighter(frame_flags=0x20, card_count=5, hurt=((380, -100, 420, 0),)),
        w.ExtFighter(frame_flags=0x20, card_count=5),
    ), objects=((), (rot_beam,)), v14=(w.ExtPlayerV14(), w.ExtPlayerV14()))]
    blk_r = make_synthetic_v14_block(f_r, e_r)
    xa_r = A14.assemble_v14(blk_r, [0], [0], g_opp=[0], ready=[True])
    lv_r = LiveV14(); lv_r.new_segment(); lv_r.push(f_r[0], e_r[0])
    xl_r = lv_r.features(0, lag=0, K=0, pending=())
    rcol = {n: i for i, n in enumerate(A14.REL_COLS_V14)}
    ocol = {n: i for i, n in enumerate(A14.OBJ_COLS_V14)}
    assert xa_r["obj_e"][0, 0, ocol["oriented_edge"]] * A14.X_MAX > 200.0
    assert xa_r["obj_e"][0, 0, ocol["edge_inside"]] == 0.0
    assert xa_r["rel"][0, rcol["near_solid_count"]] == 0.0
    assert xa_r["rel"][0, rcol["above_solid_count"]] == pytest.approx(0.25)
    np.testing.assert_allclose(xl_r["rel"], xa_r["rel"], atol=1e-6)
    np.testing.assert_allclose(xl_r["obj_e"], xa_r["obj_e"], atol=1e-6)




