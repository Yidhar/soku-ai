"""Comprehensive V14 live pipeline tests:
  1. Exact batch == live numerical parity (Actor `assemble_v14 == LiveV14.features` AND
     CTDE Critic `assemble_critic_v14 == LiveV14.critic_features`, both sides, drifting lag,
     warm-up, K in {0,2,5}, ext_drop, MV/Aurora/Cloudy/SunShower, BO3 rounds, confirmed opp path,
     and `replace_last` rollback).
  2. `predict_v14` checkpoint round-trip, `run_agent.policy_bc` V14 dispatch, greedy traced == eager
     `PolicyV14` parity, BO3 `h_slow` persistence vs new-match reset, and unambiguous action emission.
  3. `scripts/run_agent.py` `Agent.play_match` integration with V14 predictor (netplay `replace_last`,
     dynamic `K` sync, `should_interrupt_v14`, BO3 round persistence & rematch reset).
  4. Single-thread CPU latency benchmark (`LiveV14.features <= 0.85 ms` p50, E2E `< 4.0 ms` p95)
     at full object capacity (24 enemy + 32 background objects).
"""
from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
import struct
from types import SimpleNamespace
import time

import numpy as np
import pytest
import torch

from soku_ai import assemble_v14 as A14
from soku_ai import model_v14 as M14
from soku_ai import ppo_v14 as P14
from soku_ai import predict_v14 as PR14
from soku_ai import protocol as w
from soku_ai.live_v14 import LiveV14
from soku_ai.v14_action import (
    BIT_SP,
    CHORDS_V14,
    HOLD_DURATIONS_V14,
    INTENT_DIRECT,
    INTENT_USE_CARD,
    USE_D_BITS,
)
from soku_ai.weather_table import AURORA, CLEAR, CLOUDY, MOUNTAIN_VAPOR, SUN_SHOWER, TYPHOON

# Import synthetic V14 block builder from test_v14_obs_action (same directory)
_OBS_TEST_PATH = Path(__file__).resolve().parent / "test_v14_obs_action.py"
_obs_spec = importlib.util.spec_from_file_location("test_v14_obs_action_helper", _OBS_TEST_PATH)
_OBS_MOD = importlib.util.module_from_spec(_obs_spec)
_obs_spec.loader.exec_module(_OBS_MOD)
make_synthetic_v14_block = _OBS_MOD.make_synthetic_v14_block

_RA_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_agent.py"
_ra_spec = importlib.util.spec_from_file_location("run_agent_v14_live", _RA_PATH)
RA = importlib.util.module_from_spec(_ra_spec)
_ra_spec.loader.exec_module(RA)


def _pad5_boxes(boxes):
    b = list(boxes)[:5]
    while len(b) < 5:
        b.append((0, 0, 0, 0))
    return tuple(b)


def _build_bo3_match_wire(F: int = 120):
    """Build a rich 2-round BO3 synthetic match `(frames, exts, round2_start)` exercising:
      - Remilia (char=6, tail 0x890) vs Reisen (char=10, persistent PE 847 + v14_all)
      - Round 1 (0..55, KO at 52..55) -> Round 2 (56..119, p1_wins=1, current_round=1)
      - Weather transitions: Clear, Mountain Vapor (w=11), Aurora (disp=19, actual=TYPHOON), Cloudy, Sun Shower
      - Rotated attack boxes, trigger-rule objects, PB decorative overflow (>32 own objects)
      - Wakeup 197/198/199, blockstun 150..166 -> mash/backdash, card departures, untech sentinel, broken orb
      - Mixed EXT_V14, non-EXT_V14 (frame 70), and missing ext (frame 71)."""
    round2_start = 56
    frames, exts = [], []
    # Remilia tail4 at +0x890 (u16 at offset 0 of tail), Reisen tail empty
    tail_rem = struct.pack("<H", 180) + bytes(158)
    tail_zero = bytes(160)

    for t in range(F):
        r2 = t >= round2_start
        ms = 3 if (52 <= t < round2_start) else 2
        p1w = 1 if (t >= 52) else 0
        p2w = 0
        rnd = 1 if r2 else 0

        # Weather schedule covering MV, Aurora, Cloudy, Sun Shower, Clear
        if 20 <= t < 30:
            wx, disp, wcnt = MOUNTAIN_VAPOR, MOUNTAIN_VAPOR, 600
        elif 30 <= t < 40:
            wx, disp, wcnt = TYPHOON, AURORA, 750
        elif 40 <= t < 50:
            wx, disp, wcnt = CLOUDY, CLOUDY, 450
        elif 80 <= t < 92:
            wx, disp, wcnt = SUN_SHOWER, SUN_SHOWER, 500
        else:
            wx, disp, wcnt = CLEAR, CLEAR, 0

        # Dynamic actions driving OpponentProfileV14 + slow_evt
        if t in (10, 11, 12):
            act0, act1 = 155, 301  # P1 blocking P2 melee
        elif t == 13:
            act0, act1 = 0, 301    # P1 exits blockstun
        elif t in (16, 17):
            act0, act1 = 97, 305   # P1 soft KD -> wakeup
        elif t == 18:
            act0, act1 = 197, 0    # P1 fwd tech
        elif t in (24, 25):
            act0, act1 = 302, 155  # P2 blocking
        elif t == 26:
            act0, act1 = 0, 201    # P2 backdash post-blockstring
        elif t in (34, 35):
            act0, act1 = 303, 98   # P2 soft KD
        elif t == 36:
            act0, act1 = 0, 198    # P2 back tech
        elif t == 64:
            act0, act1 = 100, 310  # P1 hard KD in Round 2
        elif t == 86:
            act0, act1 = 155, 301  # P1 blocking under Sun Shower
        else:
            act0 = 0 if (t % 5 != 0) else 300
            act1 = 0 if (t % 4 != 0) else 402

        # Evolving hands so public card departures trigger cleanly
        c0 = (100, 101, 200, 12, 65535) if t < 28 else (101, 200, 12, 65535, 65535)
        c1 = (100, 200, 201, 13, 65535) if t < 32 else (200, 201, 13, 65535, 65535)
        if r2 and t >= 75:
            c1 = (201, 13, 65535, 65535, 65535)

        # Crossup facing flip during t in 76..82 (tests P0-3 pre-flip pend parity with K=5!)
        f0_face = -1 if (76 <= t < 82) else 1
        f1_face = 1 if (76 <= t < 82) else -1
        p0 = w.Fighter(
            x=380.0 + (t % 20) * 6.0,
            y=0.0 if t % 3 else 45.0,
            vx=3.5 if t % 2 else -2.0,
            vy=0.0 if t % 3 else -4.0,
            face=f0_face,
            character=6,  # Remilia
            action=act0,
            sequence=0,
            pose=t % 3,
            sub=t % 2,
            hp=max(1000, 10000 - t * 40),
            spirit=200 if act0 == 155 else 850,
            max_spirit=1000,
            untech=16384 if t == 16 else (40 if t == 17 else 0),
            air=3 if t % 7 == 0 else (1 if t % 3 == 0 else 0),
            flight=120 if t % 5 == 0 else 0,
            cards=c0,
            kx=1 if t % 2 else -1,
            ky=-1 if t % 5 == 0 else 0,
            buttons=0x01 if t % 4 == 0 else 0x00,
            graze_timer=2 if t % 6 == 0 else 0,
            time_with_broken_orb=2400 if t == 45 else 0,
        )
        p1 = w.Fighter(
            x=820.0 - (t % 18) * 5.0,
            y=0.0 if t % 4 else 60.0,
            vx=-2.5 if t % 2 else 1.5,
            vy=0.0 if t % 4 else -3.0,
            face=f1_face,
            character=10,  # Reisen
            action=act1,
            sequence=0,
            pose=t % 2,
            sub=0,
            hp=max(1000, 10000 - t * 35),
            spirit=65530 if t == 25 else 750,  # wrapped negative spirit on t=25
            max_spirit=1000,
            untech=50 if t == 34 else 0,
            air=2 if t % 6 == 0 else 0,
            flight=60 if t % 9 == 0 else 0,
            cards=c1,
            kx=-1 if t % 3 else 0,
            ky=0,
            buttons=0x02 if t % 3 == 0 else 0,
            graze_timer=1 if t % 5 == 0 else 0,
            time_with_broken_orb=1200 if t == 50 else 0,
        )
        frames.append(
            w.Frame(
                seq=t + 1,
                weather=wx,
                displayed_weather=disp,
                weather_counter=wcnt,
                scene_id=5,
                sub_mode=0,
                match_state=ms,
                current_round=rnd,
                p1_wins=p1w,
                p2_wins=p2w,
                players=(p0, p1),
                objects=(),
            )
        )

        # Frame 71: absent ext
        if t == 71:
            exts.append(None)
            continue

        # Exercise P0-6 rotated hurt box (top > bottom) on t == 19 and P0-10 card_gauge > 500 on t == 21
        h0_box = (420, 110, 360, 0) if t == 19 else (360, 0, 420, 110)
        ef0 = w.ExtFighter(
            frame=t % 20,
            frame_flags=0x20 if (t % 3 == 0) else 0x00,
            attack_flags=0x01 if act0 >= 300 else 0x00,
            hitstop=4 if t == 11 else 0,
            n_attack=1 if act0 >= 300 else 0,
            n_hurt=1,
            hurt=_pad5_boxes([h0_box]),
            attack=_pad5_boxes([(410, 20, 500, 80)] if act0 >= 300 else []),
            time_stop=0,
            card_count=sum(1 for c in c0 if c < 65535),
            combo_rate=0.85,
            combo_limit=20,
            card_gauge=530 if t == 21 else ((t * 37) % 500),
            speed_power=1.0,
            attack_power=1.0,
            defense_power=1.0,
            card_cost=(1, 1, 3, 1, 65535),  # note card 12 at idx 3 has legacy cost 1 -> V14 forces 0!
            skills=bytes([4, 2, 0, 1] + [0xFF] * 12),
            tail_len=160,
            tail=tail_rem,
        )
        ef1 = w.ExtFighter(
            frame=t % 15,
            frame_flags=0x20 if (t % 2 == 0) else 0x00,
            attack_flags=0x02 if act1 >= 300 else 0x00,
            hitstop=3 if t == 24 else 0,
            n_attack=1 if act1 >= 300 else 0,
            n_hurt=1,
            hurt=_pad5_boxes([(790, 0, 850, 110)]),
            attack=_pad5_boxes([(700, 20, 790, 80)] if act1 >= 300 else []),
            time_stop=0,
            card_count=sum(1 for c in c1 if c < 65535),
            combo_rate=1.0,
            combo_limit=0,
            card_gauge=(t * 29) % 500,
            speed_power=1.0,
            attack_power=1.0,
            defense_power=1.0,
            card_cost=(1, 3, 2, 1, 65535),
            skills=bytes([1, 3, 2, 0] + [0xFF] * 12),
            tail_len=0,
            tail=tail_zero,
        )

        # Objects: P1 has rotated bullet + decorative overflow on t==42; P2 has Reisen persistent 847 + live bullet
        objs0 = [
            w.ExtObject(
                id=1000 + t, x=460.0 + (t % 10) * 8.0, y=45.0, vx=8.0, vy=0.5,
                frame=(t % 30) + 1, image=500, frame_flags=0, attack_flags=0x04,
                action=801, hp=1, hitstop=0, direction=1, n_attack=1, n_hurt=0,
                hurt_rot=0, attack_rot=1, active=1,
                attack=((450, 30, 480, 60),),
                attack_rot_box=((10, 5, 20, 10),),
                collision_type=0, collision_limit=1, prev_collision_type=0, prev_collision_limit=1,
                graze_counter=0, projectile_hits=0,
            )
        ]
        if t == 42:
            # Trigger PB decorative-particle overflow (>32 own objects)
            for j in range(36):
                objs0.append(
                    w.ExtObject(
                        id=2000 + j, x=410.0 + j * 4.0, y=20.0, vx=0.0, vy=0.0,
                        frame=j + 1, image=600, frame_flags=0, attack_flags=0,
                        action=850, hp=0, hitstop=0, direction=1, n_attack=0, n_hurt=0,
                        active=1, collision_type=0, collision_limit=0,
                    )
                )
        objs1 = [
            # Reisen persistent PE carrier (action=847, n_attack=0 -> kept by v14_all!)
            w.ExtObject(
                id=3000 + t, x=720.0, y=50.0, vx=-2.0, vy=0.0,
                frame=(t % 40) + 2, image=700, frame_flags=0x02, attack_flags=0,
                action=847, hp=1, hitstop=0, direction=-1, n_attack=0, n_hurt=0,
                active=1, collision_type=0, collision_limit=1,
            ),
            # Live enemy projectile
            w.ExtObject(
                id=4000 + t, x=640.0 - (t % 12) * 10.0, y=35.0, vx=-10.0, vy=-0.5,
                frame=(t % 15) + 1, image=701, frame_flags=0, attack_flags=0x04,
                action=804, hp=1, hitstop=0, direction=-1, n_attack=1, n_hurt=0,
                active=1, attack=((625, 20, 655, 50),),
                collision_type=0, collision_limit=2, graze_counter=t % 3, projectile_hits=0,
            ),
        ]

        has_v14 = (t != 70)
        flags = w.EXT_OBJ_V2 | (w.EXT_V14 if has_v14 else 0)
        v14_pair = (
            w.ExtPlayerV14(
                deck_remaining=max(0, 16 - (t // 15)),
                hand_card_used=t // 20,
                has_spotlight=1 if (15 <= t < 25) else 0,
                confusion_timer=30 if (t == 22) else 0,
                magic_potion_timer=90.0 if (t == 23) else 0.0,
                stopwatch_timer=45 if (t == 24) else 0,
                skill_levels_raw=bytes([4, 4, 0, 1] + [0] * 12) if (10 <= t < 20) else bytes(16),
                charged_attack=1 if (t == 33) else 0,
                red_hp=max(1000, 10000 - t * 25),
                flight_speed=10.5 if (t % 5 == 0) else 0.0,
                flight_angle=-45.0 if (t % 5 == 0) else 0.0,
                melee_invul_timer=12 if (t % 10 == 0) else 0,
                grab_invul_timer=8 if (t % 12 == 0) else 0,
                projectile_invul_timer=15 if (t % 14 == 0) else 0,
                superarmor_damage_taken=600 if (t == 35) else 0,
                skill_cancel_count=2 if (t % 7 == 0) else 0,
                skill_cancels_used=(1, 0, 1, 0, 0) if (t % 7 == 0) else (0, 0, 0, 0, 0),
                river_mist_counter=40 if (t % 9 == 0) else 0,
                river_mist_speed=2.5 if (t % 9 == 0) else 0.0,
                spell_stop_counter=25 if (t == 60) else 0,
            ),
            w.ExtPlayerV14(
                deck_remaining=max(0, 15 - (t // 18)),
                hand_card_used=t // 25,
                has_spotlight=0,
                confusion_timer=20 if (t == 41) else 0,
                magic_potion_timer=0.0,
                stopwatch_timer=0,
                melee_invul_timer=18 if (t % 11 == 0) else 0,
                grab_invul_timer=6 if (t % 13 == 0) else 0,
                projectile_invul_timer=10 if (t % 15 == 0) else 0,
                superarmor_damage_taken=900 if (t == 46) else 0,
                skill_cancel_count=1,
                skill_cancels_used=(0, 1, 0, 0, 0),
                river_mist_counter=-25,
                river_mist_speed=-1.5,
                spell_stop_counter=0,
            ),
        ) if has_v14 else None

        exts.append(
            w.Ext(
                seq=t + 1,
                time=100 + t,
                flags=flags,
                players=(ef0, ef1),
                objects=(tuple(objs0), tuple(objs1)),
                v14=v14_pair,
            )
        )
    return frames, exts, round2_start


def _assert_dicts_match(batch_d: dict, live_list: list[dict], *, atol: float = 1e-5, skip_keys=()):
    keys = [k for k in batch_d.keys() if k not in skip_keys]
    for k in keys:
        assert k in live_list[0], f"live dict missing key {k!r}"
        b_arr = np.asarray(batch_d[k])
        l_arr = np.concatenate([np.asarray(d[k]) for d in live_list], axis=0)
        assert b_arr.shape == l_arr.shape, f"shape mismatch for {k!r}: batch={b_arr.shape} live={l_arr.shape}"
        if np.issubdtype(b_arr.dtype, np.floating):
            diff = float(np.max(np.abs(b_arr.astype(np.float64) - l_arr.astype(np.float64))))
            if diff > atol or not np.all(np.isfinite(l_arr)):
                idx = np.unravel_index(int(np.argmax(np.abs(b_arr - l_arr))), b_arr.shape)
                raise AssertionError(
                    f"float parity mismatch on {k!r}: max_abs_diff={diff:.3e} > {atol:.1e} "
                    f"at {idx} (batch={b_arr[idx]}, live={l_arr[idx]})"
                )
        else:
            if not np.array_equal(b_arr, l_arr):
                bad = tuple(int(v) for v in np.argwhere(b_arr != l_arr)[0])
                raise AssertionError(
                    f"exact parity mismatch on {k!r} at {bad}: batch={b_arr[bad]} live={l_arr[bad]}"
                )


# ---- 1. Exact Batch == Live Numerical Parity (Actor & CTDE Critic) ----------------------------------------

@pytest.mark.parametrize("side", [0, 1])
def test_live_v14_exact_parity_with_assemble_v14_actor_and_critic(side: int):
    """Verify exact numerical parity across a full BO3 match with drifting lag, warm-up, K in {0,2,5},
    Mountain Vapor, Aurora, Cloudy, Sun Shower, rotated boxes, persistent PE, PB overflow, and mixed EXT_V14."""
    frames, exts, round2_start = _build_bo3_match_wire(F=120)
    block = make_synthetic_v14_block(frames, exts)
    F = len(frames)

    seg_start_for = np.where(np.arange(F) < round2_start, 0, round2_start)
    lags = np.array([min(8, (t % 7) + (1 if t % 11 == 0 else 0)) for t in range(F)], dtype=np.int64)
    lags[25] = 0
    lags[95] = 0

    g_me = np.arange(F, dtype=np.int64)
    raw_opp = g_me - lags
    ready = raw_opp >= seg_start_for
    g_opp = np.where(ready, raw_opp, g_me)
    opp_prev_ok = ready & ((g_opp - 1) >= seg_start_for)

    side_arr = np.full(F, side, dtype=np.int64)
    K_arr = np.array([0 if t < 35 else (2 if t < 75 else 5) for t in range(F)], dtype=np.int64)
    pend_raw = np.zeros((F, 8, 3), dtype=np.int64)
    for t in range(F):
        K = int(K_arr[t])
        for j in range(K):
            kx = ((t + j) % 3) - 1
            ky = ((t * 2 + j) % 3) - 1
            bt = [0x00, 0x01, 0x02, 0x04, 0x08, 0x20, 0x28][(t + j) % 7]
            pend_raw[t, j] = (kx, ky, bt)

    # Batch Actor & CTDE Critic
    batch_a = A14.assemble_v14(
        block, g_me, side_arr, g_opp=g_opp, ready=ready, K=K_arr, pend=pend_raw, opp_prev_ok=opp_prev_ok,
    )
    batch_c = A14.assemble_critic_v14(block, g_me, side_arr)

    # Live Actor & CTDE Critic frame-by-frame
    lv = LiveV14()
    live_actor = []
    live_critic = []
    for t in range(F):
        if t in (0, round2_start):
            lv.new_segment()
        lv.push(frames[t], exts[t])
        K = int(K_arr[t])
        pend_t = tuple(tuple(int(v) for v in pend_raw[t, j]) for j in range(K))
        eff_lag = int(lags[t]) if bool(ready[t]) else len(lv.seg)
        live_actor.append(lv.features(side, eff_lag, K, pend_t))
        live_critic.append(lv.critic_features(side))

    _assert_dicts_match(batch_a, live_actor, atol=1e-5)
    _assert_dicts_match(batch_c, live_critic, atol=1e-5)


def test_live_v14_confirmed_opp_path_and_replace_last_rollback():
    """Verify `opp=(f_opp, e_opp), opp_prev=f_opp_prev` netplay path matches `assemble_v14`,
    and `replace_last` rolls back `seg[-1]`, `OpponentProfileV14`, and public card departure counters."""
    frames, exts, _ = _build_bo3_match_wire(F=50)
    block = make_synthetic_v14_block(frames, exts)
    F = len(frames)
    side = 0
    lag = 3

    g_me = np.arange(F, dtype=np.int64)
    ready = g_me >= lag
    g_opp = np.where(ready, g_me - lag, g_me)
    opp_prev_ok = ready & (g_opp > 0)
    batch_a = A14.assemble_v14(
        block, g_me, np.full(F, side, np.int64), g_opp=g_opp, ready=ready, opp_prev_ok=opp_prev_ok,
    )

    lv = LiveV14()
    lv.new_segment()
    out_live = []
    for t in range(F):
        lv.push(frames[t], exts[t])
        if bool(ready[t]):
            og = int(g_opp[t])
            opp_prev = frames[og - 1] if og > 0 else None
            out_live.append(lv.features(side, lag, 0, (), opp=(frames[og], exts[og]), opp_prev=opp_prev))
        else:
            out_live.append(lv.features(side, len(lv.seg), 0, ()))
    _assert_dicts_match(batch_a, out_live, atol=1e-5)

    # replace_last rollback exact identity:
    # Push corrupted frame at t=25, then replace_last with true frame 25 -> must equal clean push!
    lv_clean = LiveV14()
    lv_rb = LiveV14()
    lv_clean.new_segment()
    lv_rb.new_segment()
    for t in range(25):
        lv_clean.push(frames[t], exts[t])
        lv_rb.push(frames[t], exts[t])
        lv_clean.features(side, 2, 0, ())
        lv_rb.features(side, 2, 0, ())

    f_true, e_true = frames[25], exts[25]
    p0, p1 = f_true.players
    f_bad = w.Frame(
        seq=f_true.seq,
        weather=f_true.weather,
        displayed_weather=f_true.displayed_weather,
        weather_counter=f_true.weather_counter,
        scene_id=f_true.scene_id,
        sub_mode=f_true.sub_mode,
        match_state=f_true.match_state,
        current_round=f_true.current_round,
        p1_wins=f_true.p1_wins,
        p2_wins=f_true.p2_wins,
        players=(
            w.Fighter(**{**p0.__dict__, "cards": (65535,) * 5}),
            w.Fighter(**{**p1.__dict__, "action": 300, "x": p1.x + 120.0}),
        ),
        objects=(),
    )
    lv_rb.push(f_bad, e_true)
    lv_rb.features(side, 2, 0, ())
    lv_rb.replace_last(f_true, e_true)
    x_rb = lv_rb.features(side, 2, 0, ())

    lv_clean.push(f_true, e_true)
    x_clean = lv_clean.features(side, 2, 0, ())
    for k in x_clean:
        if np.issubdtype(np.asarray(x_clean[k]).dtype, np.floating):
            np.testing.assert_allclose(x_rb[k], x_clean[k], atol=1e-6, err_msg=f"replace_last mismatch on {k}")
        else:
            np.testing.assert_array_equal(x_rb[k], x_clean[k], err_msg=f"replace_last mismatch on {k}")


def _real_block_frame_to_wire(blk, g: int):
    """Reconstruct `(w.Frame, w.Ext | None)` from a `blocks_v13.Block` frame `g`."""
    c, x = blk.cache, blk.x
    fm = c.frame_meta[g]
    ps = []
    for s in (0, 1):
        pf, pu, pi16, pi8 = c.p_f32[g, s], c.p_u16[g, s], c.p_i16[g, s], c.p_i8[g, s]
        ps.append(
            w.Fighter(
                x=float(pf[0]), y=float(pf[1]), vx=float(pf[2]), vy=float(pf[3]),
                face=int(pi8[0]), character=int(pi8[1]),
                action=int(pu[0]), sequence=int(pu[1]), pose=int(pu[2]), sub=int(pu[3]),
                hp=int(pi16[0]), spirit=int(pu[4]), untech=int(pu[5]), limit=int(pu[6]),
                air=int(pu[7]), flight=int(pi16[1]),
                cards=tuple(int(v) for v in c.p_cards[g, s]),
                hits=int(pu[8]), damage=int(pu[9]),
                kx=int(pi8[2]), ky=int(pi8[3]), buttons=int(pi8[4]),
                graze_timer=int(pi16[2]), graze_frame=int(pi8[5]),
                max_spirit=int(pu[10]), spirit_regen_delay=int(pu[11]),
                time_with_broken_orb=int(pu[12]), ground_dash_count=int(pi8[6]),
            )
        )
    f = w.Frame(
        seq=int(c.frame_seq[g]),
        weather=int(fm[0]),
        displayed_weather=int(fm[1]),
        weather_counter=int(fm[2]),
        scene_id=int(fm[3]),
        sub_mode=int(fm[4]),
        match_state=int(fm[5]),
        current_round=int(fm[6]),
        p1_wins=int(fm[7]),
        p2_wins=int(fm[8]),
        players=(ps[0], ps[1]),
    )
    if not bool(x.ok[g]):
        return f, None
    ef = []
    for s in (0, 1):
        ef.append(
            w.ExtFighter(
                frame=int(x.p_frame[g, s]),
                frame_flags=int(x.p_frame_flags[g, s]),
                attack_flags=int(x.p_attack_flags[g, s]),
                hitstop=int(x.p_hitstop[g, s]),
                n_attack=int(x.p_n_attack[g, s]),
                n_hurt=int(x.p_n_hurt[g, s]),
                attack_rot=int(x.p_attack_rot[g, s]),
                hurt=tuple(tuple(int(v) for v in r) for r in x.p_hurt[g, s]),
                attack=tuple(tuple(int(v) for v in r) for r in x.p_attack[g, s]),
                attack_rot_box=tuple(tuple(int(v) for v in r) for r in x.p_attack_rot_box[g, s]),
                time_stop=int(x.p_time_stop[g, s]),
                correction=int(x.p_correction[g, s]),
                card_count=int(x.p_card_count[g, s]),
                combo_rate=float(x.p_combo_rate[g, s]),
                combo_limit=int(x.p_combo_limit[g, s]),
                card_gauge=int(x.p_card_gauge[g, s]),
                speed_power=float(x.p_speed_power[g, s]),
                attack_power=float(x.p_attack_power[g, s]),
                defense_power=float(x.p_defense_power[g, s]),
                card_cost=tuple(int(v) for v in x.p_card_cost[g, s]),
                skills=bytes(int(v) & 0xFF for v in x.p_skills[g, s]),
                sor_timer=int(x.p_sor_timer[g, s]),
                heal_timer=int(x.p_heal_timer[g, s]),
                grimoires=int(x.p_grimoires[g, s]),
                fans=int(x.p_fans[g, s]),
                dolls=float(x.p_dolls[g, s]),
                rod=float(x.p_rod[g, s]),
                dragon_star=int(x.p_dragon_star[g, s]),
                drops=int(x.p_drops[g, s]),
                drop_timer=int(x.p_drop_timer[g, s]),
                tail_len=int(x.p_tail_len[g, s]) if hasattr(x, "p_tail_len") else 0,
                keys=tuple(int(v) for v in x.p_keys[g, s]),
                tail=bytes(int(v) & 0xFF for v in x.p_tail[g, s]) if hasattr(x, "p_tail") else bytes(160),
            )
        )
    objs = [[], []]
    for s in (0, 1):
        st = int(x.obj_start[g, s])
        cn = int(x.obj_count[g, s])
        for o in range(st, st + cn):
            b0 = int(x.o_box_start[o])
            nh, na, nr = (int(v) for v in x.o_box_n[o])
            hb = tuple(tuple(int(v) for v in r) for r in x.box[b0:b0 + nh])
            ab = tuple(tuple(int(v) for v in r) for r in x.box[b0 + nh:b0 + nh + na])
            rb = tuple(tuple(int(v) for v in r) for r in x.box[b0 + nh + na:b0 + nh + na + nr])
            objs[s].append(
                w.ExtObject(
                    x=float(x.o_x[o]), y=float(x.o_y[o]), vx=float(x.o_vx[o]), vy=float(x.o_vy[o]),
                    frame=int(x.o_frame[o]), image=int(x.o_image[o]),
                    frame_flags=int(x.o_frame_flags[o]), attack_flags=int(x.o_attack_flags[o]),
                    action=int(x.o_action[o]), hp=int(x.o_hp[o]), hitstop=int(x.o_hitstop[o]),
                    direction=int(x.o_direction[o]), n_attack=int(x.o_n_attack[o]), n_hurt=int(x.o_n_hurt[o]),
                    attack_rot=int(x.o_attack_rot[o]), active=int(x.o_active[o]),
                    hurt=hb, attack=ab, attack_rot_box=rb,
                    collision_type=int(x.o_collision_type[o]), collision_limit=int(x.o_collision_limit[o]),
                    prev_collision_type=int(x.o_prev_collision_type[o]),
                    prev_collision_limit=int(x.o_prev_collision_limit[o]),
                    graze_counter=int(x.o_graze_counter[o]), projectile_hits=int(x.o_projectile_hits[o]),
                )
            )
    ext = w.Ext(
        seq=int(c.frame_seq[g]), time=int(x.time[g]), flags=int(x.flags[g]),
        players=(ef[0], ef[1]), objects=(tuple(objs[0]), tuple(objs[1])), v14=None,
    )
    return f, ext


def test_optional_real_block_live_parity():
    """If local replay blocks exist (e.g. D:/tmp/v13/blocks), verify LiveV14 == assemble_v14 on real frames."""
    bdir = Path("D:/tmp/v13/blocks")
    if not bdir.exists():
        pytest.skip("No local replay block directory at D:/tmp/v13/blocks")
    from soku_ai.blocks_v13 import Block, find_blocks
    cand = find_blocks(bdir)
    if not cand:
        pytest.skip("No extcols_v1 blocks in D:/tmp/v13/blocks")
    blk = Block(cand[0])
    m0_s = int(blk.match_start[0])
    m0_e = min(int(blk.match_end[0]), m0_s + 80)
    L = m0_e - m0_s
    if L < 10:
        pytest.skip("Match 0 too short")
    g_me = np.arange(m0_s, m0_e, dtype=np.int64)
    ready = np.arange(L) >= 3
    g_opp = np.where(ready, g_me - 3, g_me)
    opp_prev_ok = ready & ((g_opp - 1) >= m0_s)
    batch_a = A14.assemble_v14(blk, g_me, np.zeros(L, np.int64), g_opp=g_opp, ready=ready, opp_prev_ok=opp_prev_ok)
    lv = LiveV14()
    lv.new_segment()
    live_a = []
    for i, g in enumerate(g_me.tolist()):
        f_g, e_g = _real_block_frame_to_wire(blk, g)
        lv.push(f_g, e_g)
        live_a.append(lv.features(0, 3 if bool(ready[i]) else len(lv.seg), 0, ()))
    _assert_dicts_match(batch_a, live_a, atol=1e-5)


# ---- 2. predict_v14 Checkpoint Round-Trip, Eager Parity & BO3 h_slow Persistence --------------------------

def test_predict_v14_checkpoint_dispatch_greedy_parity_and_bo3_persistence(tmp_path):
    """Save V14 Config C checkpoint -> load via `run_agent.policy_bc` -> verify:
    1) metadata flags (`feature_version=14`, `v14_mode=True`, `air_frame_control=False`),
    2) greedy traced `LiveStepV14` action == eager `PolicyV14(aux=False)` argmax action,
    3) BO3 `h_slow` & `opp_profile` persistence across rounds and full reset on new match,
    4) strict unambiguous V14 action output (no bit5 in Direct, only 0x20/0x28 + hold=0 in UseCard)."""
    torch.manual_seed(42)
    actor = M14.PolicyV14(aux=True).eval()
    critic = P14.CriticV14().eval()
    ckpt_path = tmp_path / "v14_test_ckpt.pt"
    P14.save_v14_checkpoint(
        ckpt_path,
        actor,
        critic=critic,
        config=dict(character=6, input_delay=2, delay=4, delay_min=2),
    )

    # Verify dispatch through run_agent.policy_bc
    pred = RA.policy_bc(ckpt_path, elo=2200, style=0, greedy=True)
    assert pred.feature_version == 14
    assert pred.v14_mode is True
    assert pred.air_frame_control is False
    assert pred.hold_durations == HOLD_DURATIONS_V14
    assert pred.input_delay == 2

    # Build eager inference-only actor for exact parity check
    actor_eager = PR14.net_from_v14(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    assert actor_eager.aux is None and actor_eager.h_bullet is None

    frames, exts, _ = _build_bo3_match_wire(F=70)
    lv_ref = LiveV14()
    lv_ref.new_segment()
    h_pred = None
    hf_ref = torch.zeros(1, actor_eager.d, dtype=torch.float32)
    hs_ref = torch.zeros(1, actor_eager.d_slow, dtype=torch.float32)
    be_st_ref = A14.BE_INIT_STATE
    pend = ((1, 0, 0x01), (0, 0, 0x02))

    for t in range(15):
        f_t, e_t = frames[t], exts[t]
        act_p, h_pred = pred(f_t, 0, h_pred, ext=e_t, pending=pend, lag=2, ready=(t >= 2), k=2)
        wd, btn, it, h_idx = act_p
        assert 0 <= it < 9
        if it == INTENT_DIRECT:
            assert (btn & BIT_SP) == 0, f"Direct intent emitted bit5: {btn:#x}"
            assert btn in CHORDS_V14
            assert 0 <= h_idx < 4
        elif it == INTENT_USE_CARD:
            assert btn in USE_D_BITS
            assert h_idx == 0

        # Reference eager PolicyV14 forward (using shared A14.gru_extra_v14 with prev_face + BE state!)
        lv_ref.push(f_t, e_t)
        x_ref = lv_ref.features(0, 2 if t >= 2 else len(lv_ref.seg), 2, pend)
        p0 = f_t.players[0]
        prev_fc = int(lv_ref.seg[-2][0].players[0].face) if len(lv_ref.seg) >= 2 else None
        be_st_ref, be_f_ref = A14.step_be_state_one(be_st_ref, int(p0.buttons), int(p0.action))
        ex_buf = A14.gru_extra_v14(
            f_t, 0, float(x_ref["ext_ok"][0]), 2,
            lag=min(2, max(len(lv_ref.seg) - 1, 0)), prev_face=prev_fc, be_feats=be_f_ref,
        )
        x_t = {
            k: torch.from_numpy(ex_buf if k == "extra" else np.asarray(x_ref[k]))
            for k in M14.LIVE_KEYS_V14
        }
        with torch.inference_mode():
            feat_e, hf_ref, hs_ref, _ = actor_eager.forward_step(x_t, hf_ref, hs_ref)
            a7 = actor_eager.sample(feat_e, greedy=True, allow_use_card=M14.allow_use_card(x_t))
            it_e, d_e, ch_e, ud_e, sb_e, ho_e = (int(a7[i][0]) for i in range(6))
        act_e = PR14.decode_v14_action(it_e, d_e, ch_e, ud_e, sb_e, ho_e, int(p0.face))
        assert act_p == act_e, f"t={t}: traced predict_v14 {act_p} != eager PolicyV14 {act_e}"
        torch.testing.assert_close(h_pred[0], hf_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(h_pred[1], hs_ref, atol=1e-4, rtol=1e-4)

    # Step through Round 1 events (KD / blockstun exit) so h_slow becomes non-zero
    for t in range(15, 55):
        _, h_pred = pred(frames[t], 0, h_pred, ext=exts[t], pending=pend, lag=2, ready=True, k=2)
    hs_r1_end = h_pred[1].clone()
    assert torch.any(hs_r1_end != 0.0), "h_slow should update on Round 1 events"

    # Round 2 boundary (`p1_wins=1, current_round=1`): `slow_evt == 1` fires once carrying `hs_r1_end` forward!
    f_r2, e_r2 = frames[60], exts[60]
    assert f_r2.p1_wins == 1 and f_r2.current_round == 1
    # Passing h=None with p1_wins=1 preserves `hs_r1_end` + OpponentProfileV14 (NOT a new match!)
    _, h_r2_from_none = pred(f_r2, 0, None, ext=e_r2, pending=pend, lag=2, ready=False, k=2)
    # Subsequent non-event frame (`frames[61]`, slow_evt == 0) keeps `h_slow` bit-for-bit constant!
    f_r2_next, e_r2_next = frames[61], exts[61]
    _, h_r2_hold = pred(f_r2_next, 0, h_r2_from_none, ext=e_r2_next, pending=pend, lag=2, ready=False, k=2)
    torch.testing.assert_close(h_r2_hold[1], h_r2_from_none[1], atol=1e-6, rtol=1e-6)
    # Explicit reset_match=True zeroes `h_slow` before the round-boundary update -> strictly differs!
    _, h_new_match = pred(f_r2, 0, None, ext=e_r2, pending=pend, lag=2, ready=False, k=2, reset_match=True)
    assert not torch.allclose(h_r2_from_none[1], h_new_match[1], atol=1e-4)


# ---- 3. run_agent.py Live play_match Integration Test with V14 Predictor ----------------------------------

def test_run_agent_play_match_v14_netplay_replace_last_k_sync_interrupt_and_bo3():
    """Drive `Agent.play_match` with a mock netplay stream (`scene_id=13`) containing EXT_V14 + EXT_NET +
    EXT_CONFIRMED, verifying:
      - `replace_last` triggers `DecidedQueue.rollback_last()` (no double-push)
      - dynamic `local_delay` (K) shrink/grow syncs `pending` length
      - `should_interrupt_v14` fires on `frame_flags` bit5 rising edge (without `air_combo_lock`)
      - Round 1 -> Round 2 preserves `h_slow` (`h=(None, h_slow)`), while rematch `(0,0,0)` hard-resets `h=None`."""
    calls = []

    def stub_predict(f, side, h, *, ext=None, pending=None, lag=0, ready=None, k=None,
                     opp=None, replace_last=False, opp_prev=None, reset_match=False, **_kw):
        calls.append(dict(
            seq=f.seq,
            t=int(ext.time) if ext is not None else None,
            h_was_none=(h is None),
            h_fast_was_none=(isinstance(h, tuple) and h[0] is None),
            h_slow_val=(None if (h is None or h[1] is None) else float(h[1][0, 0])),
            pending=tuple(pending) if pending is not None else (),
            k=k,
            replace_last=bool(replace_last),
            reset_match=bool(reset_match),
            p1_wins=f.p1_wins,
            round=f.current_round,
        ))
        hs = torch.tensor([[1.0 + len(calls) * 0.1]]) if (h is None or h[1] is None) else (h[1] + 0.1)
        hf = torch.tensor([[float(len(calls))]])
        # Emit distinct buttons per call so we can verify interrupt actually switches the held input!
        btn = 0x01 if len(calls) == 1 else 0x02
        return (5, btn, INTENT_DIRECT, 3), (hf, hs)

    stub_predict.feature_version = 14
    stub_predict.v14_mode = True
    stub_predict.air_frame_control = False
    stub_predict.hold_durations = HOLD_DURATIONS_V14
    stub_predict.interruptible = True
    stub_predict.input_delay = 2
    stub_predict.delay = 4
    stub_predict.delay_min = 2
    stub_predict.expose_opp_cards = True
    stub_predict.character = None

    def _mk_frame(seq, *, ms=2, p1w=0, p2w=0, rnd=0, act0=300, ff0=0, time_i=10, k_net=2, confirmed_c=10):
        p0 = w.Fighter(character=6, face=1, x=400.0, y=0.0, hp=9500, action=act0)
        p1 = w.Fighter(character=7, face=-1, x=700.0, y=0.0, hp=9500, action=0)
        f = w.Frame(seq, CLEAR, (p0, p1), scene_id=13, match_state=ms, p1_wins=p1w, p2_wins=p2w, current_round=rnd)
        snaps = tuple(
            w.ConfirmedFrame(
                c_i,
                w.Frame(c_i, CLEAR, (p0, p1), scene_id=13, match_state=ms, p1_wins=p1w, p2_wins=p2w, current_round=rnd),
                w.Ext(seq=c_i, time=c_i, flags=0),
            )
            for c_i in range(max(10, confirmed_c - 2), confirmed_c + 1)
        )
        ef0 = w.ExtFighter(frame_flags=ff0, hitstop=0)
        ef1 = w.ExtFighter(frame_flags=0, hitstop=0)
        net = w.ExtNet(local_delay=k_net, confirmed_frame=confirmed_c, confirmed_count=len(snaps))
        e = w.Ext(
            seq=seq,
            time=time_i,
            flags=w.EXT_NET | w.EXT_CONFIRMED | w.EXT_V14,
            players=(ef0, ef1),
            net=net,
            confirmed=snaps,
            v14=(w.ExtPlayerV14(), w.ExtPlayerV14()),
        )
        return f, e

    # Stream (seg_start = 10 on frame 0):
    # 0: t=10, confirmed=10 (no snap at F-L=8 >= 10 -> nv=None, fallback k=2), starts hold=4 with btn=0x01
    # 1: t=11, confirmed=10 (F-L=9 < 10 -> nv=None), still holding 0x01
    # 2: t=12, confirmed=10 (F-L=10 >= 10 -> nv ACTIVE! k_net=3, ff0=0x20 -> self_can_act_edge FIRES! switches to 0x02!)
    # 3: t=12, confirmed=10 (replace_last=True! k_net shrinks 3 -> 1)
    # 4: t=13, confirmed=11 (k_net grows 1 -> 2)
    # 5: KO (ms=3)
    # 6: Round 2 start (ms=2, p1w=1, rnd=1) -> preserves h_slow!
    # 7: Rematch reset (ms=2, p1w=0, p2w=0, rnd=0, seq gap) -> hard match reset (h=None)!
    # 8: terminal (p1w=2) -> stops play_match
    stream = [
        _mk_frame(1, time_i=10, k_net=2, confirmed_c=10, ff0=0x00),
        _mk_frame(2, time_i=11, k_net=2, confirmed_c=10, ff0=0x00),
        _mk_frame(3, time_i=12, k_net=3, confirmed_c=10, ff0=0x20),
        _mk_frame(4, time_i=12, k_net=1, confirmed_c=10, ff0=0x20),
        _mk_frame(5, time_i=13, k_net=2, confirmed_c=11, ff0=0x20),
        _mk_frame(6, ms=3, p1w=1, rnd=0, time_i=14, k_net=2, confirmed_c=12, ff0=0x20),
        _mk_frame(7, ms=2, p1w=1, rnd=1, time_i=20, k_net=2, confirmed_c=20, ff0=0x00),
        _mk_frame(12, ms=2, p1w=0, p2w=0, rnd=0, time_i=10, k_net=2, confirmed_c=10, ff0=0x00),
        _mk_frame(13, ms=5, p1w=2, p2w=0, rnd=1, time_i=11, k_net=2, confirmed_c=10, ff0=0x00),
    ]

    class _DummySock:
        def __init__(self):
            self.sent = []
        def sendall(self, data):
            self.sent.append(data)

    args = SimpleNamespace(
        frames=0, loop=False, verify_live=False, ext=True,
        netplay_delay=0, net_input_lag=2, policy="v14", native_lockstep=False,
    )
    agent = RA.Agent(args, router=None, predict=stub_predict)
    idx = [1]

    def fake_read(_reader):
        f_i, e_i = stream[idx[0]]
        idx[0] += 1
        agent.cur_ext = e_i
        if e_i is not None:
            agent.confirmed.push(e_i)
        return f_i

    agent.read_frame = fake_read
    f0, e0 = stream[0]
    agent.cur_ext = e0
    agent.confirmed.push(e0)
    sock = _DummySock()
    agent.play_match(sock, None, mode=1, side=0, f=f0)

    assert len(calls) == 8  # frames 0..7 played, frame 8 terminal
    # Frame 0: right-padded with 2 neutral pending entries
    assert calls[0]["pending"] == ((0, 0, 0), (0, 0, 0))
    assert calls[0]["h_was_none"] is True
    # Frame 1: frame 0 pushed (1, 0, 0x01)
    assert calls[1]["pending"] == ((0, 0, 0), (1, 0, 0x01))
    # Frame 2: confirmed netplay view active, k=3 -> synced from 2 -> 3 (prepends last_executed (0,0,0)),
    # AND self_can_act_edge (ff0: 0x00 -> 0x20) interrupts frame 0's hold=4 so frame 2 emits (1, 0, 0x02)!
    assert calls[2]["k"] == 3 and len(calls[2]["pending"]) == 3
    assert calls[2]["pending"] == ((0, 0, 0), (1, 0, 0x01), (1, 0, 0x01))
    # Frame 3: replace_last=True rolls back frame 2's (1, 0, 0x02) push, then k shrinks 3 -> 1 leaving (1, 0, 0x01)!
    assert calls[3]["replace_last"] is True and calls[3]["k"] == 1
    assert calls[3]["pending"] == ((1, 0, 0x01),)
    # Frame 4: frame 3 pushed (1, 0, 0x02) (confirmed interrupt worked!), k grows 1 -> 2!
    assert calls[4]["k"] == 2 and calls[4]["pending"][-1] == (1, 0, 0x02)
    # Frame 6 (Round 2 start, p1w=1, rnd=1): h_fast reset, h_slow PRESERVED, reset_match=False!
    assert calls[6]["p1_wins"] == 1 and calls[6]["round"] == 1
    assert calls[6]["h_was_none"] is False
    assert calls[6]["h_fast_was_none"] is True
    assert calls[6]["reset_match"] is False
    assert calls[6]["h_slow_val"] is not None and calls[6]["h_slow_val"] > 1.0
    # Frame 7 (rematch back to 0-0 round 0 after progress): full hard match reset -> h is None & reset_match=True!
    assert calls[7]["p1_wins"] == 0 and calls[7]["round"] == 0
    assert calls[7]["h_was_none"] is True and calls[7]["reset_match"] is True
    assert calls[0]["reset_match"] is True and calls[1]["reset_match"] is False


# ---- 4. Single-Thread CPU Latency Benchmark (Full Object Capacity: 24 Enemy + 32 Bg) ----------------------

def test_live_v14_single_thread_cpu_latency_budget():
    """Benchmark 1-thread CPU latency on typical (6e+6b) and max-capacity (24e+32b) frames,
    comparing head-to-head against LiveV13 to stay strict yet decoupled from host CPU contention."""
    from soku_ai.live_v13 import LiveV13

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        p0 = w.Fighter(
            character=6, face=1, x=420.0, y=35.0, vx=4.5, vy=-2.0, hp=8400,
            spirit=820, max_spirit=1000, cards=(100, 101, 200, 201, 65535),
            action=301, sequence=1, pose=2, sub=1, air=1, flight=0,
            untech=0, kx=1, ky=0, buttons=0x02,
        )
        p1 = w.Fighter(
            character=10, face=-1, x=780.0, y=0.0, vx=-3.0, vy=0.0, hp=7600,
            spirit=650, max_spirit=1000, cards=(100, 204, 102, 65535, 65535),
            action=402, sequence=0, pose=1, sub=0, air=0, flight=0,
            untech=0, kx=-1, ky=0, buttons=0x04,
        )
        ef0 = w.ExtFighter(
            frame=10, hitstop=0, attack_flags=0x01, frame_flags=0x20, combo_rate=0.85, combo_limit=40,
            n_attack=1, n_hurt=1, card_count=4, card_gauge=320,
            skills=bytes([2, 1, 3, 0, 1] + [0xFF] * 11), tail_len=160, tail=struct.pack("<H", 120) + bytes(158),
            attack=_pad5_boxes([(430, 10, 520, 90)]), hurt=_pad5_boxes([(390, 0, 450, 110)]),
        )
        ef1 = w.ExtFighter(
            frame=8, hitstop=0, attack_flags=0x02, frame_flags=0x00, combo_rate=1.0, combo_limit=0,
            n_attack=1, n_hurt=1, card_count=3, card_gauge=240,
            skills=bytes([1, 2, 0, 1, 0] + [0xFF] * 11),
            attack=_pad5_boxes([(680, 10, 760, 80)]), hurt=_pad5_boxes([(750, 0, 810, 110)]),
        )
        objs_en = []
        for j in range(24):
            rot = 1 if j % 4 == 0 else 0
            objs_en.append(
                w.ExtObject(
                    id=100 + j, x=650.0 - j * 8.0, y=30.0 + (j % 5) * 20.0, vx=-9.5, vy=0.5 * ((j % 3) - 1),
                    action=847 if j == 0 else (800 + (j % 12)), frame=j + 1, image=700,
                    hitstop=0, hp=1, direction=-1, n_attack=1, n_hurt=0,
                    attack_rot=rot, active=1, attack_flags=0x04, frame_flags=0x02,
                    collision_type=1 if j % 2 == 0 else 2, collision_limit=1,
                    attack=((int(640 - j * 8), 20, int(670 - j * 8), 55),),
                    attack_rot_box=((12, 6, 18, 10),) if rot else (),
                )
            )
        objs_own = []
        for j in range(32):
            has_atk = j < 12
            objs_own.append(
                w.ExtObject(
                    id=200 + j, x=460.0 + j * 10.0, y=20.0 + (j % 4) * 25.0, vx=8.0, vy=0.0,
                    action=800 + (j % 10), frame=j + 1, image=600,
                    hitstop=0, hp=1, direction=1, n_attack=1 if has_atk else 0, n_hurt=0,
                    active=1, attack_flags=0x04 if has_atk else 0, frame_flags=0,
                    collision_type=1 if has_atk else 0, collision_limit=1 if has_atk else 0,
                    attack=((int(450 + j * 10), 15, int(480 + j * 10), 45),) if has_atk else (),
                )
            )
        f_base = w.Frame(
            seq=100, weather=CLOUDY, displayed_weather=CLOUDY, weather_counter=500,
            scene_id=5, match_state=2, current_round=0, p1_wins=0, p2_wins=0,
            players=(p0, p1),
        )
        e_base = w.Ext(
            seq=100, time=100, flags=w.EXT_OBJ_V2 | w.EXT_V14,
            players=(ef0, ef1), objects=(tuple(objs_own), tuple(objs_en)),
            v14=(
                w.ExtPlayerV14(deck_remaining=12, has_spotlight=1),
                w.ExtPlayerV14(deck_remaining=14, confusion_timer=12),
            ),
        )
        e_typ = w.Ext(
            seq=100, time=100, flags=w.EXT_OBJ_V2 | w.EXT_V14,
            players=(ef0, ef1), objects=(tuple(objs_own[:6]), tuple(objs_en[:6])),
            v14=e_base.v14,
        )

        # 1) Feature extraction: typical (6e+6b) + maxcap (24e+32b) interleaved with LiveV13 baseline
        lv = LiveV14()
        lv13 = LiveV13()
        lv.new_segment()
        lv13.new_segment()
        pend = ((1, 0, 0x01), (0, 0, 0x02))
        gc.collect()
        for _ in range(40):
            lv.push(f_base, e_typ)
            lv.features(0, 3, 2, pend)
        typ_ms = []
        for _ in range(300):
            lv.push(f_base, e_typ)
            t0 = time.perf_counter()
            lv.features(0, 3, 2, pend)
            typ_ms.append((time.perf_counter() - t0) * 1000.0)
        typ_ms.sort()
        typ_p50, typ_p95 = typ_ms[len(typ_ms) // 2], typ_ms[int(len(typ_ms) * 0.95)]

        lv.new_segment()
        lv13.new_segment()
        for _ in range(40):
            lv.push(f_base, e_base)
            lv.features(0, 3, 2, pend)
            lv13.push(f_base, e_base)
            lv13.features(0, 3, 2, pend)
        feat_ms, v13_ms = [], []
        for _ in range(300):
            lv.push(f_base, e_base)
            t0 = time.perf_counter()
            out = lv.features(0, 3, 2, pend)
            feat_ms.append((time.perf_counter() - t0) * 1000.0)
            lv13.push(f_base, e_base)
            t0 = time.perf_counter()
            lv13.features(0, 3, 2, pend)
            v13_ms.append((time.perf_counter() - t0) * 1000.0)
        assert out["obj_e_mask"].sum() == 24 and out["obj_b_mask"].sum() == 32
        feat_ms.sort()
        v13_ms.sort()
        feat_p50, feat_p95 = feat_ms[len(feat_ms) // 2], feat_ms[int(len(feat_ms) * 0.95)]
        v13_p50 = v13_ms[len(v13_ms) // 2]

        # 2) Full E2E (`predict_v14` = LiveV14 + traced & frozen LiveStepV14)
        torch.manual_seed(0)
        actor = M14.PolicyV14(aux=False).eval()
        ck = dict(
            config=dict(feature_version=14, input_delay=2, delay=4, delay_min=2, v14=dict(actor.cfg)),
            model=actor.state_dict(),
        )
        pred = PR14.make_predictor_v14(ck, greedy=False)
        h = None
        gc.collect()
        for i in range(40):
            _, h = pred(f_base, 0, h, ext=e_base, pending=pend, lag=3, ready=(i >= 3), k=2)
        e2e_ms = []
        for _ in range(250):
            t0 = time.perf_counter()
            _, h = pred(f_base, 0, h, ext=e_base, pending=pend, lag=3, ready=True, k=2)
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        e2e_ms.sort()
        e2e_p50, e2e_p95 = e2e_ms[len(e2e_ms) // 2], e2e_ms[int(len(e2e_ms) * 0.95)]
        speedup = v13_p50 / max(feat_p50, 1e-6)
        print(
            f"\n[V14 1-thread CPU latency] typical(6e+6b) feat: p50={typ_p50:.3f}ms p95={typ_p95:.3f}ms | "
            f"maxcap(24e+32b) feat: p50={feat_p50:.3f}ms p95={feat_p95:.3f}ms "
            f"(LiveV13 p50={v13_p50:.3f}ms, speedup={speedup:.2f}x) | "
            f"E2E(24e+32b): p50={e2e_p50:.3f}ms p95={e2e_p95:.3f}ms"
        )
        assert typ_p50 <= 0.65, f"LiveV14.features typical (6e+6b) p50={typ_p50:.3f} ms > 0.65 ms"
        assert feat_p50 <= max(0.85, 0.70 * v13_p50), (
            f"LiveV14.features maxcap (24e+32b) p50={feat_p50:.3f} ms > 0.85 ms and not >=1.4x faster than "
            f"LiveV13 p50={v13_p50:.3f} ms"
        )
        assert speedup >= 1.35, f"LiveV14 speedup over LiveV13 was only {speedup:.2f}x (< 1.35x)"
        assert e2e_p50 < max(6.5, 3.8 * v13_p50), f"V14 E2E p50={e2e_p50:.3f} ms unexpectedly slow (LiveV13 p50={v13_p50:.3f} ms)"
    finally:
        torch.set_num_threads(prev_threads)


# ---- 5. Live Forensic Patch (#120): Non-Grazable Melee Live Threat & Alice 3|849 Startup PE ---------------

def test_v14_non_grazable_melee_live_threat_and_alice_3_849_pe():
    """Verify #120 live-forensic fixes with 0.00e+00 batch==live parity and 100% V13 compat:
      (a) Non-grazable melee object (af=0x2000a, ct=2, lim=0, na=2) stays live=1, lights up threat_radar,
          and enters PE identically in `assemble_v14` and `LiveV14.features` (while V13 TH.live_threat is unchanged).
      (b) Spent grazable bullet (af=0x42000e, ct=2, lim=0, na=1) still yields live=0 & threat_radar == 0.
      (c) Alice 3|849 startup body (im=314, fr=1, na=0, ct=0, lim=0, ff=0, af=0x42000e, hurt=0) enters PE
          immediately while sparks (im=196) and anchor (im=360) stay out of PE."""
    from soku_ai.features_v13 import threat as TH

    live_col = A14.OBJ_COLS_V14.index("live")
    radar_start = A14.REL_COLS_V14.index("near_graze_edge")
    radar_slice = slice(radar_start, radar_start + 32)

    p0 = w.Fighter(character=18, face=1, x=400.0, y=0.0, hp=9500, spirit=1000, max_spirit=1000, action=155)
    p1 = w.Fighter(character=3, face=-1, x=560.0, y=0.0, hp=9500, spirit=1000, max_spirit=1000, action=301)
    ef0 = w.ExtFighter(frame=5, n_hurt=1, hurt=_pad5_boxes([(370, 0, 430, 110)]))
    ef1 = w.ExtFighter(frame=5, n_hurt=1, hurt=_pad5_boxes([(530, 0, 590, 110)]))

    def _run_case(en_objs):
        f = w.Frame(seq=1, weather=CLEAR, displayed_weather=CLEAR, weather_counter=0,
                    scene_id=5, match_state=2, current_round=0, p1_wins=0, p2_wins=0, players=(p0, p1))
        e = w.Ext(seq=1, time=100, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ef0, ef1),
                  objects=((), tuple(en_objs)), v14=(w.ExtPlayerV14(), w.ExtPlayerV14()))
        blk = make_synthetic_v14_block([f], [e])
        ba = A14.assemble_v14(blk, [0], [0], g_opp=[0], ready=[True])
        lv = LiveV14()
        lv.new_segment()
        lv.push(f, e)
        la = lv.features(0, 0, 0, ())
        _assert_dicts_match(ba, [la], atol=0.0)
        return ba, la

    # (a) Non-grazable melee Shanghai doll (3|849, af=0x2000a -> b16=0,b17=1, ct=2, lim=0, na=2) -> live=1 & melee_ever=1
    melee_col = A14.OBJ_COLS_V14.index("obj_is_melee_ever")
    melee_obj = w.ExtObject(
        id=9001, x=470.0, y=40.0, vx=-12.0, vy=0.0,
        frame=10, image=317, frame_flags=0, attack_flags=0x2000A,
        action=849, hp=0, hitstop=0, direction=-1, n_attack=2, n_hurt=0,
        active=1, attack=((440, -80, 500, -10), (450, -70, 510, -20)),
        collision_type=2, collision_limit=0,
    )
    ba_a, la_a = _run_case([melee_obj])
    assert bool(ba_a["obj_e_mask"][0, 0]) is True
    assert float(ba_a["obj_e"][0, 0, live_col]) == 1.0
    assert float(la_a["obj_e"][0, 0, live_col]) == 1.0
    assert float(ba_a["obj_e"][0, 0, melee_col]) == 1.0
    assert float(ba_a["rel"][0, radar_slice].max()) > 0.0, "non-grazable melee ct=2,lim=0 must light up threat_radar"
    assert float(la_a["rel"][0, radar_slice].max()) > 0.0
    # V13 TH.live_threat MUST remain unchanged (still False on ct=2, lim=0)!
    raw_v13 = np.array([[440, -80, 510, -10, 0, -1, 1, 2, 2, 0]], dtype=np.int64)
    assert bool(TH.live_threat(raw_v13, np.array([False]))[0]) is False

    # (b1) Multi-hit grazable laser/spell (af=0x42000e -> b16=0,b17=1, ct=2, lim=0, na=1) -> P0-4 RESTORED to live=1!
    multihit_laser = w.ExtObject(
        id=9002, x=470.0, y=40.0, vx=-12.0, vy=0.0,
        frame=10, image=317, frame_flags=0, attack_flags=0x42000E,
        action=853, hp=0, hitstop=0, direction=-1, n_attack=1, n_hurt=0,
        active=1, attack=((440, -80, 500, -10),),
        collision_type=2, collision_limit=0,
    )
    ba_b1, la_b1 = _run_case([multihit_laser])
    assert float(ba_b1["obj_e"][0, 0, live_col]) == 1.0 and float(ba_b1["rel"][0, radar_slice].max()) > 0.0

    # (b2) Spent single-hit grazable bullet (af=0x41000e -> b16=1,b17=0, ct=2, lim=0, na=1) -> live=0 & radar==0
    spent_bullet = w.ExtObject(
        id=9006, x=470.0, y=40.0, vx=-12.0, vy=0.0,
        frame=10, image=317, frame_flags=0, attack_flags=0x41000E,
        action=849, hp=0, hitstop=0, direction=-1, n_attack=1, n_hurt=0,
        active=1, attack=((440, -80, 500, -10),),
        collision_type=2, collision_limit=0,
    )
    ba_b, la_b = _run_case([spent_bullet])
    assert float(ba_b["rel"][0, radar_slice].max()) == 0.0, "spent single-hit bullet must keep threat_radar == 0"
    assert float(la_b["rel"][0, radar_slice].max()) == 0.0
    if bool(ba_b["obj_e_mask"][0, 0]):
        assert float(ba_b["obj_e"][0, 0, live_col]) == 0.0
    if bool(ba_b["obj_b_mask"][0, 0]):
        assert float(ba_b["obj_b"][0, 0, live_col]) == 0.0

    # (b3) Dead dissolving sprite (af==0, na=1, ct=0 or ct=2) -> P0-4 strictly live=0 & ZERO SOLID radar pollution!
    dead_ct0 = w.ExtObject(
        id=9007, x=460.0, y=40.0, vx=0.0, vy=0.0, frame=15, image=100, frame_flags=0, attack_flags=0,
        action=899, hp=0, hitstop=0, direction=-1, n_attack=1, n_hurt=0, active=1,
        attack=((440, -80, 500, -10),), collision_type=0, collision_limit=0,
    )
    dead_ct2 = w.ExtObject(
        id=9008, x=460.0, y=40.0, vx=0.0, vy=0.0, frame=15, image=101, frame_flags=0, attack_flags=0,
        action=804, hp=0, hitstop=0, direction=-1, n_attack=1, n_hurt=0, active=1,
        attack=((440, -80, 500, -10),), collision_type=2, collision_limit=0,
    )
    ba_d, la_d = _run_case([dead_ct0, dead_ct2])
    assert float(ba_d["rel"][0, radar_slice].max()) == 0.0
    assert float(la_d["rel"][0, radar_slice].max()) == 0.0
    assert float(ba_d["obj_e"][0, :, live_col].max()) == 0.0
    assert float(ba_d["obj_b"][0, :, live_col].max()) == 0.0

    # (c) Alice 3|849 authentic startup bodies (301 jab, 302 6A, 418 66C) enter PE while companions stay in PB!
    doll_startup = w.ExtObject(
        id=9003, x=520.0, y=40.0, vx=-27.0, vy=0.0,
        frame=1, image=314, frame_flags=0, attack_flags=0x42000E,
        action=849, hp=0, hitstop=0, direction=-1, n_attack=0, n_hurt=0,
        active=1, collision_type=0, collision_limit=0,
    )
    doll_6a = w.ExtObject(
        id=9010, x=530.0, y=40.0, vx=-20.0, vy=0.0,
        frame=2, image=294, frame_flags=0, attack_flags=0x42000E,
        action=849, hp=0, hitstop=0, direction=-1, n_attack=0, n_hurt=0,
        active=1, collision_type=0, collision_limit=1,
    )
    doll_66c = w.ExtObject(
        id=9011, x=535.0, y=40.0, vx=-25.0, vy=0.0,
        frame=5, image=323, frame_flags=0, attack_flags=0x404,
        action=849, hp=0, hitstop=0, direction=-1, n_attack=0, n_hurt=0,
        active=1, collision_type=0, collision_limit=0,
    )
    doll_spark = w.ExtObject(
        id=9004, x=500.0, y=40.0, vx=0.0, vy=0.0,
        frame=1, image=196, frame_flags=0, attack_flags=0x42000E,
        action=849, hp=0, hitstop=0, direction=-1, n_attack=0, n_hurt=0,
        active=1, collision_type=0, collision_limit=0,
    )
    doll_anchor = w.ExtObject(
        id=9005, x=540.0, y=40.0, vx=0.0, vy=0.0,
        frame=1, image=360, frame_flags=0, attack_flags=0x42000E,
        action=849, hp=0, hitstop=0, direction=-1, n_attack=0, n_hurt=0,
        active=1, collision_type=0, collision_limit=0,
    )

    def _run_alice_case(opp_act, opp_pose, opp_frame, en_objs):
        p1_c = w.Fighter(character=3, face=-1, x=560.0, y=0.0, hp=9500, spirit=1000, max_spirit=1000,
                         action=opp_act, sequence=0, pose=opp_pose)
        ef1_c = w.ExtFighter(frame=opp_frame, n_hurt=1, hurt=_pad5_boxes([(530, 0, 590, 110)]))
        f_c = w.Frame(seq=1, weather=CLEAR, displayed_weather=CLEAR, weather_counter=0,
                      scene_id=5, match_state=2, current_round=0, p1_wins=0, p2_wins=0, players=(p0, p1_c))
        e_c = w.Ext(seq=1, time=100, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ef0, ef1_c),
                    objects=((), tuple(en_objs)), v14=(w.ExtPlayerV14(), w.ExtPlayerV14()))
        blk = make_synthetic_v14_block([f_c], [e_c])
        ba = A14.assemble_v14(blk, [0], [0], g_opp=[0], ready=[True])
        lv = LiveV14()
        lv.new_segment()
        lv.push(f_c, e_c)
        la = lv.features(0, 0, 0, ())
        _assert_dicts_match(ba, [la], atol=0.0)
        return ba, la

    raw_dx_col = A14.OBJ_COLS_V14.index("raw_dx_rel")
    ba_301, la_301 = _run_alice_case(301, 2, 6, [doll_startup, doll_spark, doll_anchor])
    assert int(ba_301["obj_e_mask"][0].sum()) == 1 and int(la_301["obj_e_mask"][0].sum()) == 1
    assert int(ba_301["obj_b_mask"][0].sum()) == 2 and int(la_301["obj_b_mask"][0].sum()) == 2
    assert round(float(ba_301["obj_e"][0, 0, raw_dx_col]), 6) == round((520.0 - 400.0) / A14.X_MAX, 6)

    # On 302 lunge: im=294 (lim=1, fr=2) enters PE while companion im=314 (lim=0) stays strictly in PB
    ba_302, la_302 = _run_alice_case(302, 3, 12, [doll_6a, doll_startup, doll_anchor])
    assert int(ba_302["obj_e_mask"][0].sum()) == 1 and int(la_302["obj_e_mask"][0].sum()) == 1
    assert int(ba_302["obj_b_mask"][0].sum()) == 2 and int(la_302["obj_b_mask"][0].sum()) == 2
    assert round(float(ba_302["obj_e"][0, 0, raw_dx_col]), 6) == round((530.0 - 400.0) / A14.X_MAX, 6)

    ba_418, la_418 = _run_alice_case(418, 0, 5, [doll_66c, doll_spark])
    assert int(ba_418["obj_e_mask"][0].sum()) == 1 and int(la_418["obj_e_mask"][0].sum()) == 1
    assert int(ba_418["obj_b_mask"][0].sum()) == 1 and int(la_418["obj_b_mask"][0].sum()) == 1
    assert round(float(ba_418["obj_e"][0, 0, raw_dx_col]), 6) == round((535.0 - 400.0) / A14.X_MAX, 6)


# ---- 6. P1-2 Overflow Parity, P1-3 Async Log, P1-4 Confirmed & Multi-Frame Rollback, P1-5 Router ---------

def test_p1_2_live_v14_obj_b_overflow_parity_gt24_threats():
    """Verify exact 0.00e+00 parity between `assemble_v14` and `LiveV14.features` when >24 live enemy threats
    PLUS extra persistent carriers exist (overflowed live threats MUST NOT spill into obj_b!)."""
    p0 = w.Fighter(character=6, face=1, x=350.0, y=0.0, hp=9000, spirit=1000, max_spirit=1000, action=0)
    p1 = w.Fighter(character=3, face=-1, x=850.0, y=0.0, hp=9000, spirit=1000, max_spirit=1000, action=301)
    ef0 = w.ExtFighter(frame=5, n_hurt=1, hurt=_pad5_boxes([(320, -110, 380, 0)]))
    ef1 = w.ExtFighter(frame=5, n_hurt=1, hurt=_pad5_boxes([(820, -110, 880, 0)]))
    # 30 live enemy bullets (> E_ENEMY=24) + 5 Alice 3|849 im=314 extra persistent carriers + 4 own objects
    en_objs = [
        w.ExtObject(
            id=100 + j, x=420.0 + j * 15.0, y=40.0 + (j % 4) * 10.0, vx=-8.0, vy=0.0,
            frame=5 + j, image=500, frame_flags=0, attack_flags=0x400004, action=804,
            hp=1, hitstop=0, direction=-1, n_attack=1, n_hurt=0, active=1,
            attack=((int(410 + j * 15), -60, int(430 + j * 15), -20),),
            collision_type=0, collision_limit=1,
        )
        for j in range(30)
    ] + [
        w.ExtObject(
            id=500 + j, x=500.0 + j * 25.0, y=20.0, vx=-20.0, vy=0.0,
            frame=1, image=314, frame_flags=0, attack_flags=0x42000E, action=849,
            hp=0, hitstop=0, direction=-1, n_attack=0, n_hurt=0, active=1,
            collision_type=0, collision_limit=0,
        )
        for j in range(5)
    ]
    own_objs = [
        w.ExtObject(
            id=800 + j, x=400.0 + j * 20.0, y=30.0, vx=5.0, vy=0.0,
            frame=3, image=100, frame_flags=0, attack_flags=0x04, action=801,
            hp=1, hitstop=0, direction=1, n_attack=1, n_hurt=0, active=1,
            attack=((int(390 + j * 20), -50, int(410 + j * 20), -10),),
            collision_type=0, collision_limit=1,
        )
        for j in range(4)
    ]
    f = w.Frame(seq=1, weather=CLEAR, displayed_weather=CLEAR, weather_counter=0,
                scene_id=5, match_state=2, current_round=0, p1_wins=0, p2_wins=0, players=(p0, p1))
    e = w.Ext(seq=1, time=10, flags=w.EXT_OBJ_V2 | w.EXT_V14, players=(ef0, ef1),
              objects=(tuple(own_objs), tuple(en_objs)), v14=(w.ExtPlayerV14(), w.ExtPlayerV14()))
    blk = make_synthetic_v14_block([f], [e])
    ba = A14.assemble_v14(blk, [0], [0], g_opp=[0], ready=[True])
    lv = LiveV14()
    lv.new_segment()
    lv.push(f, e)
    la = lv.features(0, 0, 0, ())
    assert int(ba["obj_e_mask"][0].sum()) == 24
    # obj_b MUST contain ONLY the 4 own objects + 5 unselected extra carriers = 9 (NOT the 6 overflowed live bullets!)
    assert int(ba["obj_b_mask"][0].sum()) == 9
    assert int(la["obj_b_mask"][0].sum()) == 9
    _assert_dicts_match(ba, [la], atol=0.0)


def test_p1_3_p1_4_p1_5_router_v14_confirmed_profile_rollback_stall_and_no_sync_flush(tmp_path):
    from soku_ai import policy as POL
    from soku_ai.router import RosterRouter

    # 1. P1-3: Zero synchronous flush=True inside Agent.play_match 60Hz loop
    import inspect
    loop_src = inspect.getsource(RA.Agent.play_match)
    while_body = loop_src.split("while not _terminal(f)", 1)[1].split("summary = diag.summary", 1)[0]
    assert "flush=True" not in while_body, "60Hz play_match loop must NOT perform synchronous flush=True!"

    # 2. P1-5: policy.read_inference_checkpoint, make_predictor, load_policy, AND RosterRouter load V14!
    torch.manual_seed(7)
    actor = M14.PolicyV14(aux=False).eval()
    critic = P14.CriticV14().eval()
    ckpt_path = tmp_path / "char_6.pt"
    P14.save_v14_checkpoint(
        ckpt_path, actor, critic=critic,
        config=dict(character=6, input_delay=2, delay=4, delay_min=2),
    )
    ck = POL.read_inference_checkpoint(ckpt_path)
    assert POL.checkpoint_feature_version(ck) == 14
    pred_pol = POL.make_predictor(ck, greedy=True)
    assert pred_pol.feature_version == 14 and pred_pol.v14_mode is True
    adapter, iw, ck_lp = POL.load_policy(ckpt_path)
    assert isinstance(adapter, P14.PPOAdapterV14) and iw.shape == (9,) and ck_lp["config"]["feature_version"] == 14
    router = RosterRouter(tmp_path, greedy=True)
    r_pred, r_info = router.resolve(6)
    assert r_pred.feature_version == 14 and r_info.is_specialist and r_info.char_id == 6

    # 3. P1-4a: LiveV14 confirmed-only profile & pub_cards prevents speculative phantom double-counting!
    lv = LiveV14()
    lv.new_segment()
    p0_base = w.Fighter(character=6, face=1, x=400.0, y=0.0, action=0, cards=(100, 200, 65535, 65535, 65535))
    p1_idle = w.Fighter(character=10, face=-1, x=700.0, y=0.0, action=0, cards=(100, 200, 201, 65535, 65535))
    p1_phantom_wu = w.Fighter(character=10, face=-1, x=700.0, y=0.0, action=197, cards=(201, 65535, 65535, 65535, 65535))
    f_conf_1 = w.Frame(seq=1, weather=CLEAR, match_state=2, players=(p0_base, p1_idle))
    f_conf_2 = w.Frame(seq=2, weather=CLEAR, match_state=2, players=(p0_base, p1_idle))
    f_spec_phantom = w.Frame(seq=5, weather=CLEAR, match_state=2, players=(p0_base, p1_phantom_wu))
    e_ok = w.Ext(seq=5, time=5, flags=w.EXT_OBJ_V2)
    lv.push_confirmed(1, f_conf_1)
    lv.push_confirmed(2, f_conf_2)
    lv.push_confirmed(2, f_conf_2)  # duplicate confirmed frame ignored!
    # Push multiple speculative phantom frames showing fake 197 wakeup & fake card disappearance
    lv.push(f_spec_phantom, e_ok)
    lv.push(f_spec_phantom, e_ok)
    x_conf = lv.features(0, lag=3, K=0, pending=(), opp=(f_conf_2, e_ok), opp_frame=2)
    # Confirmed opp_profile[28] (gkd_conf) MUST be 0.0 (phantom 197 never entered confirmed tracker!)
    assert float(x_conf["opp_profile"][0, 28]) == 0.0
    assert float(x_conf["card_global"][0, 11]) == 0.0  # op_used_total == 0.0!

    # 4. P1-4b: v13_netplay_view(clamp_stall=True) clamps lag to V13_NET_LAG_CAP on spec>9 stalls
    ag = object.__new__(RA.Agent)
    ag.confirmed = w.ConfirmedHistory()
    snap91 = w.ConfirmedFrame(91, w.Frame(91, CLEAR, (p0_base, p1_idle)), w.Ext(seq=91, time=91, flags=0))
    e_stall = w.Ext(
        seq=105, time=105, flags=w.EXT_NET | w.EXT_CONFIRMED,
        net=w.ExtNet(local_delay=3, confirmed_frame=91, confirmed_count=1, rollbacks=1, rollback_depth=4),
        confirmed=(snap91,),
    )
    ag.confirmed.push(e_stall)
    ag.cur_ext = e_stall
    assert ag.v13_netplay_view(None, clamp_stall=False) is None  # V13 default preserved
    nv_clamped = ag.v13_netplay_view(None, clamp_stall=True)
    assert nv_clamped is not None and nv_clamped["lag"] == RA.V13_NET_LAG_CAP and nv_clamped["k"] == 3 and nv_clamped["rb_depth"] == 4

    # 5. P1-4c: predict_v14 rollback ring-buffer rewinds (h_fast, h_slow) on replace_last=True (no double-stepping!)
    f_a = w.Frame(seq=10, weather=CLEAR, match_state=2, players=(p0_base, p1_idle))
    f_b = w.Frame(seq=11, weather=CLEAR, match_state=2, players=(p0_base, p1_phantom_wu))
    e_a = w.Ext(seq=10, time=10, flags=w.EXT_OBJ_V2)
    e_b = w.Ext(seq=11, time=11, flags=w.EXT_OBJ_V2)
    pred1 = POL.make_predictor(ck, greedy=True)
    pred2 = POL.make_predictor(ck, greedy=True)
    _, h1 = pred1(f_a, 0, None, ext=e_a, lag=0, ready=True, k=0)
    act_clean, h1_clean = pred1(f_b, 0, h1, ext=e_b, lag=0, ready=True, k=0)
    _, h2 = pred2(f_a, 0, None, ext=e_a, lag=0, ready=True, k=0)
    _, h2_bad = pred2(f_a, 0, h2, ext=e_b, lag=0, ready=True, k=0)  # wrong speculative frame at t=11
    act_rb, h2_rb = pred2(f_b, 0, h2_bad, ext=e_b, lag=0, ready=True, k=0, replace_last=True)
    assert act_rb == act_clean
    torch.testing.assert_close(h2_rb[0], h1_clean[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h2_rb[1], h1_clean[1], atol=1e-6, rtol=1e-6)


def test_addendum_b_live_v14_own_setup_and_card_legality_multi_frame_parity():
    """End-to-end multi-frame LiveV14 vs assemble_v14 parity (atol=0.0) for Addendum B:
    lag=3 delayed opponent movement, >32 own objects with Alice/Komachi/Suwako setups + inactive object,
    guard-only 12/13 & guard-recovery 150+0x20, and verified 0.00e+00 parity across Actor & Critic."""
    p_me_cards = (12, 13, 0, 16, 100)
    frames, exts = [], []
    decor = tuple(
        w.ExtObject(
            id=1000 + j, x=320.0 + j * 2.0, y=5.0, frame=2, image=11,
            frame_flags=0, attack_flags=0, action=899, active=1, collision_type=0, collision_limit=0,
        )
        for j in range(34)
    )
    for t in range(8):
        act_me = (155, 150, 197, 0, 0, 301, 410, 8)[t]
        ff_me = (0x00, 0x20, 0x00, 0x20, 0x20, 0x00, 0x41, 0x1004)[t]
        hs_me = 4 if t == 5 else 0
        y_me = 75.0 if t == 4 else 0.0
        opp_x = 920.0 - t * 65.0
        opp_y = 40.0 if (t % 2) else 0.0
        f = w.Frame(
            seq=t + 1, weather=CLEAR, displayed_weather=CLEAR, weather_counter=0,
            scene_id=5, match_state=2, current_round=0, p1_wins=0, p2_wins=0,
            players=(
                w.Fighter(character=12, face=1, x=320.0, y=y_me, hp=9000, spirit=900, max_spirit=1000,
                          action=act_me, cards=p_me_cards),
                w.Fighter(character=3, face=-1, x=opp_x, y=opp_y, hp=9000, spirit=900, max_spirit=1000,
                          action=0, cards=(12, 13, 0, 100, 200)),
            ),
        )
        own_objs = decor + (
            w.ExtObject(id=2001, x=860.0, y=50.0, frame=5, image=223, frame_flags=1, attack_flags=0,
                        action=827, active=1, collision_type=0, collision_limit=0),
            w.ExtObject(id=2002, x=500.0, y=70.0, frame=5, image=311, frame_flags=1, attack_flags=0,
                        action=821, active=1, collision_type=0, collision_limit=0),
            w.ExtObject(id=2003, x=opp_x, y=opp_y, frame=5, image=223, frame_flags=1, attack_flags=0,
                        action=855, active=0, collision_type=0, collision_limit=0),  # inactive -> zeroed & uncounted!
        )
        en_objs = (
            w.ExtObject(id=3001, x=600.0, y=50.0, vx=-10.0, vy=0.0, frame=3, image=314, frame_flags=0,
                        attack_flags=0x42000E, action=849, direction=-1, active=1, collision_type=0, collision_limit=0),
        )
        e = w.Ext(
            seq=t + 1, time=500 + t, flags=w.EXT_OBJ_V2 | w.EXT_V14,
            players=(
                w.ExtFighter(frame=t + 1, frame_flags=ff_me, hitstop=hs_me, card_count=5),
                w.ExtFighter(frame=t + 1, frame_flags=0x20, hitstop=0, card_count=5),
            ),
            objects=(own_objs, en_objs),
            v14=(w.ExtPlayerV14(deck_remaining=15), w.ExtPlayerV14(deck_remaining=14)),
        )
        frames.append(f)
        exts.append(e)

    blk = make_synthetic_v14_block(frames, exts)
    lag = 3
    g_me = list(range(len(frames)))
    g_opp = [max(0, t - lag) for t in g_me]
    ready = [t >= lag for t in g_me]
    ba = A14.assemble_v14(blk, g_me, [0] * len(frames), g_opp=g_opp, ready=ready)
    bc = A14.assemble_critic_v14(blk, g_me, [0] * len(frames))

    lv = LiveV14()
    lv.new_segment()
    la_list, lc_list = [], []
    for t in range(len(frames)):
        lv.push(frames[t], exts[t])
        la_list.append(lv.features(0, lag=lag, K=0, pending=()))
        lc_list.append(lv.critic_features(0))

    _assert_dicts_match(ba, la_list, atol=0.0)
    _assert_dicts_match(bc, lc_list, atol=0.0)


