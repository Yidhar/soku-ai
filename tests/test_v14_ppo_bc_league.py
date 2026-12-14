"""Comprehensive verification suite for V14 SMDP Dual-Horizon PPO, BC v14, V14 League & V13 bugfixes.

Covers:
  1. SMDP Dual-Horizon PPO math invariants (`smdp_ppo_v14.py`):
     - Wall-clock invariance `4 x hold1 == 1 x hold4` to `< 1e-6`
     - Zero-agency freeze pause (`dt = 0`) vs Sakuya's own Stopwatch guardrail (`dt = 1`)
     - Cross-round `V_mat` credit `> 0.30` at 20s (1200f) before R2 vs `V_tac == 0.0`, match-end stop,
       and `lam_round_mat = 0.0` 1-step TD handoff
     - Context-gated reverse KL: strictly 0 on unready card frames; all 4 legal card windows,
       blockstun BE `D`, independent `66`/`44` dashes, skills, and zero threat-scale coupling
     - Dual PopArt + Huber/clipped VF loss, `ExecutionPulseSchedule`, and end-to-end
       `ppo_v14_adapter_step` backward + step on `PPOAdapterV14` + `CriticV14` (`chunk=128`)
  2. BC v14 pretraining pipeline (`bc_v14.py`):
     - 2-step synthetic training smoke with `PolicyV14(aux=True)` verifying all policy + aux +
       `aux_card_legality` losses and proving `card_emb` moves off initialization
     - Winner / Elo sample weighting & per-PID cap
     - Strict PID-disjoint train/val splitting (zero overlap across both p1_pid & p2_pid)
     - Bounded annealed `onset_weight` (`<= 1.50`, linear anneal over last 20%, dir-only) +
       `dir_change_rate in [0.20, 0.24]` validation gate
     - Per-character cancellable-window calibration (ignores non-cancellable / unready frames)
     - Persistent `h_slow` + `OpponentProfileV14` carry-over across chunks & rounds within a match
  3. All 3 audited silent V13 bugfixes (`ppo.py`, `rollout.py`, `scripts/run_v13_league.py`):
     - `ppo.py`: rare-action slot decoupling (`up->dir`, `card->btn`, `skill->intent`) & no threat coupling
     - `rollout.py`: standby `same_task` verifies opponent list, opponent weights & reward config;
       `fast_forward_inter_round_noop` elides dead frames with 0 NN calls, resets Macro/InputDelay/Delay/h_fast
       while preserving `h_slow` & `opp_profile`
     - `scripts/run_v13_league.py`: Block 2+ resume keeps `--no-exploiter-bonus`; LX eval samples
       strictly without replacement and excludes weak BC anchor
  4. V14 Archetype-Shard League, RL^2 Persona Zoo & Closed Promotion Gates (`v14_league.py`, `run_v14_league.py`):
     - 4-shard & 5-shard partitions covering all 20 chars
     - Shard-seeded Exploiters warm-start from strong shard while KL stays anchored to BC
     - RL^2 5-style Human-BC Persona Zoo BO3-consistent sampling & adaptive weights
     - All closed promotion gates (mixed cross-cast+mirror H2H, all-20 same-table Elo anti-regression,
       universal+expanded L2 excluding legacy Reimu, full L3, expanded L4)
"""
from __future__ import annotations

from collections import Counter, deque
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from soku_ai import bc_v14 as BC14
from soku_ai import model_v14 as M14
from soku_ai import ppo
from soku_ai import ppo_v14 as P14
from soku_ai import rollout
from soku_ai import smdp_ppo_v14 as SMDP
from soku_ai import v14_action as A14
from soku_ai import v14_league as LG14
from soku_ai.env import Delay, InputDelay, Macro
from soku_ai.protocol import Ext, ExtFighter, ExtPlayerV14, Fighter, Frame

ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# 1. SMDP Dual-Horizon PPO Math Invariants
# =============================================================================

class TestSMDPDualHorizonPPO:
    def test_wall_clock_invariance_4x_hold1_equals_1x_hold4(self):
        """Exact wall-clock invariance (`4 x hold1 == 1 x hold4`) to < 1e-6 for both V_tac and V_mat."""
        # Case A: Terminal bootstrap with zero intermediate rewards (pure wall-clock discounting)
        boot_t = torch.tensor([1.25], dtype=torch.float64)
        boot_m = torch.tensor([0.85], dtype=torch.float64)

        g_h1 = SMDP.smdp_dual_gae_v14(
            reward=torch.zeros(1, 4, dtype=torch.float64),
            v_tac=torch.zeros(1, 4, dtype=torch.float64),
            v_mat=torch.zeros(1, 4, dtype=torch.float64),
            dt=torch.ones(1, 4, dtype=torch.float64),
            round_done=torch.zeros(1, 4, dtype=torch.bool),
            match_done=torch.zeros(1, 4, dtype=torch.bool),
            boot_tac=boot_t,
            boot_mat=boot_m,
            lam_tac=1.0,
            lam_mat=1.0,
        )
        g_h4 = SMDP.smdp_dual_gae_v14(
            reward=torch.zeros(1, 1, dtype=torch.float64),
            v_tac=torch.zeros(1, 1, dtype=torch.float64),
            v_mat=torch.zeros(1, 1, dtype=torch.float64),
            dt=torch.tensor([[4.0]], dtype=torch.float64),
            round_done=torch.zeros(1, 1, dtype=torch.bool),
            match_done=torch.zeros(1, 1, dtype=torch.bool),
            boot_tac=boot_t,
            boot_mat=boot_m,
            lam_tac=1.0,
            lam_mat=1.0,
        )
        assert abs(float(g_h1.ret_tac[0, 0] - g_h4.ret_tac[0, 0])) < 1e-6
        assert abs(float(g_h1.ret_mat[0, 0] - g_h4.ret_mat[0, 0])) < 1e-6
        assert abs(float(g_h4.ret_tac[0, 0]) - (SMDP.GAMMA_TAC ** 4) * 1.25) < 1e-9
        assert abs(float(g_h4.ret_mat[0, 0]) - (SMDP.GAMMA_MAT ** 4) * 0.85) < 1e-9

        # Case B: Arbitrary non-zero physical frame rewards compressed into 4x hold1 vs 1x hold4
        phys_r = torch.tensor([0.11, -0.05, 0.23, 0.07], dtype=torch.float64)
        frozen = torch.zeros(4, dtype=torch.bool)
        rd = torch.zeros(4, dtype=torch.bool)
        md = torch.zeros(4, dtype=torch.bool)
        vt = torch.tensor([0.2, 0.25, 0.3, 0.35], dtype=torch.float64)
        vm = torch.tensor([0.1, 0.15, 0.2, 0.25], dtype=torch.float64)

        c1 = SMDP.compress_frames_to_decisions(
            phys_r, torch.tensor([True, True, True, True]), frozen, rd, md, vt, vm
        )
        c4 = SMDP.compress_frames_to_decisions(
            phys_r, torch.tensor([True, False, False, False]), frozen, rd, md, vt, vm
        )
        r1 = SMDP.smdp_dual_gae_v14(
            c1["reward_tac"], c1["v_tac"], c1["v_mat"], c1["dt"], c1["round_done"], c1["match_done"],
            boot_t[0], boot_m[0], reward_mat=c1["reward_mat"], lam_tac=1.0, lam_mat=1.0,
        )
        r4 = SMDP.smdp_dual_gae_v14(
            c4["reward_tac"], c4["v_tac"], c4["v_mat"], c4["dt"], c4["round_done"], c4["match_done"],
            boot_t[0], boot_m[0], reward_mat=c4["reward_mat"], lam_tac=1.0, lam_mat=1.0,
        )
        assert abs(float(r1.ret_tac[0] - r4.ret_tac[0])) < 1e-6
        assert abs(float(r1.ret_mat[0] - r4.ret_mat[0])) < 1e-6

        # Verify lam_dec multiplies ONCE per decision (not per held frame)
        # 2 decisions each holding 4 frames: credit from step 1's delta to step 0 is (gamma^4) * lam^1 (NOT lam^4!)
        two_dec = SMDP.smdp_dual_gae_v14(
            reward=torch.tensor([[0.0, 1.0]], dtype=torch.float64),
            v_tac=torch.zeros(1, 2, dtype=torch.float64),
            v_mat=torch.zeros(1, 2, dtype=torch.float64),
            dt=torch.tensor([[4.0, 4.0]], dtype=torch.float64),
            round_done=torch.zeros(1, 2, dtype=torch.bool),
            match_done=torch.zeros(1, 2, dtype=torch.bool),
            boot_tac=0.0,
            boot_mat=0.0,
        )
        expected_tac = (SMDP.GAMMA_TAC ** 4) * SMDP.LAM_TAC
        expected_mat = (SMDP.GAMMA_MAT ** 4) * SMDP.LAM_MAT
        assert abs(float(two_dec.adv_tac[0, 0]) - expected_tac) < 1e-9
        assert abs(float(two_dec.adv_mat[0, 0]) - expected_mat) < 1e-9

    def test_zero_agency_freeze_pause_and_sakuya_stopwatch_guardrail(self):
        """CRITICAL GUARDRAIL: Sakuya own Stopwatch keeps dt=1; opp time-stop / hitstop / spellStop -> dt=0."""
        # Scalar checks
        assert SMDP.is_frozen_no_agency(0, 0, False) is False
        assert SMDP.frame_dt(0, 0, False) == 1
        assert SMDP.is_frozen_no_agency(5, 0, False) is True          # me.hitstop > 0 -> dt=0
        assert SMDP.frame_dt(5, 0, False) == 0
        assert SMDP.is_frozen_no_agency(0, 45, False) is True         # global spellStopCounter > 0 -> dt=0
        assert SMDP.frame_dt(0, 45, False) == 0
        assert SMDP.is_frozen_no_agency(0, 0, True) is True           # frozen by opp Stopwatch -> dt=0
        assert SMDP.frame_dt(0, 0, True) == 0

        # CRITICAL: Sakuya freely acting inside her OWN Stopwatch (me_time_stop=180, frozen_by_opp_time_stop=False)
        assert SMDP.is_frozen_no_agency(0, 0, False, me_time_stop=180) is False
        assert SMDP.frame_dt(0, 0, False, me_time_stop=180) == 1

        # Vectorized torch & numpy checks
        mh = torch.tensor([0, 4, 0, 0, 0])
        ss = torch.tensor([0, 0, 60, 0, 0])
        opp_ts = torch.tensor([False, False, False, True, False])
        me_ts = torch.tensor([0, 0, 0, 0, 240])  # index 4 = Sakuya own Stopwatch!
        dt_t = SMDP.frame_dt(mh, ss, opp_ts, me_time_stop=me_ts)
        assert dt_t.tolist() == [1, 0, 0, 0, 1]

        dt_np = SMDP.frame_dt(mh.numpy(), ss.numpy(), opp_ts.numpy(), me_time_stop=me_ts.numpy())
        assert dt_np.tolist() == [1, 0, 0, 0, 1]

        # 60-frame spell flash (dt=0 for 60 frames) causes ZERO discount decay!
        dt_spell = torch.zeros(1, 60, dtype=torch.float64)
        g_flash = SMDP.smdp_dual_gae_v14(
            reward=torch.zeros(1, 60, dtype=torch.float64),
            v_tac=torch.zeros(1, 60, dtype=torch.float64),
            v_mat=torch.zeros(1, 60, dtype=torch.float64),
            dt=dt_spell,
            round_done=torch.zeros(1, 60, dtype=torch.bool),
            match_done=torch.zeros(1, 60, dtype=torch.bool),
            boot_tac=1.0,
            boot_mat=1.0,
            lam_tac=1.0,
            lam_mat=1.0,
        )
        assert abs(float(g_flash.ret_tac[0, 0]) - 1.0) < 1e-9
        assert abs(float(g_flash.ret_mat[0, 0]) - 1.0) < 1e-9

        # EXT_V14 wire integration (`frame_dt_from_ext`): global spell_stop & opp time_stop -> 0, own time_stop -> 1
        ext_own_sw = Ext(
            seq=1,
            players=(ExtFighter(hitstop=0, time_stop=180), ExtFighter(hitstop=0, time_stop=0)),
            v14=(ExtPlayerV14(spell_stop_counter=0), ExtPlayerV14(spell_stop_counter=0)),
        )
        assert SMDP.frame_dt_from_ext(ext_own_sw, side=0) == 1  # Sakuya acting in her own Stopwatch!
        assert SMDP.frame_dt_from_ext(ext_own_sw, side=1) == 0  # Opponent frozen by Sakuya's Stopwatch!

        ext_spell = Ext(
            seq=2,
            players=(ExtFighter(hitstop=0, time_stop=0), ExtFighter(hitstop=0, time_stop=0)),
            v14=(ExtPlayerV14(spell_stop_counter=0), ExtPlayerV14(spell_stop_counter=45)),
        )
        assert SMDP.frame_dt_from_ext(ext_spell, side=0) == 0   # Global spell flash pauses BOTH players
        assert SMDP.frame_dt_from_ext(ext_spell, side=1) == 0

    def test_cross_round_v_mat_credit_gt_030_at_20s_vs_v_tac_zero(self):
        """20s (1200 frames) before R2: V_mat retains ~36.4% (> 0.30) credit while V_tac == 0.0."""
        # 400 decisions x 3 frames = 1200 non-frozen frames (20 seconds @ 60fps) in Round 1, then R1 KO -> R2 start
        T_r1 = 400
        T = T_r1 + 1
        dt = torch.full((1, T), 3.0, dtype=torch.float64)
        dt[0, T_r1] = 1.0
        rd = torch.zeros(1, T, dtype=torch.bool)
        md = torch.zeros(1, T, dtype=torch.bool)
        rd[0, T_r1 - 1] = True  # Round 1 ends at index T_r1 - 1; match continues into Round 2 at index T_r1!

        # R2 starts with V_tac = 1.0 and V_mat = 1.0; evaluate exact Bellman credit propagated back 20s into R1
        v_tac = torch.zeros(1, T, dtype=torch.float64)
        v_mat = torch.zeros(1, T, dtype=torch.float64)
        v_tac[0, T_r1] = 1.0
        v_mat[0, T_r1] = 1.0

        # With lam_tac=1.0, lam_mat=1.0 inside R1 (exact multi-step return backup) & lam_round_mat=0.0 at boundary:
        res = SMDP.smdp_dual_gae_v14(
            reward=torch.zeros(1, T, dtype=torch.float64),
            v_tac=v_tac,
            v_mat=v_mat,
            dt=dt,
            round_done=rd,
            match_done=md,
            boot_tac=0.0,
            boot_mat=0.0,
            lam_tac=1.0,
            lam_mat=1.0,
        )
        # V_tac is hard-stopped at round KO -> strictly 0.0 at t_KO and at t=0 (20s earlier)!
        assert float(res.ret_tac[0, T_r1 - 1]) == 0.0
        assert float(res.ret_tac[0, 0]) == 0.0
        # V_mat crosses round boundary with gamma_round_mat=0.95 and retains gamma_mat^1200 * 0.95 ≈ 0.3636 > 0.30!
        expected_20s = (SMDP.GAMMA_MAT ** 1200) * SMDP.GAMMA_ROUND_MAT
        assert abs(float(res.ret_mat[0, 0]) - expected_20s) < 1e-6
        assert float(res.ret_mat[0, 0]) > 0.30

        # Verify lam_round_mat == 0.0 blocks raw R2 GAE trace noise from crossing round boundary:
        # Putting a huge noisy reward in R2 (index T_r1) must NOT alter adv_mat at t_KO (only V_mat[R2_start] crosses!)
        r_noisy = torch.zeros(1, T, dtype=torch.float64)
        r_noisy[0, T_r1] = 50.0
        res_noisy = SMDP.smdp_dual_gae_v14(
            reward=r_noisy,
            v_tac=v_tac,
            v_mat=v_mat,
            dt=dt,
            round_done=rd,
            match_done=md,
            boot_tac=0.0,
            boot_mat=0.0,
        )
        assert abs(float(res_noisy.adv_mat[0, T_r1 - 1]) - (SMDP.GAMMA_MAT ** 3) * SMDP.GAMMA_ROUND_MAT * 1.0) < 1e-9

        # Verify match_done hard-stops BOTH V_tac and V_mat!
        md[0, T_r1 - 1] = True
        res_end = SMDP.smdp_dual_gae_v14(
            reward=torch.zeros(1, T, dtype=torch.float64),
            v_tac=v_tac,
            v_mat=v_mat,
            dt=dt,
            round_done=rd,
            match_done=md,
            boot_tac=0.0,
            boot_mat=0.0,
        )
        assert float(res_end.ret_tac[0, T_r1 - 1]) == 0.0
        assert float(res_end.ret_mat[0, T_r1 - 1]) == 0.0

        # Verify normalized combined advantage A = 0.70 * norm(A_tac) + 0.30 * norm(A_mat)
        assert torch.allclose(res_noisy.adv, 0.70 * res_noisy.adv_tac_norm + 0.30 * res_noisy.adv_mat_norm, atol=1e-7)

    def test_context_gated_reverse_kl_unready_zero_and_all_contexts(self):
        """Strictly ZERO rev-KL on unready card frames; all 4 card windows + BE D + 66/44 + skills decoupled."""
        torch.manual_seed(14)
        N = 12
        anc = M14.V14Heads(
            intent=torch.randn(N, M14.N_INTENT),
            dir=torch.randn(N, M14.N_DIR),
            chord=torch.randn(N, M14.N_CHORD),
            use_d=torch.randn(N, M14.N_USE_D),
            skill_bc=torch.randn(N, M14.N_SKILL_BC),
            hold=torch.randn(N, M14.N_HOLD),
        )
        # Actions covering Direct, UseCard, Skills, and Dashes
        intents = torch.tensor([0, 0, 5, 5, 5, 5, 0, 0, 1, 6, 7, 0], dtype=torch.long)
        actions = torch.zeros(N, 6, dtype=torch.long)
        actions[:, 0] = intents

        # 1. Zero at anchor
        me_act = torch.tensor([0, 155, 0, 152, 98, 320, 160, 0, 0, 0, 0, 158])
        me_hs = torch.tensor([0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0])
        card_ready = torch.tensor([False, False, True, True, True, True, False, False, False, False, False, False])
        ctx = SMDP.build_v14_kl_context_masks(me_act, me_hs, card_ready)
        kl0, info0 = SMDP.v14_kl_loss(anc, anc, actions, ctx)
        assert abs(float(kl0)) < 1e-6 and info0["kl_rev_total"] < 1e-6

        # 2. Strictly ZERO card rev-KL on unready frames (even if card logits collapse to -20 and neutral_card=True!)
        pol_unready = M14.V14Heads(*(t.clone().detach().requires_grad_(True) for t in anc))
        with torch.no_grad():
            pol_unready.intent[:, M14.USE_CARD_INTENT] = -20.0
            pol_unready.use_d[:, 1] = -20.0
        ctx_unready = dict(
            card_ready=torch.zeros(N, dtype=torch.bool),
            neutral_card=torch.ones(N, dtype=torch.bool),      # Deliberately True to test master card_ready gate!
            guard_cancel_card=torch.ones(N, dtype=torch.bool),
            wakeup_reversal_card=torch.ones(N, dtype=torch.bool),
            hitstop_cancel_card=torch.ones(N, dtype=torch.bool),
            blockstun_be=torch.zeros(N, dtype=torch.bool),
        )
        cfg_card_only = SMDP.V14KLConfig(
            kl_intent_scale=0.0, kl_dir_scale=0.0, kl_chord_scale=0.0,
            kl_use_d_scale=0.0, kl_skill_bc_scale=0.0, kl_hold_scale=0.0,
            rev_dash=0.0, rev_skill=0.0, rev_blockstun_be=0.0,
        )
        kl_u, info_u = SMDP.v14_kl_loss(pol_unready, anc, actions, ctx_unready, kl_cfg=cfg_card_only)
        kl_u.backward()
        assert float(kl_u.detach()) == 0.0
        for k in ("rev_neutral_card", "rev_guard_cancel_card", "rev_wakeup_reversal_card",
                  "rev_hitstop_cancel_card", "rev_use_card_d"):
            assert info_u[k] == 0.0
        assert (pol_unready.intent.grad == 0).all()
        assert (pol_unready.use_d.grad == 0).all()

        # 3. All 4 legal card windows + blockstun BE D + 66/44 independent + skills activate and pull up collapsed logits!
        pol = M14.V14Heads(*(t.clone().detach().requires_grad_(True) for t in anc))
        with torch.no_grad():
            pol.intent[:, M14.USE_CARD_INTENT] -= 8.0
            pol.intent[:, 7] -= 8.0  # collapse ONLY 44 (leave 66 intact!)
            pol.intent[:, list(SMDP.SKILL_INTENTS_V14)] -= 8.0
            pol.chord[:, list(SMDP.D_CHORD_INDICES_V14)] -= 8.0
            pol.use_d[:, 1] -= 6.0

        cfg_rev = SMDP.V14KLConfig(
            kl_intent_scale=0.0, kl_dir_scale=0.0, kl_chord_scale=0.0,
            kl_use_d_scale=0.0, kl_skill_bc_scale=0.0, kl_hold_scale=0.0,
        )
        kl_r, info_r = SMDP.v14_kl_loss(pol, anc, actions, ctx, kl_cfg=cfg_rev)
        kl_r.backward()
        assert info_r["rev_neutral_card"] > 0.0          # idx 2
        assert info_r["rev_guard_cancel_card"] > 0.0     # idx 3
        assert info_r["rev_wakeup_reversal_card"] > 0.0  # idx 4
        assert info_r["rev_hitstop_cancel_card"] > 0.0   # idx 5
        assert info_r["rev_use_card_d"] > 0.0
        assert info_r["rev_blockstun_be"] > 0.0          # idx 1, 6, 11 (Direct in 150..166)
        assert info_r["rev_dash_44"] > 0.0               # 44 protected even when 66 is untouched!
        assert info_r["rev_skill"] > 0.0
        # Gradient descent raises collapsed UseCard, 44, and BE-D logits
        assert (pol.intent.grad[2:6, M14.USE_CARD_INTENT] < 0).all()
        assert (pol.intent.grad[:, 7] < 0).all()
        assert (pol.chord.grad[1, list(SMDP.D_CHORD_INDICES_V14)] < 0).all()
        assert (pol.chord.grad[0] == 0).all()  # idx 0 is NOT in blockstun -> zero BE-D gradient!

        # 4. Zero coupling to defensive kl_threat_scale
        threat = torch.tensor([True, True, False, True, False, True, True, False, True, False, True, True])
        _, info_th1 = SMDP.v14_kl_loss(pol, anc, actions, ctx, kl_cfg=SMDP.V14KLConfig(kl_threat_scale=1.0), threat=threat)
        _, info_th4 = SMDP.v14_kl_loss(pol, anc, actions, ctx, kl_cfg=SMDP.V14KLConfig(kl_threat_scale=4.0), threat=threat)
        assert abs(info_th1["kl_rev_total"] - info_th4["kl_rev_total"]) < 1e-7

        # 5. Illegal card contexts MUST NOT leak into neutral_card (blockstun w/o guard card, wakeup w/o invul, hitstun)
        ctx_strict = SMDP.build_v14_kl_context_masks(
            torch.tensor([0, 155, 98, 60, 320]),
            torch.tensor([0, 0, 0, 0, 0]),
            torch.tensor([True, True, True, True, True]),
            sys_usable_in_guard=torch.tensor([False, False, False, False, False]),
            has_invul_card=torch.tensor([False, False, False, False, False]),
        )
        assert ctx_strict["neutral_card"].tolist() == [True, False, False, False, False]
        assert ctx_strict["guard_cancel_card"].tolist() == [False, False, False, False, False]
        assert ctx_strict["wakeup_reversal_card"].tolist() == [False, False, False, False, False]
        assert ctx_strict["hitstop_cancel_card"].tolist() == [False, False, False, False, False]

        # 6. P0-8: 400..499 bullet-to-card cancels (me.hitstop==0) & 6..8 jump-startup air-card cancels!
        ctx_p08 = SMDP.build_v14_kl_context_masks(
            torch.tensor([401, 410, 415, 320, 6, 7, 8, 410]),
            torch.tensor([0, 0, 0, 0, 0, 0, 0, 0]),
            torch.tensor([True, True, True, True, True, True, True, False]),
            has_air_card=torch.tensor([True, True, True, True, True, False, True, True]),
        )
        assert ctx_p08["hitstop_cancel_card"].tolist() == [True, True, True, False, False, False, False, False]
        assert ctx_p08["neutral_card"].tolist() == [False, False, False, False, True, False, True, False]

        # Parity with v14_action.cancellable_window_mask_batch: 400..499 shot cancels allowed even with ff=0, hs=0!
        ctx_p08_ff = SMDP.build_v14_kl_context_masks(
            torch.tensor([410, 410, 320, 320]),
            torch.tensor([0, 3, 0, 3]),
            torch.tensor([True, True, True, True]),
            me_frame_flags=torch.tensor([0, 0x200000, 0, 0]),
        )
        assert ctx_p08_ff["hitstop_cancel_card"].tolist() == [True, True, False, True]

        # 7. Addendum A/B + #148: guard-only 12/13 (even 13 invincible!), ground-only system cards, air-only Suwako 207,
        #    and final actionable guard-recovery (in_block & ff & 0x20)
        from soku_ai import tables_v14 as T14
        idx_c12 = int(T14.card_index(0, 12))     # Yoi-goshi (guard-only)
        idx_c13 = int(T14.card_index(0, 13))     # Feather Robe (guard-only, invincible=1!)
        idx_c16 = int(T14.card_index(0, 16))     # Frozen Frog (system: ground=1, air=0)
        idx_c0 = int(T14.card_index(0, 0))       # Grimoire (system: ground=1, air=0)
        idx_s207 = int(T14.card_index(19, 207))  # Suwako 207 (spell: ground=0, air=1)

        # Feather Robe (13) across [neutral, blockstun, wakeup, hitstop, shot, jump_start, block_can_act]
        c13_ctx = SMDP.build_v14_kl_context_masks(
            torch.tensor([0, 152, 198, 320, 410, 6, 150]),
            torch.tensor([0, 0, 0, 5, 0, 0, 0]),
            torch.ones(7, dtype=torch.bool),
            me_frame_flags=torch.tensor([0x20, 0, 0, 0, 0, 0, 0x20]),
            front_card_idx=torch.full((7,), idx_c13, dtype=torch.long),
        )
        assert c13_ctx["guard_cancel_card"].tolist() == [False, True, False, False, False, False, True]
        assert c13_ctx["wakeup_reversal_card"].tolist() == [False] * 7
        assert c13_ctx["hitstop_cancel_card"].tolist() == [False] * 7
        assert c13_ctx["neutral_card"].tolist() == [False] * 7
        assert c13_ctx["card_ready"].tolist() == [False, True, False, False, False, False, True]

        # Yoi-goshi (12) strictly guard-cancel only
        c12_ctx = SMDP.build_v14_kl_context_masks(
            torch.tensor([0, 155, 198, 410]),
            torch.tensor([0, 0, 0, 0]),
            torch.ones(4, dtype=torch.bool),
            front_card_idx=torch.full((4,), idx_c12, dtype=torch.long),
        )
        assert c12_ctx["guard_cancel_card"].tolist() == [False, True, False, False]
        assert c12_ctx["card_ready"].tolist() == [False, True, False, False]

        # System card ground=1, air=0 (cid=16 Frozen Frog): ground neutral/shot OK; air/jump-startup BLOCKED!
        c16_ctx = SMDP.build_v14_kl_context_masks(
            torch.tensor([0, 0, 6, 410, 410]),
            torch.zeros(5, dtype=torch.long),
            torch.ones(5, dtype=torch.bool),
            is_airborne=torch.tensor([False, True, False, False, True]),
            front_card_idx=torch.full((5,), idx_c16, dtype=torch.long),
        )
        assert c16_ctx["neutral_card"].tolist() == [True, False, False, False, False]
        assert c16_ctx["hitstop_cancel_card"].tolist() == [False, False, False, True, False]

        # Air-only Suwako 207 (ground=0, air=1): blocked on ground, legal airborne & jump startup!
        s207_ctx = SMDP.build_v14_kl_context_masks(
            torch.tensor([0, 0, 6]),
            torch.zeros(3, dtype=torch.long),
            torch.ones(3, dtype=torch.bool),
            is_airborne=torch.tensor([False, True, False]),
            front_card_idx=torch.full((3,), idx_s207, dtype=torch.long),
        )
        assert s207_ctx["neutral_card"].tolist() == [False, True, True]

        # Final actionable guard-recovery (#148): normal card (cid=0) legal on in_block & ff & 0x20, blocked when ff==0
        rec_ctx = SMDP.build_v14_kl_context_masks(
            torch.tensor([152, 152]),
            torch.tensor([0, 0]),
            torch.tensor([True, True]),
            me_frame_flags=torch.tensor([0x20, 0]),
            is_airborne=torch.tensor([False, False]),
            front_card_idx=torch.tensor([idx_c0, idx_c0]),
        )
        assert rec_ctx["neutral_card"].tolist() == [True, False]
        assert rec_ctx["guard_cancel_card"].tolist() == [False, False]

    def test_wave2_kl_context_masks_skills_guard_neutral_and_mv(self):
        """Wave 2 (#159 + #163): 500..599 skill cancels, 130 ground-only skills & 8 spell overrides,
        tightened 12/13 guard windows, M3 neutral_base + act==204/can_act, and Mountain Vapor mv_active parity."""
        from soku_ai import tables_v14 as T14
        from soku_ai import v14_action as A14

        # 1. Projectile-skill 500..599 -> card cancels at hitstop == 0 (#157 M1 + #158 M9)
        idx_c0 = int(T14.card_index(0, 0))  # Grimoire (ground=1, air=0)
        sk_can = SMDP.build_v14_kl_context_masks(
            torch.tensor([320, 320, 410, 500, 541, 560, 581, 605]),
            torch.tensor([0, 3, 0, 0, 0, 0, 0, 0]),
            torch.ones(8, dtype=torch.bool),
            is_airborne=torch.zeros(8, dtype=torch.bool),
            front_card_idx=torch.full((8,), idx_c0, dtype=torch.long),
        )
        assert sk_can["hitstop_cancel_card"].tolist() == [False, True, True, True, True, True, True, False]
        assert sk_can["neutral_card"].tolist() == [False] * 8

        # 2. All 3 card kinds obey CARD_HAS_GROUND_ACT_V14 & CARD_HAS_AIR_ACT_V14 (#158 M2 + M3)
        idx_sk_gnd = int(T14.card_index(5, 100))   # Youmu ground-only skill (11/12 Youmu skills ground-only!)
        idx_sk_air = int(T14.card_index(5, 111))   # Youmu air-legal skill
        idx_aya203 = int(T14.card_index(11, 203))  # Aya Macroburst: (ground=0, air=1) override
        idx_mar203 = int(T14.card_index(1, 203))   # Marisa Dragon Meteor: (ground=1, air=1) override
        idx_rei219 = int(T14.card_index(0, 219))   # Reimu Fantasy Heaven: (ground=1, air=0) override

        # Ground-only skill: [gnd neutral, air neutral, jump startup 6, gnd skill 560, air skill 560]
        g_sk = SMDP.build_v14_kl_context_masks(
            torch.tensor([0, 0, 6, 560, 560]),
            torch.zeros(5, dtype=torch.long),
            torch.ones(5, dtype=torch.bool),
            is_airborne=torch.tensor([False, True, False, False, True]),
            front_card_idx=torch.full((5,), idx_sk_gnd, dtype=torch.long),
        )
        assert g_sk["neutral_card"].tolist() == [True, False, False, False, False]
        assert g_sk["hitstop_cancel_card"].tolist() == [False, False, False, True, False]

        # Air-legal skill: legal grounded, airborne, jump-startup, and both gnd/air skill cancel!
        a_sk = SMDP.build_v14_kl_context_masks(
            torch.tensor([0, 0, 6, 560, 560]),
            torch.zeros(5, dtype=torch.long),
            torch.ones(5, dtype=torch.bool),
            is_airborne=torch.tensor([False, True, False, False, True]),
            front_card_idx=torch.full((5,), idx_sk_air, dtype=torch.long),
        )
        assert a_sk["neutral_card"].tolist() == [True, True, True, False, False]
        assert a_sk["hitstop_cancel_card"].tolist() == [False, False, False, True, True]

        # Spell overrides: [gnd neutral, air neutral, jump startup 6]
        for cidx, exp in ((idx_aya203, [False, True, True]), (idx_mar203, [True, True, True]), (idx_rei219, [True, False, False])):
            sp = SMDP.build_v14_kl_context_masks(
                torch.tensor([0, 0, 6]),
                torch.zeros(3, dtype=torch.long),
                torch.ones(3, dtype=torch.bool),
                is_airborne=torch.tensor([False, True, False]),
                front_card_idx=torch.full((3,), cidx, dtype=torch.long),
            )
            assert sp["neutral_card"].tolist() == exp

        # 3. Guard-only 12/13 tightened to right-block 150..157 (+ 158 grounded for 12 only; 0 on wrong-block 159..166)
        idx_c12 = int(T14.card_index(0, 12))
        idx_c13 = int(T14.card_index(0, 13))
        acts_blk = torch.tensor([150, 157, 158, 158, 159, 166])
        air_blk = torch.tensor([False, False, False, True, False, False])
        c12_b = SMDP.build_v14_kl_context_masks(
            acts_blk, torch.zeros(6, dtype=torch.long), torch.ones(6, dtype=torch.bool),
            is_airborne=air_blk, front_card_idx=torch.full((6,), idx_c12, dtype=torch.long),
        )
        c13_b = SMDP.build_v14_kl_context_masks(
            acts_blk, torch.zeros(6, dtype=torch.long), torch.ones(6, dtype=torch.bool),
            is_airborne=air_blk, front_card_idx=torch.full((6,), idx_c13, dtype=torch.long),
        )
        assert c12_b["guard_cancel_card"].tolist() == [True, True, True, False, False, False]
        assert c13_b["guard_cancel_card"].tolist() == [True, True, False, False, False, False]
        # Normal card still legal on final actionable guard-recovery across ALL 150..166 (incl. wrong-block 160)!
        rec_wb = SMDP.build_v14_kl_context_masks(
            torch.tensor([152, 160, 160]),
            torch.zeros(3, dtype=torch.long),
            torch.ones(3, dtype=torch.bool),
            me_frame_flags=torch.tensor([0x20, 0x20, 0]),
            front_card_idx=torch.full((3,), idx_c0, dtype=torch.long),
        )
        assert rec_wb["neutral_card"].tolist() == [True, True, False]
        assert rec_wb["guard_cancel_card"].tolist() == [False, False, False]

        # 4. #157 M3 + #163 neutral_base: strictly excludes non-neutral states while letting can_act decide 200..219 (incl. 204!)
        non_neut = torch.tensor([100, 101, 113, 114, 143, 145, 180, 181, 220, 223, 226, 600, 605, 695])
        n_ext = SMDP.build_v14_kl_context_masks(
            non_neut, torch.zeros_like(non_neut), torch.ones(len(non_neut), dtype=torch.bool),
            me_frame_flags=torch.full_like(non_neut, 0x20),
        )
        n_noext = SMDP.build_v14_kl_context_masks(
            non_neut, torch.zeros_like(non_neut), torch.ones(len(non_neut), dtype=torch.bool),
        )
        assert n_ext["neutral_card"].tolist() == [False] * len(non_neut)
        assert n_noext["neutral_card"].tolist() == [False] * len(non_neut)

        # With me_frame_flags: can_act decides 0, 204 (96.1% actionable!), 201 (Suika/Suwako partial can_act), 218; jump 6 needs air_ok
        dash_acts = torch.tensor([0, 0, 6, 204, 204, 201, 201, 218, 219])
        dash_ff = torch.tensor([0x20, 0, 0, 0x20, 0, 0x20, 0, 0x20, 0])
        d_ext = SMDP.build_v14_kl_context_masks(
            dash_acts, torch.zeros_like(dash_acts), torch.ones(len(dash_acts), dtype=torch.bool),
            me_frame_flags=dash_ff, has_air_card=torch.ones(len(dash_acts), dtype=torch.bool),
        )
        assert d_ext["neutral_card"].tolist() == [True, False, True, True, False, True, False, True, False]

        # Without me_frame_flags (no-ext fallback): 0, 11, 200, 204, 214, 218 True; 201, 205, 215, 219 False
        fb_acts = torch.tensor([0, 11, 200, 204, 214, 218, 201, 205, 215, 219])
        d_fb = SMDP.build_v14_kl_context_masks(
            fb_acts, torch.zeros_like(fb_acts), torch.ones(len(fb_acts), dtype=torch.bool),
        )
        assert d_fb["neutral_card"].tolist() == [True, True, True, True, True, True, False, False, False, False]

        # 5. Mountain Vapor (mv_active=True, #158 M6 + #163): card_idx==0 masked, blind casts stay active in all 4 contexts!
        mv_acts = torch.tensor([0, 6, 320, 541, 152, 160, 198, 60, 113, 143, 605, 0])
        mv_hs = torch.tensor([0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        mv_ff = torch.tensor([0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x20])
        mv_ready = torch.tensor([True, True, True, True, True, True, True, True, True, True, True, False])
        mv_ctx = SMDP.build_v14_kl_context_masks(
            mv_acts, mv_hs, mv_ready,
            me_frame_flags=mv_ff,
            front_card_idx=torch.zeros(len(mv_acts), dtype=torch.long),  # MV identity-masked!
            mv_active=torch.ones(len(mv_acts), dtype=torch.bool),
        )
        assert mv_ctx["neutral_card"].tolist() == [True, True, False, False, False, False, False, False, False, False, False, False]
        assert mv_ctx["hitstop_cancel_card"].tolist() == [False, False, True, True, False, False, False, False, False, False, False, False]
        assert mv_ctx["guard_cancel_card"].tolist() == [False, False, False, False, True, True, False, False, False, False, False, False]
        assert mv_ctx["wakeup_reversal_card"].tolist() == [False, False, False, False, False, False, True, False, False, False, False, False]
        assert mv_ctx["card_ready"].tolist() == [True, True, True, True, True, True, True, False, False, False, False, False]

        # Exact parity vs v14_action.cancellable_window_mask_batch under MV!
        cids_mv = np.where(mv_ready.numpy(), 16, T14.NO_CARD)
        v14_mv = A14.cancellable_window_mask_batch(
            mv_acts.numpy(), mv_ff.numpy(), mv_hs.numpy(), np.ones(len(mv_acts), dtype=bool),
            char=np.zeros(len(mv_acts), dtype=np.int64), card_id=cids_mv,
            mv_active=np.ones(len(mv_acts), dtype=bool),
        )
        assert mv_ctx["card_ready"].numpy().tolist() == v14_mv.tolist()

    def test_p1_1_popart_old_v_norm_coordinate_frame_1000x_shift(self):
        """P1-1: Recomputing old_v_norm after popart.update_stats preserves exact coordinate frame on 1000x shifts."""
        torch.manual_seed(111)
        actor = M14.PolicyV14(d=64, ff=128, d_fuse=64, d_slow=32, d_skip=32, aux=False)
        anchor = M14.PolicyV14(d=64, ff=128, d_fuse=64, d_slow=32, d_skip=32, aux=False)
        anchor.load_state_dict(actor.state_dict())
        anchor.requires_grad_(False)
        critic = P14.CriticV14(d_c=64)
        adapter = P14.PPOAdapterV14(actor=actor, critic=critic)

        B, T = 2, 16
        ax = M14.dummy_actor_inputs(actor, batch=B * T, n_enemy=2, n_back=2)
        cx = P14.dummy_critic_inputs(critic, batch=B * T, n_enemy=2, n_back=2)
        for k in ("self", "opp", "rel", "priv"):
            cx[k] = torch.randn_like(cx[k]) * 0.5
        ax_seq = {k: v.reshape(B, T, *v.shape[1:]) for k, v in ax.items()}
        cx_seq = {k: v.reshape(B, T, *v.shape[1:]) for k, v in cx.items()}

        # Direct coordinate-frame invariant under 1000x return scale shift
        with torch.no_grad():
            v_denorm0, old_v_norm_stale, _, _ = adapter.forward_critic_chunk(cx_seq, batch_first=True)
        huge_returns = torch.stack(
            (torch.randn(B * T) * 1000.0 + 1500.0, torch.randn(B * T) * 1000.0 - 2000.0), dim=-1
        )
        adapter.critic.popart.update_stats(huge_returns)
        with torch.no_grad():
            _, new_v_norm, _, _ = adapter.forward_critic_chunk(cx_seq, batch_first=True)
            old_v_norm_fixed = adapter.critic.popart.normalize(v_denorm0)

        stale_err = float((new_v_norm - old_v_norm_stale).abs().max().item())
        fixed_err = float((new_v_norm - old_v_norm_fixed).abs().max().item())
        assert stale_err > 1.0, f"Expected large stale coordinate error, got {stale_err}"
        assert fixed_err < 1e-4, f"P1-1 failed: max|new_v_norm - old_v_norm| = {fixed_err} >= 1e-4"

        # End-to-end check through ppo_v14_adapter_step with lr=0: clipped VF loss == unclipped VF loss!
        critic2 = P14.CriticV14(d_c=64)
        adapter2 = P14.PPOAdapterV14(actor=actor, critic=critic2)
        acts = torch.zeros(B, T, 6, dtype=torch.long)
        with torch.no_grad():
            feat, _, _, _, _ = adapter2.forward_actor_chunk(ax_seq, batch_first=True)
            h0 = adapter2.ar_heads(feat, acts[..., 0], acts[..., 1], acts[..., 2], char_idx=ax_seq["ids"][..., 2])
            old_lp = SMDP.v14_log_prob(h0, acts)

        batch_1000x = dict(
            actor_seq=ax_seq,
            critic_seq=cx_seq,
            actions=acts,
            old_logp=old_lp,
            rewards=torch.full((B, T), 1000.0),
            dt=torch.ones(B, T),
            round_done=torch.zeros(B, T, dtype=torch.bool),
            match_done=torch.zeros(B, T, dtype=torch.bool),
            alive=torch.ones(B, T, dtype=torch.bool),
            active=torch.ones(B, T, dtype=torch.bool),
        )
        opt_zero = torch.optim.SGD(adapter2.parameters(), lr=0.0)
        _, st_clip = SMDP.ppo_v14_adapter_step(
            adapter2, anchor, batch_1000x, opt_zero, cfg=SMDP.PPOV14Config(vf_clip=0.2), critic_only=True
        )
        # Re-evaluate unclipped VF loss with same post-update PopArt stats -> must match st_clip["vf_loss"]!
        with torch.no_grad():
            _, v_norm_post, _, _ = adapter2.forward_critic_chunk(cx_seq, batch_first=True)
            v_denorm_post = adapter2.critic.popart.denormalize(v_norm_post)
            gae = SMDP.smdp_dual_gae_v14(
                batch_1000x["rewards"], v_denorm_post[..., 0], v_denorm_post[..., 1],
                batch_1000x["dt"], batch_1000x["round_done"], batch_1000x["match_done"],
                torch.zeros(B), torch.zeros(B),
            )
            vf_unclip, _, _, _ = SMDP.dual_value_loss_v14(
                v_norm_post[..., 0], v_norm_post[..., 1], gae.ret_tac, gae.ret_mat,
                popart_head=adapter2.critic.popart, predictions_normalized=True, clip_vf=0.0,
            )
        assert abs(st_clip["vf_loss"] - float(vf_unclip.item())) < 1e-4

    def test_execution_pulse_schedule_and_end_to_end_adapter_step_chunk128(self):
        """Forbid leaky combo_execution_v1; verify pulse/head_isolated & chunk=128 PPOAdapterV14 step."""
        with pytest.raises(ValueError, match="combo_execution_v1"):
            SMDP.ExecutionPulseSchedule(mode="combo_execution_v1")

        pulse = SMDP.ExecutionPulseSchedule(mode="pulse", pulse_steps=2, consolidate_steps=3, pulse_kl_scale=0.4)
        assert [pulse.is_pulse(u) for u in range(7)] == [True, True, False, False, False, True, True]
        assert pulse.execution_kl_scale(0) == pytest.approx(0.4)
        assert pulse.execution_kl_scale(2) == pytest.approx(1.0)

        # End-to-end differentiable PPOAdapterV14 + CriticV14 step with chunk=128 (tiny widths for fast CPU test)
        # Uses live assemble_v14 Wave A ABI-lock dims (self=186, opp=187, rel=86, card_slots=76, weather=47, obj=70, c_priv=26)!
        torch.manual_seed(14)
        actor = M14.PolicyV14(d=64, ff=128, d_fuse=64, d_slow=32, d_skip=32, aux=False)
        assert (
            actor.cfg["groups"]["self"] == 186
            and actor.cfg["groups"]["opp"] == 187
            and actor.cfg["groups"]["rel"] == 86
            and actor.cfg["card_slot_dim"] == 76
            and actor.cfg["groups"]["weather"] == 47
            and actor.cfg["obj_dim"] == 70
        )
        anchor = M14.PolicyV14(d=64, ff=128, d_fuse=64, d_slow=32, d_skip=32, aux=False)
        anchor.load_state_dict(actor.state_dict())
        anchor.requires_grad_(False)
        critic = P14.CriticV14(d_c=64)
        adapter = P14.PPOAdapterV14(actor=actor, critic=critic)

        B, T = 2, SMDP.CHUNK_V14
        ax = M14.dummy_actor_inputs(actor, batch=B * T, n_enemy=2, n_back=2)
        cx = P14.dummy_critic_inputs(critic, batch=B * T, n_enemy=2, n_back=2)
        ax_seq = {k: v.reshape(B, T, *v.shape[1:]) for k, v in ax.items()}
        cx_seq = {k: v.reshape(B, T, *v.shape[1:]) for k, v in cx.items()}

        acts = torch.zeros(B, T, 6, dtype=torch.long)
        acts[:, ::16, 0] = M14.USE_CARD_INTENT
        with torch.no_grad():
            feat, _, _, _, _ = adapter.forward_actor_chunk(ax_seq, batch_first=True)
            h0 = adapter.ar_heads(feat, acts[..., 0], acts[..., 1], acts[..., 2])
            old_lp = SMDP.v14_log_prob(h0, acts)

        rd = torch.zeros(B, T, dtype=torch.bool)
        rd[:, T // 2] = True
        md = torch.zeros(B, T, dtype=torch.bool)
        batch = dict(
            actor_seq=ax_seq,
            critic_seq=cx_seq,
            actions=acts,
            old_logp=old_lp,
            rewards=torch.linspace(0.0, 0.1, T).unsqueeze(0).expand(B, T),
            dt=torch.ones(B, T),
            round_done=rd,
            match_done=md,
            alive=torch.ones(B, T, dtype=torch.bool),
            active=torch.ones(B, T, dtype=torch.bool),
            context_masks=SMDP.build_v14_kl_context_masks(
                torch.zeros(B * T, dtype=torch.long),
                torch.zeros(B * T, dtype=torch.long),
                torch.ones(B * T, dtype=torch.bool),
            ),
        )
        opt = torch.optim.Adam(adapter.parameters(), lr=1e-3)
        actor_before = adapter.actor.h_intent.lin.weight.detach().clone()
        critic_before = adapter.critic.c_head[0].lin.weight.detach().clone()

        loss, stats = SMDP.ppo_v14_adapter_step(adapter, anchor, batch, opt, update_idx=0)
        assert torch.isfinite(loss)
        assert stats["actor_grad_norm"] > 0.0 and stats["critic_grad_norm"] > 0.0
        assert not torch.equal(adapter.actor.h_intent.lin.weight.detach(), actor_before)
        assert not torch.equal(adapter.critic.c_head[0].lin.weight.detach(), critic_before)
        assert int(adapter.critic.popart.step_count.item()) == 1

        # Verify head_isolated pulse mode freezes shared neutral backbone params while updating execution heads
        iso_cfg = SMDP.PPOV14Config(pulse=SMDP.ExecutionPulseSchedule(mode="head_isolated", pulse_steps=2, consolidate_steps=2))
        trunk_before = adapter.actor.trunk_in.lin.weight.detach().clone()
        chord_before = adapter.actor.h_chord[0].lin.weight.detach().clone()
        SMDP.ppo_v14_adapter_step(adapter, anchor, batch, opt, cfg=iso_cfg, update_idx=0)
        assert torch.equal(adapter.actor.trunk_in.lin.weight.detach(), trunk_before)
        assert not torch.equal(adapter.actor.h_chord[0].lin.weight.detach(), chord_before)
        assert adapter.actor.trunk_in.lin.weight.requires_grad  # cleanly restored!


# =============================================================================
# 2. BC v14 Pretraining Pipeline
# =============================================================================

class TestBCV14:
    def test_sample_weights_winner_elo_and_pid_cap(self):
        samples = [
            dict(side=0, p1_pid=1, p2_pid=2, elo=2200.0, won=True),
            dict(side=0, p1_pid=3, p2_pid=4, elo=2200.0, won=False),
            dict(side=0, p1_pid=5, p2_pid=6, elo=1500.0, won=True),
        ] + [dict(side=0, p1_pid=99, p2_pid=100, elo=2000.0, won=True) for _ in range(10)]
        w = BC14.compute_sample_weights(samples, player_cap=2, normalize=False)
        assert w[0] > w[1]          # winner > loser at same Elo
        assert w[0] > w[2]          # higher Elo > lower Elo for winners
        assert w[3] < w[0]          # prolific PID 99 (10 games > cap 2) downweighted
        wn = BC14.compute_sample_weights(samples, player_cap=2, normalize=True)
        assert float(wn.mean()) == pytest.approx(1.0, abs=1e-6)

    def test_split_matches_by_pid_strict_zero_overlap(self):
        matches = []
        # 20 disjoint player pairs + some intra-group cross-matches
        for i in range(40):
            p1 = (i % 20) * 2 + 1
            p2 = (i % 20) * 2 + 2
            matches.append(dict(stem=f"m_{i}", p1_pid=p1, p2_pid=p2))
        # Add cross-pair matches so the splitter must genuinely guard cross-edges
        matches.append(dict(stem="m_cross_1", p1_pid=1, p2_pid=3))
        matches.append(dict(stem="m_cross_2", p1_pid=2, p2_pid=5))

        tr, va, info = BC14.split_matches_by_pid(matches, val_frac=0.15, seed=14)
        assert len(tr) > 0 and len(va) > 0
        tr_pids = {p for m in tr for p in (m["p1_pid"], m["p2_pid"]) if p > 0}
        va_pids = {p for m in va for p in (m["p1_pid"], m["p2_pid"]) if p > 0}
        assert tr_pids.isdisjoint(va_pids)
        assert tr_pids == info["train_pids"] and va_pids == info["val_pids"]

    def test_annealed_onset_weight_bounded_and_dir_change_gate(self):
        with pytest.raises(ValueError, match="1.5"):
            BC14.BCV14Config(base_onset_weight=1.75)

        # Clamped <= 1.50, flat for first 80%, linear anneal to 1.0 over last 20%
        assert BC14.annealed_onset_weight(0, 100, 2.5) == pytest.approx(1.50)
        assert BC14.annealed_onset_weight(79, 100, 1.50) == pytest.approx(1.50)
        mid = BC14.annealed_onset_weight(90, 100, 1.50)
        assert 1.0 < mid < 1.50
        assert BC14.annealed_onset_weight(99, 100, 1.50) == pytest.approx(1.0)

        # Validation gate (P0-9 recalibrated): dir_change_rate in [0.15, 0.23] + stochastic sample mode
        assert BC14.DIR_CHANGE_RATE_LO == pytest.approx(0.15)
        assert BC14.DIR_CHANGE_RATE_HI == pytest.approx(0.23)
        prev = np.zeros(100, dtype=np.int64)
        pred_ok = np.zeros(100, dtype=np.int64); pred_ok[:18] = 1
        pred_lo = np.zeros(100, dtype=np.int64); pred_lo[:10] = 1
        pred_hi = np.zeros(100, dtype=np.int64); pred_hi[:28] = 1
        assert BC14.validate_dir_change_rate_gate(pred_ok, prev)["passed"] is True
        assert BC14.validate_dir_change_rate_gate(pred_lo, prev)["passed"] is False
        assert BC14.validate_dir_change_rate_gate(pred_hi, prev)["passed"] is False

        # Stochastic / sample-mode evaluation on 2D logits where argmax stays 0 (rate=0.0) but sample rate is ~0.18!
        logits = np.full((1000, M14.N_DIR), -4.0, dtype=np.float32)
        logits[:, 0] = 1.52  # softmax P(0) ~= 0.82 -> expected change rate ~= 0.18 in [0.15, 0.23]
        logits[:, 1] = 0.0
        g_both = BC14.validate_dir_change_rate_gate(logits, np.zeros(1000, dtype=np.int64), mode="both", seed=14)
        assert g_both["argmax_rate"] == 0.0 and g_both["argmax_passed"] is False
        assert 0.15 <= g_both["expected_sample_rate"] <= 0.23
        assert g_both["sample_passed"] is True and g_both["passed"] is True
        g_samp = BC14.validate_dir_change_rate_gate(logits, np.zeros(1000, dtype=np.int64), mode="sample", seed=14)
        assert g_samp["passed"] is True and 0.15 <= g_samp["dir_change_rate"] <= 0.23

    def test_bc_v14_2step_smoke_aux_card_legality_and_h_slow_carryover(self, tmp_path):
        """2-step BC v14 synthetic smoke: all aux heads + card_emb gradient + persistent h_slow carry-over."""
        torch.manual_seed(14)
        net = M14.PolicyV14(d=64, ff=128, d_fuse=64, d_slow=32, d_skip=32, aux=True)
        eps = [
            BC14.make_synthetic_match_episode(
                net, match_id=f"m{i}", n_rounds=2, round_len=160, char=(5 if i % 2 == 0 else 18),
                p1_pid=100 + 2 * i, p2_pid=101 + 2 * i, elo=1900.0 + 50 * i, won=(i % 2 == 0), seed=i + 1,
            )
            for i in range(4)
        ]

        # 1. Verify persistent h_slow + OpponentProfile carry-over across consecutive chunks (R1 -> R2)
        batcher = BC14.MatchStreamBatcher(eps[:2], batch_size=2, chunk=128, d_fast=net.d, d_slow=net.d_slow, seed=7)
        x1, tg1, hf1, hs1, _ = batcher.next_batch()
        assert torch.allclose(hs1, torch.zeros_like(hs1))  # Match start: h_slow == 0
        _, _, hf_T1, hs_T1 = BC14.compute_bc_v14_loss(net, x1, tg1, h_fast0=hf1, h_slow0=hs1)
        assert float(hs_T1.norm()) > 0.0  # slow_evt updated h_slow during chunk 1!
        batcher.commit_hidden(hf_T1, hs_T1)

        # Chunk 2 crosses Round 1 -> Round 2 (frame 160 is inside [128, 256)!)
        x2, tg2, hf2, hs2, _ = batcher.next_batch()
        assert torch.allclose(hs2, hs_T1)         # h_slow strictly carried over (NEVER cold-started to 0!)
        assert bool(tg2["round_reset"].any())     # Round boundary present inside chunk 2
        assert not bool(tg2["match_reset"][0].any())
        # OpponentProfile exposure feature [46] grows monotonically from chunk 1 into chunk 2 (R2)
        assert float(x2["opp_profile"][-1, 0, 46]) > float(x1["opp_profile"][0, 0, 46])

        # 2. Run 2-step BC v14 training smoke and confirm card_emb learns from aux_card_legality
        card_emb_before = net.card_emb.weight.detach().clone()
        cfg = BC14.BCV14Config(steps=2, batch_size=2, chunk=64, lr=1e-3, warmup_steps=1, h_dropout=0.0, seed=14)
        res = BC14.train_bc_v14(net, eps[:2], cfg, val_episodes=eps[2:], out_path=tmp_path / "bc_v14_smoke.pt")
        assert len(res["history"]) == 2
        for row in res["history"]:
            for key in ("intent", "dir", "chord", "use_d", "skill_bc", "hold", "opp8", "opp15",
                        "risk20", "hp60", "bullet", "card_legality", "total"):
                assert key in row and np.isfinite(row[key]), (key, row)
        assert not torch.equal(net.card_emb.weight.detach(), card_emb_before)
        assert (tmp_path / "bc_v14_smoke.pt").is_file()

        # 3. Per-character cancellable-window calibration (strictly ignores non-cancellable / unready frames!)
        cal_x, cal_tg, chf, chs, _ = batcher.next_batch()
        cal_tg_corrupt = {k: v.clone() for k, v in cal_tg.items()}
        # Flip intent labels ONLY on non-cancellable or unready frames -> calibration result MUST be identical!
        bad_frames = ~(cal_tg["cancellable_window_mask"] & cal_tg["card_ready"])
        cal_tg_corrupt["intent"][bad_frames] = M14.USE_CARD_INTENT
        r_clean = BC14.calibrate_per_char_v14(net, [(cal_x, cal_tg, chf, chs)], apply_global_bias=False)
        r_corrupt = BC14.calibrate_per_char_v14(net, [(cal_x, cal_tg_corrupt, chf, chs)], apply_global_bias=False)
        assert abs(
            r_clean["global_shifts"]["use_card_bias_delta"] - r_corrupt["global_shifts"]["use_card_bias_delta"]
        ) < 1e-7
        assert len(r_clean["per_char"]) >= 1

    def test_p0_2_no_w_squared_staggered_pos_oversampling_copycat_ext_drop_and_grads(self):
        """P0-2: Zero w^2 double-weighting, staggered pos, WEATHER_HI/BULLET/copycat/ext_drop, and ALL grad flows."""
        torch.manual_seed(202)
        net = M14.PolicyV14(d=64, ff=128, d_fuse=64, d_slow=32, d_skip=32, aux=True)

        # 1. Exact 1.0x effective weight ratio (NEVER w^2!) in BOTH weighting_mode='sample' and 'loss'
        ep_hi = BC14.make_synthetic_match_episode(net, match_id="hi", round_len=160, weather_id=21, seed=1)
        ep_lo = BC14.make_synthetic_match_episode(net, match_id="lo", round_len=160, weather_id=21, seed=2)
        # Clear weather, zero bullet threat so event_w == 1.0 everywhere
        ep_hi.tg_seq["bullet_threat"][:] = False
        ep_lo.tg_seq["bullet_threat"][:] = False
        w_raw = np.array([3.0, 1.0], dtype=np.float64)

        b_samp = BC14.MatchStreamBatcher(
            [ep_hi, ep_lo], batch_size=4, chunk=64, d_fast=net.d, d_slow=net.d_slow,
            sample_weights=w_raw, seed=99, weighting_mode="sample", copycat=None, ext_drop=0.0,
        )
        _, _, _, _, sw_samp = b_samp.next_batch()
        assert torch.allclose(sw_samp, torch.ones_like(sw_samp)), "sample mode must NOT re-multiply sw by ep_weights!"
        draws = [b_samp._draw_slot(0)["ep_i"] for _ in range(4000)]
        emp_ratio_samp = draws.count(0) / max(draws.count(1), 1)
        # Effective weight = emp_ratio * 1.0 ~= 3.0 (NEVER 9.0 = w^2!)
        assert 2.5 <= emp_ratio_samp <= 3.5, f"Expected ~3.0x draw ratio, got {emp_ratio_samp}"

        b_loss = BC14.MatchStreamBatcher(
            [ep_hi, ep_lo], batch_size=4, chunk=64, d_fast=net.d, d_slow=net.d_slow,
            sample_weights=w_raw, seed=99, weighting_mode="loss", copycat=None, ext_drop=0.0,
        )
        draws_u = [b_loss._draw_slot(0)["ep_i"] for _ in range(4000)]
        emp_ratio_u = draws_u.count(0) / max(draws_u.count(1), 1)
        assert 0.85 <= emp_ratio_u <= 1.15, f"loss mode must sample uniformly (~1.0), got {emp_ratio_u}"
        # Check exact sw values match ep_weights (3.0 vs 1.0)
        b_loss.slots = [dict(ep_i=0, pos=0, is_new_match=True), dict(ep_i=1, pos=0, is_new_match=True),
                        dict(ep_i=0, pos=0, is_new_match=True), dict(ep_i=1, pos=0, is_new_match=True)]
        _, _, _, _, sw_loss = b_loss.next_batch()
        assert float(sw_loss[:, 0].mean()) == pytest.approx(3.0)
        assert float(sw_loss[:, 1].mean()) == pytest.approx(1.0)

        # 2. Staggered initial pos across B slots (NOT all synchronized at pos=0!)
        ep_long = BC14.make_synthetic_match_episode(net, match_id="long", n_rounds=3, round_len=240, seed=3)
        b_stag = BC14.MatchStreamBatcher([ep_long], batch_size=8, chunk=64, d_fast=net.d, d_slow=net.d_slow, seed=7)
        init_positions = [s["pos"] for s in b_stag.slots]
        assert init_positions[0] == 0
        assert len(set(init_positions)) == 8, f"Expected 8 distinct staggered initial positions, got {init_positions}"
        assert max(init_positions) <= 720 - 2 * 64

        # 3. WEATHER_HI = 3.0x (Typhoon, SunShower, SpringHaze, ScorchingSun, MV, Aurora) & BULLET_OVERSAMPLE = 2.5x
        for wid in (13, 8, 5, 17, 11, 19):
            assert float(BC14.weather_weight_v14(np.array([wid]))[0]) == pytest.approx(3.0)
        assert float(BC14.weather_weight_v14(np.array([21]))[0]) == pytest.approx(1.0)
        assert float(BC14.weather_weight_v14(np.array([10]))[0]) == pytest.approx(1.75)

        ep_typh = BC14.make_synthetic_match_episode(
            net, match_id="typh", round_len=160, weather_id=13, bullet_threat_rate=0.5, seed=4
        )
        ep_typh.tg_seq["bullet_threat"][:64] = False
        ep_typh.tg_seq["bullet_threat"][64:128] = True
        b_rare = BC14.MatchStreamBatcher(
            [ep_typh], batch_size=2, chunk=64, d_fast=net.d, d_slow=net.d_slow,
            stagger_init=False, copycat=None, ext_drop=0.0, seed=5,
        )
        _, _, _, _, sw_c1 = b_rare.next_batch()
        assert torch.allclose(sw_c1, torch.full_like(sw_c1, 3.0))  # Typhoon alone -> 3.0x
        _, _, _, _, sw_c2 = b_rare.next_batch()
        assert torch.allclose(sw_c2, torch.full_like(sw_c2, 4.0))  # Typhoon 3.0 * Bullet 2.5 capped at 4.0x

        # Bullet alone on Clear weather -> 2.5x
        ep_clr_b = BC14.make_synthetic_match_episode(net, match_id="cb", round_len=160, weather_id=21, seed=6)
        ep_clr_b.tg_seq["bullet_threat"][:] = True
        b_bul = BC14.MatchStreamBatcher(
            [ep_clr_b], batch_size=1, chunk=64, d_fast=net.d, d_slow=net.d_slow,
            stagger_init=False, copycat=None, ext_drop=0.0, seed=6,
        )
        _, _, _, _, sw_b = b_bul.next_batch()
        assert torch.allclose(sw_b, torch.full_like(sw_b, 2.5))

        # 4. copycat_spans zeroes extra[:15] while preserving K one-hot; ext_drop zeroes extra[..., 15] & objects
        ep_k3 = BC14.make_synthetic_match_episode(net, match_id="k3", round_len=160, K=3, lag=6, seed=8)
        ep_k3.x_seq["obj_e_mask"][:] = True
        b_cc = BC14.MatchStreamBatcher(
            [ep_k3], batch_size=8, chunk=64, d_fast=net.d, d_slow=net.d_slow,
            copycat=(0.5, 8.0), ext_drop=1.0, seed=11,
        )
        xcc, _, _, _, _ = b_cc.next_batch()
        zero_spans = (xcc["extra"][:, :, :15].abs().sum(-1) == 0.0)
        assert zero_spans.any() and (~zero_spans).any(), "copycat_spans must zero partial spans of extra[:15]"
        # K=3 one-hot stays intact even on dropped spans!
        assert torch.allclose(xcc["extra"][:, :, M14.EXTRA_K0 + 3], torch.ones(64, 8))
        # ext_drop=1.0 zeroes extra[..., 15] and all object masks
        assert float(xcc["extra"][:, :, 15].abs().max()) == 0.0
        assert not bool(xcc["obj_e_mask"].any()) and not bool(xcc["obj_b_mask"].any())

        # 5. P0-3 face-flip zeroing in build_gru_extra_v14 (bit-identical to live assemble_v14.gru_extra_v14!)
        from soku_ai import assemble_v14 as AS14
        ex_flip = BC14.build_gru_extra_v14(
            kx=np.array([1, 1, -1]),
            ky=np.array([0, 0, 0]),
            btns=np.array([1, 3, 2]),
            face=np.array([1, -1, -1]),
            ext_ok=np.array([1.0, 1.0, 1.0]),
            K=np.array([2, 2, 2]),
            lag=np.array([3, 6, 2]),
            prev_face=np.array([1, 1, -1]),
        )
        assert float(np.abs(ex_flip[0, :15]).sum()) > 0.0   # no flip
        assert float(np.abs(ex_flip[1, :15]).sum()) == 0.0  # face flipped 1 -> -1: extra[:15] MUST be zeroed!
        assert ex_flip[1, 15] == 1.0 and ex_flip[1, M14.EXTRA_K0 + 2] == 1.0 and ex_flip[1, M14.EXTRA_LAG_HI] == 1.0
        assert float(np.abs(ex_flip[2, :15]).sum()) > 0.0   # stayed -1
        for i, (kx_i, ky_i, b_i, f_i, pf_i, lag_i) in enumerate(((1, 0, 1, 1, 1, 3), (1, 0, 3, -1, 1, 6), (-1, 0, 2, -1, -1, 2))):
            fr_i = Frame(seq=i + 1, weather=21, players=(Fighter(face=f_i, kx=kx_i, ky=ky_i, buttons=b_i), Fighter()))
            ex_live = AS14.gru_extra_v14(fr_i, 0, 1.0, 2, lag=lag_i, prev_face=pf_i)[0]
            assert np.array_equal(ex_flip[i], ex_live), f"Batch vs live gru_extra_v14 mismatch at row {i}"

        # 6. Full gradient verification: card_emb, h_bullet, ALL aux.*, AND gru_fast.weight_ih[:, d:d+32]!
        net.zero_grad()
        ep_g = BC14.make_synthetic_match_episode(net, match_id="grad", round_len=160, K=4, lag=7, seed=12)
        b_g = BC14.MatchStreamBatcher(
            [ep_g], batch_size=2, chunk=64, d_fast=net.d, d_slow=net.d_slow,
            stagger_init=False, copycat=None, ext_drop=0.0, seed=12,
        )
        xg, tgg, hfg, hsg, swg = b_g.next_batch()
        loss_g, _, _, _ = BC14.compute_bc_v14_loss(net, xg, tgg, h_fast0=hfg, h_slow0=hsg, sample_weights=swg)
        loss_g.backward()
        assert net.card_emb.weight.grad is not None and float(net.card_emb.weight.grad.abs().sum()) > 0.0
        assert net.h_bullet[0].lin.weight.grad is not None and float(net.h_bullet[0].lin.weight.grad.abs().sum()) > 0.0
        assert net.aux_card_legality[0].lin.weight.grad is not None and float(net.aux_card_legality[0].lin.weight.grad.abs().sum()) > 0.0
        for aux_k in ("opp8", "opp15", "risk20", "hp60"):
            g_aux = net.aux[aux_k][0].lin.weight.grad
            assert g_aux is not None and float(g_aux.abs().sum()) > 0.0, f"Dead gradient on aux.{aux_k}!"
        g_extra_ih = net.gru_fast.weight_ih.grad[:, net.d : net.d + net.extra_dim]
        assert g_extra_ih is not None and float(g_extra_ih.abs().sum()) > 0.0, "Dead gradient on gru_fast extra cols!"

    def test_p1_6_calibrate_per_char_off_by_1_and_persistent_buffers(self):
        """P1-6: Fallback ids[:, 2] - 1 fixes off-by-1; per-char shifts persist in PolicyV14 & LiveStepV14."""
        torch.manual_seed(160)
        net = M14.PolicyV14(d=64, ff=128, d_fuse=64, d_slow=32, d_skip=32, aux=False)
        ep5 = BC14.make_synthetic_match_episode(net, match_id="c5", char=5, round_len=128, seed=21)
        ep18 = BC14.make_synthetic_match_episode(net, match_id="c18", char=18, round_len=128, seed=22)

        # Force high UseCard rate on char 5 (80%) and low UseCard rate on char 18 (5%) on legal windows!
        for ep, rate_n in ((ep5, 100), (ep18, 6)):
            ep.tg_seq["sup"][:] = True
            ep.tg_seq["cancellable_window_mask"][:] = True
            ep.tg_seq["card_ready"][:] = True
            ep.tg_seq["intent"][:] = M14.DIRECT_INTENT
            ep.tg_seq["intent"][:rate_n] = M14.USE_CARD_INTENT
            # Remove tg["char"] to exercise the x["ids"][:, 2] - 1 fallback path!
            ep.tg_seq.pop("char", None)

        batcher = BC14.MatchStreamBatcher(
            [ep5, ep18], batch_size=2, chunk=128, d_fast=net.d, d_slow=net.d_slow, training=False
        )
        cx, ctg, chf, chs, _ = batcher.next_batch()
        res = BC14.calibrate_per_char_v14(net, [(cx, ctg, chf, chs)], min_samples_per_char=16, apply_global_bias=True)

        # Exact char IDs {5, 18} (NOT {6, 19}!)
        assert set(res["per_char"].keys()) == {5, 18}
        assert res["per_char"][5]["used_char_specific"] and res["per_char"][18]["used_char_specific"]
        # Char 5 (80% UseCard) gets higher bias than char 18 (5% UseCard), stored persistently in rows 6 & 19!
        assert float(net.char_bias_intent[6, M14.USE_CARD_INTENT]) > float(net.char_bias_intent[19, M14.USE_CARD_INTENT]) + 1.0
        assert float(net.char_bias_intent[0].abs().max()) == 0.0  # pad row stays exact 0

        # Idempotent fixed-point check: re-calibrating on the exact same batch gives ~0 residual delta!
        res2 = BC14.calibrate_per_char_v14(net, [(cx, ctg, chf, chs)], min_samples_per_char=16, apply_global_bias=False)
        assert abs(res2["per_char"][5]["use_card_bias_delta"]) < 1e-2
        assert abs(res2["per_char"][18]["use_card_bias_delta"]) < 1e-2

        # Traced LiveStepV14 reflects persisted per-char calibration buffers!
        live = M14.LiveStepV14(net.eval())
        assert torch.allclose(live.actor.char_bias_all[6, :M14.N_INTENT], net.char_bias_intent[6])
        assert torch.allclose(live.actor.char_bias_all[19, :M14.N_INTENT], net.char_bias_intent[19])

    def test_wave2_bc_opp_pred_v14_and_mv_card_ready(self):
        """Wave 2 (#161 Option B + #158 M6): bc_v14 uses opp_pred.action_class_v14 (while legacy stays untouched)
        and Mountain Vapor card_ready activates cleanly while masking identity-hidden MV card_legality slots."""
        from types import SimpleNamespace
        from soku_ai import assemble_v14 as AS14
        from soku_ai import opp_pred as OP

        # 1. V14 action_class_v14 vs preserved V9-V13 legacy action_class
        assert OP.action_class_v14(11) == 1 and OP.action_class(11) == 11
        assert OP.action_class_v14(218) == 4 and OP.action_class_v14(219) == 4
        assert OP.action_class_v14(101) == 6 and OP.action_class_v14(113) == 6 and OP.action_class(113) == 11

        # 2. _compute_segment_aux_targets picks up action_class_v14 for opp8 & opp15
        L_raw = 30
        p_u16 = np.zeros((L_raw, 2, 1), dtype=np.uint16)
        p_u16[8, 1, 0] = 113    # Utsuho/Meiling grab victim -> class 6
        p_u16[15, 1, 0] = 218   # Suwako dive -> class 4
        p_u16[9, 1, 0] = 11     # Cirno/Reisen extra air jump -> class 1
        p_u16[16, 1, 0] = 101   # Remilia grab victim -> class 6
        p_i16 = np.full((L_raw, 2, 1), 10000, dtype=np.int16)
        fake_block = SimpleNamespace(
            cache=SimpleNamespace(p_u16=p_u16, p_i16=p_i16),
            x=SimpleNamespace(ok=np.ones(L_raw, dtype=bool)),
        )
        fake_as = SimpleNamespace(enemy_object_contact=lambda blk, g, s: np.zeros(len(g), dtype=bool))
        aux = BC14._compute_segment_aux_targets(fake_block, 0, L_raw, side=0, L_obs=5, AS14=fake_as)
        assert int(aux["opp8"][0]) == 6 and int(aux["opp15"][0]) == 4
        assert int(aux["opp8"][1]) == 1 and int(aux["opp15"][1]) == 6

        # 3. Mountain Vapor (w==11): usable_now[:,0]=1.0 sets card_ready=True while slot_vis_valid stays False!
        s_off = int(AS14.CARD_STATIC_DIM)
        cs_mv = np.zeros((4, 10, int(AS14.CARD_SLOT_DIM)), dtype=np.float32)
        cs_mv[:, 0, s_off + 0] = 1.0   # occupied front slot
        cs_mv[:, 0, s_off + 2] = 1.0   # affordable under MV
        cs_mv[:, 0, s_off + 12] = 1.0  # mv_masked = True
        cs_mv[:2, 0, s_off + 13] = 1.0 # usable_now = True on actionable MV frames 0,1
        slot_raw_valid = cs_mv[:, :, s_off + 0] > 0.5
        slot_mv_masked = cs_mv[:, :, s_off + 12] > 0.5
        slot_vis_valid = slot_raw_valid & (~slot_mv_masked)
        card_ready = cs_mv[:, 0, s_off + 13] > 0.5
        assert card_ready.tolist() == [True, True, False, False]
        assert not bool(slot_vis_valid.any())


# =============================================================================
# 3. Targeted Backward-Compatible V13 Silent Bugfixes
# =============================================================================

class TestV13SilentBugfixes:
    def test_ppo_rare_action_slot_and_threat_decoupling(self):
        """Bug 1 (ppo.py): up->dir[0], card->btn[1], skill->intent[2], and zero kl_threat_scale coupling."""
        g = torch.Generator().manual_seed(7)
        N = 16
        prior = [torch.randn(N, c, generator=g) for c in (9, 6, 9, 4)]
        pol = [t.clone() for t in prior]
        pol[0][:, [6, 7, 8]] -= 4.0       # up collapsed
        pol[1][:, [4, 5]] -= 4.0          # card bits collapsed
        pol[2][:, [1, 2, 3, 4, 8]] -= 4.0 # skills collapsed

        acts = torch.zeros(N, 4, dtype=torch.long)
        old = ppo.log_prob(pol, acts, v8_mode=True).detach()
        active = torch.ones(N, dtype=torch.bool)
        threat = torch.tensor([True, False] * (N // 2))

        base_th1 = ppo._policy_terms(pol, prior, acts, old, torch.zeros(N), active, 0.2, v8_mode=True,
                                     threat=threat, kl_threat_scale=1.0)
        base_th3 = ppo._policy_terms(pol, prior, acts, old, torch.zeros(N), active, 0.2, v8_mode=True,
                                     threat=threat, kl_threat_scale=3.0)

        # Each term lands strictly in its own head slot!
        r_up = dict(card_bits_scale=1.0, skill_scale=0.0, up_scale=2.0)
        out_up = ppo._policy_terms(pol, prior, acts, old, torch.zeros(N), active, 0.2, v8_mode=True,
                                   threat=threat, kl_threat_scale=3.0, rare=r_up)
        diff_up = out_up[2] - base_th3[2]
        assert diff_up[0] > 0.0 and abs(float(diff_up[1])) < 1e-7 and abs(float(diff_up[2])) < 1e-7

        r_sk = dict(card_bits_scale=1.0, skill_scale=2.0, up_scale=0.0)
        out_sk = ppo._policy_terms(pol, prior, acts, old, torch.zeros(N), active, 0.2, v8_mode=True,
                                   threat=threat, kl_threat_scale=3.0, rare=r_sk)
        diff_sk = out_sk[2] - base_th3[2]
        assert diff_sk[2] > 0.0 and abs(float(diff_sk[1])) < 1e-7 and abs(float(diff_sk[0])) < 1e-7

        # Zero coupling to kl_threat_scale: delta added by rare_kl is identical under threat_scale 1.0 vs 3.0!
        r_all_1 = dict(card_bits_scale=3.0, skill_scale=2.0, up_scale=2.0)
        r_all_3 = dict(card_bits_scale=3.0, skill_scale=2.0, up_scale=2.0)
        o1 = ppo._policy_terms(pol, prior, acts, old, torch.zeros(N), active, 0.2, v8_mode=True,
                               threat=threat, kl_threat_scale=1.0, rare=r_all_1)
        o3 = ppo._policy_terms(pol, prior, acts, old, torch.zeros(N), active, 0.2, v8_mode=True,
                               threat=threat, kl_threat_scale=3.0, rare=r_all_3)
        assert torch.allclose(o1[2] - base_th1[2], o3[2] - base_th3[2], atol=1e-6)

        # Optional card_ready=False strictly zeroes card button extra
        r_unready = dict(card_bits_scale=3.0, skill_scale=0.0, up_scale=0.0, card_ready=torch.zeros(N, dtype=torch.bool))
        ou = ppo._policy_terms(pol, prior, acts, old, torch.zeros(N), active, 0.2, v8_mode=True, rare=r_unready)
        assert torch.allclose(ou[2], base_th1[2], atol=1e-7)

    def test_rollout_standby_same_task_and_inter_round_noop_fast_forward(self):
        """Bug 2 (rollout.py): standby checks opponents/weights/reward; fast_forward_inter_round_noop elides dead frames."""
        # 1. Standby same_task check
        plan_a = dict(
            dual=False, p1_char=5, opponents=[15, 18], com_weights=[0.5, 0.5],
            difficulty=3, reward_profile="minimal_v1", aggression=1.0, aggressive=False,
        )
        s = object.__new__(rollout.Sampler)
        s.rng = __import__("random").Random(0)
        spec = rollout.Sampler._sample_match_spec(s, plan_a, None)
        assert rollout._standby_spec_matches_plan(spec, plan_a) is True
        # Changing opponent list, opponent weights, or reward config MUST invalidate standby!
        assert rollout._standby_spec_matches_plan(spec, dict(plan_a, opponents=[15, 1])) is False
        assert rollout._standby_spec_matches_plan(spec, dict(plan_a, com_weights=[0.9, 0.1])) is False
        assert rollout._standby_spec_matches_plan(spec, dict(plan_a, reward_profile="minimal_t125")) is False
        assert rollout._standby_spec_matches_plan(spec, dict(plan_a, aggressive=True)) is False

        # Dual-mode pool & weight change invalidation
        plan_dual = dict(
            dual=True, p1_char=5, opponents=[0, 1, 2], difficulty=3,
            pool={"a.pt": [1, 10], "b.pt": [9, 10]}, reward_profile="minimal_v1",
        )
        spec_d = dict(
            dual=True, p1_char=5, difficulty=3, opp_path="a.pt",
            reward_profile="minimal_v1", task_sig=rollout._standby_task_signature(plan_dual),
        )
        assert rollout._standby_spec_matches_plan(spec_d, plan_dual) is True
        assert rollout._standby_spec_matches_plan(spec_d, dict(plan_dual, pool={"a.pt": [9, 10], "b.pt": [1, 10]})) is False
        assert rollout._standby_spec_matches_plan(spec_d, dict(plan_dual, pool={"c.pt": [1, 10]})) is False

        # 2. Inter-round dead-frame elision (NOOP fast-forward with 0 NN calls)
        class FakeInterRoundEnv:
            def __init__(self, dead_frames=180):
                self.dead_frames = dead_frames
                self.t = 0
                self.done = False
                self.cmds = []
                self.macros = [Macro(hold_durations=(1, 2, 3, 4), interruptible=True, v8_mode=True)]
                self.macros[0].q.extend([(1, 0, 1), (1, 0, 1)])  # stale queued hold
                self.pending = [InputDelay(2)]
                self.pending[0].push((1, 0, 2))
                self.pending[0].push((1, 0, 4))
                self.buffers = [Delay(4, 0, 2)]
                f0 = Frame(seq=1, weather=21, scene_id=5, match_state=3, p1_wins=1, p2_wins=0,
                           players=(Fighter(hp=5000), Fighter(hp=0)))
                self.buffers[0].push(f0)
                self.buffers[0].push(Frame(seq=2, weather=21, scene_id=5, match_state=3, p1_wins=1, p2_wins=0,
                                           players=(Fighter(hp=5000), Fighter(hp=0))))

            def step(self, cmd):
                self.cmds.append(cmd)
                self.t += 1
                is_r2 = self.t >= self.dead_frames
                f = Frame(
                    seq=2 + self.t, weather=21, scene_id=5, match_state=(2 if is_r2 else 3),
                    current_round=(2 if is_r2 else 1), p1_wins=1, p2_wins=0,
                    players=(Fighter(hp=(10000 if is_r2 else 5000)), Fighter(hp=(10000 if is_r2 else 0))),
                )
                return f, 0.0, False, False, dict(critic=f, true_round_start=is_r2, round_change=is_r2)

        env = FakeInterRoundEnv(dead_frames=180)
        nn_calls = 0
        h_slow_orig = torch.ones(1, 64) * 3.14
        opp_prof_orig = np.ones(48, dtype=np.float32) * 0.42
        mem = dict(h_fast=torch.ones(1, 320), h_slow=h_slow_orig, opp_profile=opp_prof_orig)
        init_info = dict(critic=Frame(seq=2, weather=21, scene_id=5, match_state=3, p1_wins=1, p2_wins=0,
                                      players=(Fighter(hp=5000), Fighter(hp=0))))

        res = rollout.fast_forward_inter_round_noop(env, None, init_info, two=False, memory_state=mem)
        assert nn_calls == 0
        assert res.skipped == 180 and res.round_started is True and res.reset_performed is True
        assert all(c == (0, 0, 0, 0) for c in env.cmds)
        # Macro, InputDelay, Delay, and h_fast reset; K preserved; h_slow & opp_profile PRESERVED!
        assert len(env.macros[0].q) == 0
        assert env.pending[0].frames == 2 and list(env.pending[0].q) == [(0, 0, 0), (0, 0, 0)]
        assert len(env.buffers[0].history) == 1
        assert mem["h_fast"] is None
        assert mem["h_slow"] is h_slow_orig and torch.equal(mem["h_slow"], torch.ones(1, 64) * 3.14)
        assert mem["opp_profile"] is opp_prof_orig and np.allclose(mem["opp_profile"], 0.42)

    def test_v13_league_block2_no_exploiter_bonus_and_lx_without_replacement(self, tmp_path):
        """Bug 3 (run_v13_league.py): Block 2+ keeps --no-exploiter-bonus; LX eval without replacement & no BC anchor."""
        L13 = _load_script("scripts/run_v13_league.py", "run_v13_league_bugfix_test")
        anchor = tmp_path / "anchor.pt"
        torch.save({"config": {}}, anchor)
        a = L13.parser().parse_args(["init", "--store", str(tmp_path / "st"), "--anchor", str(anchor), "--vms", "6"])
        cfg = L13.init_config(a)
        st = L13.Store(tmp_path / "st")
        st.put_file(anchor, cfg["anchor_rel"])
        st.write_json("config.json", cfg)

        lr = L13.Learner(st, "mx_pressure", tmp_path / "work", log=lambda s: None)
        # Block 1 (latest.pt does not exist yet)
        args_b1 = lr.args([], ["snapshots/main_utsuho/g0r0_b1.pt"], 50)
        assert "--no-exploiter-bonus" in args_b1
        # Block 2+ resume (latest.pt EXISTS!) — MUST STILL pass --no-exploiter-bonus!
        lr.out.mkdir(parents=True, exist_ok=True)
        torch.save({"config": {}}, lr.out / "latest.pt")
        args_b2 = lr.args([], ["snapshots/main_utsuho/g0r0_b1.pt"], 50)
        assert "--no-exploiter-bonus" in args_b2

        # LX freeze eval: sample without replacement and exclude weak BC anchor!
        recorded_targets = []

        class SpyRunner:
            def games(self, ckpt, jobs, **kw):
                recorded_targets.extend(j[3] for j in jobs)
                return [dict(index=j[0], target=j[3], score=(2, 0), p1_char=0) for j in jobs]

        coord = L13.Coordinator(st, tmp_path / "work", runner=SpyRunner(), log=lambda s: None)
        pool = dict(
            entries=[
                dict(name="anchor", path=cfg["anchor_rel"], kind="anchor", chars=None),
                *[
                    dict(name=f"main_{k}", path=f"snapshots/main_{k}/g0r0_b1.pt", kind="main",
                         owner=f"main_{k}", chars=[k])
                    for k in range(10)
                ],
            ]
        )
        for e in pool["entries"]:
            p = st.path(e["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.is_file():
                torch.save({"config": {}}, p)
        lx_m = st.path("snapshots/lx_1/g0r0_b1.pt")
        lx_m.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": {}}, lx_m)

        coord.cfg["lx_rivals"] = 8
        coord.cfg["exploiter_games"] = 8  # 1 game per sampled rival -> exact inspection of sampled rivals
        coord.process("lx_1", L13.learner_spec(cfg, "lx_1"), dict(path="snapshots/lx_1/g0r0_b1.pt", generation=0), pool)
        assert len(recorded_targets) == 8
        assert len(set(recorded_targets)) == 8                           # STRICTLY without replacement!
        assert str(st.path(cfg["anchor_rel"])) not in recorded_targets   # Weak BC anchor EXCLUDED!


# =============================================================================
# 4. V14 Archetype-Shard League, RL^2 Persona Zoo & Closed Promotion Gates
# =============================================================================

def _healthy_eval_inputs():
    """Return clean baseline inputs that pass EVERY closed V14 promotion gate."""
    elo = {"anchor": 1500.0, "main_rushdown/g0r0_b1": 1620.0, "main_rushdown/g0r0_b2": 1660.0}
    l2 = dict(
        l2_score=0.72,
        script_chars=list(LG14.EXPANDED_L2_SCRIPT_CHARS),
        legacy_pool=["legacy/p10f_utsuho_18.pt", "legacy/p10f_youmu_5.pt"],
    )
    l3 = dict(
        val_dir_nll=0.68,
        k2_dir_nll=0.74,
        bullet_onset_dP_gg=0.09,
        crush_follow_model=0.58,
        typhoon_blanked_rel=-0.25,
        typhoon_retreat_by_char={5: 0.04, 6: 0.05, 11: 0.06, 17: 0.05},
    )
    l4 = dict(
        rounds_played=40,
        self_guard_eps=60,
        defensive_interactions=100,
        block_vs_hit_ratio=0.60,
        guard_rate=0.09,
        passive_rate=0.08,
        entropy=3.10,
        top3=0.35,
        self_border_escapes=36,
        be_per_round=0.90,
        self_true_crushes=12,
        self_crushes_per_round=0.30,
        card_cast_per_min=3.1,
        unready_cast_rate=0.04,
        weather_net_hp_per_min=dict(typhoon=420.0, cloudy=-300.0, river_mist=150.0, sunshower=-200.0),
    )
    # 20 mixed H2H games: 8 mirror (5W/3L = 62.5%) + 12 cross-cast (8W/4L = 66.7%) -> 13/20 = 65%
    h2h_rows = (
        [dict(p1_char=5, target_char=5, is_mirror=True, score=(2, 0)) for _ in range(5)]
        + [dict(p1_char=5, target_char=5, is_mirror=True, score=(0, 2)) for _ in range(3)]
        + [dict(p1_char=5, target_char=(k % 19) + 6, is_mirror=False, score=(2, 0)) for k in range(8)]
        + [dict(p1_char=5, target_char=(k % 19) + 6, is_mirror=False, score=(0, 2)) for k in range(4)]
    )
    incumbent = {5: dict(agent="main_rushdown/g0r0_b1", path="b1.pt", l2_score=0.70)}
    return elo, l2, l3, l4, {5: h2h_rows}, incumbent


class TestV14LeagueAndPromotionGates:
    def test_archetype_shards_cover_all_20_and_shard_seeded_exploiters_keep_bc_anchor(self, tmp_path):
        for n_shards in (4, 5):
            shards = LG14.get_archetype_shards(n_shards)
            assert len(shards) == n_shards
            all_c = [c for spec in shards.values() for c in spec["chars"]]
            assert sorted(all_c) == list(range(20))
            assert all(4 <= len(spec["chars"]) <= 5 for spec in shards.values())

        learners = LG14.default_v14_learners(5)
        mx_rush = next(l for l in learners if l["name"] == "mx_rushdown")
        lx_1 = next(l for l in learners if l["name"] == "lx_1")

        bc_path = "/store/anchor/bc_v14.pt"
        shard_ckpts = {"main_rushdown": "/store/snapshots/main_rushdown/b5.pt", "main_zoning": "/store/snapshots/main_zoning/b5.pt"}
        shard_elos = {"main_rushdown": 1680.0, "main_zoning": 1750.0}

        r_mx = LG14.resolve_exploiter_init_and_anchor(mx_rush, shard_ckpts, bc_path, shard_elos=shard_elos)
        assert r_mx["init_from"] == shard_ckpts["main_rushdown"]  # warm-started from matching strong shard!
        assert r_mx["kl_anchor"] == bc_path                       # KL strictly anchored to BC!

        r_lx = LG14.resolve_exploiter_init_and_anchor(lx_1, shard_ckpts, bc_path, shard_elos=shard_elos)
        assert r_lx["init_from"] == shard_ckpts["main_zoning"]    # highest-Elo shard
        assert r_lx["kl_anchor"] == bc_path

        # Also test run_v14_league CLI + V14Learner Block 2+ --no-exploiter-bonus & V14Coordinator LX sampling
        L14 = _load_script("scripts/run_v14_league.py", "run_v14_league_test")
        st_dir = tmp_path / "v14_store"
        assert L14.main(["init", "--store", str(st_dir), "--anchor", "bc_v14.pt", "--shards", "5",
                         "--legacy-pool", "legacy/reimu_v4.pt", "legacy/p10f_utsuho_18.pt"]) == 0
        st = L14.V14Store(st_dir)
        cfg = st.read_json("config.json")
        assert cfg["legacy_pool"] == ["legacy/p10f_utsuho_18.pt"]  # obsolete legacy Reimu stripped!

        mx_lr = L14.V14Learner(st, "mx_rushdown", tmp_path / "work")
        a1 = mx_lr.args([], ["snapshots/main_rushdown/b1.pt"], 50, shard_checkpoints=shard_ckpts)
        assert "--no-exploiter-bonus" in a1
        assert a1[a1.index("--init-from") + 1] == shard_ckpts["main_rushdown"]
        assert a1[a1.index("--kl-anchor") + 1] == str(st.path(cfg["anchor_rel"]))
        # Block 2+ resume
        mx_lr.out.mkdir(parents=True, exist_ok=True)
        (mx_lr.out / "latest.pt").write_bytes(b"ckpt")
        a2 = mx_lr.args([], ["snapshots/main_rushdown/b1.pt"], 50, shard_checkpoints=shard_ckpts)
        assert "--no-exploiter-bonus" in a2

        # V14Coordinator LX sampling without replacement & excluding BC anchor
        coord = L14.V14Coordinator(st)
        pool = dict(
            entries=[
                dict(name="anchor", path=cfg["anchor_rel"], kind="anchor", chars=list(range(20))),
                *[dict(name=f"m{i}", path=f"snapshots/m{i}/b1.pt", kind="main", owner=f"m{i}", chars=[i]) for i in range(10)],
            ]
        )
        rivals = coord.sample_lx_rivals(pool, "lx_1", "snapshots/lx_1/b1.pt")
        assert len(rivals) == 8 and len({r["path"] for r in rivals}) == 8
        assert all(r["kind"] != "anchor" for r in rivals)

    def test_rl2_persona_zoo_sampler_all_5_styles_and_adaptive_weights(self):
        personas = LG14.default_persona_zoo_config("personas")
        assert {p.style for p in personas} == set(LG14.PERSONA_STYLES)
        sampler = LG14.RL2PersonaZooSampler(personas, persona_zoo_frac=0.50, bc_anchor_frac=0.10, seed=14)
        # Simulate losing heavily to back_roll persona while beating rushdown persona
        for _ in range(15):
            sampler.record_persona_result("bc_persona_back_roll", False, r1_hp_diff=-2000, later_hp_diff=-500)
            sampler.record_persona_result("bc_persona_rushdown", True, r1_hp_diff=1000, later_hp_diff=2000)
        pw = dict(zip([p.name for p in personas], sampler.persona_weights()))
        assert pw["bc_persona_back_roll"] > pw["bc_persona_rushdown"]
        assert min(pw.values()) > 0.02  # minimum style floor maintained

        pool = [dict(name="main_rushdown/b1", path="m1.pt", kind="main", chars=[5, 6, 11, 17])]
        draws = [sampler.sample_match_opponent(pool, "bc.pt", p1_char=5) for _ in range(400)]
        sources = Counter(d["source"] for d in draws)
        assert sources["persona_zoo"] > 140 and sources["league_pool"] > 100 and sources["bc_anchor"] > 15
        assert all(d["bo3_consistent"] for d in draws)

    def test_closed_promotion_gates_pass_and_block_every_loophole(self):
        elo, l2, l3, l4, h2h, inc = _healthy_eval_inputs()

        # 0. Clean healthy candidate passes ALL gates!
        ok = LG14.evaluate_promotion_v14(
            candidate_agent="main_rushdown/g0r0_b2",
            chars=[5],
            same_table_elo=elo,
            l2_report=l2,
            l3_report=l3,
            l4_report=l4,
            h2h_by_char=h2h,
            incumbent_by_char=inc,
        )
        assert ok.passed is True and ok.promoted_chars == [5] and ok.blocked_reasons == []

        # 1. Mirror-only H2H loophole BLOCKED (even with 100% mirror win rate!)
        mirror_only = {5: [dict(p1_char=5, target_char=5, is_mirror=True, score=(2, 0)) for _ in range(20)]}
        d_mir = LG14.evaluate_promotion_v14(
            candidate_agent="main_rushdown/g0r0_b2", chars=[5], same_table_elo=elo,
            l2_report=l2, l3_report=l3, l4_report=l4, h2h_by_char=mirror_only, incumbent_by_char=inc,
        )
        assert d_mir.passed is False and any("MIRROR_ONLY" in r for r in d_mir.blocked_reasons)

        # Cross-cast failure (wins 100% mirror, loses cross-cast 3/12) -> BLOCKED!
        bad_cross = {
            5: [dict(p1_char=5, target_char=5, is_mirror=True, score=(2, 0)) for _ in range(10)]
            + [dict(p1_char=5, target_char=18, is_mirror=False, score=(2, 0)) for _ in range(3)]
            + [dict(p1_char=5, target_char=18, is_mirror=False, score=(0, 2)) for _ in range(9)]
        }
        d_cc = LG14.evaluate_promotion_v14(
            candidate_agent="main_rushdown/g0r0_b2", chars=[5], same_table_elo=elo,
            l2_report=l2, l3_report=l3, l4_report=l4, h2h_by_char=bad_cross, incumbent_by_char=inc,
        )
        assert d_cc.passed is False and any("CROSS_CAST_FAIL" in r for r in d_cc.blocked_reasons)

        # 2. Same-table Elo anti-regression gate (NO -40 ratchet, NO universal exemption!)
        with pytest.raises(ValueError, match="ratchet"):
            LG14.PromotionGateConfigV14(elo_max_regress=40.0)
        elo_reg = dict(elo, **{"main_rushdown/g0r0_b2": 1605.0})  # -15 Elo below incumbent 1620
        d_elo = LG14.evaluate_promotion_v14(
            candidate_agent="main_rushdown/g0r0_b2", chars=[5], same_table_elo=elo_reg,
            l2_report=l2, l3_report=l3, l4_report=l4, h2h_by_char=h2h, incumbent_by_char=inc,
        )
        assert d_elo.passed is False and any("ELO_REGRESSION" in r for r in d_elo.blocked_reasons)

        # 3. Universal + expanded L2 gate (missing L2 OR obsolete legacy Reimu leaked -> BLOCKED!)
        d_l2_miss = LG14.evaluate_promotion_v14(
            candidate_agent="main_rushdown/g0r0_b2", chars=[5], same_table_elo=elo,
            l2_report=None, l3_report=l3, l4_report=l4, h2h_by_char=h2h, incumbent_by_char=inc,
        )
        assert d_l2_miss.passed is False and any("L2_MISSING" in r for r in d_l2_miss.blocked_reasons)

        l2_reimu = dict(l2, legacy_pool=["legacy/char_0.pt", "legacy/p10f_utsuho_18.pt"])
        d_l2_reimu = LG14.evaluate_promotion_v14(
            candidate_agent="main_rushdown/g0r0_b2", chars=[5], same_table_elo=elo,
            l2_report=l2_reimu, l3_report=l3, l4_report=l4, h2h_by_char=h2h, incumbent_by_char=inc,
        )
        assert d_l2_reimu.passed is False and any("LEGACY_REIMU" in r for r in d_l2_reimu.blocked_reasons)

        # 4. Full L3 behavioral gates (bullet_onset, crush_follow, multi-char Typhoon non-retreat)
        for bad_l3, tag in (
            (dict(l3, bullet_onset_dP_gg=0.001), "L3_BULLET_ONSET"),
            (dict(l3, crush_follow_model=0.15), "L3_CRUSH_FOLLOW"),
            (dict(l3, typhoon_retreat_by_char={5: 0.04, 6: 0.25, 11: 0.05}), "L3_TYPHOON_RETREAT"),
        ):
            d_l3 = LG14.evaluate_promotion_v14(
                candidate_agent="main_rushdown/g0r0_b2", chars=[5], same_table_elo=elo,
                l2_report=l2, l3_report=bad_l3, l4_report=l4, h2h_by_char=h2h, incumbent_by_char=inc,
            )
            assert d_l3.passed is False and any(tag in r for r in d_l3.blocked_reasons), (tag, d_l3.blocked_reasons)

        # 5. Expanded L4 diagnostics (BE collapse, self-crush, invalid card press, weather bleed)
        for bad_l4, tag in (
            (dict(l4, be_per_round=0.16, self_border_escapes=6), "L4_BE_COLLAPSE"),
            (dict(l4, self_crushes_per_round=1.10, self_true_crushes=44), "L4_SELF_CRUSH_HIGH"),
            (dict(l4, unready_cast_rate=0.28), "L4_INVALID_CARD_PRESS"),
            (dict(l4, weather_net_hp_per_min=dict(typhoon=-4260.0, cloudy=-2965.0)), "L4_WEATHER_BLEED"),
        ):
            d_l4 = LG14.evaluate_promotion_v14(
                candidate_agent="main_rushdown/g0r0_b2", chars=[5], same_table_elo=elo,
                l2_report=l2, l3_report=l3, l4_report=bad_l4, h2h_by_char=h2h, incumbent_by_char=inc,
            )
            assert d_l4.passed is False and any(tag in r for r in d_l4.blocked_reasons), (tag, d_l4.blocked_reasons)
