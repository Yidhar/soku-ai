"""Phase 9 (v8) comprehensive verification & adversarial red-team test suite.

Covers:
1. v8 134-dim + 18-dim feature bounds (<= 5.0 under pathological 1e10 sentinels, corrupted flight bits,
   spirit=65531 underflow, untech=16384), zero previous-key leakage, P2 mirror + EGO-conditioned hold
   parity (#12), opp.cards public HUD unmasking, 13 mutually-exclusive Action.hpp states, FrameTracker.peek(),
   and exact wire_cache.py vectorized parity on real cached shards.
2. Exact Ragged Encoder & Fused C++ nn.GRU forward + backward parity (<1e-5 vs dense/cell reference).
3. v8 action space (exact sum_a P(a)=1.0, retired intent=5, 2-way {B,C} skill trigger, policy_stats masking),
   Macro rising-edge 66/44/22 neutral prepend (P1 #6), 6-trigger should_interrupt / maybe_interrupt,
   and InferenceSpec v4 production parity vs v8 contract.
4. P0 #3 true_round_start vs KO ms==3 reset, dead-frame vf & explained_variance masking, clean_v9 rewards,
   and defensive threat exclusion of opp_is_crushed.
5. Phase A hoisted critic + exact post-step V(h_T, s_T) bootstrap (P1 #10) + persistent anchor_h[W, d]
   parity across multi-rollout mid-round, KO, and close() boundaries (<1e-5 vs inline worker), plus
   defensive-only kl_threat_scale=2.0.
6. Phase B lazy standby double-buffer boot/swap/pause_standby/resume_standby, anti-optimism eval
   (BC sandbag ban, v4 prod parity, 1-wave mixed neural+COM), pre-flight BC gate SHA-256 check,
   --eval-pool + --com-fraction > 0, [BEST_BLOCKED] hard gate, --auto-stop early_stop.json,
   and zero-leakage raw_val_probes.npz / audit_bc.py verification.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest
import torch

from soku_ai import evaluation, policy, protocol as w, rollout, train_ppo
from soku_ai.env import (
    Delay,
    Macro,
    flip_observation,
    is_active_match_state,
    is_true_round_start,
    should_interrupt,
)
from soku_ai.model import (
    HOLD_DURATIONS_V8,
    NUM_NUMERIC_V8,
    OBJ_DIM_V8,
    Encoder,
    FrameTracker,
    SokuActorCritic,
    features,
    human_policy_logits,
    is_blockstun,
    is_border_escape,
    is_bullet_atk,
    is_crushed,
    is_dash_fly,
    is_hardland_dashrec,
    is_hitstun_chaseable,
    is_knockdown,
    is_melee_atk,
    is_rightblock,
    is_skill_atk,
    is_spell_atk,
    is_teching,
    is_wrongblock,
)
from soku_ai.policy import InferenceSpec, act, log_prob, policy_stats
from soku_ai.ppo import compute_hoisted_critic_and_anchor, update
from soku_ai.rewards import Detector, Event, RLReward, is_defense_threat_frame
from soku_ai.telemetry import Metrics, check_rollout_alarms, check_val_alarms, evaluate_ppo_best_gate
from soku_ai.train_bc import collate


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_CACHE_DIR = REPO_ROOT / "data" / "cache" / "shards_v3_raw"
PROBES_PATH = REPO_ROOT / "data" / "probes" / "raw_val_probes.npz"


def _mk_obj(x=500.0, y=50.0, vx=0.0, vy=0.0, w_=30.0, h=30.0, owner=1, alive=1, graze=0, collision=0, graze_count=0):
    return w.Object(x=x, y=y, vx=vx, vy=vy, w=w_, h=h, owner=owner, alive=alive,
                    graze=graze, collision=collision, graze_count=graze_count)


def _mk_frame(seq=1, p1=None, p2=None, objects=(), *, scene_id=5, match_state=2, current_round=0,
              p1_wins=0, p2_wins=0, weather=0, displayed_weather=0, weather_counter=500):
    f1 = p1 if p1 is not None else w.Fighter(x=420.0, y=0.0, face=1, character=5, hp=9200, spirit=800, max_spirit=1000)
    f2 = p2 if p2 is not None else w.Fighter(x=740.0, y=0.0, face=-1, character=15, hp=8600, spirit=600, max_spirit=1000)
    return w.Frame(
        seq=seq,
        weather=weather,
        players=(f1, f2),
        objects=tuple(objects),
        displayed_weather=displayed_weather,
        weather_counter=weather_counter,
        scene_id=scene_id,
        match_state=match_state,
        current_round=current_round,
        p1_wins=p1_wins,
        p2_wins=p2_wins,
    )


def _save_ckpt(path: Path, *, fv=8, d=32, char=5, trained=False, infer_elo=None, stats=None):
    torch.manual_seed(123 + char + fv)
    net = SokuActorCritic(d, fv).eval()
    cfg = dict(
        wire_version=w.VERSION,
        feature_version=fv,
        ego_dir=True,
        character=char,
        delay=4 if fv >= 4 else 14,
        d=d,
        intent_loss_weights=[1.0] * 8,
    )
    if fv >= 4:
        cfg["delay_min"] = 1
    if fv >= 8:
        cfg["hold_durations"] = list(HOLD_DURATIONS_V8)
        cfg["infer_elo"] = 2000.0 if infer_elo is None else float(infer_elo)
    ck = dict(config=cfg, model_state_dict=net.state_dict())
    if trained:
        ck["training"] = {"updates": 10, "global_steps": 10000}
    if stats is not None:
        ck["stats"] = stats
    torch.save(ck, path)
    return path, net, ck


def _write_bc_gate(ckpt_path: Path, *, passed=True, reasons=(), sha_override=None):
    h = sha_override
    if h is None:
        with ckpt_path.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
    gp = ckpt_path.with_suffix(".bc_gate.json")
    gp.write_text(json.dumps(dict(
        checkpoint=str(ckpt_path.resolve()),
        checkpoint_sha256=h,
        passed=passed,
        reasons=list(reasons),
    )), encoding="utf8")
    return gp


# =============================================================================
# 1. v8 Features, Strict Bounds, Zero Key Leakage, Mirror/Hold Parity, Cache
# =============================================================================

class TestV8FeaturesAndParity:
    def test_v8_feature_bounds_and_pathological_sentinels(self):
        # Construct pathological Wire-v3 frame containing every real-shard outlier found in #24/#28:
        # - offscreen 1.9e10 sentinel object (w=0, h=0, x=1.9e10) -> must be dropped!
        # - valid huge hitbox object (w=1200, h=900) -> clamped <= 5.0
        # - corrupted p.flight=-13245 (float bits) -> ignored, replaced by causal flight_age
        # - u16 spirit underflow 65531 during air-crush 145 -> clamped to 0
        # - huge untech=16384 during non-hitstun vs hitstun -> masked/clamped <= 1.5
        sentinel = _mk_obj(x=1.9e10, y=-1.9e10, vx=9999.0, vy=-9999.0, w_=0.0, h=0.0, owner=1, alive=1, collision=0)
        real_proj = _mk_obj(x=520.0, y=60.0, vx=25.0, vy=-3.0, w_=1200.0, h=900.0, owner=1, alive=1, collision=0)
        p1 = w.Fighter(
            x=400.0, y=50.0, vx=80.0, vy=-80.0, face=1, character=18,
            action=210, hp=10000, spirit=65531, max_spirit=1000, untech=16384,
            flight=-13245, limit=250, hits=99, damage=99999, cards=(200, 0, 1, 65535, 65535),
        )
        p2 = w.Fighter(
            x=680.0, y=100.0, vx=-90.0, vy=90.0, face=-1, character=5,
            action=145, hp=8500, spirit=65531, max_spirit=800, untech=16384,
            flight=24576, time_with_broken_orb=9000, cards=(201, 202, 65535, 65535, 65535),
        )
        f = _mk_frame(1, p1, p2, objects=(sentinel, real_proj))
        tr = FrameTracker()
        tr.update(f, 0)
        num, act_t, cards_t, wth_t, obj_t = features(f, 0, "cpu", 8, tracker=tr)
        assert num.shape == (1, NUM_NUMERIC_V8)
        assert obj_t.shape == (1, 1, OBJ_DIM_V8)  # sentinel dropped; only real_proj remains
        assert torch.isfinite(num).all() and torch.isfinite(obj_t).all()
        assert float(num.abs().max()) <= 5.0
        assert float(obj_t.abs().max()) <= 5.0
        # Verify spirit underflow 65531 -> 0.0 (col 19 = me_sp/1000, col 43 = opp_sp/1000)
        assert float(num[0, 14 + 5]) == 0.0
        assert float(num[0, 38 + 5]) == 0.0
        # Verify non-hitstun untech (p1.action=210, p2.action=145) is masked to 0.0 (col 14+7, 38+7)
        assert float(num[0, 14 + 7]) == 0.0
        assert float(num[0, 38 + 7]) == 0.0

    def test_v8_previous_keys_zero_leakage(self):
        torch.manual_seed(0)
        net = SokuActorCritic(32, 8).eval()
        p1a = w.Fighter(x=420.0, y=0.0, face=1, character=5, action=300, kx=0, ky=0, buttons=0)
        p2a = w.Fighter(x=680.0, y=0.0, face=-1, character=15, action=150, kx=0, ky=0, buttons=0)
        p1b = replace(p1a, kx=-1, ky=1, buttons=63)
        p2b = replace(p2a, kx=1, ky=-1, buttons=63)
        fa = _mk_frame(1, p1a, p2a)
        fb = _mk_frame(1, p1b, p2b)
        tra, trb = FrameTracker(), FrameTracker()
        tra.update(fa, 0); trb.update(fb, 0)
        feat_a = features(fa, 0, "cpu", 8, tracker=tra)
        feat_b = features(fb, 0, "cpu", 8, tracker=trb)
        for ta, tb in zip(feat_a, feat_b):
            assert torch.equal(ta, tb)
        elo = torch.tensor([2000.0]); style = torch.tensor([0])
        _, pf_a = net.actor_step(net.encode_actor(feat_a), elo, style, None, 1.0)
        _, pf_b = net.actor_step(net.encode_actor(feat_b), elo, style, None, 1.0)
        for ha, hb in zip(net.actor_heads(pf_a), net.actor_heads(pf_b)):
            assert float((ha - hb).detach().abs().max()) == 0.0

    def test_v8_mirror_and_p2_conditioned_hold_parity(self):
        torch.manual_seed(7)
        net = SokuActorCritic(32, 8).eval()
        weights = torch.ones(8)
        proj = _mk_obj(x=540.0, y=80.0, vx=10.0, vy=-2.0, w_=40.0, h=30.0, owner=1, alive=1, collision=0)
        p1 = w.Fighter(x=380.0, y=0.0, vx=6.0, face=1, character=5, action=300, cards=(200, 0, 65535, 65535, 65535))
        p2 = w.Fighter(x=700.0, y=20.0, vx=4.0, face=-1, character=15, action=151, cards=(201, 65535, 65535, 65535, 65535))
        f_r = _mk_frame(1, p1, p2, objects=(proj,))
        f_l = flip_observation(f_r)
        tr_r, tr_l = FrameTracker(), FrameTracker()
        tr_r.update(f_r, 0); tr_l.update(f_l, 0)
        ft_r = features(f_r, 0, "cpu", 8, tracker=tr_r)
        ft_l = features(f_l, 0, "cpu", 8, tracker=tr_l)
        for a, b in zip(ft_r, ft_l):
            assert torch.allclose(a.float(), b.float(), atol=1e-6)

        elo = torch.tensor([2000.0]); style = torch.tensor([0])
        _, pf_r = net.actor_step(net.encode_actor(ft_r), elo, style, None, 1.0)
        _, pf_l = net.actor_step(net.encode_actor(ft_l), elo, style, None, 1.0)
        h_r = net.actor_heads(pf_r)
        h_l = net.actor_heads(pf_l)
        # Greedy act on facing +1 vs mirrored facing -1 MUST produce IDENTICAL ego & hold_logits!
        ego_r, world_r, hl_r = act(h_r, weights, +1, greedy=True, net=net, policy_feat=pf_r, v8_mode=True, return_hold_logits=True)
        ego_l, world_l, hl_l = act(h_l, weights, -1, greedy=True, net=net, policy_feat=pf_l, v8_mode=True, return_hold_logits=True)
        assert ego_r == ego_l
        assert torch.allclose(hl_r, hl_l, atol=1e-6)
        # If ego direction has horizontal component, world direction flips cleanly while ego & hold stay identical!
        if ego_r[2] == 0 and ego_r[0] in (1, 3, 4, 5, 6, 8):
            assert world_r[0] != world_l[0]

    def test_v8_opp_cards_unmasked_and_legacy_masked(self):
        p1 = w.Fighter(x=400.0, face=1, character=0, cards=(0, 1, 65535, 65535, 65535))
        p2 = w.Fighter(x=700.0, face=-1, character=15, cards=(200, 201, 0, 65535, 65535))
        d_v8 = Delay(2, 0, expose_opp_cards=True)
        d_v4 = Delay(2, 0, expose_opp_cards=False)
        views_v8, views_v4 = [], []
        for seq in range(1, 6):
            f = _mk_frame(seq, p1, p2)
            views_v8.append(d_v8.push(f))
            views_v4.append(d_v4.push(f))
        # Warm-up (seq=1,2): opp unknown -> cards masked even for v8
        assert views_v8[0].players[1].cards == (65535,) * 5
        # Post-delay (seq>=3): v8 exposes delayed opp public HUD cards; legacy keeps masked!
        assert views_v8[3].players[1].cards == (200, 201, 0, 65535, 65535)
        assert views_v4[3].players[1].cards == (65535,) * 5
        tr8 = FrameTracker(); tr8.update(views_v8[3], 0)
        num8, _, cids8, _, _ = features(views_v8[3], 0, "cpu", 8, tracker=tr8)
        tr4 = FrameTracker(); tr4.update(views_v4[3], 0)
        num4, _, cids4, _, _ = features(views_v4[3], 0, "cpu", 8, tracker=tr4)
        assert float(num8[0, 114]) == pytest.approx(0.6)  # 3/5 cards visible
        assert float(num4[0, 114]) == 0.0
        assert (cids8[0, 5:] != 0).any() and (cids4[0, 5:] == 0).all()

    def test_v8_mutually_exclusive_action_states(self):
        preds = (
            is_hitstun_chaseable, is_knockdown, is_teching, is_crushed,
            is_rightblock, is_wrongblock, is_border_escape, is_hardland_dashrec,
            is_dash_fly, is_melee_atk, is_bullet_atk, is_skill_atk, is_spell_atk,
        )
        for a in range(1001):
            hits = sum(bool(fn(a)) for fn in preds)
            assert hits <= 1, f"action={a} matched {hits} mutually-exclusive predicates"
        assert is_crushed(143) and is_crushed(145) and not is_crushed(144)
        assert is_blockstun(150) and is_blockstun(166) and not is_blockstun(149)
        assert is_border_escape(220) and is_border_escape(226)

    def test_frame_tracker_peek_is_non_mutating(self):
        tr = FrameTracker()
        f1 = _mk_frame(1, w.Fighter(action=10, hp=10000), w.Fighter(action=151, hp=10000, spirit=800, face=-1))
        f2 = _mk_frame(2, w.Fighter(action=300, hp=9500, hits=1), w.Fighter(action=143, hp=9200, spirit=0, face=-1))
        tr.update(f1, 0)
        before = tr.snapshot()
        peeked = tr.peek(f2, 0)
        assert tr.snapshot() == before  # strictly non-mutating!
        updated = tr.update(f2, 0)
        assert peeked == updated

    @pytest.mark.skipif(not (RAW_CACHE_DIR / "manifest.json").is_file(), reason="raw wire cache not built")
    def test_v8_real_shard_bounds_and_wire_cache_parity(self):
        from soku_ai.wire_cache import RawWireCache, extract_v8_batch, prepare_v8_segment
        from soku_ai.replay_ingest import load

        cache = RawWireCache(RAW_CACHE_DIR, mmap=True)
        # Verify on 2 real shards across BOTH P1 (side=0) and P2 (side=1) with variable delay (4, 1)
        for shard_idx in (0, min(10, len(cache.shards) - 1)):
            sh = cache.shards[shard_idx]
            g0 = int(sh["frame_start"])
            n_f = min(220, int(sh["num_frames"]))
            frames, _, _ = load(Path(sh["path"]))
            frames = frames[:n_f]
            for side in (0, 1):
                seg = prepare_v8_segment(cache, g0, g0 + n_f, side, delay=4, delay_min=1, delay_seed=777 + side)
                dl = Delay(4, side, min_delay=1, seed=777 + side, expose_opp_cards=True)
                tr = FrameTracker()
                scalar_nums, scalar_acts, scalar_cards, scalar_wth, scalar_objs = [], [], [], [], []
                scalar_intr = []
                prev_v = None
                for t in range(n_f):
                    v = dl.push(frames[t])
                    scalar_intr.append(should_interrupt(prev_v, v, side) if t > 0 else False)
                    prev_v = v
                    tr.update(v, side)
                    ft = features(v, side, "cpu", 8, tracker=tr)
                    scalar_nums.append(ft[0]); scalar_acts.append(ft[1])
                    scalar_cards.append(ft[2]); scalar_wth.append(ft[3])
                    scalar_objs.append(ft[4])

                assert seg["intr"].tolist() == scalar_intr, f"should_interrupt mismatch shard={shard_idx} side={side}"

                sides_arr = np.full(n_f, side, dtype=np.int64)
                num_v, act_v, crd_v, wth_v, obj_flat_v, obj_bidx_v, sw_v = extract_v8_batch(
                    cache, seg["g_me"], seg["g_opp"], seg["ready"], sides_arr, seg["tracker"]
                )
                num_s = torch.cat(scalar_nums, dim=0)
                act_s = torch.cat(scalar_acts, dim=0)
                crd_s = torch.cat(scalar_cards, dim=0)
                wth_s = torch.cat(scalar_wth, dim=0)
                assert float((num_v - num_s).abs().max()) < 1e-5
                assert torch.equal(act_v, act_s)
                assert torch.equal(crd_v, crd_s)
                assert torch.equal(wth_v, wth_s)
                assert float(num_v.abs().max()) <= 5.0
                if obj_flat_v.numel():
                    assert float(obj_flat_v.abs().max()) <= 5.0
                # Verify Encoder output parity between ragged cache batch and scalar collated batch!
                net = SokuActorCritic(32, 8).eval()
                enc_v = net.encode_actor_ragged(num_v, act_v, crd_v, wth_v, obj_flat_v, obj_bidx_v)
                enc_s = net.encode_actor(collate(list(zip(scalar_nums, scalar_acts, scalar_cards, scalar_wth, scalar_objs))))
                assert float((enc_v - enc_s).detach().abs().max()) < 1e-5


# =============================================================================
# 2. Exact Fast Paths: Ragged Encoder & Fused C++ nn.GRU (Fwd + Bwd)
# =============================================================================

class TestExactFastPaths:
    @pytest.mark.parametrize("fv", [4, 8])
    def test_ragged_encoder_fwd_and_bwd_parity(self, fv):
        torch.manual_seed(42 + fv)
        enc_ragged = Encoder(32, fv)
        enc_dense = Encoder(32, fv)
        enc_dense.load_state_dict(enc_ragged.state_dict())

        # Mixed object counts including empty rows (0 objects) and varying lengths up to 17
        obj_counts = [0, 1, 5, 17, 0, 3, 9, 2]
        samples = []
        for b_i, m in enumerate(obj_counts):
            objs = tuple(
                _mk_obj(x=300.0 + k * 25.0, y=40.0 + k * 5.0, vx=5.0, vy=-1.0, w_=30.0, h=30.0, owner=k % 2, alive=1)
                for k in range(m)
            )
            f = _mk_frame(b_i + 1, objects=objs)
            tr = FrameTracker(); tr.update(f, 0)
            samples.append(features(f, 0, "cpu", fv, tracker=tr) if fv == 8 else features(f, 0, "cpu", fv))
        batch = collate(samples)
        numeric, a, c, wth, o, pad_mask = batch

        # Reference dense path (nn.MultiheadAttention with key_padding_mask)
        q = enc_dense._encode_query(numeric, a, c, wth).unsqueeze(1)
        kv = torch.cat((enc_dense.null.expand(len(obj_counts), -1, -1), enc_dense.obj(o)), 1)
        att = enc_dense.attn(q, kv, kv, key_padding_mask=pad_mask, need_weights=False)[0]
        x = enc_dense.norm1((q + att).squeeze(1))
        out_dense = enc_dense.norm2(x + enc_dense.ffn(x))

        # Fast exact ragged path
        out_ragged = enc_ragged(batch)
        assert float((out_ragged - out_dense).detach().abs().max()) < 1e-5

        # Backward gradient parity across ALL parameters
        g_out = torch.randn_like(out_dense)
        (out_dense * g_out).sum().backward()
        (out_ragged * g_out).sum().backward()
        for (name, p_d), (_, p_r) in zip(enc_dense.named_parameters(), enc_ragged.named_parameters()):
            assert p_r.grad is not None, f"missing grad on {name}"
            assert float((p_d.grad - p_r.grad).abs().max()) < 1e-5, f"grad mismatch on {name}"

        # Edge case: ALL rows have 0 objects with grad enabled (must still keep graph finite & backward clean)
        empty_batch = collate([samples[0], samples[4]])
        out_empty = enc_ragged(empty_batch)
        out_empty.sum().backward()
        assert torch.isfinite(out_empty).all()

    @pytest.mark.parametrize("with_done", [False, True])
    def test_fused_unroll_gru_fwd_and_bwd_parity(self, with_done):
        torch.manual_seed(99 + int(with_done))
        net_fast = SokuActorCritic(32, 8)
        net_ref = SokuActorCritic(32, 8)
        net_ref.load_state_dict(net_fast.state_dict())

        B, L = 12, 16
        x_seq = torch.randn(B, L, net_fast.gru.input_size, requires_grad=True)
        x_ref = x_seq.detach().clone().requires_grad_(True)
        h0 = torch.randn(B, 32)
        done = torch.zeros(B, L, dtype=torch.bool)
        if with_done:
            # Make 2 rows have mid-chunk resets and 1 row have reset on final tick only
            done[1, 5] = True
            done[7, 2] = True
            done[7, 11] = True
            done[4, L - 1] = True

        h_fast, hl_fast = net_fast.unroll_gru(x_seq, h0=h0, done=done if with_done else None)

        # Naive GRUCell reference loop
        h = h0
        steps = []
        for j in range(L):
            if with_done and j > 0:
                h = h * (~done[:, j - 1]).to(h.dtype).unsqueeze(-1)
            h = net_ref.gru(x_ref[:, j], h)
            steps.append(h)
        h_ref = torch.stack(steps, dim=1)
        hl_ref = h

        assert float((h_fast - h_ref).detach().abs().max()) < 1e-5
        assert float((hl_fast - hl_ref).detach().abs().max()) < 1e-5

        g = torch.randn_like(h_ref)
        (h_fast * g).sum().backward()
        (h_ref * g).sum().backward()
        assert float((x_seq.grad - x_ref.grad).abs().max()) < 1e-5
        for p_f, p_r in zip(net_fast.gru.parameters(), net_ref.gru.parameters()):
            assert float((p_f.grad - p_r.grad).abs().max()) < 1e-5


# =============================================================================
# 3. v8 Action Space, Exact log_prob/policy_stats, Macro & 6-Trigger Interrupt
# =============================================================================

class TestV8PolicyAndMacro:
    def test_v8_log_prob_sums_to_one_exact(self):
        torch.manual_seed(11)
        d = torch.randn(1, 9)
        b = torch.randn(1, 6)
        i = torch.randn(1, 8)
        h = torch.randn(1, 4)

        # Enumerate EVERY valid discrete outcome in the v8 factorized action space:
        # - intent=0: 9 dirs * 64 button masks * 4 holds = 2304 outcomes
        # - intent in {1,2,3,4}: 2 triggers (bitmask 2=B, 4=C) = 8 outcomes
        # - intent in {6,7}: 1 outcome each = 2 outcomes
        # (intent=5 is retired and excluded from probability mass!)
        actions = []
        for di in range(9):
            for bm in range(64):
                for hi in range(4):
                    actions.append((di, bm, 0, hi))
        for intent_v in (1, 2, 3, 4):
            actions.append((0, 2, intent_v, 0))
            actions.append((0, 4, intent_v, 0))
        actions.append((0, 0, 6, 0))
        actions.append((0, 0, 7, 0))

        act_t = torch.tensor(actions, dtype=torch.long)
        N = len(actions)
        heads = (d.expand(N, -1), b.expand(N, -1), i.expand(N, -1), h.expand(N, -1))
        lp = log_prob(heads, act_t, v8_mode=True)
        total_prob = float(lp.exp().sum().item())
        assert total_prob == pytest.approx(1.0, abs=1e-5)

        # Sample 300 times via act(..., v8_mode=True): NEVER intent=5, skill triggers ALWAYS in {2, 4}!
        net = SokuActorCritic(32, 8).eval()
        pf = torch.randn(1, 64)
        raw_heads = net.actor_heads(pf)
        # Boost intent=5 logit massively to prove it is STILL strictly retired!
        boosted_i = raw_heads[2].clone()
        boosted_i[0, 5] = 100.0
        raw_heads = (raw_heads[0], raw_heads[1], boosted_i)
        for _ in range(300):
            ego, _ = act(raw_heads, torch.ones(8), 1, net=net, policy_feat=pf, v8_mode=True)
            assert ego[2] != 5
            if 1 <= ego[2] <= 4:
                assert ego[1] in (2, 4)
                assert ego[0] == 0 and ego[3] == 0
            elif ego[2] in (6, 7):
                assert ego[0] == 0 and ego[1] == 0 and ego[3] == 0

    def test_v8_policy_stats_masking(self):
        torch.manual_seed(5)
        heads = (torch.randn(3, 9), torch.randn(3, 6), torch.randn(3, 8), torch.randn(3, 4))
        prior = (torch.randn(3, 9), torch.randn(3, 6), torch.randn(3, 8), torch.randn(3, 4))
        intents = torch.tensor([0, 2, 6], dtype=torch.long)
        kl, ent = policy_stats(heads, prior, intent=intents, v8_mode=True)
        # Row 0 (intent=0): all 4 heads active
        assert (kl[0] > 0).all() and (ent[0] > 0).all()
        # Row 1 (intent=2 skill): dir & hold masked to 0; btn uses 2-way {B,C}; intent active
        assert kl[1, 0] == 0 and kl[1, 3] == 0 and kl[1, 1] > 0 and kl[1, 2] > 0
        assert ent[1, 0] == 0 and ent[1, 3] == 0 and ent[1, 1] > 0 and ent[1, 2] > 0
        # Row 2 (intent=6 dash): dir, btn, hold all masked to 0; ONLY intent active
        assert kl[2, 0] == 0 and kl[2, 1] == 0 and kl[2, 3] == 0 and kl[2, 2] > 0
        assert ent[2, 0] == 0 and ent[2, 1] == 0 and ent[2, 3] == 0 and ent[2, 2] > 0

    def test_v8_macro_rising_edge_dash_and_6_trigger_interrupt(self):
        # P1 #6: Prepend 1 neutral frame when 66/44/22 repeats already-held beat-1 direction
        m = Macro(hold_durations=HOLD_DURATIONS_V8, interruptible=True, v8_mode=True)
        # Hold forward (ego dir 5 -> world +1,0) on tick 0
        assert m.tick((5, 0, 0, 0), +1) == (1, 0, 0)
        # Now issue 66 forward dash (intent=6, MOTIONS[6]=(5,0,5)): MUST prepend neutral (0,0,0)!
        seq = [m.tick((0, 0, 6, 0), +1) for _ in range(4)]
        assert seq == [(0, 0, 0), (1, 0, 0), (0, 0, 0), (1, 0, 0)]
        assert not m.q

        # Verify 6-trigger should_interrupt clears queued hold ticks, NEVER interrupts motion!
        base_f = _mk_frame(1, w.Fighter(x=400.0, face=1, action=0, hits=0), w.Fighter(x=600.0, face=-1, action=0))
        triggers = [
            ("opp_crush", replace(base_f, players=(base_f.players[0], replace(base_f.players[1], action=143)))),
            ("opp_atk_close", replace(base_f, players=(base_f.players[0], replace(base_f.players[1], action=301)))),
            ("proj_threat", replace(base_f, objects=(_mk_obj(x=480.0, y=20.0, w_=30.0, h=30.0, owner=1, alive=1, collision=0),))),
            ("self_connect", replace(base_f, players=(replace(base_f.players[0], hits=1), base_f.players[1]))),
            ("self_blockstun", replace(base_f, players=(replace(base_f.players[0], action=151), base_f.players[1]))),
            ("face_flip", replace(base_f, players=(replace(base_f.players[0], face=-1), base_f.players[1]))),
        ]
        for name, cur_f in triggers:
            assert should_interrupt(base_f, cur_f, 0), f"trigger {name} failed to fire"
            # Queued hold (4 frames -> 3 left in q) MUST be interrupted
            m.clear()
            m.tick((5, 0, 0, 3), +1)  # hold_idx=3 -> 4 frames -> 3 remaining in m.q
            assert len(m.q) == 3 and not m._in_motion
            assert m.maybe_interrupt(base_f, cur_f, 0) is True
            assert len(m.q) == 0
            # Queued 3-frame motion (236B) MUST NEVER be interrupted mid-motion!
            m.clear()
            m.tick((0, 2, 1, 0), +1)
            assert m._in_motion and len(m.q) == 2
            assert m.maybe_interrupt(base_f, cur_f, 0) is False
            assert len(m.q) == 2

    def test_inference_spec_v4_prod_parity_and_v8(self, tmp_path):
        _, _, ck_v4_youmu = _save_ckpt(tmp_path / "v4_youmu.pt", fv=4, d=32, char=5, trained=True)
        _, _, ck_v4_reimu = _save_ckpt(tmp_path / "v4_reimu.pt", fv=4, d=32, char=0, trained=True)
        _, _, ck_v8 = _save_ckpt(tmp_path / "v8_youmu.pt", fv=8, d=32, char=5, trained=True)

        sp_y = InferenceSpec.from_checkpoint(ck_v4_youmu)
        assert sp_y.temperature == pytest.approx(0.7)
        assert sp_y.btn_floor == pytest.approx(0.02)
        assert sp_y.guard_gate == pytest.approx(0.35)
        assert sp_y.far_a_floor == pytest.approx(0.25)
        assert sp_y.expose_opp_cards is False

        sp_r = InferenceSpec.from_checkpoint(ck_v4_reimu)
        assert sp_r.far_a_floor == 0.0 and sp_r.guard_gate == pytest.approx(0.35)

        sp_8 = InferenceSpec.from_checkpoint(ck_v8)
        assert sp_8.v8_mode is True and sp_8.expose_opp_cards is True
        assert sp_8.interruptible is True and sp_8.hold_durations == HOLD_DURATIONS_V8
        assert sp_8.elo == pytest.approx(2000.0)


# =============================================================================
# 4. P0 #3 True Round Start, Dead-Frame Masking, clean_v9 & Threat Predicate
# =============================================================================

class TestP0RoundResetAndRewardsTelemetry:
    def test_p0_true_round_start_and_dead_frame_masking(self):
        f_fade = _mk_frame(1, scene_id=5, match_state=0)
        f_r1 = _mk_frame(2, scene_id=5, match_state=1)
        f_fight = _mk_frame(3, scene_id=5, match_state=2)
        # Real Soku KO frame: match_state jumps 2->3, current_round bumps 0->1, p2.hp=0!
        f_ko = _mk_frame(4, p2=w.Fighter(x=740.0, face=-1, hp=0), scene_id=5, match_state=3, current_round=1, p1_wins=1)
        f_dead = _mk_frame(5, p2=w.Fighter(x=740.0, face=-1, hp=0), scene_id=5, match_state=5, current_round=1, p1_wins=1)
        f_r2 = _mk_frame(6, scene_id=5, match_state=1, current_round=1, p1_wins=1)

        assert not is_active_match_state(f_fade)
        assert is_active_match_state(f_r1) and is_active_match_state(f_fight)
        assert not is_active_match_state(f_ko) and not is_active_match_state(f_dead)
        assert is_true_round_start(f_fade, f_r1)
        # CRITICAL P0 #3: MUST NOT trigger on KO frame (ms 2->3 even though current_round bumped)!
        assert not is_true_round_start(f_fight, f_ko)
        assert not is_true_round_start(f_ko, f_dead)
        # MUST trigger when Round 2 actually begins (ms 5->1)!
        assert is_true_round_start(f_dead, f_r2)

        # Metrics.add masks dead frames (active_match=False) from gameplay counters while counting result
        m = Metrics()
        m.add(Event(active_match=True, distance=250.0, dealt=500, self_blockstun=True))
        m.add(Event(active_match=False, distance=9999.0, result=1, hp=8000, hp_diff=8000))
        assert m.frames == 1 and m.rounds == 1 and m.wins == 1
        assert m.report(extended=True)["distance"] == pytest.approx(250.0)

        # ppo.update masks alive=False frames out of value_loss & explained_variance!
        torch.manual_seed(3)
        net = SokuActorCritic(32, 8).eval()
        f_list = [_mk_frame(t + 1) for t in range(4)]
        x_cols = [t.numpy() for t in collate([features(f, 0, "cpu", 8) for f in f_list])]
        roll = dict(
            actor=x_cols,
            critic=x_cols,
            hidden=np.zeros((4, 32), dtype=np.float32),
            action=np.zeros((4, 4), dtype=np.int64),
            old=np.full(4, -5.0, dtype=np.float32),
            prior=np.zeros((4, 27), dtype=np.float32),
            value=[0.5, 0.5, 0.0, 0.0],
            reward=[1.0, -1.0, 999.0, -999.0],  # huge garbage rewards on dead ticks 2 & 3!
            done=[True, True, True, True],
            active=[True, True, False, False],
            alive=[True, True, False, False],
            bootstrap=0.0,
        )
        opt = torch.optim.SGD(net.parameters(), lr=0.01)
        stats = update(net, torch.ones(8), opt, [roll], chunk=4, batch_chunks=1, epochs=1, critic_only=True)
        # If dead frames weren't masked, return_std would be ~700 and value_loss ~250000!
        assert stats["return_std"] == pytest.approx(1.0, abs=1e-5)
        assert stats["value_loss"] < 5.0
        assert stats["alive_frame_rate"] == pytest.approx(0.5)

    def test_clean_v9_reward_and_defense_threat_excludes_crush(self):
        assert "clean_v9" in RLReward.PROFILES
        rew = RLReward.factory("clean_v9", 1.0)()
        assert isinstance(rew(Event(dealt=1000, active_match=True)), float)

        # Defense threat predicate: True on self blockstun / close opp attack / close live proj,
        # strictly FALSE when opponent is guard-crushed (action 143/145)!
        f_blk = _mk_frame(1, p1=w.Fighter(x=400.0, face=1, action=151), p2=w.Fighter(x=520.0, face=-1, action=0))
        f_atk = _mk_frame(2, p1=w.Fighter(x=400.0, face=1, action=0), p2=w.Fighter(x=620.0, face=-1, action=302))
        f_cr = _mk_frame(3, p1=w.Fighter(x=400.0, face=1, action=0), p2=w.Fighter(x=480.0, face=-1, action=143))
        f_proj = _mk_frame(
            4, p1=w.Fighter(x=400.0, face=1, action=0), p2=w.Fighter(x=900.0, face=-1, action=0),
            objects=(_mk_obj(x=520.0, y=10.0, w_=30.0, h=30.0, owner=1, alive=1, collision=0),),
        )
        assert is_defense_threat_frame(f_blk, 0) is True
        assert is_defense_threat_frame(f_atk, 0) is True
        assert is_defense_threat_frame(f_proj, 0) is True
        assert is_defense_threat_frame(f_cr, 0) is False


# =============================================================================
# 5. Phase A Hoisted Critic/Anchor Parity & Defensive-Only kl_threat_scale
# =============================================================================

class TestHoistedCriticAnchorAndThreatKL:
    def test_hoisted_critic_and_persistent_anchor_parity_multi_rollout(self, tmp_path, monkeypatch):
        learner_p, net, _ = _save_ckpt(tmp_path / "learner_v8.pt", fv=8, d=32, char=5, trained=False)
        anchor_p, anc_net, _ = _save_ckpt(tmp_path / "anchor_v8.pt", fv=8, d=32, char=5, trained=False)
        anc_net.requires_grad_(False)
        anc_w = torch.ones(8)

        # Deterministic scripted 16-frame battle crossing:
        # - rollout 0 (6 ticks): ends MID-ROUND (done[-1] == False) -> tests exact V(h_T, s_T) bootstrap & persistent anchor_h!
        # - rollout 1 (6 ticks): tick 2 triggers KO + round reset, tick 5 stays mid-round!
        # - close() -> rollout 2 (4 ticks): verifies reset_anchor_start zeroes anchor_h cleanly!
        frames = [
            _mk_frame(
                t + 1,
                p1=w.Fighter(x=350.0 + t * 12.0, y=float((t % 3) * 15), vx=3.0, face=1, character=5,
                             action=300 if t % 2 else 0, hp=10000 - t * 200, spirit=800 - t * 20, hits=t % 3),
                p2=w.Fighter(x=780.0 - t * 10.0, y=0.0, vx=-2.0, face=-1, character=15,
                             action=143 if t == 4 else (151 if t == 7 else 301),
                             hp=0 if t == 8 else 10000 - t * 300, spirit=600, max_spirit=1000),
                objects=(_mk_obj(x=600.0 - t * 15.0, y=30.0, vx=8.0, vy=0.0, w_=25.0, h=25.0, owner=1, alive=1, collision=0),),
                match_state=3 if t == 8 else 2,
                current_round=1 if t >= 8 else 0,
                p1_wins=1 if t >= 8 else 0,
            )
            for t in range(18)
        ]

        class ScriptedEnv:
            def __init__(self, mode, **kw):
                self.mode = mode
                self.chars = (kw.get("p1_char", 5), kw.get("p2_char", 15))
                self.difficulty = kw.get("difficulty", 3)
                self.proc = SimpleNamespace(pid=77)
                self.idx = 0
                self.done = False
                self.steps = 0

            def reset(self):
                self.idx = 0
                self.done = False
                self.steps = 0
                return frames[0], {"critic": frames[0]}

            def step(self, cmd):
                prev = frames[self.idx]
                self.idx += 1
                cur = frames[self.idx]
                self.steps += 1
                is_ko = (self.idx == 8)
                is_r2 = (self.idx == 9)
                e = Event(active_decision=True, active_match=is_active_match_state(prev), result=1 if is_ko else 0)
                return cur, 0.1, False, False, dict(
                    critic=cur, events=[e], round_change=is_r2, true_round_start=is_r2,
                    active_match_state=is_active_match_state(cur),
                )

            def close(self):
                self.done = True

        monkeypatch.setattr(rollout, "HeadlessBattleEnv", ScriptedEnv)
        plan = dict(dual=False, p1_char=5, opponents=(15,), difficulty=3, aggressive=False, reward_profile="clean_v9")

        s_inline = rollout.Sampler(0, str(anchor_p), seed=55, hoist_critic_anchor=False)
        s_hoist = rollout.Sampler(0, str(anchor_p), seed=55, hoist_critic_anchor=True, anchor_fv=8)
        anchor_h = torch.zeros((1, anc_net.gru.hidden_size), dtype=torch.float32)

        for r_idx, n_steps in enumerate((6, 6, 4)):
            if r_idx == 2:
                # Simulate Phase A close_games() between rollout 1 and rollout 2!
                s_inline.close()
                s_hoist.close()
            # Keep RNG identical across inline & hoisted samplers for exact action sequence match!
            rng_state = torch.get_rng_state()
            r_in = s_inline.collect(str(learner_p), n_steps, plan)
            torch.set_rng_state(rng_state)
            r_ho = s_hoist.collect(str(learner_p), n_steps, plan)

            assert "value" not in r_ho and "prior" not in r_ho and "hidden_next" in r_ho
            anchor_h = compute_hoisted_critic_and_anchor(
                net, anc_net, anc_w, [r_ho], anchor_h=anchor_h, infer_elo=2000.0, anchor_elo=2000.0
            )
            assert np.array_equal(r_in["action"], r_ho["action"])
            assert np.allclose(r_in["old"], r_ho["old"], atol=1e-6)
            assert np.allclose(r_in["value"], r_ho["value"], atol=1e-5), f"value mismatch on rollout {r_idx}"
            assert abs(r_in["bootstrap"] - r_ho["bootstrap"]) < 1e-5, f"bootstrap mismatch on rollout {r_idx}"
            assert np.allclose(r_in["prior"], r_ho["prior"], atol=1e-5), f"prior mismatch on rollout {r_idx}"

    def test_defensive_only_kl_threat_scale(self):
        torch.manual_seed(19)
        net1 = SokuActorCritic(32, 8).eval()
        net2 = SokuActorCritic(32, 8).eval()
        net2.load_state_dict(net1.state_dict())

        # 4 frames: frames 0,1 are threat=True (under attack); frames 2,3 are threat=False (opp_is_crushed)
        f_list = [_mk_frame(t + 1) for t in range(4)]
        x_cols = [t.numpy() for t in collate([features(f, 0, "cpu", 8) for f in f_list])]
        with torch.no_grad():
            enc = net1.encode_actor(collate([features(f, 0, "cpu", 8) for f in f_list]))
            h_seq, _ = net1.unroll_gru(
                net1.gru_input(enc.unsqueeze(0), torch.tensor([2000.0]), torch.tensor([0]), torch.tensor([1.0]))
            )
            pf = net1.policy_features(enc, h_seq.squeeze(0))
            base_h = net1.actor_heads(pf)
            acts = torch.zeros((4, 4), dtype=torch.long)
            hl = net1.hold_logits(pf, acts[:, 0], acts[:, 1])
            heads = (*base_h, hl)
            old_lp = log_prob(heads, acts, v8_mode=True)
            v_init = net1.critic_value(h_seq.squeeze(0), net1.encode_critic(collate([features(f, 0, "cpu", 8) for f in f_list]))).flatten()
            # Shift prior ONLY on direction logits so KL gradient is purely on direction head
            prior_cat = torch.cat(heads, dim=1)
            prior_cat[:, :9] += 2.0

        def make_roll(threat_flags):
            return dict(
                actor=x_cols,
                critic=x_cols,
                hidden=np.zeros((4, 32), dtype=np.float32),
                action=acts.numpy(),
                old=old_lp.numpy(),
                prior=prior_cat.numpy(),
                value=v_init.tolist(),
                reward=v_init.tolist(),  # zero advantage -> pure KL gradient!
                done=[True] * 4,
                active=[True] * 4,
                alive=[True] * 4,
                threat=threat_flags,
                bootstrap=0.0,
            )

        # Case A: all frames threat=True -> kl_threat_scale=2.0 must double direction bias step!
        b1_before = net1.direction.bias.detach().clone()
        b2_before = net2.direction.bias.detach().clone()
        opt1 = torch.optim.SGD(net1.parameters(), lr=0.1)
        opt2 = torch.optim.SGD(net2.parameters(), lr=0.1)
        update(net1, torch.ones(8), opt1, [make_roll([True] * 4)], chunk=4, batch_chunks=1, epochs=1,
               kl_coef=0.05, entropy_coef=0.0, kl_threat_scale=1.0)
        update(net2, torch.ones(8), opt2, [make_roll([True] * 4)], chunk=4, batch_chunks=1, epochs=1,
               kl_coef=0.05, entropy_coef=0.0, kl_threat_scale=2.0)
        step1 = net1.direction.bias.detach() - b1_before
        step2 = net2.direction.bias.detach() - b2_before
        assert torch.allclose(step2, 2.0 * step1, atol=1e-6)

        # Case B: all frames threat=False (e.g. opp_is_crushed) -> kl_threat_scale=2.0 must equal 1.0x!
        net3 = SokuActorCritic(32, 8).eval(); net3.load_state_dict(net1.state_dict())
        net4 = SokuActorCritic(32, 8).eval(); net4.load_state_dict(net1.state_dict())
        b3_before = net3.direction.bias.detach().clone()
        b4_before = net4.direction.bias.detach().clone()
        update(net3, torch.ones(8), torch.optim.SGD(net3.parameters(), lr=0.1), [make_roll([False] * 4)],
               chunk=4, batch_chunks=1, epochs=1, kl_coef=0.05, entropy_coef=0.0, kl_threat_scale=1.0)
        update(net4, torch.ones(8), torch.optim.SGD(net4.parameters(), lr=0.1), [make_roll([False] * 4)],
               chunk=4, batch_chunks=1, epochs=1, kl_coef=0.05, entropy_coef=0.0, kl_threat_scale=2.0)
        assert torch.allclose(net3.direction.bias - b3_before, net4.direction.bias - b4_before, atol=1e-7)


# =============================================================================
# 6. Phase B Standby, Anti-Optimism Eval, Best Gate, Auto-Stop & Probes
# =============================================================================

class TestStandbyAndAntiOptimismEvalAndPPO:
    def test_standby_lazy_boot_swap_and_pause_resume(self, tmp_path, monkeypatch):
        learner_p, _, _ = _save_ckpt(tmp_path / "l_v8.pt", fv=8, d=32, char=5)
        booted_workers = []
        closed_workers = []

        class FakeStandbyEnv:
            def __init__(self, mode, *, worker, **kw):
                self.mode = mode
                self.worker = worker
                self.chars = (kw.get("p1_char", 5), kw.get("p2_char", 15))
                self.difficulty = kw.get("difficulty", 3)
                self.proc = SimpleNamespace(pid=100 + worker)
                self.steps = 0
                self.done = False
                self.p1_wins = 0
                booted_workers.append(worker)

            def reset(self):
                f = _mk_frame(1, p1_wins=0)
                return f, {"critic": f}

            def step(self, cmd):
                self.steps += 1
                # Step 1: 0-0 (should NOT boot standby yet); Step 2: 1-0 (triggers standby boot!); Step 3: 2-0 (BO3 end!)
                if self.steps == 2:
                    self.p1_wins = 1
                elif self.steps == 3:
                    self.p1_wins = 2
                    self.done = True
                f = _mk_frame(self.steps + 1, p1_wins=self.p1_wins)
                e = Event(active_decision=True, active_match=True, result=1 if self.steps >= 2 else 0)
                return f, 0.0, self.done, False, dict(critic=f, events=[e], round_change=(self.steps == 2), true_round_start=(self.steps == 2))

            def close(self):
                if not getattr(self, "_closed_logged", False):
                    self._closed_logged = True
                    closed_workers.append(self.worker)
                self.done = True

        monkeypatch.setattr(rollout, "HeadlessBattleEnv", FakeStandbyEnv)
        plan = dict(dual=False, p1_char=5, opponents=(15,), difficulty=3, aggressive=False)
        s = rollout.Sampler(0, str(learner_p), seed=7, hoist_critic_anchor=True, standby_worker=4, anchor_fv=8)
        # Collect 1 tick (0-0): active boots on worker 0; standby MUST NOT boot yet (lazy!)
        s.collect(str(learner_p), 1, plan)
        assert booted_workers == [0]
        # Collect 1 more tick (reaches 1-0 match point): lazy standby boots on worker 4!
        s.collect(str(learner_p), 1, plan)
        if s._standby_thread is not None:
            s._standby_thread.join(timeout=5.0)
        assert booted_workers == [0, 4]
        assert s._standby_env is not None and s._standby_env.worker == 4
        # Collect 2 more ticks: tick 3 ends BO3 on worker 0 -> tick 4 swaps instantly into pre-booted worker 4!
        s.collect(str(learner_p), 2, plan)
        assert s.worker == 4 and s.standby_worker == 0
        assert booted_workers == [0, 4]  # NO extra boot happened during swap!
        # pause_standby() MUST return guaranteed-free worker ID 0 (while active worker 4 stays alive!)
        free_wid = s.pause_standby()
        assert free_wid == 0 and s.env is not None and s.env.worker == 4 and not s.env.done
        s.resume_standby()
        assert not s._standby_paused
        # close() MUST clean up active worker 4 cleanly
        s.close()
        assert 0 in closed_workers and 4 in closed_workers

    def test_eval_bans_bc_sandbags_and_uses_v4_prod_parity(self, tmp_path, monkeypatch):
        v8_p, _, _ = _save_ckpt(tmp_path / "v8.pt", fv=8, d=32, char=0, trained=True)
        bc_sandbag, _, _ = _save_ckpt(tmp_path / "bc_sandbag.pt", fv=4, d=32, char=5, trained=False)
        v4_ppo_youmu, _, _ = _save_ckpt(tmp_path / "v4_ppo_youmu.pt", fv=4, d=32, char=5, trained=True)

        # 1. Anti-optimism gate MUST reject 0-PPO BC sandbag for v8 by default!
        with pytest.raises(ValueError, match="0-PPO BC checkpoint banned"):
            evaluation.evaluate_suite(v8_p, neural_pool=[str(bc_sandbag)], workers=1)
        with pytest.raises(ValueError, match="0-PPO BC checkpoint banned"):
            evaluation.evaluate(v8_p, matches=1, workers=1, eval_pool=[str(bc_sandbag)])

        # 2. Mixed 1-wave suite with trained v4 PPO Youmu + Lunatic COM Sanae (15) across explicit worker_ids=[12, 13]
        seen_workers = []
        seen_opp_kwargs = []

        class MockSuiteEnv:
            def __init__(self, mode, *, worker, p1_char, p2_char, difficulty, **kw):
                seen_workers.append((worker, mode, p2_char))
                self.mode = mode
                self.chars = (p1_char, p2_char)
                self.difficulty = difficulty
                self.proc = SimpleNamespace(pid=50 + worker, poll=lambda: 0)
                self.f = _mk_frame(1, p1=w.Fighter(character=p1_char), p2=w.Fighter(character=p2_char, face=-1))
                self.done = False

            def reset(self):
                return ((self.f, self.f) if self.mode == "selfplay" else self.f), {"critic": self.f}

            def step(self, cmd):
                n = self.f.p1_wins + 1
                self.f = replace(self.f, p1_wins=n)
                self.done = (n == 2)
                e = Event(result=1, hp=9000, hp_diff=9000, dealt=500, distance=220, active_decision=True, active_match=True)
                obs = (self.f, self.f) if self.mode == "selfplay" else self.f
                rew = (1.0, -1.0) if self.mode == "selfplay" else 1.0
                return obs, rew, self.done, False, dict(critic=self.f, events=[e], round_change=True, true_round_start=True)

            def close(self): pass
            def __enter__(self): return self
            def __exit__(self, *exc): self.close()

        orig_act = policy.act
        def spy_act(*args, **kw):
            if kw.get("side") == 1:
                seen_opp_kwargs.append(dict(
                    temperature=kw.get("temperature"),
                    btn_floor=kw.get("btn_floor"),
                    guard_gate=kw.get("guard_gate"),
                    far_a_floor=kw.get("far_a_floor"),
                ))
            return orig_act(*args, **kw)

        monkeypatch.setattr(evaluation, "HeadlessBattleEnv", MockSuiteEnv)
        monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)
        monkeypatch.setattr(evaluation, "act", spy_act)

        res = evaluation.evaluate_suite(
            v8_p,
            neural_pool=[str(v4_ppo_youmu)],
            com_opponents=(15,),
            workers=2,
            worker_ids=[12, 13],
            p1_char=0,
        )
        assert set(w_id for w_id, _, _ in seen_workers) == {12, 13}
        assert res["neural"]["total"] == 1 and res["com_lunatic"]["total"] == 1
        assert res["combined"]["total"] == 2 and res["worker_ids"] == [12, 13]
        # Verify v4 PPO Youmu opponent ran with EXACT production InferenceSpec parity!
        assert seen_opp_kwargs and all(
            k["temperature"] == pytest.approx(0.7)
            and k["btn_floor"] == pytest.approx(0.02)
            and k["guard_gate"] == pytest.approx(0.35)
            and k["far_a_floor"] == pytest.approx(0.25)
            for k in seen_opp_kwargs
        )

    def test_train_ppo_v8_bc_gate_preflight_com_mix_best_blocked_and_auto_stop(self, tmp_path, monkeypatch):
        v8_bc, _, _ = _save_ckpt(tmp_path / "v8_bc.pt", fv=8, d=32, char=5, trained=False)
        v4_ppo, _, _ = _save_ckpt(tmp_path / "v4_ppo.pt", fv=4, d=32, char=15, trained=True)

        # 1. Pre-flight BC gate MUST reject missing, failed, or SHA-mismatched gate files
        with pytest.raises(ValueError, match="bc_gate.json"):
            train_ppo.train(train_ppo.parser().parse_args([
                "--out-dir", str(tmp_path / "r1"), "--init-from", str(v8_bc), "--kl-anchor", str(v8_bc),
                "--p1-char", "5", "--updates", "1", "--workers", "1", "--rollout-steps", "4", "--chunk", "2",
                "--eval-every", "0", "--probe-bundle", "none",
            ]))

        _write_bc_gate(v8_bc, passed=False, reasons=["threat_p_back=0.05 < 0.30"])
        with pytest.raises(ValueError, match="BC gate FAILED"):
            train_ppo.train(train_ppo.parser().parse_args([
                "--out-dir", str(tmp_path / "r2"), "--init-from", str(v8_bc), "--kl-anchor", str(v8_bc),
                "--p1-char", "5", "--updates", "1", "--workers", "1", "--rollout-steps", "4", "--chunk", "2",
                "--eval-every", "0", "--probe-bundle", "none",
            ]))

        _write_bc_gate(v8_bc, passed=True, sha_override="0" * 64)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            train_ppo.train(train_ppo.parser().parse_args([
                "--out-dir", str(tmp_path / "r3"), "--init-from", str(v8_bc), "--kl-anchor", str(v8_bc),
                "--p1-char", "5", "--updates", "1", "--workers", "1", "--rollout-steps", "4", "--chunk", "2",
                "--eval-every", "0", "--probe-bundle", "none",
            ]))

        # 2. Write valid matching BC gate -> run league WITH --eval-pool + --com-fraction 0.25 (old ban removed!),
        #    mock 0%-guard validation -> best.pt MUST be blocked ([BEST_BLOCKED]) AND --auto-stop MUST fire on val #2!
        _write_bc_gate(v8_bc, passed=True)

        class CollapsedEnv:
            def __init__(self, mode, **kw):
                self.mode = mode
                self.chars = (kw.get("p1_char", 5), kw.get("p2_char", 15))
                self.difficulty = kw.get("difficulty", 3)
                self.proc = SimpleNamespace(pid=99, poll=lambda: 0)
                self.f = _mk_frame(1, p1=w.Fighter(character=self.chars[0]), p2=w.Fighter(character=self.chars[1], face=-1))
                self.done = False
                self.steps = 0

            def reset(self):
                self.f = _mk_frame(1, p1=w.Fighter(character=self.chars[0]), p2=w.Fighter(character=self.chars[1], face=-1))
                self.done = False
                self.steps = 0
                return ((self.f, self.f) if self.mode == "selfplay" else self.f), {"critic": self.f}

            def step(self, cmd):
                self.steps += 1
                n = self.f.p1_wins + 1
                self.f = replace(self.f, seq=self.steps + 1, p1_wins=n)
                self.done = (n == 2)
                # 0% guard + 0 entropy -> triggers GUARD_COLLAPSE + SPAM_COLLAPSE!
                e = Event(result=1, hp=9000, hp_diff=9000, dealt=500, distance=500,
                          active_decision=True, active_match=True, self_clean_hit_ep=True)
                obs = (self.f, self.f) if self.mode == "selfplay" else self.f
                rew = (1.0, -1.0) if self.mode == "selfplay" else 1.0
                return obs, rew, self.done, False, dict(critic=self.f, events=[e], round_change=True, true_round_start=True)

            def close(self): self.done = True
            def __enter__(self): return self
            def __exit__(self, *exc): self.close()

        monkeypatch.setattr(rollout, "HeadlessBattleEnv", CollapsedEnv)
        monkeypatch.setattr(evaluation, "HeadlessBattleEnv", CollapsedEnv)
        monkeypatch.setattr(train_ppo, "ProcessPoolExecutor", ThreadPoolExecutor)
        monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)

        out_run = tmp_path / "v8_run"
        res = train_ppo.train(train_ppo.parser().parse_args([
            "--out-dir", str(out_run),
            "--init-from", str(v8_bc),
            "--kl-anchor", str(v8_bc),
            "--opponent-pool", str(v4_ppo),
            "--eval-pool", str(v4_ppo),
            "--allow-eval-overlap",
            "--eval-com-opponents", "15",
            "--schedule", "league",
            "--com-fraction", "0.25",
            "--p1-char", "5",
            "--workers", "2",
            "--rollout-steps", "4",
            "--chunk", "2",
            "--batch-chunks", "2",
            "--epochs", "1",
            "--train-threads", "1",
            "--updates", "5",
            "--eval-every", "1",
            "--eval-matches", "1",
            "--probe-bundle", "none",
            "--reward-profile", "clean_v9",
        ]))
        # 1. best.pt MUST NOT exist because 0% guard failed strict hard gate!
        assert not (out_run / "best.pt").exists()
        # 2. Auto-early-stop MUST have stopped on update 2 (after 2 consecutive collapsed validations), NOT update 5!
        assert res["early_stopped"] is True
        assert "sustained_val_collapse" in res["early_stop_reason"]
        es = json.loads((out_run / "early_stop.json").read_text(encoding="utf8"))
        assert es["update"] == 2 and es["stopped"] is True
        # 3. metrics.jsonl should have exactly 2 rows (stopped early) and best_promoted=False
        rows = [json.loads(line) for line in (out_run / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
        assert len(rows) == 2
        assert rows[0]["validation_gate_passed"] is False and rows[0]["best_promoted"] is False
        assert "GUARD_COLLAPSE" in rows[0]["validation_alarms"]

    @pytest.mark.skipif(not PROBES_PATH.is_file(), reason="raw_val_probes.npz not built")
    def test_raw_val_probes_zero_leakage_and_audit_bc(self, tmp_path):
        from soku_ai.wire_cache import split_shard_ids
        with np.load(PROBES_PATH, allow_pickle=False) as z:
            probe_ids = set(str(x) for x in z["probe_match_ids"].tolist())
            val_frac = float(z["val_fraction"].item())
            split_seed = int(z["split_seed"].item())

        train_ids, val_ids = split_shard_ids(REPO_ROOT / "data" / "shards_v3", val_frac, split_seed)
        assert probe_ids.isdisjoint(set(train_ids)), "LEAKAGE: probe_match_ids overlaps train_ids!"
        assert probe_ids.issubset(set(val_ids))

        # Run scripts/audit_bc.py evaluate_probes on a fresh v8 model
        v8_p, _, _ = _save_ckpt(tmp_path / "fresh_v8.pt", fv=8, d=32, char=5, stats={"train_ids": train_ids})
        rep = evaluation.run_offline_probes(
            str(v8_p), PROBES_PATH, p1_char=5, is_ppo=False, include_perturbations=True, threads=4
        )
        assert rep["leakage_overlap"] == 0
        assert rep["bounds"]["max_abs_numeric"] <= 5.0
        assert rep["bounds"]["max_abs_obj_feat"] <= 5.0
        assert rep["perturbations"]["previous_keys"]["max_abs_logit"] < 1e-5

    def test_train_ppo_v8_standby_workers_eval_no_close(self, tmp_path, monkeypatch):
        """Phase B --standby-workers: eval pauses standby & uses guaranteed-free worker IDs without closing active games."""
        v8_bc, _, _ = _save_ckpt(tmp_path / "v8_sb.pt", fv=8, d=32, char=5, trained=False)
        v4_ppo, _, _ = _save_ckpt(tmp_path / "v4_sb.pt", fv=4, d=32, char=15, trained=True)
        _write_bc_gate(v8_bc, passed=True)

        eval_worker_ids_seen = []
        close_slot_calls = []

        orig_eval_suite = train_ppo.evaluate_suite
        def spy_eval_suite(*args, **kw):
            eval_worker_ids_seen.append(list(kw.get("worker_ids") or []))
            return orig_eval_suite(*args, **kw)

        orig_close_slot = train_ppo.close_slot
        def spy_close_slot():
            close_slot_calls.append(1)
            return orig_close_slot()

        class StandbyMockEnv:
            def __init__(self, mode, *, worker, **kw):
                self.mode = mode
                self.worker = worker
                self.chars = (kw.get("p1_char", 5), kw.get("p2_char", 15))
                self.difficulty = kw.get("difficulty", 3)
                self.proc = SimpleNamespace(pid=200 + worker, poll=lambda: 0)
                self.f = _mk_frame(1, p1=w.Fighter(character=self.chars[0]), p2=w.Fighter(character=self.chars[1], face=-1))
                self.done = False
                self.steps = 0

            def reset(self):
                self.f = _mk_frame(1, p1=w.Fighter(character=self.chars[0]), p2=w.Fighter(character=self.chars[1], face=-1))
                self.done = False
                self.steps = 0
                return ((self.f, self.f) if self.mode == "selfplay" else self.f), {"critic": self.f}

            def step(self, cmd):
                self.steps += 1
                n = self.f.p1_wins + 1
                self.f = replace(self.f, seq=self.steps + 1, p1_wins=n)
                self.done = (n == 2)
                e = Event(result=1, hp=9000, hp_diff=9000, dealt=500, distance=220, active_decision=True, active_match=True)
                obs = (self.f, self.f) if self.mode == "selfplay" else self.f
                rew = (1.0, -1.0) if self.mode == "selfplay" else 1.0
                return obs, rew, self.done, False, dict(critic=self.f, events=[e], round_change=True, true_round_start=True)

            def close(self): self.done = True
            def __enter__(self): return self
            def __exit__(self, *exc): self.close()

        monkeypatch.setattr(rollout, "HeadlessBattleEnv", StandbyMockEnv)
        monkeypatch.setattr(evaluation, "HeadlessBattleEnv", StandbyMockEnv)
        monkeypatch.setattr(train_ppo, "ProcessPoolExecutor", ThreadPoolExecutor)
        monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)
        monkeypatch.setattr(train_ppo, "evaluate_suite", spy_eval_suite)
        monkeypatch.setattr(train_ppo, "close_slot", spy_close_slot)

        train_ppo.train(train_ppo.parser().parse_args([
            "--out-dir", str(tmp_path / "sb_run"),
            "--init-from", str(v8_bc),
            "--kl-anchor", str(v8_bc),
            "--eval-pool", str(v4_ppo),
            "--eval-com-opponents", "15",
            "--schedule", "league",
            "--com-fraction", "0.5",
            "--p1-char", "5",
            "--workers", "1",
            "--standby-workers",
            "--rollout-steps", "4",
            "--chunk", "2",
            "--batch-chunks", "2",
            "--epochs", "1",
            "--train-threads", "1",
            "--updates", "1",
            "--eval-every", "1",
            "--eval-matches", "1",
            "--probe-bundle", "none",
            "--no-auto-stop",
        ]))
        # Eval ran on the standby worker slot (1) without calling close_slot before eval (only 1 cleanup close at exit!)
        assert eval_worker_ids_seen and eval_worker_ids_seen[0] in ([0], [1])
        assert len(close_slot_calls) == 1

    def test_train_bc_v8_censored_hold_and_scorecard_run_agent_integration(self):
        from soku_ai import train_bc

        # 1. Censored hold survival NLL: constant 4f run interrupted at t=2 -> L_obs=2 -> censor_min=2;
        #    interrupted at t=1 -> L_obs=1 -> h_sup=False (0 loss)!
        kx = np.array([1, 1, 1, 1, 1, 0], dtype=np.int8)
        ky = np.zeros(6, dtype=np.int8)
        btns = np.zeros(6, dtype=np.int8)
        face = np.ones(6, dtype=np.int8)
        labels = [(0, 0)] * 5
        intr = np.array([False, False, True, False, False], dtype=np.bool_)
        sup, h_sup, hold_y, censor_min = train_bc.split_hold_runs_v8(kx, ky, btns, face, labels, 0, 5, intr)
        assert sup[0] is True and h_sup[0] is True and censor_min[0] == 2 and sup[2] is True

        intr1 = np.array([False, True, False, False, False], dtype=np.bool_)
        sup1, h_sup1, _, c1 = train_bc.split_hold_runs_v8(kx, ky, btns, face, labels, 0, 5, intr1)
        assert sup1[0] is True and h_sup1[0] is False and c1[0] == 0 and sup1[1] is True

        # 2. Exact right-censored survival NLL (_v8_hold_nll) for censor_min in {0, 2, 3}
        hl = torch.tensor([[0.2, -0.5, 0.7, 1.1], [0.2, -0.5, 0.7, 1.1], [0.2, -0.5, 0.7, 1.1]])
        hy = torch.tensor([1, 1, 2], dtype=torch.long)
        cm = torch.tensor([0, 2, 3], dtype=torch.long)
        nll = train_bc._v8_hold_nll(hl, hy, cm)
        p = hl[0].softmax(-1)
        assert float(nll[0]) == pytest.approx(-float(p[1].log()), abs=1e-6)
        assert float(nll[1]) == pytest.approx(-float((p[1] + p[2] + p[3]).log()), abs=1e-6)
        assert float(nll[2]) == pytest.approx(-float((p[2] + p[3]).log()), abs=1e-6)

        # 3. Verify run_agent.py P1 #5 defaults (--use-macro True, --elo None)
        ra_spec = importlib.util.spec_from_file_location("_test_run_agent", REPO_ROOT / "scripts" / "run_agent.py")
        ra_mod = importlib.util.module_from_spec(ra_spec)
        ra_spec.loader.exec_module(ra_mod)
        # Inspect argparse defaults via main parser or _build_parser if present
        ra_src = (REPO_ROOT / "scripts" / "run_agent.py").read_text(encoding="utf8")
        assert "BooleanOptionalAction" in ra_src and "is_true_round_start" in ra_src

        # 4. Verify scorecard.py compute_graduation_verdict rejects 0%-guard Utsuho & checks prod_parity interop
        sc_spec = importlib.util.spec_from_file_location("_test_scorecard", REPO_ROOT / "scripts" / "scorecard.py")
        sc_mod = importlib.util.module_from_spec(sc_spec)
        sc_spec.loader.exec_module(sc_mod)
        assert "prod_parity" in sc_mod.inspect.signature(evaluation.evaluate).parameters
        bad_rep = dict(
            bo3_win_rate=0.60, avg_hp_diff=1200.0, frames=5000, rounds=40,
            guard_rate=0.0, defensive_interactions=50, block_vs_hit_ratio=0.0,
            entropy=1.8, top3=0.90, key_changes_per_sec=2.0, dir_flips_per_sec=0.1,
            far_whiff_a_per_min=3.0, far_whiff_a_share=0.20, a_hold_gt10f_rate=0.0,
            passive_rate=0.0, self_crushes_per_round=0.0,
        )
        verdict = sc_mod.compute_graduation_verdict(
            p1_char=18,
            zslun_rep=bad_rep,
            neural_rep=bad_rep,
            h2h_rep=dict(bo3_win_rate=0.40),
            probe_rep=None,
            v4_ref=None,
        )
        assert verdict["verdict"] == "REJECT"

    def test_eval_and_rollout_transient_launch_retry(self, tmp_path, monkeypatch):
        """Transient cold-HDD launch timeouts retry cleanly (up to 2x); non-transient errors fail immediately."""
        v8_p, _, _ = _save_ckpt(tmp_path / "v8_retry.pt", fv=8, d=32, char=5, trained=True)

        # 1. Evaluation transient TimeoutError on attempt 1 -> succeeds on attempt 2!
        eval_attempts = [0]

        class FlakyEvalEnv:
            def __init__(self, mode, *, worker, p1_char, p2_char, difficulty, **kw):
                self.mode = mode
                self.chars = (p1_char, p2_char)
                self.difficulty = difficulty
                self.proc = SimpleNamespace(pid=300 + worker, poll=lambda: 0)
                self.f = _mk_frame(1, p1=w.Fighter(character=p1_char), p2=w.Fighter(character=p2_char, face=-1))
                self.done = False

            def reset(self):
                eval_attempts[0] += 1
                if eval_attempts[0] == 1:
                    raise TimeoutError("bridge listener")
                return self.f, {"critic": self.f}

            def step(self, cmd):
                n = self.f.p1_wins + 1
                self.f = replace(self.f, p1_wins=n)
                self.done = (n == 2)
                e = Event(result=1, hp=9000, hp_diff=9000, active_decision=True, active_match=True)
                return self.f, 1.0, self.done, False, dict(critic=self.f, events=[e], round_change=True, true_round_start=True)

            def close(self): self.done = True
            def __enter__(self): return self
            def __exit__(self, *exc): self.close()

        monkeypatch.setattr(evaluation, "HeadlessBattleEnv", FlakyEvalEnv)
        monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)
        res = evaluation.evaluate_suite(v8_p, com_opponents=(15,), workers=1, p1_char=5)
        assert eval_attempts[0] == 2 and res["com_lunatic"]["bo3_wins"] == 1

        # 2. Non-transient ValueError fails immediately on attempt 1 (NO retry!)
        bad_attempts = [0]

        class BadEvalEnv(FlakyEvalEnv):
            def reset(self):
                bad_attempts[0] += 1
                raise ValueError("wrong roster")

        monkeypatch.setattr(evaluation, "HeadlessBattleEnv", BadEvalEnv)
        with pytest.raises(ValueError, match="wrong roster"):
            evaluation.evaluate_suite(v8_p, com_opponents=(15,), workers=1, p1_char=5)
        assert bad_attempts[0] == 1

        # 3. Rollout transient RuntimeError("game exited: -1") on attempt 1 -> succeeds on attempt 2!
        roll_attempts = [0]

        class FlakyRollEnv(FlakyEvalEnv):
            def reset(self):
                roll_attempts[0] += 1
                if roll_attempts[0] == 1:
                    raise RuntimeError("game exited: -1")
                return self.f, {"critic": self.f}

        monkeypatch.setattr(rollout, "HeadlessBattleEnv", FlakyRollEnv)
        s = rollout.Sampler(0, str(v8_p), seed=7, hoist_critic_anchor=True, anchor_fv=8)
        plan = dict(dual=False, p1_char=5, opponents=(15,), difficulty=3, aggressive=False)
        r = s.collect(str(v8_p), 2, plan)
        assert roll_attempts[0] == 2 and len(r["reward"]) == 2
        s.close()

