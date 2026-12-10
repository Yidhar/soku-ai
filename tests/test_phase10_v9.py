"""Phase 10: v9 state features (grab/tech/invuln/untech gate) and validation-selection fixes."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import protocol as w
from soku_ai.env import Delay, should_interrupt
from soku_ai.model import (
    FrameTracker,
    NUM_NUMERIC_V8,
    NUM_NUMERIC_V9,
    SokuActorCritic,
    features,
    is_air_tech,
    is_grabbed,
    is_ground_tech,
    is_hitstun_v9,
    is_invulnerable_state,
    is_knockdown_v9,
    upgrade_v8_to_v9,
)
from soku_ai.telemetry import compute_composite_score, should_early_stop, wilson_lcb
from soku_ai.train_bc import collate
from soku_ai.train_ppo import record_validation

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_CACHE_DIR = REPO_ROOT / "data" / "cache" / "shards_v3_raw"


def _frame(seq=1, p1=None, p2=None):
    f1 = p1 if p1 is not None else w.Fighter(x=420.0, y=0.0, face=1, character=5, hp=9200, spirit=800, max_spirit=1000)
    f2 = p2 if p2 is not None else w.Fighter(x=740.0, y=0.0, face=-1, character=15, hp=8600, spirit=600, max_spirit=1000)
    return w.Frame(seq=seq, weather=0, players=(f1, f2), objects=(), displayed_weather=0, weather_counter=500,
                   scene_id=5, match_state=2)


def _opp(**kw):
    base = dict(x=600.0, y=0.0, face=-1, character=15, hp=8600, spirit=600, max_spirit=1000)
    base.update(kw)
    return w.Fighter(**base)


# --- 1. Predicates -------------------------------------------------------------------------------

def test_v9_predicates_split_grab_tech_and_invuln():
    assert is_hitstun_v9(50) and is_hitstun_v9(96) and not is_hitstun_v9(100) and not is_hitstun_v9(97)
    assert is_knockdown_v9(97) and is_knockdown_v9(99) and not is_knockdown_v9(100) and not is_knockdown_v9(101)
    assert all(is_grabbed(a) for a in range(100, 108)) and not is_grabbed(99) and not is_grabbed(108)
    assert is_air_tech(180) and is_air_tech(181) and not is_air_tech(197)
    assert all(is_ground_tech(a) for a in (197, 198, 199)) and not is_ground_tech(180)
    # Air tech is hittable, ground tech / knockdown / grab are not.
    assert not is_invulnerable_state(180) and not is_invulnerable_state(181)
    assert all(is_invulnerable_state(a) for a in (97, 98, 100, 105, 197, 199))
    assert not is_invulnerable_state(143) and not is_invulnerable_state(60)


# --- 2. Scalar feature semantics -----------------------------------------------------------------

def _num(f, version):
    tr = FrameTracker()
    tr.update(f, 0)
    return features(f, 0, "cpu", version, tracker=tr)[0][0]


def test_v9_feature_dims_and_new_flags():
    n8 = _num(_frame(p2=_opp(action=60, untech=20, limit=30)), 8)
    n9 = _num(_frame(p2=_opp(action=60, untech=20, limit=30)), 9)
    assert n8.shape[0] == NUM_NUMERIC_V8 and n9.shape[0] == NUM_NUMERIC_V9
    # v8 never sees opponent untech; v9 does.
    assert float(n8[45]) == 0.0 and float(n9[45]) > 0.0
    assert float(n9[139]) == 1.0 and abs(float(n9[140]) - 20 / 60) < 1e-6
    assert float(n9[102]) == 1.0  # follow-up open: hitstun, untech>0, limit<100

    # Hitstun with untech==0 (opponent can tech now): v9 follow-up closed, v8 still says open.
    n8z = _num(_frame(p2=_opp(action=60, untech=0, limit=30)), 8)
    n9z = _num(_frame(p2=_opp(action=60, untech=0, limit=30)), 9)
    assert float(n8z[102]) == 1.0 and float(n9z[102]) == 0.0 and float(n9z[139]) == 0.0

    # Grabbed: v8 calls it chaseable hitstun, v9 a separate invulnerable grab state.
    g8 = _num(_frame(p2=_opp(action=100)), 8)
    g9 = _num(_frame(p2=_opp(action=100)), 9)
    assert float(g8[65]) == 1.0 and float(g9[65]) == 0.0
    assert float(g9[134]) == 1.0 and float(g9[138]) == 1.0
    # 101..105 used to be "knockdown"; v9 grab, not knockdown.
    g9b = _num(_frame(p2=_opp(action=103)), 9)
    assert float(g9b[66]) == 0.0 and float(g9b[134]) == 1.0

    a9 = _num(_frame(p2=_opp(action=180)), 9)
    t9 = _num(_frame(p2=_opp(action=198)), 9)
    assert float(a9[135]) == 1.0 and float(a9[138]) == 0.0
    assert float(t9[136]) == 1.0 and float(t9[138]) == 1.0
    ag9 = _num(_frame(p2=_opp(action=158)), 9)
    assert float(ag9[137]) == 1.0

    me9 = _num(_frame(p1=w.Fighter(x=420.0, face=1, character=5, hp=9000, spirit=800, max_spirit=1000, action=181)), 9)
    assert float(me9[142]) == 1.0 and float(me9[141]) == 0.0


def test_unknown_opponent_masks_v9_dims():
    d = Delay(4, 0)
    v = d.push(_frame(1, p2=_opp(action=100, untech=40)))  # warm-up: opponent unknown
    n9 = _num(v, 9)
    assert float(n9[134:141].abs().sum()) == 0.0


def test_delay_keeps_lagged_untech_but_legacy_features_ignore_it():
    d = Delay(0, 0)
    v = d.push(_frame(1, p2=_opp(action=60, untech=33)))
    assert v.players[1].untech == 33
    n4a = features(v, 0, "cpu", 4)[0]
    v0 = d.push(_frame(2, p2=_opp(action=60, untech=0)))
    n4b = features(v0, 0, "cpu", 4)[0]
    assert torch.equal(n4a, n4b)


def test_upgrade_v8_to_v9_preserves_outputs_on_shared_dims():
    torch.manual_seed(3)
    net8 = SokuActorCritic(32, 8).eval()
    ck = {"config": {"d": 32, "feature_version": 8}, "model_state_dict": net8.state_dict()}
    up = upgrade_v8_to_v9(ck)
    net9 = SokuActorCritic(32, 9).eval()
    net9.load_state_dict(up["model_state_dict"])
    # A frame where v8/v9 base dims agree (neutral opponent, no untech) -> identical encodings.
    f = _frame(p2=_opp(action=10))
    tr8, tr9 = FrameTracker(), FrameTracker()
    tr8.update(f, 0)
    tr9.update(f, 0)
    e8 = net8.encode_actor(features(f, 0, "cpu", 8, tracker=tr8))
    e9 = net9.encode_actor(features(f, 0, "cpu", 9, tracker=tr9))
    assert float((e8 - e9).detach().abs().max()) < 1e-6
    with pytest.raises(ValueError):
        upgrade_v8_to_v9({"config": {"d": 32, "feature_version": 7}, "model_state_dict": {}})


@pytest.mark.skipif(not (RAW_CACHE_DIR / "manifest.json").is_file(), reason="raw wire cache not built")
def test_v9_real_shard_wire_cache_parity():
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache import RawWireCache, extract_v8_batch, prepare_v8_segment

    cache = RawWireCache(RAW_CACHE_DIR, mmap=True)
    saw_untech = False
    for shard_idx in (0, min(10, len(cache.shards) - 1)):
        sh = cache.shards[shard_idx]
        g0 = int(sh["frame_start"])
        n_f = min(400, int(sh["num_frames"]))
        frames, _, _ = load(Path(sh["path"]))
        frames = frames[:n_f]
        for side in (0, 1):
            seg = prepare_v8_segment(cache, g0, g0 + n_f, side, delay=4, delay_min=1, delay_seed=99 + side)
            dl = Delay(4, side, min_delay=1, seed=99 + side, expose_opp_cards=True)
            tr = FrameTracker()
            nums, acts, cards, wths, objs, intr = [], [], [], [], [], []
            prev_v = None
            for t in range(n_f):
                v = dl.push(frames[t])
                intr.append(should_interrupt(prev_v, v, side) if t > 0 else False)
                prev_v = v
                tr.update(v, side)
                ft = features(v, side, "cpu", 9, tracker=tr)
                nums.append(ft[0]); acts.append(ft[1]); cards.append(ft[2]); wths.append(ft[3]); objs.append(ft[4])
            assert seg["intr"].tolist() == intr
            sides_arr = np.full(n_f, side, dtype=np.int64)
            num_v, act_v, crd_v, wth_v, obj_f, obj_bi, _ = extract_v8_batch(
                cache, seg["g_me"], seg["g_opp"], seg["ready"], sides_arr, seg["tracker"], v9=True
            )
            num_s = torch.cat(nums, 0)
            assert num_v.shape[1] == NUM_NUMERIC_V9
            assert float((num_v - num_s).abs().max()) < 1e-5
            assert torch.equal(act_v, torch.cat(acts, 0))
            saw_untech = saw_untech or bool((num_s[:, 140] > 0).any())
            net = SokuActorCritic(32, 9).eval()
            enc_v = net.encode_actor_ragged(num_v, act_v, crd_v, wth_v, obj_f, obj_bi)
            enc_s = net.encode_actor(collate(list(zip(nums, acts, cards, wths, objs))))
            assert float((enc_v - enc_s).detach().abs().max()) < 1e-5
    assert saw_untech, "expected some opponent hitstun with untech>0 in the sampled shards"


# --- 3. Validation / selection -------------------------------------------------------------------

def test_wilson_lcb_shrinks_small_samples():
    assert wilson_lcb(0, 0) == 0.0
    assert 0.70 < wilson_lcb(8, 8) < 0.80
    assert wilson_lcb(16, 16) > wilson_lcb(8, 8)
    assert wilson_lcb(3, 20) == pytest.approx(0.062, abs=0.01)


def test_composite_score_uses_lcb_and_ranks_by_evidence():
    lucky = dict(total=4, bo3_wins=4, bo3_win_rate=1.0, avg_hp_diff=0.0)
    steady = dict(total=16, bo3_wins=14, bo3_win_rate=14 / 16, avg_hp_diff=0.0)
    com = dict(total=12, bo3_wins=12, bo3_win_rate=1.0, avg_hp_diff=0.0)
    assert compute_composite_score(steady, com) > compute_composite_score(lucky, com)
    assert compute_composite_score(lucky, com, lcb_z=None) > compute_composite_score(steady, com, lcb_z=None)


def test_early_stop_ignores_style_gate_failures_without_strength_drop():
    hist = [dict(update=u, passed=False, score=0.60, alarms=[]) for u in (20, 40, 60)]
    assert should_early_stop(hist, [], has_best=True, best_score=0.62) == (False, None)
    hist_drop = [dict(update=u, passed=False, score=0.50, alarms=[]) for u in (20, 40, 60)]
    stop, why = should_early_stop(hist_drop, [], has_best=True, best_score=0.62)
    assert stop and why.startswith("overcook_regression")


def test_record_validation_promotes_on_raw_win_rate_and_resets_on_gate_failure():
    st = dict(best=None, stage=0, streak=0)
    assert record_validation(st, [3, 0.40, 0], "vscom", 3, 0.75, 2, promote_value=0.8)
    assert st["streak"] == 1
    # failed strict gate: not best, streak reset
    assert not record_validation(st, [3, 0.90, 0], "vscom", 3, 0.75, 2, promote_value=0.9, eligible=False)
    assert st["streak"] == 0 and st["best"] == [3, 0.40, 0]
    record_validation(st, [3, 0.41, 0], "vscom", 3, 0.75, 2, promote_value=0.8)
    record_validation(st, [3, 0.42, 0], "vscom", 3, 0.75, 2, promote_value=0.8)
    assert st["stage"] == 1


# --- 4. BC labels & selection ---------------------------------------------------------------------

def test_split_hold_runs_v8_skips_whole_human_macro_span():
    from soku_ai.train_bc import split_hold_runs_v8
    from soku_ai.wire_cache import IntentLabels

    n = 20
    labels = IntentLabels([(0, 0)] * n)
    labels[2] = (1, 2)          # 236B labelled at frame 2 ...
    labels.macro_end[2] = 12    # ... native skill action began at frame 12
    zeros = np.zeros(n + 1, dtype=np.int8)
    face = np.ones(n + 1, dtype=np.int8)
    intr = [False] * n
    sup, h_sup, _, _ = split_hold_runs_v8(zeros, zeros, zeros.astype(np.uint8), face, labels, 0, n, intr)
    assert sup[2] and not h_sup[2]
    assert not any(sup[3:12]), "frames inside the human motion must not be direct decisions"
    assert sup[12]
    # Without macro_end (legacy plain list) the old 3-beat skip is kept.
    sup2, _, _, _ = split_hold_runs_v8(zeros, zeros, zeros.astype(np.uint8), face, list(labels), 0, n, intr)
    assert sup2[5]


@pytest.mark.skipif(not (RAW_CACHE_DIR / "manifest.json").is_file(), reason="raw wire cache not built")
def test_macro_end_parity_cache_vs_frames():
    from soku_ai.replay_ingest import load
    from soku_ai.train_bc import label_intents
    from soku_ai.wire_cache import RawWireCache, label_intents_from_cache

    cache = RawWireCache(RAW_CACHE_DIR, mmap=True)
    seen = 0
    for k in (0, min(6, len(cache.shards) - 1)):
        sh = cache.shards[k]
        g0, nf = int(sh["frame_start"]), int(sh["num_frames"])
        frames, _, _ = load(Path(sh["path"]))
        for side in (0, 1):
            a = label_intents_from_cache(cache, g0, g0 + nf, side, retire_spell_intent=True)
            b = label_intents(frames[:nf], side, retire_spell_intent=True)
            assert list(a) == list(b) and a.macro_end == b.macro_end
            assert all(e > s and a[s][0] != 0 for s, e in a.macro_end.items())
            seen += len(a.macro_end)
    assert seen > 0


def test_change_loss_reported_and_ignores_copy_frames():
    from soku_ai.train_bc import _finalize_v8_metrics, _new_v8_acc

    acc = _new_v8_acc()
    acc.update(n=10, unw_dir_sum=1.0, unw_dir_n=10, unw_btn_sum=1.0, unw_btn_n=10,
               unw_intent_sum=0.0, unw_intent_n=10, chg_dir_sum=6.0, chg_dir_n=2, chg_btn_sum=2.0, chg_btn_n=1)
    m = _finalize_v8_metrics(acc)
    assert m["change_dir_nll"] == 3.0 and m["change_btn_nll"] == 2.0
    assert m["change_loss"] == pytest.approx(5.0) and m["unweighted_loss"] == pytest.approx(0.2)


@pytest.mark.skipif(not (RAW_CACHE_DIR / "manifest.json").is_file(), reason="raw wire cache not built")
def test_bc_prefetch_matches_serial_loop():
    from soku_ai import train_bc as tb
    from soku_ai.wire_cache import load_raw_cache

    torch.set_num_threads(1)
    rc = load_raw_cache(RAW_CACHE_DIR)
    tr, _ = tb.split(REPO_ROOT / "data" / "shards_v3", -1, 7, val_fraction=0.10, global_val_split=True, cache_dir=rc)
    tr = tr[:6]
    w = torch.tensor([1.0] + [16.0] * 7)

    def run(pf):
        torch.manual_seed(0)
        net = SokuActorCritic(32, 9)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        m = tb._run_epoch_v8_cached(tr, net, torch.device("cpu"), 16, opt, 6, None, 7, rc, False, w, 4, 1, 4,
                                    0.3, 0.15, False, prefetch=pf)
        return net.state_dict(), m

    sd0, m0 = run(False)
    sd1, m1 = run(True)
    assert m0["updates"] == m1["updates"] == 6
    assert m0["loss"] == m1["loss"]
    assert all(torch.equal(sd0[k], sd1[k]) for k in sd0)


def _ddp_grad_worker(rank, port, out_q):
    import torch.distributed as dist
    from soku_ai.train_bc import _ddp_average_grads
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        net = torch.nn.ModuleDict(dict(a=torch.nn.Linear(2, 2, bias=False), b=torch.nn.Linear(2, 1, bias=False),
                                       c=torch.nn.Linear(1, 1, bias=False)))
        net.a.weight.grad = torch.full((2, 2), float(rank + 1))      # 1 and 2 -> mean 1.5
        if rank == 1:
            net.b.weight.grad = torch.full((1, 2), 4.0)               # None on rank 0 -> mean 2.0
        _ddp_average_grads(net)                                       # c: None everywhere -> stays None
        out_q.put((rank, net.a.weight.grad.tolist(), None if net.b.weight.grad is None else net.b.weight.grad.tolist(),
                   net.c.weight.grad))
    finally:
        dist.destroy_process_group()


def test_ddp_average_grads_handles_partial_none():
    import socket
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_ddp_grad_worker, args=(r, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    res = sorted(q.get(timeout=120) for _ in range(2))
    for p in procs:
        p.join(60)
    for rank, ga, gb, gc in res:
        assert ga == [[1.5, 1.5], [1.5, 1.5]]
        assert gb == [[2.0, 2.0]]
        assert gc is None


def test_bc_step_without_supervised_frames_still_joins_ddp_sync():
    """Data-parallel ranks step in lockstep: a rank whose batch has nothing to supervise must still exchange
    gradients and apply the shared update. Skipping it desynchronised the ranks' collective calls and gloo
    aborted the worker (exit 0xC0000409) at the same epoch on every run."""
    from soku_ai.train_bc import _v8_step_and_accumulate
    net = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(net.parameters(), lr=1.0)
    before = net.weight.detach().clone()
    calls = []

    def sync(n):
        calls.append(n)
        for prm in n.parameters():      # stands for what the other ranks contributed
            prm.grad = torch.ones_like(prm)

    acc = {"updates": 0}
    rest = dict.fromkeys((
        "dev feat_flat d_all b_all i_all h_mask y_all raw_bits_all prev_bits_all iy_all trig_all hy_all cmin_all "
        "sw_all dir_chg_all btn_on_all weights v8_idx_t v8_map_t hold_durs_t").split())
    empty = torch.zeros(4, dtype=torch.bool)
    _v8_step_and_accumulate(net=net, opt=opt, sup_mask=empty, acc=acc, grad_sync=sync, **rest)
    assert calls == [net] and acc["updates"] == 1
    assert not torch.equal(net.weight, before)
    # Single-process training and evaluation keep skipping such a batch.
    _v8_step_and_accumulate(net=net, opt=opt, sup_mask=empty, acc=acc, grad_sync=None, **rest)
    _v8_step_and_accumulate(net=net, opt=None, sup_mask=empty, acc=acc, grad_sync=sync, **rest)
    assert len(calls) == 1 and acc["updates"] == 1


# --- 5. Engine-outcome macro labels ----------------------------------------------------------------

def test_skill_table_is_consistent_and_matches_known_reimu_layout():
    from soku_ai.skill_table import SKILL_SLOT_MOTION, skill_intent

    assert set(SKILL_SLOT_MOTION) == set(range(20))
    for c, slots in SKILL_SLOT_MOTION.items():
        assert len(set(slots.values())) == len(slots) >= 4, c      # one command per slot
        assert set(slots.values()) <= {"236", "623", "214", "22", "421"}
    assert SKILL_SLOT_MOTION[0] == {0: "236", 1: "214", 2: "421", 3: "623"}
    assert skill_intent(0, 500) == 1 and skill_intent(0, 561) == 2 and skill_intent(0, 523) == 3
    assert skill_intent(0, 540) is None            # 421 has no macro
    assert skill_intent(18, 500) == 2 and skill_intent(18, 521) == 1   # Utsuho: slot0=623, slot1=236
    assert skill_intent(0, 300) is None


def _engine_labels(char, keys, acts, btn_seq):
    """keys: per-frame ego dir index (facing right), acts/btn_seq: per-frame action and button mask."""
    from soku_ai.env import DIR
    from soku_ai.wire_cache import label_intents_engine

    kx = [DIR[d][0] for d in keys]
    ky = [DIR[d][1] for d in keys]
    n = len(keys)
    return label_intents_engine(list(acts), kx, ky, [1] * n, list(btn_seq), char, [True] * (n - 1))


def test_engine_labels_use_action_slot_not_stick_path():
    # Sakuya (2): slot 0 (action 500) is 623. Stick path 6,2,3,6 then B: the old heuristic could call it 236.
    keys = [0] * 10 + [5, 5, 2, 3, 5, 5] + [0] * 10
    acts = [0] * 15 + [500] * 11
    btns = [0] * 15 + [2] + [0] * 10
    lab = _engine_labels(2, keys, acts, btns)
    (t, (intent, trig)), = [(i, v) for i, v in enumerate(lab) if v[0]]
    assert intent == 2 and trig == 2
    assert t == 15 - 3 and lab.macro_end[t] == 15          # trigger pressed on frame 15 -> label 3 frames earlier
    # The same keys on Remilia (6), whose slot 0 is 236, are a 236.
    lab6 = _engine_labels(6, keys, acts, btns)
    assert [v for v in lab6 if v[0]] == [(1, 2)]


def test_engine_labels_skip_card_uses_and_421_and_keep_slow_motions():
    # Skill card: card button (32), no B/C press -> not a macro.
    acts = [0] * 12 + [500] * 8
    assert not any(v[0] for v in _engine_labels(5, [0] * 20, acts, [0] * 12 + [32] + [0] * 7))
    # Reimu slot 2 (540) is 421: no macro for it.
    keys = [0] * 6 + [4, 2, 1, 1] + [0] * 10
    assert not any(v[0] for v in _engine_labels(0, keys, [0] * 9 + [540] * 11, [0] * 9 + [2] + [0] * 10))
    # A slow 236 (18 frames from first edge to trigger) used to be dropped by the 15-frame window.
    keys = [0] * 4 + [2] * 8 + [3] * 8 + [5] * 4 + [0] * 6
    acts = [0] * 22 + [500] * 8
    btns = [0] * 22 + [4] + [0] * 7
    lab = _engine_labels(5, keys, acts, btns)
    (t, v), = [(i, v) for i, v in enumerate(lab) if v[0]]
    assert v == (1, 4) and t == 19 and lab.macro_end[19] == 22
    assert lab.pre_skip == {3: 19}                           # human motion started at frame 4 (decision 3)


def test_split_hold_runs_v8_honours_pre_skip():
    from soku_ai.train_bc import split_hold_runs_v8
    from soku_ai.wire_cache import IntentLabels

    n = 24
    labels = IntentLabels([(0, 0)] * n)
    labels[12] = (1, 2); labels.macro_end[12] = 16; labels.pre_skip[5] = 12
    z = [0] * (n + 1)
    sup, h_sup, _, _ = split_hold_runs_v8(z, z, z, [1] * (n + 1), labels, 0, n, [False] * n)
    assert sup[12] and not h_sup[12]
    assert not any(sup[5:12]) and not any(sup[13:16]) and sup[16]
    assert sup[4] or sup[0]                                   # frames before the motion stay supervised


def test_calibrate_intent_bias_matches_expected_rates():
    from soku_ai.policy import V8_INTENT_INDICES
    from soku_ai.train_bc import calibrate_intent_bias

    torch.manual_seed(1)
    net = SokuActorCritic(16, 9)
    feats = torch.randn(4000, 32)
    counts = {0: 3900, 1: 60, 2: 0, 3: 40, 4: 0, 6: 0, 7: 0}   # human labels on these frames
    idx = torch.tensor(V8_INTENT_INDICES)

    def run(_rows):
        with torch.no_grad():
            p = net.intent(feats).index_select(1, idx).softmax(1).sum(0).tolist()
        exp = [0.0] * 8
        for c, k in enumerate(V8_INTENT_INDICES):
            exp[k] = p[c]
        return dict(intent_label_hist=[counts.get(k, 0) for k in range(8)], intent_expected=exp)

    rep = calibrate_intent_bias(net, None, run, passes=6, min_count=30)
    final = run(None)["intent_expected"]
    assert abs(final[1] / 60 - 1) < 0.05 and abs(final[3] / 40 - 1) < 0.05
    assert set(rep["classes"]) == {"1", "3"} and rep["passes"] >= 1   # classes with <30 labels are left alone


# --- 6. v10: equipped skill variants (match-level state) -------------------------------------------

def _f(seq, me_act=0, opp_act=0, wins=(0, 0), opp_face=-1, me_char=18, opp_char=5):
    me = w.Fighter(x=400.0, face=1, character=me_char, hp=9000, spirit=800, max_spirit=1000, action=me_act)
    opp = w.Fighter(x=700.0, face=opp_face, character=opp_char, hp=9000, spirit=800, max_spirit=1000, action=opp_act)
    return w.Frame(seq=seq, weather=0, players=(me, opp), objects=(), displayed_weather=0, weather_counter=0,
                   scene_id=5, match_state=2, p1_wins=wins[0], p2_wins=wins[1])


def test_skill_tracker_equips_persists_across_rounds_and_resets_on_new_match():
    from soku_ai.model import NUM_NUMERIC_V10, skill_slot_variant

    assert skill_slot_variant(500) == (0, 0) and skill_slot_variant(506) == (0, 1) and skill_slot_variant(531) == (1, 2)
    assert skill_slot_variant(581) == (4, 0) and skill_slot_variant(300) is None
    tr = FrameTracker()
    tr.update(_f(1), 0)
    assert tr.skill_me == (0,) * 5 and tr.skill_opp == (0,) * 5
    tr.update(_f(2, me_act=526), 0)            # my slot 1 -> alt1 (skill card used)
    tr.update(_f(3, opp_act=512), 0)           # opponent slot 0 -> alt2
    tr.update(_f(4, opp_act=545, opp_face=0), 0)   # opponent not observable yet: ignored
    assert tr.skill_me == (0, 1, 0, 0, 0) and tr.skill_opp == (2, 0, 0, 0, 0)
    tr.reset()                                 # round start keeps equipped skills
    tr.update(_f(5, wins=(1, 0)), 0)
    assert tr.skill_me == (0, 1, 0, 0, 0) and tr.skill_opp == (2, 0, 0, 0, 0)
    n10 = features(_f(6, wins=(1, 0)), 0, "cpu", 10, tracker=tr)[0][0]
    assert n10.shape[0] == NUM_NUMERIC_V10
    assert n10[144:154].tolist() == [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]      # me: slot1 alt1
    assert n10[154:164].tolist() == [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]      # opp: slot0 alt2
    # peek is pure
    before = (tr.skill_me, tr.skill_opp)
    assert tr.peek(_f(6, me_act=510, wins=(1, 0)), 0).skill_me == (2, 1, 0, 0, 0)
    assert (tr.skill_me, tr.skill_opp) == before
    # A fresh tracker for the next round inherits the match state (live predictor path) ...
    nxt = FrameTracker(); nxt.inherit_match(tr)
    nxt.update(_f(7, wins=(1, 0)), 0)
    assert nxt.skill_me == (0, 1, 0, 0, 0)
    # ... and a new match (win count drops, or the frame counter restarts) clears it.
    nxt.update(_f(8, wins=(0, 0)), 0)
    assert nxt.skill_me == (0,) * 5 and nxt.skill_opp == (0,) * 5
    tr.update(_f(1, wins=(1, 0)), 0)
    assert tr.skill_me == (0,) * 5


def test_upgrade_v8_family_chain_preserves_outputs():
    from soku_ai.model import upgrade_v8_family

    torch.manual_seed(5)
    net9 = SokuActorCritic(32, 9).eval()
    up = upgrade_v8_family({"config": {"d": 32, "feature_version": 9}, "model_state_dict": net9.state_dict()}, 10)
    net10 = SokuActorCritic(32, 10).eval()
    net10.load_state_dict(up["model_state_dict"])
    tr = FrameTracker(); tr.update(_f(1), 0); tr.update(_f(2, me_act=526), 0)   # alt equipped: new dims non-zero
    f = _f(3)
    e9 = net9.encode_actor(features(f, 0, "cpu", 9, tracker=tr.peek(f, 0)))
    e10 = net10.encode_actor(features(f, 0, "cpu", 10, tracker=tr.peek(f, 0)))
    assert float((e9 - e10).detach().abs().max()) < 1e-6     # zero-initialised new columns
    net8 = SokuActorCritic(32, 8)
    up8 = upgrade_v8_family({"config": {"d": 32, "feature_version": 8}, "model_state_dict": net8.state_dict()}, 10)
    SokuActorCritic(32, 10).load_state_dict(up8["model_state_dict"])
    with pytest.raises(ValueError):
        upgrade_v8_family({"config": {"d": 32, "feature_version": 10}, "model_state_dict": {}}, 9)


@pytest.mark.skipif(not (RAW_CACHE_DIR / "manifest.json").is_file(), reason="raw wire cache not built")
def test_skill_state_from_cache_matches_tracker_over_whole_match():
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache import RawWireCache, skill_state_from_cache

    cache = RawWireCache(RAW_CACHE_DIR, mmap=True)
    checked = 0
    for k in range(0, min(60, len(cache.shards))):
        sh = cache.shards[k]
        f0, f1 = int(sh["frame_start"]), int(sh["frame_end"])
        states = [skill_state_from_cache(cache, f0, f1, s) for s in (0, 1)]
        if not (states[0][-1].any() or states[1][-1].any()):
            continue                                          # nobody equipped an alternate skill
        frames, _, _ = load(Path(sh["path"]))
        for side in (0, 1):
            tr = FrameTracker()
            prev_round = frames[0].current_round
            for t, f in enumerate(frames):
                if f.current_round != prev_round:
                    tr.reset(); prev_round = f.current_round  # rounds reset timing, never skills
                tr.update(f, side)
                assert tr.skill_me == tuple(states[side][t].tolist()), (k, side, t)
                assert tr.skill_opp == tuple(states[1 - side][t].tolist()), (k, side, t)
        checked += 1
        if checked == 2:
            break
    assert checked >= 1


@pytest.mark.skipif(not (RAW_CACHE_DIR / "manifest.json").is_file(), reason="raw wire cache not built")
def test_v10_real_shard_wire_cache_parity():
    from soku_ai.model import NUM_NUMERIC_V10
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache import RawWireCache, extract_v8_batch, prepare_v8_segment, skill_state_from_cache

    cache = RawWireCache(RAW_CACHE_DIR, mmap=True)
    done = 0
    for k in range(0, min(120, len(cache.shards))):
        sh = cache.shards[k]
        g0, f1 = int(sh["frame_start"]), int(sh["frame_end"])
        rounds = np.asarray(cache.frame_meta[g0:f1, 6])
        n_f = int(min(np.argmax(rounds != rounds[0]) or len(rounds), 3000))   # stay inside round 1
        sk = [skill_state_from_cache(cache, g0, f1, s) for s in (0, 1)]
        if n_f < 600 or not (sk[0][n_f - 1].any() or sk[1][n_f - 1].any()):
            continue                                          # need a card used during round 1
        frames, _, _ = load(Path(sh["path"]))
        for side in (0, 1):
            seg = prepare_v8_segment(cache, g0, g0 + n_f, side, delay=4, delay_min=1, delay_seed=5 + side)
            dl = Delay(4, side, min_delay=1, seed=5 + side, expose_opp_cards=True)
            tr = FrameTracker()
            nums = []
            for t in range(n_f):
                v = dl.push(frames[t])
                tr.update(v, side)
                nums.append(features(v, side, "cpu", 10, tracker=tr)[0])
            skill = np.concatenate((sk[side][seg["g_me"] - g0], sk[1 - side][seg["g_opp"] - g0]), axis=1)
            num_v = extract_v8_batch(cache, seg["g_me"], seg["g_opp"], seg["ready"],
                                     np.full(n_f, side, dtype=np.int64), seg["tracker"], v9=True, skill=skill)[0]
            num_s = torch.cat(nums, 0)
            assert num_v.shape[1] == NUM_NUMERIC_V10
            assert float((num_v - num_s).abs().max()) < 1e-5
            assert float(num_s[:, 144:164].sum()) > 0
        done += 1
        if done == 1:
            break
    assert done == 1, "no sampled shard had a skill card used in round 1"


def test_skill_card_use_equips_without_any_skill_action():
    from dataclasses import replace
    from soku_ai.model import skill_card_slot_variant, used_front_card

    assert skill_card_slot_variant(105, 18) == (1, 1)        # 4-slot character: 5 = 1*4 + 1
    assert skill_card_slot_variant(107, 4) == (2, 1)         # Patchouli has 5 slots: 7 = 1*5 + 2
    assert skill_card_slot_variant(101, 18) == (1, 0)        # default-skill card re-equips the default
    assert skill_card_slot_variant(200, 18) is None and skill_card_slot_variant(3, 18) is None
    E = 65535
    assert used_front_card((105, 3, 200, E, E), (3, 200, E, E, E)) == 105
    assert used_front_card((105, 3, 200, E, E), (3, 105, 200, E, E)) is None      # hand cycled, nothing used
    assert used_front_card((105, 3, E, E, E), (105, 3, 7, E, E)) is None          # drew a card

    def frame(seq, cards, rnd=0):
        f = _f(seq)
        me = replace(f.players[0], cards=cards)
        return replace(f, players=(me, f.players[1]), current_round=rnd)

    tr = FrameTracker()
    tr.update(frame(1, (105, 3, 200, E, E)), 0)
    tr.update(frame(2, (3, 200, E, E, E)), 0)                # skill card used, action stays 0 (silent equip)
    assert tr.skill_me == (0, 1, 0, 0, 0)
    # A hand that differs across a round reset is not a card use.
    tr2 = FrameTracker()
    tr2.update(frame(1, (105, 3, 200, E, E)), 0)
    tr2.reset()
    tr2.update(frame(2, (3, 200, E, E, E), rnd=1), 0)
    assert tr2.skill_me == (0,) * 5


# --- 7. Gates: only collapse blocks, the rest is advisory ------------------------------------------

def _healthy_suite(**over):
    rep = dict(total=12, bo3_wins=10, bo3_win_rate=10 / 12, avg_hp_diff=1500.0, guard_rate=0.03,
               block_vs_hit_ratio=0.33, defensive_interactions=200, passive_rate=0.27, self_crushes_per_round=0.02,
               entropy=4.4, top3=0.35, key_changes_per_sec=11.0, dir_flips_per_sec=0.9, far_whiff_a_per_min=0.3,
               far_whiff_a_share=0.01, a_hold_gt10f_rate=0.06, distance=480.0, bc_to_a_ratio=2.0,
               combo_conversion_rate=0.65, hit_openings=200, opp_true_crushes=6, guard_crush_hit_rate=0.5,
               guard_crush_combo_rate=0.0)
    rep.update(over)
    return rep


def test_ppo_gate_blocks_only_collapse_and_reports_the_rest():
    from soku_ai.telemetry import check_val_alarms, evaluate_ppo_best_gate

    probes = dict(state_swap=dict(n=160, same_action_rate=0.45, same_dir_rate=0.48, ind_same_dir=0.35, stay_on_diff=0.2,
                                  to_new_1f=0.67, to_new_4f=0.72, tv_dir=0.43, js_dir_bits=0.25, tv_btn=0.045,
                                  js_btn_bits=0.02, screen_vs_memory_ratio=2.2, copy_prev_swap=0.40, copy_prev_dir_all=0.74),
                  dir_change=dict(n=150, copy_prev_dir_chg=0.63, copy_prev_prob_chg=0.51),
                  threat_block=dict(n=120, p_back=0.39, p_clean_block=0.33, threat_lift=0.13))
    rep = _healthy_suite()
    g = evaluate_ppo_best_gate(rep, dict(rep, total=6, bo3_wins=5, bo3_win_rate=5 / 6), probes, p1_char=18, hold_hist=[10, 10, 10, 40])
    # The exact situations that used to block best.pt (0/6 crush combos, copy_prev_all 0.74 > 0.70,
    # a_hold 0.06 > 0.05) are now advisories; nothing here is a collapse.
    assert g["passed"] and g["reasons"] == []
    adv = " ".join(g["advisories"])
    assert "guard_crush_combo_rate" in adv and "copy_prev_all" in adv and "a_hold_gt10f_rate" in adv
    gap = {r["metric"]: r for r in g["human_gap"]}
    assert gap["guard_rate"]["human"] == 0.071 and abs(gap["guard_rate"]["ratio"] - 0.03 / 0.071) < 1e-9
    assert gap["guard_crush_combo_rate"]["n"] == 12        # 6 crushes in each of the two suites, combined
    assert check_val_alarms(rep, None, probes, hold_hist=[10, 10, 10, 40]) == []

    # Real collapses still block and raise the matching abort alarm.
    for over, cls in ((dict(guard_rate=0.004), "GUARD_COLLAPSE"), (dict(guard_rate=0.30), "TURTLE_COLLAPSE"),
                      (dict(entropy=1.5), "SPAM_COLLAPSE")):
        bad = _healthy_suite(**over)
        gb = evaluate_ppo_best_gate(bad, None, probes, p1_char=18, hold_hist=[10, 10, 10, 40])
        assert not gb["passed"] and len(gb["reasons"]) >= 1
        assert cls in check_val_alarms(bad, None, probes, hold_hist=[10, 10, 10, 40])
    blind = dict(probes, state_swap=dict(probes["state_swap"], copy_prev_dir_all=0.93))
    assert not evaluate_ppo_best_gate(rep, None, blind, p1_char=18)["passed"]
    assert "SCREEN_BLIND" in check_val_alarms(rep, None, blind)
    losing = evaluate_ppo_best_gate(rep, dict(rep, total=6, bo3_wins=1, bo3_win_rate=1 / 6), probes, p1_char=18)
    assert not losing["passed"] and "eval_com_lunatic" in losing["reasons"][0]


def test_bc_gate_hard_failures_are_integrity_and_collapse_only():
    import importlib.util
    spec = importlib.util.spec_from_file_location("audit_bc", REPO_ROOT / "scripts" / "audit_bc.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    probes = dict(leakage_overlap=0, bounds=dict(max_abs_numeric=2.6, max_abs_obj_feat=5.0),
                  perturbations=dict(previous_keys=dict(max_abs_logit=0.0)),
                  threat_block=dict(n=120, p_back=0.26, p_clean_block=0.22, threat_lift=0.07, p_stay_prev=0.3, safe_p_back=0.2),
                  state_swap=dict(n=160, same_action_rate=0.45, same_dir_rate=0.48, ind_same_dir=0.35, stay_on_diff=0.2,
                                  to_new_1f=0.67, to_new_4f=0.68, tv_dir=0.43, js_dir_bits=0.25, tv_btn=0.045,
                                  js_btn_bits=0.02, screen_vs_memory_ratio=2.2, copy_prev_swap=0.40, copy_prev_dir_all=0.74),
                  dir_change=dict(n=150, copy_prev_dir_chg=0.63, copy_prev_prob_chg=0.51))
    vm = dict(onset_dir_acc=0.26, direction_acc=0.62, button_f1=0.45, soft_onset_btn_f1=0.19)
    res = mod.evaluate_bc_gate(probes, vm, p1_char=5, feature_version=10)
    assert res["passed"] and res["reasons"] == [] and len(res["advisories"]) >= 3   # old hard fails, now reported
    assert not mod.evaluate_bc_gate(dict(probes, leakage_overlap=3), vm, p1_char=5, feature_version=10)["passed"]
    no_block = dict(probes, threat_block=dict(probes["threat_block"], p_clean_block=0.05))
    assert not mod.evaluate_bc_gate(no_block, vm, p1_char=5, feature_version=10)["passed"]
    assert not mod.evaluate_bc_gate(probes, dict(vm, button_f1=0.1), p1_char=5, feature_version=10)["passed"]
