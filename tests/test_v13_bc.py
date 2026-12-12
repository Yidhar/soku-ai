"""v13 BC: input-delay targets / pending slots agree with the live queue (env.InputDelay + env.Macro facing), on a real
match; tables; model alignment and hoisted GRU; fairness masks. Needs a block under D:/tmp/v13/blocks (built with
D:/thsoku/soku-ai/scripts/build_cache_blocks.py); skipped otherwise."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import assemble_v13 as A
from soku_ai import model_v13 as M
from soku_ai import tables_v13 as T

BLOCKS = Path("D:/tmp/v13/blocks")


def _bs():
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    roots = find_blocks(BLOCKS) if BLOCKS.is_dir() else []
    if not roots:
        pytest.skip("no v13 test block")
    return BlockSet(roots[:1])


def test_tables_dense_padded():
    assert T.N_ACT == 4922 and T.N_CARD == 483 and T.N_OBJ_ACT == 890
    assert T.act_index(18, 0) > 0 and T.act_index(18, 900) == 0 and T.act_index(-1, 5) == 0
    a = T.act_index(np.arange(20)[:, None], np.array([520])[None])
    assert len(set(a[:, 0].tolist()) - {0}) == (a[:, 0] > 0).sum()          # skill 520 never shares a row
    assert T.card_index(0, 65535) == 0 and T.card_index(5, 3) == T.card_index(18, 3) > 0
    assert T.card_index(18, 200) != T.card_index(0, 200) and T.card_index(18, 202) == 0   # Utsuho has no 202
    assert T.CARD_COST[T.card_index(0, 12)] == 0 and T.CARD_COST[T.card_index(18, 201)] == 5


def test_model_aligned_and_gru_hoisted():
    net = M.PolicyV13()
    assert M.unaligned_layers(net) == []
    for e in (net.act_emb, net.char_emb, net.obj_emb, net.card_emb, net.wa_emb, net.wd_emb):
        assert e.padding_idx == 0 and float(e.weight[0].abs().sum()) == 0
    x = torch.randn(7, 3, net.gru_in)
    h0 = torch.randn(3, M.D)
    out, hT = M.gru_sequence(x, h0, net.gru.weight_ih, net.gru.weight_hh, net.gru.bias_ih, net.gru.bias_hh)
    h = h0
    for t in range(7):
        h = net.gru(x[t], h)
        assert torch.allclose(out[t], h, atol=1e-5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ob, _ = M.gru_sequence(x, h0, net.gru.weight_ih, net.gru.weight_hh, net.gru.bias_ih, net.gru.bias_hh)
    assert (ob.float() - out).abs().max() < 0.1


def test_input_delay_targets_match_the_live_queue():
    """For K in 0..3 on a real segment: feeding our targets (ego decision at t, turned into world keys with the facing
    at t like env.Macro) through env.InputDelay(K) reproduces the recorded executed keys, and the queue content at
    decision time equals our pending slots (oldest first)."""
    from soku_ai import bc_v13 as BC
    from soku_ai.env import DIR, InputDelay
    bs = _bs()
    idx = BC.Index(bs, 64, seed=1)
    lc = BC.LabelCache(bs, idx, 1)
    ri = max(idx.train, key=lambda i: idx.rows[i][6] - idx.rows[i][5])
    lab = lc.get(ri)
    n = min(lab.L - 8, 1500)
    for K in range(4):
        q = InputDelay(K)
        for t in range(n):
            d, b = A.ego_key(lab.kx[t + K + 1], lab.ky[t + K + 1], lab.btns[t + K + 1], lab.face[t])
            ego = 1 if lab.face[t] >= 0 else -1
            bits = int(sum(int(b[i]) << i for i in range(6)))
            world = (DIR[int(d)][0] * ego, DIR[int(d)][1], bits)
            pending = tuple(q.q)
            if t >= K:
                assert pending == tuple((int(lab.kx[t + 1 + i]), int(lab.ky[t + 1 + i]), int(lab.btns[t + 1 + i]) & 0x3F)
                                        for i in range(K)), (K, t)
            executed = q.push(world)
            if t >= K:
                assert executed == (int(lab.kx[t + 1]), int(lab.ky[t + 1]), int(lab.btns[t + 1]) & 0x3F), (K, t)
    # build_batch puts exactly those keys in the pending slots and those targets on frame t
    wins = [(ri, idx.rows[ri][5] + 10, K, False, -1) for K in range(4)]
    x, tg = BC.build_batch(bs, idx, lc, wins, 32)
    for j, K in enumerate(range(4)):
        t = 10 + np.arange(32)
        d, b = A.ego_key(lab.kx[t + K + 1], lab.ky[t + K + 1], lab.btns[t + K + 1], lab.face[t])
        assert (tg["dir"][:, j] == d).all() and (tg["bits"][:, j] == b).all() and (tg["K"][:, j] == K).all()
        assert (x["pend"][:, j, :4].argmax(-1) == K).all()
        for q in range(3):
            on = x["pend"][:, j, 4 + 15 * q:4 + 15 * (q + 1)].any(-1)
            assert on.all() if q < K else not on.any()


def test_fairness_masks():
    bs = _bs()
    b = bs.blocks[0]
    rng = np.random.default_rng(0)
    g = rng.integers(500, b.n_frames - 500, 64)
    s = rng.integers(0, 2, 64)
    x = A.assemble(b, g, s, g - 3, np.zeros(64, bool))                 # opponent not observed yet
    assert (x["ids"][:, 1] == 0).all() and (x["ids"][:, 3] == 0).all() and not x["obj_e_mask"].any()
    x = A.assemble(b, g, s, g - 3, np.ones(64, bool))
    keys = [i for i, n in enumerate(A.FIGHTER_COLS) if n.startswith("keyhold")]
    assert (x["opp"][:, keys] == 0).all()                              # the opponent's keys never enter
    saved = np.asarray(b.cache.frame_meta[g]).copy()
    try:
        fm = np.array(b.cache.frame_meta)                              # aurora: shown 19, applied typhoon (13)
        fm[g, 0], fm[g, 1] = 13, 19
        b.cache.frame_meta = fm
        y = A.assemble(b, g, s, g - 3, np.ones(64, bool))
        assert (y["weather_ids"][:, 0] == 19 + 1).all()
        no_block = 5 + A.EFFECTS.index("no_block")
        assert (y["weather"][:, no_block] == 0).all()
    finally:
        fm[g] = saved


def test_resume_is_exact(tmp_path):
    """3 steps + resume to 5 steps gives the same weights as 5 steps in one go (data order = f(seed, step))."""
    _bs()
    from soku_ai import bc_v13 as BC
    args = ["--blocks", str(BLOCKS), "--batch", "2", "--chunk", "16", "--workers", "0", "--threads", "2",
            "--val-every", "0", "--save-minutes", "0", "--log-every", "100", "--warmup", "2", "--calibrate-steps", "0",
            "--bf16", "off"]
    BC.train(BC.parser().parse_args(args + ["--out", str(tmp_path / "a"), "--steps", "5", "--no-resume"]))
    BC.train(BC.parser().parse_args(args + ["--out", str(tmp_path / "b"), "--steps", "3", "--no-resume"]))
    BC.train(BC.parser().parse_args(args + ["--out", str(tmp_path / "b"), "--steps", "5"]))
    a = torch.load(tmp_path / "a" / "final.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "b" / "final.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_v4_recipe_from_the_v3_anchor_lr_mult_and_vertical_slice(tmp_path):
    """init from the (pre-vertical) v3 anchor: widened on load, --lr-mult groups at 10x, resume exact, and the
    validation reports the vertical slice."""
    _bs()
    from pathlib import Path
    from soku_ai import bc_v13 as BC
    v3 = Path("D:/thsoku/soku-ai/data/v13/bc_v3_d8/final_calibrated_v3.pt")
    if not v3.is_file():
        pytest.skip("no v3 anchor")
    args = ["--blocks", str(BLOCKS), "--batch", "2", "--chunk", "16", "--workers", "0", "--threads", "2",
            "--save-minutes", "0", "--log-every", "100", "--warmup", "2", "--calibrate-steps", "0", "--bf16", "off",
            "--init-from", str(v3), "--delay8", "0.5,0.15", "--lr", "1e-5", "--lr-final", "1e-6",
            "--lr-mult", "s_rel.=10,skip_=10,h_=10"]
    BC.train(BC.parser().parse_args(args + ["--out", str(tmp_path / "a"), "--steps", "4", "--no-resume",
                                            "--val-every", "4", "--val-steps", "1"]))
    BC.train(BC.parser().parse_args(args + ["--out", str(tmp_path / "b"), "--steps", "2", "--no-resume", "--val-every", "0"]))
    BC.train(BC.parser().parse_args(args + ["--out", str(tmp_path / "b"), "--steps", "4", "--val-every", "4",
                                            "--val-steps", "1"]))
    a = torch.load(tmp_path / "a" / "final.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "b" / "final.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert a["s_rel.0.lin.weight"].shape[1] == 96 and a["s_rel.0.lin.weight"][:, 56:66].abs().sum() > 0   # learning
    import json
    rows = [json.loads(l) for l in open(tmp_path / "a" / "metrics.jsonl") if '"val"' in l]
    assert rows and any(k.startswith("vslice_") for k in rows[-1]["val"])


def test_air_oversample_weights_cpu_equal_gpu_and_vert_lr_mult(tmp_path):
    _bs()
    import numpy as np
    from soku_ai import bc_v13 as BC
    from soku_ai import gpu_pipe_v13 as G
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    bs = BlockSet(find_blocks(BLOCKS))
    idx = BC.Index(bs, 16, val_frac=0.0, seed=13, weather_w=None, bullet_w=None, air_w=4.0)
    assert idx.air_w == 4.0
    any_hit = False
    for ri in idx.train[:12]:
        w = idx._start_weights(ri)
        any_hit |= bool((w > 1).any())
    assert any_hit
    pipe = G.GpuData.__new__(G.GpuData)
    pipe.idx, pipe.bs, pipe.seed = idx, bs, 13
    pipe._rows_of = {}
    for ri in idx.train:
        pipe._rows_of.setdefault(idx.rows[ri][0], []).append(ri)
    got = G.GpuData.block_weights(pipe, 0)
    for ri in idx.train[:12]:
        assert np.allclose(got[ri], idx._start_weights(ri) * idx.rows[ri][7])
    # --lr-mult-vert: the vertical columns move further from the v3 init than with 1
    from pathlib import Path
    v3 = Path("D:/thsoku/soku-ai/data/v13/bc_v3_d8/final_calibrated_v3.pt")
    if not v3.is_file():
        return
    args = ["--blocks", str(BLOCKS), "--batch", "2", "--chunk", "16", "--workers", "0", "--threads", "2",
            "--save-minutes", "0", "--log-every", "100", "--warmup", "1", "--calibrate-steps", "0", "--bf16", "off",
            "--init-from", str(v3), "--lr", "1e-4", "--lr-final", "1e-4", "--val-every", "0", "--steps", "3",
            "--no-resume", "--air-oversample", "4"]
    BC.train(BC.parser().parse_args(args + ["--out", str(tmp_path / "a")]))
    BC.train(BC.parser().parse_args(args + ["--out", str(tmp_path / "b"), "--lr-mult-vert", "10"]))
    na = torch.load(tmp_path / "a" / "final.pt", weights_only=False)["model"]["s_rel.0.lin.weight"][:, 56:66].norm()
    nb = torch.load(tmp_path / "b" / "final.pt", weights_only=False)["model"]["s_rel.0.lin.weight"][:, 56:66].norm()
    assert nb > 5 * na > 0
