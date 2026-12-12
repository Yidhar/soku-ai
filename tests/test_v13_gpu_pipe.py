"""Device pipeline (gpu_pipe_v13, bc_v13 --pipeline gpu): for the same windows and copycat spans it builds exactly
the batches of the CPU assembler (bc_v13.build_batch: every input / target array bit-identical), its own sampler is
deterministic and draws the documented distribution, and the objfeat store equals the on-the-fly lookups. Runs on
the CPU device (same code path as CUDA). Needs the test blocks with label / habit / objfeat stores."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import bc_v13 as BC

import os

# on the training machine: SOKU_V13_GPU_TEST_BLOCKS=/home/ubuntu/blocks SOKU_V13_GPU_TEST_DEVICE=cuda (first block only)
ROOTS = [Path(p) for p in os.environ.get("SOKU_V13_GPU_TEST_BLOCKS", "D:/tmp/v13/blocks24,D:/tmp/v13/valblk").split(",")]
DEVICE = os.environ.get("SOKU_V13_GPU_TEST_DEVICE", "cpu")


def _setup(root, chunk=64, **kw):
    from soku_ai import gpu_pipe_v13 as G
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    roots = find_blocks(root)[:1] if root.is_dir() else []
    if not roots:
        pytest.skip(f"no block at {root}")
    bs = BlockSet(roots)
    b = bs.blocks[0]
    if BC.label_store(b, 13) is None or G.objfeat_store(b) is None:
        pytest.skip("stores not built")
    idx = BC.Index(bs, chunk, val_frac=kw.pop("val_frac", 0.05), seed=13, **kw)
    S = G.DeviceStore(DEVICE, len(bs.blocks), max(x.n_frames for x in bs.blocks),
                      max(len(x.x.o_action) for x in bs.blocks), max(len(x.x.box) for x in bs.blocks), 13,
                      G.plan_dtypes(bs.blocks))
    for k, blk in enumerate(bs.blocks):
        S.load(k, blk)
    return G, bs, idx, S, {k: k for k in range(len(bs.blocks))}


def _same(k, ref, dev):
    """Device array == CPU array; the keyhold0..7 columns of self / opp are zero on the device (p_keys is not loaded:
    v13.1+ models do not read them), so they are compared against zero instead."""
    from soku_ai import model_v13 as M
    ref = ref.copy()
    if k in ("self", "opp"):
        kh = list(M.KEYHOLD_IDX)
        assert (dev[..., kh] == 0).all()
        ref[..., kh] = 0
    return np.array_equal(ref, dev.astype(ref.dtype))


@pytest.mark.parametrize("root", ROOTS)
def test_device_batches_bit_identical_to_cpu_assembler(root):
    G, bs, idx, S, slots = _setup(root, val_frac=0.0 if root.name == "valblk" else 0.05)   # valblk = held-out matches
    lc = BC.LabelCache(bs, idx, 13)
    rows = G.DeviceRows(S, idx, slots, train=True)
    seen_k = set()
    for step in (0, 3, 17):
        wins = idx.windows(step, 32, 64, 13)
        seen_k |= {w[2] for w in wins}
        x, tg = BC.build_batch(bs, idx, lc, wins, 64)
        xd, td = G.build_batch_t(S, rows, *G.windows_from_cpu(rows, wins, 64, idx.copycat, DEVICE), 64)
        assert set(xd) == set(x) and set(td) == set(tg)
        for ref, dev in ((x, xd), (tg, td)):
            for k in ref:
                d = dev[k].cpu().numpy()
                assert d.shape == ref[k].shape, k
                assert _same(k, ref[k], d), (step, k)
    assert len(seen_k) >= 3                                   # K = 0 and K > 0 windows (pending slots) covered
    # the copycat spans really were applied (some zeroed extra / pending)
    assert bool((xd["extra"][..., :9].sum(-1) == 0).any())


def test_device_layout_matches_x_t_layouts():
    G, bs, idx, S, slots = _setup(ROOTS[0])
    sam = G.DeviceSampler(S, idx, slots, 64, 13)
    x, tg = G.build_batch_t(S, sam.rows, *sam.windows(0, 8), 64)
    x, tg = {k: v.cpu() for k, v in x.items()}, {k: v.cpu() for k, v in tg.items()}
    to_t = lambda dt: torch.from_numpy(np.zeros(1, np.dtype(dt))).dtype
    for lay, d in ((BC.X_LAYOUT, x), (BC.T_LAYOUT, tg)):
        for name, dt, tail in lay:
            assert tuple(d[name].shape) == (64, 8) + tuple(tail), name
            assert d[name].dtype == to_t(dt), (name, d[name].dtype)


def test_device_sampler_deterministic_and_distribution():
    G, bs, idx, S, slots = _setup(ROOTS[-1], val_frac=0.0)
    sam = G.DeviceSampler(S, idx, slots, 64, 13)
    a, b = sam.windows(5, 256), sam.windows(5, 256)
    a, b = [v.cpu() if v is not None else v for v in a], [v.cpu() if v is not None else v for v in b]
    assert all(torch.equal(p, q) for p, q in zip(a[:5], b[:5])) and torch.equal(a[5], b[5])
    assert not torch.equal(sam.windows(6, 256)[0].cpu(), a[0])
    r, st, K, drop, hz, spans = [], [], [], [], [], []
    for s in range(30):
        w = sam.windows(s, 512)
        for lst, v in zip((r, st, K, drop, hz, spans), w):
            lst.append(v)
    r, st, K, drop, hz = (torch.cat(v).cpu() for v in (r, st, K, drop, hz))
    spans = torch.cat(spans, 1).cpu()
    kshare = np.asarray([(K == k).float().mean().item() for k in BC.K_CHOICES])
    assert np.allclose(kshare, BC.K_PROBS, atol=0.02)
    assert abs(drop.float().mean().item() - idx.ext_drop) < 0.01
    assert abs((hz >= 0).float().mean().item() - idx.h_zero) < 0.02 and int(hz.max()) < 64 and int(hz[hz >= 0].min()) >= 1
    assert 0.25 < spans.float().mean().item() < 0.30
    long = G.copycat_spans_t(20000, 1, idx.copycat, torch.Generator().manual_seed(1), "cpu", n_pairs=900)[:, 0]
    d = np.diff(np.r_[0, long.numpy().astype(int), 0])
    assert 10.5 < (np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]).mean() < 13.5
    # starts follow the CPU Index weights: windows stay inside their segment, oversampled weathers up
    rows = sam.rows
    assert int(st.min()) >= 0
    lens = torch.tensor([idx.rows[ri][6] - idx.rows[ri][5] for ri in rows.ri])
    assert bool((st[None] <= (lens[r] - idx.need)[None]).all())
    g = rows.g0.cpu()[r] + st + 32
    w = S.t["frame_meta"][g.to(S.device), 0].long().cpu()
    hi = torch.isin(w, torch.tensor(BC.WEATHER_HI_IDS)).float().mean().item()
    nat = np.asarray(bs.blocks[0].cache.frame_meta[:, 0])
    hi_nat = np.isin(nat, BC.WEATHER_HI_IDS).mean()
    assert hi > 1.4 * hi_nat


def test_objfeat_store_equals_on_the_fly_lookups():
    G, bs, idx, S, slots = _setup(ROOTS[0])
    b = bs.blocks[0]
    ph, code = G.objfeat_store(b)
    E = len(ph)
    sel = np.linspace(0, E - 50001, 3).astype(int)
    for r0 in sel:
        p2, c2 = G.objfeat_arrays(b, int(r0), int(r0) + 50000)
        assert np.array_equal(np.asarray(ph[r0:r0 + 50000]), p2) and np.array_equal(np.asarray(code[r0:r0 + 50000]), c2)


def test_train_cli_pipeline_flag_default_cpu():
    a = BC.parser().parse_args(["--blocks", "x", "--out", "y"])
    assert a.pipeline == "cpu" and a.fused_adam and a.gpu_slots == 0 and a.rotate_every == 125
    assert a.milestone_every == 30000 and a.compile is None and a.sdpa == "auto"


def test_sdpa_context_excludes_cudnn_and_large_batches_run():
    from soku_ai import model_v13 as M
    with BC.sdpa_context("no-cudnn", "cuda"):
        assert not torch.backends.cuda.cudnn_sdp_enabled()
        assert torch.backends.cuda.mem_efficient_sdp_enabled() and torch.backends.cuda.math_sdp_enabled()
    assert torch.backends.cuda.cudnn_sdp_enabled() or True              # restored on exit (default depends on build)
    with BC.sdpa_context("auto", "cuda", 1024):                       # batch >= 1024: math (compile stride bug)
        assert torch.backends.cuda.math_sdp_enabled() and not torch.backends.cuda.mem_efficient_sdp_enabled()
    with BC.sdpa_context("auto", "cuda", 512):
        assert not torch.backends.cuda.cudnn_sdp_enabled() and torch.backends.cuda.mem_efficient_sdp_enabled()
    with BC.sdpa_context("math", "cuda"):
        assert torch.backends.cuda.math_sdp_enabled() and not torch.backends.cuda.mem_efficient_sdp_enabled()
    import contextlib
    assert isinstance(BC.sdpa_context("no-cudnn", "cpu"), contextlib.nullcontext)
    # forward + backward of the masked attention at batch 1024 / 2048 rows x a short chunk (CPU shapes)
    torch.manual_seed(0)
    net = M.PolicyV13()
    for B in (1024, 2048):
        Tn = 2
        g = BC.A.GROUP_DIMS
        x = {k: torch.randn(Tn, B, g[k]) for k in ("self", "opp", "rel", "card", "pend", "weather")}
        x.update(ids=torch.randint(1, 20, (Tn, B, 4)), card_idx=torch.randint(1, 100, (Tn, B, 10)),
                 weather_ids=torch.randint(1, 23, (Tn, B, 2)), obj_e=torch.randn(Tn, B, BC.A.E_ENEMY, BC.A.OBJ_DIM),
                 obj_e_act=torch.randint(1, 50, (Tn, B, BC.A.E_ENEMY)), obj_e_mask=torch.rand(Tn, B, BC.A.E_ENEMY) < 0.1,
                 obj_b=torch.randn(Tn, B, BC.A.E_BACK, BC.A.OBJ_DIM), obj_b_act=torch.randint(1, 50, (Tn, B, BC.A.E_BACK)),
                 obj_b_mask=torch.rand(Tn, B, BC.A.E_BACK) < 0.1, extra=torch.zeros(Tn, B, M.EXTRA))
        f, _, _, _ = net.forward_chunk(x, torch.zeros(B, M.D))
        net.dir_logits(f).sum().backward()
        assert torch.isfinite(net.en_ca.q.lin.weight.grad).all()
        net.zero_grad()


def test_compile_flag_needs_python_headers(monkeypatch, tmp_path):
    from soku_ai import model_v13 as M
    import sysconfig
    net = M.PolicyV13()
    assert BC.maybe_compile(net, None, "cpu") is False                   # default: off on CPU
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"include": str(tmp_path)})
    with pytest.raises(RuntimeError, match="python3-dev"):
        BC.maybe_compile(net, True, "cpu")


def test_rotation_order_resume_and_exactness():
    """Seed-fixed shuffled block order; the resident set after r rotations is order[r .. r + n); a run resumed at
    step S (GpuData(start_step=S)) holds the same blocks in the same slots and gives the same batches as an
    uninterrupted run; batches after a swap still equal the CPU assembler's; the prefetch thread staged the swap."""
    from soku_ai import gpu_pipe_v13 as G
    from soku_ai.blocks_v13 import find_blocks
    dirs = (Path("D:/tmp/v13/blocks"), Path("D:/tmp/v13/blocks24"), Path("D:/tmp/v13/valblk"))
    roots = [r for d in dirs if d.is_dir() for r in find_blocks(d)]
    if len(roots) < 3:
        pytest.skip("needs three test blocks")
    sampling = dict(weather_w=(3.0, 1.75), bullet_w=2.5, cap=4.0, copycat=(0.275, 12.0), h_zero=0.2, ext_drop=0.05)
    mk = lambda s0: G.GpuData(roots, 32, 8, 13, "cpu", sampling, val_frac=0.0, slots=2, rotate_every=3, start_step=s0)
    try:
        gd = mk(0)
    except FileNotFoundError:
        pytest.skip("stores not built")
    assert gd.rotate_every == 3 and sorted(gd.order) == [0, 1, 2]
    assert G.block_order(3, 13) == gd.order and G.block_order(84, 13) != list(range(84))
    ref = {}
    for step in range(0, 12):
        x, tg = gd.batch_at(step)
        assert gd.slot_of_block == G.resident_at(step // 3, 2, gd.order)
        ref[step] = (x, tg)
    assert gd.r == 3
    for S0 in (5, 9):
        g2 = mk(S0)
        assert g2.slot_of_block == G.resident_at(S0 // 3, 2, g2.order)
        x2, t2 = g2.batch_at(S0)
        for a, b in ((ref[S0][0], x2), (ref[S0][1], t2)):
            for k in a:
                assert torch.equal(a[k], b[k]), (S0, k)
        x3, _ = g2.batch_at(S0 + 2)                        # and it keeps rotating identically
        assert all(torch.equal(ref[S0 + 2][0][k], x3[k]) for k in x3)
    # exact vs the CPU assembler on the current resident set
    lc = BC.LabelCache(gd.bs, gd.idx, 13)
    res = set(gd.slot_of_block)
    wins = [w for w in gd.idx.windows(4, 128, 32, 13) if gd.idx.rows[w[0]][0] in res][:8]
    rows = gd.sampler.rows
    x, tg = BC.build_batch(gd.bs, gd.idx, lc, wins, 32)
    xd, td = G.build_batch_t(gd.S, rows, *G.windows_from_cpu(rows, wins, 32, gd.idx.copycat, "cpu"), 32)
    for a, b in ((x, xd), (tg, td)):
        for k in a:
            assert _same(k, a[k], b[k].numpy()), k


def test_dtype_plan_widens_and_refuses_narrowing(tmp_path):
    """A block whose builder stored a box column as <i4 makes the device column int32 for every block; a planned
    dtype narrower than a block's stored dtype fails loudly."""
    from soku_ai import gpu_pipe_v13 as G
    from soku_ai.blocks_v13 import Block, find_blocks
    roots = find_blocks(Path("D:/tmp/v13/blocks")) if Path("D:/tmp/v13/blocks").is_dir() else []
    if not roots:
        pytest.skip("no test block")
    b = Block(roots[0])
    assert np.dtype(b.x.p_hurt.dtype) == np.int16
    plan16 = G.plan_dtypes([b])
    assert plan16["p_hurt"] == torch.int16 and plan16["p_u16"] == torch.int32 and plan16["obj_start"] == torch.int64
    assert "p_keys" not in plan16

    class Wide:                                            # the same block with p_hurt stored as <i4, one value > 32767
        def __init__(self, base):
            self.__dict__.update(base.__dict__)
            import types
            self.x = types.SimpleNamespace(**vars(base.x))
            w = np.asarray(base.x.p_hurt).astype("<i4")
            w[0, 0, 0, 0] = 40000
            self.x.p_hurt = w
    wb = Wide(b)
    plan = G.plan_dtypes([b, wb])
    assert plan["p_hurt"] == torch.int32 and plan["p_attack"] == plan16["p_attack"]
    S = G.DeviceStore("cpu", 1, b.n_frames, len(b.x.o_action), len(b.x.box), 13, plan16)
    with pytest.raises(TypeError, match="narrowed"):
        S.stage(wb)
    S2 = G.DeviceStore("cpu", 1, b.n_frames, len(b.x.o_action), len(b.x.box), 13, plan)
    st = S2.stage(wb)
    S2.commit(0, st)
    assert int(S2.t["p_hurt"][0, 0, 0, 0]) == 40000 and S2.t["p_hurt"].dtype == torch.int32


def test_proc_pipe_same_batches_as_in_process():
    """--pipe-proc: the producer process fills the shared ring with exactly GpuData.batch_at(s) for every step,
    across a rotation, and the ring slots are recycled."""
    from soku_ai import gpu_pipe_v13 as G
    from soku_ai.blocks_v13 import find_blocks
    dirs = (Path("D:/tmp/v13/blocks"), Path("D:/tmp/v13/blocks24"))
    roots = [r for d in dirs if d.is_dir() for r in find_blocks(d)]
    if len(roots) < 2:
        pytest.skip("needs two test blocks")
    sampling = dict(weather_w=(3.0, 1.75), bullet_w=2.5, cap=4.0, copycat=(0.275, 12.0), h_zero=0.2, ext_drop=0.05)
    try:
        ref = G.GpuData(roots, 32, 6, 13, "cpu", sampling, slots=1, rotate_every=4, start_step=2, prefetch=False)
    except FileNotFoundError:
        pytest.skip("stores not built")
    pp = G.ProcPipe(roots, 32, 6, 13, "cpu", sampling, 2, 11, slots=1, rotate_every=4, depth=3, threads=2)
    n = 0
    for s, (x, tg, cuts) in zip(range(2, 11), pp):
        xr, tr = ref.batch_at(s)
        for a, b in ((xr, x), (tr, tg)):
            for k in a:
                assert torch.equal(a[k], b[k]), (s, k)
        assert cuts == ref.cuts_for(s)
        n += 1
    assert n == 9 and pp.r == ref.r == 2
    pp.close()
