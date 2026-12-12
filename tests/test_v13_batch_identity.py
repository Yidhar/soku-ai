"""The loader speed-ups keep the data stream bit-identical (a resumed run stays valid): the habit store, the label
store and the single-buffer batches give exactly the arrays of the previous build_batch (kept verbatim below as the
reference) computing labels and habits on the fly. Needs D:/tmp/v13/blocks24 with both stores built.
v13.1: with the anti-copycat / weather knobs at their v13.0 values (LEGACY) the windows and every array of v13.0 are
reproduced; the new targets (onset, bullet) are extra keys."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import assemble_v13 as A
from soku_ai import bc_v13 as BC
from soku_ai import model_v13 as M

ROOT = Path("D:/tmp/v13/blocks24")
LEGACY = dict(weather_w=None, bullet_w=None, copycat=None, h_zero=0.10, ext_drop=0.05, reset_cut="independent")


def old_build_batch(bs, idx, labels, wins, chunk):
    """bc_v13.build_batch before the single-buffer change (verbatim)."""
    Tn, B = chunk, len(wins)
    per_block = {}
    for j, (ri, start, K, drop, hz, *_) in enumerate(wins):
        per_block.setdefault(idx.rows[ri][0], []).append(j)
    x = None
    tg = {}

    def put(name, j, arr, shape_tail, dtype):
        if name not in tg:
            tg[name] = np.zeros((Tn, B) + shape_tail, dtype)
        tg[name][:, j] = arr
    for k, js in per_block.items():
        block = bs.blocks[k]
        G, S, GO, RD, KK, PD, DR = [], [], [], [], [], [], []
        for j in js:
            ri, start, K, drop, hz, *_ = wins[j]
            lab = labels.get(ri)
            ss = idx.rows[ri][5]
            t = np.arange(start - ss, start - ss + Tn)
            u = t + K
            G.append(lab.g_me[t]); GO.append(lab.g_opp[t]); RD.append(lab.ready[t])
            S.append(np.full(Tn, idx.rows[ri][4])); KK.append(np.full(Tn, K)); DR.append(np.full(Tn, drop))
            pk = np.zeros((Tn, A.K_MAX, 3), np.int64)
            for q in range(K):
                f = t + 1 + q
                pk[:, q] = np.stack((lab.kx[f], lab.ky[f], lab.btns[f]), 1)
            PD.append(pk)
            sup = lab.sup[u]
            put("sup", j, sup, (), bool)
            put("h_sup", j, lab.h_sup[u] & sup, (), bool)
            put("iy", j, lab.iy[u], (), np.int64)
            put("trig", j, lab.trig[u], (), np.int64)
            d_t, b_t = A.ego_key(lab.kx[u + 1], lab.ky[u + 1], lab.btns[u + 1], lab.face[t])
            put("dir", j, d_t, (), np.int64)
            put("bits", j, b_t, (6,), np.float32)
            put("hold_y", j, lab.hold_y[u], (), np.int64)
            put("cmin", j, lab.cmin[u], (), np.int64)
            put("legal_change", j, lab.legal_change[u], (), bool)
            put("legal_spell", j, lab.legal_spell[u], (), bool)
            put("opp8", j, lab.opp8[t], (), np.int64)
            put("opp15", j, lab.opp15[t], (), np.int64)
            put("risk", j, lab.risk[t], (3,), np.float32)
            put("risk_ok", j, lab.risk_ok[t], (), bool)
            put("hp60", j, lab.hp60[t], (), np.float32)
            put("hp60_ok", j, lab.hp60_ok[t], (), bool)
            put("K", j, np.full(Tn, K), (), np.int64)
            reset = np.zeros(Tn, bool)
            if hz >= 0:
                reset[hz] = True
            put("reset", j, reset, (), bool)
            dprev, bprev = A.ego_key(lab.kx[t], lab.ky[t], lab.btns[t], lab.face[t])
            ex = np.zeros((Tn, M.EXTRA), np.float32)
            ex[np.arange(Tn), dprev] = 1.0
            ex[:, 9:15] = bprev
            ex[:, 16 + K] = 1.0
            put("extra", j, ex, (M.EXTRA,), np.float32)
        G, S, GO, RD = (np.stack(v, 1).reshape(-1) for v in (G, S, GO, RD))
        KK, DR = np.stack(KK, 1).reshape(-1), np.stack(DR, 1).reshape(-1)
        PD = np.stack(PD, 1).reshape(-1, A.K_MAX, 3)
        xb = A.assemble(block, G, S, GO, RD, KK, PD, DR)
        if x is None:
            x = {kk: np.zeros((Tn, B) + v.shape[1:], v.dtype) for kk, v in xb.items()}
        for kk, v in xb.items():
            x[kk][:, js] = v.reshape(Tn, len(js), *v.shape[1:])
    x["extra"] = tg.pop("extra")
    x["extra"][..., 15] = x["ext_ok"]
    return x, tg


def test_new_loader_reproduces_the_old_stream():
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    roots = find_blocks(ROOT) if ROOT.is_dir() else []
    if not roots:
        pytest.skip("no test block")
    bs_new = BlockSet(roots)
    if BC.label_store(bs_new.blocks[0], 13) is None or A.habit_store(bs_new.blocks[0]) is None:
        pytest.skip("stores not built")
    bs_old = BlockSet(roots)
    for b in bs_old.blocks:
        b.__dict__["_habit_store"] = None                     # the on-the-fly habit path of before
    idx_old = BC.Index(bs_old, 64, seed=13, **LEGACY)
    lc_old = BC.LabelCache(bs_old, idx_old, 13, use_store=False)
    data = BC.StepData(roots, 64, 16, 13, sampling=LEGACY)
    vdata = BC.StepData(roots, 64, 16, 13, val=True, sampling=LEGACY)
    for step in (0, 3, 999, 10 ** 7):
        for val, d in ((False, data), (True, vdata)):
            xo, to = old_build_batch(bs_old, idx_old, lc_old, idx_old.windows(step, 16, 64, 13, val), 64)
            item = d[step]
            assert isinstance(item[0], np.ndarray) and item[0].dtype == np.uint8 and item[0].ndim == 1
            xn, tn = BC.as_batch(item)
            assert set(tn) - set(to) == {"onset", "bullet", "dchange"}
            for a, b in ((xo, xn), (to, tn)):
                assert set(a) <= set(b)
                for k in a:
                    av, bv = a[k], b[k]
                    if k == "extra":       # delay-8 added the explicit lag inputs (columns 25-26); the rest is the old
                        av, bv = av[..., :25], bv[..., :25]
                    if k == "pend":        # delay-8 widened the block; the old 49 columns come first, the rest are 0
                        assert not bv[..., av.shape[-1]:].any()
                        bv = bv[..., :av.shape[-1]]
                    assert av.dtype == bv.dtype and np.array_equal(av, bv), (step, val, k)
    # the training loop's path: tensor buffer through the DataLoader conversion, views on the main side
    loader = torch.utils.data.DataLoader(data, batch_size=None, sampler=range(5, 6), num_workers=0)
    item = next(iter(loader))
    assert isinstance(item[0], torch.Tensor)
    xl, tl = BC.as_batch(item)
    xo, to = old_build_batch(bs_old, idx_old, lc_old, idx_old.windows(5, 16, 64, 13), 64)
    old_part = lambda k, v: v[..., :25] if k == "extra" else (v[..., :xo["pend"].shape[-1]] if k == "pend" else v)
    assert all(np.array_equal(old_part(k, xo[k]), old_part(k, xl[k])) for k in xo)
    assert all(np.array_equal(to[k], tl[k]) for k in to)
