"""Precomputed labels (tools/build_labels_v13.py) give bit-identical batches: for the same (seed, step) every input
and target array equals the one built with labels computed on the fly, so a run can resume on the new code without
changing its data stream. Needs D:/tmp/v13/blocks24 with labels_v13_seed13 (built by the tool)."""
from pathlib import Path

import numpy as np
import pytest

from soku_ai import bc_v13 as BC

ROOT = Path("D:/tmp/v13/blocks24")


def test_batches_identical_with_and_without_precomputed_labels():
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    roots = find_blocks(ROOT) if ROOT.is_dir() else []
    if not roots or BC.label_store(BlockSet(roots[:1]).blocks[0], 13) is None:
        pytest.skip("no block with precomputed labels (seed 13)")
    bs = BlockSet(roots)
    idx = BC.Index(bs, 64, seed=13)
    fresh = BC.LabelCache(bs, idx, 13, use_store=False)
    stored = BC.LabelCache(bs, idx, 13, use_store=True)
    for step in (0, 1, 7, 12345, 10 ** 9):
        for val in (False, True):
            wins = idx.windows(step, 16, 64, 13, val)
            xa, ta = BC.build_batch(bs, idx, fresh, wins, 64)
            xb, tb = BC.build_batch(bs, idx, stored, wins, 64)
            for d1, d2 in ((xa, xb), (ta, tb)):
                assert d1.keys() == d2.keys()
                for k in d1:
                    assert d1[k].dtype == d2[k].dtype and np.array_equal(d1[k], d2[k]), (step, val, k)
    assert any(isinstance(v, BC.StoredSegmentLabels) for v in stored.memo.values())
    # every computed segment equals its stored slice field by field
    for ri in list(fresh.memo)[:20]:
        a, b = fresh.memo[ri], stored.get(ri)
        for n in ("g_me", "g_opp", "ready", "sup", "h_sup", "hold_y", "cmin", "iy", "trig", "dir", "bits",
                  "legal_change", "legal_spell", "opp8", "opp15", "risk", "risk_ok", "hp60", "hp60_ok", "bullet", "kx",
                  "ky", "btns", "face"):
            assert np.array_equal(np.asarray(getattr(a, n)), np.asarray(getattr(b, n))), n
