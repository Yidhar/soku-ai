"""LiveV13 (single frame, protocol Frames + Ext packets) == assemble_v13.assemble (training blocks) on real matches,
with the drifting observation delay 2..4 of training and K = 0 / 2 (needs the test block of test_v13_bc)."""
from pathlib import Path

import numpy as np
import pytest

from soku_ai import assemble_v13 as A
from soku_ai import protocol as w
from soku_ai.live_v13 import LiveV13
from soku_ai.replay_ingest import load

SRC = {"blocks": Path("D:/tmp/v13/blocks"), "shards": Path("D:/tmp/v13/sh"),
       "ext": Path("D:/thsoku/soku-ai/data/ext_corpus_v2")}


def _setup():
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    roots = find_blocks(SRC["blocks"]) if SRC["blocks"].is_dir() else []
    if not roots:
        pytest.skip("no v13 test block")
    return BlockSet(roots[:1]).blocks[0]


@pytest.mark.parametrize("mi", [0, 3])
def test_live_equals_batched(mi):
    from soku_ai.blocks_v13 import Block  # noqa: F401
    from soku_ai.wire_cache import compute_delay_lags, playable_segments_from_cache
    from soku_ai.wire_cache_v12 import ext_bodies
    b = _setup()
    m = b.matches[mi]
    frames = load(str(SRC["shards"] / f"{m['stem']}.npz"))[0]
    bodies = ext_bodies(str(SRC["ext"] / f"{m['stem']}.npz"))
    exts = [w.decode_ext(fr.seq, bd) for fr, bd in zip(frames, bodies)]
    f0 = m["frame_start"]
    segs = playable_segments_from_cache(b.cache, f0, m["frame_end"])
    seg_at = {ss: (ss, se) for ss, se in segs}
    rng = np.random.default_rng(mi)
    for side in (0, 1):
        lv = LiveV13()
        cur = None
        lags = None
        checked = 0
        for t, (fr, ex) in enumerate(zip(frames, exts)):
            if t in seg_at:
                lv.new_segment()
                cur = seg_at[t]
                lags = compute_delay_lags(cur[1] - cur[0], 4, 2, f"live:{mi}:{side}:{t}")
            lv.push(fr, ex)
            if cur is None or not (cur[0] <= t < cur[1]):
                continue
            k = t - cur[0]
            if k % 7 and k > 8:
                continue
            lag = int(lags[k])
            ready = k >= lag
            g = f0 + t
            go = f0 + cur[0] + max(0, k - lag)
            K = int(rng.choice([0, 2]))
            pend = [tuple(int(v) for v in rng.integers(-1, 2, 3)) for _ in range(K)]
            drop = bool(rng.random() < 0.05)
            want = A.assemble(b, [g], [side], [go], [ready], [K],
                              np.array([pend + [(0, 0, 0)] * (3 - K)], np.int64), [drop])
            got = lv.features(side, lag, K, pend, ext_drop=drop)
            for key, v in want.items():
                assert np.array_equal(v, got[key]), (key, t, side, np.abs(np.asarray(v, float) - np.asarray(got[key], float)).max())
            checked += 1
        assert checked > 50
