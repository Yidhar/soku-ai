"""v13 on the live path: a bc_v13 checkpoint loads through policy.read_inference_checkpoint / make_predictor, the
predictor runs on real frames + packets with K = 2 and a lag, and its greedy actions equal the eager model on the
batched features of the same frames (needs the test blocks / shards under D:/tmp/v13)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import assemble_v13 as A
from soku_ai import model_v13 as M
from soku_ai import protocol as w

BLK, SH = Path("D:/tmp/v13/blocks"), Path("D:/tmp/v13/sh")
EXT = Path("D:/thsoku/soku-ai/data/ext_corpus_v2")


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    if not BLK.is_dir():
        pytest.skip("no test block")
    from soku_ai import bc_v13 as BC
    out = tmp_path_factory.mktemp("v13")
    BC.train(BC.parser().parse_args(["--blocks", str(BLK), "--out", str(out), "--steps", "2", "--batch", "2",
                                     "--chunk", "16", "--workers", "0", "--threads", "1", "--val-every", "0",
                                     "--warmup", "1", "--calibrate-steps", "0", "--bf16", "off", "--no-resume"]))
    return out / "final.pt"


def test_predictor_loads_and_matches_the_eager_model(ckpt):
    from soku_ai.blocks_v13 import Block
    from soku_ai.policy import make_predictor, read_inference_checkpoint
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache_v12 import ext_bodies
    ck = read_inference_checkpoint(ckpt)
    pred = make_predictor(ck, temperature=1.0, greedy=True)
    assert pred.feature_version == 13 and pred.v8_mode and pred.hold_durations == (1, 2, 3, 4)
    from soku_ai.blocks_v13 import find_blocks
    b = Block(find_blocks(BLK)[0])
    m = b.matches[0]
    frames = load(str(SH / f"{m['stem']}.npz"))[0]
    exts = [w.decode_ext(f.seq, x) for f, x in zip(frames, ext_bodies(str(EXT / f"{m['stem']}.npz")))]
    from soku_ai.predict_v13 import net_from_v13
    net = net_from_v13(ck)
    h = None
    start = 600
    lag = 3
    he = None
    for t in range(0, start + 40):
        f, e = frames[t], exts[t]
        pend = ((0, 0, 0), (1, 0, 1))[:pred.input_delay]
        act, h_new = pred(f, 0, h, ext=e, pending=pend, lag=lag)
        assert 0 <= act[0] < 9 and 0 <= act[1] < 64 and 0 <= act[2] < 9 and 0 <= act[3] < 4
        if t < start:
            h = h_new
            continue
        if he is None:
            he = h.clone()
        # eager reference on the batched features of the same frame (the predictor's segment started at frame 0)
        go = m["frame_start"] + max(0, t - lag)
        x = A.assemble(b, [m["frame_start"] + t], [0], [go], [t >= lag], [pred.input_delay],
                       np.array([list(pend) + [(0, 0, 0)] * (A.K_MAX - len(pend))], np.int64))
        xt = {kk: torch.from_numpy(np.asarray(v)) for kk, v in x.items()}
        p = f.players[0]
        d0, b0 = A.ego_key(p.kx, p.ky, p.buttons & 0xFF, p.face)
        extra = torch.zeros(1, M.EXTRA)
        extra[0, int(d0)] = 1.0
        extra[0, 9:15] = torch.from_numpy(b0)
        extra[0, 15] = float(x["ext_ok"][0])
        extra[0, 16 + pred.input_delay] = 1.0
        extra[0, M.EXTRA_LAG] = min(lag, t) / M.LAG_SCALE           # the explicit lag inputs (delay-8)
        extra[0, M.EXTRA_LAG_HI] = float(min(lag, t) > 4)
        xt["extra"] = extra
        with torch.no_grad():
            tr, _ = net.encode(xt)
            he = net.gru(torch.cat((tr, extra), -1), he)
            z = torch.cat((he, tr), -1)
            fe = z + net.fuse(net.fuse_norm(z))
            intent = int(net.intent_logits(fe).argmax(-1))
        h = h_new
        assert act[2] == intent, t
        assert torch.allclose(h, he, atol=1e-4), float((h - he).abs().max())
