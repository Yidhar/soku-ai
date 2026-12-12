"""The live v13 predictor traces / warms its graph at load time (no ~0.5 s stall on the first frame of a match) and
the load-time graph (traced on zeros) computes exactly what the old lazily traced one did."""
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from soku_ai import model_v13 as M
from soku_ai import protocol as w
from soku_ai import predict_v13 as P

CK = Path("D:/thsoku/soku-ai/data/v13/bc_v132_full/final_calibrated_v2.pt")


def _ck():
    if CK.is_file():
        return torch.load(CK, map_location="cpu", weights_only=True)
    torch.manual_seed(0)
    net = M.PolicyV13()
    return dict(config=dict(feature_version=13, d=M.D, delay=4, delay_min=2, input_delay=0), model_state_dict=net.state_dict())


def _frames(n=60):
    out = []
    for t in range(n):
        a = w.Fighter(character=5, face=1, x=300.0 + 3 * t, hp=10000 - 10 * t, action=(t * 7) % 40)
        b = w.Fighter(character=9, face=-1, x=700.0 - 2 * t, hp=10000, action=(t * 3) % 30)
        out.append(w.Frame(t + 1, 0, (a, b)))
    return out


def _run(monkeypatch, lazy):
    monkeypatch.setenv("SOKU_V13_LAZY_TRACE", "1" if lazy else "0")
    predict = P.make_predictor_v13(_ck())
    h, hs = None, []
    for f in _frames():
        _, h = predict(f, 1, h, lag=2, ready=f.seq > 2)
        hs.append(h.clone())
    return hs


def test_load_time_graph_equals_lazy_graph(monkeypatch):
    lazy = _run(monkeypatch, True)
    eager = _run(monkeypatch, False)
    assert all(torch.equal(a, b) for a, b in zip(lazy, eager))


def test_first_frame_is_not_a_trace(monkeypatch):
    import time
    monkeypatch.setenv("SOKU_V13_LAZY_TRACE", "0")
    predict = P.make_predictor_v13(_ck())
    f = _frames(1)[0]
    t0 = time.perf_counter()
    predict(f, 0, None, lag=0, ready=False)
    assert time.perf_counter() - t0 < 0.1
