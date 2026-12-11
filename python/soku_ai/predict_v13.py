"""Live predictor for v13 checkpoints (policy.make_predictor dispatches here for feature_version 13).

  predict(f, side, h, *, ext=None, pending=None, lag=0, ready=None) -> ((ego dir, buttons bitmask, intent, hold idx), h)

`f` / `ext` are the TRUE newest frame and its extension packet (the observation delay is applied inside: the opponent
comes from `lag` frames back, `ready` False = not observed yet; default: lag frames exist since the round start),
`pending` the K world keys decided but not executed (oldest first; K = predict.input_delay). `h` None starts a round
(a new match when the frame says no round was won yet). The GRU steps every frame, as in training (run_agent calls
the predictor every frame and the macro takes a decision only when idle). One traced + frozen graph per call
(model_v13.make_live_step): ~2.9 ms per frame on one 7950X thread with the feature assembly.
"""
import os

import numpy as np
import torch

from . import model_v13 as M
from .live_v13 import LiveV13

FEATURE_VERSION_V13 = 13


def is_v13(ck):
    return (ck.get("config") or {}).get("feature_version") == FEATURE_VERSION_V13


def net_from_v13(ck):
    return M.policy_from_checkpoint(ck).eval()


def make_predictor_v13(ck, temperature=None, greedy=False, input_delay=None, **_ignored):
    torch.set_num_threads(1)
    net = net_from_v13(ck)
    cfg = ck["config"]
    K = int(input_delay if input_delay is not None else os.environ.get("SOKU_V13_INPUT_DELAY", cfg.get("input_delay", 0)))
    if not 0 <= K <= 3:
        raise ValueError("v13 input delay must be 0..3")
    temp = float(temperature if temperature is not None else 1.0)
    T = torch.tensor(max(temp, 1e-3))
    kv = cfg.get("knowledge_version")
    lives = {}
    step_box = {}

    def tensors(x, extra):
        t = {k: torch.from_numpy(np.asarray(v)) for k, v in x.items()}
        t["extra"] = torch.from_numpy(extra)
        return t

    @torch.inference_mode()
    def predict(f, side, h, *, ext=None, pending=None, lag=0, ready=None, defer_hist=False):
        lv = lives.get(side)
        if h is None:
            if lv is None or (f.p1_wins == 0 and f.p2_wins == 0 and getattr(f, "current_round", 0) == 0):
                lv = lives[side] = LiveV13(kv)
            lv.new_segment()
            h = torch.zeros(1, net.cfg["d"])
        lv.push(f, ext)
        lag = int(lag or 0)
        x = lv.features(side, lag, K, tuple(pending or ())[:K])
        if ready is not None and not ready:            # the caller's delay is still filling: opponent unknown
            x = lv.features(side, len(lv.seg), K, tuple(pending or ())[:K])
        p = f.players[side]
        from .assemble_v13 import ego_key
        d0, b0 = ego_key(p.kx, p.ky, p.buttons & 0xFF, p.face)     # the key that executed into this frame
        extra = np.zeros((1, M.EXTRA), np.float32)
        extra[0, int(d0)] = 1.0
        extra[0, 9:15] = b0
        extra[0, 15] = x["ext_ok"][0]
        extra[0, 16 + K] = 1.0
        xt = tensors(x, extra)
        step = step_box.get("s")
        if step is None:
            step = step_box["s"] = M.make_live_step(net, xt)
        u = torch.full((1, 30), 0.5) if greedy else torch.rand(1, 30)
        hn, intent, d, b, hold = step(h, u, T, *[xt[k] for k in M.LIVE_KEYS])
        i = int(intent[0])
        bits = int(sum(int(b[0, j]) << j for j in range(6)))
        return (int(d[0]), bits, i, int(hold[0]) if i == 0 else 0), hn

    predict.character = cfg.get("character")
    predict.delay, predict.delay_min = int(cfg.get("delay", 4)), int(cfg.get("delay_min", 2))
    predict.input_delay = K
    predict.feature_version = FEATURE_VERSION_V13
    predict.hold_durations = (1, 2, 3, 4)
    predict.interruptible = True
    predict.v8_mode = True
    predict.expose_opp_cards = True
    predict.hold_lock = False
    predict.hold_lock_px = None
    predict.wants_ext = True
    predict.aggression = 1.0
    predict.infer_elo = float(cfg.get("infer_elo", 2200.0))
    predict.spec = None
    return predict
