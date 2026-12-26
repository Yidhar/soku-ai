"""Live predictor for v13 checkpoints (policy.make_predictor dispatches here for feature_version 13).

  predict(f, side, h, *, ext=None, pending=None, lag=0, ready=None) -> ((screen dir, buttons bitmask, intent, hold idx), h)

`f` / `ext` are the TRUE newest frame and its extension packet (the observation delay is applied inside: the opponent
comes from `lag` frames back, `ready` False = not observed yet; default: lag frames exist since the round start),
`pending` the K world keys decided but not executed (oldest first; K = predict.input_delay). `h` None starts a round
(a new match when the frame says no round was won yet). The GRU steps every frame, as in training (run_agent calls
the predictor every frame and the macro takes a decision only when idle). One traced + frozen graph per call
(model_v13.make_live_step): ~2.9 ms per frame on one desktop CPU thread with the feature assembly.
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


def _warm_step(net, calls=3):
    """The traced + frozen LiveStep, warmed on an all-zero input of the live shapes (ppo_v13.FLAT_LAYOUT)."""
    from .ppo_v13 import FLAT_DIM, unpack
    x = unpack(torch.zeros(1, FLAT_DIM))
    x["extra"] = torch.zeros(1, M.EXTRA)
    with torch.inference_mode():
        step = M.make_live_step(net, x)
        h = torch.zeros(1, net.cfg["d"])
        u = torch.full((1, 30), 0.5)
        for _ in range(calls):
            step(h, u, torch.tensor(1.0), *[x[k] for k in M.LIVE_KEYS])
    return step


def _warm_features(kv, K):
    """One feature build on a neutral frame: loads the lazily read game tables now instead of on the first live
    frame (~0.15 s)."""
    from . import protocol as w
    lv = LiveV13(kv)
    lv.new_segment()
    f = w.Frame(1, 0, (w.Fighter(character=0, face=1), w.Fighter(character=0, face=-1)))
    lv.push(f, None)
    lv.features(0, 0, K, (((0, 0, 0),) * K))
    from .object_triggers import trigger_rules
    trigger_rules()          # the object trigger table (read when the first object shows up, ~0.13 s)


def make_predictor_v13(ck, temperature=None, greedy=False, input_delay=None, **_ignored):
    torch.set_num_threads(1)
    net = net_from_v13(ck)
    cfg = ck["config"]
    K = int(input_delay if input_delay is not None else os.environ.get("SOKU_V13_INPUT_DELAY", cfg.get("input_delay", 0)))
    if not 0 <= K <= M.K_MAX:
        raise ValueError(f"v13 input delay must be 0..{M.K_MAX}")
    temp = float(temperature if temperature is not None else 1.0)
    T = torch.tensor(max(temp, 1e-3))
    kv = cfg.get("knowledge_version")
    lives = {}
    step_box = {}

    if os.environ.get("SOKU_V13_LAZY_TRACE", "0") != "1":
        # Trace, freeze and run the graph now, at load time (the router prewarms every specialist at agent start):
        # done lazily on the first frame of a match it cost ~0.4 s (trace + freeze) and ~40 ms (the profiling
        # executor's first optimisation) - 25-45 frames of held input at round start. Inputs have fixed shapes
        # (object pools padded to E_ENEMY / E_BACK), so one warm graph serves every frame.
        step_box["s"] = _warm_step(net)
        _warm_features(kv, K)

    def tensors(x, extra):
        t = {k: torch.from_numpy(np.asarray(v)) for k, v in x.items()}
        t["extra"] = torch.from_numpy(extra)
        return t

    @torch.inference_mode()
    def predict(f, side, h, *, ext=None, pending=None, lag=0, ready=None, defer_hist=False, k=None, opp=None,
                replace_last=False, opp_prev=None):
        """k: this frame's own input delay (netplay: giuroll's local delay, read every frame; None = the configured
        K). opp: (frame, ext) of the opponent's source - netplay: the confirmed snapshot of frame F - lag; then `lag`
        is that snapshot's age. replace_last: this packet repeats the previous frame number with a corrected state
        (it replaces the newest history entry; the GRU still steps: the game asks for an input). opp_prev: with `opp`,
        the confirmed frame before it (its opponent vy gives the vertical extrapolation's gravity term)."""
        lv = lives.get(side)
        if h is None:
            if lv is None or (f.p1_wins == 0 and f.p2_wins == 0 and getattr(f, "current_round", 0) == 0):
                lv = lives[side] = LiveV13(kv)
            lv.new_segment()
            h = torch.zeros(1, net.cfg["d"])
        if replace_last:
            lv.replace_last(f, ext)
        else:
            lv.push(f, ext)
        lag = int(lag or 0)
        Kf = K if k is None else min(max(int(k), 0), M.K_MAX)
        pend = tuple(pending or ())[-Kf:] if Kf else ()
        if opp is not None:
            x = lv.features(side, lag, Kf, pend, opp=opp, opp_prev=opp_prev)
            lag_in = lag
        else:
            x = lv.features(side, lag, Kf, pend)
            if ready is not None and not ready:        # the caller's delay is still filling: opponent unknown
                x = lv.features(side, len(lv.seg), Kf, pend)
            lag_in = min(lag, len(lv.seg) - 1)
        p = f.players[side]
        from .assemble_v13 import ego_key
        d0, b0 = ego_key(p.kx, p.ky, p.buttons & 0xFF, p.face)     # the key that executed into this frame
        extra = np.zeros((1, M.EXTRA), np.float32)
        extra[0, int(d0)] = 1.0
        extra[0, 9:15] = b0
        extra[0, 15] = x["ext_ok"][0]
        extra[0, M.EXTRA_K0 + Kf] = 1.0
        extra[0, M.EXTRA_LAG], extra[0, M.EXTRA_LAG_HI] = M.extra_lag(lag_in)
        xt = tensors(x, extra)
        step = step_box.get("s")
        if step is None:
            step = step_box["s"] = M.make_live_step(net, xt)
        u = torch.full((1, 30), 0.5) if greedy else torch.rand(1, 30)
        hn, intent, d, b, hold = step(h, u, T, *[xt[k] for k in M.LIVE_KEYS])
        i = int(intent[0])
        bits = int(sum(int(b[0, j]) << j for j in range(6)))
        # The policy samples an ego (facing-relative) direction; Macro.tick plays direct inputs as screen keys
        # (only motions are mirrored by face), so convert exactly as training does (ppo_v13.fused_act).
        from .policy import direction_world
        return (direction_world(int(d[0]), p.face), bits, i, int(hold[0]) if i == 0 else 0), hn

    predict.character = cfg.get("character")
    predict.delay, predict.delay_min = int(cfg.get("delay", 4)), int(cfg.get("delay_min", 2))
    predict.input_delay = K
    predict.feature_version = FEATURE_VERSION_V13
    predict.hold_durations = (1, 2, 3, 4)
    predict.interruptible = True
    predict.v8_mode = True
    predict.expose_opp_cards = True
    predict.hold_lock = False
    from .policy import checkpoint_air_frame_control
    predict.air_frame_control = checkpoint_air_frame_control(ck)   # run_agent: env.air_combo_lock each frame
    predict.hold_lock_px = None
    predict.wants_ext = True
    predict.aggression = 1.0
    predict.infer_elo = float(cfg.get("infer_elo", 2200.0))
    predict.spec = None
    return predict
