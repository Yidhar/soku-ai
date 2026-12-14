"""Live predictor for V14 Config C checkpoints (dispatched by run_agent.py for feature_version == 14).

  predict(f, side, h, *, ext=None, pending=None, lag=0, ready=None, k=None, opp=None,
          replace_last=False, opp_prev=None, reset_match=False)
      -> ((world_dir, buttons_bitmask, intent, hold_idx), (h_fast_next, h_slow_next))

Key V14 live guarantees:
  - Uses traced + frozen `model_v14.LiveStepV14` (ZERO Critic / ZERO h_bullet / ZERO aux_* parameters,
    cached `weather_ref_buf`, branchless `h_slow` update, unified temperature-scaled categorical sampling).
  - Strictly actor-fair features via `LiveV14` (dual-hand Mountain Vapor masking, delayed `op_cards`,
    zero CTDE fields, 48-dim causal `OpponentProfileV14`).
  - `h_fast` resets on round boundaries; `h_slow` and `OpponentProfileV14` PERSIST across rounds within
    a BO3 match and reset ONLY on a new match.
  - Unambiguous V14 action decoding (`decode_v14_action`): `intent=5 UseCard` exclusively owns `bit5`
    with fixed hold=1; `intent=0 Direct` uses 12-way Sp-free `CHORDS_V14`; 60Hz `air_combo_lock` DELETED.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from . import model_v14 as M
from . import ppo_v14 as P14
from .env import DIR
from .live_v14 import LiveV14
from .v14_action import HOLD_DURATIONS_V14, decode_v14_action

FEATURE_VERSION_V14 = 14
_DIR_TO_IDX = {d: i for i, d in enumerate(DIR)}


def is_v14(ck) -> bool:
    return (ck.get("config") or {}).get("feature_version") == FEATURE_VERSION_V14


def net_from_v14(ck) -> M.PolicyV14:
    """Load inference-only PolicyV14 (aux=False, ZERO critic/aux parameters)."""
    actor, _ = P14.load_v14_checkpoint(ck, load_critic=False, aux=False)
    return actor.eval()


def _warm_step(net: M.PolicyV14, calls: int = 3, *, greedy: bool = False):
    """Trace, freeze, and warm `LiveStepV14` on dummy batch-1 tensors."""
    ex = M.dummy_actor_inputs(net, batch=1, device="cpu")
    with torch.inference_mode():
        step = M.make_live_step_v14(net, example=ex, flat_input=False, greedy=greedy, freeze=True)
        h_fast = torch.zeros(1, net.d, dtype=torch.float32)
        h_slow = torch.zeros(1, net.d_slow, dtype=torch.float32)
        temp = torch.tensor(1.0, dtype=torch.float32)
        u = torch.full((1, M.U_DIM_V14), 0.5, dtype=torch.float32)
        vals = [ex[k] for k in M.LIVE_KEYS_V14]
        for _ in range(calls):
            step(*vals, h_fast, h_slow, temp, u)
    return step


def _warm_features(kv, K: int):
    """Pre-load game tables & trigger rules on a neutral frame so frame 1 has zero cold-load stall."""
    from . import protocol as w
    lv = LiveV14(kv)
    lv.new_segment()
    f = w.Frame(1, 21, (w.Fighter(character=0, face=1), w.Fighter(character=0, face=-1)))
    lv.push(f, None)
    lv.features(0, 0, K, ((0, 0, 0),) * K)
    from .object_triggers import trigger_rules_v14
    trigger_rules_v14()


def _ego_dir_one(kx: int, ky: int, face: int) -> int:
    ego = -1 if int(face) < 0 else 1
    ex = int(kx) * ego
    ex = -1 if ex < -1 else (1 if ex > 1 else ex)
    ey = -1 if int(ky) < -1 else (1 if int(ky) > 1 else int(ky))
    return _DIR_TO_IDX.get((ex, ey), 0)


def make_predictor_v14(ck, temperature=None, greedy: bool = False, input_delay=None, **_ignored):
    """Build a 1-thread CPU traced live predictor for a V14 checkpoint."""
    torch.set_num_threads(1)
    net = net_from_v14(ck)
    cfg = ck.get("config") or {}
    K = int(input_delay if input_delay is not None else os.environ.get("SOKU_V14_INPUT_DELAY", cfg.get("input_delay", 0)))
    if not 0 <= K <= M.K_MAX:
        raise ValueError(f"v14 input delay must be 0..{M.K_MAX}")
    temp = float(temperature if temperature is not None else 1.0)
    T_tensor = torch.tensor(max(temp, 1e-4), dtype=torch.float32)
    kv = cfg.get("knowledge_version")
    greedy_flag = bool(greedy)

    lives = {}
    last_h_slow = {}
    step_box = {}

    if os.environ.get("SOKU_V14_LAZY_TRACE", "0") != "1":
        step_box["s"] = _warm_step(net, greedy=greedy_flag)
        _warm_features(kv, K)

    live_keys = M.LIVE_KEYS_V14
    extra_buf = np.zeros((1, M.EXTRA), dtype=np.float32)
    extra_t = torch.from_numpy(extra_buf)
    u_greedy = torch.full((1, M.U_DIM_V14), 0.5, dtype=torch.float32)

    @torch.inference_mode()
    def predict(
        f,
        side: int,
        h,
        *,
        ext=None,
        pending=None,
        lag: int = 0,
        ready=None,
        defer_hist: bool = False,
        k=None,
        opp=None,
        replace_last: bool = False,
        opp_prev=None,
        reset_match: bool = False,
    ):
        lv = lives.get(side)
        if h is None:
            is_new_match = (
                bool(reset_match)
                or lv is None
                or (int(f.p1_wins) == 0 and int(f.p2_wins) == 0 and int(getattr(f, "current_round", 0)) == 0)
            )
            if is_new_match:
                lv = lives[side] = LiveV14(kv)
                h_slow = torch.zeros(1, net.d_slow, dtype=torch.float32)
            else:
                h_slow = last_h_slow.get(side)
                if h_slow is None:
                    h_slow = torch.zeros(1, net.d_slow, dtype=torch.float32)
            lv.new_segment()
            h_fast = torch.zeros(1, net.d, dtype=torch.float32)
        elif isinstance(h, tuple) and len(h) == 2:
            h_fast, h_slow = h
            if lv is None:
                lv = lives[side] = LiveV14(kv)
                lv.new_segment()
            if h_fast is None:
                lv.new_segment()
                h_fast = torch.zeros(1, net.d, dtype=torch.float32)
            if h_slow is None:
                h_slow = torch.zeros(1, net.d_slow, dtype=torch.float32)
        else:
            raise ValueError("V14 hidden state `h` must be None or (h_fast, h_slow)")

        if replace_last:
            lv.replace_last(f, ext)
        else:
            lv.push(f, ext)

        lag_i = int(lag or 0)
        Kf = K if k is None else min(max(int(k), 0), M.K_MAX)
        pend = tuple(pending or ())[-Kf:] if Kf else ()
        if opp is not None:
            x = lv.features(side, lag_i, Kf, pend, opp=opp, opp_prev=opp_prev)
            lag_in = lag_i
        else:
            eff_lag = len(lv.seg) if (ready is not None and not ready) else lag_i
            x = lv.features(side, eff_lag, Kf, pend)
            lag_in = min(lag_i, max(len(lv.seg) - 1, 0))

        # Populate preallocated extra [1, 32]
        p = f.players[side]
        extra_buf.fill(0.0)
        extra_buf[0, _ego_dir_one(p.kx, p.ky, p.face)] = 1.0
        b_ex = int(p.buttons) & 0x3F
        for j in range(6):
            if (b_ex >> j) & 1:
                extra_buf[0, 9 + j] = 1.0
        extra_buf[0, 15] = float(x["ext_ok"][0])
        extra_buf[0, M.EXTRA_K0 + Kf] = 1.0
        extra_buf[0, M.EXTRA_LAG] = float(lag_in) / M.LAG_SCALE
        extra_buf[0, M.EXTRA_LAG_HI] = 1.0 if lag_in > 4 else 0.0

        vals = [
            extra_t if key == "extra" else torch.from_numpy(x[key])
            for key in live_keys
        ]
        step = step_box.get("s")
        if step is None:
            step = step_box["s"] = M.make_live_step_v14(net, flat_input=False, greedy=greedy_flag, freeze=True)
        u = u_greedy if greedy_flag else torch.rand(1, M.U_DIM_V14, dtype=torch.float32)
        action_7, h_fast_next, h_slow_next = step(*vals, h_fast, h_slow, T_tensor, u)
        last_h_slow[side] = h_slow_next

        intent_i = int(action_7[0][0])
        dir_i = int(action_7[1][0])
        chord_i = int(action_7[2][0])
        use_d_i = int(action_7[3][0])
        skill_bc_i = int(action_7[4][0])
        hold_i = int(action_7[5][0])
        macro_act = decode_v14_action(intent_i, dir_i, chord_i, use_d_i, skill_bc_i, hold_i, int(p.face))
        return macro_act, (h_fast_next, h_slow_next)

    predict.character = cfg.get("character")
    predict.delay = int(cfg.get("delay", 4))
    predict.delay_min = int(cfg.get("delay_min", 2))
    predict.input_delay = K
    predict.feature_version = FEATURE_VERSION_V14
    predict.hold_durations = HOLD_DURATIONS_V14
    predict.interruptible = True
    predict.v8_mode = False
    predict.v14_mode = True
    predict.expose_opp_cards = True
    predict.hold_lock = False
    predict.air_frame_control = False  # 60Hz air_combo_lock is DELETED in V14
    predict.hold_lock_px = None
    predict.wants_ext = True
    predict.temperature = temp
    predict.aggression = 1.0
    predict.infer_elo = float(cfg.get("infer_elo", 2200.0))
    predict.spec = None
    return predict
