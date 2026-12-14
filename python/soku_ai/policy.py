"""Phase 3B/9 policy contract: distributions and stored actions are always ego-relative."""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from .model import (
    ActionHistory,
    FrameTracker,
    HOLD_DURATIONS_LEGACY,
    HOLD_DURATIONS_V8,
    SokuActorCritic,
    checkpoint_feature_version as _checkpoint_feature_version_legacy,
    checkpoint_hold_durations,
    checkpoint_infer_elo,
    checkpoint_opp_pred,
    checkpoint_uses_prev_action,
    checkpoint_v12,
    features,
    human_policy_logits,
    net_from_checkpoint,
)
from .model_v12 import (
    NUM_INTENTS_V12,
    SKILL_INTENTS_V12,
    V12_INTENT_INDICES,
    V12_INTENT_TO_COMPACT,
)
from .protocol import VERSION
from .env import DIR, validate_delay

# Phase 9 (v8): intent=5 (legacy spell macro) is retired; buttons[5] owns SpellCard cleanly without clobbering.
V8_INTENT_INDICES = (0, 1, 2, 3, 4, 6, 7)
_V8_INTENT_TO_COMPACT = (0, 1, 2, 3, 4, 0, 5, 6)


def _intent_tables(n_intents):
    """(valid intent ids, intent -> compact index, skill intents) for 8 (v8..v11) or 9 (v12, + 421) intents."""
    if n_intents == NUM_INTENTS_V12:
        return V12_INTENT_INDICES, V12_INTENT_TO_COMPACT, SKILL_INTENTS_V12
    return V8_INTENT_INDICES, _V8_INTENT_TO_COMPACT, (1, 2, 3, 4)


def _skill_mask(intent, skills):
    m = (intent >= 1) & (intent <= 4)
    if 8 in skills:
        m = m | (intent == 8)
    return m


def checkpoint_feature_version(ck) -> int:
    """Return validated feature_version (3..14; accepts V14 Config C checkpoints for RosterRouter)."""
    if (ck.get("config") or {}).get("feature_version") == 14:
        return 14
    return _checkpoint_feature_version_legacy(ck)


def checkpoint_character(ck, default=0):
    """Return the advertised fighter, or the caller's legacy/roster fallback."""
    char = ck.get("config", {}).get("character")
    return char if type(char) is int and 0 <= char < 20 else default


def checkpoint_delay(ck):
    cfg = ck["config"]
    return validate_delay(cfg.get("delay"), cfg.get("delay_min"))


def checkpoint_delay_process(ck):
    """The observation lag process a v13 delay-8 checkpoint was trained with ("mix"), None for every other model
    (its delay / delay_min walk)."""
    v = (ck.get("config") or {}).get("delay_process")
    return v if v in ("walk", "net", "mix") else None


def checkpoint_air_frame_control(ck):
    """True for v13 checkpoints trained with air-combo frame control (env.air_combo_lock; config v13
    air_frame_control): evaluation and live must decide every frame in air combos for them too."""
    cfg = ck.get("config") or {}
    return cfg.get("feature_version") == 13 and bool((cfg.get("v13") or {}).get("air_frame_control"))


def checkpoint_delay8(ck):
    """True for v13 checkpoints trained with the delay-8 processes (K 0..8 per frame, explicit lag input)."""
    cfg = ck.get("config") or {}
    return cfg.get("feature_version") == 13 and bool((cfg.get("v13") or {}).get("delay8")) and         cfg.get("delay_process") is not None


def checkpoint_input_delay(ck):
    """Frames between the model deciding an input and the game applying it (0 for every model trained
    before 2026-12-09). Netplay delays the local player's inputs; a model trained for that sees the current
    frame (`delay` 0) and has `input_delay` > 0."""
    value = ck["config"].get("input_delay", 0)
    if type(value) is not int or not 0 <= value <= 10:
        raise ValueError("input_delay must be an integer in 0..10")
    return value


def opponent_temperature(ck):
    return 1. if "training" in ck else .6


def positive_aggression(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("aggression must be positive and finite")
    return value


def _positive_temp(name, value):
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _unit_threshold(name, value):
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value < 1.0:
        raise ValueError(f"{name} must be finite in [0, 1)")
    return value


def _validate_checkpoint(ck):
    if ck["config"].get("wire_version") != VERSION:
        raise ValueError("incompatible checkpoint wire version")
    checkpoint_delay(ck)
    return checkpoint_feature_version(ck)


@dataclass(frozen=True)
class InferenceSpec:
    """Unified production inference contract for v4_backup, v5..v7 legacy, and v8 policies."""
    temperature: float = 1.0
    btn_temperature: float = 1.0
    btn_floor: float = 0.0
    guard_gate: float = 0.0
    far_a_floor: float = 0.0
    use_macro: bool = True
    aggression: float = 1.0
    elo: float = 2000.0
    style: int = 0
    expose_opp_cards: bool = False
    hold_durations: tuple[int, ...] = HOLD_DURATIONS_LEGACY
    interruptible: bool = False
    v8_mode: bool = False

    @classmethod
    def from_checkpoint(cls, ck, **overrides) -> "InferenceSpec":
        fv = _validate_checkpoint(ck)
        is_ppo = "training" in ck
        char_id = checkpoint_character(ck, default=None)
        if fv >= 8:
            base = dict(
                temperature=1.0 if is_ppo else 0.6,
                btn_temperature=1.0,
                btn_floor=0.0,
                guard_gate=0.0,
                far_a_floor=0.0,
                use_macro=True,
                aggression=1.0,
                elo=checkpoint_infer_elo(ck),
                style=0,
                expose_opp_cards=True,
                hold_durations=checkpoint_hold_durations(ck),
                interruptible=True,
                v8_mode=True,
            )
        elif fv == 4 and is_ppo:
            # v4_backup production parity (prevents nerfed T=1.0/no-guard_gate sandbagging in eval & self-play)
            base = dict(
                temperature=0.7,
                btn_temperature=1.0,
                btn_floor=0.02,
                guard_gate=0.35,
                far_a_floor=0.25 if char_id == 5 else 0.0,
                use_macro=True,
                aggression=1.0,
                elo=2200.0,
                style=0,
                expose_opp_cards=False,
                hold_durations=(1,),
                interruptible=False,
                v8_mode=False,
            )
        else:
            base = dict(
                temperature=1.0 if is_ppo else 0.6,
                btn_temperature=1.0,
                btn_floor=0.0,
                guard_gate=0.0,
                far_a_floor=0.0,
                use_macro=True,
                aggression=1.0,
                elo=2200.0,
                style=0,
                expose_opp_cards=False,
                hold_durations=checkpoint_hold_durations(ck),
                interruptible=False,
                v8_mode=False,
            )
        for k, v in overrides.items():
            if v is not None:
                if k not in base:
                    raise ValueError(f"unknown InferenceSpec override: {k!r}")
                base[k] = v
        base["temperature"] = _positive_temp("temperature", base["temperature"])
        base["btn_temperature"] = _positive_temp("btn_temperature", base["btn_temperature"])
        base["btn_floor"] = _unit_threshold("btn_floor", base["btn_floor"])
        base["guard_gate"] = _unit_threshold("guard_gate", base["guard_gate"])
        base["far_a_floor"] = _unit_threshold("far_a_floor", base["far_a_floor"])
        base["aggression"] = positive_aggression(base["aggression"])
        base["elo"] = float(base["elo"])
        base["style"] = int(base["style"])
        base["use_macro"] = bool(base["use_macro"])
        base["expose_opp_cards"] = bool(base["expose_opp_cards"])
        base["hold_durations"] = tuple(int(x) for x in base["hold_durations"])
        base["interruptible"] = bool(base["interruptible"])
        base["v8_mode"] = bool(base["v8_mode"])
        return cls(**base)


def read_inference_checkpoint(path):
    torch.set_num_threads(1)
    from .model_v12 import ensure_v12_rev
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck.get("config") or {}).get("feature_version") in (13, 14):  # v13/v14: own loaders (predict_v13 / predict_v14)
        return ck
    ck = ensure_v12_rev(ck)
    _validate_checkpoint(ck)
    return ck


def _load_net_weights(net, sd):
    if net.feature_version == 5 and "action_continuity.weight" not in sd:
        sd = {**sd, "action_continuity.weight": torch.zeros_like(net.action_continuity.weight)}
    net.load_state_dict(sd)


def _apply_button_gates(bp, d_probs, ego_d, *, btn_floor=0.0, guard_gate=0.0, far_a_floor=0.0,
                        ego_dir=True, frame=None, side=0):
    if btn_floor <= 0.0 and guard_gate <= 0.0 and far_a_floor <= 0.0:
        return bp
    bp = bp.clone()
    if btn_floor > 0.0:
        bp[:4] = torch.where(bp[:4] < btn_floor, torch.zeros_like(bp[:4]), bp[:4])
    if far_a_floor > 0.0 and frame is not None:
        me, opp = frame.players[side], frame.players[1 - side]
        if opp.face != 0 and abs(me.x - opp.x) > 280.0 and bp[0].item() < far_a_floor:
            bp[0] = 0.0
    if guard_gate > 0.0 and ego_dir and ego_d in (1, 4) and (d_probs[1] + d_probs[4]).item() >= 0.45:
        bp[:4] = torch.where(bp[:4] < guard_gate, torch.zeros_like(bp[:4]), bp[:4])
    return bp


def make_predictor(ck, elo=None, style=0, temperature=None, btn_temperature=None, greedy=False,
                   use_macro=None, aggression=1.0, *, btn_floor=None, guard_gate=None, far_a_floor=None):
    """Build the live BC/PPO predictor from an already loaded CPU checkpoint."""
    fv_raw = (ck.get("config") or {}).get("feature_version")
    if fv_raw == 13:
        from .predict_v13 import make_predictor_v13
        return make_predictor_v13(ck, temperature=temperature, greedy=greedy)
    if fv_raw == 14:
        from .predict_v14 import make_predictor_v14
        return make_predictor_v14(ck, temperature=temperature, greedy=greedy)
    cfg = ck["config"]
    version = _validate_checkpoint(ck)
    spec = InferenceSpec.from_checkpoint(
        ck,
        elo=elo,
        style=style,
        temperature=temperature,
        btn_temperature=btn_temperature,
        use_macro=use_macro,
        aggression=aggression,
        btn_floor=btn_floor,
        guard_gate=guard_gate,
        far_a_floor=far_a_floor,
    )
    # Preserve legacy explicit-None default for callers expecting 0.0 gates on non-manifest v4 unless specified
    if version < 8:
        eff_btn_floor = 0.0 if btn_floor is None else spec.btn_floor
        eff_guard_gate = 0.0 if guard_gate is None else spec.guard_gate
        eff_far_a_floor = 0.0 if far_a_floor is None else spec.far_a_floor
        eff_use_macro = False if use_macro is None else spec.use_macro
        eff_temp = (1.0 if "training" in ck else 0.6) if temperature is None else spec.temperature
        eff_btn_temp = 1.0 if btn_temperature is None else spec.btn_temperature
        eff_elo = 2200.0 if elo is None else spec.elo
    else:
        eff_btn_floor = spec.btn_floor
        eff_guard_gate = spec.guard_gate
        eff_far_a_floor = spec.far_a_floor
        eff_use_macro = spec.use_macro
        eff_temp = spec.temperature
        eff_btn_temp = spec.btn_temperature
        eff_elo = spec.elo

    ego_dir = bool(cfg.get("ego_dir", False))
    net = net_from_checkpoint(ck).eval()
    v12 = checkpoint_v12(ck)
    input_delay = checkpoint_input_delay(ck)
    # Undo the training loss's class-prior shift when *sampling* human actions.
    default_w = [1] + [16] * (8 if version >= 12 else 7)
    intent_weights = torch.tensor(cfg.get("intent_loss_weights", default_w), dtype=torch.float32)
    _load_net_weights(net, ck["model_state_dict"])
    bc_trigger_assist = "training" not in ck
    e, s = torch.tensor([eff_elo], dtype=torch.float32), torch.tensor([spec.style], dtype=torch.long)
    condition = torch.tensor([spec.aggression], dtype=torch.float32)

    last_tracker = {}

    @torch.inference_mode()
    def predict(f, side, h, *, defer_hist=False, ext=None, pending=None):
        """v12 also reads `ext` (the protocol.Ext of frame `f`, None when the game sends none) and `pending`
        (world keys sent but not executed yet; used when the checkpoint has input_delay > 0)."""
        if version >= 8:
            if h is None:
                # New round (or first call): fresh timing state, but equipped skills are match-level.
                gru_h, tracker = None, FrameTracker(v12=version >= 12)
                prev_tr = last_tracker.get(side)
                if prev_tr is not None:
                    tracker.inherit_match(prev_tr)
            else:
                gru_h, tracker = h
            last_tracker[side] = tracker
            tracker.update(f, side)
            enc = net.encode_actor(features(f, side, "cpu", version, tracker=tracker, ext=ext,
                                            pending=pending, input_delay=input_delay,
                                            knowledge_version=getattr(net, "knowledge", None)))
            gru_h, feat = net.actor_step(enc, e, s, gru_h, condition)
            heads = net.actor_heads(feat)
            ego, world = act(
                heads,
                intent_weights,
                f.players[side].face,
                macro=eff_use_macro,
                greedy=greedy,
                temperature=eff_temp,
                btn_temperature=eff_btn_temp,
                btn_floor=eff_btn_floor,
                guard_gate=eff_guard_gate,
                far_a_floor=eff_far_a_floor,
                frame=f,
                side=side,
                net=net,
                policy_feat=feat,
                v8_mode=True,
                ego_dir=ego_dir,
            )
            return (world if ego_dir else ego), (gru_h, tracker)

        if version in (5, 7):
            gru_h, hist = (None, ActionHistory()) if h is None else h
            prev_vec = hist.vector()
        else:
            gru_h, hist, prev_vec = h, None, None
        enc = net.actor(features(f, side, "cpu", version))
        heads, gru_h = (
            net.policy_encoded(enc, e, s, gru_h, condition, prev_vec)
            if prev_vec is not None else net.policy_encoded(enc, e, s, gru_h, condition)
        )
        d, b, intents, *rest = human_policy_logits(heads, intent_weights)
        if greedy:
            d_idx = d.argmax(1).item()
            bits = (b.sigmoid()[0] >= 0.5).tolist()
        else:
            d_probs = d.softmax(1)[0]
            d_idx = torch.multinomial((d / eff_temp).softmax(1), 1).item()
            bp = (b / eff_btn_temp).sigmoid()[0]
            bp = _apply_button_gates(
                bp, d_probs, d_idx,
                btn_floor=eff_btn_floor, guard_gate=eff_guard_gate, far_a_floor=eff_far_a_floor,
                ego_dir=ego_dir, frame=f, side=side,
            )
            bits = torch.bernoulli(bp).tolist()
        intent = 0
        if eff_use_macro:
            intent = intents.argmax(1).item() if greedy else torch.multinomial(intents.softmax(1), 1).item()
        if bc_trigger_assist and 1 <= intent <= 4 and not any(bits[:3]):
            # A confirmed skill has a trigger: don't spend three ticks on a dry
            # motion when all independent Bernoulli samples happened to be zero.
            trigger = b[0, 1:3] / eff_btn_temp
            pick = int(trigger.argmax()) if greedy else torch.multinomial(trigger.softmax(0), 1).item()
            bits[1 + pick] = 1
        bitmask = sum(int(bit) << j for j, bit in enumerate(bits))
        if hist is not None:
            if not defer_hist:
                hist.update(d_idx, bitmask)
            out_h = (gru_h, hist)
        else:
            out_h = gru_h
        if ego_dir:
            d_idx = direction_world(d_idx, f.players[side].face)
        if rest:
            hl = rest[0]
            if intent != 0:
                hold_idx = 0
            elif greedy:
                hold_idx = hl.argmax(1).item()
            else:
                hold_idx = torch.multinomial((hl / eff_temp).softmax(1), 1).item()
            return (d_idx, bitmask, intent, hold_idx), out_h
        return (d_idx, bitmask, intent), out_h

    predict.character = checkpoint_character(ck, default=None)
    predict.delay, predict.delay_min = checkpoint_delay(ck)
    predict.input_delay = checkpoint_input_delay(ck)
    predict.feature_version = version
    predict.aggression = spec.aggression
    predict.expose_opp_cards = spec.expose_opp_cards
    predict.hold_durations = spec.hold_durations
    predict.interruptible = spec.interruptible
    predict.v8_mode = spec.v8_mode
    predict.infer_elo = eff_elo
    predict.spec = spec
    # v12: decide every frame in combos / at close range (env.Macro frame control), extension packets wanted.
    predict.hold_lock_px = v12.get("hold_lock_px") if v12 else None
    predict.hold_lock = bool(v12) and bool(v12.get("hold_lock", True))
    predict.wants_ext = bool(v12.get("ext")) if v12 else False
    return predict


def load_policy(path):
    """(net, intent weights, checkpoint); v13 -> PPOAdapterV13, v14 -> PPOAdapterV14."""
    ck0 = torch.load(path, map_location="cpu", weights_only=True)
    fv0 = (ck0.get("config") or {}).get("feature_version")
    if fv0 == 13:
        from .ppo_v13 import adapter_from_checkpoint
        return adapter_from_checkpoint(ck0), torch.ones(9), ck0
    if fv0 == 14:
        from .ppo_v14 import load_v14_checkpoint
        adapter, ck_out = load_v14_checkpoint(ck0, as_adapter=True)
        return adapter, torch.ones(9), ck_out
    return _load_policy_v12(path)


def _load_policy_v12(path):
    from .model_v12 import ensure_v12_rev
    ck = ensure_v12_rev(torch.load(path, map_location="cpu", weights_only=True))
    cfg = ck["config"]
    version = _validate_checkpoint(ck)
    if cfg["ego_dir"] != True:
        raise ValueError(f"incompatible checkpoint: {path}")
    with torch.random.fork_rng(devices=[]):
        net = net_from_checkpoint(ck).eval()
    _load_net_weights(net, ck["model_state_dict"])
    weights = torch.tensor(cfg["intent_loss_weights"], dtype=torch.float32)
    n_int = NUM_INTENTS_V12 if version >= 12 else 8
    if weights.shape != (n_int,) or not torch.isfinite(weights).all() or weights.min() <= 0:
        raise ValueError("invalid intent prior")
    return net, weights, ck


def direction_world(idx, face):
    x, y = DIR[idx]
    return DIR.index((x if face >= 0 else -x, y))


def _act_v12(net, feat, weights, face, *, macro, greedy, temperature, btn_temperature, btn_floor, guard_gate,
             far_a_floor, frame, side, ego_dir, return_hold_logits, return_heads, i_pre=None):
    """Autoregressive v12 sampling: intent -> direction | intent -> buttons | intent, direction -> hold |
    direction, buttons. The temperatures, gates and greedy rules are those of the v8 path, applied to the
    conditional distributions. `return_heads`: also the raw (d, b, i, hold) logits at the sampled prefix, which
    are what `log_prob` / PPO score (the same numbers `net.ar_heads` gives for this action)."""
    from .model_v12 import NUM_INTENTS_V12 as NI, button_logits
    i_raw = net.intent(feat) if i_pre is None else i_pre
    i = i_raw - torch.as_tensor(weights, dtype=i_raw.dtype, device=i_raw.device).log()
    if not macro:
        intent_val = 0
    else:
        idx_t = torch.tensor(V12_INTENT_INDICES, device=i.device, dtype=torch.long)
        i_valid = i.index_select(-1, idx_t)
        c_idx = int(i_valid.argmax(-1).item()) if greedy else int(torch.multinomial(i_valid.softmax(-1), 1).item())
        intent_val = V12_INTENT_INDICES[c_idx]
    io = F.one_hot(torch.tensor([intent_val], device=feat.device), NI).to(feat.dtype)
    d = net.direction(feat)
    if intent_val == 0:
        if greedy:
            ego_d = int(d.argmax(-1).item())
        else:
            ego_d = int(torch.multinomial((d / temperature if temperature != 1. else d).softmax(-1), 1).item())
        do = F.one_hot(torch.tensor([ego_d], device=feat.device), 9).to(feat.dtype)
        b = button_logits(net, feat, io, do)
        if greedy:
            bits = (b[0] >= 0).tolist()
        else:
            d_probs = d.softmax(-1)[0]
            bp = (b / btn_temperature if btn_temperature != 1. else b).sigmoid()[0]
            bp = _apply_button_gates(
                bp, d_probs, ego_d, btn_floor=btn_floor, guard_gate=guard_gate, far_a_floor=far_a_floor,
                ego_dir=ego_dir, frame=frame, side=side,
            )
            bits = torch.bernoulli(bp).tolist()
        bitmask = sum(int(v) << j for j, v in enumerate(bits))
        hl = net.hold_logits(feat, ego_d, bitmask)
        hold_val = int(hl.argmax(-1).item()) if greedy else int(torch.multinomial(hl.softmax(-1), 1).item())
    else:
        ego_d = 0
        do = F.one_hot(torch.tensor([0], device=feat.device), 9).to(feat.dtype)
        b = button_logits(net, feat, io, do)
        if intent_val in SKILL_INTENTS_V12:
            trig_logits = b[0, 1:3] if (greedy or btn_temperature == 1.) else (b[0, 1:3] / btn_temperature)
            trig = int(trig_logits.argmax().item()) if greedy else int(torch.multinomial(trig_logits.softmax(0), 1).item())
            bitmask = 2 if trig == 0 else 4
        else:
            bitmask = 0                   # dash motions: no buttons
        hold_val = 0
        hl = net.hold_logits(feat, ego_d, bitmask) if (return_hold_logits or return_heads) else None
    ego = (ego_d, bitmask, intent_val, hold_val)
    world = (direction_world(ego_d, face), bitmask, intent_val, hold_val)
    if return_heads:
        return ego, world, (d, b, i_raw, hl)
    if return_hold_logits:
        return ego, world, hl
    return ego, world


def act(heads, weights, face, *, macro=True, greedy=False, temperature=1., btn_temperature=1.,
        btn_floor=0.0, guard_gate=0.0, far_a_floor=0.0, frame=None, side=0,
        net=None, policy_feat=None, v8_mode=False, ego_dir=True, return_hold_logits=False, return_heads=False):
    if net is not None and net.feature_version >= 12:
        if policy_feat is None:
            raise ValueError("v12 act() requires net and policy_feat")
        return _act_v12(
            net, policy_feat, weights, face, macro=macro, greedy=greedy, temperature=temperature,
            btn_temperature=btn_temperature, btn_floor=btn_floor, guard_gate=guard_gate, far_a_floor=far_a_floor,
            frame=frame, side=side, ego_dir=ego_dir, return_hold_logits=return_hold_logits,
            return_heads=return_heads,
            # the intent logits actor_heads already computed (ARHeads.i) are not computed again
            i_pre=getattr(heads, "i", None) if getattr(heads, "x", None) is policy_feat else None,
        )
    is_v8 = bool(v8_mode or (net is not None and net.feature_version >= 8))
    if is_v8:
        if net is None or policy_feat is None:
            raise ValueError("v8 act() requires net and policy_feat for EGO-conditioned hold_logits")
        d, b, i = human_policy_logits(heads[:3], weights)
        if not macro:
            intent_val = 0
        else:
            idx_t = torch.tensor(V8_INTENT_INDICES, device=i.device, dtype=torch.long)
            i_valid = i.index_select(-1, idx_t)
            c_idx = int(i_valid.argmax(-1).item()) if greedy else int(torch.multinomial(i_valid.softmax(-1), 1).item())
            intent_val = V8_INTENT_INDICES[c_idx]

        if intent_val == 0:
            if greedy:
                ego_d = int(d.argmax(-1).item())
                bits = (b[0] >= 0).tolist()
            else:
                d_probs = d.softmax(-1)[0]
                d_scaled = d / temperature if temperature != 1. else d
                b_scaled = b / btn_temperature if btn_temperature != 1. else b
                ego_d = int(torch.multinomial(d_scaled.softmax(-1), 1).item())
                bp = b_scaled.sigmoid()[0]
                bp = _apply_button_gates(
                    bp, d_probs, ego_d,
                    btn_floor=btn_floor, guard_gate=guard_gate, far_a_floor=far_a_floor,
                    ego_dir=ego_dir, frame=frame, side=side,
                )
                bits = torch.bernoulli(bp).tolist()
            bitmask = sum(int(v) << j for j, v in enumerate(bits))
            # CRITICAL (#12): evaluate conditioned hold_logits on EGO ego_d & FINAL bitmask BEFORE direction_world()!
            hl = net.hold_logits(policy_feat, ego_d, bitmask)
            if greedy:
                hold_val = int(hl.argmax(-1).item())
            else:
                # Hold is a timing distribution, never tempered: sharpening it (T=0.6 BC opponents,
                # scorecard --temperature) piles mass on the modal 4-frame hold and slows reactions.
                # `temperature` only shapes the direction choice; buttons use btn_temperature.
                hold_val = int(torch.multinomial(hl.softmax(-1), 1).item())
        elif 1 <= intent_val <= 4:
            # Exact 2-way Categorical over {B (bit 1 -> 2), C (bit 2 -> 4)}: 0% dry skill motions!
            ego_d = 0
            trig_logits = b[0, 1:3] if (greedy or btn_temperature == 1.) else (b[0, 1:3] / btn_temperature)
            trig = int(trig_logits.argmax().item()) if greedy else int(torch.multinomial(trig_logits.softmax(0), 1).item())
            bitmask = 2 if trig == 0 else 4
            hold_val = 0
            hl = net.hold_logits(policy_feat, ego_d, bitmask) if return_hold_logits else None
        else:
            # Dash motions (66/44): direction, buttons, and hold are masked out
            ego_d = 0
            bitmask = 0
            hold_val = 0
            hl = net.hold_logits(policy_feat, ego_d, bitmask) if return_hold_logits else None

        ego = (ego_d, bitmask, intent_val, hold_val)
        world = (direction_world(ego_d, face), bitmask, intent_val, hold_val)
        if return_hold_logits:
            return ego, world, hl
        return ego, world

    d, b, i, *rest = human_policy_logits(heads, weights)
    if greedy:
        direction, buttons, intent = d.argmax(-1), b >= 0, i.argmax(-1)
        ego_d = direction.item()
        bits = sum(int(v) << j for j, v in enumerate(buttons[0].tolist()))
    else:
        # Match run_agent: temperature controls direction/hold; the corrected
        # human intent prior is not tempered.
        d_probs = d.softmax(-1)[0]
        d_s = d / temperature if temperature != 1. else d
        b_s = b / btn_temperature if btn_temperature != 1. else b
        ego_d = torch.multinomial(d_s.softmax(-1), 1).squeeze(-1).item()
        bp = b_s.sigmoid()[0]
        bp = _apply_button_gates(
            bp, d_probs, ego_d,
            btn_floor=btn_floor, guard_gate=guard_gate, far_a_floor=far_a_floor,
            ego_dir=ego_dir, frame=frame, side=side,
        )
        bits = sum(int(v) << j for j, v in enumerate(torch.bernoulli(bp).tolist()))
        intent = torch.multinomial(i.softmax(-1), 1).squeeze(-1)
    intent_val = intent.item() if macro else 0
    if rest:
        hl = rest[0]
        if intent_val != 0:
            hold_val = 0
        elif greedy:
            hold_val = hl.argmax(-1).item()
        else:
            if temperature != 1.:
                hl = hl / temperature
            hold_val = torch.multinomial(hl.softmax(-1), 1).squeeze(-1).item()
        ego = ego_d, bits, intent_val, hold_val
        world = (direction_world(ego[0], face), *ego[1:])
        if return_hold_logits:
            return ego, world, rest[0]
        return ego, world
    ego = ego_d, bits, intent_val
    world = (direction_world(ego[0], face), *ego[1:])
    if return_hold_logits:
        return ego, world, None
    return ego, world


def log_prob(heads, action, *, v8_mode=False):
    if v8_mode:
        if len(heads) != 4:
            raise ValueError("v8 log_prob requires 4-tuple (d, b, i, hold)")
        d, b, i, h = heads
        di, packed, intent, hold = action.unbind(-1)
        valid, compact, skills = _intent_tables(i.shape[-1])
        idx_t = torch.tensor(valid, device=i.device, dtype=torch.long)
        map_t = torch.tensor(compact, device=i.device, dtype=torch.long)
        i_valid = i.index_select(-1, idx_t)
        compact_i = map_t[intent.clamp(0, len(compact) - 1)]
        lp_intent = i_valid.log_softmax(-1).gather(-1, compact_i[..., None]).squeeze(-1)

        m_dir = (intent == 0).to(d.dtype)
        m_btn_direct = (intent == 0).to(b.dtype)
        m_btn_skill = _skill_mask(intent, skills).to(b.dtype)
        # A hold index past the last bucket marks a decision whose hold the game ignored (v12 hold lock).
        m_hold = ((intent == 0) & (hold < h.shape[-1])).to(h.dtype)
        hold = hold.clamp(max=h.shape[-1] - 1)

        bits = ((packed[..., None] >> torch.arange(6, device=b.device)) & 1).to(b.dtype)
        lp_dir = m_dir * d.log_softmax(-1).gather(-1, di[..., None]).squeeze(-1)
        lp_btn_direct = -m_btn_direct * F.binary_cross_entropy_with_logits(b, bits, reduction="none").sum(-1)
        trig = ((packed & 4) != 0).long()
        lp_btn_skill = m_btn_skill * b[..., 1:3].log_softmax(-1).gather(-1, trig[..., None]).squeeze(-1)
        lp_hold = m_hold * h.log_softmax(-1).gather(-1, hold[..., None]).squeeze(-1)
        return lp_intent + lp_dir + lp_btn_direct + lp_btn_skill + lp_hold

    if len(heads) == 4:
        d, b, i, h = heads
        di, packed, intent, hold = action.unbind(-1)
        bits = ((packed[..., None] >> torch.arange(6, device=b.device)) & 1).to(b.dtype)
        hold_mask = (intent == 0).to(h.dtype)
        return (
            d.log_softmax(-1).gather(-1, di[..., None]).squeeze(-1)
            + i.log_softmax(-1).gather(-1, intent[..., None]).squeeze(-1)
            - F.binary_cross_entropy_with_logits(b, bits, reduction="none").sum(-1)
            + hold_mask * h.log_softmax(-1).gather(-1, hold[..., None]).squeeze(-1)
        )
    d, b, i = heads
    di, packed, intent = action.unbind(-1)
    bits = ((packed[..., None] >> torch.arange(6, device=b.device)) & 1).to(b.dtype)
    return (
        d.log_softmax(-1).gather(-1, di[..., None]).squeeze(-1)
        + i.log_softmax(-1).gather(-1, intent[..., None]).squeeze(-1)
        - F.binary_cross_entropy_with_logits(b, bits, reduction="none").sum(-1)
    )


def _cat_kl_ent(p_logits, q_logits):
    """Exact KL(p || q) and entropy of p for categorical logits, from log-probs: finite even where q's probability
    underflows in fp32 (anchor log-prob < ~-104; torch.distributions.kl_divergence makes that term a constant inf,
    whose gradient on that class has the wrong sign)."""
    lp = F.log_softmax(p_logits, -1)
    lq = F.log_softmax(q_logits, -1)
    p = lp.exp()
    return (p * (lp - lq)).sum(-1), -(p * lp).sum(-1)


def _bern_kl_ent(p_logits, q_logits):
    """Exact KL and entropy of independent Bernoullis (summed over the last dim) from log-sigmoids: finite for an
    anchor logit beyond +-16.6, where fp32 sigmoid saturates to 1 / 0 and torch's KL becomes inf."""
    p = torch.sigmoid(p_logits)
    pm = torch.sigmoid(-p_logits)
    ls_p, ls_mp = F.logsigmoid(p_logits), F.logsigmoid(-p_logits)
    kl = (p * (ls_p - F.logsigmoid(q_logits)) + pm * (ls_mp - F.logsigmoid(-q_logits))).sum(-1)
    ent = -(p * ls_p + pm * ls_mp).sum(-1)
    return kl, ent


UP_DIRS = (6, 7, 8)          # env.DIR entries with y = -1 (numpad 7 / 8 / 9: up-back, up, up-forward)
CARD_BITS = (4, 5)           # button bits: card select, card use (spell)


def _bin_kl_logspace(lp, lnp, lq, lnq):
    """KL(Bern(p) || Bern(q)) from log p, log(1 - p), log q, log(1 - q) (finite where p or q underflow)."""
    return lp.exp() * (lp - lq) + lnp.exp() * (lnp - lnq)


def _cat_rkl(p_logits, q_logits):
    """Reverse KL(q || p) of categorical logits: sum q (log q - log p). Finite for any finite logits (log_softmax),
    gradient d/dz_p = p - q: strongest exactly where p << q (no clamp needed, a floor would zero that gradient)."""
    lp = F.log_softmax(p_logits, -1)
    lq = F.log_softmax(q_logits, -1)
    return (lq.exp() * (lq - lp)).sum(-1)


def _bern_rkl(p_logits, q_logits):
    """Reverse KL(q || p) of independent Bernoullis (summed over the last dim), from log-sigmoids."""
    q, qm = torch.sigmoid(q_logits), torch.sigmoid(-q_logits)
    return (q * (F.logsigmoid(q_logits) - F.logsigmoid(p_logits))
            + qm * (F.logsigmoid(-q_logits) - F.logsigmoid(-p_logits))).sum(-1)


def reverse_kl_terms(heads, prior, intent):
    """KL(anchor || policy) of the intent head (valid intents) and of the buttons, masked like policy_stats' forward
    terms (bits on direct frames, the B/C trigger pair on skill frames). heads / prior: v8+ 4-tuples of the active
    frames. -> (intent [N], buttons [N])."""
    d, b, i, _ = heads
    pd, pb, pi, _ = prior
    valid, _, skills = _intent_tables(i.shape[-1])
    idx = torch.tensor(valid, device=i.device, dtype=torch.long)
    r_int = _cat_rkl(i.index_select(-1, idx).float(), pi.index_select(-1, idx).float())
    m0 = intent == 0
    m_sk = _skill_mask(intent, skills)
    r_btn = _keep(m0, _bern_rkl(b.float(), pb.float())) + _keep(m_sk, _cat_rkl(b[..., 1:3].float(), pb[..., 1:3].float()))
    return r_int, r_btn


def _marginal_logs(logits, cls):
    """log P(class in cls), log P(class not in cls) of a categorical over the last dim."""
    lsm = F.log_softmax(logits, -1)
    m = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    m[list(cls)] = True
    neg = torch.finfo(lsm.dtype).min
    return (torch.logsumexp(lsm.masked_fill(~m, neg), -1), torch.logsumexp(lsm.masked_fill(m, neg), -1))


def rare_action_terms(heads, prior, intent, *, card_bits_scale=1.0, skill_scale=0.0, up_scale=0.0):
    """Extra anchor KL protecting rare actions from collapse (user directive 2026-12-12; KL, not a reward), all in the
    reverse direction KL(anchor || policy): (card_bits_scale - 1) x that of button bits 4 / 5 on direct frames
    (intent 0), skill_scale x the binary one of P(intent in skill intents) and up_scale x the binary one of
    P(direction in UP_DIRS) on direct frames.
    heads / prior: v8+ 4-tuples (dir, btn, intent, hold) of the active frames. -> (extra KL per frame [N], rates dict
    of policy / anchor probabilities for telemetry)."""
    d, b, i, _ = heads
    pd, pb, pi, _ = prior
    valid, _, skills = _intent_tables(i.shape[-1])
    idx = torch.tensor(valid, device=i.device, dtype=torch.long)
    sk = [valid.index(s) for s in skills if s in valid]
    m0 = intent == 0
    extra = torch.zeros(d.shape[0], dtype=torch.float32, device=d.device)
    # reverse direction KL(anchor || policy) (2026-12-12): the forward KL(pi || anchor) is ~ q, i.e. nearly free, as
    # pi -> 0 on a class the anchor uses; the reverse grows like q log(q / pi)
    kl_card = _bern_rkl(b[..., list(CARD_BITS)].float(), pb[..., list(CARD_BITS)].float())
    if card_bits_scale != 1.0:
        extra = extra + (card_bits_scale - 1.0) * _keep(m0, kl_card)
    ls, lns = _marginal_logs(i.index_select(-1, idx).float(), sk)
    qs, qns = _marginal_logs(pi.index_select(-1, idx).float(), sk)
    lu, lnu = _marginal_logs(d.float(), UP_DIRS)
    qu, qnu = _marginal_logs(pd.float(), UP_DIRS)
    if skill_scale:
        extra = extra + skill_scale * _bin_kl_logspace(qs, qns, ls, lns)          # KL(anchor || policy)
    if up_scale:
        extra = extra + up_scale * _keep(m0, _bin_kl_logspace(qu, qnu, lu, lnu))
    with torch.no_grad():
        n0 = m0.float().sum().clamp_min(1.0)
        pb_pi, pb_q = torch.sigmoid(b.float()), torch.sigmoid(pb.float())
        rates = dict(
            bit4_pi=float((pb_pi[..., 4] * m0).sum() / n0), bit4_anchor=float((pb_q[..., 4] * m0).sum() / n0),
            bit5_pi=float((pb_pi[..., 5] * m0).sum() / n0), bit5_anchor=float((pb_q[..., 5] * m0).sum() / n0),
            skill_pi=float(ls.exp().mean()), skill_anchor=float(qs.exp().mean()),
            up_pi=float((lu.exp() * m0).sum() / n0), up_anchor=float((qu.exp() * m0).sum() / n0),
            n=int(d.shape[0]), n_direct=int(m0.sum()))
    return extra, rates


def _keep(m, x):
    """x where m, exactly 0 elsewhere (never 0 * inf = NaN)."""
    return torch.where(m, x, torch.zeros_like(x))


def policy_stats(heads, prior, intent=None, *, v8_mode=False, hold=None):
    """Exact forward KL(policy || corrected human) and entropy in nats per head."""
    if v8_mode:
        if len(heads) != 4 or len(prior) != 4:
            raise ValueError("v8 policy_stats requires 4-tuple heads and prior")
        d, b, i, h = heads
        pd, pb, pi, ph = prior
        valid, _, skills = _intent_tables(i.shape[-1])
        idx_t = torch.tensor(valid, device=i.device, dtype=torch.long)

        kl_d, ent_d = _cat_kl_ent(d, pd)
        kl_b6, ent_b6 = _bern_kl_ent(b, pb)
        kl_bc, ent_bc = _cat_kl_ent(b[..., 1:3], pb[..., 1:3])
        kl_i, ent_i = _cat_kl_ent(i.index_select(-1, idx_t), pi.index_select(-1, idx_t))
        kl_h, ent_h = _cat_kl_ent(h, ph)

        if intent is not None:
            m0 = intent == 0
            m_sk = _skill_mask(intent, skills)
            kl_d, ent_d = _keep(m0, kl_d), _keep(m0, ent_d)
            kl_b = _keep(m0, kl_b6) + _keep(m_sk, kl_bc)
            ent_b = _keep(m0, ent_b6) + _keep(m_sk, ent_bc)
            m_h = m0 if hold is None else m0 & (hold < h.shape[-1])     # v12 hold lock: no hold choice
            kl_h, ent_h = _keep(m_h, kl_h), _keep(m_h, ent_h)
        else:
            kl_b, ent_b = kl_b6, ent_b6
        return torch.stack((kl_d, kl_b, kl_i, kl_h), -1), torch.stack((ent_d, ent_b, ent_i, ent_h), -1)

    fns = (_cat_kl_ent, _bern_kl_ent, _cat_kl_ent, _cat_kl_ent)[:len(heads)]
    kl, entropy = [], []
    for idx, (head, ref, fn) in enumerate(zip(heads, prior, fns)):
        k, h = fn(head, ref)
        if idx == 3 and intent is not None:
            m = intent == 0
            k, h = _keep(m, k), _keep(m, h)
        kl.append(k)
        entropy.append(h)
    return torch.stack(kl, -1), torch.stack(entropy, -1)
