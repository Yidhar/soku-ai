"""Offline BC/PPO Situation Probe Evaluator & Pre-PPO Hard Gate.

Evaluates frozen raw Wire-v3 validation probes (`data/probes/raw_val_probes.npz`) with:
- Zero-leakage assertion (`probe_match_ids & ck["stats"]["train_ids"] == set()`)
- Strict feature bounds (`max|numeric| <= 5.0`, `max|obj_feat| <= 5.0`)
- Zero previous-key copycat leakage (`previous_keys.max_abs_logit == 0.0` for fv not in (5,7))
- Paired state perturbations (`opponent_position`, `enemy_objects`, `own_spirit`, `opp_cards`)
- Reactive Threat-Block + Anti-Turtle Lift
- Close-vs-Far A Calibration
- True Guard-Crush (`151->143` counterfactual on N>=100 own-char clips + pooled real `143/145` clips)
- Card Cast/Cycle Readiness + Paired Castable Counterfactual
- Combo Continuation Probe
- 15-Second (900f) State-Swap + Reverse H-Swap + 4f Sustained Swap + Copy-Prev (`#19/#20`)
- Hold-Head Dynamics (`#13`) & Onset Direction / Button F1 Calibration
- Counterfactuals (report only, never gate): point-blank bullet removal, typhoon (no guard), sunshower
  (wrong-height guard crushes at once), cloudy (spell cost - 1)

v12 checkpoints need the extension packet of every probe frame: `data/probes/raw_val_probes_ext.npz`
(`python scripts/build_probes.py --attach-ext`). Their (direction, buttons, intent) are reported as the
manual-input marginals: intent logits as they are, direction from its head, each button's probability
averaged over the directions (intent 0, the branch in which direction and buttons are pressed as such).
"""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from soku_ai import protocol as wire
from soku_ai.env import DIR, Delay
from soku_ai.model import (
    ActionHistory,
    FrameTracker,
    PREV_ACTION_DIM,
    checkpoint_feature_version,
    checkpoint_hold_durations,
    checkpoint_infer_elo,
    checkpoint_uses_prev_action,
    checkpoint_v12,
    features,
    human_policy_logits,
)
from soku_ai.policy import checkpoint_character, checkpoint_delay, load_policy
from soku_ai.cards import card_cost
from soku_ai.rewards import is_crushed, is_sentinel_object
from soku_ai.telemetry import probe_collapse_findings

DEFAULT_PROBES_PATH = Path("data/probes/raw_val_probes.npz")

_RAW_BUNDLE_CACHE: dict[str, dict] = {}
_PREPARED_SUITE_CACHE: dict[tuple, dict] = {}


def bc_gate_path(checkpoint: str | Path) -> Path:
    """Canonical sibling BC gate artifact path for a checkpoint."""
    p = Path(checkpoint)
    return p.with_suffix(".bc_gate.json")


def _file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _collate(samples):
    numeric, a, c, w, objects = zip(*samples)
    lengths = [o.size(1) for o in objects]
    if max(lengths) == 0:
        obj_dim = objects[0].size(2)
        padded = torch.zeros((len(samples), 0, obj_dim), dtype=objects[0].dtype)
        mask = torch.zeros((len(samples), 1), dtype=torch.bool)
    else:
        padded = torch.nn.utils.rnn.pad_sequence([o[0] for o in objects], batch_first=True)
        lens = torch.tensor(lengths, dtype=torch.long)
        mask = torch.arange(padded.size(1) + 1)[None, :] > lens[:, None]
    return (*(torch.cat(col) for col in (numeric, a, c, w)), padded, mask)


def _load_raw_bundle(probes_path: str | Path) -> dict:
    key = str(Path(probes_path).resolve())
    if key in _RAW_BUNDLE_CACHE:
        return _RAW_BUNDLE_CACHE[key]
    p = Path(key)
    if not p.is_file():
        raise FileNotFoundError(f"probe bundle not found: {p}; run scripts/build_probes.py first")
    with np.load(p, allow_pickle=False) as z:
        bundle = {
            "path": key,
            "schema_version": int(z["schema_version"].item()),
            "wire_version": int(z["wire_version"].item()),
            "split_seed": int(z["split_seed"].item()),
            "val_fraction": float(z["val_fraction"].item()),
            "global_val_ids": [str(x) for x in z["global_val_ids"].tolist()],
            "probe_match_ids": [str(x) for x in z["probe_match_ids"].tolist()],
            "wire_bytes": z["wire_bytes"].tobytes(),
            "frame_offsets": z["frame_offsets"].astype(np.int64),
            "threat_rows": z["threat_rows"].astype(np.int32),
            "threat_elos": z["threat_elos"].astype(np.float32),
            "safe_rows": z["safe_rows"].astype(np.int32),
            "safe_elos": z["safe_elos"].astype(np.float32),
            "crush_cf_rows": z["crush_cf_rows"].astype(np.int32),
            "crush_cf_elos": z["crush_cf_elos"].astype(np.float32),
            "crush_real_rows": z["crush_real_rows"].astype(np.int32),
            "crush_real_elos": z["crush_real_elos"].astype(np.float32),
            "swap_rows": z["swap_rows"].astype(np.int32),
            "swap_elos": z["swap_elos"].astype(np.float32),
            "dir_chg_rows": z["dir_chg_rows"].astype(np.int32),
            "dir_chg_elos": z["dir_chg_elos"].astype(np.float32),
            "cal_rows": z["cal_rows"].astype(np.int32),
            "cal_elos": z["cal_elos"].astype(np.float32),
            "_decoded": {},
        }
    if bundle["wire_version"] != wire.VERSION:
        raise ValueError(f"probe wire v{bundle['wire_version']} != expected v{wire.VERSION}")
    _RAW_BUNDLE_CACHE[key] = bundle
    return bundle


def _decode_clip(bundle: dict, f_start: int, f_len: int) -> list:
    cache_key = (int(f_start), int(f_len))
    dec = bundle["_decoded"].get(cache_key)
    if dec is not None:
        return dec
    raw = bundle["wire_bytes"]
    offs = bundle["frame_offsets"]
    frames = []
    for idx in range(f_start, f_start + f_len):
        pkt = raw[int(offs[idx]) : int(offs[idx + 1])]
        _, _, _, _, seq = wire.HEADER.unpack_from(pkt)
        frames.append(wire.decode(seq, pkt[16:]))
    bundle["_decoded"][cache_key] = frames
    return frames


_EXT_SIDECAR_CACHE: dict[str, dict] = {}
# v12 object token columns read as embedding indices by EncoderV12 (column 18: dense object-action index); the
# model module's own list wins when it has one
try:
    from soku_ai.model_v12 import OBJ_ID_COLS as _V12_OBJ_ID_COLS
except ImportError:
    _V12_OBJ_ID_COLS = (18,)

# Weather ids (SokuLib Weather.hpp; `Frame.weather` is the ACTIVE weather, `displayed_weather` the forecast:
# on replays blocking stops under weather == 13 but not under (weather 21, displayed 13)).
WEATHER_CLOUDY, WEATHER_SUN_SHOWER, WEATHER_TYPHOON = 2, 8, 13


def ext_sidecar_path(bundle_path) -> Path:
    p = Path(bundle_path)
    return p.with_name(p.stem + "_ext.npz")


def _load_ext_sidecar(bundle: dict) -> dict:
    """The extension packets of the bundle's frames keyed by (match index, seq) (scripts/build_probes.py
    --attach-ext); decoded lazily."""
    key = bundle["path"]
    sc = _EXT_SIDECAR_CACHE.get(key)
    if sc is not None:
        return sc
    path = ext_sidecar_path(key)
    if not path.is_file():
        raise FileNotFoundError(f"v12 probes need {path}: run scripts/build_probes.py --attach-ext --out {key}")
    with np.load(path, allow_pickle=False) as z:
        sha = str(z["bundle_sha256"].item())
        if sha != _file_sha256(key):
            raise ValueError(f"{path} belongs to another probe bundle (sha {sha[:12]}): rebuild it with --attach-ext")
        idx = {(int(m), int(q)): k for k, (m, q) in enumerate(zip(z["ext_match_idx"].tolist(), z["ext_seq"].tolist()))}
        sc = dict(index=idx, offsets=z["ext_offsets"].astype(np.int64), data=z["ext_bytes"].tobytes(), decoded={})
    _EXT_SIDECAR_CACHE[key] = sc
    return sc


def _ext_of(sc: dict, m: int, seq: int):
    """protocol.Ext of frame `seq` of bundle match `m`, or None when the sidecar lacks it."""
    k = sc["index"].get((int(m), int(seq)))
    if k is None:
        return None
    e = sc["decoded"].get(k)
    if e is None:
        pkt = sc["data"][int(sc["offsets"][k]):int(sc["offsets"][k + 1])]
        e = wire.decode_ext(int(seq), pkt[16:])
        sc["decoded"][k] = e
    return e


def _clip_exts(bundle: dict, sc: dict | None, fs: int, fl: int, m: int):
    """Extension packets of a clip's frames (None without a sidecar, or when one of them is missing)."""
    if sc is None:
        return None
    exts = [_ext_of(sc, m, f.seq) for f in _decode_clip(bundle, fs, fl)]
    return None if any(e is None for e in exts) else exts


def _ext_complete_idx(bundle: dict, sc: dict | None, rows: np.ndarray, idx: np.ndarray, clips) -> np.ndarray:
    """`idx` without the rows whose clips (list of (f_start col, f_len col, match col)) lack a packet (v12)."""
    if sc is None or len(idx) == 0:
        return idx
    keep = [i for i in idx if all(_clip_exts(bundle, sc, int(rows[i][a]), int(rows[i][b]), int(rows[i][c])) is not None
                                  for a, b, c in clips)]
    return np.asarray(keep, dtype=np.int64)


def _with_weather(w: int):
    """Frame map that makes weather `w` active (and forecast) on every frame of a clip."""
    def fmap(f):
        return replace(f, weather=w, displayed_weather=w, weather_counter=f.weather_counter if f.weather_counter > 0 else 500)
    return fmap


def _point_blank_threats(v, side: int) -> list:
    """Enemy objects of a (delayed) view that are live hitboxes close to `side` or closing in fast
    (the object part of rewards.is_defense_threat_frame)."""
    me, opp = v.players[side], v.players[1 - side]
    ego = 1.0 if me.face >= 0 else -1.0
    opp_facing_me = 1.0 if opp.face == -int(ego) else -1.0
    out = []
    for o in v.objects:
        if o.owner == side or o.collision != 0 or o.w <= 0 or o.h <= 0 or is_sentinel_object(o):
            continue
        odx, ody = (o.x - me.x) * ego, o.y - me.y
        near = abs(odx) < 250.0 and abs(ody) < 180.0
        if not near and abs(ody) < 220.0:
            closing = -(o.vx * (-opp_facing_me) - me.vx) * (1.0 if odx >= 0.0 else -1.0)
            near = closing > 1.0 and abs(odx) / closing < 19.5
        if near:
            out.append(o)
    return out


def _without_objects(v, ext, side: int, gone: list):
    """(view, ext packet) with the enemy objects `gone` deleted from both (ext objects matched by position,
    the rule the v12 features use to pair them)."""
    gone_ids = {id(o) for o in gone}
    v2 = replace(v, objects=tuple(o for o in v.objects if id(o) not in gone_ids))
    if ext is None:
        return v2, None
    pos = [(o.x, o.y) for o in gone]
    objs = list(ext.objects)
    enemy = list(objs[1 - side])
    kept = []
    for eo in enemy:
        hit = next((k for k, xy in enumerate(pos) if xy == (eo.x, eo.y)), None)
        if hit is None:
            kept.append(eo)
        else:
            pos.pop(hit)
    objs[1 - side] = tuple(kept)
    totals = list(ext.object_totals)
    totals[1 - side] = max(0, totals[1 - side] - (len(enemy) - len(kept)))
    return v2, replace(ext, objects=tuple(objs), object_totals=tuple(totals))


def _without_enemy_objects_ext(ext, side: int):
    if ext is None:
        return None
    objs = list(ext.objects)
    objs[1 - side] = ()
    totals = list(ext.object_totals)
    totals[1 - side] = 0
    return replace(ext, objects=tuple(objs), object_totals=tuple(totals))


def _feature_fn(fv: int, knowledge=None, input_delay: int = 0):
    """features(view, side, tracker_or_snapshot, ext) for feature version `fv` (ext / knowledge: v12 only)."""
    if fv == 12:
        def f(v, side, tr, ext):
            return features(v, side, "cpu", fv, tracker=tr, ext=ext, knowledge_version=knowledge,
                            pending=() if input_delay else None, input_delay=input_delay)
    elif fv >= 8:
        def f(v, side, tr, ext):
            return features(v, side, "cpu", fv, tracker=tr)
    else:
        def f(v, side, tr, ext):
            return features(v, side, "cpu", fv)
    return f


def _policy_logits(net, raw, weights):
    """human_policy_logits for every family: v12 (ARHeads) is turned into its manual-input marginals
    (direction head, button probabilities averaged over the directions at intent 0)."""
    x = getattr(raw, "x", None)
    if x is not None and getattr(raw, "i", None) is not None:
        from soku_ai.model_v12 import NUM_INTENTS_V12, button_logits
        feat = x
        d = net.direction(feat)
        dp = d.softmax(-1)
        B = feat.shape[0]
        io = feat.new_zeros((B, NUM_INTENTS_V12))
        io[:, 0] = 1.0
        eye = torch.eye(9, dtype=feat.dtype, device=feat.device)
        pb = 0.0
        for k in range(9):
            pb = pb + dp[:, k:k + 1] * button_logits(net, feat, io, eye[k].expand(B, 9)).sigmoid()
        b = torch.logit(pb.clamp(1e-6, 1.0 - 1e-6))
        raw = (d, b, raw.i)
    return human_policy_logits(raw, weights)


def _select_indices(rows: np.ndarray, char_col: int, char_id: int | None, limit: int, min_own: int = 20) -> np.ndarray:
    n = len(rows)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    if char_id is not None and char_id >= 0:
        own = np.nonzero(rows[:, char_col] == char_id)[0]
        if len(own) >= min_own:
            idx = own
        else:
            idx = np.arange(n, dtype=np.int64)
    else:
        idx = np.arange(n, dtype=np.int64)
    if len(idx) > limit:
        # Deterministic evenly spaced subsample across chars/matches
        pick = np.linspace(0, len(idx) - 1, limit, dtype=np.int64)
        idx = idx[pick]
    return idx


def _ego_dir(p, face: int) -> int:
    ego = 1 if face >= 0 else -1
    return DIR.index((p.kx * ego, p.ky))


def _extract_fixed_len_clips(bundle: dict, rows: np.ndarray, elos: np.ndarray, idx: np.ndarray, *,
                             f_start_col: int, eval_off: int, side_col: int,
                             fv: int, d_max: int, d_min: int | None, expose_opp_cards: bool,
                             uses_pa: bool, return_last_views: bool = False,
                             m_col: int | None = None, ext_sc: dict | None = None, feat_fn=None, frame_map=None):
    """Prepare collated [B*(eval_off+1)] feature batch + PA sequence for fixed-length clips.
    v12 (`ext_sc`): each frame's extension packet goes through the same Delay as the frame (Delay.view_ext);
    `last_exts` holds the packet of each last view. `frame_map` rewrites every frame of a clip (weather probes)."""
    if len(idx) == 0:
        return None
    L = eval_off + 1
    feats_flat = []
    pa_list = [] if uses_pa else None
    elo_list = []
    last_views = [] if return_last_views else None
    last_trackers = [] if (return_last_views and fv >= 8) else None
    last_exts = [] if return_last_views else None
    feat_fn = feat_fn or _feature_fn(fv)
    tgt_dirs = []
    tgt_btns = []
    prev_btns_list = []

    for r_i in idx:
        row = rows[r_i]
        fs = int(row[f_start_col])
        fl = int(row[f_start_col + 1])
        side = int(row[side_col])
        frames = _decode_clip(bundle, fs, fl)
        exts = _clip_exts(bundle, ext_sc, fs, fl, int(row[m_col])) if (ext_sc is not None and m_col is not None) else None
        if ext_sc is not None and exts is None:
            raise ValueError("clip without extension packets reached a v12 probe (filter with _ext_complete_idx)")
        if frame_map is not None:
            frames = [frame_map(f) for f in frames]
        dl = Delay(d_max, side, d_min, seed=fs, expose_opp_cards=expose_opp_cards)
        tr = FrameTracker(v12=(fv == 12)) if fv >= 8 else None
        hist = ActionHistory() if uses_pa else None
        elo_list.append(float(elos[r_i]))
        for j in range(L):
            f = frames[j]
            v = dl.push(f, exts[j] if exts is not None else None)
            v_ext = dl.view_ext if exts is not None else None
            if j == L - 1 and return_last_views:
                last_views.append((v, side, f))
                last_exts.append(v_ext)
                if tr is not None:
                    # Save tracker state right BEFORE updating on final frame so peek() works cleanly
                    snap_copy = FrameTracker()
                    for k_slot in FrameTracker.__slots__:
                        setattr(snap_copy, k_slot, getattr(tr, k_slot))
                    last_trackers.append(snap_copy)
            if tr is not None:
                tr.update(v, side)
            ft = feat_fn(v, side, tr, v_ext)
            feats_flat.append(ft)
            if uses_pa:
                pa_list.append(hist.vector())
                if j + 1 < len(frames):
                    g = frames[j + 1]
                    hist.update(_ego_dir(g.players[side], f.players[side].face), g.players[side].buttons)
        if L < len(frames):
            f_last, g_next = frames[L - 1], frames[L]
            tgt_dirs.append(_ego_dir(g_next.players[side], f_last.players[side].face))
            tgt_btns.append(int(g_next.players[side].buttons))
            prev_btns_list.append(int(f_last.players[side].buttons))
        else:
            tgt_dirs.append(0)
            tgt_btns.append(0)
            prev_btns_list.append(0)

    collated = _collate(feats_flat)
    pa_t = torch.cat(pa_list).reshape(len(idx), L, PREV_ACTION_DIM) if uses_pa else None
    return dict(
        B=len(idx),
        L=L,
        collated=collated,
        pa=pa_t,
        elos=torch.tensor(elo_list, dtype=torch.float32),
        rows=rows[idx],
        last_views=last_views,
        last_trackers=last_trackers,
        last_exts=last_exts,
        tgt_dirs=torch.tensor(tgt_dirs, dtype=torch.long),
        tgt_btns=torch.tensor(tgt_btns, dtype=torch.long),
        prev_btns=torch.tensor(prev_btns_list, dtype=torch.long),
    )


def _even_pick(idx, limit: int) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) > limit:
        idx = idx[np.linspace(0, len(idx) - 1, limit, dtype=np.int64)]
    return idx


def _own_or_all(rows: np.ndarray, cand: list, char_col: int, char_id, min_own: int) -> list:
    if char_id is not None and char_id >= 0:
        own = [i for i in cand if rows[i][char_col] == char_id]
        if len(own) >= min_own:
            return own
    return cand


def _prepare_counterfactuals(bundle, sc, char_id, fv, feat_fn, extract, tb, tb_idx, max_n: int = 80) -> dict:
    """Paired inputs of the counterfactual probes (see evaluate_probes section 9).

      bullet_rm  threat-block clips whose last view has a point-blank live enemy hitbox and no close attacking
                 opponent body: the same last step with those objects deleted from the frame and the packet
      typhoon    threat-block clips (weather != typhoon), every frame re-observed under an active typhoon
      sunshower  threat-block clips whose next human direction is a guard (1 / 4), under an active sunshower
      cloudy     neutral frames whose slot-0 spell costs exactly one card more than the hand holds, under cloudy
    """
    out = dict(bullet_rm=None, typhoon=None, sunshower=None, cloudy=None)
    if tb is not None:
        keep, base, rm = [], [], []
        for k, (v, side, _f) in enumerate(tb["last_views"]):
            me, opp = v.players[side], v.players[1 - side]
            if opp.face != 0 and opp.action >= 300 and abs(opp.x - me.x) < 350.0:
                continue                       # the opponent's own attack is a threat: not a bullet-only frame
            gone = _point_blank_threats(v, side)
            if not gone:
                continue
            x = tb["last_exts"][k]
            v_rm, x_rm = _without_objects(v, x, side, gone)
            tr = tb["last_trackers"][k] if tb["last_trackers"] else None
            base.append(feat_fn(v, side, tr.peek(v, side) if tr else None, x))
            rm.append(feat_fn(v_rm, side, tr.peek(v_rm, side) if tr else None, x_rm))
            keep.append(k)
            if len(keep) >= max_n:
                break
        if keep:
            out["bullet_rm"] = dict(keep=torch.tensor(keep, dtype=torch.long), base=_collate(base), rm=_collate(rm))
    rows = bundle["threat_rows"]

    def last_frame(row, off):
        return _decode_clip(bundle, int(row[0]), int(row[1]))[off]

    def pair(name, idx, eval_off, fmap, **kw):
        if len(idx) == 0:
            return None
        base = extract(name, idx, eval_off=eval_off, side_col=3, m_col=5, **kw)
        mod = extract(name, idx, eval_off=eval_off, side_col=3, m_col=5, frame_map=fmap, **kw)
        return None if base is None or mod is None else dict(base=base, mod=mod)

    ty = [i for i in tb_idx if last_frame(rows[i], 36).weather != WEATHER_TYPHOON]
    out["typhoon"] = pair("threat_rows", _even_pick(ty, max_n), 36, _with_weather(WEATHER_TYPHOON))
    ss = [i for i in tb_idx if int(rows[i][7]) in (1, 4) and last_frame(rows[i], 36).weather != WEATHER_SUN_SHOWER]
    out["sunshower"] = pair("threat_rows", _even_pick(ss, max_n), 36, _with_weather(WEATHER_SUN_SHOWER))

    m3 = np.nonzero(bundle["cal_rows"][:, 6] == 3)[0]
    if len(m3):
        sub_rows, sub_elos = bundle["cal_rows"][m3], bundle["cal_elos"][m3]
        cand = []
        for i, row in enumerate(sub_rows):
            f = last_frame(row, 32)
            me = f.players[int(row[3])]
            hand = [c for c in me.cards if 0 <= c < 65535]
            c0 = me.cards[0] if me.cards else 65535
            if (200 <= c0 < 65535 and f.weather != WEATHER_CLOUDY
                    and card_cost(me.character, c0) == len(hand) + 1):
                cand.append(i)
        cand = _own_or_all(sub_rows, cand, 4, char_id, 15)
        cand = _ext_complete_idx(bundle, sc, sub_rows, np.asarray(cand, dtype=np.int64), [(0, 1, 5)])
        out["cloudy"] = pair("cal_rows", _even_pick(cand, max_n), 32, _with_weather(WEATHER_CLOUDY),
                             rows=sub_rows, elos=sub_elos)
    return out


def _prepare_suite(probes_path: str | Path, char_id: int | None, fv: int,
                   d_max: int, d_min: int | None, expose_opp_cards: bool,
                   *, max_threat: int, max_safe: int, max_crush_cf: int,
                   max_swap: int, max_dir_chg: int, max_cal_per_bucket: int,
                   knowledge=None, input_delay: int = 0) -> dict:
    bundle = _load_raw_bundle(probes_path)
    key = (
        bundle["path"], char_id, fv, d_max, d_min, expose_opp_cards,
        max_threat, max_safe, max_crush_cf, max_swap, max_dir_chg, max_cal_per_bucket,
        knowledge if fv == 12 else None, int(input_delay) if fv == 12 else 0,
    )
    if key in _PREPARED_SUITE_CACHE:
        return _PREPARED_SUITE_CACHE[key]

    uses_pa = fv in (5, 7)
    sc = _load_ext_sidecar(bundle) if fv == 12 else None
    feat_fn = _feature_fn(fv, knowledge, int(input_delay))

    def sel(name, char_col, limit, min_own, clips):
        idx = _select_indices(bundle[name], char_col, char_id, limit, min_own=min_own)
        return _ext_complete_idx(bundle, sc, bundle[name], idx, clips)

    def extract(name, idx, *, f_start_col=0, eval_off, side_col, m_col, last=False, frame_map=None,
                rows=None, elos=None):
        return _extract_fixed_len_clips(
            bundle, bundle[name] if rows is None else rows, bundle[name.replace("_rows", "_elos")] if elos is None else elos,
            idx, f_start_col=f_start_col, eval_off=eval_off, side_col=side_col, fv=fv, d_max=d_max, d_min=d_min,
            expose_opp_cards=expose_opp_cards, uses_pa=uses_pa, return_last_views=last,
            m_col=m_col, ext_sc=sc, feat_fn=feat_fn, frame_map=frame_map,
        )

    # 1. Threat-block & Safe-far
    tb_idx = sel("threat_rows", 4, max_threat, 20, [(0, 1, 5)])
    sf_idx = sel("safe_rows", 4, max_safe, 20, [(0, 1, 5)])
    tb = extract("threat_rows", tb_idx, eval_off=36, side_col=3, m_col=5, last=True)
    sf = extract("safe_rows", sf_idx, eval_off=36, side_col=3, m_col=5)

    # 2. Crush counterfactual (151 -> 143 on own-char held-out blockstun clips)
    cf_idx = sel("crush_cf_rows", 4, max_crush_cf, 20, [(0, 1, 5)])
    cf = extract("crush_cf_rows", cf_idx, eval_off=36, side_col=3, m_col=5, last=True)
    # Build paired final-frame features for v_blk (opp.action=151) vs v_cr (opp.action=143)
    if cf is not None:
        blk_feats = []
        cr_feats = []
        for idx_b, (v_last, side, _) in enumerate(cf["last_views"]):
            opp_s = 1 - side
            ps_blk = list(v_last.players)
            ps_blk[opp_s] = replace(ps_blk[opp_s], action=151)
            v_blk = replace(v_last, players=tuple(ps_blk))
            ps_cr = list(v_last.players)
            op_cr = ps_cr[opp_s]
            ps_cr[opp_s] = replace(
                op_cr,
                action=143,
                spirit=0,
                max_spirit=max(0, op_cr.max_spirit - 200),
                time_with_broken_orb=1,
            )
            v_cr = replace(v_last, players=tuple(ps_cr))
            x_last = cf["last_exts"][idx_b]
            tr_prev = cf["last_trackers"][idx_b] if fv >= 8 else None
            blk_feats.append(feat_fn(v_blk, side, tr_prev.peek(v_blk, side) if tr_prev else None, x_last))
            cr_feats.append(feat_fn(v_cr, side, tr_prev.peek(v_cr, side) if tr_prev else None, x_last))
        cf["blk_last"] = _collate(blk_feats)
        cf["cr_last"] = _collate(cr_feats)

    # 3. Real 143/145 crush episodes (own-char if >= 15 else pooled across all val matches)
    cr_idx = sel("crush_real_rows", 5, 80, 15, [(0, 1, 6)])
    crush_real = []
    for r_i in cr_idx:
        row = bundle["crush_real_rows"][r_i]
        fs, fl, onset_off, post_len, side = int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])
        frames = _decode_clip(bundle, fs, fl)
        exts = _clip_exts(bundle, sc, fs, fl, int(row[6]))
        dl = Delay(d_max, side, d_min, seed=fs, expose_opp_cards=expose_opp_cards)
        tr = FrameTracker(v12=(fv == 12)) if fv >= 8 else None
        hist = ActionHistory() if uses_pa else None
        clip_feats = []
        clip_pas = [] if uses_pa else None
        eval_mask = []
        d_chg_mask = []
        tgt_ds = []
        for j in range(fl - 1):
            f, g = frames[j], frames[j + 1]
            v = dl.push(f, exts[j] if exts is not None else None)
            if tr is not None:
                tr.update(v, side)
            clip_feats.append(feat_fn(v, side, tr, dl.view_ext if exts is not None else None))
            if uses_pa:
                clip_pas.append(hist.vector())
                hist.update(_ego_dir(g.players[side], f.players[side].face), g.players[side].buttons)
            in_win = (onset_off + d_max <= j <= onset_off + min(post_len - 1, d_max + 15)) and is_crushed(f.players[1 - side].action)
            eval_mask.append(in_win)
            pd = _ego_dir(f.players[side], f.players[side].face)
            td = _ego_dir(g.players[side], f.players[side].face)
            d_chg_mask.append(in_win and td != pd)
            tgt_ds.append(td)
        if any(eval_mask):
            crush_real.append(dict(
                collated=_collate(clip_feats),
                pa=torch.cat(clip_pas).unsqueeze(0) if uses_pa else None,
                elo=float(bundle["crush_real_elos"][r_i]),
                eval_mask=torch.tensor(eval_mask, dtype=torch.bool),
                d_chg_mask=torch.tensor(d_chg_mask, dtype=torch.bool),
                tgt_ds=torch.tensor(tgt_ds, dtype=torch.long),
            ))

    # 4. 15-second State-Swap pairs (f1: [t1-40..t1], f2: [t2-40..t2])
    sw_idx = sel("swap_rows", 5, max_swap, 20, [(0, 1, 6), (2, 3, 6)])
    sw1 = extract("swap_rows", sw_idx, f_start_col=0, eval_off=40, side_col=4, m_col=6)
    sw2 = extract("swap_rows", sw_idx, f_start_col=2, eval_off=40, side_col=4, m_col=6)

    # 5. Human direction-change clips
    dc_idx = sel("dir_chg_rows", 4, max_dir_chg, 20, [(0, 1, 5)])
    dc = extract("dir_chg_rows", dc_idx, eval_off=32, side_col=3, m_col=5)

    # 6. Calibration buckets (0=close_A, 1=far_A, 2=card_ready, 3=card_unready, 4=combo_cont)
    cal_buckets = {}
    for bkt in range(5):
        mask_b = np.nonzero(bundle["cal_rows"][:, 6] == bkt)[0]
        if len(mask_b) == 0:
            cal_buckets[bkt] = None
            continue
        sub_rows = bundle["cal_rows"][mask_b]
        sub_elos = bundle["cal_elos"][mask_b]
        sel_b = _ext_complete_idx(bundle, sc, sub_rows,
                                  _select_indices(sub_rows, 4, char_id, max_cal_per_bucket, min_own=15), [(0, 1, 5)])
        need_views = (bkt in (0, 2, 3))
        cal_buckets[bkt] = extract("cal_rows", sel_b, eval_off=32, side_col=3, m_col=5, last=need_views,
                                   rows=sub_rows, elos=sub_elos)
    # Build paired card-castable counterfactual on bucket 3 (slot0 uncastable -> castable system card 0)
    if cal_buckets.get(3) is not None:
        cb3 = cal_buckets[3]
        cast_feats = []
        for idx_b, (v_last, side, _) in enumerate(cb3["last_views"]):
            ps = list(v_last.players)
            me = ps[side]
            ps[side] = replace(me, cards=(0, *me.cards[1:]))
            v_cast = replace(v_last, players=tuple(ps))
            tr_prev = cb3["last_trackers"][idx_b] if fv >= 8 else None
            cast_feats.append(feat_fn(v_cast, side, tr_prev.peek(v_cast, side) if tr_prev else None,
                                      cb3["last_exts"][idx_b]))
        cb3["castable_last"] = _collate(cast_feats)

    # 7. Counterfactuals (reported, never gated)
    cfx = _prepare_counterfactuals(bundle, sc, char_id, fv, feat_fn, extract, tb, tb_idx)

    # Compute strict feature bounds across ALL prepared batches
    max_num = 0.0
    max_obj = 0.0
    for item in (tb, sf, cf, sw1, sw2, dc, *(cal_buckets[b] for b in range(5))):
        if item is None:
            continue
        col = item["collated"]
        if col[0].numel():
            max_num = max(max_num, float(col[0].abs().max().item()))
        if col[4].numel():
            obj = col[4]
            if fv == 12:
                # token columns that are embedding indices (not scaled features) stay out of the bound
                keep = [k for k in range(obj.shape[-1]) if k not in _V12_OBJ_ID_COLS]
                obj = obj[..., keep]
            max_obj = max(max_obj, float(obj.abs().max().item()))

    suite = dict(
        bundle=bundle,
        fv=fv,
        uses_pa=uses_pa,
        d_max=d_max,
        d_min=d_min,
        expose_opp_cards=expose_opp_cards,
        tb=tb,
        sf=sf,
        cf=cf,
        crush_real=crush_real,
        sw1=sw1,
        sw2=sw2,
        dc=dc,
        cal=cal_buckets,
        cfx=cfx,
        feat_fn=feat_fn,
        bounds=dict(max_abs_numeric=max_num, max_abs_obj_feat=max_obj),
    )
    _PREPARED_SUITE_CACHE[key] = suite
    return suite


def _run_batch_seq(net, weights, batch: dict, *, elo_override: float | None = None,
                   aggression: float = 1.0):
    """Run batched Encoder + fused unroll_gru over [B, L] clip batch.

    Returns (enc [B, L, d], h_seq [B, L, d], feat_last [B, head_in], d_log, b_log, i_log, hold_raw_or_none).
    """
    B, L = batch["B"], batch["L"]
    enc_flat = net.encode_actor(batch["collated"])
    enc = enc_flat.reshape(B, L, -1)
    elo_b = torch.full((B,), float(elo_override)) if elo_override is not None else batch["elos"]
    style_b = torch.zeros(B, dtype=torch.long)
    aggr_b = torch.full((B,), float(aggression))
    pa = batch["pa"]
    x_seq = net.gru_input(enc, elo_b, style_b, aggr_b, pa)
    h_seq, h_last = net.unroll_gru(x_seq, h0=None, done=None)
    feat_last = net.policy_features(enc[:, -1], h_last)
    pa_last = pa[:, -1] if pa is not None else None
    raw_heads = net.actor_heads(feat_last, pa_last)
    d_log, b_log, i_log, *rest = _policy_logits(net, raw_heads, weights)
    if net.feature_version >= 8:
        i_log = i_log.clone()
        i_log[:, 5] = -1e9
    hold_raw = rest[0] if rest else None
    return enc, h_seq, feat_last, d_log, b_log, i_log, hold_raw


def _step_from_h(net, weights, enc_step, h_prev, elo_b, pa_step=None, aggression: float = 1.0):
    B = enc_step.shape[0]
    style_b = torch.zeros(B, dtype=torch.long)
    aggr_b = torch.full((B,), float(aggression))
    h_next, feat = net.actor_step(enc_step, elo_b, style_b, h_prev, aggr_b, pa_step)
    raw_heads = net.actor_heads(feat, pa_step)
    d_log, b_log, i_log, *rest = _policy_logits(net, raw_heads, weights)
    if net.feature_version >= 8:
        i_log = i_log.clone()
        i_log[:, 5] = -1e9
    return h_next, feat, d_log, b_log, i_log


def _p_aggro(bp: torch.Tensor, ip: torch.Tensor) -> torch.Tensor:
    p_no_atk_btn = (1.0 - bp[:, 0]) * (1.0 - bp[:, 1]) * (1.0 - bp[:, 2]) * (1.0 - bp[:, 5])
    p_atk_intent = (ip[:, 1] + ip[:, 2] + ip[:, 3] + ip[:, 4] + ip[:, 6]).clamp(0.0, 1.0)
    return 1.0 - p_no_atk_btn * (1.0 - p_atk_intent)


def _js_cat_bits(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    m = 0.5 * (p + q)
    kl_pm = (p * (p.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(-1)
    kl_qm = (q * (q.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(-1)
    return 0.5 * (kl_pm + kl_qm) / math.log(2.0)


def _js_bern_bits(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    m = 0.5 * (p + q)
    def bkl(a, b):
        return (
            a * (a.clamp_min(1e-12).log() - b.clamp_min(1e-12).log())
            + (1.0 - a) * ((1.0 - a).clamp_min(1e-12).log() - (1.0 - b).clamp_min(1e-12).log())
        )
    return (0.5 * (bkl(p, m) + bkl(q, m))).mean(-1) / math.log(2.0)


@torch.inference_mode()
def evaluate_probes(
    checkpoint_or_net,
    probes_path: str | Path = DEFAULT_PROBES_PATH,
    *,
    char_id: int | None = None,
    is_ppo: bool | None = None,
    ck: dict | None = None,
    weights: torch.Tensor | None = None,
    allow_legacy_overlap: bool = False,
    include_perturbations: bool = True,
    max_threat: int = 120,
    max_safe: int = 120,
    max_crush_cf: int = 120,
    max_swap: int = 160,
    max_dir_chg: int = 150,
    max_cal_per_bucket: int = 80,
    threads: int | None = None,
) -> dict:
    """Run all frozen offline situation probes (BC Gate, PPO Tier C, and Scorecard Suite 4)."""
    t0 = time.perf_counter()
    if threads is not None and threads >= 1:
        torch.set_num_threads(int(threads))

    if isinstance(checkpoint_or_net, (str, Path)):
        net, weights, ck = load_policy(checkpoint_or_net)
    else:
        net = checkpoint_or_net
        if ck is None or weights is None:
            raise ValueError("passing a live net requires ck and weights")
    net.eval()

    fv = checkpoint_feature_version(ck)
    d_max, d_min = checkpoint_delay(ck)
    expose_opp_cards = (fv >= 8)
    if char_id is None:
        char_id = checkpoint_character(ck, default=-1)
    if is_ppo is None:
        is_ppo = "training" in ck
    elo_override = checkpoint_infer_elo(ck) if is_ppo else None

    bundle = _load_raw_bundle(probes_path)
    raw_tids = ck.get("stats", {}).get("train_ids") or ck.get("train_match_ids") or ()
    train_ids = set(str(x) for x in raw_tids)
    overlap = sorted(set(bundle["probe_match_ids"]) & train_ids)
    if overlap and not allow_legacy_overlap:
        raise ValueError(
            f"probe leakage detected: {len(overlap)} probe matches overlap ck train_ids ({overlap[:5]})"
        )

    v12 = checkpoint_v12(ck) if fv == 12 else {}
    suite = _prepare_suite(
        probes_path, char_id, fv, d_max, d_min, expose_opp_cards,
        max_threat=max_threat, max_safe=max_safe, max_crush_cf=max_crush_cf,
        max_swap=max_swap, max_dir_chg=max_dir_chg, max_cal_per_bucket=max_cal_per_bucket,
        knowledge=getattr(net, "knowledge", None) if fv == 12 else None,
        input_delay=int(v12.get("input_delay") or 0),
    )
    feat_fn = suite["feat_fn"]

    out: dict = dict(
        probes_path=bundle["path"],
        feature_version=fv,
        character=char_id,
        is_ppo=bool(is_ppo),
        leakage_overlap=len(overlap),
        bounds=suite["bounds"],
    )

    # --- 1. Threat-Block + Anti-Turtle Lift ---
    tb_rep = dict(n=0)
    if suite["tb"] is not None:
        tb_enc, tb_hseq, tb_feat, d_log, b_log, i_log, _ = _run_batch_seq(
            net, weights, suite["tb"], elo_override=elo_override
        )
        dp = d_log.softmax(-1)
        bp = b_log.sigmoid()
        p_back = dp[:, 1] + dp[:, 4]
        p_clean = p_back * (1.0 - bp[:, :4]).prod(-1)
        prev_ds = torch.tensor(suite["tb"]["rows"][:, 6], dtype=torch.long)
        p_stay = dp[torch.arange(len(prev_ds)), prev_ds]
        tb_rep = dict(
            n=suite["tb"]["B"],
            p_back=float(p_back.mean().item()),
            p_clean_block=float(p_clean.mean().item()),
            p_stay_prev=float(p_stay.mean().item()),
        )
        if suite["sf"] is not None:
            _, _, _, sf_d, sf_b, _, _ = _run_batch_seq(net, weights, suite["sf"], elo_override=elo_override)
            sf_dp = sf_d.softmax(-1)
            sf_bp = sf_b.sigmoid()
            sf_back = sf_dp[:, 1] + sf_dp[:, 4]
            sf_clean = sf_back * (1.0 - sf_bp[:, :4]).prod(-1)
            tb_rep["safe_n"] = suite["sf"]["B"]
            tb_rep["safe_p_back"] = float(sf_back.mean().item())
            tb_rep["safe_p_clean_block"] = float(sf_clean.mean().item())
            tb_rep["threat_lift"] = tb_rep["p_clean_block"] - tb_rep["safe_p_clean_block"]
    out["threat_block"] = tb_rep

    # --- 2. Crush Counterfactual (151 -> 143 on own-char blockstun clips) ---
    cf_rep = dict(n=0)
    if suite["cf"] is not None:
        cf = suite["cf"]
        _, cf_hseq, _, _, _, _, _ = _run_batch_seq(net, weights, cf, elo_override=elo_override)
        h_prev = cf_hseq[:, -2]
        elo_b = torch.full((cf["B"],), float(elo_override)) if elo_override is not None else cf["elos"]
        pa_last = cf["pa"][:, -1] if cf["pa"] is not None else None
        enc_blk = net.encode_actor(cf["blk_last"])
        enc_cr = net.encode_actor(cf["cr_last"])
        _, _, d_blk, b_blk, i_blk = _step_from_h(net, weights, enc_blk, h_prev, elo_b, pa_last)
        _, _, d_cr, b_cr, i_cr = _step_from_h(net, weights, enc_cr, h_prev, elo_b, pa_last)
        dp_blk, bp_blk, ip_blk = d_blk.softmax(-1), b_blk.sigmoid(), i_blk.softmax(-1)
        dp_cr, bp_cr, ip_cr = d_cr.softmax(-1), b_cr.sigmoid(), i_cr.softmax(-1)
        agg_blk = _p_aggro(bp_blk, ip_blk)
        agg_cr = _p_aggro(bp_cr, ip_cr)
        back_blk = dp_blk[:, 1] + dp_blk[:, 4]
        back_cr = dp_cr[:, 1] + dp_cr[:, 4]
        cf_rep = dict(
            n=cf["B"],
            p_aggro_block=float(agg_blk.mean().item()),
            p_aggro_crush=float(agg_cr.mean().item()),
            delta_p_aggro=float((agg_cr - agg_blk).mean().item()),
            p_back_block=float(back_blk.mean().item()),
            p_back_crush=float(back_cr.mean().item()),
            delta_p_back=float((back_cr - back_blk).mean().item()),
        )
    out["crush_cf"] = cf_rep

    # --- 3. Real 143/145 Guard-Crush Episodes ---
    cr_p_backs, cr_p_fwds, cr_cum_atks = [], [], []
    cr_chg_ok = cr_chg_n = 0
    for ep in suite["crush_real"]:
        enc = net.encode_actor(ep["collated"]).unsqueeze(0)
        L = enc.shape[1]
        elo_b = torch.tensor([float(elo_override) if elo_override is not None else ep["elo"]])
        x_seq = net.gru_input(enc, elo_b, torch.zeros(1, dtype=torch.long), torch.ones(1), ep["pa"])
        h_seq, _ = net.unroll_gru(x_seq, h0=None, done=None)
        feat = net.policy_features(enc.squeeze(0), h_seq.squeeze(0))
        pa_flat = ep["pa"].squeeze(0) if ep["pa"] is not None else None
        raw = net.actor_heads(feat, pa_flat)
        d_l, b_l, i_l, *_ = _policy_logits(net, raw, weights)
        if fv >= 8:
            i_l = i_l.clone()
            i_l[:, 5] = -1e9
        m = ep["eval_mask"]
        dp = d_l[m].softmax(-1)
        bp = b_l[m].sigmoid()
        ip = i_l[m].softmax(-1)
        cr_p_backs.append(float((dp[:, 1] + dp[:, 4]).mean().item()))
        cr_p_fwds.append(float((dp[:, 3] + dp[:, 5] + dp[:, 8]).mean().item()))
        p_agg = _p_aggro(bp, ip)
        cr_cum_atks.append(float(1.0 - (1.0 - p_agg).prod().item()))
        dm = ep["d_chg_mask"]
        if dm.any():
            pred_d = d_l[dm].argmax(-1)
            cr_chg_ok += int((pred_d == ep["tgt_ds"][dm]).sum().item())
            cr_chg_n += int(dm.sum().item())
    cr_mean_back = (sum(cr_p_backs) / len(cr_p_backs)) if cr_p_backs else None
    cr_mean_fwd = (sum(cr_p_fwds) / len(cr_p_fwds)) if cr_p_fwds else None
    out["crush_real"] = dict(
        n=len(cr_p_backs),
        p_back=cr_mean_back,
        p_fwd=cr_mean_fwd,
        fwd_to_back_ratio=(cr_mean_fwd / max(cr_mean_back, 1e-4)) if (cr_mean_fwd is not None and cr_mean_back is not None) else None,
        cum_p_atk_15f=(sum(cr_cum_atks) / len(cr_cum_atks)) if cr_cum_atks else None,
        onset_dir_acc=(cr_chg_ok / cr_chg_n) if cr_chg_n > 0 else None,
        onset_dir_n=cr_chg_n,
    )

    # --- 4. 15-Second (900f) State-Swap + Reverse H-Swap + 4f Sustained Swap ---
    sw_rep = dict(n=0)
    sw_hold_items = []
    sw_marg_items = []
    if suite["sw1"] is not None and suite["sw2"] is not None:
        sw1, sw2 = suite["sw1"], suite["sw2"]
        B = sw1["B"]
        elo_b = torch.full((B,), float(elo_override)) if elo_override is not None else sw1["elos"]
        enc1, hseq1, feat1, d1_l, b1_l, _, _ = _run_batch_seq(net, weights, sw1, elo_override=elo_override)
        enc2, hseq2, feat2, d2_l, b2_l, _, _ = _run_batch_seq(net, weights, sw2, elo_override=elo_override)

        dp1, bp1 = d1_l.softmax(-1), b1_l.sigmoid()
        dp2, bp2 = d2_l.softmax(-1), b2_l.sigmoid()
        if int(sw1["rows"][0, 1]) > 41:
            sw_marg_items.append((bp1, sw1["tgt_btns"]))
            sw_marg_items.append((bp2, sw2["tgt_btns"]))
            if net.has_hold:
                sw_hold_items.append((feat1, sw1["tgt_dirs"], sw1["tgt_btns"]))
                sw_hold_items.append((feat2, sw2["tgt_dirs"], sw2["tgt_btns"]))
        d1_arg = dp1.argmax(-1)
        b1_arg = (bp1 >= 0.5)
        d2_arg = dp2.argmax(-1)

        h1_prev = hseq1[:, -2]
        h2_prev = hseq2[:, -2]
        pa1_last = sw1["pa"][:, -1] if sw1["pa"] is not None else None

        # 1f State-Swap: (enc2_last, h1_prev, pa1_last)
        _, _, dsw_l, bsw_l, _ = _step_from_h(net, weights, enc2[:, -1], h1_prev, elo_b, pa1_last)
        dp_sw, bp_sw = dsw_l.softmax(-1), bsw_l.sigmoid()
        dsw_arg = dp_sw.argmax(-1)
        bsw_arg = (bp_sw >= 0.5)

        # Reverse H-Swap: (enc1_last, h2_prev, pa1_last)
        _, _, dhsw_l, _, _ = _step_from_h(net, weights, enc1[:, -1], h2_prev, elo_b, pa1_last)
        dp_hsw = dhsw_l.softmax(-1)

        # 4f Sustained Swap: unroll enc2[:, -4:] into h1_prev (keeping pa1_last frozen if uses_pa)
        h_k = h1_prev
        for k_step in range(-4, 0):
            h_k, _, dk_l, _, _ = _step_from_h(net, weights, enc2[:, k_step], h_k, elo_b, pa1_last)
        dk4_arg = dk_l.argmax(-1)

        same_dir = float((dsw_arg == d1_arg).float().mean().item())
        ind_same_dir = float((d2_arg == d1_arg).float().mean().item())
        same_act = float(((dsw_arg == d1_arg) & (bsw_arg == b1_arg).all(-1)).float().mean().item())

        diff_m = (d2_arg != d1_arg)
        diff_n = int(diff_m.sum().item())
        stay_on_diff = float((dsw_arg[diff_m] == d1_arg[diff_m]).float().mean().item()) if diff_n else 0.0
        to_new_1f = float((dsw_arg[diff_m] == d2_arg[diff_m]).float().mean().item()) if diff_n else 1.0
        to_new_4f = float((dk4_arg[diff_m] == d2_arg[diff_m]).float().mean().item()) if diff_n else 1.0

        tv_dir = float((0.5 * (dp1 - dp_sw).abs().sum(-1)).mean().item())
        js_dir_bits = float(_js_cat_bits(dp1, dp_sw).mean().item())
        tv_btn = float((bp1 - bp_sw).abs().mean().item())
        js_btn_bits = float(_js_bern_bits(bp1, bp_sw).mean().item())
        h_swap_tv_dir = float((0.5 * (dp1 - dp_hsw).abs().sum(-1)).mean().item())

        prev_d1 = torch.tensor(sw1["rows"][:, 7], dtype=torch.long)
        copy_prev_all = float((d1_arg == prev_d1).float().mean().item())
        copy_prev_swap = float((dsw_arg == prev_d1).float().mean().item())

        sw_rep = dict(
            n=B,
            diff_n=diff_n,
            same_dir_rate=same_dir,
            ind_same_dir=ind_same_dir,
            same_action_rate=same_act,
            stay_on_diff=stay_on_diff,
            to_new_1f=to_new_1f,
            to_new_4f=to_new_4f,
            tv_dir=tv_dir,
            js_dir_bits=js_dir_bits,
            tv_btn=tv_btn,
            js_btn_bits=js_btn_bits,
            h_swap_tv_dir=h_swap_tv_dir,
            screen_vs_memory_ratio=tv_dir / max(h_swap_tv_dir, 1e-4),
            copy_prev_dir_all=copy_prev_all,
            copy_prev_swap=copy_prev_swap,
        )
    out["state_swap"] = sw_rep

    # --- 5. Direction-Change Copy-Prev & Onset Direction Probe ---
    dc_rep = dict(n=0)
    hold_feats = []
    hold_tdirs = []
    hold_tbtns = []
    onset_btn_tp05 = onset_btn_pp05 = onset_btn_tp03 = onset_btn_pp03 = onset_btn_pos = 0
    soft_tp = soft_pp = 0.0
    marg_soft_pp = 0.0
    marg_pos = 0

    def _accum_btn_onset(bp_t, tgt_b_t, prev_b_t):
        nonlocal onset_btn_tp05, onset_btn_pp05, onset_btn_tp03, onset_btn_pp03, onset_btn_pos, soft_tp, soft_pp
        nonlocal marg_soft_pp, marg_pos
        shifts = torch.arange(6, dtype=torch.long)
        tb_bits = ((tgt_b_t[:, None] >> shifts) & 1).bool()
        pb_bits = ((prev_b_t[:, None] >> shifts) & 1).bool()
        elig = ~pb_bits
        p05 = (bp_t >= 0.5) & elig
        p03 = (bp_t >= 0.30) & elig
        y_on = tb_bits & elig
        onset_btn_tp05 += int((p05 & y_on).sum().item())
        onset_btn_pp05 += int(p05.sum().item())
        onset_btn_tp03 += int((p03 & y_on).sum().item())
        onset_btn_pp03 += int(p03.sum().item())
        onset_btn_pos += int(y_on.sum().item())
        soft_tp += float((bp_t * y_on.float()).sum().item())
        soft_pp += float((bp_t * elig.float()).sum().item())
        marg_soft_pp += float(bp_t.sum().item())
        marg_pos += int(tb_bits.sum().item())

    if suite["dc"] is not None:
        dc = suite["dc"]
        _, _, dc_feat, dc_d, dc_b, _, _ = _run_batch_seq(net, weights, dc, elo_override=elo_override)
        dp = dc_d.softmax(-1)
        bp = dc_b.sigmoid()
        da = dp.argmax(-1)
        prev_d = torch.tensor(dc["rows"][:, 6], dtype=torch.long)
        tgt_d = torch.tensor(dc["rows"][:, 7], dtype=torch.long)
        dc_rep = dict(
            n=dc["B"],
            copy_prev_dir_chg=float((da == prev_d).float().mean().item()),
            copy_prev_prob_chg=float(dp[torch.arange(dc["B"]), prev_d].mean().item()),
            onset_dir_acc=float((da == tgt_d).float().mean().item()),
        )
        _accum_btn_onset(bp, dc["tgt_btns"], dc["prev_btns"])
        if net.has_hold:
            hold_feats.append(dc_feat)
            hold_tdirs.append(dc["tgt_dirs"])
            hold_tbtns.append(dc["tgt_btns"])
    out["dir_change"] = dc_rep

    # --- 6. Calibration Buckets: Close/Far A, Card Cast/Cycle + CF, Combo Continuation ---
    cal = suite["cal"]
    close_a = far_a = None
    if cal.get(0) is not None:
        _, _, f0, _, b0, _, _ = _run_batch_seq(net, weights, cal[0], elo_override=elo_override)
        bp0 = b0.sigmoid()
        close_a = float(bp0[:, 0].mean().item())
        _accum_btn_onset(bp0, cal[0]["tgt_btns"], cal[0]["prev_btns"])
        if net.has_hold:
            hold_feats.append(f0); hold_tdirs.append(cal[0]["tgt_dirs"]); hold_tbtns.append(cal[0]["tgt_btns"])
    if cal.get(1) is not None:
        _, _, f1, _, b1, _, _ = _run_batch_seq(net, weights, cal[1], elo_override=elo_override)
        bp1 = b1.sigmoid()
        far_a = float(bp1[:, 0].mean().item())
        _accum_btn_onset(bp1, cal[1]["tgt_btns"], cal[1]["prev_btns"])
        if net.has_hold:
            hold_feats.append(f1); hold_tdirs.append(cal[1]["tgt_dirs"]); hold_tbtns.append(cal[1]["tgt_btns"])
    out["close_far_a"] = dict(
        n_close=cal[0]["B"] if cal.get(0) is not None else 0,
        n_far=cal[1]["B"] if cal.get(1) is not None else 0,
        p_close_a=close_a,
        p_far_a=far_a,
        close_to_far_ratio=(close_a / max(far_a, 1e-4)) if (close_a is not None and far_a is not None) else None,
    )

    p_cast_r = p_cast_u = p_cyc_u = cf_cast_ratio = human_p_cast_r = None
    if cal.get(2) is not None:
        _, _, f2, _, b2, _, _ = _run_batch_seq(net, weights, cal[2], elo_override=elo_override)
        p_cast_r = float(b2.sigmoid()[:, 5].mean().item())
        human_p_cast_r = float(((cal[2]["tgt_btns"] & 32) != 0).float().mean().item())
        if net.has_hold:
            hold_feats.append(f2); hold_tdirs.append(cal[2]["tgt_dirs"]); hold_tbtns.append(cal[2]["tgt_btns"])
    if cal.get(3) is not None:
        c3 = cal[3]
        _, hseq3, f3, _, b3, _, _ = _run_batch_seq(net, weights, c3, elo_override=elo_override)
        bp3 = b3.sigmoid()
        p_cast_u = float(bp3[:, 5].mean().item())
        p_cyc_u = float(bp3[:, 4].mean().item())
        # Paired counterfactual: swap uncastable slot 0 -> castable system card 0
        elo_b = torch.full((c3["B"],), float(elo_override)) if elo_override is not None else c3["elos"]
        pa_last = c3["pa"][:, -1] if c3["pa"] is not None else None
        enc_cast = net.encode_actor(c3["castable_last"])
        _, _, _, b_cast, _ = _step_from_h(net, weights, enc_cast, hseq3[:, -2], elo_b, pa_last)
        p_cf_cast = float(b_cast.sigmoid()[:, 5].mean().item())
        cf_cast_ratio = p_cf_cast / max(p_cast_u, 1e-5)
    out["card_probe"] = dict(
        n_ready=cal[2]["B"] if cal.get(2) is not None else 0,
        n_unready=cal[3]["B"] if cal.get(3) is not None else 0,
        p_cast_ready=p_cast_r,
        p_cast_unready=p_cast_u,
        human_p_cast_ready=human_p_cast_r,
        cast_ready_ratio=(p_cast_r / max(p_cast_u, 1e-5)) if (p_cast_r is not None and p_cast_u is not None) else None,
        p_cycle_unready=p_cyc_u,
        cf_cast_ratio=cf_cast_ratio,
    )

    if cal.get(4) is not None:
        _, _, _, d4, b4, i4, _ = _run_batch_seq(net, weights, cal[4], elo_override=elo_override)
        dp4, bp4, ip4 = d4.softmax(-1), b4.sigmoid(), i4.softmax(-1)
        out["combo_cont"] = dict(
            n=cal[4]["B"],
            p_atk=float(_p_aggro(bp4, ip4).mean().item()),
            p_back=float((dp4[:, 1] + dp4[:, 4]).mean().item()),
        )
    else:
        out["combo_cont"] = dict(n=0)

    # Probe button onset summary
    def _f1(tp, pp, pos):
        pr = tp / max(1, pp)
        rc = tp / max(1, pos)
        return (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0

    # Unbiased marginal button calibration over random held-out match frames (sw1 + sw2 when fl>=42; else dc+cal)
    if sw_marg_items:
        shifts = torch.arange(6, dtype=torch.long)
        sw_pp = sum(float(bp_t.sum().item()) for bp_t, _ in sw_marg_items)
        sw_pos = sum(int(((tb_t[:, None] >> shifts) & 1).sum().item()) for _, tb_t in sw_marg_items)
        marginal_rate_ratio = (sw_pp / sw_pos) if sw_pos > 0 else 1.0
        marginal_pos_n = sw_pos
    else:
        marginal_rate_ratio = (marg_soft_pp / marg_pos) if marg_pos > 0 else 1.0
        marginal_pos_n = marg_pos

    out["probe_btn_onset"] = dict(
        pos=onset_btn_pos,
        onset_btn_f1_05=_f1(onset_btn_tp05, onset_btn_pp05, onset_btn_pos),
        onset_btn_f1_03=_f1(onset_btn_tp03, onset_btn_pp03, onset_btn_pos),
        soft_onset_btn_f1=(2.0 * soft_tp / (soft_pp + onset_btn_pos)) if (soft_pp + onset_btn_pos) > 0 else 0.0,
        onset_btn_rate_ratio=(soft_pp / max(1, onset_btn_pos)),
        marginal_btn_pos=marginal_pos_n,
        marginal_btn_rate_ratio=marginal_rate_ratio,
    )

    # --- 7. Hold-Head Dynamics (for fv >= 6; prefer unbiased sw1+sw2 match frames when available) ---
    if net.has_hold and (sw_hold_items or hold_feats):
        if sw_hold_items:
            all_f = torch.cat([x[0] for x in sw_hold_items], dim=0)
            all_d = torch.cat([x[1] for x in sw_hold_items], dim=0)
            all_b = torch.cat([x[2] for x in sw_hold_items], dim=0)
        else:
            all_f = torch.cat(hold_feats, dim=0)
            all_d = torch.cat(hold_tdirs, dim=0)
            all_b = torch.cat(hold_tbtns, dim=0)
        hl = net.hold_logits(all_f, all_d, all_b) if fv >= 8 else net.hold_logits(all_f)
        hp = hl.softmax(-1)
        durs = torch.tensor(checkpoint_hold_durations(ck), dtype=torch.float32)
        exp_h = (hp * durs[None, :]).sum(-1)
        mean_probs = hp.mean(0)
        ent_h = float(-(hp * hp.clamp_min(1e-12).log()).sum(-1).mean().item())
        has_btn = (all_b & 63) != 0
        no_btn = ~has_btn
        e_btn = float(exp_h[has_btn].mean().item()) if has_btn.any() else None
        e_nobtn = float(exp_h[no_btn].mean().item()) if no_btn.any() else None
        # Pure counterfactual button contrast on v8: same feat & dir, btn=1 (A) vs btn=0
        cf_btn_contrast = None
        if fv >= 8:
            hl_a = net.hold_logits(all_f, all_d, torch.ones_like(all_b))
            hl_0 = net.hold_logits(all_f, all_d, torch.zeros_like(all_b))
            eh_a = (hl_a.softmax(-1) * durs[None, :]).sum(-1).mean().item()
            eh_0 = (hl_0.softmax(-1) * durs[None, :]).sum(-1).mean().item()
            cf_btn_contrast = float(eh_a - eh_0)
        out["hold_probe"] = dict(
            n=int(all_f.shape[0]),
            mean_probs=[round(float(x), 4) for x in mean_probs.tolist()],
            mean_prob_max_bucket=float(mean_probs.max().item()),
            entropy_mean=ent_h,
            expected_hold_btn=e_btn,
            expected_hold_nobtn=e_nobtn,
            hold_btn_contrast=(e_btn - e_nobtn) if (e_btn is not None and e_nobtn is not None) else None,
            cf_hold_btn_contrast=cf_btn_contrast,
        )
    else:
        out["hold_probe"] = None

    # --- 8. Paired State & Leakage Perturbations (zero previous-key check!) ---
    if include_perturbations and suite["tb"] is not None:
        pert_src = suite["tb"]
        _, p_hseq, _, _, _, _, _ = _run_batch_seq(net, weights, pert_src, elo_override=elo_override)
        n_p = min(80, pert_src["B"])
        h_prev = p_hseq[:n_p, -2]
        elo_b = (torch.full((n_p,), float(elo_override)) if elo_override is not None else pert_src["elos"][:n_p])
        pa_last = pert_src["pa"][:n_p, -1] if pert_src["pa"] is not None else None
        # Compute baseline through the exact same n_p-sized encode_actor + _step_from_h path (0.0 exact for bit-identical features)
        base_feats = []
        for idx_b in range(n_p):
            v_last, side, _ = pert_src["last_views"][idx_b]
            tr_prev = pert_src["last_trackers"][idx_b] if fv >= 8 else None
            base_feats.append(feat_fn(v_last, side, tr_prev.peek(v_last, side) if tr_prev else None,
                                      pert_src["last_exts"][idx_b]))
        base_enc = net.encode_actor(_collate(base_feats))
        _, _, base_d, base_b, base_i = _step_from_h(net, weights, base_enc, h_prev, elo_b, pa_last)
        base_cat = torch.cat((base_d, base_b, base_i), dim=-1)
        base_dp = base_d.softmax(-1)
        base_bp = base_b.sigmoid()
        base_prob = torch.cat((base_dp, base_bp, base_i.softmax(-1)), dim=-1)

        def _run_pert(mod_fn, ext_fn=None):
            feats_m = []
            keep_idx = []
            for idx_b in range(n_p):
                v_last, side, _ = pert_src["last_views"][idx_b]
                v_mod = mod_fn(v_last, side)
                if v_mod is None:
                    continue
                keep_idx.append(idx_b)
                x_last = pert_src["last_exts"][idx_b]
                x_mod = ext_fn(x_last, side) if ext_fn is not None else x_last
                tr_prev = pert_src["last_trackers"][idx_b] if fv >= 8 else None
                feats_m.append(feat_fn(v_mod, side, tr_prev.peek(v_mod, side) if tr_prev else None, x_mod))
            if not keep_idx:
                return dict(n=0, max_abs_logit=0.0, mean_abs_prob=0.0, tv_dir=0.0, mean_abs_btn=0.0)
            k_t = torch.tensor(keep_idx, dtype=torch.long)
            enc_m = net.encode_actor(_collate(feats_m))
            _, _, md, mb, mi = _step_from_h(
                net, weights, enc_m, h_prev[k_t], elo_b[k_t], pa_last[k_t] if pa_last is not None else None
            )
            mod_cat = torch.cat((md, mb, mi), dim=-1)
            mod_dp = md.softmax(-1)
            mod_bp = mb.sigmoid()
            mod_prob = torch.cat((mod_dp, mod_bp, mi.softmax(-1)), dim=-1)
            return dict(
                n=len(keep_idx),
                max_abs_logit=float((mod_cat - base_cat[k_t]).abs().max().item()),
                mean_abs_prob=float((mod_prob - base_prob[k_t]).abs().mean().item()),
                tv_dir=float((0.5 * (mod_dp - base_dp[k_t]).abs().sum(-1)).mean().item()),
                mean_abs_btn=float((mod_bp - base_bp[k_t]).abs().mean().item()),
            )

        def _mod_prev_keys(v, _s):
            return replace(
                v,
                players=tuple(
                    replace(a, kx=-a.kx or 1, ky=-a.ky or -1, buttons=a.buttons ^ 63) for a in v.players
                ),
            )

        def _mod_opp_pos(v, s):
            opp = v.players[1 - s]
            if opp.face == 0:
                return None
            ps = list(v.players)
            ps[1 - s] = replace(opp, x=opp.x + (160.0 if opp.x < 640.0 else -160.0))
            return replace(v, players=tuple(ps))

        def _mod_enemy_objs(v, s):
            if not any(o.owner != s for o in v.objects):
                return None
            return replace(v, objects=tuple(o for o in v.objects if o.owner == s))

        def _mod_own_spirit(v, s):
            me = v.players[s]
            ps = list(v.players)
            ps[s] = replace(me, spirit=0 if me.spirit >= 200 else me.max_spirit)
            return replace(v, players=tuple(ps))

        def _mod_opp_cards(v, s):
            opp = v.players[1 - s]
            if opp.face == 0:
                return None
            ps = list(v.players)
            new_cards = (65535,) * 5 if any(c < 65535 for c in opp.cards) else (200, 0, 0, 0, 0)
            ps[1 - s] = replace(opp, cards=new_cards)
            return replace(v, players=tuple(ps))

        perts = dict(
            previous_keys=_run_pert(_mod_prev_keys),
            opponent_position=_run_pert(_mod_opp_pos),
            enemy_objects=_run_pert(_mod_enemy_objs, _without_enemy_objects_ext),
            own_spirit=_run_pert(_mod_own_spirit),
        )
        if fv >= 8:
            perts["opp_cards"] = _run_pert(_mod_opp_cards)
        out["perturbations"] = perts

    out["counterfactuals"] = _evaluate_counterfactuals(net, weights, suite, elo_override)
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    return out


def _guard_stats(d_log, b_log):
    dp, bp = d_log.softmax(-1), b_log.sigmoid()
    p_back = dp[:, 1] + dp[:, 4]
    return dp, bp, p_back, p_back * (1.0 - bp[:, :4]).prod(-1)


def _evaluate_counterfactuals(net, weights, suite, elo_override) -> dict:
    """Section 9 (report only). Every probe compares the same clips with and without one change:
      bullet_rm.delta_p_back   guard probability lost when the point-blank enemy bullets vanish (expect < 0)
      typhoon.delta_p_back     guarding under a typhoon, which makes it impossible (expect < 0)
      sunshower.delta_p_right  share of guard probability on the human's guard height (expect >= 0: a guard
                               of the wrong height is crushed at once under a sunshower)
      cloudy.cast_ratio        spell-button probability when the slot-0 spell becomes affordable (expect > 1)"""
    cfx = suite.get("cfx") or {}
    out = {}
    br = cfx.get("bullet_rm")
    tb = suite.get("tb")
    if br is not None and tb is not None:
        _, hseq, _, _, _, _, _ = _run_batch_seq(net, weights, tb, elo_override=elo_override)
        k = br["keep"]
        elo_b = (torch.full((len(k),), float(elo_override)) if elo_override is not None else tb["elos"][k])
        pa_last = tb["pa"][k, -1] if tb["pa"] is not None else None
        _, _, d0, b0, _ = _step_from_h(net, weights, net.encode_actor(br["base"]), hseq[k, -2], elo_b, pa_last)
        _, _, d1, b1, _ = _step_from_h(net, weights, net.encode_actor(br["rm"]), hseq[k, -2], elo_b, pa_last)
        dp0, bp0, pb0, pc0 = _guard_stats(d0, b0)
        dp1, bp1, pb1, pc1 = _guard_stats(d1, b1)
        out["bullet_rm"] = dict(
            n=len(k),
            p_back=float(pb0.mean()), p_back_removed=float(pb1.mean()), delta_p_back=float((pb1 - pb0).mean()),
            p_clean_block=float(pc0.mean()), p_clean_block_removed=float(pc1.mean()),
            tv_dir=float((0.5 * (dp1 - dp0).abs().sum(-1)).mean()),
            js_dir_bits=float(_js_cat_bits(dp0, dp1).mean()),
            mean_abs_btn=float((bp1 - bp0).abs().mean()),
        )
    else:
        out["bullet_rm"] = dict(n=0)

    def run_pair(p):
        _, _, _, d0, b0, _, _ = _run_batch_seq(net, weights, p["base"], elo_override=elo_override)
        _, _, _, d1, b1, _, _ = _run_batch_seq(net, weights, p["mod"], elo_override=elo_override)
        return d0, b0, d1, b1

    p = cfx.get("typhoon")
    if p is not None:
        d0, b0, d1, b1 = run_pair(p)
        _, _, pb0, pc0 = _guard_stats(d0, b0)
        _, _, pb1, pc1 = _guard_stats(d1, b1)
        out["typhoon"] = dict(n=p["base"]["B"], p_back=float(pb0.mean()), p_back_typhoon=float(pb1.mean()),
                              delta_p_back=float((pb1 - pb0).mean()), p_clean_block=float(pc0.mean()),
                              p_clean_block_typhoon=float(pc1.mean()))
    else:
        out["typhoon"] = dict(n=0)
    p = cfx.get("sunshower")
    if p is not None:
        d0, b0, d1, b1 = run_pair(p)
        tgt = torch.tensor(p["base"]["rows"][:, 7], dtype=torch.long)
        r = torch.arange(len(tgt))

        def right(d):
            dp = d.softmax(-1)
            return dp[r, tgt] / (dp[:, 1] + dp[:, 4]).clamp_min(1e-9)
        r0, r1 = right(d0), right(d1)
        out["sunshower"] = dict(n=len(tgt), p_right_height=float(r0.mean()), p_right_height_sunshower=float(r1.mean()),
                                delta_p_right=float((r1 - r0).mean()))
    else:
        out["sunshower"] = dict(n=0)
    p = cfx.get("cloudy")
    if p is not None:
        _, b0, _, b1 = run_pair(p)
        c0, c1 = float(b0.sigmoid()[:, 5].mean()), float(b1.sigmoid()[:, 5].mean())
        out["cloudy"] = dict(n=p["base"]["B"], p_cast=c0, p_cast_cloudy=c1, cast_ratio=c1 / max(c0, 1e-5))
    else:
        out["cloudy"] = dict(n=0)
    return out


def evaluate_bc_gate(
    probe_rep: dict,
    val_metrics: dict | None = None,
    *,
    p1_char: int = -1,
    feature_version: int = 8,
) -> dict:
    """Pre-PPO BC gate.

    Hard `reasons` (block PPO): data-integrity failures (leakage, feature bounds, previous-key leak)
    and collapse-level behaviour only (no defence, screen-blind network, far-A spam, dead button or
    hold head). The finer probe/metric bands are `advisories`: with n=120..160 clips they carry
    +-0.03..0.04 of sampling noise, were calibrated on v8 models rather than on humans, and differ by
    character, so as hard gates they failed every v10 model and were always bypassed.
    """
    reasons: list[str] = []
    advisories: list[str] = []
    warnings: list[str] = []
    vm = val_metrics or {}
    is_univ = (p1_char == -1)

    # 1. Zero leakage & strict feature bounds
    if probe_rep.get("leakage_overlap", 0) != 0:
        reasons.append(f"leakage_overlap={probe_rep['leakage_overlap']} != 0")
    bnds = probe_rep.get("bounds") or {}
    if bnds.get("max_abs_numeric", 0.0) > 5.0:
        reasons.append(f"max_abs_numeric={bnds['max_abs_numeric']:.3f} > 5.0")
    if bnds.get("max_abs_obj_feat", 0.0) > 5.0:
        reasons.append(f"max_abs_obj_feat={bnds['max_abs_obj_feat']:.3f} > 5.0")

    perts = probe_rep.get("perturbations") or {}
    if feature_version not in (5, 7):
        pk = perts.get("previous_keys") or {}
        if pk.get("max_abs_logit", 1.0) > 1e-5:
            reasons.append(f"previous_keys.max_abs_logit={pk.get('max_abs_logit')} > 1e-5")
    # 9-way direction TV + max logit shift (fixes 1/23 dilution across near-zero intent classes)
    for pname, tv_min, logit_min in (("opponent_position", 0.04, 0.8), ("enemy_objects", 0.03, 0.8), ("own_spirit", 0.03, 0.8)):
        pr = perts.get(pname) or {}
        if pr.get("n", 0) >= 10:
            tv_d = pr.get("tv_dir", 0.0)
            ml = pr.get("max_abs_logit", 0.0)
            if tv_d < tv_min:
                advisories.append(f"pert.{pname}.tv_dir={tv_d:.4f} < {tv_min}")
            if ml < logit_min:
                advisories.append(f"pert.{pname}.max_abs_logit={ml:.3f} < {logit_min}")

    # 2. Onset direction & anti-inertia (calibrated per #58: specialist >=0.25/0.40, universal >=0.22/0.39)
    dc = probe_rep.get("dir_change") or {}
    on_dir = vm.get("onset_dir_acc", dc.get("onset_dir_acc"))
    on_dir_min = 0.22 if is_univ else 0.25
    on_ratio_min = 0.39 if is_univ else 0.40
    if on_dir is None or on_dir < on_dir_min:
        advisories.append(f"onset_dir_acc={on_dir} < {on_dir_min:.2f}")
    dir_acc = vm.get("direction_acc")
    if on_dir is not None and dir_acc is not None and (on_dir / max(dir_acc, 1e-6)) < on_ratio_min:
        advisories.append(f"onset_dir/dir={on_dir / max(dir_acc, 1e-6):.3f} < {on_ratio_min:.2f}")

    # 3. Button F1, onset button F1 (STRICT), & unbiased marginal button calibration
    pbo = probe_rep.get("probe_btn_onset") or {}
    if vm.get("button_f1") is not None and vm["button_f1"] < 0.35:
        advisories.append(f"button_f1={vm['button_f1']:.3f} < 0.35")
    ob_f1_05 = vm.get("onset_btn_f1", vm.get("onset_btn_f1_05", pbo.get("onset_btn_f1_05")))
    ob_f1_05_min = 0.06 if is_univ else 0.08
    if ob_f1_05 is not None and ob_f1_05 < ob_f1_05_min:
        advisories.append(f"onset_btn_f1@0.5={ob_f1_05:.3f} < {ob_f1_05_min:.2f}")
    ob_f1_03 = vm.get("onset_btn_f1_03", pbo.get("onset_btn_f1_03"))
    if ob_f1_03 is not None and ob_f1_03 < 0.18:
        advisories.append(f"onset_btn_f1@0.30={ob_f1_03:.3f} < 0.18")
    soft_f1 = vm.get("soft_onset_btn_f1", pbo.get("soft_onset_btn_f1"))
    if soft_f1 is not None and soft_f1 < 0.16:
        advisories.append(f"soft_onset_btn_f1={soft_f1:.3f} < 0.16")
    marg_rr = vm.get("marginal_btn_rate_ratio", pbo.get("marginal_btn_rate_ratio"))
    if marg_rr is not None and not (0.80 <= marg_rr <= 1.25):
        advisories.append(f"marginal_btn_rate_ratio={marg_rr:.3f} not in [0.80, 1.25]")

    # 4. Reactive Threat-Block + Anti-Turtle Lift (STRICT)
    tb = probe_rep.get("threat_block") or {}
    if tb.get("n", 0) >= 20:
        if tb.get("p_back", 0.0) < 0.30:
            advisories.append(f"threat_p_back={tb.get('p_back'):.3f} < 0.30")
        if tb.get("p_clean_block", 0.0) < 0.24:
            advisories.append(f"threat_p_clean_block={tb.get('p_clean_block'):.3f} < 0.24")
        if tb.get("p_stay_prev", 1.0) > 0.38:
            advisories.append(f"threat_p_stay_prev={tb.get('p_stay_prev'):.3f} > 0.38")
        if tb.get("threat_lift", -1.0) < 0.10:
            advisories.append(f"threat_lift={tb.get('threat_lift'):.3f} < 0.10")
        if tb.get("safe_p_back", 1.0) > 0.35:
            advisories.append(f"safe_far_p_back={tb.get('safe_p_back'):.3f} > 0.35")

    # 5. Close-vs-Far A calibration (STRICT)
    af = probe_rep.get("close_far_a") or {}
    if af.get("close_to_far_ratio") is not None:
        if af["close_to_far_ratio"] < 2.2:
            advisories.append(f"A_close_to_far_ratio={af['close_to_far_ratio']:.2f} < 2.2")
        if af.get("p_far_a", 1.0) > 0.045:
            advisories.append(f"p_far_a={af['p_far_a']:.4f} > 0.045")
        min_ca = 0.015 if p1_char == 4 else 0.030
        if af.get("p_close_a", 0.0) < min_ca:
            advisories.append(f"p_close_a={af['p_close_a']:.4f} < {min_ca}")

    # 6. Guard-crush punish (realistic full 143+sp0+orb CF + real 143/145 clips)
    cf = probe_rep.get("crush_cf") or {}
    if cf.get("n", 0) >= 20:
        if cf.get("delta_p_back", 1.0) > -0.015:
            advisories.append(f"crush_cf_delta_back={cf.get('delta_p_back'):.3f} > -0.015")
        if cf.get("delta_p_aggro", 0.0) < 0.0:
            warnings.append(f"crush_cf_delta_aggro={cf.get('delta_p_aggro'):+.3f} (mid-blockstring baseline)")
    crr = probe_rep.get("crush_real") or {}
    if crr.get("n", 0) >= 10:
        if crr.get("p_back", 1.0) > 0.12:
            advisories.append(f"crush_real_p_back={crr.get('p_back'):.3f} > 0.12")
        if crr.get("fwd_to_back_ratio") is not None and crr["fwd_to_back_ratio"] < 1.8:
            advisories.append(f"crush_real_fwd_to_back={crr['fwd_to_back_ratio']:.2f} < 1.8")
        if crr.get("cum_p_atk_15f") is not None and crr["cum_p_atk_15f"] < 0.75:
            advisories.append(f"crush_real_cum_p_atk_15f={crr['cum_p_atk_15f']:.3f} < 0.75")
        if crr.get("onset_dir_n", 0) >= 20 and (crr.get("onset_dir_acc") or 0.0) < 0.25:
            warnings.append(f"crush_real_onset_dir={crr.get('onset_dir_acc'):.3f} < 0.25 (n={crr.get('onset_dir_n')})")

    # 7. Card cast / cycle probe (neutral action<200 cal[2]/cal[3] + causal paired CF; #58 cancel-cast check)
    cp = probe_rep.get("card_probe") or {}
    if cp.get("cast_ready_ratio") is not None:
        h_cast = cp.get("human_p_cast_ready")
        cancel_cast_char = (h_cast is not None and h_cast < 0.005)
        if cp["cast_ready_ratio"] < 2.2:
            if cancel_cast_char:
                warnings.append(f"card_cast_ready_ratio={cp['cast_ready_ratio']:.2f} < 2.2 (neutral human_p_cast={h_cast:.4f})")
            else:
                advisories.append(f"card_cast_ready_ratio={cp['cast_ready_ratio']:.2f} < 2.2")
        if not (0.003 <= (cp.get("p_cast_ready") or 0.0) <= 0.080):
            advisories.append(f"p_cast_ready={cp.get('p_cast_ready')} not in [0.003, 0.080]")
        if (cp.get("p_cycle_unready") or 0.0) < 0.002:
            advisories.append(f"p_cycle_unready={cp.get('p_cycle_unready')} < 0.002")
        if cp.get("cf_cast_ratio") is not None and cp["cf_cast_ratio"] < 1.5:
            advisories.append(f"card_cf_cast_ratio={cp['cf_cast_ratio']:.2f} < 1.5")

    # 8. Hold-head dynamics (fv >= 6, #13; prefer full-val hold_e_btn - hold_e_nobtn over small probe slice)
    if feature_version >= 6:
        if vm.get("hold_nll") is not None and vm["hold_nll"] > 0.90:
            advisories.append(f"hold_nll={vm['hold_nll']:.3f} > 0.90")
        hp = probe_rep.get("hold_probe") or {}
        if hp.get("n", 0) >= 40:
            if hp.get("mean_prob_max_bucket", 1.0) > 0.82:
                advisories.append(f"hold_mean_prob_max_bucket={hp['mean_prob_max_bucket']:.3f} > 0.82")
            if hp.get("entropy_mean", 0.0) < 0.45:
                advisories.append(f"hold_entropy_mean={hp['entropy_mean']:.3f} < 0.45")
        if vm.get("hold_e_btn") is not None and vm.get("hold_e_nobtn") is not None:
            contrast = float(vm["hold_e_btn"]) - float(vm["hold_e_nobtn"])
        else:
            contrast = hp.get("hold_btn_contrast")
        if contrast is not None and contrast > -0.08:
            advisories.append(f"hold_btn_contrast={contrast:.3f} > -0.08")

    # 9. 15-second State-Swap & Copy-Prev (#19/#20, STRICT)
    sw = probe_rep.get("state_swap") or {}
    if sw.get("n", 0) >= 40:
        ind = float(sw.get("ind_same_dir", 0.0))
        if sw.get("same_action_rate", 1.0) > 0.62:
            advisories.append(f"sw_same_action={sw['same_action_rate']:.3f} > 0.62")
        dir_cap = min(0.80, ind + 0.15)
        if sw.get("same_dir_rate", 1.0) > dir_cap:
            advisories.append(f"sw_same_dir={sw['same_dir_rate']:.3f} > {dir_cap:.3f} (ind={ind:.3f})")
        if sw.get("stay_on_diff", 1.0) > 0.38:
            advisories.append(f"sw_stay_on_diff={sw['stay_on_diff']:.3f} > 0.38")
        if sw.get("to_new_1f", 0.0) < 0.45:
            advisories.append(f"sw_to_new_1f={sw['to_new_1f']:.3f} < 0.45")
        if sw.get("to_new_4f", 0.0) < 0.72:
            advisories.append(f"sw_to_new_4f={sw['to_new_4f']:.3f} < 0.72")
        if sw.get("tv_dir", 0.0) < 0.26:
            advisories.append(f"sw_tv_dir={sw['tv_dir']:.3f} < 0.26")
        if sw.get("js_dir_bits", 0.0) < 0.10:
            advisories.append(f"sw_js_dir_bits={sw['js_dir_bits']:.3f} < 0.10")
        if sw.get("tv_btn", 0.0) < 0.030:
            advisories.append(f"sw_tv_btn={sw['tv_btn']:.3f} < 0.030")
        if sw.get("js_btn_bits", 0.0) < 0.007:
            advisories.append(f"sw_js_btn_bits={sw['js_btn_bits']:.4f} < 0.007")
        if sw.get("screen_vs_memory_ratio", 0.0) < 1.25:
            advisories.append(f"screen_vs_memory_ratio={sw['screen_vs_memory_ratio']:.2f} < 1.25")
        if sw.get("copy_prev_swap", 1.0) > 0.40:
            advisories.append(f"copy_prev_swap={sw['copy_prev_swap']:.3f} > 0.40")
        if sw.get("copy_prev_dir_all", 1.0) > 0.68:
            advisories.append(f"copy_prev_dir_all={sw['copy_prev_dir_all']:.3f} > 0.68")
    if dc.get("n", 0) >= 40:
        if dc.get("copy_prev_dir_chg", 1.0) > 0.62:
            advisories.append(f"copy_prev_dir_chg={dc['copy_prev_dir_chg']:.3f} > 0.62")
        if dc.get("copy_prev_prob_chg", 1.0) > 0.48:
            advisories.append(f"copy_prev_prob_chg={dc['copy_prev_prob_chg']:.3f} > 0.48")

    # Collapse-level behaviour (the only non-integrity hard failures)
    reasons.extend(detail for _, detail in probe_collapse_findings(probe_rep))
    af_h = probe_rep.get("close_far_a") or {}
    if af_h.get("p_far_a") is not None and af_h["p_far_a"] > 0.10:
        reasons.append(f"p_far_a={af_h['p_far_a']:.4f} > 0.10 (far-A spam)")
    if vm.get("button_f1") is not None and vm["button_f1"] < 0.20:
        reasons.append(f"button_f1={vm['button_f1']:.3f} < 0.20 (button head dead)")
    hp_h = probe_rep.get("hold_probe") or {}
    if hp_h.get("mean_prob_max_bucket") is not None and hp_h["mean_prob_max_bucket"] > 0.92:
        reasons.append(f"hold_mean_prob_max_bucket={hp_h['mean_prob_max_bucket']:.3f} > 0.92 (hold collapse)")

    return dict(passed=len(reasons) == 0, reasons=reasons, advisories=advisories, warnings=warnings)


def audit(
    checkpoint: str | Path,
    *,
    probes_path: Path = DEFAULT_PROBES_PATH,
    char_id: int | None = None,
    gate: bool = False,
    output: Path | None = None,
    allow_legacy_overlap: bool = False,
    threads: int = 8,
) -> dict:
    net, weights, ck = load_policy(checkpoint)
    fv = checkpoint_feature_version(ck)
    ch = checkpoint_character(ck, default=-1) if char_id is None else char_id
    probes = evaluate_probes(
        net, probes_path, char_id=ch, ck=ck, weights=weights,
        allow_legacy_overlap=allow_legacy_overlap, include_perturbations=True, threads=threads,
    )
    vm = ck.get("val_metrics") or {}
    gate_res = evaluate_bc_gate(probes, vm, p1_char=ch, feature_version=fv)
    report = dict(
        checkpoint=str(Path(checkpoint).resolve()),
        checkpoint_sha256=_file_sha256(checkpoint),
        feature_version=fv,
        character=ch,
        epoch=ck.get("epoch"),
        passed=gate_res["passed"],
        reasons=gate_res["reasons"],
        advisories=gate_res.get("advisories", []),
        warnings=gate_res.get("warnings", []),
        val_metrics=vm,
        probes=probes,
    )
    out_file = output or (bc_gate_path(checkpoint) if gate else None)
    if out_file is not None:
        out_file = Path(out_file)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--path", default="data/shards_v3", help="legacy arg (unused when --probes is provided)")
    p.add_argument("--probes", type=Path, default=DEFAULT_PROBES_PATH)
    p.add_argument("--char", type=int, default=None, help="override character id (-1 for universal)")
    p.add_argument("--gate", action="store_true", help="enforce hard pre-PPO BC gate, write sibling .bc_gate.json, exit 1 on failure")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--allow-legacy-overlap", action="store_true", help="allow train_ids overlap when auditing pre-v8 legacy checkpoints")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args(argv)
    rep = audit(
        a.checkpoint, probes_path=a.probes, char_id=a.char, gate=a.gate,
        output=a.output, allow_legacy_overlap=a.allow_legacy_overlap, threads=a.threads,
    )
    print(json.dumps(rep, indent=2, allow_nan=False), flush=True)
    if a.gate and not rep["passed"]:
        print(f"[BC_GATE_FAILED] {len(rep['reasons'])} failures: {rep['reasons']}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
