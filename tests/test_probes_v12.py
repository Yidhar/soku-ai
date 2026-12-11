"""Tier C probes for v12 (extension-packet sidecar, manual-input marginals), the counterfactual probes, and the
typhoon rule of rewards.is_defense_threat_frame."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import protocol as w
from soku_ai.game_knowledge import KNOWLEDGE_VERSION
from soku_ai.model import SokuActorCritic, human_policy_logits
from soku_ai.model_v12 import NUM_INTENTS_V12, button_logits, upgrade_to_v12
from soku_ai.rewards import is_defense_threat_frame

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SOKU_AI_ROOT", r"D:/thsoku/soku-ai"))
BUNDLE = DATA_ROOT / "data" / "probes" / "raw_val_probes.npz"
SIDECAR = DATA_ROOT / "data" / "probes" / "raw_val_probes_ext.npz"
P10F = DATA_ROOT / "data" / "roster_backups" / "char_18.p10f_ctl_minimal.pt"
needs_bundle = pytest.mark.skipif(not (BUNDLE.is_file() and SIDECAR.is_file()),
                                  reason="probe bundle / ext sidecar not found (SOKU_AI_ROOT)")


def _audit():
    spec = importlib.util.spec_from_file_location("_audit_bc_t", REPO / "scripts" / "audit_bc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _obj(owner, x, y=0.0, w_=20.0, h=20.0):
    return w.Object(owner=owner, x=x, y=y, w=w_, h=h, vx=0.0, vy=0.0, alive=1, graze=0, collision=0)


def _frame(*, weather=21, me_action=0, opp_action=0, opp_x=600.0, objects=()):
    return w.Frame(seq=10, weather=weather, scene_id=5, match_state=2, objects=tuple(objects),
                   players=(w.Fighter(x=400.0, face=1, character=18, action=me_action, hp=9000),
                            w.Fighter(x=opp_x, face=-1, character=5, action=opp_action, hp=9000)))


# --- rewards.is_defense_threat_frame: no defence to protect under an active typhoon ---------------------------

def test_typhoon_is_never_a_defense_threat_frame():
    close_attack = dict(opp_action=300, opp_x=600.0)
    assert is_defense_threat_frame(_frame(weather=21, **close_attack), 0)          # clear
    assert is_defense_threat_frame(_frame(weather=0, **close_attack), 0)           # sunny
    assert not is_defense_threat_frame(_frame(weather=13, **close_attack), 0)      # typhoon active
    bullet = _obj(1, 450.0)
    assert is_defense_threat_frame(_frame(weather=21, objects=[bullet]), 0)
    assert not is_defense_threat_frame(_frame(weather=13, objects=[bullet]), 0)
    # already in blockstun: still a defence frame (it cannot happen under typhoon, but the rule is ordered so)
    assert is_defense_threat_frame(_frame(weather=13, me_action=150), 0)


# --- helpers of the counterfactual probes ----------------------------------------------------------------------

def test_without_objects_drops_frame_and_matching_ext_objects():
    m = _audit()
    near, far, own = _obj(1, 450.0, 10.0), _obj(1, 1200.0, 10.0), _obj(0, 450.0, 10.0)
    v = _frame(objects=[own, near, far])
    ext = w.Ext(seq=10, objects=((w.ExtObject(x=450.0, y=10.0),),
                                 (w.ExtObject(x=450.0, y=10.0, action=900), w.ExtObject(x=1200.0, y=10.0, action=901))),
                object_totals=(1, 2))
    gone = m._point_blank_threats(v, 0)
    assert gone == [near]
    v2, e2 = m._without_objects(v, ext, 0, gone)
    assert list(v2.objects) == [own, far]
    assert [o.action for o in e2.objects[1]] == [901] and e2.objects[0] == ext.objects[0]
    assert e2.object_totals == (1, 1)
    assert m._without_objects(v, None, 0, gone)[1] is None
    e3 = m._without_enemy_objects_ext(ext, 0)
    assert e3.objects[1] == () and e3.object_totals == (1, 0) and e3.objects[0] == ext.objects[0]


def test_with_weather_keeps_the_clip_contiguous():
    m = _audit()
    f = _frame(weather=21)
    g = m._with_weather(13)(f)
    assert (g.weather, g.displayed_weather, g.seq) == (13, 13, f.seq) and g.weather_counter > 0
    assert g.players == f.players and g.objects == f.objects


# --- v12 heads: the manual-input marginals ------------------------------------------------------------------

def test_v12_policy_logits_are_the_manual_input_marginals():
    m = _audit()
    torch.manual_seed(3)
    v12 = dict(d_ext=16, input_delay=0, hold_lock_px=None, ext=True, obj_dim=34, knowledge=KNOWLEDGE_VERSION, rev=2)
    net = SokuActorCritic(32, 12, v12=v12).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))      # zero-initialised mixing weights would hide the conditioning
    weights = torch.tensor([1.0] + [16.0] * 4 + [1.0] + [16.0] * 3)
    feat = torch.randn(5, net.intent.in_features)
    raw = net.actor_heads(feat)
    d, b, i = m._policy_logits(net, raw, weights)
    _, _, i_ref = human_policy_logits((None, None, net.intent(feat)), weights)
    assert torch.allclose(i, i_ref) and torch.allclose(d, net.direction(feat))
    io = torch.zeros(5, NUM_INTENTS_V12)
    io[:, 0] = 1
    dp = net.direction(feat).softmax(-1)
    ref = sum(dp[:, k:k + 1] * button_logits(net, feat, io, torch.eye(9)[k].expand(5, 9)).sigmoid() for k in range(9))
    assert torch.allclose(b.sigmoid(), ref, atol=1e-5)
    # buttons do depend on the direction here, so the marginal is not the button head at one fixed direction
    one = button_logits(net, feat, io, torch.eye(9)[0].expand(5, 9)).sigmoid()
    assert not torch.allclose(one, ref, atol=1e-6)


# --- the real bundle: sidecar coverage, v12 probes == the v10 model they were upgraded from ------------------

@needs_bundle
def test_ext_sidecar_covers_the_bundle_frames():
    m = _audit()
    bundle = m._load_raw_bundle(BUNDLE)
    sc = m._load_ext_sidecar(bundle)
    rows = bundle["threat_rows"]
    rng = np.random.default_rng(0)
    for r in rng.choice(len(rows), 20, replace=False):
        fs, fl, mi = int(rows[r][0]), int(rows[r][1]), int(rows[r][5])
        exts = m._clip_exts(bundle, sc, fs, fl, mi)
        frames = m._decode_clip(bundle, fs, fl)
        assert exts is not None and [e.seq for e in exts] == [f.seq for f in frames]


@needs_bundle
@pytest.mark.skipif(not P10F.is_file(), reason="p10f checkpoint not found")
def test_v12_probes_match_the_v10_model_they_were_upgraded_from(tmp_path):
    m = _audit()
    ck = torch.load(P10F, map_location="cpu", weights_only=False)
    up = {**ck, **upgrade_to_v12(ck)}
    # upgrade_to_v12 resets the observation delay to 0 (v12 default); keep the source's so the views are the same
    up["config"] = {**up["config"], "delay": ck["config"]["delay"], "delay_min": ck["config"].get("delay_min")}
    path = tmp_path / "up.pt"
    torch.save(up, path)
    kw = dict(char_id=18, is_ppo=True, include_perturbations=True, allow_legacy_overlap=True, threads=2,
              max_threat=24, max_safe=16, max_crush_cf=16, max_swap=16, max_dir_chg=16, max_cal_per_bucket=12)
    r10 = m.evaluate_probes(str(P10F), BUNDLE, **kw)
    r12 = m.evaluate_probes(str(path), BUNDLE, **kw)
    assert r12["feature_version"] == 12 and r10["feature_version"] == 10
    for sec, key in (("threat_block", "p_clean_block"), ("threat_block", "p_back"), ("crush_cf", "p_aggro_block"),
                     ("card_probe", "p_cycle_unready"), ("state_swap", "tv_dir")):
        assert abs(r12[sec][key] - r10[sec][key]) < 2e-3, (sec, key, r10[sec][key], r12[sec][key])
    assert r12["perturbations"]["previous_keys"]["max_abs_logit"] == 0.0
    assert r12["bounds"]["max_abs_obj_feat"] < 100.0        # the object-action index column (0..889) is left out
    cf = r12["counterfactuals"]
    assert cf["typhoon"]["n"] > 0 and cf["sunshower"]["n"] > 0
    for k in ("bullet_rm", "typhoon", "sunshower", "cloudy"):
        assert k in cf
