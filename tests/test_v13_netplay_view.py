"""v13 online view from the confirmed history (run_agent.Agent.v13_netplay_view, predict_v13 opp / k / replace_last)."""
import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from soku_ai import protocol as w

spec = importlib.util.spec_from_file_location("run_agent", Path(__file__).resolve().parents[1] / "scripts/run_agent.py")
RA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RA)


def _ext(time, net=None, confirmed=(), flags=0):
    return w.Ext(seq=time, time=time, flags=flags, net=net, confirmed=tuple(confirmed))


def _snap(frame, truncated=False):
    f = w.Frame(frame, 0, (w.Fighter(character=5, face=1, x=100.0 + frame), w.Fighter(character=9, face=-1, x=500.0 + frame)))
    return w.ConfirmedFrame(frame, f, _ext(frame, flags=w.EXT_TRUNCATED if truncated else 0))


def _agent():
    a = object.__new__(RA.Agent)
    a.confirmed = w.ConfirmedHistory()
    return a


def _push(a, F, C, k=0, snaps=()):
    net = w.ExtNet(local_delay=k, confirmed_frame=C, confirmed_count=len(snaps))
    e = _ext(F, net=net, confirmed=snaps, flags=w.EXT_NET | w.EXT_CONFIRMED)
    a.confirmed.push(e)
    a.cur_ext = e


def test_view_takes_the_opponent_from_frame_F_minus_L():
    a = _agent()
    _push(a, 100, 98, k=1, snaps=[_snap(t) for t in range(90, 99)])
    v = a.v13_netplay_view(None)
    assert v["lag"] == 2 and v["k"] == 1 and v["opp"][0].seq == 98 and not v["replace"]     # L = max(F - C, 2)
    _push(a, 104, 98)                                        # no new confirmation for a while: L = 6, snapshot 98
    v = a.v13_netplay_view(100)
    assert v["lag"] == 6 and v["opp"][0].seq == 98
    _push(a, 104, 102, snaps=[_snap(t) for t in range(99, 103)])   # the same frame number again, corrected
    v = a.v13_netplay_view(104)
    assert v["replace"] and v["lag"] == 2 and v["opp"][0].seq == 102


def test_view_falls_back_without_confirmed_data_or_in_the_previous_round():
    a = _agent()
    a.cur_ext = _ext(50)                                     # local game: no net block
    assert a.v13_netplay_view(None) is None
    _push(a, 100, 99, snaps=[_snap(97)])
    assert a.v13_netplay_view(None, seg_start=99) is None    # snapshot from before the round start
    assert a.v13_netplay_view(None, seg_start=90)["opp"][0].seq == 97      # newest kept <= F - L
    _push(a, 102, 101, snaps=[_snap(100, truncated=True)])
    v = a.v13_netplay_view(None)
    assert v["opp"][0].seq == 100 and v["opp"][1] is None   # truncated: fighter state without its objects


def test_predict_uses_the_snapshot_opponent_and_the_live_k():
    from soku_ai import model_v13 as M, predict_v13 as P
    torch.manual_seed(0)
    net = M.PolicyV13()
    ck = dict(config=dict(feature_version=13, delay=4, delay_min=2, input_delay=0,
                          v13={k: v for k, v in net.cfg.items() if k != "groups"}),
              model_state_dict=net.state_dict())
    pred = P.make_predictor_v13(ck)
    f = w.Frame(10, 0, (w.Fighter(character=5, face=1, x=100.0), w.Fighter(character=9, face=-1, x=600.0)))
    snap = _snap(7)
    h = None
    for t in range(3):
        _, h = pred(replace(f, seq=10 + t), 0, h, pending=((1, 0, 0), (0, 1, 2)), lag=3, k=2, opp=(snap.state, None))
    _, h2 = pred(replace(f, seq=12), 0, h, pending=((1, 0, 0), (0, 1, 2)), lag=3, k=2, opp=(snap.state, None),
                 replace_last=True)
    assert h2.shape == h.shape and not torch.equal(h, h2)


def test_view_falls_back_when_the_confirmed_opponent_is_older_than_the_training_cap():
    a = _agent()
    _push(a, 100, 91, snaps=[_snap(t) for t in range(85, 92)])
    assert a.v13_netplay_view(None)["lag"] == RA.V13_NET_LAG_CAP          # 9 frames: still the confirmed view
    _push(a, 101, 91)
    assert a.v13_netplay_view(None) is None                                # 10 frames: the old (speculative) path


def _obj(x, owner):
    return w.Object(x=x, y=0.0, vx=0.0, vy=0.0, w=0.0, h=0.0, owner=owner, alive=1, graze=0, collision=0)


def test_confirmed_view_takes_the_opponent_and_his_objects_from_the_confirmed_frame():
    me = w.Fighter(character=18, face=1, x=300.0, hp=9000)
    cur_opp = w.Fighter(character=5, face=-1, x=600.0, hp=7000, action=300, kx=1)
    old_opp = w.Fighter(character=5, face=-1, x=580.0, hp=8000, action=10)
    f = w.Frame(50, 0, (me, cur_opp), objects=(_obj(1.0, 0), _obj(2.0, 1)))
    old = w.Frame(47, 0, (me, old_opp), objects=(_obj(3.0, 1),))
    v = RA.confirmed_view(f, 0, old)
    assert v.players[0] == me
    o = v.players[1]
    assert o.x == 580.0 and o.action == 10 and o.hp == 7000 and o.kx == 0
    assert [ob.x for ob in v.objects] == [1.0, 3.0]


def test_view_passes_the_confirmed_frame_before_the_opponent_frame():
    a = _agent()
    _push(a, 100, 98, snaps=[_snap(t) for t in range(95, 99)])
    v = a.v13_netplay_view(None)
    assert v["opp"][0].seq == 98 and v["opp_prev"].seq == 97
    assert a.v13_netplay_view(None, seg_start=98)["opp_prev"] is None     # the frame before is the previous round
