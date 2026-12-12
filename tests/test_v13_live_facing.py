"""The live v13 predictor returns a SCREEN direction: the policy samples an ego (facing-relative) direction and
Macro.tick plays direct inputs as screen keys, so facing left an ego 'back' must come out as screen right (kx = +1),
exactly as training converts it (ppo_v13.fused_act -> direction_world)."""
import torch

from soku_ai import model_v13 as M
from soku_ai import protocol as w
from soku_ai import predict_v13 as P
from soku_ai.env import DIR, Macro

EGO_BACK, EGO_FWD = 4, 5            # DIR[4] = (-1, 0), DIR[5] = (1, 0)


def _ck():
    from test_v13_live_warm import _ck as ck
    return ck()


def _stub(ego):
    def make(net, xt):
        def step(h, u, T, *a):
            return h, torch.zeros(1, dtype=torch.long), torch.tensor([ego]), torch.zeros(1, 6, dtype=torch.long), torch.zeros(1, dtype=torch.long)
        return step
    return make


def _frame(face_me):
    me = w.Fighter(character=18, face=face_me, x=500.0, hp=10000)
    op = w.Fighter(character=5, face=-face_me, x=500.0 + 200.0 * face_me, hp=10000)
    return w.Frame(1, 0, (op, me))


def test_ego_direction_becomes_screen_direction(monkeypatch):
    monkeypatch.setenv("SOKU_V13_LAZY_TRACE", "1")
    for ego, face, kx in ((EGO_BACK, -1, 1), (EGO_BACK, 1, -1), (EGO_FWD, -1, -1), (EGO_FWD, 1, 1)):
        monkeypatch.setattr(M, "make_live_step", _stub(ego))
        predict = P.make_predictor_v13(_ck())
        act, _ = predict(_frame(face), 1, None, lag=0, ready=False)
        assert DIR[act[0]] == (kx, 0), (ego, face, act)
        key = Macro().tick(act, face)
        assert key[0] == kx
