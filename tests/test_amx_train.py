"""PPO with CPU bf16 autocast (--bf16 on): runs end to end with fp32 loss math; off stays the old fp32 path."""
from concurrent.futures import ThreadPoolExecutor
import json
import math

import torch

from soku_ai import evaluation, rollout, train_ppo
from soku_ai.model import SokuActorCritic

from test_v12 import D, V12CFG, ScriptedGame, _save


def _run(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(rollout, "HeadlessBattleEnv", ScriptedGame)
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", ScriptedGame)
    monkeypatch.setattr(train_ppo, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(evaluation, "ProcessPoolExecutor", ThreadPoolExecutor)
    ScriptedGame.made.clear()
    torch.manual_seed(41)
    bc = tmp_path / f"bc_{mode}.pt"
    _save(bc, SokuActorCritic(D, 12, 12, v12=V12CFG), opp_pred={"horizon": 15, "classes": 12})
    out = tmp_path / f"run_{mode}"
    train_ppo.train(train_ppo.parser().parse_args([
        "--out-dir", str(out), "--init-from", str(bc), "--updates", "2", "--kl-anchor", str(bc),
        "--allow-failed-bc-gate", "--schedule", "league", "--com-fraction", "0.5", "--p1-char", "5",
        "--opponents", "15", "--workers", "2", "--rollout-steps", "128", "--batch-chunks", "2", "--epochs", "1",
        "--train-threads", "1", "--eval-every", "0", "--eval-com-opponents", "15", "--eval-matches", "1",
        "--probe-bundle", "none", "--no-auto-stop", "--reward-profile", "clean_v9", "--lr", "1e-3",
        "--opp-pred-coef", "0.5", "--critic-warmup", "0", "--bf16", mode,
    ]))
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
    ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
    return rows, ck


def test_ppo_runs_with_bf16_autocast_and_keeps_fp32_weights(tmp_path, monkeypatch):
    rows, ck = _run(tmp_path, monkeypatch, "on")
    assert ck["training"]["updates"] == 2 and ck["training"]["settings"].get("bf16", "on") == "on"
    for r in rows:
        for k in ("kl", "policy_loss", "value_loss", "entropy_dir", "opp_pred_loss", "approx_kl"):
            assert math.isfinite(r[k]), (k, r[k])
        assert not r.get("critic_only")
    # master weights stay fp32 (autocast only changes the compute dtype)
    assert all(v.dtype == torch.float32 for v in ck["model_state_dict"].values() if v.is_floating_point())


def test_bf16_off_is_the_plain_fp32_path(tmp_path, monkeypatch):
    rows, ck = _run(tmp_path, monkeypatch, "off")
    assert all(math.isfinite(r["kl"]) for r in rows)
    assert all(v.dtype == torch.float32 for v in ck["model_state_dict"].values() if v.is_floating_point())
