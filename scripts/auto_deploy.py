"""Keep a live roster directory on the newest validated checkpoint of a running PPO run.

Watches `<run-dir>/validation_<step>.json` and deploys the snapshot of the validation with the best
strength score so far (Wilson-LCB composite, the same number best.pt is ranked by) to
`<model-dir>/char_<id>.pt`, then updates the manifest entry. A `run_agent.py --model-dir ...` process
picks the new file up at the start of its next match (RosterRouter hot reload), so the online agent
never needs a restart.

`--require-gate` deploys only validations that also passed the style gate (i.e. best.pt candidates).
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def best_validation(run_dir: Path, require_gate: bool, min_score: float = None):
    """(score, step, snapshot_path) of the strongest validated snapshot that still exists, else None.
    With `min_score`, only validations that beat it count (the score of the model currently live)."""
    best = None
    for vf in run_dir.glob("validation_*.json"):
        try:
            step = int(vf.stem.split("_")[1])
            val = json.loads(vf.read_text(encoding="utf8"))
        except (ValueError, OSError):
            continue
        gate = val.get("best_gate") or {}
        if "score" not in gate or (require_gate and not gate.get("passed")):
            continue
        if val.get("alarms"):
            continue  # never ship a validation that raised a collapse alarm
        if min_score is not None and float(gate["score"]) <= min_score:
            continue
        snap = run_dir / f"snapshot_{step:012}.pt"
        if not snap.is_file():
            continue
        cand = (float(gate["score"]), step, snap, val)
        if best is None or cand[:2] > best[:2]:
            best = cand
    return best


def deploy(snap: Path, model_dir: Path, char: int, tag: dict):
    target = model_dir / f"char_{char}.pt"
    tmp = model_dir / f".char_{char}.deploy.tmp"
    shutil.copyfile(snap, tmp)
    for attempt in range(20):  # the agent may have the old file open for a moment
        try:
            os.replace(tmp, target)
            break
        except PermissionError:
            time.sleep(0.5)
    else:
        tmp.unlink(missing_ok=True)
        raise PermissionError(f"could not replace {target}")
    mpath = model_dir / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf8")) if mpath.exists() else {"models": {}}
    entry = dict(manifest.setdefault("models", {}).get(str(char), {}))
    entry.update(checkpoint=target.name, temperature=1.0, btn_temperature=1.0, btn_floor=0.0,
                 guard_gate=0.0, far_a_floor=0.0, **tag)
    for stale in ("zero_shot_lunatic_bo3", "zero_shot_lunatic_rate", "zero_shot_hp_diff"):
        entry.pop(stale, None)
    manifest["models"][str(char)] = entry
    mtmp = model_dir / ".manifest.deploy.tmp"
    mtmp.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    os.replace(mtmp, mpath)
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--char", type=int, required=True, choices=range(20))
    p.add_argument("--model-dir", type=Path, default=ROOT / "data" / "roster_models")
    p.add_argument("--interval", type=float, default=30.0)
    p.add_argument("--require-gate", action="store_true")
    p.add_argument("--once", action="store_true", help="deploy the current best validation and exit")
    p.add_argument("--min-score", type=float, default=None,
                   help="deploy only validations scoring above this (the live model's score on the same task)")
    a = p.parse_args()
    run_dir, model_dir = a.run_dir.resolve(), a.model_dir.resolve()
    deployed = None
    while True:
        best = best_validation(run_dir, a.require_gate, a.min_score)
        if best is not None and (deployed is None or best[:2] > deployed):
            score, step, snap, val = best
            neu, com = val.get("neural") or {}, val.get("com_script") or val.get("com_lunatic") or {}
            tag = dict(
                tier="ppo_live", source_tag=f"{run_dir.name}@{step}", validation_score=round(score, 4),
                validation_neural=f"{neu.get('bo3_wins')}/{neu.get('total')}",
                validation_com=f"{com.get('bo3_wins')}/{com.get('total')}",
                gate_passed=bool((val.get("best_gate") or {}).get("passed")),
            )
            target = deploy(snap, model_dir, a.char, tag)
            deployed = (score, step)
            print(f"[deploy] {snap.name} -> {target} score={score:.3f} neural={tag['validation_neural']} "
                  f"com={tag['validation_com']} gate_passed={tag['gate_passed']}", flush=True)
        if a.once:
            return 0 if deployed else 1
        time.sleep(a.interval)


if __name__ == "__main__":
    raise SystemExit(main())
