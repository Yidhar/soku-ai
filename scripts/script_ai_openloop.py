"""Open-loop fidelity check of the script-AI port against matches the genuine th123_ai tool played.

The recorded frames of such a match are fed to the port one by one (the port does not control anything), and the
keys it wants to send are compared with the keys the tool actually sent, which the replay recorded. Randomness and
the tool's own timing make exact agreement impossible, but a faithful port tracks the tool most of the time.

  python scripts/script_ai_openloop.py --live-since "2026-12-10 01:50" [--side 1] [--seeds 3] [--no-buttons 4]
  python scripts/script_ai_openloop.py path/to/match.npz --script third_party/th123ai/script/05_youmu_main.ai

Per match and round: share of fight frames on which the port's keys equal the tool's (the tool's keys reach the
game 0 or 1 frame later than the port's would, both count), the same on frames where either presses something,
and how often each of them sends nothing at all.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai.env import project_root  # noqa: E402
from soku_ai.replay_ingest import load  # noqa: E402
from soku_ai.script_ai import ScriptAI, ScriptError, default_script  # noqa: E402


def compare(frames, side, script, seeds, **options):
    real = [(f.players[side].kx, f.players[side].ky, f.players[side].buttons) for f in frames]
    rounds = defaultdict(Counter)
    errors = []
    for seed in range(seeds):
        ai = ScriptAI(script or default_script(frames[0].players[side].character), side, seed=seed, **options)
        port = []
        try:
            for f in frames:
                port.append(ai.step(f))
        except ScriptError as exc:
            errors.append(f"frame {len(port)}: {str(exc).splitlines()[0]}")
        for i in range(len(port) - 2):
            f = frames[i]
            if f.match_state != 2:
                continue
            c = rounds[f.current_round]
            same = port[i] in (real[i + 1], real[i + 2])
            active = port[i] != (0, 0, 0) or real[i + 1] != (0, 0, 0)
            c["n"] += 1
            c["same"] += same
            c["active"] += active
            c["active_same"] += active and same
            c["port_idle"] += port[i] == (0, 0, 0)
            c["tool_idle"] += real[i + 1] == (0, 0, 0)
    return rounds, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--live-since", default=None, help="add data/live_shards rows with played_at >= this")
    ap.add_argument("--side", type=int, default=1, choices=(0, 1), help="the side the tool played")
    ap.add_argument("--script", type=Path, default=None, help="default: the tool's script for that character")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-buttons", type=int, default=0, help="button bits that never reached the game (4 = C)")
    ap.add_argument("--stage", type=int, default=0)
    a = ap.parse_args()
    files = list(a.paths)
    if a.live_since:
        live = project_root() / "data" / "live_shards"
        for line in (live / "index.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row.get("played_at", "") >= a.live_since:
                files.append(live / row["shard"])
    if not files:
        ap.error("no matches")
    total = defaultdict(Counter)
    for path in files:
        frames, _, _ = load(path)
        rounds, errors = compare(frames, a.side, a.script, a.seeds, button_mask=a.no_buttons, stage_number=a.stage)
        print(f"{path.name}  characters {[p.character for p in frames[0].players]}  frames {len(frames)}")
        for r, c in sorted(rounds.items()):
            n = max(c["n"], 1)
            total["first round" if r == 0 else "later rounds"].update(c)
            print(f"   round {r + 1}: agree {c['same'] / n:.3f}  on active frames {c['active_same'] / max(c['active'], 1):.3f}"
                  f"  sends nothing: tool {c['tool_idle'] / n:.2f} port {c['port_idle'] / n:.2f}  ({c['n'] // a.seeds} frames)")
        for e in errors:
            print("   SCRIPT ERROR", e)
    for name, c in total.items():
        n = max(c["n"], 1)
        print(f"{name}: agree {c['same'] / n:.3f}  on active frames {c['active_same'] / max(c['active'], 1):.3f}"
              f"  sends nothing: tool {c['tool_idle'] / n:.2f} port {c['port_idle'] / n:.2f}")


if __name__ == "__main__":
    main()
