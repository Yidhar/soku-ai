"""Engine-verified skill input table: for every character, input each motion (236/623/214/22/421 + B/C)
in a real headless battle against a passive dummy and record which skill action the engine starts.

Action IDs are 500 + 20*slot + 5*card_variant + {0: B, 1: C, 2: air B, 3: air C}, so the result is an
exact per-character map motion -> skill slot, with the trigger button read back from the action ID.
Output: data/skill_inputs.json (consumed by soku_ai.skill_table via `--write-module`).
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai.env import HeadlessBattleEnv  # noqa: E402

NOOP = (0, 0, 0, 0)
# DIR indices (ego frame): 1=down-back 2=down 3=down-forward 4=back 5=forward
MOTIONS = {"236": (2, 3, 5), "623": (5, 2, 3), "214": (2, 1, 4), "22": (2, 0, 2), "421": (4, 2, 1)}
BUTTONS = {"B": 2, "C": 4}
WORLD = {0: 0, 1: 3, 2: 2, 3: 1, 4: 5, 5: 4}  # mirror ego->world when facing left


def probe_char(char, worker, dummy=0):
    out = {}
    log = []
    with HeadlessBattleEnv("selfplay", worker=worker, p1_char=char, p2_char=dummy, delay=1,
                           p1_hold_durations=(1, 2, 3, 4), p2_hold_durations=(1, 2, 3, 4),
                           p1_v8_macro=True, p2_v8_macro=True) as env:
        _, info = env.reset()
        f = info["critic"]

        def step(a):
            nonlocal f, info
            _, _, term, trunc, info = env.step((a, NOOP))
            f = info["critic"]
            if term or trunc:
                raise RuntimeError("match ended during probe")
            return f

        def wait_idle(limit=900):
            calm = 0
            for _ in range(limit):
                me = step(NOOP).players[0]
                ok = info["active_match_state"] and me.action == 0 and me.y == 0 and 400 <= me.spirit <= 1000
                calm = calm + 1 if ok else 0
                if calm >= 12:
                    return True
            return False

        # The round intro lets fighters walk but ignores attacks: wait until a 5A actually comes out.
        for k in range(1500):
            if 300 <= step((0, 1 if k % 8 == 0 else 0, 0, 0)).players[0].action < 400 and info["active_match_state"]:
                break
        else:
            raise RuntimeError("attacks never accepted")

        for name, seq in MOTIONS.items():
            for bname, bit in BUTTONS.items():
                skill = other = None
                for _attempt in range(3):
                    if not wait_idle():
                        break
                    face = f.players[0].face
                    dirs = [d if face >= 0 else WORLD[d] for d in seq]
                    acts = []
                    for j, d in enumerate(dirs):
                        acts.append(step((d, bit if j == len(dirs) - 1 else 0, 0, 0)).players[0].action)
                    for _ in range(24):
                        acts.append(step(NOOP).players[0].action)
                    skill = next((a for a in acts if 500 <= a < 600), None)
                    other = next((a for a in acts if a >= 300), None)
                    if skill is not None or other is not None:
                        break  # the engine reacted: either the skill or a plain attack (no such skill)
                out[f"{name}{bname}"] = skill
                log.append(f"{name}{bname}: skill={skill} first_attack={other}")
    return char, out, log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chars", default=",".join(map(str, range(20))))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--worker-offset", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "data" / "skill_inputs.json"))
    a = p.parse_args()
    chars = [int(c) for c in a.chars.split(",")]
    results = {}

    def run(slot):
        res = []
        for c in chars[slot::a.workers]:
            for attempt in range(3):
                try:
                    res.append(probe_char(c, slot + a.worker_offset))
                    break
                except Exception as exc:  # noqa: BLE001 - retry transient launches
                    print(f"char {c} attempt {attempt + 1} failed: {exc!r}", flush=True)
        return res

    with ThreadPoolExecutor(a.workers) as pool:
        for batch in pool.map(run, range(a.workers)):
            for c, out, log in batch:
                results[str(c)] = out
                print(f"char {c}: " + " | ".join(log), flush=True)
    Path(a.out).write_text(json.dumps(results, indent=1, sort_keys=True), encoding="utf8")
    print(f"wrote {a.out} ({len(results)} characters)")


if __name__ == "__main__":
    main()
