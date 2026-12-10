"""Behaviour statistics of one player over recorded matches (meant for the script-AI side).

  python scripts/script_ai_stats.py data/recorded/scriptai_youmu [more dirs or .npz files] [--side 1] [--json out.json]
  python scripts/script_ai_stats.py --live-since "2026-12-10 01:50"        # the matches against the genuine tool

Per match and in total: result, rounds, attack starts per minute (entering an action id >= 300), blocks (entering a
guard state 150..179), card uses, openings (combos) with their average damage, and signs of a broken player (share
of fight time without any input, longest such stretch, share of time in a corner, standing still).
`--first-round` restricts everything to the first round (the genuine tool stops sending input after the first KO).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai.env import project_root  # noqa: E402
from soku_ai.replay_ingest import load  # noqa: E402

EMPTY = 65535


def match_stats(frames, side, first_round=False):
    out = dict(frames=len(frames), fight_frames=0, attacks=0, blocks=0, hits_taken=0, card_uses=0, openings=0,
               opening_damage=0, max_combo=0, no_input=0, longest_no_input=0, corner=0, idle_stand=0,
               airborne=0, distance=0.0, melee=0, bullets=0, skills=0, spells=0, rounds_played=0, rounds_won=0,
               won=0, damage_dealt=0, damage_taken=0)
    last = frames[-1]
    wins = (last.p1_wins, last.p2_wins)
    out["rounds_won"], out["rounds_played"] = wins[side], wins[0] + wins[1]
    out["won"] = int(wins[side] > wins[1 - side])
    combo, streak = 0, 0
    prev = None
    if first_round:
        decided = next((f for f in frames if f.p1_wins or f.p2_wins), last)
        out["rounds_won"], out["rounds_played"] = (decided.p1_wins, decided.p2_wins)[side], 1
        out["won"] = out["rounds_won"]
    for f in frames:
        if first_round and (f.p1_wins or f.p2_wins):
            break
        me, en = f.players[side], f.players[1 - side]
        if prev is not None and prev.seq + 1 == f.seq:
            pm, pe = prev.players[side], prev.players[1 - side]
            if f.match_state == 2:
                out["fight_frames"] += 1
                if me.action >= 300 and me.action != pm.action:
                    out["attacks"] += 1
                    a = me.action
                    out["melee" if a < 400 else "bullets" if a < 500 else "skills" if a < 600 else "spells"] += 1
                restarted = me.action != pm.action or (
                    (me.sequence, me.pose, me.sub) == (0, 0, 0) and (pm.sequence, pm.pose, pm.sub) != (0, 0, 0))
                if 150 <= me.action < 180 and restarted:
                    out["blocks"] += 1
                if 50 <= me.action < 150 and restarted and me.hp < pm.hp:
                    out["hits_taken"] += 1
                n_prev = sum(c != EMPTY for c in pm.cards)
                n_cur = sum(c != EMPTY for c in me.cards)
                if n_prev and n_cur < n_prev and tuple(me.cards[:n_cur]) == tuple(pm.cards[n_prev - n_cur:n_prev]):
                    out["card_uses"] += 1
                if me.hits != pm.hits and me.hits > 0:
                    if me.hits == 1 or me.hits < pm.hits or pm.hits == 0:      # a new combo: bank the old one
                        out["opening_damage"] += combo
                        out["openings"] += 1
                        combo = 0
                    combo = me.damage
                    out["max_combo"] = max(out["max_combo"], me.damage)
                if en.hp < pe.hp:
                    out["damage_dealt"] += pe.hp - en.hp
                if me.hp < pm.hp:
                    out["damage_taken"] += pm.hp - me.hp
                quiet = (me.kx, me.ky, me.buttons) == (0, 0, 0)
                out["no_input"] += quiet
                streak = streak + 1 if quiet else 0
                out["longest_no_input"] = max(out["longest_no_input"], streak)
                out["corner"] += me.x <= 60 or me.x >= 1220
                out["idle_stand"] += me.action == 0
                out["airborne"] += me.y > 0
                out["distance"] += abs(me.x - en.x)
        prev = f
    out["opening_damage"] += combo
    return out


def summarise(rows):
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    tot = {k: sum(r[k] for r in rows) for k in keys}
    tot["longest_no_input"] = max(r["longest_no_input"] for r in rows)
    tot["max_combo"] = max(r["max_combo"] for r in rows)
    return tot


def derived(t):
    minutes = max(t["fight_frames"], 1) / 3600
    n = max(t["fight_frames"], 1)
    return dict(
        matches_won=t["won"], rounds=f'{t["rounds_won"]}/{t["rounds_played"]}',
        fight_minutes=round(minutes, 2),
        attacks_per_min=round(t["attacks"] / minutes, 1),
        melee_per_min=round(t["melee"] / minutes, 1), bullets_per_min=round(t["bullets"] / minutes, 1),
        skills_per_min=round(t["skills"] / minutes, 1), spells_per_min=round(t["spells"] / minutes, 2),
        blocks=t["blocks"], blocks_per_min=round(t["blocks"] / minutes, 1),
        hits_taken_per_min=round(t["hits_taken"] / minutes, 1),
        block_rate=round(t["blocks"] / max(t["blocks"] + t["hits_taken"], 1), 3),
        card_uses=t["card_uses"], card_uses_per_min=round(t["card_uses"] / minutes, 2),
        openings=t["openings"], openings_per_min=round(t["openings"] / minutes, 2),
        avg_damage_per_opening=round(t["opening_damage"] / max(t["openings"], 1)),
        max_combo=t["max_combo"],
        damage_dealt_per_min=round(t["damage_dealt"] / minutes), damage_taken_per_min=round(t["damage_taken"] / minutes),
        no_input_share=round(t["no_input"] / n, 3), longest_no_input_frames=t["longest_no_input"],
        corner_share=round(t["corner"] / n, 3), standing_still_share=round(t["idle_stand"] / n, 3),
        airborne_share=round(t["airborne"] / n, 3), mean_distance=round(t["distance"] / n),
    )


def collect(paths, live_since):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            index = p / "index.jsonl"
            if index.is_file():
                names = [json.loads(line)["shard"] for line in index.read_text(encoding="utf8").splitlines() if line]
                files += [p / n for n in dict.fromkeys(names)]
            else:
                files += sorted(p.glob("*.npz"))
        else:
            files.append(p)
    if live_since:
        live = project_root() / "data" / "live_shards"
        for line in (live / "index.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row.get("played_at", "") >= live_since:
                files.append(live / row["shard"])
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--live-since", default=None, help="add data/live_shards rows with played_at >= this")
    ap.add_argument("--side", type=int, default=1, choices=(0, 1))
    ap.add_argument("--first-round", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    files = collect(a.paths, a.live_since)
    if not files:
        ap.error("no matches")
    rows = []
    for path in files:
        frames, _, _ = load(path)
        s = match_stats(frames, a.side, a.first_round)
        s["file"] = path.name
        s["chars"] = [p.character for p in frames[0].players]
        rows.append(s)
        d = derived(s)
        print(f'{path.name:24s} chars {s["chars"]} rounds {d["rounds"]} atk/min {d["attacks_per_min"]:5.1f} '
              f'blocks {d["blocks"]:3d} cards {d["card_uses"]:2d} openings {d["openings"]:2d} '
              f'dmg/opening {d["avg_damage_per_opening"]:5d} no-input {d["no_input_share"]:.2f} '
              f'(longest {d["longest_no_input_frames"]}) corner {d["corner_share"]:.2f}')
    total = derived(summarise(rows))
    print(json.dumps(total, indent=1))
    if a.json:
        a.json.write_text(json.dumps(dict(total=total, matches=[dict(derived(r), file=r["file"], chars=r["chars"])
                                                              for r in rows]), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
