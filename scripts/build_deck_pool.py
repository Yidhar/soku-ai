"""Build a wide per-character deck pool from the replay corpus, for training opponents.

The four tournament decks per character (data/pro_decks_v1.json) come from one to four players each and leave a
quarter of the commonly carried spell cards unseen. This pool keeps every distinct 20-card deck of a player with
Elo >= --min-elo, weighted by the number of distinct sets (player sessions) that used it, so that a deck that many
people play is drawn more often and one marathon session does not dominate.

  python scripts/build_deck_pool.py            -> data/deck_pool_v1.json
Format: {"<char>": [{"cards": [20 ints], "weight": w, "sets": n, "mean_elo": e}, ...]}"""
import argparse, collections, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument("--min-elo", type=float, default=1500); p.add_argument("--max-decks", type=int, default=60)
p.add_argument("--out", type=Path, default=ROOT / "data" / "deck_pool_v1.json"); a = p.parse_args()
rows = [json.loads(l) for l in (ROOT / "data/replays/manifest.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
agg = collections.defaultdict(lambda: collections.defaultdict(lambda: {"sets": set(), "elo": []}))
for r in rows:
    for prefix in ("server", "client"):
        cards, elo = r.get(prefix + "Cards"), float(r.get(prefix + "UserElo") or 0)
        if not isinstance(cards, list) or len(cards) != 20 or elo < a.min_elo: continue
        if max(collections.Counter(cards).values()) > 4: continue
        e = agg[int(r[prefix + "Character"])][tuple(sorted(int(c) for c in cards))]
        e["sets"].add(r.get("setId") or r["id"]); e["elo"].append(elo)
out = {}
for c in range(20):
    decks = sorted(agg[c].items(), key=lambda kv: (-len(kv[1]["sets"]), -sum(kv[1]["elo"]) / len(kv[1]["elo"])))[: a.max_decks]
    out[str(c)] = [dict(cards=list(k), sets=len(v["sets"]), mean_elo=round(sum(v["elo"]) / len(v["elo"]), 1), weight=round(math.sqrt(len(v["sets"])), 3)) for k, v in decks]
a.out.write_text(json.dumps(out, indent=1), encoding="utf8")
print({c: len(v) for c, v in out.items()})
