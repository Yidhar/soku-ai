"""Build a global, strictly zero-PID-overlap train/val/drop split manifest for V14 BC.

Partitions all non-zero player PIDs into strictly disjoint `train_pids` and `val_pids`
via low-cut player-graph community expansion so:
  - `(Train, Train)` -> `"train"`
  - `(Val, Val)`     -> `"val"`
  - `(Train, Val)` or `(Val, Train)` -> `"drop"` (excluded from BOTH train & val)
  - Single-PID matches follow that PID
  - Both-PID-zero (anonymous) matches follow a deterministic blake2b hash into `anon_val_ids`

Usage:
  python scripts/make_v14_split.py
  python scripts/make_v14_split.py --pro-manifest ... --rated-manifest ... --val-frac 0.04
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ingest_pro_replays import normalize_manifest_row  # noqa: E402
from soku_ai import bc_v14_stream as ST14  # noqa: E402

SCHEMA_VERSION = "split_v14.1"


def _load_manifest_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(normalize_manifest_row(json.loads(ln)))
    rows.sort(key=lambda r: (str(r.get("sha256", "")), str(r["id"])))
    return rows


def _anon_key(r: dict[str, Any]) -> str:
    sha = str(r.get("sha256", "") or "")
    return sha if sha else str(r.get("stem", r.get("id", "")))


def _is_anon_val(key: str, *, val_frac: float, seed: int) -> bool:
    return ST14.match_split_role({"p1_pid": 0, "p2_pid": 0, "stem": key}, val_frac=val_frac, seed=seed) == "val"


def build_zero_overlap_split(
    rows: list[dict[str, Any]],
    *,
    val_frac: float = 0.04,
    seed: int = 14,
    max_drop_frac: float = 0.20,
) -> dict[str, Any]:
    """Compute a strictly zero-PID-overlap split manifest across `rows`."""
    # Aggregate match counts by (p1_pid, p2_pid)
    adj: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    self_cnt: dict[int, int] = defaultdict(int)
    single_cnt: dict[int, int] = defaultdict(int)
    deg: dict[int, int] = defaultdict(int)
    all_pids_set: set[int] = set()
    two_pid_total = 0
    single_pid_total = 0
    anon_rows: list[dict[str, Any]] = []

    for r in rows:
        p1 = int(r.get("p1_pid", 0) or 0)
        p2 = int(r.get("p2_pid", 0) or 0)
        if p1 != 0 and p2 != 0:
            all_pids_set.add(p1)
            all_pids_set.add(p2)
            two_pid_total += 1
            if p1 == p2:
                self_cnt[p1] += 1
            else:
                adj[p1][p2] += 1
                adj[p2][p1] += 1
                deg[p1] += 1
                deg[p2] += 1
        elif p1 != 0 or p2 != 0:
            pid = p1 if p1 != 0 else p2
            all_pids_set.add(pid)
            single_pid_total += 1
            single_cnt[pid] += 1
        else:
            anon_rows.append(r)

    all_pids = sorted(all_pids_set)
    pid_match_total = two_pid_total + single_pid_total
    target_pid_val = int(round(float(val_frac) * pid_match_total))

    # Connected components for zero-cut small component packing
    seen: set[int] = set()
    small_comps: list[tuple[int, list[int]]] = []
    for p in all_pids:
        if p in seen:
            continue
        comp: list[int] = []
        q = deque([p])
        seen.add(p)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj.get(u, ()):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        # Count internal matches if whole component enters val
        comp_matches = sum(self_cnt[u] + single_cnt[u] for u in comp) + sum(deg[u] for u in comp) // 2
        if comp_matches <= max(50, target_pid_val // 4):
            small_comps.append((comp_matches, comp))

    # Score candidate seeds for cohesive local cluster growth
    # Prefer nodes with multiple neighbors that have low-to-moderate degree
    node_seed_score: list[tuple[float, int]] = []
    for u in all_pids:
        du = deg[u]
        if du < 2:
            continue
        nbrs = adj[u]
        nbr_sum = sum(deg[v] for v in nbrs)
        score = (du + self_cnt[u] + single_cnt[u]) / max(float(nbr_sum), 1.0)
        node_seed_score.append((score, u))
    node_seed_score.sort(reverse=True)
    top_seeds = [u for _, u in node_seed_score[: min(4000, len(node_seed_score))]]

    def _run_trial(trial_seed: int) -> tuple[set[int], int, int]:
        rng = np.random.default_rng(trial_seed)
        val_pids: set[int] = set()
        cut: dict[int, int] = defaultdict(int)
        val_m = 0
        drop_m = 0

        # Pack some small disconnected components first (zero cut edges), up to ~35% of budget
        if small_comps:
            order = rng.permutation(len(small_comps))
            for idx in order:
                cm, comp = small_comps[int(idx)]
                if val_m + cm <= int(0.35 * target_pid_val):
                    for u in comp:
                        val_pids.add(u)
                    val_m += cm

        def _add_node(u: int) -> None:
            nonlocal val_m, drop_m
            if u in val_pids:
                return
            cu = cut.get(u, 0)
            du = deg[u]
            val_pids.add(u)
            val_m += self_cnt[u] + single_cnt[u] + cu
            drop_m += du - 2 * cu
            for v, w in adj.get(u, {}).items():
                if v not in val_pids:
                    cut[v] += w

        seed_cursor = int(rng.integers(0, max(1, len(top_seeds)))) if top_seeds else 0
        seed_pool = top_seeds if top_seeds else all_pids
        unassigned_idx = 0
        shuffled_all = [all_pids[int(i)] for i in rng.permutation(len(all_pids))] if all_pids else []

        heap: list[tuple[float, int, int, int]] = []  # (-gain_ratio, -cut_u, uid_tie, u)
        step_tie = 0

        def _push_nbrs(u: int) -> None:
            nonlocal step_tie
            for v in adj.get(u, {}):
                if v in val_pids:
                    continue
                cv = cut[v]
                dv = deg[v]
                gain_v = self_cnt[v] + single_cnt[v] + cv
                delta_drop = dv - 2 * cv
                # Low-cut objective: maximize val_gained - 0.85 * delta_drop, normalized by total incident cost
                cost = max(1, dv - cv + self_cnt[v] + single_cnt[v])
                ratio = (cv + self_cnt[v] + single_cnt[v]) / float(cost)
                # Slightly penalize huge deltas so we absorb tight pockets cleanly
                eff = ratio - 0.15 * (max(0, delta_drop) / max(1, gain_v + dv))
                step_tie += 1
                heapq.heappush(heap, (-eff, -cv, step_tie, v))

        for p in list(val_pids):
            _push_nbrs(p)

        while val_m < target_pid_val and len(val_pids) < len(all_pids):
            picked: int | None = None
            while heap:
                neg_eff, neg_cv, _, cand = heapq.heappop(heap)
                if cand in val_pids:
                    continue
                if -neg_cv != cut[cand]:
                    continue
                # If best frontier vertex only captures < 18% of its edges inside val, jump to a fresh local pocket
                if (-neg_eff) < 0.18 and len(val_pids) < int(0.8 * len(all_pids)):
                    picked = None
                    break
                picked = cand
                break

            if picked is None:
                # Seed a new cohesive vertex not yet in val_pids
                found_seed: int | None = None
                for _ in range(min(len(seed_pool), 500)):
                    cand = seed_pool[seed_cursor % len(seed_pool)]
                    seed_cursor += 1
                    if cand not in val_pids and (deg[cand] + self_cnt[cand] + single_cnt[cand]) <= max(30, target_pid_val - val_m + 50):
                        found_seed = cand
                        break
                if found_seed is None:
                    while unassigned_idx < len(shuffled_all) and shuffled_all[unassigned_idx] in val_pids:
                        unassigned_idx += 1
                    if unassigned_idx >= len(shuffled_all):
                        break
                    found_seed = shuffled_all[unassigned_idx]
                picked = found_seed

            _add_node(picked)
            _push_nbrs(picked)

        return val_pids, val_m, drop_m

    def _eval_split(val_pids_cand: set[int]) -> tuple[dict[str, Any], frozenset[str]]:
        anon_val_keys: set[str] = set()
        anon_val_all_ids: set[str] = set()
        for r in anon_rows:
            k = _anon_key(r)
            if _is_anon_val(k, val_frac=val_frac, seed=seed):
                anon_val_keys.add(k)
                for ak in (r.get("sha256"), r.get("id"), r.get("stem")):
                    if ak is not None and str(ak) != "":
                        anon_val_all_ids.add(str(ak))
        anon_frozen = frozenset(anon_val_keys)
        anon_all_frozen = frozenset(anon_val_all_ids)

        train_pids_seen: set[int] = set()
        val_pids_seen: set[int] = set()
        counts = {"train": 0, "val": 0, "drop": 0}
        val_chars = [0] * 20
        train_chars = [0] * 20

        for r in rows:
            p1 = int(r.get("p1_pid", 0) or 0)
            p2 = int(r.get("p2_pid", 0) or 0)
            if p1 != 0 and p2 != 0:
                v1, v2 = (p1 in val_pids_cand), (p2 in val_pids_cand)
                if v1 and v2:
                    role = "val"
                    val_pids_seen.update((p1, p2))
                elif (not v1) and (not v2):
                    role = "train"
                    train_pids_seen.update((p1, p2))
                else:
                    role = "drop"
            elif p1 != 0 or p2 != 0:
                pid = p1 if p1 != 0 else p2
                if pid in val_pids_cand:
                    role = "val"
                    val_pids_seen.add(pid)
                else:
                    role = "train"
                    train_pids_seen.add(pid)
            else:
                role = "val" if _anon_key(r) in anon_frozen else "train"

            counts[role] += 1
            for c_key in ("p1_char", "p2_char"):
                ch = int(r.get(c_key, -1))
                if 0 <= ch < 20:
                    if role == "val":
                        val_chars[ch] += 1
                    elif role == "train":
                        train_chars[ch] += 1

        overlap = train_pids_seen & val_pids_seen
        assert len(overlap) == 0, f"PID overlap detected: {len(overlap)}"

        tot = max(1, len(rows))
        stats = {
            "total_matches": len(rows),
            "train_matches": counts["train"],
            "val_matches": counts["val"],
            "drop_matches": counts["drop"],
            "val_frac_actual": round(counts["val"] / tot, 5),
            "drop_frac": round(counts["drop"] / tot, 5),
            "train_pids_count": len(train_pids_seen),
            "val_pids_count": len(val_pids_seen),
            "pid_overlap": len(overlap),
            "val_chars_covered": sum(1 for x in val_chars if x > 0),
            "min_val_char_sides": min(val_chars) if val_chars else 0,
            "val_char_counts": {str(i): val_chars[i] for i in range(20)},
            "train_char_counts": {str(i): train_chars[i] for i in range(20)},
        }
        return stats, anon_all_frozen

    best_score: tuple[float, int, float] | None = None
    best_result: tuple[set[int], dict[str, Any], frozenset[str]] | None = None

    for t in range(8):
        cand_val_pids, _, _ = _run_trial(int(seed) + 101 * t)
        stats, anon_frozen = _eval_split(cand_val_pids)
        lo_ok = 0.70 * val_frac <= stats["val_frac_actual"] <= 1.45 * max(val_frac, 0.01)
        cov_pen = 0 if stats["val_chars_covered"] == 20 else (20 - stats["val_chars_covered"])
        key = (
            0.0 if lo_ok else 1.0,
            cov_pen,
            float(stats["drop_frac"]),
        )
        if best_score is None or key < best_score:
            best_score = key
            best_result = (cand_val_pids, stats, anon_frozen)

    assert best_result is not None
    val_pids_final, stats_final, anon_final = best_result

    if float(stats_final["drop_frac"]) > float(max_drop_frac):
        raise RuntimeError(
            f"drop_frac={stats_final['drop_frac']:.4f} exceeds max_drop_frac={max_drop_frac:.4f}; "
            f"stats={json.dumps(stats_final)}"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "target_val_frac": float(val_frac),
        "val_pids": sorted(int(p) for p in val_pids_final),
        "anon_val_ids": sorted(str(k) for k in anon_final),
        "stats": stats_final,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pro-manifest", type=Path, default=Path(r"D:\thsoku\soku-ai\data\replays_pro\manifest.jsonl"))
    p.add_argument("--rated-manifest", type=Path, default=Path(r"D:\thsoku\soku-ai\data\replays\manifest.jsonl"))
    p.add_argument("--out", type=Path, default=ROOT / "data" / "split_manifest_v14.json")
    p.add_argument("--val-frac", type=float, default=0.04)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--max-drop-frac", type=float, default=0.20)
    a = p.parse_args(argv)

    rows = _load_manifest_rows(a.pro_manifest)
    if a.rated_manifest is not None and a.rated_manifest.is_file():
        rows.extend(_load_manifest_rows(a.rated_manifest))

    manifest = build_zero_overlap_split(
        rows, val_frac=a.val_frac, seed=a.seed, max_drop_frac=a.max_drop_frac,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(a.out), **manifest["stats"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
