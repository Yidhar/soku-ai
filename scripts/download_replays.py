"""Polite, single-threaded, ELO-stratified replay downloader for sokureplays.delthas.fr.

Rules implemented:
- Strictly sequential (concurrency = 1) with polite sleep between every HTTP request (default 0.8s).
- Covers all 20 Hisoutensoku characters (0..19) with minimum quota per character,
  plus boosted coverage (including mirror matches) for the Phase 1 MVP character (default: Reimu = 0).
- Stratified ELO mix: high-ELO (`order=best`) + recent ranked (`order=last`, ELO-filtered)
  so downstream ELO-conditioned BC gets both top-tier play and broader skill coverage.
- Strict quality & diversity filters:
  * Rejects `mountainVaporBug == True` and `unranked == True`
  * Rejects incomplete/disconnected games (`max(serverRounds, clientRounds) < 2`)
  * Caps games per `setId` (default max 2) to maximize player & matchup diversity
- Saves `.rep` files atomically under `data/replays/raw/` plus `manifest.jsonl` and `summary.json`.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

BASE_URL = "https://sokureplaysback.delthas.fr"
USER_AGENT = "soku-ai-research/0.1 (polite sequential sample; concurrency=1)"

CHARACTERS: dict[int, str] = {
    0: "reimu",
    1: "marisa",
    2: "sakuya",
    3: "alice",
    4: "patchouli",
    5: "youmu",
    6: "remilia",
    7: "yuyuko",
    8: "yukari",
    9: "suika",
    10: "reisen",
    11: "aya",
    12: "komachi",
    13: "iku",
    14: "tenshi",
    15: "sanae",
    16: "cirno",
    17: "meiling",
    18: "utsuho",
    19: "suwako",
}


class PoliteClient:
    def __init__(self, delay_sec: float = 0.8, timeout_sec: float = 20.0) -> None:
        self.delay_sec = delay_sec
        self.timeout_sec = timeout_sec
        self._last_req = 0.0
        self.request_count = 0

    def _sleep_polite(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_req
        if self._last_req > 0 and elapsed < self.delay_sec:
            time.sleep(self.delay_sec - elapsed)
        self._last_req = time.monotonic()

    def get_bytes(self, path_and_query: str, max_retries: int = 6) -> bytes:
        url = f"{BASE_URL}{path_and_query}"
        for attempt in range(max_retries):
            self._sleep_polite()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                self.request_count += 1
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    return resp.read()
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    wait = min(30.0, 5.0 * (2**attempt))
                    print(f"[WARN] HTTP 429 on {url}, backing off {wait:.1f}s...", flush=True)
                    time.sleep(wait)
                    continue
                if 500 <= e.code < 600 and attempt + 1 < max_retries:
                    wait = 2.0 * (2**attempt)
                    print(f"[WARN] HTTP {e.code} on {url}, retrying in {wait:.1f}s...", flush=True)
                    time.sleep(wait)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt + 1 < max_retries:
                    wait = min(60.0, 2.0 * (2**attempt))
                    print(f"[WARN] Network error on {url} ({e}), retrying in {wait:.1f}s...", flush=True)
                    time.sleep(wait)
                    continue
                raise
        raise RuntimeError(f"Exhausted retries for {url}")

    def get_replays(
        self, *, order: str, char1: int, char2: int = -1, offset: int = 0, limit: int = 40
    ) -> list[dict[str, Any]]:
        qs = urllib.parse.urlencode(
            {"order": order, "char1": str(char1), "char2": str(char2), "offset": str(offset), "limit": str(limit)}
        )
        raw = self.get_bytes(f"/replays?{qs}")
        data = json.loads(raw.decode("utf-8"))
        return list(data.get("replays") or [])


def is_valid_replay(r: dict[str, Any], *, min_elo: float = 0.0) -> bool:
    if r.get("mountainVaporBug"):
        return False
    if r.get("unranked"):
        return False
    c1 = r.get("serverCharacter")
    c2 = r.get("clientCharacter")
    if c1 not in CHARACTERS or c2 not in CHARACTERS:
        return False
    r1 = int(r.get("serverRounds") or 0)
    r2 = int(r.get("clientRounds") or 0)
    if max(r1, r2) < 2:
        return False
    e1 = float(r.get("serverUserElo") or 0.0)
    e2 = float(r.get("clientUserElo") or 0.0)
    if e1 <= 0.0 or e2 <= 0.0:
        return False
    if (e1 + e2) * 0.5 < min_elo:
        return False
    return True


def select_replays(
    client: PoliteClient,
    *,
    best_per_char: int,
    recent_per_char: int,
    mvp_char: int,
    mvp_best_target: int,
    mvp_recent_target: int,
    mvp_mirrors: int,
    max_per_set: int,
    min_recent_elo: float,
    min_best_elo: float = 1600.0,
    max_pages: int = 2,
    focus_chars: set[int] | None = None,
    focus_best_target: int | None = None,
    existing_records: list[dict[str, Any]] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    selected: dict[int, tuple[str, dict[str, Any]]] = {}
    set_counts: collections.Counter[int] = collections.Counter()
    pair_counts: collections.Counter[tuple[int, int]] = collections.Counter()
    tier_char_counts: dict[str, collections.Counter[int]] = {
        "best": collections.Counter(),
        "recent": collections.Counter(),
    }
    focus_set = focus_chars or set()

    for rec in existing_records or []:
        rid = int(rec["id"])
        tier = str(rec.get("tier") or "best")
        if tier not in tier_char_counts:
            tier = "best"
        sid = int(rec.get("setId") or 0)
        c1, c2 = int(rec["serverCharacter"]), int(rec["clientCharacter"])
        selected[rid] = (tier, rec)
        if sid:
            set_counts[sid] += 1
        pair = (min(c1, c2), max(c1, c2))
        pair_counts[pair] += 1
        tier_char_counts[tier][c1] += 1
        if c2 != c1:
            tier_char_counts[tier][c2] += 1

    def target_for(tier: str, cid: int) -> int:
        if cid == mvp_char:
            return mvp_best_target if tier == "best" else mvp_recent_target
        if tier == "best" and cid in focus_set and focus_best_target is not None:
            return focus_best_target
        return best_per_char if tier == "best" else recent_per_char

    def try_add(tier: str, r: dict[str, Any]) -> bool:
        rid = int(r["id"])
        if rid in selected:
            return False
        sid = int(r.get("setId") or 0)
        if sid and set_counts[sid] >= max_per_set:
            return False
        c1, c2 = int(r["serverCharacter"]), int(r["clientCharacter"])
        selected[rid] = (tier, r)
        if sid:
            set_counts[sid] += 1
        pair = (min(c1, c2), max(c1, c2))
        pair_counts[pair] += 1
        tier_char_counts[tier][c1] += 1
        if c2 != c1:
            tier_char_counts[tier][c2] += 1
        return True

    # Step 0: Seed high-ELO mirrors for the MVP character (e.g. Reimu vs Reimu)
    if mvp_mirrors > 0:
        print(f"\n=== Phase [mvp_mirror] ({CHARACTERS[mvp_char]} mirror, target={mvp_mirrors}) ===", flush=True)
        try:
            batch = client.get_replays(order="best", char1=mvp_char, char2=mvp_char, offset=0, limit=40)
        except Exception as e:
            print(f"  [WARN] mirror listing unavailable ({e}); skipping mirror seeding", flush=True)
            batch = []
        added_mirrors = 0
        for r in batch:
            if added_mirrors >= mvp_mirrors:
                break
            if is_valid_replay(r, min_elo=1600.0) and try_add("best", r):
                added_mirrors += 1
        print(f"  seeded {added_mirrors} high-ELO {CHARACTERS[mvp_char]} mirrors", flush=True)

    # Step 1 & 2: High-ELO (`best`) then recent ranked (`last`) across all 20 characters
    for tier, order, min_elo in [("best", "best", min_best_elo), ("recent", "last", min_recent_elo)]:
        print(f"\n=== Phase [{tier}] (order={order}, min_avg_elo={min_elo:.0f}) ===", flush=True)
        char_order = sorted(CHARACTERS.keys(), key=lambda c: (0 if c == mvp_char else (1 if c in focus_set else 2), c))
        for cid in char_order:
            goal = target_for(tier, cid)
            if tier_char_counts[tier][cid] >= goal:
                print(
                    f"  char {cid:2d} ({CHARACTERS[cid]:9s}): {tier_char_counts[tier][cid]:2d}/{goal:2d} (covered via cross-matchups)",
                    flush=True,
                )
                continue
            offset = 0
            pages = 0
            collected_batch: list[dict[str, Any]] = []
            while tier_char_counts[tier][cid] < goal and pages < max_pages:
                try:
                    batch = client.get_replays(order=order, char1=cid, offset=offset, limit=40)
                except Exception as e:
                    # A flaky listing page must not discard every selection made so far.
                    print(f"  [WARN] char {cid} {tier} page offset={offset} unavailable ({e}); keeping what we have", flush=True)
                    break
                if not batch:
                    break
                offset += len(batch)
                pages += 1
                collected_batch.extend(batch)
                candidates = [r for r in batch if is_valid_replay(r, min_elo=min_elo)]

                def score_cand(r: dict[str, Any]) -> tuple[int, int, float]:
                    c1, c2 = int(r["serverCharacter"]), int(r["clientCharacter"])
                    other = c2 if c1 == cid else c1
                    pair = (min(c1, c2), max(c1, c2))
                    other_deficit = max(0, target_for(tier, other) - tier_char_counts[tier][other])
                    avg_elo = (float(r["serverUserElo"]) + float(r["clientUserElo"])) * 0.5
                    return (-int(other_deficit > 0), pair_counts[pair], -avg_elo)

                candidates.sort(key=score_cand)
                for r in candidates:
                    if tier_char_counts[tier][cid] >= goal:
                        break
                    try_add(tier, r)

            # Fallback for recent tier if strict ELO threshold left a rare character short
            if tier == "recent" and tier_char_counts[tier][cid] < goal and collected_batch:
                fallback = [r for r in collected_batch if is_valid_replay(r, min_elo=1100.0)]
                fallback.sort(
                    key=lambda r: -(float(r["serverUserElo"]) + float(r["clientUserElo"])) * 0.5
                )
                for r in fallback:
                    if tier_char_counts[tier][cid] >= goal:
                        break
                    try_add(tier, r)

            print(
                f"  char {cid:2d} ({CHARACTERS[cid]:9s}): {tier_char_counts[tier][cid]:2d}/{goal:2d} "
                f"(total_unique={len(selected)}, api_reqs={client.request_count})",
                flush=True,
            )

    return list(selected.values())


def main() -> int:
    ap = argparse.ArgumentParser(description="Politely download stratified SokuReplays .rep dataset")
    ap.add_argument("--out-dir", type=Path, default=Path(r"D:\thsoku\soku-ai\data\replays"))
    ap.add_argument("--delay", type=float, default=0.8, help="Seconds between sequential HTTP requests")
    ap.add_argument("--best-per-char", type=int, default=6)
    ap.add_argument("--recent-per-char", type=int, default=2)
    ap.add_argument("--mvp-char", type=int, default=0, help="Boosted MVP character ID (0=reimu)")
    ap.add_argument("--mvp-best", type=int, default=14)
    ap.add_argument("--mvp-recent", type=int, default=6)
    ap.add_argument("--mvp-mirrors", type=int, default=4)
    ap.add_argument("--max-per-set", type=int, default=2)
    ap.add_argument("--min-recent-elo", type=float, default=1400.0)
    ap.add_argument("--min-best-elo", type=float, default=1600.0)
    ap.add_argument("--max-pages", type=int, default=2, help="Max API pages (40/page) per character per tier")
    ap.add_argument("--focus-chars", type=str, default="", help="Comma-separated char IDs to boost in best tier")
    ap.add_argument("--focus-best", type=int, default=None, help="Best-tier quota for --focus-chars")
    ap.add_argument("--merge-existing", action="store_true", help="Preserve existing manifest.jsonl records and expand quotas")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    existing_records: list[dict[str, Any]] = []
    manifest_path = out_dir / "manifest.jsonl"
    if args.merge_existing and manifest_path.exists():
        existing_records = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(f"Loaded {len(existing_records)} existing manifest records for merge.", flush=True)

    focus_chars = {int(x) for x in args.focus_chars.split(",") if x.strip()}
    client = PoliteClient(delay_sec=args.delay)

    chosen = select_replays(
        client,
        best_per_char=args.best_per_char,
        recent_per_char=args.recent_per_char,
        mvp_char=args.mvp_char,
        mvp_best_target=args.mvp_best,
        mvp_recent_target=args.mvp_recent,
        mvp_mirrors=args.mvp_mirrors,
        max_per_set=args.max_per_set,
        min_recent_elo=args.min_recent_elo,
        min_best_elo=args.min_best_elo,
        max_pages=args.max_pages,
        focus_chars=focus_chars,
        focus_best_target=args.focus_best,
        existing_records=existing_records,
    )

    print(f"\n=== Downloading {len(chosen)} unique .rep files sequentially (delay={args.delay}s) ===", flush=True)
    manifest_records: list[dict[str, Any]] = []
    downloaded = 0
    skipped = 0
    failed = 0

    for idx, (tier, r) in enumerate(chosen, start=1):
        rid = int(r["id"])
        c1 = int(r["serverCharacter"])
        c2 = int(r["clientCharacter"])
        c1_name = CHARACTERS[c1]
        c2_name = CHARACTERS[c2]
        filename = f"{rid}_{c1_name}_vs_{c2_name}.rep"
        dst = raw_dir / filename

        if dst.exists() and dst.stat().st_size > 256:
            blob = dst.read_bytes()
            skipped += 1
        else:
            try:
                blob = client.get_bytes(f"/download_replay/{rid}")
            except Exception as e:
                print(f"  [{idx}/{len(chosen)}] FAIL id={rid}: {e}", flush=True)
                failed += 1
                continue
            if len(blob) < 256 or blob.lstrip().startswith((b"<!DOCTYPE", b"<html")):
                print(f"  [{idx}/{len(chosen)}] BAD PAYLOAD id={rid} ({len(blob)} bytes)", flush=True)
                failed += 1
                continue
            tmp = dst.with_suffix(".rep.tmp")
            tmp.write_bytes(blob)
            tmp.replace(dst)
            downloaded += 1

        digest = hashlib.sha256(blob).hexdigest()
        manifest_records.append(
            {
                "id": rid,
                "setId": r.get("setId"),
                "tier": tier,
                "file": f"raw/{filename}",
                "bytes": len(blob),
                "sha256": digest,
                "time": r.get("time"),
                "winner": r.get("winner"),
                "serverCharacter": c1,
                "serverCharacterName": c1_name,
                "serverUserElo": round(float(r.get("serverUserElo") or 0.0), 2),
                "serverUserLeague": r.get("serverUserLeague"),
                "serverRounds": r.get("serverRounds"),
                "serverCards": r.get("serverCards"),
                "clientCharacter": c2,
                "clientCharacterName": c2_name,
                "clientUserElo": round(float(r.get("clientUserElo") or 0.0), 2),
                "clientUserLeague": r.get("clientUserLeague"),
                "clientRounds": r.get("clientRounds"),
                "clientCards": r.get("clientCards"),
            }
        )
        if idx % 20 == 0 or idx == len(chosen):
            print(
                f"  progress {idx}/{len(chosen)} (downloaded={downloaded}, skipped={skipped}, failed={failed})",
                flush=True,
            )

    manifest_path = out_dir / "manifest.jsonl"
    tmp_manifest = manifest_path.with_suffix(".jsonl.tmp")
    with tmp_manifest.open("w", encoding="utf-8") as f:
        for rec in manifest_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_manifest.replace(manifest_path)

    char_appearances: collections.Counter[str] = collections.Counter()
    mirror_counts: collections.Counter[str] = collections.Counter()
    tier_counts: collections.Counter[str] = collections.Counter()
    elos: list[float] = []
    total_bytes = 0
    for rec in manifest_records:
        tier_counts[rec["tier"]] += 1
        total_bytes += rec["bytes"]
        elos.extend([rec["serverUserElo"], rec["clientUserElo"]])
        c1_name = rec["serverCharacterName"]
        c2_name = rec["clientCharacterName"]
        char_appearances[c1_name] += 1
        if c2_name != c1_name:
            char_appearances[c2_name] += 1
        else:
            mirror_counts[c1_name] += 1

    elos_sorted = sorted(elos)
    summary = {
        "total_replays": len(manifest_records),
        "downloaded_new": downloaded,
        "skipped_existing": skipped,
        "failed": failed,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "total_http_requests": client.request_count,
        "tiers": dict(tier_counts),
        "elo_stats": {
            "min": elos_sorted[0] if elos_sorted else 0,
            "p25": elos_sorted[len(elos_sorted) // 4] if elos_sorted else 0,
            "median": elos_sorted[len(elos_sorted) // 2] if elos_sorted else 0,
            "p75": elos_sorted[(len(elos_sorted) * 3) // 4] if elos_sorted else 0,
            "max": elos_sorted[-1] if elos_sorted else 0,
        },
        "per_character_appearances": {
            CHARACTERS[cid]: char_appearances[CHARACTERS[cid]] for cid in range(20)
        },
        "mirrors": dict(mirror_counts),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
