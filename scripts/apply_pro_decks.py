"""Extract high-ELO, usage- & winrate-weighted diverse 20-card tournament decks from
data/replays/manifest.jsonl and patch Soku .pf profiles.

Never modifies the original game bundle or the user's personal GUI profile (yidhar.pf in runtime_gui_fixed).
"""
import argparse
import collections
import json
import math
import os
import shutil
import struct
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PF_HEADER_BYTES = 106
PF_TOTAL_BYTES = 3386
DECK_SLOTS = 4
DECK_CARDS = 20
CHARS = 20
GUI_AI_PROFILES = ("pro_ai.pf", "ai学习中.pf")
PROTECTED_GUI_PROFILES = frozenset({"yidhar.pf", "AI（请勿复制修改）.pf"})


def parse_pf(data: bytes) -> tuple[bytes, dict[int, list[list[int]]]]:
    if len(data) != PF_TOTAL_BYTES:
        raise ValueError(f"unexpected .pf size {len(data)} (expected {PF_TOTAL_BYTES})")
    header = data[:PF_HEADER_BYTES]
    off = PF_HEADER_BYTES
    decks: dict[int, list[list[int]]] = {}
    for cid in range(CHARS):
        slots = []
        for _ in range(DECK_SLOTS):
            cnt = data[off]
            off += 1
            if cnt != DECK_CARDS:
                raise ValueError(f"unexpected card count {cnt} for char={cid}")
            cards = list(struct.unpack_from(f"<{cnt}H", data, off))
            off += cnt * 2
            slots.append(cards)
        decks[cid] = slots
    if off != len(data):
        raise ValueError(f"trailing bytes in .pf: {off} != {len(data)}")
    return header, decks


def pack_pf(header: bytes, decks: dict[int, list[list[int]]]) -> bytes:
    if len(header) != PF_HEADER_BYTES:
        raise ValueError("invalid .pf header size")
    parts = [header]
    for cid in range(CHARS):
        slots = decks[cid]
        if len(slots) != DECK_SLOTS:
            raise ValueError(f"expected {DECK_SLOTS} deck slots for char={cid}")
        for cards in slots:
            if len(cards) != DECK_CARDS or any(not (0 <= int(c) <= 65535) for c in cards):
                raise ValueError(f"invalid 20-card deck for char={cid}: {cards}")
            parts.append(bytes([DECK_CARDS]))
            parts.append(struct.pack(f"<{DECK_CARDS}H", *(int(c) for c in cards)))
    blob = b"".join(parts)
    assert len(blob) == PF_TOTAL_BYTES
    return blob


def multiset_diff(d1: tuple[int, ...] | list[int], d2: tuple[int, ...] | list[int]) -> int:
    """Number of swapped cards between two equal-length 20-card decks (0..20)."""
    c1, c2 = collections.Counter(d1), collections.Counter(d2)
    return sum((c1 - c2).values())


def _side_won(row: dict, side: int) -> bool | None:
    sr, cr = row.get("serverRounds"), row.get("clientRounds")
    if sr is not None and cr is not None and sr != cr:
        return (sr > cr) if side == 0 else (cr > sr)
    w = row.get("winner")
    # Verified against manifest serverRounds/clientRounds: winner == -1 is server win, 1 is client win.
    if w in (-1, 1):
        return (w == -1) if side == 0 else (w == 1)
    return None


def extract_pro_decks(
    manifest_path: Path,
    *,
    min_elo: float = 1700.0,
    fallback_elo: float = 1600.0,
    min_pool_games: int = 40,
    min_card_diff: int = 4,
    slot0_min_wr: float = 0.45,
) -> dict[int, list[dict]]:
    """Return 4 diverse, usage- & winrate-weighted high-ELO 20-card tournament decks per character.

    Rules:
    1. Filter to high-ELO pool (Elo >= 1700 when >= 40 games exist; relax to >= 1600, then median Elo,
       and fall back to all entries for tiny synthetic manifests).
    2. Aggregate exact decks by distinct `setId` (so a single marathon set does not dominate usage),
       Bayesian-smoothed win rate `(wins + 2) / (known + 4)`, and mean Elo.
    3. Score = `(sets + 0.25 * sqrt(games)) * (0.60 + 0.80 * wr_smooth) * (1 + max(0, mean_elo - 1600) / 1000)`.
    4. Slot 0 (validation default) prefers the highest-scoring deck with raw win rate >= `slot0_min_wr`
       (and >= 2 distinct sets when available). Slots 1..3 greedily pick remaining decks with
       `multiset_diff >= min_card_diff` and at most 2 slots per rounded mean Elo when candidates exist.
    """
    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_char: dict[int, list[tuple[float, tuple[int, ...], object, int, str, bool | None]]] = collections.defaultdict(list)
    for r in rows:
        for side, prefix in ((0, "server"), (1, "client")):
            cid = int(r[prefix + "Character"])
            elo = float(r.get(prefix + "UserElo") or 0.0)
            cards = r.get(prefix + "Cards")
            if isinstance(cards, list) and len(cards) == DECK_CARDS:
                deck = tuple(sorted(int(c) for c in cards))
                sid = r.get("setId")
                rid = int(r["id"])
                by_char[cid].append((elo, deck, sid if sid is not None else rid, rid, r[prefix + "CharacterName"], _side_won(r, side)))

    result: dict[int, list[dict]] = {}
    for cid in range(CHARS):
        all_xs = by_char[cid]
        if not all_xs:
            raise ValueError(f"no valid 20-card deck found in manifest for char={cid}")

        pool = [x for x in all_xs if x[0] >= min_elo]
        if len(pool) < min_pool_games:
            pool = [x for x in all_xs if x[0] >= fallback_elo]
        if len(pool) < min(30, len(all_xs)):
            elos_sorted = sorted(x[0] for x in all_xs)
            median_elo = elos_sorted[len(elos_sorted) // 2]
            pool = [x for x in all_xs if x[0] >= median_elo]
        # If the filtered pool has fewer than DECK_SLOTS unique decks while all_xs has more, include all_xs.
        if len({x[1] for x in pool}) < min(DECK_SLOTS, len({x[1] for x in all_xs})):
            pool = all_xs

        agg: dict[tuple[int, ...], dict] = {}
        for elo, deck, sid, rid, name, won in pool:
            a = agg.get(deck)
            if a is None:
                a = {"sets": set(), "games": 0, "known": 0, "wins": 0, "elos": [], "rep": rid, "best_elo": -1.0, "name": name}
                agg[deck] = a
            a["sets"].add(sid)
            a["games"] += 1
            if won is not None:
                a["known"] += 1
                a["wins"] += int(won)
            a["elos"].append(elo)
            a["name"] = name
            if elo > a["best_elo"]:
                a["best_elo"] = elo
                a["rep"] = rid

        ranked = []
        for deck, a in agg.items():
            sets = len(a["sets"])
            games = a["games"]
            wr_raw = (a["wins"] / a["known"]) if a["known"] else 0.5
            wr_smooth = (a["wins"] + 2.0) / (a["known"] + 4.0)
            mean_elo = sum(a["elos"]) / games
            score = (
                (sets + 0.25 * math.sqrt(games))
                * (0.60 + 0.80 * wr_smooth)
                * (1.0 + max(0.0, mean_elo - 1600.0) / 1000.0)
            )
            ranked.append({
                "elo": round(a["best_elo"], 1),
                "mean_elo": round(mean_elo, 1),
                "replay_id": a["rep"],
                "name": a["name"],
                "sets": sets,
                "games": games,
                "win_rate": round(wr_raw, 4),
                "score": round(score, 3),
                "cards": list(deck),
                "_key": deck,
            })
        ranked.sort(key=lambda d: (d["score"], d["elo"], d["games"]), reverse=True)

        # Slot 0 (validation default): prefer proven positive-winrate mainstream deck
        slot0 = (
            next((d for d in ranked if d["win_rate"] >= slot0_min_wr and d["sets"] >= 2), None)
            or next((d for d in ranked if d["win_rate"] >= slot0_min_wr), None)
            or ranked[0]
        )
        picked = [slot0]
        seen = {slot0["_key"]}

        # Slots 1..3: enforce card diversity (>= min_card_diff) and per-player cap (<= 2) before relaxing
        for diff_thr, max_same_elo in ((min_card_diff, 2), (min_card_diff, DECK_SLOTS), (2, DECK_SLOTS), (1, DECK_SLOTS)):
            for cand in ranked:
                if len(picked) == DECK_SLOTS:
                    break
                if cand["_key"] in seen:
                    continue
                if sum(1 for p in picked if p["mean_elo"] == cand["mean_elo"]) >= max_same_elo:
                    continue
                if all(multiset_diff(cand["_key"], p["_key"]) >= diff_thr for p in picked):
                    picked.append(cand)
                    seen.add(cand["_key"])
            if len(picked) == DECK_SLOTS:
                break

        while len(picked) < DECK_SLOTS:
            picked.append(dict(picked[0]))

        result[cid] = [{k: v for k, v in d.items() if k != "_key"} for d in picked]
    return result


def patch_pf_file(path: Path, pro_decks: dict[int, list[dict]], *, backup: bool = True) -> None:
    if path.name in PROTECTED_GUI_PROFILES and "runtime_gui_fixed" in str(path):
        raise PermissionError(f"refusing to modify protected GUI profile: {path}")
    raw = path.read_bytes()
    header, _ = parse_pf(raw)
    if backup:
        bak = path.with_suffix(".pf.orig")
        if not bak.exists():
            shutil.copyfile(path, bak)
    decks = {cid: [slot["cards"] for slot in pro_decks[cid]] for cid in range(CHARS)}
    patched = pack_pf(header, decks)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    for attempt in range(4):
        try:
            tmp.write_bytes(patched)
            os.replace(tmp, path)
            return
        except PermissionError:
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(0.05 * (attempt + 1))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "data/replays/manifest.jsonl")
    p.add_argument("--export-json", type=Path, default=ROOT / "data/pro_decks_v1.json")
    p.add_argument("--apply-headless", action="store_true", help="patch private runtime_headless* profile .pf files")
    p.add_argument("--skip-workers", type=str, default="", help="comma-separated worker indices to skip (e.g. active workers)")
    p.add_argument("--create-gui-profile", action="store_true",
                   help="create/update runtime_gui_fixed/profile/pro_ai.pf and ai学习中.pf without touching yidhar.pf")
    p.add_argument("--dry-run", action="store_true", help="print extracted decks without writing files")
    args = p.parse_args()

    pro = extract_pro_decks(args.manifest)
    for cid in range(CHARS):
        d0 = pro[cid][0]
        uniq = len({tuple(s["cards"]) for s in pro[cid]})
        wrs = [f"{s['win_rate'] * 100:.0f}%" for s in pro[cid]]
        sets = [s["sets"] for s in pro[cid]]
        print(
            f"  {cid:2d} {d0['name']:10s} | slot0={d0['sets']:2d}set/{d0['games']:2d}g wr={d0['win_rate']*100:4.0f}% "
            f"meanElo={d0['mean_elo']:6.1f} | {uniq} uniq | sets={sets} wrs={wrs}"
        )

    if args.dry_run:
        return

    atomic_write_text(args.export_json, json.dumps({str(k): v for k, v in pro.items()}, indent=2))
    print(f"\nSaved pro deck catalog to {args.export_json}")

    if args.apply_headless:
        skip = {int(x) for x in args.skip_workers.split(",") if x.strip()}
        patched = 0
        skipped_active = 0
        for i in range(64):
            if i in skip:
                skipped_active += 1
                continue
            tree = ROOT / ("runtime_headless" if i == 0 else f"runtime_headless_worker{i}")
            pdir = tree / "profile"
            if not pdir.is_dir() or not (tree / ".soku-headless").is_file():
                continue
            for pf in sorted(pdir.glob("*.pf")):
                if pf.stat().st_size != PF_TOTAL_BYTES:
                    continue
                patch_pf_file(pf, pro, backup=True)
                patched += 1
        print(f"Patched {patched} .pf files across idle runtime_headless* trees (skipped {skipped_active} active worker trees)")

    if args.create_gui_profile:
        gui_pdir = ROOT / "runtime_gui_fixed/profile"
        src = gui_pdir / "profile1p.pf"
        if not src.is_file():
            raise FileNotFoundError(f"missing GUI template profile: {src}")
        for name in GUI_AI_PROFILES:
            dst = gui_pdir / name
            if not dst.is_file():
                shutil.copyfile(src, dst)
            patch_pf_file(dst, pro, backup=True)
            print(f"Updated GUI AI profile: {dst} (yidhar.pf left untouched!)")


if __name__ == "__main__":
    main()
