"""Build frozen, zero-leakage raw Wire-v3 validation probes for BC Gate, PPO Tier C, and Scorecard.

Strictly draws ONLY from the global held-out validation split (`wire_cache.split_shard_ids`)
so `probe_match_ids` is guaranteed disjoint from universal and specialist `train_ids`.
Stores raw Wire-v3 frames so v4, v7, and v8 models are evaluated on identical situations.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from soku_ai import protocol as wire
from soku_ai.cards import hand_card_features
from soku_ai.env import DIR
from soku_ai.rewards import (
    is_blockstun,
    is_crushed,
    is_defense_threat_frame,
    is_hitstun_chaseable,
    is_in_hit_combo,
    is_sentinel_object,
)
from soku_ai.wire_cache import DEFAULT_CACHE_DIR, load_raw_cache, split_shard_ids

PROBE_SCHEMA_VERSION = 1
DEFAULT_OUT = Path("data/probes/raw_val_probes.npz")


def _active_playable(f, g) -> bool:
    return (
        g.seq == f.seq + 1
        and f.current_round == g.current_round
        and (f.p1_wins, f.p2_wins) == (g.p1_wins, g.p2_wins)
        and f.match_state in (1, 2)
        and g.match_state in (1, 2)
        and all(p.hp > 0 for p in f.players)
        and all(p.hp > 0 for p in g.players)
    )


def _ego_dir(p, face: int) -> int:
    ego = 1 if face >= 0 else -1
    return DIR.index((p.kx * ego, p.ky))


def _is_safe_far_neutral(f, side: int) -> bool:
    me, opp = f.players[side], f.players[1 - side]
    if opp.face == 0 or me.action >= 50 or opp.action >= 300:
        return False
    if abs(opp.x - me.x) <= 450.0:
        return False
    if is_defense_threat_frame(f, side):
        return False
    for o in f.objects:
        if o.owner != side and o.collision == 0 and o.w > 0 and o.h > 0 and not is_sentinel_object(o):
            if abs(o.x - me.x) < 300.0 and abs(o.y - me.y) < 250.0:
                return False
    return True


def build_probes(
    shards_dir: Path,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_path: Path = DEFAULT_OUT,
    *,
    val_fraction: float = 0.10,
    seed: int = 42,
    max_per_char_threat: int = 120,
    max_per_char_safe: int = 120,
    max_per_char_crush_cf: int = 120,
    max_per_char_swap: int = 160,
    max_per_char_dir_chg: int = 150,
    max_per_char_cal_bucket: int = 100,
) -> dict:
    t0 = time.perf_counter()
    train_ids, val_ids = split_shard_ids(
        shards_dir, val_fraction=val_fraction, seed=seed, character=-1, cache_dir=cache_dir
    )
    val_set = set(val_ids)
    assert val_set.isdisjoint(train_ids), "split_shard_ids returned overlapping train/val IDs"
    cache = load_raw_cache(cache_dir, mmap=True)

    # Deduplicated raw wire pool: reuse frames already stored for each shard via local_idx -> pool_idx.
    wire_chunks: list[bytes] = []
    frame_offsets: list[int] = [0]
    used_match_ids: list[str] = []
    match_to_idx: dict[str, int] = {}

    def get_match_idx(mid: str) -> int:
        if mid not in match_to_idx:
            match_to_idx[mid] = len(used_match_ids)
            used_match_ids.append(mid)
        return match_to_idx[mid]

    def append_clip(frames_slice) -> tuple[int, int]:
        start_idx = len(frame_offsets) - 1
        cur_off = frame_offsets[-1]
        for fr in frames_slice:
            pkt = wire.encode(fr)
            wire_chunks.append(pkt)
            cur_off += len(pkt)
            frame_offsets.append(cur_off)
        return start_idx, len(frames_slice)

    # Probe tables
    threat_rows = []      # (f_start, f_len, eval_off, side, char_id, match_idx, prev_d, tgt_d)
    threat_elos = []
    safe_rows = []        # (f_start, f_len, eval_off, side, char_id, match_idx)
    safe_elos = []
    crush_cf_rows = []    # (f_start, f_len, eval_off, side, char_id, match_idx)
    crush_cf_elos = []
    crush_real_rows = []  # (f_start, f_len, onset_off, post_len, side, char_id, match_idx)
    crush_real_elos = []
    swap_rows = []        # (f1_start, f1_len, f2_start, f2_len, side, char_id, match_idx, prev_d1, prev_b1)
    swap_elos = []
    dir_chg_rows = []     # (f_start, f_len, eval_off, side, char_id, match_idx, prev_d, tgt_d)
    dir_chg_elos = []
    cal_rows = []         # (f_start, f_len, eval_off, side, char_id, match_idx, bucket)
    cal_elos = []

    cnt_threat = defaultdict(int)
    cnt_safe = defaultdict(int)
    cnt_crush_cf = defaultdict(int)
    cnt_swap = defaultdict(int)
    cnt_dir_chg = defaultdict(int)
    cnt_cal = defaultdict(int)  # keyed by (char_id, bucket)

    for mid in val_ids:
        shard_list = cache.by_match_id.get(mid, [])
        for meta in shard_list:
            assert str(meta["match_id"]) in val_set
            frames = cache.reconstruct_shard(meta["idx"])
            n = len(frames)
            if n < 50:
                continue
            # Precompute contiguous playable run length ending at each index i
            run = [0] * n
            for i in range(1, n):
                if _active_playable(frames[i - 1], frames[i]):
                    run[i] = run[i - 1] + 1

            m_idx = None
            for side in (0, 1):
                ch = int(meta[f"p{side + 1}_char"])
                elo = float(meta[f"p{side + 1}_elo"])

                last_tb = last_sf = last_cf = last_dc = -1000
                last_cal = [-1000] * 5
                last_sw = -1000

                for i in range(40, n - 2):
                    if run[i + 1] < 38:
                        continue
                    f = frames[i]
                    g = frames[i + 1]
                    me = f.players[side]
                    opp = f.players[1 - side]
                    tgt = g.players[side]
                    dist = abs(opp.x - me.x)
                    prev_d = _ego_dir(me, me.face)
                    tgt_d = _ego_dir(tgt, me.face)
                    me_hit = is_in_hit_combo(me.action)

                    # 1. Threat switch-to-clean-block
                    if (
                        cnt_threat[ch] < max_per_char_threat
                        and i - last_tb >= 15
                        and not me_hit
                        and prev_d not in (1, 4)
                        and tgt_d in (1, 4)
                        and (tgt.buttons & 15) == 0
                        and is_defense_threat_frame(f, side)
                    ):
                        if m_idx is None:
                            m_idx = get_match_idx(mid)
                        fs, fl = append_clip(frames[i - 36 : i + 2])
                        threat_rows.append((fs, fl, 36, side, ch, m_idx, prev_d, tgt_d))
                        threat_elos.append(elo)
                        cnt_threat[ch] += 1
                        last_tb = i

                    # 2. Safe far neutral (anti-turtle baseline)
                    if (
                        cnt_safe[ch] < max_per_char_safe
                        and i - last_sf >= 60
                        and _is_safe_far_neutral(f, side)
                    ):
                        if m_idx is None:
                            m_idx = get_match_idx(mid)
                        fs, fl = append_clip(frames[i - 36 : i + 1])
                        safe_rows.append((fs, fl, 36, side, ch, m_idx))
                        safe_elos.append(elo)
                        cnt_safe[ch] += 1
                        last_sf = i

                    # 3. Normal blockstun clips for counterfactual 151 -> 143 crush probe
                    if (
                        cnt_crush_cf[ch] < max_per_char_crush_cf
                        and i - last_cf >= 25
                        and not me_hit
                        and dist <= 350.0
                        and is_blockstun(opp.action)
                    ):
                        if m_idx is None:
                            m_idx = get_match_idx(mid)
                        fs, fl = append_clip(frames[i - 36 : i + 1])
                        crush_cf_rows.append((fs, fl, 36, side, ch, m_idx))
                        crush_cf_elos.append(elo)
                        cnt_crush_cf[ch] += 1
                        last_cf = i

                    # 4. ALL real 143/145 guard-crush onset episodes at dist <= 350
                    if (
                        dist <= 350.0
                        and is_crushed(opp.action)
                        and not is_crushed(frames[i - 1].players[1 - side].action)
                    ):
                        if m_idx is None:
                            m_idx = get_match_idx(mid)
                        post = 0
                        while post < 20 and (i + post + 1) < n and _active_playable(frames[i + post], frames[i + post + 1]):
                            post += 1
                        if post >= 6:
                            fs, fl = append_clip(frames[i - 36 : i + post + 1])
                            crush_real_rows.append((fs, fl, 36, post, side, ch, m_idx))
                            crush_real_elos.append(elo)

                    # 5. 15-second (900f) State-Swap pairs (42f clips include i+1/t2+1 for unbiased marginal/hold checks)
                    t2 = i + 900
                    if (
                        cnt_swap[ch] < max_per_char_swap
                        and i - last_sw >= 90
                        and t2 < n - 1
                        and run[i + 1] >= 41
                        and run[t2 + 1] >= 41
                    ):
                        if m_idx is None:
                            m_idx = get_match_idx(mid)
                        f1s, f1l = append_clip(frames[i - 40 : i + 2])
                        f2s, f2l = append_clip(frames[t2 - 40 : t2 + 2])
                        swap_rows.append((f1s, f1l, f2s, f2l, side, ch, m_idx, prev_d, int(me.buttons)))
                        swap_elos.append(elo)
                        cnt_swap[ch] += 1
                        last_sw = i

                    # 6. Human direction-change frames (copy_prev_chg & onset_dir)
                    if (
                        cnt_dir_chg[ch] < max_per_char_dir_chg
                        and i - last_dc >= 30
                        and tgt_d != prev_d
                    ):
                        if m_idx is None:
                            m_idx = get_match_idx(mid)
                        fs, fl = append_clip(frames[i - 32 : i + 2])
                        dir_chg_rows.append((fs, fl, 32, side, ch, m_idx, prev_d, tgt_d))
                        dir_chg_elos.append(elo)
                        cnt_dir_chg[ch] += 1
                        last_dc = i

                    # 7. Calibration buckets (decoupled so neutral card buckets 2/3 are never starved into action>=200):
                    #    0=close_A, 1=far_A, 2=card_ready (neutral), 3=card_unready (neutral), 4=combo_cont
                    buckets_hit = []
                    if not me_hit and me.action < 200:
                        if dist <= 220.0 and cnt_cal[(ch, 0)] < max_per_char_cal_bucket and i - last_cal[0] >= 40:
                            buckets_hit.append(0)
                        elif dist >= 360.0 and cnt_cal[(ch, 1)] < max_per_char_cal_bucket and i - last_cal[1] >= 40:
                            buckets_hit.append(1)
                        hand_n = sum(0 <= c < 65535 for c in me.cards)
                        if hand_n >= 1:
                            hcf = hand_card_features(me.character, me.cards)
                            if hcf[5] > 0.5 and cnt_cal[(ch, 2)] < max_per_char_cal_bucket and i - last_cal[2] >= 45:
                                buckets_hit.append(2)
                            elif hand_n >= 2 and hcf[5] < 0.5 and cnt_cal[(ch, 3)] < max_per_char_cal_bucket and i - last_cal[3] >= 45:
                                buckets_hit.append(3)
                    if me.hits >= 1 and is_hitstun_chaseable(opp.action) and cnt_cal[(ch, 4)] < max_per_char_cal_bucket and i - last_cal[4] >= 15:
                        buckets_hit.append(4)
                    if buckets_hit:
                        if m_idx is None:
                            m_idx = get_match_idx(mid)
                        fs, fl = append_clip(frames[i - 32 : i + 2])
                        for bucket in buckets_hit:
                            cal_rows.append((fs, fl, 32, side, ch, m_idx, bucket))
                            cal_elos.append(elo)
                            cnt_cal[(ch, bucket)] += 1
                            last_cal[bucket] = i

    assert set(used_match_ids).issubset(val_set), "probe leakage: non-val match_id entered bundle"
    assert set(used_match_ids).isdisjoint(train_ids), "probe leakage: train match_id entered bundle"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wire_arr = np.frombuffer(b"".join(wire_chunks), dtype=np.uint8)

    def _i32(rows, cols):
        return np.array(rows, dtype=np.int32) if rows else np.zeros((0, cols), dtype=np.int32)

    def _f32(vals):
        return np.array(vals, dtype=np.float32) if vals else np.zeros((0,), dtype=np.float32)

    tmp = out_path.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(
            tmp,
            schema_version=np.int32(PROBE_SCHEMA_VERSION),
            wire_version=np.int32(wire.VERSION),
            split_seed=np.int32(seed),
            val_fraction=np.float32(val_fraction),
            global_val_ids=np.array(val_ids, dtype="<U64"),
            probe_match_ids=np.array(used_match_ids, dtype="<U64"),
            wire_bytes=wire_arr,
            frame_offsets=np.array(frame_offsets, dtype=np.uint32),
            threat_rows=_i32(threat_rows, 8),
            threat_elos=_f32(threat_elos),
            safe_rows=_i32(safe_rows, 6),
            safe_elos=_f32(safe_elos),
            crush_cf_rows=_i32(crush_cf_rows, 6),
            crush_cf_elos=_f32(crush_cf_elos),
            crush_real_rows=_i32(crush_real_rows, 7),
            crush_real_elos=_f32(crush_real_elos),
            swap_rows=_i32(swap_rows, 9),
            swap_elos=_f32(swap_elos),
            dir_chg_rows=_i32(dir_chg_rows, 8),
            dir_chg_elos=_f32(dir_chg_elos),
            cal_rows=_i32(cal_rows, 7),
            cal_elos=_f32(cal_elos),
        )
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)

    sec = time.perf_counter() - t0
    summary = dict(
        out=str(out_path),
        size_mb=round(out_path.stat().st_size / 1e6, 2),
        seconds=round(sec, 2),
        split_seed=seed,
        val_fraction=val_fraction,
        train_matches=len(train_ids),
        val_matches=len(val_ids),
        used_val_matches=len(used_match_ids),
        leakage_overlap=len(set(used_match_ids) & set(train_ids)),
        total_stored_frames=len(frame_offsets) - 1,
        counts=dict(
            threat_block=len(threat_rows),
            safe_far=len(safe_rows),
            crush_cf=len(crush_cf_rows),
            crush_real=len(crush_real_rows),
            state_swap=len(swap_rows),
            dir_change=len(dir_chg_rows),
            neutral_cal=len(cal_rows),
        ),
        per_char_swap={str(c): int(cnt_swap[c]) for c in range(20)},
        per_char_threat={str(c): int(cnt_threat[c]) for c in range(20)},
        per_char_crush_cf={str(c): int(cnt_crush_cf[c]) for c in range(20)},
    )
    return summary


EXT_SIDECAR_SCHEMA = 1
# (rows key, match-index column) of every clip table of the bundle; swap rows hold two clips (cols 0/1 and 2/3)
_CLIP_TABLES = (("threat_rows", 5), ("safe_rows", 5), ("crush_cf_rows", 5), ("crush_real_rows", 6),
                ("dir_chg_rows", 5), ("cal_rows", 5))


def ext_sidecar_path(bundle_path) -> Path:
    """`data/probes/raw_val_probes.npz` -> `data/probes/raw_val_probes_ext.npz` (what v12 probes read)."""
    p = Path(bundle_path)
    return p.with_name(p.stem + "_ext.npz")


def _bundle_frame_keys(z) -> set:
    """{(match_idx, seq)} of every frame the clips of an opened probe bundle refer to."""
    raw = z["wire_bytes"].tobytes()
    offs = z["frame_offsets"].astype(np.int64)

    def seq_of(i):
        return wire.HEADER.unpack_from(raw, int(offs[i]))[4]

    keys = set()
    for name, mcol in _CLIP_TABLES:
        for row in z[name]:
            fs, fl, m = int(row[0]), int(row[1]), int(row[mcol])
            keys.update((m, seq_of(i)) for i in range(fs, fs + fl))
    for row in z["swap_rows"]:
        for fs, fl in ((int(row[0]), int(row[1])), (int(row[2]), int(row[3]))):
            keys.update((int(row[6]), seq_of(i)) for i in range(fs, fs + fl))
    return keys


def build_ext_sidecar(bundle_path=DEFAULT_OUT, ext_dir=Path("data/ext_corpus_v1"), out_path=None) -> dict:
    """The extension packets (bridge kind 6, SOKU_BRIDGE_EXT=1) of every frame of a probe bundle, for v12 probes.

    v12 features need the packet of each frame; the bundle stores frames only (so v4..v11 probes are unchanged).
    Packets come from the verified ext corpus (`ext_corpus_v1/<match_id>.npz`, byte-checked against the same
    shards the bundle was cut from) and are keyed by (bundle match index, frame seq); a match without a corpus
    file contributes nothing, and v12 probes then skip the clips of that match.

      ext_match_idx int32 / ext_seq uint32   sorted keys
      ext_offsets   uint64                   packet k = ext_bytes[ext_offsets[k]:ext_offsets[k+1]] (16 B header +
                                             body, like the corpus; protocol.decode_ext(seq, packet[16:]))
      bundle_sha256                          sha256 of the bundle file it belongs to
    """
    import hashlib
    bundle_path = Path(bundle_path)
    out_path = Path(out_path) if out_path else ext_sidecar_path(bundle_path)
    t0 = time.perf_counter()
    with bundle_path.open("rb") as fh:
        bundle_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    with np.load(bundle_path, allow_pickle=False) as z:
        keys = _bundle_frame_keys(z)
        match_ids = [str(x) for x in z["probe_match_ids"].tolist()]
    by_match: dict[int, set] = defaultdict(set)
    for m, seq in keys:
        by_match[m].add(seq)
    rows = []          # (m, seq, packet bytes)
    missing_matches, missing_frames = [], 0
    for m in sorted(by_match):
        f = Path(ext_dir) / f"{match_ids[m]}.npz"
        if not f.is_file():
            missing_matches.append(match_ids[m])
            missing_frames += len(by_match[m])
            continue
        with np.load(f, allow_pickle=False) as e:
            ext = e["ext"].tobytes()
            offs = e["offsets"].astype(np.int64)
        want = by_match[m]
        found = 0
        for i in range(len(offs) - 1):
            pkt = ext[offs[i]:offs[i + 1]]
            seq = wire.HEADER.unpack_from(pkt)[4]
            if seq in want:
                rows.append((m, seq, pkt))
                found += 1
        missing_frames += len(want) - found
    rows.sort(key=lambda r: (r[0], r[1]))
    lens = np.array([len(r[2]) for r in rows], dtype=np.uint64)
    offsets = np.zeros(len(rows) + 1, dtype=np.uint64)
    np.cumsum(lens, out=offsets[1:])
    tmp = out_path.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(
            tmp,
            schema_version=np.int32(EXT_SIDECAR_SCHEMA),
            bundle_sha256=np.array(bundle_sha),
            ext_kind=np.int32(wire.EXT_KIND),
            ext_match_idx=np.array([r[0] for r in rows], dtype=np.int32),
            ext_seq=np.array([r[1] for r in rows], dtype=np.uint32),
            ext_offsets=offsets,
            ext_bytes=np.frombuffer(b"".join(r[2] for r in rows), dtype=np.uint8),
        )
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(out=str(out_path), size_mb=round(out_path.stat().st_size / 1e6, 2), frames=len(rows),
                wanted_frames=len(keys), missing_frames=missing_frames, missing_matches=missing_matches,
                seconds=round(time.perf_counter() - t0, 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attach-ext", action="store_true",
                   help="do not rebuild the bundle: write the v12 ext sidecar (<out>_ext.npz) for the existing --out")
    p.add_argument("--ext-dir", type=Path, default=Path("data/ext_corpus_v1"))
    p.add_argument("--shards-dir", type=Path, default=Path("data/shards_v3"))
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    if a.attach_ext:
        print(json.dumps(build_ext_sidecar(a.out, a.ext_dir), indent=2), flush=True)
        return
    summary = build_probes(a.shards_dir, a.cache_dir, a.out, val_fraction=a.val_fraction, seed=a.seed)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
