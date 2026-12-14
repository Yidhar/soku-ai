"""Offline tests for V14 cloud extraction, stores_v14 parity, RollingBlockRing, and bc_v14_stream resume."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_cache_blocks as BCB  # noqa: E402
import build_v14_stores as BVS  # noqa: E402
import cloud_extract_v14 as CEX  # noqa: E402
import ingest_pro_replays as INGEST  # noqa: E402
from soku_ai import assemble_v14 as AS14  # noqa: E402
from soku_ai import bc_v14_stream as ST14  # noqa: E402
from soku_ai import protocol as W  # noqa: E402
from soku_ai.blocks_v13 import Block  # noqa: E402
from soku_ai.wire_cache import CACHE_SCHEMA_VERSION  # noqa: E402


def _make_on_disk_v14_block(
    bdir: Path, *, seed: int = 123, pids: tuple[tuple[int, int], tuple[int, int]] = ((1001, 2002), (3003, 4004)),
) -> Path:
    """Create a valid on-disk `extcols_v2` (RawWireCache + ext_* + v14 + ExtObjV3) block with 2 matches & objects."""
    bdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    F = 240  # Two matches of 120 frames each
    m_ranges = [(0, 120), (120, 240)]

    # RawWireCache arrays
    frame_seq = np.concatenate([np.arange(1, 121, dtype=np.int32), np.arange(1, 121, dtype=np.int32)])
    frame_meta = np.zeros((F, 9), dtype=np.int32)
    frame_meta[:, 0] = 21  # CLEAR
    frame_meta[:, 1] = 21
    frame_meta[:, 5] = 2   # sub_mode == 2
    for (f0, f1) in m_ranges:
        # Playable segment [10..115) inside match
        frame_meta[f0 + 10 : f0 + 115, 6] = 2   # active round state
        frame_meta[f0 + 115 :, 7] = 2           # p1 wins at end of match

    p_f32 = np.zeros((F, 2, 4), dtype=np.float32)
    p_f32[:, 0, 0] = 480.0
    p_f32[:, 1, 0] = 780.0
    p_u16 = np.zeros((F, 2, 13), dtype=np.uint16)
    p_u16[:, :, 0] = 0       # neutral action
    p_u16[20:40, 0, 0] = 300
    p_u16[50:65, 1, 0] = 50
    p_u16[:, :, 4] = 1000    # spirit
    p_cards = np.full((F, 2, 5), 0xFFFF, dtype=np.uint16)
    p_cards[:, :, 0] = 200
    p_cards[:, :, 1] = 100
    p_i16 = np.full((F, 2, 3), 10000, dtype=np.int16)
    p_i16[:, :, 1] = 0
    p_i16[:, :, 2] = 0
    # Slight HP change for hp60 / risk coverage
    p_i16[45:, 1, 0] = 9200
    p_i8 = np.zeros((F, 2, 7), dtype=np.int8)
    p_i8[:, 0, 0] = 1
    p_i8[:, 1, 0] = -1
    p_i8[:120, 0, 1] = 0     # Reimu
    p_i8[:120, 1, 1] = 5     # Youmu
    p_i8[120:, 0, 1] = 18    # Utsuho
    p_i8[120:, 1, 1] = 3     # Alice
    # Inject small non-zero key presses so intents & dir changes exist
    p_i8[22:26, 0, 2] = 1
    p_i8[22:26, 0, 4] = 0x01
    p_i8[35:37, 0, 4] = 0x20  # UseCard rising edge

    obj_offsets = np.zeros(F + 1, dtype=np.int64)
    raw_arrays = dict(
        frame_seq=frame_seq,
        frame_meta=frame_meta,
        p_f32=p_f32,
        p_u16=p_u16,
        p_cards=p_cards,
        p_i16=p_i16,
        p_i8=p_i8,
        obj_offsets=obj_offsets,
        obj_f32=np.zeros((0, 6), dtype=np.float32),
        obj_u8=np.zeros((0, 4), dtype=np.uint8),
        obj_i16=np.zeros(0, dtype=np.int16),
    )
    for k, arr in raw_arrays.items():
        np.save(bdir / f"{k}.npy", arr, allow_pickle=False)

    shards_meta = []
    for mi, ((f0, f1), (p1_pid, p2_pid)) in enumerate(zip(m_ranges, pids)):
        shards_meta.append(dict(
            match_id=f"m_{mi:03d}",
            stem=f"m_{mi:03d}",
            path=f"m_{mi:03d}.npz",
            idx=mi,
            frame_start=f0,
            frame_end=f1,
            obj_start=0,
            obj_end=0,
            num_frames=f1 - f0,
            num_objects=0,
            p1_char=int(p_i8[f0, 0, 1]),
            p2_char=int(p_i8[f0, 1, 1]),
            elo=1850 + 50 * mi,
            p1_pid=p1_pid,
            p2_pid=p2_pid,
        ))
    (bdir / "manifest.json").write_text(
        json.dumps(dict(schema_version=CACHE_SCHEMA_VERSION, wire_version=W.VERSION, total_frames=F, total_objects=0, shards=shards_meta), indent=1),
        encoding="utf-8",
    )

    # Extension columns (`extcols_v2` schema)
    ext_specs = dict(
        ok=(bool, (F,)),
        v14_ok=(bool, (F,)),
        time=(np.uint32, (F,)),
        stage=(np.uint8, (F, 3)),
        flags=(np.uint8, (F,)),
        obj_total=(np.uint16, (F, 2)),
        obj_start=(np.uint32, (F, 2)),
        obj_count=(np.uint16, (F, 2)),
    )
    E = 40
    for dt_struct, prefix, leading in (
        (BCB.PLAYER_DT, "p_", (F, 2)),
        (BCB.V14_PLAYER_DT, "p_", (F, 2)),
        (BCB.OBJ_DT, "o_", (E,)),
    ):
        for fname in dt_struct.names:
            sdt = dt_struct.fields[fname][0]
            ext_specs[f"{prefix}{fname}"] = (sdt.base.type, leading + tuple(sdt.shape))
    ext_specs["o_box_start"] = (np.uint32, (E,))
    ext_specs["o_box_n"] = (np.uint8, (E, 3))
    ext_specs["box"] = (np.int16, (E, 4))

    ext_arrs = {k: np.zeros(sh, dtype=dt) for k, (dt, sh) in ext_specs.items()}
    ext_arrs["ok"][:] = True
    ext_arrs["v14_ok"][:] = True
    ext_arrs["flags"][:] = BCB.EXT_OBJ_V2 | BCB.EXT_V14 | BCB.EXT_OBJ_V3
    ext_arrs["p_card_count"][:, :] = 5
    ext_arrs["p_card_cost"][:, :, 0] = 2
    ext_arrs["p_deck_remaining"][:, :] = 15
    ext_arrs["p_combo_rate"][:, :] = 1.0
    ext_arrs["p_speed_power"][:, :] = 1.0
    ext_arrs["p_attack_power"][:, :] = 1.0
    ext_arrs["p_defense_power"][:, :] = 1.0
    # Attach 1 enemy projectile to frames 20..60 on side 1
    ext_arrs["obj_count"][20:60, 1] = 1
    ext_arrs["obj_start"][20:60, 1] = np.arange(E, dtype=np.uint32)
    ext_arrs["obj_start"][60:, :] = E
    ext_arrs["o_id"][:] = np.arange(100, 100 + E, dtype=np.uint32)
    ext_arrs["o_x"][:] = 560.0 + rng.uniform(-30, 30, size=E).astype(np.float32)
    ext_arrs["o_y"][:] = 20.0
    ext_arrs["o_vx"][:] = -12.0
    ext_arrs["o_action"][:] = 815
    ext_arrs["o_active"][:] = 1
    ext_arrs["o_n_attack"][:] = 1
    ext_arrs["o_attack_flags"][:] = 0x1
    ext_arrs["o_collision_type"][:] = 0
    ext_arrs["o_collision_limit"][:] = 1
    ext_arrs["o_box_start"][:] = np.arange(E, dtype=np.uint32)
    ext_arrs["o_box_n"][:, 1] = 1  # 1 attack box each
    ext_arrs["box"][:] = np.array([-20, 40, 20, 0], dtype=np.int16)

    for k, arr in ext_arrs.items():
        np.save(bdir / f"ext_{k}.npy", arr, allow_pickle=False)

    matches_meta = {}
    for mi, ((f0, f1), (p1_pid, p2_pid)) in enumerate(zip(m_ranges, pids)):
        matches_meta[f"m_{mi:03d}"] = dict(
            frames=[f0, f1],
            p1_pid=p1_pid,
            p2_pid=p2_pid,
            ext=True,
            v14=True,
            replay_nondeterministic=False,
            ext_objects=[0, E] if mi == 0 else [E, E],
            boxes=[0, E] if mi == 0 else [E, E],
        )

    block_json = dict(
        format="extcols_v2",
        has_v14=True,
        name=bdir.name,
        n_matches=len(m_ranges),
        n_matches_with_ext=len(m_ranges),
        n_matches_with_v14=len(m_ranges),
        total_frames=F,
        total_objects=0,
        ext_objects=E,
        boxes=E,
        dtypes={f"ext_{k}": [np.dtype(dt).str, list(sh[1:])] for k, (dt, sh) in ext_specs.items()},
        matches=matches_meta,
    )
    (bdir / "block.json").write_text(json.dumps(block_json, indent=1), encoding="utf-8")
    return bdir


def test_ingest_v14_packet_gating_and_chunk_claims(tmp_path):
    """EXT_V14 packet gate rejects legacy V13 packets; pro/rated manifests & atomic claims work."""
    head_v13 = W.EXT_HEAD.pack(0, 0, 0, 0, W.EXT_OBJ_V2, 0, 0, 0, 0)
    head_no_obj3 = W.EXT_HEAD.pack(0, 0, 0, 0, W.EXT_OBJ_V2 | W.EXT_V14, 0, 0, 0, 0)
    head_v14 = W.EXT_HEAD.pack(0, 0, 0, 0, W.EXT_OBJ_V2 | W.EXT_V14 | W.EXT_OBJ_V3, 0, 0, 0, 0)
    head_no_v2 = W.EXT_HEAD.pack(0, 0, 0, 0, W.EXT_V14 | W.EXT_OBJ_V3, 0, 0, 0, 0)

    assert INGEST.validate_ext_packet_flags(head_v14, 0, require_v14=True) == (W.EXT_OBJ_V2 | W.EXT_V14 | W.EXT_OBJ_V3)
    with pytest.raises(INGEST.Failed, match="missing EXT_OBJ_V3"):
        INGEST.validate_ext_packet_flags(head_no_obj3, 5, require_v14=True)
    with pytest.raises(INGEST.Failed, match="missing EXT_V14"):
        INGEST.validate_ext_packet_flags(head_v13, 12, require_v14=True)
    with pytest.raises(INGEST.Failed, match="not v2"):
        INGEST.validate_ext_packet_flags(head_no_v2, 3, require_v14=True)
    assert INGEST.validate_ext_packet_flags(head_v13, 0, require_v14=False) == W.EXT_OBJ_V2

    pro_row = INGEST.normalize_manifest_row({
        "id": 42, "p1_char": 5, "p2_char": 18, "p1_elo": 2100, "sha256": "aa", "file": "42.rep",
    })
    rated_row = INGEST.normalize_manifest_row({
        "id": 99, "serverCharacter": 3, "clientCharacter": 13, "serverUserElo": 1950, "sha256": "bb", "file": "99.rep",
    })
    assert pro_row["p1_char"] == 5 and rated_row["p1_char"] == 3 and rated_row["p2_char"] == 13
    assert rated_row["p1_elo"] == 1950 and rated_row["p1_pid"] == 0

    pro_man = tmp_path / "pro.jsonl"
    pro_man.write_text("\n".join(json.dumps({**pro_row, "id": i, "sha256": f"{99 - i:06d}"}) for i in range(5)) + "\n")
    specs = CEX.build_chunk_specs(pro_man, tmp_path / "src", chunk_size=2)
    assert [s.name for s in specs] == ["pro_000", "pro_001", "pro_002"]
    assert [len(s.ids) for s in specs] == [2, 2, 1]

    claims = tmp_path / "claims"
    blocks = tmp_path / "blocks"
    c1 = CEX.try_claim_chunk(claims, blocks, "pro_000")
    assert c1 is not None and c1.is_file()
    assert CEX.try_claim_chunk(claims, blocks, "pro_000") is None  # mutually exclusive
    (blocks / "pro_001").mkdir(parents=True)
    (blocks / "pro_001" / "_DONE.json").write_text("{}", encoding="utf-8")
    assert CEX.try_claim_chunk(claims, blocks, "pro_001") is None  # completed skipped


def test_build_v14_stores_and_assemble_parity(tmp_path):
    """stores_v14 precomputation speeds assemble_v14 & assemble_episode_v14 with numeric parity at K=0 & K=3."""
    bdir = _make_on_disk_v14_block(tmp_path / "blk")
    info = BVS.build_stores_for_block(bdir, seed=14, workers=2)
    assert info["complete"] is True and info["version"] == BVS.STORES_VERSION
    assert (bdir / "stores_v14" / "opp_prof_v14.npy").is_file()
    assert (bdir / "stores_v14" / "labels_k0_seed14" / "intent.npy").is_file()

    # 1. assemble_v14 parity with stores_v14 on vs off
    blk_fast = Block(bdir, mmap=True)
    blk_slow = Block(bdir, mmap=True)
    blk_slow._stores_v14 = False

    g_me = np.arange(15, 75, dtype=np.int64)
    g_opp = np.maximum(10, g_me - 3)
    sides = np.zeros(len(g_me), dtype=np.int64)
    out_fast = AS14.assemble_v14(blk_fast, g_me, sides, g_opp=g_opp)
    out_slow = AS14.assemble_v14(blk_slow, g_me, sides, g_opp=g_opp)

    for k in out_fast:
        af, as_ = out_fast[k], out_slow[k]
        if np.issubdtype(af.dtype, np.floating):
            np.testing.assert_allclose(af, as_, atol=2e-3, rtol=1e-3, err_msg=f"float mismatch on {k}")
        else:
            np.testing.assert_array_equal(af, as_, err_msg=f"exact mismatch on {k}")

    # 2. assemble_episode_v14 parity (K=0 and K=3) with vs without stores_v14
    m0 = blk_fast.matches[0]
    for fixed_k in (0, 3):
        ep_fast = ST14.assemble_episode_v14(
            blk_fast, m0, 0, rng=np.random.default_rng(7), seed=14,
            sample_net_lag=False, fixed_k=fixed_k, use_stores=True,
        )
        ep_slow = ST14.assemble_episode_v14(
            blk_slow, m0, 0, rng=np.random.default_rng(7), seed=14,
            sample_net_lag=False, fixed_k=fixed_k, use_stores=False,
        )
        assert ep_fast is not None and ep_slow is not None
        assert ep_fast.x_seq["self"].shape == ep_slow.x_seq["self"].shape
        for k in ("self", "opp", "rel", "card_slots", "card_global", "opp_profile", "extra", "pend", "ids", "obj_e", "obj_e_mask"):
            if np.issubdtype(ep_fast.x_seq[k].dtype, np.floating):
                np.testing.assert_allclose(ep_fast.x_seq[k], ep_slow.x_seq[k], atol=2e-3, rtol=1e-3, err_msg=f"K={fixed_k} x[{k}]")
            else:
                np.testing.assert_array_equal(ep_fast.x_seq[k], ep_slow.x_seq[k], err_msg=f"K={fixed_k} x[{k}]")
        for k in ("sup", "h_sup", "intent", "dir", "chord", "opp8", "opp15", "risk_ok", "hp60_ok", "bullet", "card_legality_mask"):
            np.testing.assert_array_equal(ep_fast.tg_seq[k], ep_slow.tg_seq[k], err_msg=f"K={fixed_k} tg[{k}]")


def test_rolling_block_ring_zst_and_stream_resume(tmp_path):
    """RollingBlockRing unpacks .npy.zst cleanly; static val_000 & zero-overlap split_manifest work without fallback."""
    zst_root = tmp_path / "blocks_zst"
    b0 = _make_on_disk_v14_block(zst_root / "pro_000", seed=1, pids=((101, 102), (101, 901)))
    BVS.build_stores_for_block(b0, seed=14, workers=1)
    b1 = _make_on_disk_v14_block(zst_root / "pro_001", seed=2, pids=((102, 103), (103, 101)))
    BVS.build_stores_for_block(b1, seed=14, workers=1)
    v0 = _make_on_disk_v14_block(zst_root / "val_000", seed=3, pids=((901, 902), (902, 101)))
    BVS.build_stores_for_block(v0, seed=14, workers=1)

    split_path = tmp_path / "split_manifest.json"
    split_path.write_text(json.dumps({
        "schema_version": "split_v14.1",
        "seed": 14,
        "target_val_frac": 0.25,
        "val_pids": [901, 902],
        "anon_val_ids": [],
    }), encoding="utf-8")

    n0 = CEX.compress_dir_zst(b0)
    n1 = CEX.compress_dir_zst(b1)
    nv = CEX.compress_dir_zst(v0)
    assert n0 > 0 and n1 > 0 and nv > 0
    assert not list(b0.rglob("*.npy"))
    assert len(list(b0.rglob("*.npy.zst"))) == n0

    # Verify RollingBlockRing decompression & rotation leaves .zst intact
    ring = ST14.RollingBlockRing([b0, b1], ring_dir=tmp_path / "ring_test", ring_blocks=1, seed=14)
    try:
        assert len(ring.current_dirs) == 1
        blk_unpacked = Block(ring.current_dirs[0], mmap=True)
        assert blk_unpacked.has_v14 and len(blk_unpacked.matches) == 2
        g1 = ring.rotate()
        assert g1 == 1
        assert len(list(b0.rglob("*.npy.zst"))) == n0
    finally:
        ring.close()

    # Train 4 steps + atomic checkpoint + resume to 6 steps (auto-separating val_000 + split_manifest)
    ckpt_dir = tmp_path / "ckpts"
    res1 = ST14.train_bc_v14_stream(
        blocks_dir=zst_root,
        split_manifest=split_path,
        out_dir=ckpt_dir,
        ring_dir=tmp_path / "train_ring1",
        ring_blocks=1,
        rotate_every=2,
        steps=4,
        batch_size=2,
        chunk=16,
        num_workers=0,
        save_every=2,
        val_every=2,
        val_batches=2,
        val_frac=0.5,
        seed=14,
        calibrate_final=False,
        d=32, ff=64, d_fuse=32, d_slow=16, d_skip=8,
        device="cpu",
    )
    assert res1["steps"] == 4 and np.isfinite(res1["final_loss"])
    assert res1["val_metrics"] and np.isfinite(res1["val_metrics"]["total"])
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "step_000002.pt").is_file()
    assert (ckpt_dir / "final.pt").is_file()

    ck = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 4 and ck["arch"] == "config_c"

    res2 = ST14.train_bc_v14_stream(
        blocks_dir=zst_root,
        split_manifest=split_path,
        out_dir=ckpt_dir,
        ring_dir=tmp_path / "train_ring2",
        ring_blocks=1,
        rotate_every=2,
        steps=6,
        batch_size=2,
        chunk=16,
        num_workers=0,
        save_every=2,
        val_every=0,
        val_frac=0.5,
        resume=True,
        seed=14,
        calibrate_final=True,
        d=32, ff=64, d_fuse=32, d_slow=16, d_skip=8,
        device="cpu",
    )
    assert res2["steps"] == 6 and np.isfinite(res2["final_loss"])
    assert (ckpt_dir / "final_calibrated.pt").is_file()


def test_zero_overlap_split_and_no_leakage_fallback(tmp_path):
    """Verify Train+Val->drop, make_v14_split zero overlap, build_chunk_specs routing, and strict no-fallback errors."""
    import make_v14_split as MVS

    sm_path = tmp_path / "split.json"
    rows = [
        {"id": "m_tt1", "sha256": "01", "p1_pid": 1, "p2_pid": 2, "p1_char": 0, "p2_char": 1},
        {"id": "m_tt2", "sha256": "02", "p1_pid": 2, "p2_pid": 3, "p1_char": 2, "p2_char": 3},
        {"id": "m_vv1", "sha256": "03", "p1_pid": 90, "p2_pid": 91, "p1_char": 4, "p2_char": 5},
        {"id": "m_vv2", "sha256": "04", "p1_pid": 91, "p2_pid": 92, "p1_char": 6, "p2_char": 7},
        {"id": "m_tv1", "sha256": "05", "p1_pid": 1, "p2_pid": 90, "p1_char": 8, "p2_char": 9},
    ]
    built = MVS.build_zero_overlap_split(rows, val_frac=0.40, seed=14, max_drop_frac=0.40)
    assert built["stats"]["pid_overlap"] == 0
    sm_path.write_text(json.dumps({
        "schema_version": "split_v14.1",
        "val_pids": [90, 91],
        "anon_val_ids": [],
    }), encoding="utf-8")
    sm = ST14.load_split_manifest(sm_path)
    assert ST14.match_split_role({"p1_pid": 1, "p2_pid": 2}, split_manifest=sm) == "train"
    assert ST14.match_split_role({"p1_pid": 90, "p2_pid": 91}, split_manifest=sm) == "val"
    assert ST14.match_split_role({"p1_pid": 1, "p2_pid": 90}, split_manifest=sm) == "drop"
    assert ST14.match_split_role({"p1_pid": 90, "p2_pid": 1}, split_manifest=sm) == "drop"

    pro_man = tmp_path / "pro.jsonl"
    pro_man.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    specs = CEX.build_chunk_specs(pro_man, tmp_path / "src", chunk_size=10, split_manifest=sm_path)
    by_name = {s.name: s.ids for s in specs}
    assert by_name["pro_000"] == ["m_tt1", "m_tt2"]
    assert by_name["val_000"] == ["m_vv1"] or set(by_name["val_000"]) >= {"m_vv1"}
    # Cross-split match m_tv1 MUST be dropped from BOTH train & val chunks!
    all_ids = [i for ids in by_name.values() for i in ids]
    assert "m_tv1" not in all_ids

    # _SlotSource(training=False) on train-only ring raises RuntimeError (NO silent fallback!)
    train_blk = _make_on_disk_v14_block(tmp_path / "train_only", seed=9, pids=((1, 2), (2, 3)))
    ring = ST14.RollingBlockRing([train_blk], ring_dir=tmp_path / "ring_fail", ring_blocks=1, seed=14)
    try:
        with pytest.raises(RuntimeError, match="refusing silent train/val fallback"):
            ST14._SlotSource(
                ring.active_manifest, val_frac=0.5, split_seed=14, sample_seed=1,
                split_manifest=sm_path, training=False,
            )
        with pytest.raises(RuntimeError, match="refusing fallback to training matches"):
            ST14.collect_val_episodes(ring, val_frac=0.5, split_manifest=sm, seed=14)
    finally:
        ring.close()


def test_multiprocess_stream_loader_and_cli_help(tmp_path):
    """Multiprocess StreamChunkLoader (`num_workers=2`) yields finite synced batches and closes cleanly."""
    bdir = _make_on_disk_v14_block(tmp_path / "blocks" / "b000")
    BVS.build_stores_for_block(bdir, seed=14, workers=1)
    ring = ST14.RollingBlockRing(tmp_path / "blocks", ring_dir=tmp_path / "ring", ring_blocks=1, seed=14)
    loader = ST14.StreamChunkLoader(ring.active_manifest, batch_size=4, chunk=16, num_workers=2, val_frac=0.0, seed=14)
    try:
        x, tg, hf0, hs0, sw = loader.next_batch(device="cpu")
        assert x["self"].shape[:2] == (16, 4)
        assert tg["sup"].shape == (16, 4)
        assert sw.shape == (16, 4)
        assert hf0.shape[0] == 4 and hs0.shape[0] == 4
        x2, _, _, _, _ = loader.next_batch(device="cpu")
        assert x2["self"].shape[:2] == (16, 4)
    finally:
        loader.close()
        ring.close()

    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["PYTHONPATH"] = str(ROOT / "python")
    proc = subprocess.run(
        [sys.executable, "-m", "soku_ai.bc_v14", "--help"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert "--ring-blocks" in proc.stdout and "--calibrate-final" in proc.stdout


def test_wave_a7_anon_split_oki_finish_and_k_alignment(tmp_path):
    """Verify Wave A7 fixes:
      - Anonymous match split identity preserved across make_v14_split -> stem-only / sha256 Block.matches
      - Post-combo oki_value measured from combo end (ignoring combo damage) & combo_finish uses limit>=100
      - K>0 be_pre oversampling shifts cleanly & align_my_cast_legality_for_k remaps CycleCard rotations and masks consumed hands."""
    import make_v14_split as MVS
    from soku_ai import bc_v14 as BC14
    from soku_ai import model_v14 as M14

    # 1. Anonymous val preservation across sha256 AND stem-only Block.matches
    anon_rows = [
        {"id": f"anon_{i}", "sha256": f"sha_anon_{i:04d}", "p1_pid": 0, "p2_pid": 0, "p1_char": i % 20, "p2_char": (i + 1) % 20}
        for i in range(40)
    ]
    split = MVS.build_zero_overlap_split(anon_rows, val_frac=0.25, seed=14, max_drop_frac=0.20)
    sm_p = tmp_path / "anon_split.json"
    sm_p.write_text(json.dumps(split), encoding="utf-8")
    sm = ST14.load_split_manifest(sm_p)
    val_count = 0
    for r in anon_rows:
        r0 = ST14.match_split_role(r, split_manifest=sm)
        r_sha = ST14.match_split_role({"p1_pid": 0, "p2_pid": 0, "stem": r["id"], "sha256": r["sha256"]}, split_manifest=sm)
        r_stem = ST14.match_split_role({"p1_pid": 0, "p2_pid": 0, "stem": r["id"]}, split_manifest=sm)
        assert r0 == r_sha == r_stem
        if r0 == "val":
            val_count += 1
    assert val_count > 0

    # 2. User counterexample: frame 1..69 deals +1000 dmg, combo ends frame 70, frame 108 self takes -500 -> oki_value == -0.1 (NOT +0.2)!
    L_tot = 220
    act_m = np.zeros(L_tot, dtype=np.int64)
    hits_m = np.zeros(L_tot, dtype=np.int64)
    hp_m = np.full(L_tot, 10000, dtype=np.int64)
    act_o = np.zeros(L_tot, dtype=np.int64)
    hp_o = np.full(L_tot, 10000, dtype=np.int64)
    lim_o = np.zeros(L_tot, dtype=np.int64)

    act_o[1:70] = 50
    hits_m[1:70] = 1
    hits_m[20:70] = 2
    hp_o[20:] = 9000   # +1000 dealt during combo
    act_o[70] = 180    # air-tech at combo end
    lim_o[65:71] = 100 # true LIM100
    hp_m[108:] = 9500  # opponent punishes after combo end (-500 net)

    ct = BC14.compute_combo_aux_targets(act_m, hits_m, hp_m, act_o, hp_o, limit_o=lim_o, L_obs=L_tot)
    assert bool(ct["oki_ok"][1]) is True
    assert float(ct["oki_value"][1, 0]) == pytest.approx(-500.0 / 5000.0)
    assert float(ct["oki_value"][1, 1]) == pytest.approx(-500.0 / 5000.0)
    assert int(ct["combo_finish"][1]) == 1  # LIM100 via real limit>=100 (even with hits==2 < 4!)

    # Knockdown vs low-limit air-tech vs KO
    lim_o2 = np.zeros(L_tot, dtype=np.int64)
    lim_o2[65:71] = 40
    ct_air = BC14.compute_combo_aux_targets(act_m, hits_m, hp_m, act_o, hp_o, limit_o=lim_o2, L_obs=L_tot)
    assert int(ct_air["combo_finish"][1]) == 3  # air-tech (limit < 100)
    act_o_kd = act_o.copy(); act_o_kd[70] = 97
    ct_kd = BC14.compute_combo_aux_targets(act_m, hits_m, hp_m, act_o_kd, hp_o, limit_o=lim_o2, L_obs=L_tot)
    assert int(ct_kd["combo_finish"][1]) == 2
    hp_o_ko = hp_o.copy(); hp_o_ko[70:] = 0
    ct_ko = BC14.compute_combo_aux_targets(act_m, hits_m, hp_m, act_o_kd, hp_o_ko, limit_o=lim_o2, L_obs=L_tot)
    assert int(ct_ko["combo_finish"][1]) == 0 and bool(ct_ko["oki_ok"][1]) is False

    # 3. K=4 be_pre oversampling shift + CycleCard remap & consumed-hand mask in align_my_cast_legality_for_k
    bdir = _make_on_disk_v14_block(tmp_path / "k4_blk")
    blk = Block(bdir, mmap=False)
    K_seg = 4
    L = 30
    t_obs = np.arange(L, dtype=np.int64)
    g_me = 10 + t_obs
    s_off = int(AS14.CARD_STATIC_DIM)
    cs_t = np.zeros((L, 10, int(AS14.CARD_SLOT_DIM)), dtype=np.float32)

    # Mock match cards on segment [10..60): t=5 rotated 1 slot left by CycleCard; t=6 consumed card (unmappable!)
    me_cards_seg = np.tile(np.array([101, 203, 102, 103, 104], dtype=np.int64), (50, 1))
    # Inject CycleCard rotation at t=5 + K_seg (=9): [203, 102, 103, 104, 101] (front=203, Reimu cost=3 on card 203)
    me_cards_seg[5 + K_seg] = [203, 102, 103, 104, 101]
    blk.cache.p_cards[10 + 5 + K_seg, 0] = [203, 102, 103, 104, 101]
    blk.x.p_card_cost[10 + 5 + K_seg, 0, 0] = 3
    # Consumed hand at t=6 + K_seg (=10): only 4 cards left -> ambiguous/consumed -> m1_my False!
    me_cards_seg[6 + K_seg] = [203, 102, 103, 104, 0xFFFF]
    blk.cache.p_cards[10 + 6 + K_seg, 0] = [203, 102, 103, 104, 0xFFFF]
    blk.x.p_card_cost[10 + 6 + K_seg, 0, 0] = 3

    shifted_intent = np.zeros(L, dtype=np.int64)
    shifted_intent[5] = M14.USE_CARD_INTENT
    shifted_intent[6] = M14.USE_CARD_INTENT
    card_ready = np.ones(L, dtype=bool)
    my_ch1, m1_my = BC14.align_my_cast_legality_for_k(
        blk, g_me, 0, K_seg, cs_t, me_cards_seg, t_obs, shifted_intent, card_ready, s_off,
    )
    # At t=5, execution slots [0,1,2] ([203,102,103]) remap back to decision slots [1,2,3] at t!
    assert bool(m1_my[5].all()) is True
    assert my_ch1[5].tolist() == [False, True, True, True, False]
    # At t=6, hand size changed -> cleanly masked out!
    assert bool(m1_my[6].any()) is False

    # K_seg=4 be_pre oversampling shifts blockstun window backward by 4 decision frames
    act_be = np.zeros(50, dtype=np.int64)
    act_be[20:36] = 155
    act_be[36:42] = 220  # BE onset at u=36 -> execution window u=24..35 -> decision window t=20..31!
    be0 = BC14.compute_be_pre_mask(act_be, L_obs=len(act_be))
    be4 = be0[K_seg : K_seg + 40]
    assert bool(be4[20]) is True and bool(be4[31]) is True and bool(be4[32]) is False



def test_v14_card_cost_k0_vs_k2_weather_parity(tmp_path: Path):
    """Exact same cast event at u must produce identical cost & readiness across K=0, 2, 4 and all weathers."""
    import soku_ai.assemble_v14 as AS14
    import soku_ai.bc_v14 as BC14
    import soku_ai.model_v14 as M14
    from soku_ai.blocks_v13 import Block
    from soku_ai.weather_table import AURORA, CLEAR, CLOUDY, MOUNTAIN_VAPOR

    SPRING_HAZE = 5
    bdir = _make_on_disk_v14_block(tmp_path / "k_weather_blk")
    blk = Block(bdir, mmap=False)
    blk.cache.p_i8[:, :, 1] = 0  # Reimu
    blk.cache.p_u16[:, 0, 0] = 0
    blk.cache.p_f32[:, 0, 1] = 0.0
    blk.x.p_frame_flags[:, 0] = 0x20
    blk.x.p_hitstop[:, 0] = 0
    blk.x.p_card_cost[:, 0, 0] = 3  # spell cost 3 -> 2 under Cloudy(2), still 3 under Spring Haze(5)
    blk.cache.p_cards[:, 0] = [207, 102, 103, 104, 105]

    cases = [
        (30, CLOUDY, 2, 2, 2),         # Cloudy active -> cost=2
        (45, SPRING_HAZE, 5, 2, 3),    # Spring Haze (id=5 != CLOUDY!) -> cost=3
        (60, CLOUDY, AURORA, 2, 3),    # Aurora masks Cloudy -> cost=3
        (75, CLOUDY, 2, 1, 2),         # Cloudy in ms=1 -> cost=2 (consistent with _assemble_v14_core!)
        (90, CLEAR, 21, 2, 3),         # Clear -> cost=3
    ]
    s_off = int(AS14.CARD_STATIC_DIM)
    mc = np.asarray(blk.cache.p_cards[0:120, 0], dtype=np.int64)
    for u_abs, w, disp, ms, exp_cost in cases:
        blk.cache.frame_meta[u_abs - 5 : u_abs + 2, 0] = w
        blk.cache.frame_meta[u_abs - 5 : u_abs + 2, 1] = disp
        blk.cache.frame_meta[u_abs - 5 : u_abs + 2, 5] = ms

    for u_abs, w, disp, ms, exp_cost in cases:
        outputs = []
        for K_seg in (0, 2, 4):
            t_abs = u_abs - K_seg
            g_me = np.array([t_abs], dtype=np.int64)
            xb = AS14.assemble_v14(blk, g_me, np.array([0], np.int64), g_me, np.array([True]), K=np.array([K_seg], np.int64))
            cs = xb["card_slots"]
            cr = (cs[:, 0, s_off + 13] > 0.5) if K_seg == 0 else AS14.usable_front_at_v14(blk, g_me + K_seg, 0)
            my_ch1, m1_my = BC14.align_my_cast_legality_for_k(
                blk, g_me, 0, K_seg, cs, mc, np.array([t_abs], dtype=np.int64),
                np.array([M14.USE_CARD_INTENT], dtype=np.int64), cr, s_off,
            )
            outputs.append((bool(cr[0]), bool(m1_my[0].all()), int(my_ch1[0].sum()), my_ch1[0].tolist()))
        assert all(o == (True, True, exp_cost, [i < exp_cost for i in range(5)]) for o in outputs), f"u={u_abs} w={w} disp={disp} ms={ms}: {outputs}"

    # Mountain Vapor activating during K=2 delay must mask payment slots (m1_my=False)
    blk.cache.frame_meta[100:103, 0] = CLEAR
    blk.cache.frame_meta[102:105, 0] = MOUNTAIN_VAPOR
    cr_mv = AS14.usable_front_at_v14(blk, np.array([102], dtype=np.int64), 0)
    xb_mv = AS14.assemble_v14(blk, np.array([100], dtype=np.int64), np.array([0], np.int64), np.array([100], np.int64), np.array([True]), K=np.array([2], np.int64))
    _, m1_mv = BC14.align_my_cast_legality_for_k(
        blk, np.array([100], dtype=np.int64), 0, 2, xb_mv["card_slots"], mc, np.array([100], np.int64),
        np.array([M14.USE_CARD_INTENT], dtype=np.int64), cr_mv, s_off,
    )
    assert bool(cr_mv[0]) is True
    assert bool(m1_mv[0].any()) is False


def test_v14_combo_ko_boundary_and_stale_stores_invalidation(tmp_path: Path):
    """Real KO at segment boundary g1+1 gets KO label; non-KO drop before lethal frame does not; v14.2 stores rejected."""
    import soku_ai.assemble_v14 as AS14
    import soku_ai.bc_v14 as BC14
    import soku_ai.bc_v14_stream as ST14
    from soku_ai.blocks_v13 import Block
    from soku_ai.wire_cache import playable_segments_from_cache

    bdir = _make_on_disk_v14_block(tmp_path / "ko_blk")
    blk = Block(bdir, mmap=False)
    # Match 0 spans [0..120), Match 1 spans [120..240)
    # Clear fixture's default round_idx/wins changes so playable segments stay contiguous
    blk.cache.frame_meta[:, 6] = 0
    blk.cache.frame_meta[:, 7] = 0
    blk.cache.frame_meta[:, 8] = 0
    # Match 0: Round ends with lethal KO at g=95 (playable segment ends at g1=94)!
    blk.cache.frame_meta[0:95, 5] = 2
    blk.cache.frame_meta[95:120, 5] = 3
    blk.cache.frame_meta[95:120, 7] = 1
    blk.cache.p_i16[0:95, 1, 0] = 8000
    blk.cache.p_i16[30:94, 1, 0] = 600
    blk.cache.p_i16[94, 1, 0] = 200
    blk.cache.p_i16[95:120, 1, 0] = 0
    blk.cache.p_u16[:, :, 0] = 0
    blk.cache.p_u16[40:95, 1, 0] = 55   # in hitstun through last playable frame 94
    blk.cache.p_u16[95:120, 1, 0] = 71  # knockdown/KO anim
    blk.cache.p_u16[:, :, 8] = 0
    blk.cache.p_u16[40:96, 0, 8] = 3

    # Match 1: Combo drops at g=200 (opp returns to neutral act=0), separate stray KO later at 210 -> NOT KO for combo 150..199!
    blk.cache.frame_meta[120:210, 5] = 2
    blk.cache.frame_meta[210:240, 5] = 3
    blk.cache.frame_meta[210:240, 7] = 1
    blk.cache.p_i16[120:210, 1, 0] = 500
    blk.cache.p_i16[210:240, 1, 0] = 0
    blk.cache.p_u16[150:200, 1, 0] = 55
    blk.cache.p_u16[150:200, 0, 8] = 2
    blk.cache.p_u16[200:210, 1, 0] = 0  # dropped!

    np.save(bdir / "frame_meta.npy", blk.cache.frame_meta, allow_pickle=False)
    np.save(bdir / "p_i16.npy", blk.cache.p_i16, allow_pickle=False)
    np.save(bdir / "p_u16.npy", blk.cache.p_u16, allow_pickle=False)
    blk = Block(bdir, mmap=False)

    segs0 = playable_segments_from_cache(blk.cache, 0, 120)
    assert segs0 == [(0, 94)]
    ct0 = BC14.combo_aux_targets_from_block(blk, 0, 94, 0, 94, f1=120)
    assert bool(ct0["combo_mask"][40]) is True
    assert int(ct0["combo_finish"][40]) == 0
    assert bool(ct0["oki_ok"][40]) is False
    assert float(ct0["combo_return"][40]) == pytest.approx(600.0 / 5000.0)
    assert int(ct0["combo_continue"][93]) == 1

    segs1 = playable_segments_from_cache(blk.cache, 120, 240)
    assert segs1 == [(0, 89)]  # 120..209
    ct1 = BC14.combo_aux_targets_from_block(blk, 120, 209, 0, 89, f1=240)
    assert bool(ct1["combo_mask"][30]) is True
    assert int(ct1["combo_finish"][30]) == 4  # dropped to neutral before KO!

    # Build stores_v14.3 and verify KO label is persisted cleanly
    meta = BVS.build_stores_for_block(bdir, seed=14, workers=1)
    assert meta["version"] == BVS.STORES_VERSION == AS14.STORES_V14_VERSION == "stores_v14.3"
    cf_store = np.load(bdir / "stores_v14" / "labels_k0_seed14" / "combo_finish.npy")
    assert int(cf_store[40, 0]) == 0
    assert int(cf_store[150, 0]) == 4

    # Poison version back to stale "stores_v14.2" + wrong combo_finish=4 -> MUST be invalidated cleanly!
    st_meta_p = bdir / "stores_v14" / "stores_v14.json"
    bad_meta = json.loads(st_meta_p.read_text(encoding="utf-8"))
    bad_meta["version"] = "stores_v14.2"
    st_meta_p.write_text(json.dumps(bad_meta), encoding="utf-8")
    cf_poison = cf_store.copy()
    cf_poison[40, 0] = 4
    np.save(bdir / "stores_v14" / "labels_k0_seed14" / "combo_finish.npy", cf_poison)

    blk_stale = Block(bdir, mmap=False)
    assert AS14._stores_v14(blk_stale) is None
    assert ST14._stores_labels(blk_stale, 14) is None
    ep0 = ST14.assemble_episode_v14(
        blk_stale, blk_stale.matches[0], 0,
        rng=np.random.default_rng(14), fixed_k=0, seed=14, sample_net_lag=False,
    )
    assert ep0 is not None
    assert int(ep0.tg_seq["combo_finish"][40]) == 0


def test_v14_stores_labels_multi_seed_isolation(tmp_path: Path):
    """Switching seed on the same Block instance (both hit->miss and miss->hit) must never leak labels or poison cache."""
    import soku_ai.bc_v14_stream as ST14
    from soku_ai.blocks_v13 import Block
    from scripts.build_v14_stores import build_stores_for_block

    bdir = _make_on_disk_v14_block(tmp_path / "seed_iso_blk")
    build_stores_for_block(bdir, seed=14, workers=1)

    # Direction 1: hit (seed=14) -> miss (seed=29) on ONE Block instance
    blk1 = Block(bdir, mmap=False)
    st14 = ST14._stores_labels(blk1, 14)
    st29 = ST14._stores_labels(blk1, 29)
    assert st14 is not None
    assert st29 is None

    ep_cached_off = ST14.assemble_episode_v14(
        blk1, blk1.matches[0], 0, rng=np.random.default_rng(29), seed=29,
        sample_k=False, sample_net_lag=False, use_stores=False,
    )
    ep_on_miss = ST14.assemble_episode_v14(
        blk1, blk1.matches[0], 0, rng=np.random.default_rng(29), seed=29,
        sample_k=False, sample_net_lag=False, use_stores=True,
    )
    assert ep_cached_off is not None and ep_on_miss is not None
    for k in ("sup", "intent", "dir", "combo_finish", "opp8"):
        np.testing.assert_array_equal(ep_on_miss.tg_seq[k], ep_cached_off.tg_seq[k])

    # Direction 2: miss (seed=29) -> hit (seed=14) must NOT poison subsequent seed=14 lookup
    blk2 = Block(bdir, mmap=False)
    assert ST14._stores_labels(blk2, 29) is None
    st14_after = ST14._stores_labels(blk2, 14)
    assert st14_after is not None
    assert "intent" in st14_after and "combo_finish" in st14_after


def test_v14_weather_override_mv_hand_mask_live_parity(tmp_path: Path):
    """assemble_v14(..., weather_override=...) and LiveV14.features() must agree on Mountain Vapor own/opp masking."""
    import soku_ai.assemble_v14 as AS14
    from soku_ai.blocks_v13 import Block
    from soku_ai.live_v14 import LiveV14
    from soku_ai.weather_table import AURORA, CLEAR, MOUNTAIN_VAPOR
    from tests.test_v14_live import _real_block_frame_to_wire

    bdir = _make_on_disk_v14_block(tmp_path / "mv_ovr_blk")
    blk = Block(bdir, mmap=False)
    blk.cache.p_i8[:, 0, 1] = 0
    blk.cache.p_cards[:, 0] = [206, 102, 103, 104, 105]  # Reimu cost-4 spell 206 -> visible card_idx > 0 when unmasked
    blk.x.p_card_cost[:, 0, 0] = 4
    np.save(bdir / "p_i8.npy", blk.cache.p_i8, allow_pickle=False)
    np.save(bdir / "p_cards.npy", blk.cache.p_cards, allow_pickle=False)
    np.save(bdir / "ext_p_card_cost.npy", blk.x.p_card_cost, allow_pickle=False)
    blk = Block(bdir, mmap=False)

    s_off = int(AS14.CARD_STATIC_DIM)
    g = 30
    scenarios = [
        (CLEAR, MOUNTAIN_VAPOR, MOUNTAIN_VAPOR, 500, True),  # Raw Clear -> override MV
        (MOUNTAIN_VAPOR, CLEAR, CLEAR, 0, False),           # Raw MV -> override Clear
        (CLEAR, MOUNTAIN_VAPOR, AURORA, 500, True),         # Raw Clear -> override true MV masked under Aurora HUD
    ]
    for raw_w, ov_w, ov_disp, ov_cnt, exp_mv in scenarios:
        blk.cache.frame_meta[g, 0] = raw_w
        blk.cache.frame_meta[g, 1] = raw_w
        blk.cache.frame_meta[g, 2] = 500 if raw_w == MOUNTAIN_VAPOR else 0
        xb = AS14.assemble_v14(
            blk, np.array([g], np.int64), np.array([0], np.int64),
            np.array([g], np.int64), np.array([True]),
            weather_override=(ov_w, ov_disp, ov_cnt),
        )
        import dataclasses as _dc
        f_g, e_g = _real_block_frame_to_wire(blk, g)
        f_ovr = _dc.replace(f_g, weather=ov_w, displayed_weather=ov_disp, weather_counter=ov_cnt)
        lv = LiveV14()
        lv.new_segment()
        lv.push(f_ovr, e_g)
        lx = lv.features(0, 0, 0, ())

        b_cid0 = int(xb["card_idx"][0, 0])
        l_cid0 = int(lx["card_idx"][0, 0])
        b_mv0 = float(xb["card_slots"][0, 0, s_off + 12])
        l_mv0 = float(lx["card_slots"][0, 0, s_off + 12])
        b_cost0 = float(xb["card_slots"][0, 0, s_off + 1])
        l_cost0 = float(lx["card_slots"][0, 0, s_off + 1])

        assert b_cid0 == l_cid0, f"{raw_w}->{ov_w}/{ov_disp}: {b_cid0} vs {l_cid0}"
        assert b_mv0 == l_mv0 == (1.0 if exp_mv else 0.0)
        assert b_cost0 == pytest.approx(l_cost0)
        assert (b_cid0 == 0) is exp_mv
        assert (b_cost0 == 0.0) if exp_mv else (b_cost0 == pytest.approx(4.0 / 5.0))
