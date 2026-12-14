"""Build lightweight per-block V14 precomputed stores (`<block_dir>/stores_v14/`) to accelerate BC v14.

Precomputes per-frame / per-object caches for one `extcols_v2` (or `extcols_v1`) block directory:
  - `opp_prof_v14.npy`    float16 [F, 2, 48]   causal OpponentProfileV14 per match
  - `pub_cards_v14.npy`   float16 [F, 2, 4]    public HUD card usage counts per match
  - `bullet_cls_v14.npy`  int8    [F, 2]       segment-bounded enemy-object contact horizon class (-1..3)
  - `obj_kn4.npy`         float16 [E, 4]       game_knowledge object properties per ext object row
  - `obj_act3.npy`        float16 [E, 3]       object_activation probabilities per ext object row
  - `labels_k0_seed14/`   compact per-frame K=0 `v14_action.build_labels_v14` + segment aux arrays
  - `stores_v14.json`     schema version `"stores_v14.2"` and metadata

Usage:
  python scripts/build_v14_stores.py --block /tmp/v14_work/part0_000/blk --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from soku_ai import assemble_v14 as AS14  # noqa: E402
from soku_ai import bc_v13 as BC13  # noqa: E402
from soku_ai import bc_v14 as BC14  # noqa: E402
from soku_ai import v14_action as A14  # noqa: E402
from soku_ai.blocks_v13 import Block  # noqa: E402
from soku_ai.game_knowledge import knowledge  # noqa: E402
from soku_ai.model_v12 import object_activation  # noqa: E402
from soku_ai.opp_pred import ACTION_CLASS_V14_LUT  # noqa: E402
from soku_ai.opponent_profile_v14 import profile_match_v14  # noqa: E402
from soku_ai.wire_cache import playable_segments_from_cache  # noqa: E402

STORES_VERSION = "stores_v14.2"
DEFAULT_SEED = 14


def _object_stores(block: Block, obj_chunk: int = 500_000) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(obj_kn4 float16 [E,4], obj_act3 float16 [E,3])` in bounded memory chunks."""
    x, c = block.x, block.cache
    E = len(x.o_action)
    kn4_out = np.zeros((E, 4), dtype=np.float16)
    act3_out = np.zeros((E, 3), dtype=np.float16)
    if E == 0:
        return kn4_out, act3_out

    # Map every object row 0..E-1 -> (frame f, side s)
    st = np.asarray(x.obj_start, dtype=np.int64).reshape(-1)
    cn = np.asarray(x.obj_count, dtype=np.int64).reshape(-1)
    tot = int(cn.sum())
    frame_of = np.zeros(E, dtype=np.int64)
    side_of = np.zeros(E, dtype=np.int64)
    if tot > 0:
        fs = np.repeat(np.arange(len(st), dtype=np.int64), cn)
        offsets = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(cn) - cn, cn)
        rows = np.repeat(st, cn) + offsets
        frame_of[rows] = fs // 2
        side_of[rows] = fs % 2

    kn = knowledge()
    chars_all = np.asarray(c.p_i8[:, :, 1], dtype=np.int64)
    for a in range(0, E, obj_chunk):
        b = min(a + obj_chunk, E)
        f = frame_of[a:b]
        s = side_of[a:b]
        ch = chars_all[f, s]
        act = np.asarray(x.o_action[a:b], dtype=np.int64)
        img = np.asarray(x.o_image[a:b], dtype=np.int64) & 0xFFFF
        fr = np.asarray(x.o_frame[a:b], dtype=np.int64)
        na = np.asarray(x.o_n_attack[a:b], dtype=np.int64)
        ff = np.asarray(x.o_frame_flags[a:b], dtype=np.int64)
        af = np.asarray(x.o_attack_flags[a:b], dtype=np.int64)
        m = np.ones(b - a, dtype=bool)
        kn4_out[a:b] = kn.objects(m, ch, act, img, fr, ff, af).astype(np.float16)
        act3_out[a:b] = object_activation(m, ch, act, fr, na).astype(np.float16)
    return kn4_out, act3_out


def build_stores_for_block(block_dir: str | Path, *, seed: int = DEFAULT_SEED, workers: int = 4) -> dict:
    """Precompute and save `stores_v14/` inside `block_dir`. Safe & deterministic."""
    t0 = time.monotonic()
    bdir = Path(block_dir)
    out_dir = bdir / "stores_v14"
    lab_dir = out_dir / f"labels_k0_seed{int(seed)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    # Clear completion marker while rebuilding
    meta_path = out_dir / "stores_v14.json"
    meta_path.unlink(missing_ok=True)

    block = Block(bdir, mmap=True)
    F = int(block.n_frames)
    E = int(len(block.x.o_action))
    c, x = block.cache, block.x

    opp_prof = np.zeros((F, 2, 48), dtype=np.float16)
    pub_cards = np.zeros((F, 2, 4), dtype=np.float16)
    bullet_cls = np.full((F, 2), -1, dtype=np.int8)

    # Labels & aux stores per frame [F, 2]
    seg_start = np.full((F, 2), -1, dtype=np.int32)
    seg_end = np.full((F, 2), -1, dtype=np.int32)
    g_opp_arr = np.zeros((F, 2), dtype=np.int32)
    ready_arr = np.zeros((F, 2), dtype=bool)
    sup_arr = np.zeros((F, 2), dtype=bool)
    h_sup_arr = np.zeros((F, 2), dtype=bool)
    intent_arr = np.zeros((F, 2), dtype=np.uint8)
    dir_arr = np.zeros((F, 2), dtype=np.uint8)
    chord_arr = np.zeros((F, 2), dtype=np.uint8)
    use_d_arr = np.zeros((F, 2), dtype=np.uint8)
    skill_bc_arr = np.zeros((F, 2), dtype=np.uint8)
    hold_arr = np.zeros((F, 2), dtype=np.uint8)
    cmin_arr = np.zeros((F, 2), dtype=np.int8)
    dir_onset_arr = np.zeros((F, 2), dtype=bool)
    cancel_win_arr = np.zeros((F, 2), dtype=bool)
    intr_arr = np.zeros((F, 2), dtype=bool)
    opp8_arr = np.full((F, 2), -1, dtype=np.int8)
    opp15_arr = np.full((F, 2), -1, dtype=np.int8)
    risk_bits_arr = np.zeros((F, 2), dtype=np.uint8)  # bit0..2=risk[0..2], bit7=risk_ok
    hp60_arr = np.zeros((F, 2), dtype=np.float16)
    hp60_ok_arr = np.zeros((F, 2), dtype=bool)
    combo_mask_arr = np.zeros((F, 2), dtype=bool)
    combo_continue_arr = np.full((F, 2), -1, dtype=np.int8)
    combo_finish_arr = np.full((F, 2), -1, dtype=np.int8)
    combo_return_arr = np.zeros((F, 2), dtype=np.float16)
    oki_value_arr = np.zeros((F, 2, 2), dtype=np.float16)
    oki_ok_arr = np.zeros((F, 2), dtype=bool)
    cancel_branch_arr = np.full((F, 2), -1, dtype=np.int8)

    kn = knowledge()

    def _process_match(m):
        f0, f1 = int(m["frame_start"]), int(m["frame_end"])
        opp_prof[f0:f1] = profile_match_v14(block, f0, f1).astype(np.float16)
        pub_cards[f0:f1] = AS14.public_card_usage_match(block, f0, f1).astype(np.float16)
        segs = playable_segments_from_cache(c, f0, f1)
        if not segs:
            return
        for ss, se in segs:
            L_raw = se - ss
            if L_raw < 2:
                continue
            g0, g1 = f0 + ss, f0 + se
            L = L_raw - 1  # build_labels_v14 builds L = len(act) - 1 items (`g0 .. g1 - 2` plus tail frame `g1 - 1`)
            act_all = np.asarray(c.p_u16[g0:g1, :, 0], dtype=np.int64)
            hits_all = np.asarray(c.p_u16[g0:g1, :, 8], dtype=np.int64)
            hp_all = np.asarray(c.p_i16[g0:g1, :, 0], dtype=np.int64)
            ext_ok_raw = np.asarray(x.ok[g0:g1], dtype=bool)
            g_all = np.arange(g0, g1, dtype=np.int64)

            for side in (0, 1):
                opp = 1 - side
                # Bullet horizon class (segment bounded)
                contact = AS14.enemy_object_contact(block, g_all, side)
                bcls = BC13.bullet_classes(contact, ext_ok_raw)
                bullet_cls[g0:g1, side] = bcls.astype(np.int8)

                # K=0 execution labels + delayed view
                lab0 = A14.build_labels_v14(block, f0, f1, side, ss, se, K=0, seed=seed, kn=kn)
                n = int(len(lab0["intent"]))
                if n > 0:
                    s0, s1 = g0, g0 + n
                    seg_start[g0:g1, side] = g0
                    seg_end[g0:g1, side] = g1
                    g_opp_arr[s0:s1, side] = np.asarray(lab0["g_opp"][:n], dtype=np.int32)
                    ready_arr[s0:s1, side] = np.asarray(lab0["ready"][:n], dtype=bool)
                    sup_arr[s0:s1, side] = np.asarray(lab0["sup"], dtype=bool)
                    h_sup_arr[s0:s1, side] = np.asarray(lab0["h_sup"], dtype=bool)
                    intent_arr[s0:s1, side] = np.asarray(lab0["intent"], dtype=np.uint8)
                    dir_arr[s0:s1, side] = np.asarray(lab0["dir"], dtype=np.uint8)
                    chord_arr[s0:s1, side] = np.asarray(lab0["chord"], dtype=np.uint8)
                    use_d_arr[s0:s1, side] = np.asarray(lab0["use_d"], dtype=np.uint8)
                    skill_bc_arr[s0:s1, side] = np.asarray(lab0["skill_bc"], dtype=np.uint8)
                    hold_arr[s0:s1, side] = np.asarray(lab0["hold"], dtype=np.uint8)
                    cmin_arr[s0:s1, side] = np.asarray(lab0["cmin"], dtype=np.int8)
                    dir_onset_arr[s0:s1, side] = np.asarray(lab0["dir_onset_mask"], dtype=bool)
                    cancel_win_arr[s0:s1, side] = np.asarray(lab0["cancellable_window_mask"], dtype=bool)
                    intr_arr[s0:s1, side] = np.asarray(lab0["intr"], dtype=bool)

                # Per-frame aux targets indexed by t in 0..L_raw-1 (segment-bounded)
                idx = np.arange(L_raw, dtype=np.int64)
                j8 = np.minimum(idx + 8, L_raw - 1)
                ok8 = (idx + 8) < L_raw
                j15 = np.minimum(idx + 15, L_raw - 1)
                ok15 = (idx + 15) < L_raw
                opp8_arr[g0:g1, side] = np.where(ok8, ACTION_CLASS_V14_LUT[np.clip(act_all[j8, opp], 0, 1023)], -1).astype(np.int8)
                opp15_arr[g0:g1, side] = np.where(ok15, ACTION_CLASS_V14_LUT[np.clip(act_all[j15, opp], 0, 1023)], -1).astype(np.int8)

                r0 = np.zeros(L_raw, dtype=bool)
                r1 = np.zeros(L_raw, dtype=bool)
                r2 = np.zeros(L_raw, dtype=bool)
                for k in range(1, 21):
                    jk = np.minimum(idx + k, L_raw - 1)
                    okk = (idx + k) < L_raw
                    r0 |= okk & (hp_all[jk, side] < hp_all[idx, side])
                    r1 |= okk & ((act_all[jk, side] == 143) | (act_all[jk, side] == 145))
                    r2 |= okk & (hp_all[jk, opp] < hp_all[idx, opp])
                rok = (idx + 20) < L_raw
                rbits = r0.astype(np.uint8) | (r1.astype(np.uint8) << 1) | (r2.astype(np.uint8) << 2) | (rok.astype(np.uint8) << 7)
                risk_bits_arr[g0:g1, side] = rbits

                j60 = np.minimum(idx + 60, L_raw - 1)
                ok60 = (idx + 60) < L_raw
                diff = hp_all[:, side] - hp_all[:, opp]
                hp60_arr[g0:g1, side] = np.where(ok60, (diff[j60] - diff) / 10000.0, 0.0).astype(np.float16)
                hp60_ok_arr[g0:g1, side] = ok60

                limit_all = np.asarray(c.p_u16[g0:g1, :, 6], dtype=np.int64) if c.p_u16.shape[2] > 6 else None
                ct = BC14.compute_combo_aux_targets(
                    act_all[:, side], hits_all[:, side], hp_all[:, side],
                    act_all[:, opp], hp_all[:, opp],
                    limit_o=limit_all[:, opp] if limit_all is not None else None,
                    L_obs=L_raw,
                )
                combo_mask_arr[g0:g1, side] = ct["combo_mask"]
                combo_continue_arr[g0:g1, side] = ct["combo_continue"].astype(np.int8)
                combo_finish_arr[g0:g1, side] = ct["combo_finish"].astype(np.int8)
                combo_return_arr[g0:g1, side] = ct["combo_return"].astype(np.float16)
                oki_value_arr[g0:g1, side] = ct["oki_value"].astype(np.float16)
                oki_ok_arr[g0:g1, side] = ct["oki_ok"]
                cancel_branch_arr[g0:g1, side] = ct["cancel_branch"].astype(np.int8)

    n_w = max(1, int(workers))
    if n_w > 1 and len(block.matches) > 1:
        with ThreadPoolExecutor(max_workers=n_w) as ex:
            list(ex.map(_process_match, block.matches))
    else:
        for m in block.matches:
            _process_match(m)

    obj_kn4, obj_act3 = _object_stores(block)

    np.save(out_dir / "opp_prof_v14.npy", opp_prof)
    np.save(out_dir / "pub_cards_v14.npy", pub_cards)
    np.save(out_dir / "bullet_cls_v14.npy", bullet_cls)
    np.save(out_dir / "obj_kn4.npy", obj_kn4)
    np.save(out_dir / "obj_act3.npy", obj_act3)

    for name, arr in (
        ("seg_start", seg_start),
        ("seg_end", seg_end),
        ("g_opp", g_opp_arr),
        ("ready", ready_arr),
        ("sup", sup_arr),
        ("h_sup", h_sup_arr),
        ("intent", intent_arr),
        ("dir", dir_arr),
        ("chord", chord_arr),
        ("use_d", use_d_arr),
        ("skill_bc", skill_bc_arr),
        ("hold", hold_arr),
        ("cmin", cmin_arr),
        ("dir_onset_mask", dir_onset_arr),
        ("cancellable_window_mask", cancel_win_arr),
        ("intr", intr_arr),
        ("opp8", opp8_arr),
        ("opp15", opp15_arr),
        ("risk_bits", risk_bits_arr),
        ("hp60", hp60_arr),
        ("hp60_ok", hp60_ok_arr),
        ("combo_mask", combo_mask_arr),
        ("combo_continue", combo_continue_arr),
        ("combo_finish", combo_finish_arr),
        ("combo_return", combo_return_arr),
        ("oki_value", oki_value_arr),
        ("oki_ok", oki_ok_arr),
        ("cancel_branch", cancel_branch_arr),
    ):
        np.save(lab_dir / f"{name}.npy", arr)

    info = dict(
        version=STORES_VERSION,
        seed=int(seed),
        n_frames=F,
        n_objects=E,
        n_matches=len(block.matches),
        complete=True,
        seconds=round(time.monotonic() - t0, 2),
    )
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--block", required=True, help="uncompressed block directory")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    info = build_stores_for_block(a.block, seed=a.seed, workers=a.workers)
    print(json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
