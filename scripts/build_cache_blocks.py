"""Merge converted matches into memory-mappable cache blocks (format "extcols_v1" / "extcols_v2" with EXT_V14).

A block is one directory for `--block` matches (default 1000). Nothing in it is model specific: only decoded fields.

  RawWireCache files   frame_seq, frame_meta, p_f32, p_u16, p_cards, p_i16, p_i8, obj_offsets, obj_f32, obj_u8, obj_i16
                       (.npy) and manifest.json, written by soku_ai.wire_cache.build_raw_cache itself, so
                       `RawWireCache(block_dir)` opens the block (look shards up by stem; `path` is "<stem>.npz").
  Extension columns    every field protocol.decode_ext returns, one uncompressed .npy per field (F = frames of the
                       block, in the RawWireCache frame order; E = extension objects; B = boxes):
    per frame          ext_ok bool[F] (False: the match has no extension data), ext_time u32[F], ext_stage u8[F,3]
                       (stage, stage2, bgm), ext_flags u8[F], ext_obj_total u16[F,2]
    per frame, player  ext_p_<field>[F,2,...] for every ExtFighter field: frame image frame_flags attack_flags (u32),
                       hitstop time_stop sor_timer heal_timer (i16), n_attack n_hurt hurt_rot attack_rot correction
                       card_count key_valid tail_len (u8), combo_rate speed_power attack_power defense_power dolls
                       rod (f32), combo_limit card_gauge grimoires fans dragon_star drops drop_timer (u16),
                       card_cost u16[..,5], skills u8[..,16], tail u8[..,160], keys [..,8],
                       hurt / attack / attack_rot_box [..,5,4]
    V14 extension      when any frame carries EXT_V14 (format "extcols_v2"): ext_v14_ok bool[F] and ext_p_<field>[F,2,...]
                       for every ExtPlayerV14 field: deck_remaining hand_card_used has_spotlight charged_attack
                       skill_cancel_count (u8), confusion_timer stopwatch_timer red_hp melee_invul_timer
                       grab_invul_timer projectile_invul_timer river_mist_counter spell_stop_counter (i16),
                       magic_potion_timer flight_speed flight_angle river_mist_speed (f32),
                       superarmor_damage_taken (i32), skill_levels_raw u8[..,16], skill_cancels_used u8[..,5]
    objects            ext_obj_start u32[F,2], ext_obj_count u16[F,2]: the objects of player s on frame f are rows
                       start[f,s] .. start[f,s]+count[f,s] of ext_o_<field>[E] for every ExtObject field:
                       id frame image frame_flags attack_flags (u32), x y vx vy (f32), action (u16), hp hitstop
                       graze_counter projectile_hits (i16), direction collision_limit prev_collision_limit (i8),
                       n_attack n_hurt hurt_rot attack_rot active collision_type prev_collision_type (u8)
    boxes              ext_o_box_start u32[E], ext_o_box_n u8[E,3] (hurt, attack, rotated-attack boxes of the object,
                       in that order in the pool), ext_box [B,4] (left, top, right, bottom as stored)
                       `keys`, the fighter boxes and the box pool are int32 in the packet; a block stores them as int16
                       when every value of the block fits, else int32. The dtype of every file is in block.json.
  block.json           format "extcols_v2" (when EXT_V14 present) or "extcols_v1" (legacy), has_v14, dtypes, counts,
                       and per match: frame / extension-object / box ranges, p1_pid, p2_pid, ext, v14,
                       replay_nondeterministic.

Round trip: `--check N` re-decodes N random frames per block with protocol.decode_ext and compares every field
(including every ExtPlayerV14 field) with what the block holds (run automatically for every block; the build fails
on a difference).

  python scripts/build_cache_blocks.py --shards data/pro_shards_v3 --ext data/pro_ext_v2 \
      --out data/cache/pro_blocks --prefix part0 --workers 8
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FORMAT_V1 = "extcols_v1"
FORMAT_V2 = "extcols_v2"
FORMAT = FORMAT_V1

EXT_OBJ_V2 = 0x01
EXT_NET = 0x02
EXT_CONFIRMED = 0x04
EXT_V14 = 0x10
EXT_OBJ_V3 = 0x20

# The packed layouts of cpp/soku_bridge/wire.hpp (protocol.EXT_HEAD / EXT_PLAYER / EXT_OBJECT2 / EXT_PLAYER_V14).
HEAD_DT = np.dtype([("time", "<u4"), ("stage", "u1"), ("stage2", "u1"), ("bgm", "u1"), ("flags", "u1"),
                    ("total", "<u2", (2,)), ("count", "<u2", (2,))])
PLAYER_DT = np.dtype([
    ("frame", "<u4"), ("image", "<u4"), ("frame_flags", "<u4"), ("attack_flags", "<u4"), ("hitstop", "<i2"),
    ("n_attack", "u1"), ("n_hurt", "u1"), ("hurt_rot", "u1"), ("attack_rot", "u1"),
    ("hurt", "<i4", (5, 4)), ("attack", "<i4", (5, 4)), ("attack_rot_box", "<i4", (5, 4)),
    ("time_stop", "<i2"), ("correction", "u1"), ("card_count", "u1"), ("combo_rate", "<f4"),
    ("combo_limit", "<u2"), ("card_gauge", "<u2"), ("speed_power", "<f4"), ("attack_power", "<f4"),
    ("defense_power", "<f4"), ("card_cost", "<u2", (5,)), ("skills", "u1", (16,)),
    ("sor_timer", "<i2"), ("heal_timer", "<i2"), ("grimoires", "<u2"), ("fans", "<u2"), ("dolls", "<f4"),
    ("rod", "<f4"), ("dragon_star", "<u2"), ("drops", "<u2"), ("drop_timer", "<u2"), ("key_valid", "u1"),
    ("tail_len", "u1"), ("keys", "<i4", (8,)), ("tail", "u1", (160,))])
OBJ_DT = np.dtype([
    ("id", "<u4"), ("x", "<f4"), ("y", "<f4"), ("vx", "<f4"), ("vy", "<f4"), ("frame", "<u4"), ("image", "<u4"),
    ("frame_flags", "<u4"), ("attack_flags", "<u4"), ("action", "<u2"), ("hp", "<i2"), ("hitstop", "<i2"),
    ("direction", "i1"), ("n_attack", "u1"), ("n_hurt", "u1"), ("hurt_rot", "u1"), ("attack_rot", "u1"),
    ("active", "u1"), ("collision_type", "u1"), ("collision_limit", "i1"), ("prev_collision_type", "u1"),
    ("prev_collision_limit", "i1"), ("graze_counter", "<i2"), ("projectile_hits", "<i2")])
OBJ3_DT = np.dtype(list(OBJ_DT.descr) + [("sequence", "<u2"), ("pose", "<u2")])
V14_PLAYER_DT = np.dtype([
    ("deck_remaining", "u1"), ("hand_card_used", "u1"), ("has_spotlight", "u1"),
    ("confusion_timer", "<i2"), ("magic_potion_timer", "<f4"), ("stopwatch_timer", "<i2"),
    ("skill_levels_raw", "u1", (16,)),
    ("charged_attack", "u1"), ("red_hp", "<i2"), ("flight_speed", "<f4"), ("flight_angle", "<f4"),
    ("melee_invul_timer", "<i2"), ("grab_invul_timer", "<i2"), ("projectile_invul_timer", "<i2"),
    ("superarmor_damage_taken", "<i4"), ("skill_cancel_count", "u1"), ("skill_cancels_used", "u1", (5,)),
    ("river_mist_counter", "<i2"), ("river_mist_speed", "<f4"), ("spell_stop_counter", "<i2"),
])
assert (HEAD_DT.itemsize, PLAYER_DT.itemsize, OBJ_DT.itemsize, OBJ3_DT.itemsize, V14_PLAYER_DT.itemsize) == (16, 528, 56, 60, 62)
assert not set(PLAYER_DT.names).intersection(V14_PLAYER_DT.names)
NARROW = ("p_keys", "p_hurt", "p_attack", "p_attack_rot_box", "box")   # int32 in the packet, int16 when it fits
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def parse_match(ext_path):
    """Columns of one match from its extension file: dict of arrays (frames T, objects E, boxes B, optional EXT_V14)."""
    with np.load(ext_path, allow_pickle=False) as z:
        blob = np.asarray(z["ext"])
        offs = np.asarray(z["offsets"]).astype(np.int64)
    T = len(offs) - 1
    body0 = offs[:-1] + 16                       # every packet carries its 16-byte wire header
    fixed = HEAD_DT.itemsize + 2 * PLAYER_DT.itemsize
    if T and int((offs[1:] - offs[:-1]).min()) < 16 + fixed:
        raise ValueError("extension packet shorter than its fixed part")
    idx = body0[:, None] + np.arange(fixed)[None, :]
    rows = np.ascontiguousarray(blob[idx])
    head = rows[:, :16].copy().view(HEAD_DT)[:, 0]
    if T and not (head["flags"] & EXT_OBJ_V2).all():
        raise ValueError("extension packets without EXT_OBJ_V2")
    players = rows[:, 16:].copy().view(PLAYER_DT).reshape(T, 2)
    counts = head["count"].astype(np.int64)
    E = int(counts.sum())
    objs = np.zeros(E, dtype=OBJ_DT)
    o_seq = np.full(E, -1, dtype=np.int16)
    o_pose = np.full(E, -1, dtype=np.int16)
    has_any_obj3 = bool(T and (head["flags"] & EXT_OBJ_V3).any())
    box_start = np.zeros(E, dtype=np.int64)
    box_n = np.zeros((E, 3), dtype=np.uint8)
    boxes = []
    has_any_v14 = bool(T and (head["flags"] & EXT_V14).any())
    v14_ok = np.zeros(T, dtype=np.bool_)
    v14_players = np.zeros((T, 2), dtype=V14_PLAYER_DT) if has_any_v14 else None
    buf = blob.tobytes()
    e = nb = 0
    rec2 = OBJ_DT.itemsize
    rec3 = OBJ3_DT.itemsize
    v14_rec = 2 * V14_PLAYER_DT.itemsize
    flags_arr = head["flags"]
    for t in range(T):
        pos = int(body0[t]) + fixed
        end = int(offs[t + 1])
        fl = int(flags_arr[t])
        is_v3 = bool(fl & EXT_OBJ_V3)
        for _ in range(int(counts[t, 0] + counts[t, 1])):
            if is_v3:
                o3 = np.frombuffer(buf, dtype=OBJ3_DT, count=1, offset=pos)[0]
                pos += rec3
                for fn in OBJ_DT.names:
                    objs[e][fn] = o3[fn]
                o_seq[e] = np.int16(min(int(o3["sequence"]), 32767))
                o_pose[e] = np.int16(min(int(o3["pose"]), 32767))
                o = objs[e]
            else:
                o = np.frombuffer(buf, dtype=OBJ_DT, count=1, offset=pos)[0]
                pos += rec2
                objs[e] = o
            nh, na = min(int(o["n_hurt"]), 5), min(int(o["n_attack"]), 5)
            nr = int(POPCOUNT[int(o["attack_rot"]) & ((1 << na) - 1)])
            n = nh + na + nr
            objs[e] = o
            box_start[e] = nb
            box_n[e] = (nh, na, nr)
            if n:
                boxes.append(np.frombuffer(buf, dtype="<i4", count=4 * n, offset=pos).reshape(n, 4))
                pos += 16 * n
                nb += n
            e += 1
        if fl & EXT_NET:
            pos += 8
            if fl & EXT_CONFIRMED:
                pos += 5
        elif fl & EXT_CONFIRMED:
            raise ValueError(f"EXT_CONFIRMED without EXT_NET at frame {t}")
        if fl & EXT_V14:
            if pos + v14_rec > end:
                raise ValueError(f"truncated EXT_V14 block at frame {t}")
            v14_players[t] = np.frombuffer(buf, dtype=V14_PLAYER_DT, count=2, offset=pos)
            v14_ok[t] = True
            pos += v14_rec
        if pos != end:
            raise ValueError(f"extension packet span at frame {t} (pos={pos}, end={end}, flags=0x{fl:x})")
    start = np.zeros((T, 2), dtype=np.int64)
    flat = counts.reshape(-1)
    if len(flat) > 1:
        start.reshape(-1)[1:] = np.cumsum(flat)[:-1]
    out = dict(time=head["time"], stage=np.stack([head["stage"], head["stage2"], head["bgm"]], 1), flags=head["flags"],
               v14_ok=v14_ok, obj_total=head["total"], obj_start=start, obj_count=head["count"],
               o_box_start=box_start, o_box_n=box_n,
               box=np.concatenate(boxes) if boxes else np.zeros((0, 4), dtype="<i4"))
    for name in PLAYER_DT.names:
        out["p_" + name] = players[name]
    if v14_players is not None:
        for name in V14_PLAYER_DT.names:
            out["p_" + name] = v14_players[name]
    for name in OBJ_DT.names:
        out["o_" + name] = objs[name]
    out["o_sequence"] = o_seq
    out["o_pose"] = o_pose
    out["_has_obj_v3"] = np.array([has_any_obj3], dtype=np.bool_)
    return out


def _work(job):
    ext_path, scratch, stem = job
    try:
        cols = parse_match(ext_path)
    except Exception as ex:  # noqa: BLE001
        return stem, dict(error=repr(ex)[:300])
    np.savez(Path(scratch) / f"{stem}.npz", **cols)
    rng = {k: [int(cols[k].min()), int(cols[k].max())] for k in NARROW if cols[k].size}
    return stem, dict(frames=len(cols["time"]), objects=len(cols["o_id"]), boxes=len(cols["box"]),
                      has_v14=bool(cols["v14_ok"].any()), has_obj_v3=bool(cols["_has_obj_v3"][0]), range=rng)


def check_block(code, block, ext_dir, n, seed=0):
    """Decode n random frames with protocol.decode_ext and compare every field (incl. ExtPlayerV14) with the block."""
    py_dir = str(Path(code) / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from soku_ai import protocol as w
    info = json.loads((block / "block.json").read_text(encoding="utf8"))
    A = {p.stem[4:]: np.load(p, mmap_mode="r") for p in block.glob("ext_*.npy")}
    stems = [s for s, m in info["matches"].items() if m["ext"]]
    rnd = random.Random(seed)
    checked = 0
    per = max(1, n // max(1, min(len(stems), 20)))
    has_v14_cols = "v14_ok" in A
    for stem in rnd.sample(stems, min(len(stems), 20)):
        m = info["matches"][stem]
        with np.load(ext_dir / f"{stem}.npz", allow_pickle=False) as z:
            blob = np.asarray(z["ext"]).tobytes()
            offs = np.asarray(z["offsets"]).astype(np.int64)
        f0, T = m["frames"][0], m["frames"][1] - m["frames"][0]
        for t in rnd.sample(range(T), min(T, per)):
            pk = blob[offs[t]:offs[t + 1]]
            e = w.decode_ext(w.HEADER.unpack_from(pk)[4], pk[16:])
            g = f0 + t

            def eq(name, got, want):
                if not np.array_equal(np.asarray(got), np.asarray(want)):
                    raise AssertionError(
                        f"{block.name} {stem} frame {t}: {name}: block {np.asarray(got).tolist()} != packet {np.asarray(want).tolist()}"
                    )
            eq("ok", A["ok"][g], True)
            eq("time", A["time"][g], e.time)
            eq("stage", A["stage"][g], (e.stage, e.stage2, e.bgm))
            eq("flags", A["flags"][g], e.flags)
            eq("obj_total", A["obj_total"][g], e.object_totals)
            eq("obj_count", A["obj_count"][g], [len(x) for x in e.objects])
            if has_v14_cols:
                eq("v14_ok", A["v14_ok"][g], e.v14 is not None)
            elif e.v14 is not None:
                raise AssertionError(f"{block.name} {stem} frame {t}: EXT_V14 present in packet but missing in block")
            for s in (0, 1):
                p = e.players[s]
                for name in PLAYER_DT.names:
                    want = getattr(p, name)
                    if name in ("skills", "tail"):
                        want = np.frombuffer(want, dtype="u1")
                    eq("p_" + name, A["p_" + name][g, s], np.asarray(want, dtype=A["p_" + name].dtype))
                if e.v14 is not None:
                    p14 = e.v14[s]
                    for name in V14_PLAYER_DT.names:
                        want = getattr(p14, name)
                        if name == "skill_levels_raw":
                            want = np.frombuffer(want, dtype="u1")
                        eq("p_" + name, A["p_" + name][g, s], np.asarray(want, dtype=A["p_" + name].dtype))
                a = int(A["obj_start"][g, s])
                for i, o in enumerate(e.objects[s]):
                    r = a + i
                    for name in OBJ_DT.names:
                        eq("o_" + name, A["o_" + name][r], np.asarray(getattr(o, name), dtype=A["o_" + name].dtype))
                    if "o_sequence" in A and (e.flags & w.EXT_OBJ_V3):
                        eq("o_sequence", A["o_sequence"][r], np.int16(min(o.sequence, 32767)))
                        eq("o_pose", A["o_pose"][r], np.int16(min(o.pose, 32767)))
                    eq("o_box_n", A["o_box_n"][r], (len(o.hurt), len(o.attack), len(o.attack_rot_box)))
                    b = int(A["o_box_start"][r])
                    want = [*o.hurt, *o.attack, *o.attack_rot_box]
                    eq("box", A["box"][b:b + len(want)], np.asarray(want, dtype=np.int64).reshape(-1, 4))
            checked += 1
    return checked


def build_block(code, name, stems, shards_dir, ext_dir, out_root, workers, nondet, check, split_manifest=None):
    py_dir = str(Path(code) / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from soku_ai import wire_cache as wc
    t0 = time.time()
    block = out_root / name
    work = out_root / f".{name}.work"
    shutil.rmtree(block, ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)
    (work / "shards").mkdir(parents=True)
    (work / "cols").mkdir()
    for s in stems:   # the builder takes a directory: give it exactly this block's shards
        src = shards_dir / f"{s}.npz"
        try:
            os.link(src, work / "shards" / src.name)
        except OSError:
            shutil.copyfile(src, work / "shards" / src.name)
    man = wc.build_raw_cache(work / "shards", block, workers=workers)
    F = int(man["total_frames"])
    jobs = [(str(ext_dir / f"{sh['stem']}.npz"), str(work / "cols"), sh["stem"])
            for sh in man["shards"] if (ext_dir / f"{sh['stem']}.npz").is_file()]
    rep = {}
    if workers <= 1 or len(jobs) <= 2:
        for job in jobs:
            stem, r = _work(job)
            rep[stem] = r
    else:
        with ProcessPoolExecutor(max(1, workers)) as ex:
            for stem, r in ex.map(_work, jobs, chunksize=1):
                rep[stem] = r
    for sh in man["shards"]:   # an extension file that does not match its shard is treated as absent
        r = rep.get(sh["stem"])
        if r and "error" not in r and r["frames"] != int(sh["num_frames"]):
            rep[sh["stem"]] = dict(error=f"extension has {r['frames']} frames, shard {sh['num_frames']}")
    good = {s: r for s, r in rep.items() if "error" not in r}
    n_v14 = sum(1 for r in good.values() if r.get("has_v14", False))
    has_v14 = n_v14 > 0
    has_obj_v3 = any(r.get("has_obj_v3", False) for r in good.values())
    E = sum(r["objects"] for r in good.values())
    B = sum(r["boxes"] for r in good.values())
    lo = {k: min([r["range"][k][0] for r in good.values() if k in r["range"]] or [0]) for k in NARROW}
    hi = {k: max([r["range"][k][1] for r in good.values() if k in r["range"]] or [0]) for k in NARROW}
    narrow = {k: "<i2" if lo[k] >= -32768 and hi[k] <= 32767 else "<i4" for k in NARROW}

    spec = dict(ok=("?", (F,)), time=("<u4", (F,)), stage=("u1", (F, 3)), flags=("u1", (F,)),
                obj_total=("<u2", (F, 2)), obj_start=("<u4", (F, 2)), obj_count=("<u2", (F, 2)),
                o_box_start=("<u4", (E,)), o_box_n=("u1", (E, 3)), box=(narrow["box"], (B, 4)))
    for n_ in PLAYER_DT.names:
        base, shape = PLAYER_DT[n_].subdtype if PLAYER_DT[n_].subdtype else (PLAYER_DT[n_], ())
        spec["p_" + n_] = (narrow.get("p_" + n_, base.str), (F, 2, *shape))
    if has_v14:
        spec["v14_ok"] = ("?", (F,))
        for n_ in V14_PLAYER_DT.names:
            base, shape = V14_PLAYER_DT[n_].subdtype if V14_PLAYER_DT[n_].subdtype else (V14_PLAYER_DT[n_], ())
            spec["p_" + n_] = (base.str, (F, 2, *shape))
    for n_ in OBJ_DT.names:
        spec["o_" + n_] = (OBJ_DT[n_].str, (E,))
    if has_obj_v3:
        spec["o_sequence"] = ("<i2", (E,))
        spec["o_pose"] = ("<i2", (E,))
    arr = {k: np.lib.format.open_memmap(block / f"ext_{k}.npy", mode="w+", dtype=np.dtype(dt), shape=shape)
           for k, (dt, shape) in spec.items()}
    v14_keys = {"p_" + n_ for n_ in V14_PLAYER_DT.names}
    sm_obj = None
    if split_manifest is not None:
        from soku_ai import bc_v14_stream as ST14
        sm_obj = ST14.load_split_manifest(split_manifest)
    matches = {}
    e_cur = b_cur = 0
    for sh in man["shards"]:
        stem = sh["stem"]
        f0, f1 = int(sh["frame_start"]), int(sh["frame_end"])
        with np.load(shards_dir / f"{stem}.npz", allow_pickle=False) as z:
            pids = [int(z["p1_pid"]) if "p1_pid" in z.files else 0, int(z["p2_pid"]) if "p2_pid" in z.files else 0]
            rep_sha = str(z["rep_sha256"].item()) if "rep_sha256" in z.files else ""
        m_has_v14 = bool(stem in good and good[stem].get("has_v14", False))
        m = dict(frames=[f0, f1], p1_pid=pids[0], p2_pid=pids[1], ext=stem in good, v14=m_has_v14,
                 replay_nondeterministic=stem in nondet)
        if rep_sha:
            m["sha256"] = rep_sha
        if sm_obj is not None:
            m["split_role"] = ST14.match_split_role(dict(m, stem=stem), split_manifest=sm_obj)
            m["split_version"] = sm_obj.get("schema_version", "split_v14.1")
        if stem in rep and "error" in rep[stem]:
            m["ext_error"] = rep[stem]["error"]
        if stem in good:
            with np.load(work / "cols" / f"{stem}.npz", allow_pickle=False) as z:
                ne, nb = len(z["o_id"]), len(z["box"])
                arr["ok"][f0:f1] = True
                for k in ("time", "stage", "flags", "obj_total", "obj_count"):
                    arr[k][f0:f1] = z[k]
                arr["obj_start"][f0:f1] = z["obj_start"] + e_cur
                if has_v14:
                    arr["v14_ok"][f0:f1] = z["v14_ok"]
                for k in spec:
                    if k.startswith("p_"):
                        if k in v14_keys:
                            if m_has_v14 and k in z.files:
                                arr[k][f0:f1] = z[k]
                        else:
                            arr[k][f0:f1] = z[k]
                    elif k.startswith("o_") and k != "o_box_start":
                        if k in ("o_sequence", "o_pose") and k not in z.files:
                            arr[k][e_cur:e_cur + ne] = -1
                        else:
                            arr[k][e_cur:e_cur + ne] = z[k]
                arr["o_box_start"][e_cur:e_cur + ne] = z["o_box_start"] + b_cur
                arr["box"][b_cur:b_cur + nb] = z["box"]
            m.update(ext_objects=[e_cur, e_cur + ne], boxes=[b_cur, b_cur + nb])
            e_cur += ne
            b_cur += nb
        matches[stem] = m
    for a in arr.values():
        a.flush()
    del arr
    mj = json.loads((block / "manifest.json").read_text(encoding="utf8"))
    for sh in mj["shards"]:
        sh["path"] = f"{sh['stem']}.npz"
    mj["source_dir"] = str(shards_dir)
    (block / "manifest.json").write_text(json.dumps(mj, indent=1), encoding="utf8")
    size = sum(p.stat().st_size for p in block.iterdir())
    ext_size = sum(p.stat().st_size for p in block.glob("ext_*.npy"))
    fmt = FORMAT_V2 if has_v14 else FORMAT_V1
    (block / "block.json").write_text(json.dumps(dict(
        format=fmt, has_v14=has_v14, has_obj_v3=has_obj_v3, name=name, n_matches=len(man["shards"]), n_matches_with_ext=len(good),
        n_matches_with_v14=n_v14, total_frames=F,
        total_objects=int(man["total_objects"]), ext_objects=E, boxes=B, bytes=size, ext_bytes=ext_size,
        dtypes={f"ext_{k}": [np.dtype(dt).str, list(shape[1:])] for k, (dt, shape) in spec.items()},
        int16_ranges={k: [lo[k], hi[k]] for k in NARROW}, matches=matches), indent=1), encoding="utf8")
    if sm_obj is not None:
        from soku_ai.blocks_v13 import Block
        from soku_ai import bc_v14_stream as ST14
        reloaded = Block(block, mmap=False)
        for mr in reloaded.matches:
            recomp = ST14.match_split_role(mr, split_manifest=sm_obj)
            if recomp != mr.get("split_role"):
                raise RuntimeError(
                    f"block {name} split_role mismatch on {mr.get('stem')}: stored={mr.get('split_role')!r} != recomputed={recomp!r}"
                )
    checked = check_block(code, block, ext_dir, check) if check and good else 0
    shutil.rmtree(work, ignore_errors=True)
    return dict(name=name, format=fmt, has_v14=has_v14, matches=len(man["shards"]), with_ext=len(good),
                with_v14=n_v14, frames=F, ext_objects=E, boxes=B,
                gb=round(size / 2**30, 2), bytes_per_frame=round(size / max(F, 1)),
                ext_bytes_per_frame=round(ext_size / max(F, 1)),
                narrow=narrow, roundtrip_frames=checked, seconds=round(time.time() - t0, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--code", default=Path(__file__).resolve().parents[1], type=Path,
                   help="soku-ai tree (python/soku_ai with protocol.py, wire_cache.py)")
    p.add_argument("--shards", required=True, type=Path)
    p.add_argument("--ext", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prefix", default="block")
    p.add_argument("--block", type=int, default=1000, help="matches per block")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit-blocks", type=int)
    p.add_argument("--check", type=int, default=400, help="frames per block re-decoded and compared (0: none)")
    p.add_argument("--require-ext", action="store_true", help="leave out matches without an extension file")
    p.add_argument("--nondeterministic", type=Path, help="file of match ids whose replay did not repeat byte for byte")
    p.add_argument("--split-manifest", type=Path, default=None, help="optional split_manifest_v14.json to persist & verify split_role")
    p.add_argument("--upload", help="command run with the block directory appended; the block is deleted on success")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stems = sorted(f.stem for f in a.shards.glob("*.npz"))
    if a.require_ext:
        stems = [s for s in stems if (a.ext / f"{s}.npz").is_file()]
    nondet = set(a.nondeterministic.read_text().split()) if a.nondeterministic and a.nondeterministic.is_file() else set()
    blocks = [stems[i:i + a.block] for i in range(0, len(stems), a.block)][:a.limit_blocks]
    done_log = a.out / "blocks_done.jsonl"
    done = set()
    if done_log.is_file():
        done = {json.loads(l)["name"] for l in done_log.read_text(encoding="utf8").splitlines() if l.strip()}
    print(f"{len(stems)} matches -> {len(blocks)} blocks of {a.block}; {len(done)} already done", flush=True)
    for i, st in enumerate(blocks):
        name = f"{a.prefix}_{i:03d}"
        if name in done:
            continue
        r = build_block(a.code, name, st, a.shards, a.ext, a.out, a.workers, nondet, a.check, split_manifest=a.split_manifest)
        if a.upload:
            rc = subprocess.call(f'{a.upload} "{a.out / name}"', shell=True)
            r["uploaded"] = rc == 0
            if rc != 0:
                print(f"UPLOAD FAILED {name} (kept on disk)", flush=True)
                continue
            shutil.rmtree(a.out / name)
        with done_log.open("a", encoding="utf8") as fh:
            fh.write(json.dumps(r) + "\n")
        print(time.strftime("%H:%M:%S"), json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
