"""Device-resident v13 BC input pipeline (bc_v13 --pipeline gpu): block columns, label / habit / object-feature
stores live as torch tensors on the training device; window sampling, window gather, feature assembly (the
assemble_v13 logic), copycat spans, h resets and label lookup are batched torch ops with no per-window Python.

Pieces
  ObjFeat store     tools/build_objfeat_v13.py: per extension object row its trigger phase id and its game-knowledge
                    code (the two table-heavy, purely object-local lookups: object_triggers.phase_ids and
                    GameKnowledge.objects), 4 bytes per object; everything else is computed on the device.
  DeviceStore       the training columns of up to `n_slots` blocks in fixed-capacity slots (a block can be swapped
                    into a slot while training: rotation for corpora larger than device memory).
  DeviceSampler     bc_v13.Index rows of the resident blocks with their per-start sampling weights (weather x bullet
                    oversampling, capped, times the player weight) as one float64 CDF: a window is one searchsorted;
                    K, ext drop, h reset and the copycat spans are drawn from a torch.Generator seeded by
                    (seed, step).
  assemble_t        assemble_v13.assemble on device tensors (float64 math cast to float32 like the numpy path).
  build_batch_t     bc_v13.build_batch on device: the same x / tg arrays (X_LAYOUT / T_LAYOUT names and dtypes).
tests/test_v13_gpu_pipe.py proves build_batch_t == bc_v13.build_batch for the same windows / spans (integers
exactly, floats to float32 rounding)."""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import assemble_v13 as A
from . import bc_v13 as BC
from . import delay_v13
from . import model_v13 as M
from . import tables_v13 as T
from .features_v13 import flags as FL
from .features_v13 import geometry as GEO
from .features_v13 import threat as TH
from .features_v13.triggers import KIND_NAMES
from .game_knowledge import (FIGHTER_AFLAG_BITS, FIGHTER_FFLAG_BITS, KB_PER_FIGHTER, NA, N_ACTIONS, N_CHARS,
                             P_AFLAGS, P_ATK, P_DUR, P_FFLAGS, P_LOOP, P_NEXT, P_OFF, P_RUN_END, P_TOTAL, knowledge)
from .object_triggers import (ANIM, ETA_FRAMES, ETA_MAX, FC_ACT, FC_DIM, FC_FRAME, FC_LV0, FC_POSE, FC_SEQ, FC_TS,
                              FC_VIS, INPUT, OWNER, PROX, TIMER, TS_MAX, TSTOP, trigger_rules)
from .protocol import EXT_OBJ_V2
from .weather_table import AURORA, CLEAR, CLOUDY, EFFECT_TABLE, N_WEATHERS

OBJFEAT_VERSION = "objfeat_v13.1"
F64 = torch.float64
I64 = torch.int64


# ---- object feature store (offline) ---------------------------------------------------------------------------

def objfeat_dir(block_root):
    return Path(block_root) / "objfeat_v13"


def objfeat_arrays(block, r0, r1):
    """(phase int16, kn code int16: -1 unresolved) of ext object rows [r0, r1) of a block (numpy reference)."""
    from .game_knowledge import knowledge as kn_
    x, c = block.x, block.cache
    rows = np.arange(r0, r1)
    frame, side = object_owner_frames(block)
    f, s = frame[rows], side[rows]
    ch = np.asarray(c.p_i8[f, s, 1], np.int64)
    act = np.asarray(x.o_action[rows], np.int64)
    img = np.asarray(x.o_image[rows], np.int64) & 0xFFFF
    fr = np.asarray(x.o_frame[rows], np.int64)
    ff = np.asarray(x.o_frame_flags[rows], np.int64)
    af = np.asarray(x.o_attack_flags[rows], np.int64)
    nb = np.asarray(x.o_box_n[rows], np.int64)
    one = np.ones(len(rows), np.int64)
    raw = np.stack((one, ch, act, img, fr, np.maximum(nb[:, 1], 0), np.asarray(x.o_n_hurt[rows], np.int64), ff, af), 1)
    ph = trigger_rules().phase_ids(raw)
    kn = kn_().objects(one.astype(bool), ch, act, img, fr, ff, af)
    code = np.where(kn[:, 0] > 0.5, np.rint(kn[:, 1].astype(np.float64) * 60.0).astype(np.int64) * 4
                    + kn[:, 2].astype(np.int64) * 2 + kn[:, 3].astype(np.int64), -1)
    assert ph.max(initial=0) < 32767 and code.max(initial=0) < 32767
    return ph.astype(np.int16), code.astype(np.int16)


def object_owner_frames(block):
    """(frame int64 [E], side int64 [E]) of every ext object row of a block (rows of (f, s) are
    obj_start[f, s] .. + obj_count[f, s])."""
    key = "_obj_owner"
    if key not in block.__dict__:
        x = block.x
        E = len(x.o_action)
        st = np.asarray(x.obj_start, np.int64).reshape(-1)
        cn = np.asarray(x.obj_count, np.int64).reshape(-1)
        fs = np.repeat(np.arange(len(st)), cn)
        srt = np.repeat(st, cn) + (np.arange(cn.sum()) - np.repeat(np.cumsum(cn) - cn, cn))
        frame = np.zeros(E, np.int64)
        side = np.zeros(E, np.int64)
        frame[srt] = fs // 2
        side[srt] = fs % 2
        block.__dict__[key] = (frame, side)
    return block.__dict__[key]


def objfeat_store(block):
    d = objfeat_dir(block.root)
    meta = d / "objfeat.json"
    if not meta.is_file():
        return None
    info = json.loads(meta.read_text(encoding="utf-8"))
    if info.get("version") != OBJFEAT_VERSION or not info.get("complete"):
        return None
    return np.load(d / "phase.npy", mmap_mode="r"), np.load(d / "kncode.npy", mmap_mode="r")


# ---- device store ---------------------------------------------------------------------------------------------

# per-frame columns: (namespace, name, column slice or None). Device dtypes come from the STORED dtypes of all
# blocks (plan_dtypes: the narrowest torch dtype that holds every block's values, never narrower than stored), so a
# block whose builder widened a column (build_cache_blocks stores p_hurt / p_attack / p_attack_rot_box / box as
# <i2 when they fit, else <i4) is never truncated. p_keys is not read (FIGHTER_COLS keyhold0..7 are zero on the
# device: v13.1+ models do not read them; keyhold=True checkpoints cannot train with --pipeline gpu).
FRAME_COLS = (
    ("c", "p_f32", None), ("c", "p_u16", None), ("c", "p_i16", None), ("c", "p_i8", None), ("c", "p_cards", None),
    ("c", "frame_meta", slice(0, 3)), ("x", "ok", None), ("x", "flags", None), ("x", "obj_start", None),
    ("x", "obj_count", None), ("x", "p_frame", None), ("x", "p_attack_flags", None), ("x", "p_hitstop", None),
    ("x", "p_n_attack", None), ("x", "p_n_hurt", None), ("x", "p_attack_rot", None), ("x", "p_hurt", None),
    ("x", "p_attack", None), ("x", "p_attack_rot_box", None), ("x", "p_time_stop", None), ("x", "p_correction", None),
    ("x", "p_card_count", None), ("x", "p_combo_rate", None), ("x", "p_combo_limit", None), ("x", "p_card_gauge", None),
    ("x", "p_speed_power", None), ("x", "p_attack_power", None), ("x", "p_defense_power", None),
    ("x", "p_card_cost", None), ("x", "p_skills", None), ("x", "p_sor_timer", None), ("x", "p_heal_timer", None),
    ("x", "p_grimoires", None), ("x", "p_fans", None), ("x", "p_dolls", None), ("x", "p_rod", None),
    ("x", "p_dragon_star", None), ("x", "p_drops", None), ("x", "p_drop_timer", None),
)
OBJ_COLS = ("o_box_start", "o_box_n", "o_x", "o_y", "o_vx", "o_vy", "o_frame", "o_attack_flags", "o_action", "o_hp",
            "o_hitstop", "o_direction", "o_n_hurt", "o_attack_rot", "o_active", "o_collision_type",
            "o_collision_limit", "o_graze_counter", "o_projectile_hits")
LABEL_COLS = tuple(n for n, _ in BC.LABEL_FIELDS if n not in ("seg_start", "dir", "bits"))
# numpy dtype -> torch dtype that holds it exactly (unsigned types without a torch twin go one size up)
_SAFE = {np.dtype(k): v for k, v in ((np.bool_, torch.bool), (np.uint8, torch.uint8), (np.int8, torch.int8),
                                      (np.int16, torch.int16), (np.uint16, torch.int32), (np.int32, torch.int32),
                                      (np.uint32, torch.int64), (np.int64, torch.int64), (np.float32, torch.float32),
                                      (np.float64, torch.float64))}
_TORCH_NP = {torch.bool: np.bool_, torch.uint8: np.uint8, torch.int8: np.int8, torch.int16: np.int16,
             torch.int32: np.int32, torch.int64: np.int64, torch.float32: np.float32, torch.float64: np.float64}


def _col_arrays(block):
    """{key: array-like} of every stored column the device store reads from a block (without the stores)."""
    out = {}
    for ns, name, sl in FRAME_COLS:
        out[name] = getattr(block.cache if ns == "c" else block.x, name)
    for name in OBJ_COLS:
        out[name] = getattr(block.x, name)
    out["box"] = block.x.box
    return out


def plan_dtypes(blocks):
    """{key: torch dtype} for the store: the promotion of every block's stored dtype, mapped exactly (_SAFE)."""
    plan = {}
    for b in blocks:
        for k, a in _col_arrays(b).items():
            dt = np.dtype(a.dtype)
            if dt not in _SAFE:
                raise TypeError(f"{b.root}: column {k} has unsupported dtype {dt}")
            plan[k] = dt if k not in plan else np.promote_types(plan[k], dt)
    return {k: _SAFE[np.dtype(v)] for k, v in plan.items()}


def _check_cast(key, arr_dtype, torch_dtype, where):
    if not np.can_cast(np.dtype(arr_dtype), np.dtype(_TORCH_NP[torch_dtype]), casting="safe"):
        raise TypeError(f"{where}: column {key} stored as {np.dtype(arr_dtype)} would be narrowed to {torch_dtype}")


def column_bytes_per_frame(block, plan=None):
    """Device bytes per frame of a block in this store (objects and boxes per frame, stores included)."""
    plan = plan or plan_dtypes([block])
    F = block.n_frames
    tot = 0.0
    E = len(block.x.o_action)
    for k, a in _col_arrays(block).items():
        per = int(np.prod(a.shape[1:]) or 1)
        if k == "frame_meta":
            per = 3
        n = F if k not in OBJ_COLS and k != "box" else (E if k != "box" else len(block.x.box))
        tot += per * torch.tensor([], dtype=plan[k]).element_size() * n / F
    tot += (2 + 2 + 1 + 1) * E / F                                  # objfeat phase + code, owner side / char
    tot += 2 * sum(np.dtype(dt).itemsize for n, dt in BC.LABEL_FIELDS if n in LABEL_COLS) + 2 * 12 * 4 + 4
    return tot


def _file_of(a):
    """(path, byte offset) of a C-contiguous memory-mapped .npy array, else None."""
    if isinstance(a, np.memmap) and a.flags.c_contiguous and getattr(a, "filename", None):
        return a.filename, int(a.offset)
    base = getattr(a, "base", None)
    if isinstance(base, np.memmap) and a.flags.c_contiguous and base.flags.c_contiguous and a.size == base.size:
        return base.filename, int(base.offset)
    return None


class Staged:
    """One block's store-ready host arrays (pinned on CUDA): what DeviceStore.commit copies into a slot."""

    def __init__(self, block, arrays, start_weights):
        self.block, self.arrays, self.start_weights = block, arrays, start_weights


class DeviceStore:
    """Training columns of blocks on `device`, in `n_slots` fixed-capacity slots; global frame index =
    slot * cap_frames + block frame (objects / boxes likewise), so one gather serves every resident block.
    `plan`: plan_dtypes over every block the run will ever load. Loading = stage (host side: read, convert, pin;
    can run in a background thread) + commit (copy into the slot)."""

    def __init__(self, device, n_slots, cap_frames, cap_objs, cap_boxes, seed, plan):
        self.device = torch.device(device)
        self.n_slots, self.cap_f, self.cap_o, self.cap_b, self.seed = n_slots, cap_frames, cap_objs, cap_boxes, seed
        self.plan = dict(plan)
        self.slot_block = [None] * n_slots
        self.t = {}
        self.consts = DeviceConsts(self.device)
        self._pinned = {}
        self._reserve = {}
        self.host_allocs = 0                     # pinned allocations after reserve_host (should stay 0)

    def _alloc(self, key, shape, dtype):
        if key not in self.t:
            self.t[key] = torch.zeros(shape, dtype=dtype, device=self.device)
        return self.t[key]

    def stage(self, block, start_weights=None, threads=None):
        """Host side of a load: every column read and converted to its store dtype (checked: never narrowed) into
        host buffers (reusable pinned buffers on CUDA). Reads are large sequential chunks of the .npy files issued
        from `threads` threads (network disks need queue depth; memmap page faults read ~128 KB at a time), straight
        into the destination buffer when the dtype already matches. Staged.timing has the phase seconds."""
        import time as _t
        from concurrent.futures import ThreadPoolExecutor
        from .bc_v13 import label_store
        t0 = _t.time()
        st = label_store(block, self.seed)
        hb = A.habit_store(block)
        of = objfeat_store(block)
        if st is None or hb is None or of is None:
            raise FileNotFoundError(f"{block.root}: label / habit / objfeat store missing "
                                    "(tools/build_labels_v13.py, tools/build_objfeat_v13.py)")
        F, E, Bx = block.n_frames, len(block.x.o_action), len(block.x.box)
        if F > self.cap_f or E > self.cap_o or Bx > self.cap_b:
            raise ValueError(f"{block.root}: block larger than the slot capacity")
        jobs = []                                         # (key, kind, source array, torch dtype, column slice)
        for k, a in _col_arrays(block).items():
            dt = self.plan[k]
            _check_cast(k, a.dtype, dt, block.root)
            jobs.append((k, self._kind(k), a, dt, slice(0, 3) if k == "frame_meta" else None))
        ph, code = of
        jobs += [("o_phase", "o", ph, torch.int16, None), ("o_kncode", "o", code, torch.int16, None)]
        for name in LABEL_COLS:
            jobs.append(("lab_" + name, "f", st[name], _SAFE[np.dtype(st[name].dtype)], None))
        _check_cast("habit", hb.dtype, torch.int32, block.root)
        jobs.append(("habit", "f", hb, torch.int32, None))
        # reads straight into host buffers of the STORED layout (unsigned types as their signed bit views, every
        # column at full width): no host-side conversion; commit converts on the device
        bufs, reads = {}, []
        CH = 32 << 20
        for k, kind, a, dt, sl in jobs:
            raw_np = np.dtype(a.dtype)
            view_np = {np.dtype(np.uint16): np.dtype(np.int16), np.dtype(np.uint32): np.dtype(np.int32)}.get(raw_np, raw_np)
            mode = "u16" if raw_np == np.uint16 else "u32" if raw_np == np.uint32 else "same"
            out = self._buffer(k, kind, tuple(a.shape), _SAFE[view_np])
            bufs[k] = (out, dt, mode, sl)
            dst = out.numpy()
            fn = _file_of(a)
            if fn is None:                               # in-memory array (tests): plain copy
                reads.append((None, a, dst, 0, 0))
                continue
            nbytes = dst.nbytes
            flat = dst.reshape(-1).view(np.uint8)
            for o in range(0, nbytes, CH):
                reads.append((fn, a, flat, o, min(CH, nbytes - o)))
        nthreads = threads or min(32, (os.cpu_count() or 8) * 2)

        def do_read(job):
            fn, a, dst, o, n = job
            if fn is None:
                np.copyto(dst, np.asarray(a).view(dst.dtype))
                return
            with open(fn[0], "rb", buffering=0) as f:
                f.seek(fn[1] + o)
                mv = memoryview(dst)[o:o + n]
                got = 0
                while got < n:
                    r = f.readinto(mv[got:])
                    if not r:
                        raise IOError(f"short read {fn[0]}")
                    got += r
        with ThreadPoolExecutor(nthreads) as ex:
            list(ex.map(do_read, reads))
        t1 = _t.time()
        mt = np.zeros(F, np.int32)
        for m in block.matches:
            mt[m["frame_start"]:m["frame_end"]] = np.arange(m["frame_end"] - m["frame_start"])
        mbuf = self._buffer("mt", "f", (F,), torch.int32)
        mbuf.numpy()[:] = mt
        bufs["mt"] = (mbuf, torch.int32, "same", None)
        t2 = _t.time()
        arrs = {k: (self._kind(k), v) for k, v in bufs.items()}
        nb = sum(v[0].numel() * v[0].element_size() for v in bufs.values())
        staged = Staged(block, arrs, start_weights)
        staged.timing = dict(read_s=round(t1 - t0, 2), convert_s=round(t2 - t1, 2), gib=round(nb / 2 ** 30, 2),
                             read_gib_s=round(sum(j[4] for j in reads if j[0] is not None) / 2 ** 30 / max(t1 - t0, 1e-9), 2))
        return staged

    def _buffer(self, key, kind, shape, dtype):
        """Host buffer for a column: a typed view of ONE raw pinned byte buffer per column (CUDA), sized for the largest
        block of the run up front (reserve_host), so staging never calls cudaHostAlloc while training runs (pinning
        GBs takes seconds and holds the CUDA driver, which stalled the training thread for 8-30 s per rotation)."""
        nbytes = int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()
        if self.device.type != "cuda":
            return torch.empty(shape, dtype=dtype)
        raw = self._pinned.get(key)
        if raw is None or raw.numel() < nbytes:
            self.host_allocs += 1
            raw = torch.empty(max(nbytes, self._reserve.get(key, 0)), dtype=torch.uint8, pin_memory=True)
            self._pinned[key] = raw
        return raw[:nbytes].view(dtype).view(shape)

    def reserve_host(self, blocks):
        """Allocate every column's pinned staging buffer once, for the largest block among `blocks`."""
        from .bc_v13 import label_store
        need = {}
        for b in blocks:
            arrs = dict(_col_arrays(b))
            st, hb, of = label_store(b, self.seed), A.habit_store(b), objfeat_store(b)
            if st is not None:
                arrs.update({"lab_" + n: st[n] for n in LABEL_COLS})
            if hb is not None:
                arrs["habit"] = hb
            if of is not None:
                arrs["o_phase"], arrs["o_kncode"] = of
            for k, a in arrs.items():
                need[k] = max(need.get(k, 0), int(np.prod(a.shape)) * np.dtype(a.dtype).itemsize)
            need["mt"] = max(need.get("mt", 0), 4 * b.n_frames)
        self._reserve = need
        if self.device.type == "cuda":
            for k, n in need.items():
                if k not in self._pinned or self._pinned[k].numel() < n:
                    self._pinned[k] = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        return sum(need.values())

    @staticmethod
    def _kind(key):
        return "o" if key in OBJ_COLS or key.startswith("o_") else "b" if key == "box" else "f"

    def commit(self, slot, staged):
        """Copy a staged block into a slot (fixes the object / box row offsets)."""
        t0 = time.time()
        f0, o0, b0 = slot * self.cap_f, slot * self.cap_o, slot * self.cap_b
        for key, (kind, (src, dt, mode, sl)) in staged.arrays.items():
            off, cap = {"f": (f0, self.cap_f), "o": (o0, self.cap_o), "b": (b0, self.cap_b)}[kind]
            shape = tuple(src.shape[1:]) if sl is None else (sl.stop - sl.start,)
            dst = self._alloc(key, (self.n_slots * cap,) + shape, dt)
            # host -> device in the stored layout, then the dtype conversion on the device (unsigned via bit masks)
            d = src.to(self.device, non_blocking=True)
            if mode == "u16":
                d = d.to(torch.int32) & 0xFFFF
            elif mode == "u32":
                d = d.to(torch.int64) & 0xFFFFFFFF
            if sl is not None:
                d = d[:, sl]
            dst[off:off + len(src)].copy_(d, non_blocking=True)
            del d
        F = staged.block.n_frames
        E = len(staged.block.x.o_action)
        self.t["obj_start"][f0:f0 + F] += o0
        self.t["o_box_start"][o0:o0 + E] += b0
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.slot_block[slot] = staged.block
        if getattr(staged, "timing", None) is not None:
            staged.timing["commit_s"] = round(time.time() - t0, 2)

    def load(self, slot, block):
        self.commit(slot, self.stage(block))

    def frame_offset(self, slot):
        return slot * self.cap_f


class DeviceConsts:
    """Lookup tables of the feature code as device tensors."""

    def __init__(self, device):
        d = device
        t = lambda a, dt=None: torch.as_tensor(np.asarray(a), device=d, dtype=dt)
        kn = knowledge()
        self.kn_keys = t(kn.keys, I64)
        self.kn_rows = t(kn.rows, I64)
        self.kn_amat = t(kn.action_matrix, torch.float32)
        from .game_knowledge import _FLAG_MASKS, _FLAG_SEL
        self.flag_masks = t(_FLAG_MASKS, I64)
        self.flag_sel = t(_FLAG_SEL, I64)
        self.act_keys = t(T.ACT_KEYS, I64)
        self.card_keys = t(T.CARD_KEYS, I64)
        self.card_cost = t(T.CARD_COST, I64)
        self.card_sem3 = t(T.CARD_SEM[:, :3], F64)
        self.card_func = t(A._CARD_FUNC, F64)
        from .model_v12 import OBJ_ACT_IDS, OBJ_ACT_KEYS, activation_table
        self.oa_keys, self.oa_ids = t(OBJ_ACT_KEYS, I64), t(OBJ_ACT_IDS, I64)
        at = activation_table()
        self.at_keys = t(at.keys, I64)
        self.at_p_hit, self.at_p50, self.at_p90 = t(at.p_hit, F64), t(at.p50, F64), t(at.p90, F64)
        self.at_cd = t(at.countdown, torch.bool)
        self.at_global = float(at.global_p_hit)
        tr = trigger_rules()
        self.tr = {n: t(getattr(tr, n)) for n in ("p_type", "p_kind", "p_t", "p_tlv", "p_slot", "p_add", "p_act_lo",
                                                  "p_act_hi", "p_has_acts", "p_ex_lo", "p_ex_hi", "p_oseq", "p_opose",
                                                  "p_ts0", "p_seq", "p_pose", "p_rel", "p_win", "p_owner", "p_dx",
                                                  "p_dxlv", "p_dy", "p_arm", "_p_live", "_p_auto", "_p_cond",
                                                  "_a_keys", "_a_tgt", "_t_keys", "_t_tot", "_t_cum", "_t_loop",
                                                  "_t_nloop")}
        self.tr_any_lv = bool(tr._any_lv)
        self.effect = t(EFFECT_TABLE, F64)
        from .env import DIR
        lut = np.zeros((3, 3), np.int64)
        for i, (x, y) in enumerate(DIR):
            lut[x + 1, y + 1] = i
        self.dir_lut = t(lut, I64)
        from .opp_pred import action_class
        self.class_lut = t([action_class(a) for a in range(1024)], I64)


# ---- small helpers --------------------------------------------------------------------------------------------

def _lookup(keys, key):
    if len(keys) == 0:
        return torch.zeros_like(key), torch.zeros_like(key, dtype=torch.bool)
    i = torch.clamp(torch.searchsorted(keys, key), max=len(keys) - 1)
    return i, keys[i] == key


def bits_t(v, n):
    return ((v.long()[..., None] >> torch.arange(n, device=v.device)) & 1).to(torch.float32)


def lg_t(v, s=4.0):
    return torch.log1p(torch.clamp(v.to(F64), min=0.0)) / s


def ego_key_t(C, kx, ky, btns, face):
    ego = torch.where(face < 0, -1, 1)
    d = C.dir_lut[torch.clamp(kx.long() * ego, -1, 1) + 1, torch.clamp(ky.long(), -1, 1) + 1]
    return d, bits_t(btns.long() & 0x3F, 6)


def slot_levels_t(sk, char):
    sk = torch.where(sk == 0xFF, 0, sk)
    ns = torch.where(char == 4, 5, 4)
    out = torch.zeros(sk.shape[:-1] + (5,), dtype=I64, device=sk.device)
    for slot in range(5):
        for var in range(3):
            sid = var * ns + slot
            v = torch.gather(sk, -1, torch.clamp(sid, 0, 15)[..., None])[..., 0]
            out[..., slot] = torch.maximum(out[..., slot], torch.where((slot < ns) & (sid < 16), v, 0))
    return torch.clamp(out, max=4)


def _act_index(C, char, action):
    ok = (char >= 0) & (char < 20) & (action >= 0) & (action < 800)
    i, hit = _lookup(C.act_keys, (torch.clamp(char, 0, 19) << 16) | torch.clamp(action, 0, 0xFFFF))
    return torch.where(ok & hit, i + 1, 0)


def _card_index(C, char, card):
    sys_card = (card >= 0) & (card < 100)
    key = torch.where(sys_card, (T.SYS_KEY << 16) | torch.clamp(card, 0, 0xFFFF),
                      (torch.clamp(char, 0, 19) << 16) | torch.clamp(card, 0, 0xFFFF))
    ok = (card >= 0) & (card < T.NO_CARD) & (sys_card | ((char >= 0) & (char < 20)))
    i, hit = _lookup(C.card_keys, key)
    return torch.where(ok & hit, i + 1, 0)


def _obj_act_index(C, char, action):
    i, hit = _lookup(C.oa_keys, (char << 16) | (action & 0xFFFF))
    return torch.where(hit, C.oa_ids[i], 0)


# ---- fighters -------------------------------------------------------------------------------------------------

def fighter_t(S, gw, ghp, s, face_ego, ext_ok, own_keys, skill_mask):
    """assemble_v13._fighter on device (float64 [N, FIGHTER_DIM])."""
    t = S.t
    f32 = t["p_f32"][gw, s].to(F64)
    u16 = t["p_u16"][gw, s].to(F64)
    i16 = t["p_i16"][gw, s].to(F64)
    i8 = t["p_i8"][gw, s].to(F64)
    hp = t["p_i16"][ghp, s, 0].to(F64)
    sp = t["p_u16"][ghp, s, 4].to(F64)
    sp = torch.where(sp > 1000, 0.0, sp)
    cl = torch.clamp
    cols = [f32[:, 0] / A.X_MAX, f32[:, 1] / 1000.0, cl(f32[:, 2] * face_ego / 16.0, -4, 4), cl(f32[:, 3] / 16.0, -4, 4),
            hp / 10000.0, sp / 1000.0, u16[:, 10] / 1000.0, cl(u16[:, 11] / 120.0, 0, 2), cl(u16[:, 12] / 300.0, 0, 2),
            cl(u16[:, 5] / 100.0, 0, 2), cl(u16[:, 6] / 100.0, 0, 2), cl(u16[:, 7], 0, 1), cl(i16[:, 1] / 1000.0, -2, 2),
            cl(i16[:, 2] / 60.0, 0, 2), cl(i8[:, 5], 0, 1), cl(i8[:, 6] / 5.0, 0, 2), cl(u16[:, 8] / 50.0, 0, 2),
            cl(u16[:, 9] / 10000.0, 0, 2)]
    ok = ext_ok.to(F64)
    p = lambda n: t["p_" + n][gw, s].to(F64)
    N = len(gw)
    ext = [torch.ones(N, dtype=F64, device=gw.device), cl(p("frame") / 120.0, 0, 2), cl(p("hitstop") / 30.0, 0, 2),
           p("n_attack") / 5.0, p("n_hurt") / 5.0, cl(p("time_stop") / 120.0, 0, 2), p("card_count") / 5.0,
           p("card_gauge") / 500.0, cl(p("combo_rate"), 0, 2), cl(p("combo_limit") / 100.0, 0, 3),
           cl(p("speed_power"), 0, 3), cl(p("attack_power"), 0, 3), cl(p("defense_power"), 0, 3),
           cl(p("sor_timer") / 600.0, -1, 2), cl(p("heal_timer") / 600.0, -1, 2), lg_t(p("grimoires")), lg_t(p("fans")),
           lg_t(p("dolls")), lg_t(p("rod")), lg_t(p("dragon_star")), lg_t(p("drops")), lg_t(p("drop_timer"))]
    out = torch.cat((torch.stack(cols, 1), torch.stack(ext, 1) * ok[:, None]), 1)
    corr = bits_t(t["p_correction"][gw, s], 8).to(F64) * ok[:, None]
    keys = torch.zeros((len(gw), 8), dtype=F64, device=gw.device)      # keyhold0..7: not read by v13.1+ models
    sk = t["p_skills"][gw, s].long()
    char = t["p_i8"][gw, s, 1].long()
    ns = torch.where(char == 4, 5, 4)[:, None]
    ids = torch.arange(16, device=gw.device)[None, :]
    vis = torch.gather(skill_mask, 1, torch.clamp(ids % ns, 0, 4)) & (ids < 3 * ns)
    avail = (sk != 0xFF) & vis
    lv = torch.where(avail, torch.clamp(sk, max=4) / 4.0, 0.0)
    slots = slot_levels_t(sk, char).to(F64) / 4.0 * skill_mask
    af = attack_flag_features_t(t["p_attack_flags"][gw, s])
    hb = t["p_hurt"][gw, s].to(F64)
    nh = torch.clamp(t["p_n_hurt"][gw, s].long(), max=5)
    on = torch.arange(5, device=gw.device)[None, :] < nh[:, None]
    big = 1e9
    hl = torch.where(on, hb[:, :, 0], big).amin(1); hr = torch.where(on, hb[:, :, 2], -big).amax(1)
    ht = torch.where(on, hb[:, :, 1], big).amin(1); hbm = torch.where(on, hb[:, :, 3], -big).amax(1)
    has = nh > 0
    hurt = torch.stack((torch.where(has, (hr - hl) / 128.0, 0.0), torch.where(has, (hbm - ht) / 128.0, 0.0),
                        torch.where(has, (-ht - f32[:, 1]) / 256.0, 0.0)), 1)
    res = torch.cat((out, corr, keys, lv, avail.to(F64), slots, af, hurt), 1)
    res[:, len(cols):] *= ok[:, None]
    return res


def attack_flag_features_t(flags):
    f = flags.long() & 0xFFFFFFFF
    cols = [((f >> b) & 1).to(F64) for _, b in FL.FLAG_BITS]
    hi, lo = (f >> 1) & 1, (f >> 2) & 1
    cols += [((hi == 1) & (lo == 0)).to(F64), ((lo == 1) & (hi == 0)).to(F64)]
    return torch.stack(cols, 1)


def fighter_boxes_t(S, g, s):
    t = S.t
    hb = t["p_hurt"][g, s].to(F64)
    ab = t["p_attack"][g, s].to(F64).clone()
    rb = t["p_attack_rot_box"][g, s].to(F64)
    rot = t["p_attack_rot"][g, s].long()
    for i in range(5):
        r = ((rot >> i) & 1).bool()
        l, tt = ab[:, i, 0], ab[:, i, 1]
        p1x, p1y, p2x, p2y = rb[:, i, 0], rb[:, i, 1], rb[:, i, 2], rb[:, i, 3]
        xs = torch.stack((l, l + p1x, l + p1x + p2x, l + p2x), 1)
        ys = torch.stack((tt, tt + p1y, tt + p1y + p2y, tt + p2y), 1)
        new = torch.stack((xs.amin(1), ys.amin(1), xs.amax(1), ys.amax(1)), 1)
        ab[:, i] = torch.where(r[:, None], new, ab[:, i])
    return (hb, torch.clamp(t["p_n_hurt"][g, s].long(), max=5), ab, torch.clamp(t["p_n_attack"][g, s].long(), max=5))


def _closest_batch_t(Ab, an, Bb, bn):
    gx = torch.maximum(Bb[:, None, :, 0] - Ab[:, :, None, 2], Ab[:, :, None, 0] - Bb[:, None, :, 2])
    gy = torch.maximum(Bb[:, None, :, 1] - Ab[:, :, None, 3], Ab[:, :, None, 1] - Bb[:, None, :, 3])
    apart = (gx > 0) | (gy > 0)
    d = torch.where(apart, torch.hypot(torch.clamp(gx, min=0.0), torch.clamp(gy, min=0.0)), torch.maximum(gx, gy))
    ar = torch.arange(5, device=Ab.device)
    valid = (ar[None, :, None] < an[:, None, None]) & (ar[None, None, :] < bn[:, None, None])
    d = torch.where(valid, d, torch.inf).reshape(len(Ab), -1)
    k = d.argmin(1)
    rows = torch.arange(len(Ab), device=Ab.device)
    best = d[rows, k]
    ok = torch.isfinite(best)
    gxb, gyb = gx.reshape(len(Ab), -1)[rows, k], gy.reshape(len(Ab), -1)[rows, k]
    FAR = GEO.FAR
    return torch.where(ok, best, FAR), torch.where(ok, gxb, FAR), torch.where(ok, gyb, FAR)


def fighter_box_features_t(me, op):
    mh, mhn, ma, man = me
    oh, ohn, oa, oan = op
    a = _closest_batch_t(mh, mhn, oa, oan)
    b = _closest_batch_t(ma, man, oh, ohn)
    return torch.stack(((man > 0).to(F64), (oan > 0).to(F64)) + a + b, 1)


def kn_fighter_t(C, valid, char, action, seq, pose, sub, sub_exact, ext_frame, use_ext):
    """GameKnowledge.fighter on device (float32 [N, KB_PER_FIGHTER])."""
    key = (char << 48) | (action << 32) | (seq << 16) | pose
    idx, hit = _lookup(C.kn_keys, key)
    known = valid & hit
    r = C.kn_rows[idx]
    off, dur, total = r[:, P_OFF], r[:, P_DUR], r[:, P_TOTAL]
    loop = r[:, P_LOOP] != 0
    t = off + torch.minimum(torch.clamp(sub, min=0), torch.clamp(dur - 1, min=0))
    t_ext = torch.where(loop & (total > 0), torch.remainder(ext_frame, torch.clamp(total, min=1)), ext_frame)
    ext_ok = use_ext & (t_ext >= off) & (t_ext < off + dur)
    t = torch.where(ext_ok, t_ext, t)
    atk = r[:, P_ATK] != 0
    nxt = r[:, P_NEXT]
    N = len(key)
    cols = [torch.ones(N, dtype=F64, device=key.device), (ext_ok | sub_exact).to(F64), atk.to(F64),
            (atk | (nxt >= 0)).to(F64),
            torch.where(~atk & (nxt >= 0), torch.clamp((nxt - t).to(F64) / 60.0, 0.0, 2.0), 0.0),
            torch.where(atk, torch.clamp((r[:, P_RUN_END] - t).to(F64) / 30.0, 0.0, 2.0), 0.0),
            torch.where(loop, 0.0, torch.clamp((total - t).to(F64) / 60.0, 0.0, 2.0)), loop.to(F64)]
    fl = (r[:, P_FFLAGS:P_AFLAGS + 1, None] & C.flag_masks).reshape(N, -1)[:, C.flag_sel] != 0
    out = torch.cat((torch.stack(cols, 1), fl.to(F64)), 1)
    out = torch.where(known[:, None], out, 0.0)
    return out.to(torch.float32)


def habit_t(S, g, s):
    mt = S.t["mt"][g].to(F64)
    mins = torch.clamp(mt, min=60) / 3600.0
    rate = S.t["habit"][g, s].to(F64) / mins[:, None]
    return torch.cat((torch.clamp(rate / 30.0, max=2.0), torch.clamp(mt / 18000.0, max=2.0)[:, None]), 1)


# ---- objects --------------------------------------------------------------------------------------------------

def gather_objs(S, g, s, ok):
    st = S.t["obj_start"][g, s]
    cnt = torch.where(ok, S.t["obj_count"][g, s].long(), 0)
    N = len(g)
    samp = torch.repeat_interleave(torch.arange(N, device=g.device), cnt)
    off = torch.cumsum(cnt, 0) - cnt
    rows = torch.repeat_interleave(st, cnt) + (torch.arange(int(cnt.sum()), device=g.device)
                                               - torch.repeat_interleave(off, cnt))
    return samp, rows


def object_raw_t(S, rows, v2):
    t = S.t
    E = len(rows)
    nb = t["o_box_n"][rows].long()
    nh, na, nr = nb[:, 0], nb[:, 1], nb[:, 2]
    bs = t["o_box_start"][rows]
    rot = t["o_attack_rot"][rows].long()
    big = 1 << 40
    dev = rows.device
    l = torch.full((E,), big, dtype=I64, device=dev); tt = l.clone()
    r = torch.full((E,), -big, dtype=I64, device=dev); b = r.clone()
    k = torch.zeros(E, dtype=I64, device=dev)
    has_rot = torch.zeros(E, dtype=torch.bool, device=dev)
    box_t = t["box"]
    for i in range(5):
        on = i < na
        if not bool(on.any()):
            break
        box = box_t[torch.where(on, bs + nh + i, 0)].long()
        isr = on & (((rot >> i) & 1) == 1) & (k < nr)
        rb = box_t[torch.where(isr, bs + nh + na + k, 0)].long()
        L, Tt = box[:, 0], box[:, 1]
        xs = torch.where(isr[:, None], torch.stack((L, L + rb[:, 0], L + rb[:, 0] + rb[:, 2], L + rb[:, 2]), 1),
                         torch.stack((box[:, 0], box[:, 2], box[:, 0], box[:, 2]), 1))
        ys = torch.where(isr[:, None], torch.stack((Tt, Tt + rb[:, 1], Tt + rb[:, 1] + rb[:, 3], Tt + rb[:, 3]), 1),
                         torch.stack((box[:, 1], box[:, 3], box[:, 1], box[:, 3]), 1))
        l = torch.where(on, torch.minimum(l, xs.amin(1)), l); r = torch.where(on, torch.maximum(r, xs.amax(1)), r)
        tt = torch.where(on, torch.minimum(tt, ys.amin(1)), tt); b = torch.where(on, torch.maximum(b, ys.amax(1)), b)
        has_rot |= isr
        k += isr.long()
    boxed = na > 0
    z = lambda v: torch.where(boxed, v, 0)
    coll = torch.where(v2, t["o_collision_type"][rows].long(), -1)
    lim = torch.where(v2, t["o_collision_limit"][rows].long(), -1)
    return torch.stack((z(l), z(tt), z(r), z(b), z(has_rot.long()), t["o_direction"][rows].long(),
                        (t["o_active"][rows] != 0).long(), torch.clamp(na, min=0), coll, lim), 1)


def object_geometry_t(r, o, m, ego):
    E = r.shape[0]
    dev = r.device
    out = torch.zeros((E, len(GEO.GEO_COLS)), dtype=F64, device=dev)
    out[:, 9] = GEO.ETA_NONE
    if E == 0:
        return out
    bl, bt, br, bb = (r[:, k].to(F64) for k in range(4))
    sgn = torch.sign(r[:, 5]).to(F64)
    boxed = r[:, 7] > 0
    vx_ego = o[:, 2] * sgn * ego
    cx = 0.5 * (bl + br)
    cy = -0.5 * (bt + bb)
    dx = (cx - m[:, 0]) * ego
    dy = cy - m[:, 1]
    py = m[:, 1] + GEO.BODY_DY
    ex = torch.clamp(torch.maximum(bl - m[:, 0], m[:, 0] - br), min=0.0)
    ey = torch.clamp(torch.maximum(-bb - py, py + bt), min=0.0)
    edge = torch.hypot(ex, ey)
    ddy = cy - py
    dist = torch.clamp(torch.hypot(dx, ddy), min=1.0)
    closing = torch.where(sgn != 0, -(dx * (vx_ego - m[:, 2]) + ddy * (o[:, 3] - m[:, 3])) / dist, 0.0)
    eta = torch.where(edge <= 0.0, 0.0, torch.where(closing > 1.0, edge / torch.where(closing > 1.0, closing, 1.0),
                                                     GEO.ETA_NONE))
    out[:, 0] = boxed.to(F64)
    out[:, 1] = torch.where(boxed, dx, 0.0)
    out[:, 2] = torch.where(boxed, dy, 0.0)
    out[:, 3] = torch.where(boxed, torch.abs(br - bl), 0.0)
    out[:, 4] = torch.where(boxed, torch.abs(bb - bt), 0.0)
    out[:, 5] = torch.where(boxed, edge, 0.0)
    out[:, 6] = vx_ego
    out[:, 7] = o[:, 3]
    out[:, 8] = torch.where(boxed, closing, 0.0)
    out[:, 9] = torch.where(boxed, eta, GEO.ETA_NONE)
    return out


def live_threat_t(r, own):
    coll, lim = r[:, 8], r[:, 9]
    known = coll >= 0
    can = ~known | (lim > 0) | (coll == 0)
    return ~own & (r[:, 6] != 0) & (r[:, 7] > 0) & can


def contact_inputs_t(r):
    coll, lim = r[:, 8], r[:, 9]
    known = coll >= 0
    out = torch.zeros((len(r), len(TH.CONTACT_COLS)), dtype=F64, device=r.device)
    out[:, 0] = known.to(F64)
    out[:, 1] = torch.where(known, torch.clamp(lim, 0, 8), 0).to(F64)
    idx = torch.full((len(r),), len(TH.CONTACT_TYPES) - 1, dtype=I64, device=r.device)
    for v, k in TH._CT_INDEX.items():
        idx = torch.where(coll == v, k, idx)
    rows = torch.nonzero(known)[:, 0]
    out[rows, 2 + idx[rows]] = 1.0
    return out


def threat_radar_t(live, graze, cx, cy, edge, eta, rows, N, third_values, near_px, above_px, above_dx, third):
    nc = len(TH.CELL_COLS)
    ncell = 2 * len(TH.SECTORS)
    W = len(TH.RADAR_COLS)
    out = torch.zeros((N, W), dtype=F64, device=live.device)
    out[:, 0::nc] = TH.EDGE_EMPTY
    out[:, 1::nc] = GEO.ETA_NONE
    idx = torch.nonzero(live)[:, 0]
    if len(idx) == 0:
        return out
    horiz = torch.ones(len(idx), dtype=torch.bool, device=live.device) if above_dx is None else \
        torch.abs(cx[idx]) < above_dx
    sec = torch.where(edge[idx] < near_px, 0, torch.where((cy[idx] > above_px) & horiz, 1,
                                                          torch.where(cx[idx] >= 0.0, 2, 3)))
    cell = 2 * sec + torch.where(graze[idx], 0, 1)
    r = rows[idx]
    key = r * ncell + cell
    e = edge[idx]
    o1 = torch.sort(e, stable=True).indices
    o2 = torch.sort(key[o1], stable=True).indices
    order = o1[o2]
    ks = key[order]
    first = torch.ones(len(order), dtype=torch.bool, device=live.device)
    first[1:] = ks[1:] != ks[:-1]
    sel = order[first]
    out[r[sel], cell[sel] * nc] = e[sel]
    flat = out.view(-1)
    base = r * W + cell * nc
    if third == "max":
        flat.scatter_reduce_(0, base + 2, third_values[idx], reduce="amax", include_self=True)
    else:
        out[r[sel], cell[sel] * nc + 2] = cy[idx][sel]
    flat.scatter_reduce_(0, base + 1, eta[idx], reduce="amin", include_self=True)
    flat.scatter_add_(0, base + 3, torch.ones_like(e))
    return out


def object_activation_t(C, ch, act, fr, na):
    key = ch * 65536 + act
    E = len(key)
    if len(C.at_keys):
        idx, hit = _lookup(C.at_keys, key)
        known = hit
    else:
        idx = torch.zeros(E, dtype=I64, device=key.device)
        known = torch.zeros(E, dtype=torch.bool, device=key.device)
    from .model_v12 import ACTIVATION_DORMANT_P, ACTIVATION_ETA_FRAMES, ACTIVATION_ETA_MAX
    p_key = C.at_p_hit[idx]
    frf = fr.to(F64)
    p = torch.where(known, p_key, C.at_global)
    dormant = known & (na == 0) & (p_key >= ACTIVATION_DORMANT_P) & (frf < C.at_p90[idx])
    eta = torch.where(dormant & C.at_cd[idx], torch.clamp((C.at_p50[idx] - frf) / ACTIVATION_ETA_FRAMES, 0.0,
                                                          ACTIVATION_ETA_MAX), 0.0)
    return torch.stack((torch.clamp(p, 0.0, 1.0), dormant.to(F64), eta), 1).to(torch.float32)


def _in_t(a, lo, hi):
    return ((a[:, None] >= lo) & (a[:, None] <= hi)).any(1)


def triggers_t(C, ph, na, fr, char, F, Fxy, io, iop, oxy):
    """object_triggers.TriggerRules.evaluate_ctx with precomputed phase ids (float32 [E, 3])."""
    tr = C.tr
    E = len(ph)
    dev = ph.device
    armed = tr["_p_live"][ph] + tr["_p_auto"][ph] * (na > 0).to(F64)
    eta = torch.zeros(E, dtype=F64, device=dev)
    cond = tr["_p_cond"][ph]
    c = torch.nonzero(cond)[:, 0]
    if len(c):
        p = ph[c]
        typ = tr["p_type"][p]
        f = fr[c]
        own, opp = io[c], iop[c]
        t = tr["p_t"][p]
        level = torch.clamp(F[own, FC_LV0 + tr["p_slot"][p]], 0, 4)
        if C.tr_any_lv:
            lvp = tr["p_tlv"][p, 0] >= 0
            t = torch.where(lvp, tr["p_tlv"][p, level], t)
        a_c = armed[c].clone()
        e_c = torch.zeros(len(c), dtype=F64, device=dev)
        tm = (typ == TIMER) | (typ == INPUT)
        a_c = torch.where(tm, (f >= t).to(F64), a_c)
        e_c = torch.where(tm, torch.where(f < t, (t - f + tr["p_add"][p]).to(F64), 0.0), e_c)
        s = typ == TSTOP
        ts = F[own, FC_TS]
        ok = (ts == 0) & (f >= t)
        a_c = torch.where(s, ok.to(F64), a_c)
        e_c = torch.where(s, torch.where(ok, 0, torch.maximum(ts, t - f)).to(F64), e_c)
        o = typ == OWNER
        act = F[own, FC_ACT]
        okk = _in_t(act, tr["p_act_lo"][p], tr["p_act_hi"][p])
        sq, po = F[own, FC_SEQ], F[own, FC_POSE]
        okk &= (sq >= tr["p_oseq"][p, 0]) & (sq <= tr["p_oseq"][p, 1])
        okk &= (po >= tr["p_opose"][p, 0]) & (po <= tr["p_opose"][p, 1])
        okk &= ~tr["p_ts0"][p] | (F[own, FC_TS] == 0)
        a_c = torch.where(o, okk.to(F64), a_c)
        an = typ == ANIM
        if bool(an.any()):
            aa, ae = _anim_t(tr, p, char[c], F, own)
            a_c = torch.where(an, aa.to(F64), a_c)
            e_c = torch.where(an, ae.to(F64), e_c)
        pp = typ == PROX
        if bool(pp.any()):
            w = torch.where(tr["p_owner"][p], own, opp)
            actw = F[w, FC_ACT]
            dx = torch.where(torch.isnan(tr["p_dxlv"][p, 0]), tr["p_dx"][p], tr["p_dxlv"][p, level])
            okp = (F[w, FC_VIS] != 0) & (f >= tr["p_arm"][p])
            okp &= torch.abs(Fxy[w, 0] - oxy[c, 0]) <= dx
            okp &= torch.abs(Fxy[w, 1] - oxy[c, 1]) <= tr["p_dy"][p]
            okp &= ~_in_t(actw, tr["p_ex_lo"][p], tr["p_ex_hi"][p])
            okp &= ~tr["p_has_acts"][p] | _in_t(actw, tr["p_act_lo"][p], tr["p_act_hi"][p])
            a_c = torch.where(pp, okp.to(F64), a_c)
            e_c = torch.where(pp, torch.where(~okp & (t > 0) & (f < t), (t - f).to(F64), 0.0), e_c)
        armed[c] = a_c
        eta[c] = e_c
    return torch.stack((armed, torch.clamp(eta * (1.0 / ETA_FRAMES), max=ETA_MAX), tr["p_kind"][ph]), 1).to(torch.float32)


def _anim_t(tr, p, char, F, w):
    Fw = F[w]
    act, sq, po, pf = Fw[:, FC_ACT], Fw[:, FC_SEQ], Fw[:, FC_POSE], Fw[:, FC_FRAME]
    ka = (p << 40) | (char << 16) | act
    ia, in_acts = _lookup(tr["_a_keys"], ka)
    S = tr["p_seq"][p]
    past = (sq > S) | ((sq == S) & (po >= tr["p_pose"][p]))
    k3 = (char << 32) | (act << 16) | sq
    i3, hit3 = _lookup(tr["_t_keys"], k3)
    tot = tr["_t_tot"][i3]
    pos = tr["_t_cum"][i3] + torch.where(tr["_t_loop"][i3], torch.remainder(pf, torch.clamp(tot, min=1)), pf)
    target = torch.where(in_acts, tr["_a_tgt"][ia], -1)
    win = tr["p_win"][p]
    in_win = (win == 0) | ((target >= 0) & (pos - target < win))
    armed = (in_acts & past & in_win & (~tr["p_ts0"][p] | (Fw[:, FC_TS] == 0))) | (tr["p_rel"][p] & ~in_acts)
    ok = ~past & (target >= 0) & hit3 & (tr["_t_nloop"][i3] >= S)
    eta = torch.where(ok, torch.clamp(target - pos, min=0) + tr["p_add"][p], 0)
    return armed, eta


def pad_t(samp, key, tok, act, N, cap):
    dev = tok.device
    out = torch.zeros((N, cap, A.OBJ_DIM), dtype=torch.float32, device=dev)
    oa = torch.zeros((N, cap), dtype=I64, device=dev)
    om = torch.zeros((N, cap), dtype=torch.bool, device=dev)
    if len(samp):
        o1 = torch.sort(key, stable=True).indices
        o2 = torch.sort(samp[o1], stable=True).indices
        o = o1[o2]
        s = samp[o]
        pos = torch.arange(len(s), device=dev) - torch.searchsorted(s, s, right=False)
        k = pos < cap
        out[s[k], pos[k]] = tok[o][k]
        oa[s[k], pos[k]] = act[o][k]
        om[s[k], pos[k]] = True
    return out, oa, om


# ---- whole samples --------------------------------------------------------------------------------------------

def hurt_extent_t(hb, n, y):
    """assemble_v13.hurt_extent on device."""
    n = torch.clamp(n.long(), max=5)
    on = torch.arange(5, device=hb.device)[None, :] < n[:, None]
    has = n > 0
    inf = torch.tensor(float("inf"), dtype=F64, device=hb.device)
    top = torch.where(has, torch.where(on, -hb[:, :, 1].to(F64), -inf).amax(1), y + A.STAND_BOX_H)
    bot = torch.where(has, torch.where(on, -hb[:, :, 3].to(F64), inf).amin(1), y)
    return top, bot, (top + bot) / 2.0, has


def vert_features_t(my, oy, ovy, ovy_prev, prev_ok, lag, me_hurt, opp_hurt, ext_both, kk):
    """assemble_v13.vert_features on device (float64 [N, len(VERT_COLS)])."""
    c = lambda v: torch.clamp(v / A.VERT_SCALE, -A.VERT_CLIP, A.VERT_CLIP)
    g = torch.where(prev_ok, torch.clamp(ovy - ovy_prev, -1.0, 0.0), torch.zeros_like(ovy))
    pred = lambda tt: torch.clamp(oy + tt * ovy + g * tt * (tt + 1) / 2.0, min=0.0)
    dy = oy - my
    mt, mb, mc, mh = me_hurt
    ot, ob, oc, oh = opp_hurt
    lag = lag.to(F64)
    out = torch.stack((c(dy), torch.clamp(torch.abs(dy) / A.VERT_SCALE, max=A.VERT_CLIP), (my > 0).to(F64),
                       (oy > 0).to(F64), c(oc - mc), c(ot - my), c(ob - my), (ext_both & mh & oh).to(F64),
                       c(pred(lag) - my), c(pred(lag + A.VERT_HORIZON) - my)), 1)
    keep_me = torch.zeros(len(A.VERT_COLS), dtype=torch.bool, device=my.device)
    keep_me[A.VERT_COLS.index("v_me_air")] = True
    return torch.where(keep_me[None, :], out, out * kk.to(F64)[:, None])


def assemble_t(S, g_me, sides, g_opp, ready, K, pend, ext_drop, opp_prev_ok=None):
    """assemble_v13.assemble for global frame indices of the DeviceStore (no probes). opp_prev_ok: bool [N], the
    frame before the observed opponent frame is in the same segment (vertical height extrapolation)."""
    C, t = S.consts, S.t
    dev = g_me.device
    N = len(g_me)
    rows = torch.arange(N, device=dev)
    opp = 1 - sides
    ext_me = t["ok"][g_me] & ~ext_drop
    opp_known = ready & (t["p_i8"][g_opp, opp, 0] != 0)
    ext_op = t["ok"][g_opp] & opp_known & ~ext_drop
    face = torch.where(t["p_i8"][g_me, sides, 0] < 0, -1.0, 1.0).to(F64)
    allslots = torch.ones((N, 5), dtype=torch.bool, device=dev)
    ones = torch.ones(N, dtype=F64, device=dev)
    me = fighter_t(S, g_me, g_me, sides, ones, ext_me, ones, allslots)
    ofc_ = torch.where(t["p_i8"][g_opp, opp, 0] < 0, -1.0, 1.0).to(F64)
    op = fighter_t(S, g_opp, g_me, opp, ofc_ * face, ext_op, torch.zeros(N, dtype=F64, device=dev),
                   allslots & opp_known[:, None]) * opp_known[:, None].to(F64)
    pf_me = t["p_frame"][g_me, sides]
    pf_op = t["p_frame"][g_opp, opp]
    # knowledge (wire_cache_v12.knowledge_block_from_cache)
    u_me = t["p_u16"][g_me, sides].long()
    u_op = t["p_u16"][g_opp, opp].long()
    ch_me = t["p_i8"][g_me, sides, 1].long()
    ch_op = t["p_i8"][g_opp, opp, 1].long()
    a_me = C.kn_amat[torch.clamp(ch_me, 0, N_CHARS - 1) * N_ACTIONS + torch.clamp(u_me[:, 0], 0, N_ACTIONS - 1)]
    a_op = torch.where(opp_known[:, None],
                       C.kn_amat[torch.clamp(ch_op, 0, N_CHARS - 1) * N_ACTIONS + torch.clamp(u_op[:, 0], 0, N_ACTIONS - 1)],
                       0.0)
    tru = torch.ones(N, dtype=torch.bool, device=dev)
    fal = ~tru
    zero = torch.zeros(N, dtype=I64, device=dev)
    b_me = kn_fighter_t(C, tru, ch_me, u_me[:, 0], u_me[:, 1], u_me[:, 2], u_me[:, 3], tru, zero, fal)
    b_op = kn_fighter_t(C, opp_known, ch_op, u_op[:, 0], u_op[:, 1], u_op[:, 2], zero, fal, pf_op, ext_op)
    kn_me = torch.cat((a_me, b_me), 1).to(F64)
    kn_op = torch.cat((a_op, b_op), 1).to(F64) * opp_known[:, None].to(F64)
    habit = habit_t(S, g_opp, opp) * opp_known[:, None].to(F64)
    self_num = torch.cat((me, kn_me), 1)
    opp_num = torch.cat((op, kn_op, habit, opp_known[:, None].to(F64)), 1)

    # relative
    mx, my, mvx, mvy = (t["p_f32"][g_me, sides, k].to(F64) for k in range(4))
    ox, oy, ovx, ovy = (t["p_f32"][g_opp, opp, k].to(F64) for k in range(4))
    ofc = ofc_
    dx, dy = (ox - mx) * face, oy - my
    kk = opp_known.to(F64)
    osp = t["p_u16"][g_me, opp, 4].to(F64)
    opp_act = u_op[:, 0]
    blocking = (opp_act >= 150) & (opp_act <= 166)
    zf = torch.zeros(N, dtype=F64, device=dev)
    geo_rel = torch.stack((dx / A.X_MAX, dy / 1000.0, torch.abs(dx) / A.X_MAX, torch.hypot(dx, dy) / A.X_MAX,
                           torch.clamp((ovx * ofc * face - mvx) / 16.0, -4, 4), torch.clamp((ovy - mvy) / 16.0, -4, 4),
                           (torch.sign(ox - mx) == face).to(F64), (torch.sign(mx - ox) == ofc).to(F64), zf,
                           torch.minimum(ox, A.X_MAX - ox) / 640.0, zf, torch.ones_like(zf),
                           (osp < 200).to(F64), ((osp < 250) & blocking).to(F64),
                           torch.clamp(t["p_u16"][g_me, sides, 8].to(F64) / 30.0, 0, 2),
                           torch.clamp(t["p_u16"][g_me, opp, 8].to(F64) / 30.0, 0, 2)), 1) * kk[:, None]
    geo_rel[:, 8] = torch.minimum(mx, A.X_MAX - mx) / 640.0
    geo_rel[:, 10] = torch.where(face > 0, mx, A.X_MAX - mx) / A.X_MAX
    geo_rel[:, 11] = kk
    both = ext_me & ext_op
    fb = fighter_box_features_t(fighter_boxes_t(S, g_me, sides), fighter_boxes_t(S, g_opp, opp))
    keep01 = torch.zeros(fb.shape[1], dtype=torch.bool, device=dev)
    keep01[:2] = True
    fb = torch.where(keep01, fb, torch.clamp(fb / 320.0, -1.0, 3.0)) * both[:, None].to(F64)

    # objects
    s_own, r_own = gather_objs(S, g_me, sides, ext_me)
    s_en, r_en = gather_objs(S, g_opp, opp, ext_op)
    samp = torch.cat((s_own, s_en))
    orow = torch.cat((r_own, r_en))
    own = torch.cat((torch.ones(len(s_own), dtype=torch.bool, device=dev),
                     torch.zeros(len(s_en), dtype=torch.bool, device=dev)))
    gsrc = torch.cat((g_me[s_own], g_opp[s_en]))
    oside = torch.where(own, sides[samp], opp[samp])
    v2 = (t["flags"][gsrc].long() & EXT_OBJ_V2) != 0
    raw = object_raw_t(S, orow, v2)
    ochar = t["p_i8"][gsrc, oside, 1].long()
    oxyv = torch.stack([t["o_" + n][orow].to(F64) for n in ("x", "y", "vx", "vy")], 1)
    # fighter context (assemble_v13._fctx_batch): my side from g_me, the opponent's from g_opp
    Fc = torch.zeros((N, 2, FC_DIM), dtype=I64, device=dev)
    Fxy = torch.zeros((N, 2, 2), dtype=F64, device=dev)
    for gsel, sd, vis in ((g_me, sides, tru), (g_opp, opp, opp_known)):
        Fc[rows, sd, FC_VIS] = (vis & (t["p_i8"][gsel, sd, 0] != 0)).long()
        Fc[rows, sd, FC_ACT:FC_ACT + 3] = t["p_u16"][gsel, sd, :3].long()
        Fc[rows, sd, FC_FRAME] = t["p_frame"][gsel, sd]
        Fc[rows, sd, FC_TS] = torch.clamp(t["p_time_stop"][gsel, sd].long(), 0, TS_MAX)
        Fc[rows, sd, FC_LV0:] = slot_levels_t(t["p_skills"][gsel, sd].long(), t["p_i8"][gsel, sd, 1].long())
        Fxy[rows, sd] = t["p_f32"][gsel, sd, :2].to(F64)
    me4 = torch.stack((mx, my, mvx, mvy), 1)
    geo = object_geometry_t(raw, oxyv, me4[samp], face[samp])
    live = live_threat_t(raw, own)
    ct = contact_inputs_t(raw)
    oaf = t["o_attack_flags"][orow]
    # knowledge: phase / kn code from the objfeat store, the rest here
    code = t["o_kncode"][orow].long()
    kn = torch.where((code >= 0)[:, None], torch.stack((torch.ones_like(code, dtype=F64), (code >> 2).to(F64) / 60.0,
                                                        ((code >> 1) & 1).to(F64), (code & 1).to(F64)), 1), 0.0)
    kn = kn.to(torch.float32)
    oact_raw = t["o_action"][orow].long()
    ofr = t["o_frame"][orow]
    act3 = object_activation_t(C, ochar, oact_raw, ofr, raw[:, 7])
    io = 2 * samp + oside
    iop = 2 * samp + (1 - oside)
    trig3 = triggers_t(C, t["o_phase"][orow].long(), raw[:, 7], ofr, ochar, Fc.reshape(2 * N, FC_DIM),
                       Fxy.reshape(2 * N, 2), io, iop, oxyv[:, :2])
    kidx = torch.clamp(torch.round(trig3[:, 2].to(F64) * 5.0).long(), 0, len(KIND_NAMES) - 1)
    kind = torch.nn.functional.one_hot(kidx, len(KIND_NAMES)).to(torch.float32)
    trig = torch.cat((trig3[:, :2], kind), 1)
    graze = (oaf >> 22) & 1
    radar = threat_radar_t(live, graze.bool(), geo[:, 1], geo[:, 2], geo[:, 5], geo[:, 9], samp, N,
                           (((oaf >> 1) & 1) ^ ((oaf >> 2) & 1)).to(F64), TH.SPEC_RADAR["near_px"],
                           TH.SPEC_RADAR["above_px"], TH.SPEC_RADAR["above_dx"], TH.SPEC_RADAR["third"])
    radar_s = radar.clone()
    radar_s[:, 0::4] = 1.0 - torch.clamp(radar[:, 0::4] / TH.EDGE_EMPTY, 0, 1)
    radar_s[:, 1::4] = 1.0 - torch.clamp(radar[:, 1::4] / 60.0, 0, 1)
    radar_s[:, 3::4] = torch.clamp(radar[:, 3::4] / 4.0, max=1.0)
    gs = geo.clone()
    gs[:, 1] /= A.X_MAX; gs[:, 2] /= 1000.0; gs[:, 3] /= 128.0; gs[:, 4] /= 128.0; gs[:, 5] /= A.X_MAX
    gs[:, 6] /= 32.0; gs[:, 7] /= 32.0; gs[:, 8] /= 32.0
    gs[:, 9] = 1.0 - torch.clamp(geo[:, 9] / 60.0, 0, 1)
    gs = torch.clamp(gs, -3, 8)
    ct[:, 1] /= 8.0
    ohp = t["o_hp"][orow].to(F64)
    tok = torch.cat((torch.stack(((~own).to(F64), (t["o_active"][orow] != 0).to(F64), raw[:, 4].to(F64),
                                  raw[:, 7].to(F64) / 5.0, t["o_n_hurt"][orow].to(F64) / 5.0, lg_t(ohp),
                                  torch.clamp(t["o_hitstop"][orow].to(F64) / 30.0, 0, 2),
                                  torch.clamp(t["o_graze_counter"][orow].to(F64) / 8.0, 0, 2),
                                  torch.clamp(t["o_projectile_hits"][orow].to(F64) / 8.0, 0, 2),
                                  live.to(F64), ((geo[:, 0] > 0) & (geo[:, 5] <= 0)).to(F64)), 1),
                     gs, ct, attack_flag_features_t(oaf), kn.to(F64), act3.to(F64), trig.to(F64)), 1).to(torch.float32)
    oact = _obj_act_index(C, ochar, oact_raw)
    threat = ~own & (live | (act3[:, 1] > 0.5) | (kn[:, 2] > 0.5) | (trig[:, 0] > 0.5))
    edge = torch.where(geo[:, 0] > 0, geo[:, 5], torch.hypot(oxyv[:, 0] - mx[samp], oxyv[:, 1] - my[samp]))
    obj_e, obj_e_act, obj_e_mask = pad_t(samp[threat], edge[threat], tok[threat], oact[threat], N, A.E_ENEMY)
    bg = ~threat & (t["o_active"][orow] != 0)
    obj_b, obj_b_act, obj_b_mask = pad_t(samp[bg], edge[bg], tok[bg], oact[bg], N, A.E_BACK)
    if opp_prev_ok is None:
        opp_prev_ok = torch.zeros(N, dtype=torch.bool, device=dev)
    ovy_prev = t["p_f32"][torch.clamp(g_opp - 1, min=0), opp, 3].to(F64)
    hb_me, hb_op = fighter_boxes_t(S, g_me, sides)[:2], fighter_boxes_t(S, g_opp, opp)[:2]
    vert = vert_features_t(my, oy, ovy, ovy_prev, opp_prev_ok, g_me - g_opp,
                           hurt_extent_t(hb_me[0], torch.where(ext_me, hb_me[1], 0), my),
                           hurt_extent_t(hb_op[0], torch.where(ext_op, hb_op[1], 0), oy), both, kk)
    rel = torch.cat((geo_rel, fb, radar_s, vert), 1)

    # cards
    me_char, op_char = ch_me, t["p_i8"][g_me, opp, 1].long()
    me_cards = t["p_cards"][g_me, sides].long()
    op_cards = t["p_cards"][g_me, opp].long()
    applied = t["frame_meta"][g_me, 0].long()
    op_cards = torch.where((applied == A.MOUNTAIN_VAPOR)[:, None], T.NO_CARD, op_cards)
    ci_me = _card_index(C, me_char[:, None], me_cards)
    ci_op = _card_index(C, op_char[:, None], op_cards)
    weather = applied
    disp = t["frame_meta"][g_me, 1].long()
    counter = t["frame_meta"][g_me, 2].to(F64)
    active = (weather >= 0) & (weather < CLEAR)
    aurora = active & (disp == AURORA) & A.AURORA_MASK
    w_vis = torch.where(aurora, AURORA, weather)

    def dyn_cost(cards, ci, side_rows, gsel):
        base = torch.where(ext_me[:, None], t["p_card_cost"][gsel, side_rows].long(), C.card_cost[ci])
        base = torch.where(base >= T.NO_CARD, C.card_cost[ci], base)
        cloudy = (w_vis == CLOUDY)[:, None] & (cards >= 200) & (base > 1)
        return torch.where(cloudy, base - 1, base)

    def hand(cards, ci, cost):
        has = cards < T.NO_CARD
        n = has.sum(1)
        cs = torch.where(has, torch.clamp(cost, max=5), 0).to(F64)
        typ = C.card_sem3[ci]
        o = torch.cat((has[..., None].to(F64), cs[..., None] / 5.0, (has & (cs <= n[:, None]))[..., None].to(F64), typ,
                       C.card_func[ci]), 2)
        return o.reshape(len(cards), -1)
    hand_me = hand(me_cards, ci_me, dyn_cost(me_cards, ci_me, sides, g_me))
    hand_op = hand(op_cards, ci_op, dyn_cost(op_cards, ci_op, opp, g_me))
    gauge = []
    em = ext_me.to(F64)
    for sd in (sides, opp):
        cg = t["p_card_gauge"][g_me, sd].to(F64) / 500.0 * em
        cc = t["p_card_count"][g_me, sd].to(F64)
        gauge += [cg, cc / 5.0 * em, (1.0 - cg) * em, (cc >= 5).to(F64) * em]
    card = torch.cat((hand_me, hand_op, torch.stack(gauge, 1)), 1)

    # weather
    fc = ~active & (disp >= 0) & (disp < CLEAR)
    st = torch.stack((active.to(F64), torch.where(active, counter / 1000.0, 0.0), torch.where(fc, counter / 1000.0, 0.0),
                      (fc & (counter >= 850)).to(F64), (active & (counter <= 150)).to(F64)), 1)
    eff = torch.where(active[:, None], C.effect[torch.clamp(w_vis, 0, N_WEATHERS)], 0.0)
    prev = torch.where(fc[:, None], C.effect[torch.clamp(disp, 0, N_WEATHERS)], 0.0) \
        * torch.clamp(counter / 999.0, 0, 1)[:, None]
    wx = torch.cat((st, eff, prev), 1)

    # pending keys
    pd = torch.zeros((N, A.PEND_DIM), dtype=torch.float32, device=dev)
    Kc = torch.clamp(K, 0, A.K_MAX)
    pd[rows, torch.where(Kc <= A.K_MAX_OLD, Kc, A.PEND_DIM_OLD + Kc - (A.K_MAX_OLD + 1))] = 1.0
    for j in range(A.K_MAX):
        on = K > j
        if j >= A.K_MAX_OLD and not bool(on.any()):
            continue
        d, b = ego_key_t(C, pend[:, j, 0], pend[:, j, 1], pend[:, j, 2], face)
        idx = torch.nonzero(on)[:, 0]
        col = A.pend_slot_col(j)
        pd[idx, col + d[idx]] = 1.0
        pd[idx, col + 9:col + 15] = b[idx]
    ids = torch.stack((_act_index(C, me_char, u_me[:, 0]),
                       torch.where(opp_known, _act_index(C, ch_op, opp_act), 0),
                       me_char + 1, torch.where(opp_known, op_char + 1, 0)), 1)
    f = lambda a: torch.nan_to_num(a.to(F64), nan=0.0, posinf=0.0, neginf=0.0).to(torch.float32)
    return dict(self=f(self_num), opp=f(opp_num), rel=f(rel), card=f(card), pend=pd, weather=f(wx), ids=ids,
                card_idx=torch.cat((ci_me, ci_op), 1),
                weather_ids=torch.stack((torch.where(active, torch.clamp(w_vis, 0, 21), 21) + 1,
                                         torch.clamp(disp, 0, 21) + 1), 1),
                obj_e=obj_e, obj_e_act=obj_e_act, obj_e_mask=obj_e_mask, obj_b=obj_b, obj_b_act=obj_b_act,
                obj_b_mask=obj_b_mask, ext_ok=ext_me.to(torch.float32))


# ---- windows and batches --------------------------------------------------------------------------------------

class DeviceRows:
    """bc_v13.Index rows of the resident blocks as device tensors: global frame of the segment start, side,
    segment length; plus the per-start sampling CDF (start weight x player weight) for training rows."""

    def __init__(self, S, idx, slot_of_block, train=True, weights=None):
        rows = idx.train if train else idx.val
        self.ri = [ri for ri in rows if idx.rows[ri][0] in slot_of_block]
        dev = S.device
        g0, side, ss, L = [], [], [], []
        w = []
        for ri in self.ri:
            k, stem, f0, f1, s, a, b, pw, v = idx.rows[ri]
            g0.append(S.frame_offset(slot_of_block[k]) + f0 + a)
            side.append(s); ss.append(a); L.append(b - a)
            if train:
                if weights is not None and ri in weights:
                    w.append(weights[ri])
                else:
                    sw = idx._start_weights(ri) if (idx.weather_w or idx.bullet_w or getattr(idx, "air_w", None)) \
                        else np.ones(b - a - idx.need + 1)
                    w.append(sw * pw)
        self.g0 = torch.tensor(g0, dtype=I64, device=dev)
        self.side = torch.tensor(side, dtype=I64, device=dev)
        self.ss = torch.tensor(ss, dtype=I64, device=dev)
        self.local_of = {ri: i for i, ri in enumerate(self.ri)}
        if train:
            if not w:
                raise ValueError("no training rows in the resident blocks (all held out?)")
            n = np.asarray([len(x) for x in w])
            self.start_off = torch.tensor(np.r_[0, np.cumsum(n)], dtype=I64, device=dev)
            self.cdf = torch.tensor(np.cumsum(np.concatenate(w)), dtype=F64, device=dev)


class DeviceSampler:
    """Training windows on device: rows / starts from the CDF, K, ext drop, h reset, copycat spans."""

    def __init__(self, S, idx, slot_of_block, chunk, seed, weights=None):
        self.S, self.idx, self.chunk, self.seed = S, idx, chunk, seed
        self.rows = DeviceRows(S, idx, slot_of_block, train=True, weights=weights)
        self.kc = torch.tensor(np.cumsum(BC.K_PROBS), dtype=F64, device=S.device)
        self.kv = torch.tensor(BC.K_CHOICES, dtype=I64, device=S.device)

    def windows(self, step, B):
        dev = self.S.device
        g = torch.Generator(device=dev)
        g.manual_seed(BC._h(self.seed, "gpu_windows", int(step)))
        R = self.rows
        u = torch.rand(B, generator=g, device=dev, dtype=F64) * R.cdf[-1]
        flat = torch.clamp(torch.searchsorted(R.cdf, u, right=True), max=len(R.cdf) - 1)
        r = torch.searchsorted(R.start_off, flat, right=True) - 1
        start_local = flat - R.start_off[r]
        K = self.kv[torch.searchsorted(self.kc, torch.rand(B, generator=g, device=dev, dtype=F64), right=True)
                    .clamp(max=len(self.kv) - 1)]
        drop = torch.rand(B, generator=g, device=dev) < self.idx.ext_drop
        reset = torch.rand(B, generator=g, device=dev) < self.idx.h_zero
        hz = torch.randint(1, self.chunk, (B,), generator=g, device=dev)       # drawn in every mode (same stream)
        cut = self.cut(step)
        hz = torch.where(reset, hz if cut is None else torch.full_like(hz, cut), -1)
        spans = copycat_spans_t(self.chunk, B, self.idx.copycat, g, dev) if self.idx.copycat else None
        if getattr(self.idx, "delay8", None):
            dp = delay_processes_t(np.random.default_rng([self.seed, int(step), 8]), B, self.chunk, self.idx.delay8, dev)
            return r, start_local, dp, drop, hz, spans        # K slot carries the per-decision processes
        return r, start_local, K, drop, hz, spans

    def cut(self, step):
        """The step's shared h_zero reset position (host int; bc_v13.step_reset_cut), None for "independent"."""
        return BC.step_reset_cut(getattr(self.idx, "reset_cut", "independent"), self.chunk, self.seed, step)


def copycat_spans_t(Tn, B, cfg, gen, dev, n_pairs=24):
    """bool [Tn, B]: bc_v13.copycat_spans' stationary alternating renewal process, vectorized (geometric span /
    gap lengths, the first segment's state ~ coverage)."""
    cover, span = cfg
    gap = span * (1.0 - cover) / cover
    on0 = torch.rand(B, generator=gen, device=dev) < cover
    U = torch.rand((B, 2 * n_pairs), generator=gen, device=dev, dtype=F64).clamp_min(1e-300)
    j = torch.arange(2 * n_pairs, device=dev)
    is_on = (j[None, :] % 2 == 0) == on0[:, None]
    mean = torch.where(is_on, span, gap)
    p = 1.0 / mean
    L = torch.floor(torch.log(U) / torch.log1p(-p)).long() + 1                # geometric on {1, 2, ...}
    end = torch.cumsum(L, 1)                                                 # [B, S]
    t = torch.arange(Tn, device=dev)
    seg = torch.searchsorted(end, t[None, :].expand(B, Tn).contiguous(), right=True)   # segment of each frame
    seg = seg.clamp(max=2 * n_pairs - 1)
    m = torch.gather(is_on, 1, seg)
    return m.t().contiguous()


def delay_processes_t(rng, B, chunk, knobs, dev):
    """delay_v13.window_processes as device tensors (K / off / lag [B, T], net [B])."""
    dp = delay_v13.window_processes(rng, B, chunk, *knobs)
    return {k: torch.as_tensor(np.asarray(v), device=dev) for k, v in dp.items()}


def build_batch_t(S, rows, r, start_local, K, drop, hz, spans, chunk):
    """bc_v13.build_batch on device for windows given as row indices of `rows` (DeviceRows) and local starts
    (frames after the segment start). K: one K per window (v13.2, the stored lag walk) or the delay-8 processes
    (dict K / off / lag [B, T], net [B]: delay_processes_t). Returns (x, tg) dicts of device tensors [T, B, ...]."""
    dp = K if isinstance(K, dict) else None
    C, t = S.consts, S.t
    dev = S.device
    Tn, B = chunk, len(r)
    side = rows.side[r]
    gs = rows.g0[r] + start_local                                             # first observation frame (global)
    tt = torch.arange(Tn, device=dev)
    sd = side[None, :].expand(Tn, B)
    if dp is None:
        g = gs[None, :] + tt[:, None]                                         # [T, B]
        Kb = K[None, :].expand(Tn, B)
        ptg = g[..., None] + 1 + torch.arange(A.K_MAX, device=dev)            # pending keys: frames t+1 .. t+K
    else:
        g = gs[None, :] + dp["off"].t()                                       # a -1 K step skips one frame
        Kb = dp["K"].t().contiguous()
        ptg = gs[None, :, None] + pending_targets_t(dp["K"], dp["off"]).transpose(0, 1)
    u = g + Kb                                                                # K = 0 label frames
    L = lambda n, gg: t["lab_" + n][gg, sd]
    tg = {}
    sup = L("sup", u)
    tg["sup"] = sup
    tg["h_sup"] = L("h_sup", u) & sup
    tg["iy"] = L("iy", u).long()
    tg["trig"] = L("trig", u).long()
    i8 = t["p_i8"]
    key = lambda gg: (i8[gg, sd, 2].long(), i8[gg, sd, 3].long(), i8[gg, sd, 4].long() & 0xFF)
    face_t = i8[g, sd, 0].long()
    d_t, b_t = ego_key_t(C, *key(u + 1), face_t)
    tg["dir"], tg["bits"] = d_t, b_t
    tg["hold_y"] = L("hold_y", u).long()
    tg["cmin"] = L("cmin", u).long()
    tg["legal_change"] = L("legal_change", u)
    tg["legal_spell"] = L("legal_spell", u)
    tg["opp8"] = L("opp8", g).long()
    tg["opp15"] = L("opp15", g).long()
    tg["risk"] = bits_t(L("risk", g), 3)
    tg["risk_ok"] = L("risk_ok", g)
    tg["hp60"] = L("hp60", g)
    tg["hp60_ok"] = L("hp60_ok", g)
    tg["K"] = Kb.clone()
    reset = torch.zeros((Tn, B), dtype=torch.bool, device=dev)
    hb = torch.nonzero(hz >= 0)[:, 0]
    reset[hz[hb], hb] = True
    tg["reset"] = reset
    d_u, b_u = ego_key_t(C, *key(u), face_t)
    tg["onset"] = (d_t != d_u) | ((b_t > 0.5) & (b_u < 0.5)).any(-1)
    tg["bullet"] = L("bullet", g).long()
    tg["dchange"] = d_t != d_u
    # inputs
    back = L("back", g).long()
    ready = L("ready", g)
    if dp is not None and bool(dp["net"].any()):
        # netplay-like lag windows: opponent frame t - L inside the segment (warm-up: its first frame)
        tloc = g - rows.g0[r][None, :]
        lag = dp["lag"].t()
        net = dp["net"][None, :].expand(Tn, B)
        back = torch.where(net, torch.minimum(lag, tloc), back)
        ready = torch.where(net, tloc >= lag, ready)
    g_opp = g - back
    pk = torch.zeros((Tn, B, A.K_MAX, 3), dtype=I64, device=dev)
    for q in range(A.K_MAX):
        on = Kb > q
        if not bool(on.any()):
            continue
        kx, ky, bt = key(torch.where(on, ptg[..., q], g))
        pk[..., q, 0] = torch.where(on, kx, 0)
        pk[..., q, 1] = torch.where(on, ky, 0)
        pk[..., q, 2] = torch.where(on, bt, 0)
    prev_ok = (g_opp - 1) >= rows.g0[r][None, :]
    xb = assemble_t(S, g.reshape(-1), sd.reshape(-1), g_opp.reshape(-1), ready.reshape(-1), Kb.reshape(-1),
                    pk.reshape(-1, A.K_MAX, 3), drop[None, :].expand(Tn, B).reshape(-1), prev_ok.reshape(-1))
    x = {k: v.reshape(Tn, B, *v.shape[1:]) for k, v in xb.items()}
    dprev, bprev = ego_key_t(C, *key(g), face_t)
    ex = torch.zeros((Tn, B, M.EXTRA), dtype=torch.float32, device=dev)
    ex.scatter_(2, dprev[..., None], 1.0)
    ex[..., 9:15] = bprev
    ex.scatter_(2, (M.EXTRA_K0 + Kb)[..., None], 1.0)
    ex[..., 15] = x["ext_ok"]
    bf = back.to(torch.float32)
    ex[..., M.EXTRA_LAG] = bf / M.LAG_SCALE
    ex[..., M.EXTRA_LAG_HI] = (bf > 4).to(torch.float32)
    if spans is not None:
        ex[..., :15] = torch.where(spans[..., None], 0.0, ex[..., :15])
        pz = spans & (Kb > 0)
        slot = torch.as_tensor(A.PEND_SLOT_MASK, device=dev)
        x["pend"] = torch.where(pz[..., None] & slot, 0.0, x["pend"])
    x["extra"] = ex
    return x, tg


def pending_targets_t(K, off):
    """delay_v13.pending_targets on device: [B, T, K_MAX] label-frame offsets of the pending keys."""
    B, T = K.shape
    u = off + K
    q = torch.arange(A.K_MAX, device=K.device)[None, None, :]
    j = torch.arange(T, device=K.device)[None, :, None] - K[:, :, None] + q
    uj = torch.gather(u[:, :, None].expand(B, T, A.K_MAX), 1, j.clamp(0, T - 1))
    return torch.where(j >= 0, uj, u[:, :1, None] + j) + 1


def windows_from_cpu(rows, wins, chunk, copycat, device):
    """(r, start_local, K, drop, hz, spans) device tensors of bc_v13.Index windows (the same draws as the CPU
    path, incl. its copycat spans) for DeviceRows `rows`."""
    r = torch.tensor([rows.local_of[w[0]] for w in wins], dtype=I64, device=device)
    ss = rows.ss[r]
    start = torch.tensor([w[1] for w in wins], dtype=I64, device=device) - ss
    K = torch.tensor([w[2] for w in wins], dtype=I64, device=device)
    drop = torch.tensor([bool(w[3]) for w in wins], dtype=torch.bool, device=device)
    hz = torch.tensor([w[4] for w in wins], dtype=I64, device=device)
    spans = None
    if any(len(w) > 5 and w[5] >= 0 for w in wins):
        m = np.stack([BC.copycat_spans(chunk, copycat, w[5]) if (len(w) > 5 and w[5] >= 0) else np.zeros(chunk, bool)
                      for w in wins], 1)
        spans = torch.as_tensor(m, device=device)
    if any(len(w) > 6 and w[6] is not None for w in wins):
        dp = {k: torch.as_tensor(np.stack([np.asarray(w[6][k]) for w in wins]), device=device) for k in ("K", "off", "lag")}
        dp["net"] = torch.as_tensor(np.array([bool(w[6]["net"]) for w in wins]), device=device)
        return r, start, dp, drop, hz, spans
    return r, start, K, drop, hz, spans


# ---- training-loop helper -------------------------------------------------------------------------------------

ROTATE_DEFAULT = 125        # steps between block swaps when the corpus does not fit (84 blocks / ~6 slots: one full
                            # cycle of the corpus every ~10k steps)


def block_order(n_blocks, seed):
    """Seed-fixed shuffled order of the blocks (rotation must not follow replay id / era order)."""
    return np.random.default_rng([int(seed), 0xB10C]).permutation(n_blocks).tolist()


def resident_at(r, n_slots, order):
    """{block: slot} after r rotations: the cyclic window order[r .. r + n) with order position p in slot p % n."""
    B = len(order)
    if n_slots >= B:
        return {order[p]: p for p in range(B)}
    return {order[p % B]: p % n_slots for p in range(r, r + n_slots)}


class GpuData:
    """bc_v13 --pipeline gpu. All blocks resident when they fit; else as many slots as fit next to the training step
    (CUDA: free memory - reserve_gib) and rotation: blocks in a seed-fixed shuffled order, the resident set after r
    rotations = order[r .. r + n_slots) (resident_at), one block swapped every `rotate_every` steps (default 125).
    The state is a pure function of the step: GpuData(..., start_step=S) of a resumed run holds exactly the blocks
    (in the same slots) and gives exactly the batches of an uninterrupted run at step S. The next block is staged
    (read, converted, pinned, its sampling weights computed) in a background thread while training runs; the swap
    itself is the device copy. Validation stays on the CPU StepData (unchanged metrics)."""

    def __init__(self, roots, chunk, batch, seed, device, sampling, val_frac=0.05, player_cap=300, slots=None,
                 rotate_every=0, reserve_gib=24.0, start_step=0, prefetch=True, stage_threads=None, verbose=False):
        import threading
        from .blocks_v13 import BlockSet
        self.stage_threads, self.stage_log, self.verbose = stage_threads, [], verbose
        t_open = time.time()
        self.bs = BlockSet(roots)
        self.setup = dict(open_s=round(time.time() - t_open, 1))
        t_idx = time.time()
        # the Index enumerates rows only (no corpus-wide weight scan); start weights are computed per block when it
        # is staged, with the same knobs
        knobs = dict(sampling)
        ww, bw, cap = knobs.pop("weather_w", None), knobs.pop("bullet_w", None), knobs.pop("cap", BC.OVERSAMPLE_CAP)
        aw = knobs.pop("air_w", None)
        self.idx = BC.Index(self.bs, chunk, val_frac, seed, player_cap, weather_w=None, bullet_w=None, **knobs)
        self.idx.weather_w = tuple(ww) if ww else None
        self.idx.bullet_w = float(bw) if bw and bw != 1 else None
        self.idx.air_w = float(aw) if aw and aw != 1 else None
        self.idx.cap = float(cap)
        self.setup["index_s"] = round(time.time() - t_idx, 1)
        self.chunk, self.batch, self.seed = chunk, batch, seed
        self._rows_of = {}
        for ri in self.idx.train:
            self._rows_of.setdefault(self.idx.rows[ri][0], []).append(ri)
        blocks = self.bs.blocks
        self.plan = plan_dtypes(blocks)
        cap_f = max(b.n_frames for b in blocks)
        cap_o = max(len(b.x.o_action) for b in blocks)
        cap_b = max(len(b.x.box) for b in blocks)
        dev = torch.device(device)
        self.slot_gib = column_bytes_per_frame(max(blocks, key=lambda b: b.n_frames), self.plan) * cap_f / 2 ** 30
        if not slots and dev.type == "cuda":
            free = torch.cuda.mem_get_info(dev)[0] / 2 ** 30
            slots = max(1, int((free - reserve_gib) / self.slot_gib))      # what fits next to the training step
        n = len(blocks) if not slots else min(slots, len(blocks))
        self.rotate_every = (rotate_every or ROTATE_DEFAULT) if n < len(blocks) else 0
        self.order = block_order(len(blocks), seed)
        self.S = DeviceStore(device, n, cap_f, cap_o, cap_b, seed, self.plan)
        t_res = time.time()
        self.setup["pinned_gib"] = round(self.S.reserve_host(blocks) / 2 ** 30, 1)
        self.setup["pinned_s"] = round(time.time() - t_res, 1)
        self.r = start_step // self.rotate_every if self.rotate_every else 0
        self.slot_of_block = resident_at(self.r, n, self.order)
        self.weights = {}
        t0 = time.time()
        for k, slot in sorted(self.slot_of_block.items(), key=lambda kv: kv[1]):
            st = self._stage(k)
            self.S.commit(slot, st)
            self.weights.update(st.start_weights)
        self.load_seconds = round(time.time() - t0, 1)
        self.sampler = DeviceSampler(self.S, self.idx, self.slot_of_block, chunk, seed, self.weights)
        self.prefetch = prefetch and bool(self.rotate_every)
        self._thread, self._staged, self._err = None, None, None
        self._threading = threading
        self.wait_seconds = 0.0
        self.rotation_seconds = 0.0
        if self.prefetch:
            self._start_prefetch()

    def block_weights(self, k):
        """{row: start weights x player weight} of block k's training rows, = Index._start_weights per row, from one
        sequential read of the block's weather / bullet / opponent-action columns (vectorized; the per-row memmap
        slices were seconds of GIL-holding Python per block on a network disk)."""
        idx, b = self.idx, self.bs.blocks[k]
        rows = list(self._rows_of.get(k, ()))
        from .bc_v13 import label_store
        st = label_store(b, self.seed) if idx.bullet_w else None
        if idx.bullet_w and st is None:                    # no store: the per-row reference path
            return {ri: idx._start_weights(ri) * idx.rows[ri][7] for ri in rows}
        wf = BC.weather_weight(np.asarray(b.cache.frame_meta[:, 0]), *idx.weather_w) if idx.weather_w else None
        q = None
        if idx.bullet_w:
            y = np.asarray(st["bullet"], np.int8)
            att = np.asarray(b.cache.p_u16[:, :, 0], np.int64)
            att = (att >= 300) & (att < 700)
            yok = (y >= 0) & (y <= 1)
            q = np.stack((yok[:, 0] & ~att[:, 1], yok[:, 1] & ~att[:, 0]), 1)
        qa = None
        if idx.air_w:                                       # air-combo hit frames (bc_v13.air_combo_q), both sides
            g = np.arange(b.n_frames)
            qa = np.stack((BC.air_combo_q(b, g, 0), BC.air_combo_q(b, g, 1)), 1)
        mid = idx.chunk // 2
        out = {}
        for ri in rows:
            _, _, f0, _, s, ss, se, pw, _ = idx.rows[ri]
            n = se - ss - idx.need + 1
            wt = np.ones(n)
            if wf is not None:
                wt = wt * wf[f0 + ss + mid:f0 + ss + mid + n]
            if q is not None:
                cs = np.r_[0, np.cumsum(q[f0 + ss:f0 + se, s])]
                hit = cs[np.arange(n) + idx.chunk] - cs[np.arange(n)] > 0
                wt = wt * np.where(hit, idx.bullet_w, 1.0)
            if qa is not None:
                cs = np.r_[0, np.cumsum(qa[f0 + ss:f0 + se, s])]
                hit = cs[np.arange(n) + idx.chunk] - cs[np.arange(n)] > 0
                wt = wt * np.where(hit, idx.air_w, 1.0)
            out[ri] = np.minimum(wt, idx.cap) * pw
        return out

    def _stage(self, k):
        t0 = time.time()
        if self.idx.weather_w or self.idx.bullet_w or self.idx.air_w:
            w = self.block_weights(k)
        else:
            w = {ri: np.ones(self.idx.rows[ri][6] - self.idx.rows[ri][5] - self.idx.need + 1) * self.idx.rows[ri][7]
                 for ri in self._rows_of.get(k, ())}
        tw = time.time() - t0
        st = self.S.stage(self.bs.blocks[k], w, threads=self.stage_threads)
        st.timing.update(weights_s=round(tw, 2), total_s=round(time.time() - t0, 2), block=k)
        self.stage_log.append(st.timing)
        return st

    def _incoming(self, r):
        """(block, slot) loaded by rotation r (r >= 1)."""
        p = r - 1 + self.S.n_slots
        return self.order[p % len(self.order)], p % self.S.n_slots

    def _start_prefetch(self):
        k, _ = self._incoming(self.r + 1)

        def run():
            try:
                self._staged = (self.r + 1, self._stage(k))
            except BaseException as e:          # re-raised in the training thread
                self._err = e
        self._staged, self._err = None, None
        self._thread = self._threading.Thread(target=run, name="gpu_pipe_prefetch", daemon=True)
        self._thread.start()

    def rotate(self):
        """Rotation r + 1: the block leaving the window gives its slot to the incoming one."""
        t_rot = time.time()
        r = self.r + 1
        k, slot = self._incoming(r)
        staged = None
        if self.prefetch:
            t0 = time.time()
            self._thread.join()
            self.wait_seconds += time.time() - t0
            if self._err is not None:
                raise self._err
            rr, staged = self._staged
            assert rr == r
        if staged is None:
            staged = self._stage(k)
        old = [b for b, s in self.slot_of_block.items() if s == slot]
        for b in old:
            del self.slot_of_block[b]
            for ri in [ri for ri in self.weights if self.idx.rows[ri][0] == b]:
                del self.weights[ri]
        tc = time.time()
        self.S.commit(slot, staged)
        self.weights.update(staged.start_weights)
        self.slot_of_block[k] = slot
        self.r = r
        if self.verbose:
            print(json.dumps(dict(rotation=r, block=k, slot=slot, stage=staged.timing, commit_s=round(time.time() - tc, 2),
                                  wait_total_s=round(self.wait_seconds, 1))), flush=True)
        assert self.slot_of_block == resident_at(r, self.S.n_slots, self.order)
        t_rows = time.time()
        self.sampler = DeviceSampler(self.S, self.idx, self.slot_of_block, self.chunk, self.seed, self.weights)
        rows_s = time.time() - t_rows
        if self.prefetch:
            self._start_prefetch()
        dt = time.time() - t_rot
        self.rotation_seconds += dt                       # everything the training thread spent on this rotation
        if self.verbose:
            print(json.dumps(dict(rotation_main_s=round(dt, 2), rows_s=round(rows_s, 2),
                                  host_allocs=self.S.host_allocs)), flush=True)

    def cuts_for(self, step):
        """Host ints of the GRU reset steps of `step`'s batch (forward_chunk(cuts=...): no device sync), or None."""
        c = self.sampler.cut(step)
        return None if c is None else [c]

    def batch_at(self, step):
        while self.rotate_every and step // self.rotate_every > self.r:
            self.rotate()
        r, st, K, drop, hz, spans = self.sampler.windows(step, self.batch)
        return build_batch_t(self.S, self.sampler.rows, r, st, K, drop, hz, spans, self.chunk)


class StreamPrefetch:
    """Iterate (x, tg, cuts) for steps [start, end): batch s + 1 is built on a side CUDA stream right after the
    caller has launched step s, so the pipeline's kernels (and its stream-local syncs: nonzero / counts wait for the
    side stream only) overlap the training step running on the current stream. The current stream waits for the
    side stream before a batch is used and every batch tensor is recorded on it (no allocator reuse races). Same
    batches as GpuData.batch_at(s); on CPU it is just that."""

    def __init__(self, gdata, start, end):
        self.gd, self.start, self.end = gdata, start, end
        self.cuda = gdata.S.device.type == "cuda"
        self.side = torch.cuda.Stream(device=gdata.S.device) if self.cuda else None

    def _build(self, s):
        if self.cuda:
            with torch.cuda.stream(self.side):
                x, tg = self.gd.batch_at(s)
        else:
            x, tg = self.gd.batch_at(s)
        return x, tg, self.gd.cuts_for(s)

    def __iter__(self):
        if self.start >= self.end:
            return
        nxt = self._build(self.start)
        for s in range(self.start, self.end):
            cur = nxt
            if self.cuda:
                main = torch.cuda.current_stream(self.gd.S.device)
                main.wait_stream(self.side)
                for d in cur[:2]:
                    for v in d.values():
                        v.record_stream(main)
            yield cur
            if s + 1 < self.end:
                nxt = self._build(s + 1)


# ---- pipeline in its own process --------------------------------------------------------------------------------

def _ring_alloc(chunk, batch, device, depth):
    """`depth` batch slots ((x, tg) dicts of X_LAYOUT / T_LAYOUT shapes) on `device`; shared with the producer process
    (CUDA IPC, or shared memory on CPU)."""
    to_t = lambda dt: torch.from_numpy(np.zeros(1, np.dtype(dt))).dtype
    ring = []
    for _ in range(depth):
        slot = []
        for lay in (BC.X_LAYOUT, BC.T_LAYOUT):
            d = {}
            for name, dt, tail in lay:
                t = torch.zeros((chunk, batch) + tuple(tail), dtype=to_t(dt), device=device)
                if t.device.type == "cpu":
                    t.share_memory_()
                d[name] = t
            slot.append(d)
        ring.append(tuple(slot))
    return ring


def _producer_main(cfg, ring, ready_q, free_q):
    """Producer process: GpuData + build_batch_t for steps [start, end), each batch copied into a free ring slot."""
    import traceback
    try:
        torch.set_num_threads(cfg.pop("threads", 4))
        start, end = cfg.pop("start"), cfg.pop("end")
        gd = GpuData(**cfg, start_step=start, verbose=True)
        ready_q.put(("init", dict(resident_blocks=len(gd.slot_of_block), blocks=len(gd.bs.blocks),
                                  rotate_every=gd.rotate_every, rotation=gd.r, load_seconds=gd.load_seconds,
                                  slot_gib=round(gd.slot_gib, 1), setup=gd.setup, stage=gd.stage_log)))
        cuda = gd.S.device.type == "cuda"
        for s in range(start, end):
            x, tg = gd.batch_at(s)                         # built before waiting for a slot: runs ahead
            slot = free_q.get()
            if slot is None:
                break
            dx, dt = ring[slot]
            for k, v in x.items():
                dx[k].copy_(v, non_blocking=True)
            for k, v in tg.items():
                dt[k].copy_(v, non_blocking=True)
            if cuda:
                torch.cuda.current_stream().synchronize()
            ready_q.put(("batch", s, slot, gd.r, round(gd.wait_seconds, 2)))
        ready_q.put(("done",))
    except BaseException:
        ready_q.put(("error", traceback.format_exc()))


class ProcPipe:
    """bc_v13 --pipe-proc: the device pipeline (GpuData: sampling, assembly, block staging / rotation) runs in a
    separate process with its own CPU core and CUDA context and fills a ring of `depth` batch slots in the trainer's
    device memory (CUDA IPC); the trainer only launches the training step. Same batches as GpuData.batch_at(s) (same
    code, same seeds). A slot goes back to the producer once a CUDA event recorded after the step that used it has
    completed. Iterates (x, tg, cuts) for steps [start, end); r / wait_seconds mirror GpuData's, pipe_wait_seconds is
    the time the trainer waited for a batch."""

    def __init__(self, roots, chunk, batch, seed, device, sampling, start, end, slots=None, rotate_every=0,
                 stage_threads=None, depth=4, threads=4, val_frac=0.05, player_cap=300):
        ctx = torch.multiprocessing.get_context("spawn")
        self.device = torch.device(device)
        self.ring = _ring_alloc(chunk, batch, self.device, depth)
        self.ready, self.free = ctx.Queue(), ctx.Queue()
        for i in range(depth):
            self.free.put(i)
        self.start, self.end = start, end
        self.chunk, self.seed = chunk, seed
        self.reset_cut = sampling.get("reset_cut", BC.RESET_CUT)
        cfg = dict(roots=list(roots), chunk=chunk, batch=batch, seed=seed, device=str(device), sampling=dict(sampling),
                   val_frac=val_frac, player_cap=player_cap, slots=slots, rotate_every=rotate_every,
                   stage_threads=stage_threads, start=start, end=end, threads=threads)
        self.proc = ctx.Process(target=_producer_main, args=(cfg, self.ring, self.ready, self.free), daemon=True,
                                name="gpu_pipe_producer")
        self.proc.start()
        msg = self._get()
        assert msg[0] == "init", msg
        self.info = msg[1]
        self.r, self.wait_seconds, self.pipe_wait_seconds = self.info["rotation"], 0.0, 0.0
        self.rotate_every = self.info["rotate_every"]

    def _get(self):
        msg = self.ready.get()
        if msg[0] == "error":
            raise RuntimeError("gpu pipeline producer failed:\n" + msg[1])
        return msg

    def cuts_for(self, step):
        c = BC.step_reset_cut(self.reset_cut, self.chunk, self.seed, step)
        return None if c is None else [c]

    def __iter__(self):
        pending = []
        cuda = self.device.type == "cuda"
        try:
            for s in range(self.start, self.end):
                t0 = time.time()
                msg = self._get()
                self.pipe_wait_seconds += time.time() - t0
                _, step, slot, self.r, self.wait_seconds = msg
                assert step == s, (step, s)
                x, tg = self.ring[slot]
                yield x, tg, self.cuts_for(s)
                if cuda:
                    ev = torch.cuda.Event()
                    ev.record()
                    pending.append((ev, slot))
                    # hand slots back once their step is done on the GPU (at most one step in flight held back)
                    while pending and (len(pending) > 1 or pending[0][0].query()):
                        e, sl = pending.pop(0)
                        e.synchronize()
                        self.free.put(sl)
                else:
                    self.free.put(slot)
        finally:
            self.close()

    def close(self):
        if self.proc.is_alive():
            try:
                self.free.put(None)
            except Exception:
                pass
            self.proc.join(timeout=30)
            if self.proc.is_alive():
                self.proc.terminate()
