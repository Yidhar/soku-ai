"""Step 1: frozen-backbone feature extraction for the opponent-action predictor.

For every chosen match and each observer side s (the opponent is 1-s) the frozen universal BC
backbone is stepped over the whole match exactly like the live code does (fair delayed view ->
FrameTracker -> features -> encode_actor -> actor_step) and the policy-head input `feat` is stored
for every 2nd fought frame, together with the opponent's action class 15 true frames later.

    PYTHONPATH=python python scripts/opp_model/extract.py --workers 10
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

_NET = None


def _backbone():
    global _NET
    if _NET is None:
        import torch
        from soku_ai.model import checkpoint_infer_elo
        from soku_ai.policy import load_policy
        torch.set_num_threads(1)
        net, _, ck = load_policy(str(C.BACKBONE))
        net.requires_grad_(False)
        fv = int(net.feature_version)
        _NET = (net, fv, torch.tensor([checkpoint_infer_elo(ck)], dtype=torch.float32),
                torch.tensor([0], dtype=torch.long))
    return _NET


def load_frames(stem):
    from soku_ai import protocol as w
    with np.load(C.SHARDS / f"{stem}.npz", allow_pickle=False) as z:
        data = z["wire"].tobytes()
        off = z["offsets"]
        return [w.decode(w.HEADER.unpack_from(data, int(a))[4], data[int(a) + 16:int(b)])
                for a, b in zip(off, off[1:])]


def extract_side(frames, side):
    """Run the frozen backbone from `side`'s point of view; return the stored arrays."""
    import torch
    from soku_ai.env import Delay, is_active_match_state, is_true_round_start
    from soku_ai.model import FrameTracker, features

    net, fv, elo_t, style = _backbone()
    n = len(frames)
    opp = 1 - side
    opp_act = np.fromiter((f.players[opp].action for f in frames), dtype=np.int32, count=n)
    ms = np.fromiter((f.match_state for f in frames), dtype=np.int32, count=n)
    rnd = np.fromiter((f.p1_wins + f.p2_wins for f in frames), dtype=np.int32, count=n)

    def new_delay():
        return Delay(C.OBS_DELAY, side, C.OBS_DELAY, expose_opp_cards=True)

    delay, tracker, h, prev = new_delay(), FrameTracker(), None, None
    since_fight_start = 0
    feats, idx, obs_act = [], [], []
    with torch.inference_mode():
        for i, f in enumerate(frames):
            if prev is not None and (
                is_true_round_start(prev, f)
                or f.seq != prev.seq + 1
                or int(f.match_state) < int(prev.match_state)
            ):
                # True round start (also: seq gap / match_state regression, as the live agent does):
                # fresh Delay, fresh GRU state, fresh timing tracker that keeps the match-level state.
                delay = new_delay()
                fresh = FrameTracker()
                fresh.inherit_match(tracker)
                tracker, h = fresh, None
            view = delay.push(f)
            tracker.update(view, side)
            alive = is_active_match_state(f) and all(p.hp > 0 for p in f.players)
            if alive:
                enc = net.encode_actor(features(view, side, "cpu", fv, tracker=tracker))
                h, feat = net.actor_step(enc, elo_t, style, h, 1.0)
                if f.match_state == 2:
                    j = i + C.HORIZON
                    if (since_fight_start % C.STRIDE == 0 and j < n
                            and ms[j] == 2 and rnd[j] == rnd[i]):
                        feats.append(feat[0].numpy().astype(np.float16))
                        idx.append(i)
                        o = view.players[opp]
                        obs_act.append(int(o.action) if o.face != 0 else -1)
                    since_fight_start += 1
                else:
                    since_fight_start = 0
            else:
                # rollout.py resets the recurrent state on every dead tick (fade-in, post-KO)
                fresh = FrameTracker()
                fresh.inherit_match(tracker)
                tracker, h = fresh, None
                since_fight_start = 0
            prev = f

    idx = np.asarray(idx, dtype=np.int32)
    obs_act = np.asarray(obs_act, dtype=np.int16)
    cur_act = opp_act[idx].astype(np.int16)
    lab_act = opp_act[idx + C.HORIZON].astype(np.int16) if len(idx) else np.zeros(0, np.int16)
    return dict(
        feat=np.stack(feats) if feats else np.zeros((0, 2 * net.d), np.float16),
        frame=idx,
        round=rnd[idx].astype(np.int8),
        cur_act=cur_act,                               # opponent's true action id at the sample frame
        obs_act=obs_act,                               # opponent action id the delayed view shows (-1 unknown)
        label_act=lab_act,                             # opponent's true action id HORIZON frames later
        cur=C.classes_of(cur_act),
        obs=np.where(obs_act >= 0, C.classes_of(np.maximum(obs_act, 0)), -1).astype(np.int8),
        label=C.classes_of(lab_act),
        opp_char=np.int16(frames[0].players[opp].character),
        me_char=np.int16(frames[0].players[side].character),
        side=np.int8(side),
        n_frames=np.int32(n),
    )


def work(stem):
    C.lower_priority()
    t0 = time.time()
    todo = [s for s in (0, 1) if not C.feat_path(stem, s).exists()]
    if not todo:
        return stem, 0, 0.0
    frames = load_frames(stem)
    total = 0
    for s in todo:
        out = extract_side(frames, s)
        total += len(out["label"])
        tmp = C.FEATS / f".{stem}_s{s}.{os.getpid()}.tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, C.feat_path(stem, s))
    return stem, total, time.time() - t0


def choose_matches(n_train, seed):
    from soku_ai import train_bc, wire_cache
    rc = wire_cache.load_raw_cache(str(C.RAW_CACHE))
    tr, va = train_bc.split(C.SHARDS, -1, 42, val_fraction=0.10, global_val_split=True, cache_dir=rc)

    def info(rows):
        out = {}
        for path, m, _sides in rows:
            out[str(m["stem"])] = dict(
                p1_char=int(m["p1_char"]), p2_char=int(m["p2_char"]),
                p1_elo=float(m["p1_elo"]), p2_elo=float(m["p2_elo"]), num_frames=int(m["num_frames"]),
            )
        return out

    tr_i, va_i = info(tr), info(va)
    assert not set(tr_i) & set(va_i)
    rng = random.Random(seed)
    train_sel = sorted(rng.sample(sorted(tr_i), min(n_train, len(tr_i))))
    return dict(
        seed=seed, n_bc_train=len(tr_i), n_bc_val=len(va_i),
        val=sorted(va_i), train=train_sel,
        info={k: v for k, v in {**tr_i, **va_i}.items() if k in set(train_sel) | set(va_i)},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N matches")
    a = ap.parse_args()
    if not 1 <= a.workers <= 12:
        raise SystemExit("workers must be in 1..12")
    C.FEATS.mkdir(parents=True, exist_ok=True)
    mpath = C.OUT / "matches.json"
    if mpath.exists():
        matches = json.loads(mpath.read_text())
        if matches["seed"] != a.seed or len(matches["train"]) != a.n_train:
            raise SystemExit("matches.json exists with a different selection; refusing to overwrite")
    else:
        matches = choose_matches(a.n_train, a.seed)
        mpath.write_text(json.dumps(matches))
    stems = matches["val"] + matches["train"]
    # longest first: better packing in the pool
    stems.sort(key=lambda s: -matches["info"][s]["num_frames"])
    if a.limit:
        stems = stems[-a.limit:]
    print(f"{len(matches['val'])} validation + {len(matches['train'])} training matches; "
          f"{len(stems)} to process with {a.workers} workers", flush=True)
    t0 = time.time()
    done = samples = 0
    if a.workers == 1:
        it = map(work, stems)
        pool = None
    else:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(a.workers, maxtasksperchild=40)
        it = pool.imap_unordered(work, stems, chunksize=1)
    for stem, n, dt in it:
        done += 1
        samples += n
        if done % 20 == 0 or done == len(stems):
            print(f"[{time.time() - t0:7.0f}s] {done}/{len(stems)} matches, {samples} new samples "
                  f"(last {stem}: {n} in {dt:.0f}s)", flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    print("done", flush=True)


if __name__ == "__main__":
    main()
