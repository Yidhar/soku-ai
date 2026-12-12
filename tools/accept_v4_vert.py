"""v4 (vertical-aim columns) vs v3 acceptance checks (user request 2026-12-12):

 1. norms   per-column L2 norm of the rel stem's first layer on the VERT_COLS vs the old dy column / the median of the
            old rel columns (v3 = 0 on the new ones after widening); flag if most new columns stay < 0.3.
 2. slice   the whole held-out split (--val-frac / --seed of the training run), frames with the opponent in hit stun
            (action 50..96), either fighter airborne (y > 0), |dx| < 260 and a change / attack-start frame:
            direction NLL, button F1 per bit + macro, j.8A / j.2A recall (airborne, up / down direction + A).
 3. sweep   fixed airborne-combo states of the slice, previous-key input erased, the opponent's height (y and its hurt
            boxes, every frame of the window) moved so that dy at the state goes -120..+120 in 20 px steps, ALL inputs
            re-assembled by assemble_v13 (copy-on-write block arrays): mean P(up 7/8/9), P(down 1/2/3), P(A),
            P(j.8A-like) = sum_up P(d) P(A | d), direction entropy - per checkpoint.

  python tools/accept_v4_vert.py --blocks /data/pro/blocks --v3 v3.pt --v4 v4.pt --val-frac 0.05 --seed 13 \
      --device cuda > accept_v4.json
Windows are the same for both checkpoints (built once); K = 0, the stored lag walk of the labels.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from soku_ai import assemble_v13 as A  # noqa: E402
from soku_ai import bc_v13 as BC  # noqa: E402
from soku_ai import model_v13 as M  # noqa: E402
from soku_ai.blocks_v13 import BlockSet, find_blocks  # noqa: E402

UP, DOWN = (6, 7, 8), (1, 2, 3)            # env.DIR: y = -1 is up (numpad 7 / 8 / 9), y = +1 down (1 / 2 / 3)
BIT_A = 0
BITS = ("A", "B", "C", "D", "change", "spell")


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return M.policy_from_checkpoint(ck).to(dev).eval(), ck


# ---- 1 ------------------------------------------------------------------------------------------------------------

def norms(nets):
    i_dy = A.REL_COLS.index("dy")
    out = {}
    for name, (net, ck) in nets.items():
        w = net.s_rel[0].lin.weight.detach().float().cpu()
        n = w.norm(dim=0)
        new = {c: round(float(n[A.REL_DIM_OLD + j]), 4) for j, c in enumerate(A.VERT_COLS)}
        out[name] = dict(new=new, old_dy=round(float(n[i_dy]), 4), old_median=round(float(n[:A.REL_DIM_OLD].median()), 4),
                         new_below_0_3=sum(v < 0.3 for v in new.values()))
        out[name]["flag_mostly_inactive"] = out[name]["new_below_0_3"] > len(A.VERT_COLS) // 2
    return out


# ---- slice frames --------------------------------------------------------------------------------------------------

def frame_state(block, g, side):
    """Per global frame g of `side`: (in_slice_state bool, me_y, op_y, attack_start bool)."""
    c = block.cache
    opp = 1 - side
    oa = np.asarray(c.p_u16[g, opp, 0], np.int64)
    my, oy = np.asarray(c.p_f32[g, side, 1], np.float64), np.asarray(c.p_f32[g, opp, 1], np.float64)
    dx = np.abs(np.asarray(c.p_f32[g, side, 0], np.float64) - np.asarray(c.p_f32[g, opp, 0], np.float64))
    st = (oa >= 50) & (oa <= 96) & ((my > 0) | (oy > 0)) & (dx < 260)
    a0 = np.asarray(c.p_u16[g, side, 0], np.int64)
    a1 = np.asarray(c.p_u16[np.minimum(g + 1, block.n_frames - 1), side, 0], np.int64)
    atk = (a1 >= 300) & (a1 < 700) & ~((a0 >= 300) & (a0 < 700))
    return st, my, oy, atk


def slice_windows(bs, idx, lc, Tn, max_windows):
    """Non-overlapping windows over every validation segment that contain at least one slice-state frame."""
    wins, meta = [], []
    for ri in idx.val:
        k, stem, f0, f1, s, ss, se, w, v = idx.rows[ri]
        lab = lc.get(ri)
        block = bs.blocks[k]
        g = np.asarray(lab.g_me)
        st, _, _, _ = frame_state(block, g, s)
        for t0 in range(0, len(g) - Tn - 1, Tn):
            if st[t0:t0 + Tn].any():
                wins.append((ri, ss + t0, 0, False, -1, -1))
                meta.append((k, s, g[t0:t0 + Tn]))
    if max_windows and len(wins) > max_windows:
        pick = np.sort(np.random.default_rng(0).choice(len(wins), max_windows, replace=False))
        wins, meta = [wins[i] for i in pick], [meta[i] for i in pick]
    return wins, meta


def heads(net, x, tg, dev):
    xt, tt = BC.to_torch(x, dev), BC.to_torch(tg, dev)
    Tn, B = tt["sup"].shape
    h0 = torch.zeros(B, net.cfg["d"], device=dev)
    feat, *_ = net.forward_chunk(xt, h0, resets=tt["reset"])
    f = feat.reshape(Tn * B, -1)
    iy = tt["iy"].reshape(-1).clamp(0, M.N_INTENT - 1)
    dr = tt["dir"].reshape(-1).clamp(0, M.N_DIR - 1)
    dl = net.dir_logits(f).float()
    bl = net.btn_logits(f, iy, dr).float()                  # teacher-forced on the human's intent / direction
    return dl, bl, f


# ---- 2 ------------------------------------------------------------------------------------------------------------

def slice_eval(bs, idx, lc, nets, Tn, batch, dev, max_windows):
    t0 = time.time()
    wins, meta = slice_windows(bs, idx, lc, Tn, max_windows)
    acc = {n: dict(nll=0.0, n=0, tp=np.zeros(6), fp=np.zeros(6), fn=np.zeros(6), j8=[0, 0], j2=[0, 0]) for n in nets}
    n_slice = 0
    for b0 in range(0, len(wins), batch):
        w, m = wins[b0:b0 + batch], meta[b0:b0 + batch]
        x, tg = BC.build_batch(bs, idx, lc, w, Tn)
        mask = np.zeros((Tn, len(w)), bool)
        airme = np.zeros((Tn, len(w)), bool)
        for j, (k, s, g) in enumerate(m):
            st, my, _, atk = frame_state(bs.blocks[k], g, s)
            mask[:, j] = st & (np.asarray(tg["onset"][:, j], bool) | atk)
            airme[:, j] = my > 0
        sup = np.asarray(tg["sup"], bool) & (np.asarray(tg["iy"]) == 0) & mask        # direct decisions in the slice
        n_slice += int(sup.sum())
        if not sup.any():
            continue
        sel = torch.from_numpy(sup.reshape(-1)).to(dev)
        yd = torch.from_numpy(np.asarray(tg["dir"]).reshape(-1)).to(dev)[sel]
        yb = torch.from_numpy(np.asarray(tg["bits"]).reshape(-1, 6)).to(dev)[sel] > 0.5
        air = torch.from_numpy(airme.reshape(-1)).to(dev)[sel]
        lab8 = air & torch.isin(yd, torch.tensor(UP, device=dev)) & yb[:, BIT_A]
        lab2 = air & torch.isin(yd, torch.tensor(DOWN, device=dev)) & yb[:, BIT_A]
        with torch.no_grad():
            for name, (net, _) in nets.items():
                dl, bl, _ = heads(net, x, tg, dev)
                dl, bl = dl[sel], bl[sel]
                a = acc[name]
                a["nll"] += float(F.cross_entropy(dl, yd.clamp(0, 8), reduction="sum"))
                a["n"] += int(sel.sum())
                pb = torch.sigmoid(bl) > 0.5
                a["tp"] += (pb & yb).sum(0).cpu().numpy()
                a["fp"] += (pb & ~yb).sum(0).cpu().numpy()
                a["fn"] += (~pb & yb).sum(0).cpu().numpy()
                pd = dl.argmax(-1)
                pa = torch.sigmoid(bl[:, BIT_A]) > 0.5
                up_ok = torch.isin(pd, torch.tensor(UP, device=dev)) & pa
                dn_ok = torch.isin(pd, torch.tensor(DOWN, device=dev)) & pa
                a["j8"][0] += int((up_ok & lab8).sum()); a["j8"][1] += int(lab8.sum())
                a["j2"][0] += int((dn_ok & lab2).sum()); a["j2"][1] += int(lab2.sum())
    out = dict(windows=len(wins), slice_frames=n_slice, seconds=round(time.time() - t0, 1))
    for name, a in acc.items():
        f1 = [2 * a["tp"][i] / max(1, 2 * a["tp"][i] + a["fp"][i] + a["fn"][i]) for i in range(6)]
        sup_b = [a["tp"][i] + a["fn"][i] for i in range(6)]
        out[name] = dict(dir_nll=round(a["nll"] / max(1, a["n"]), 4),
                         btn_f1={b: round(f, 4) for b, f in zip(BITS, f1)},
                         btn_f1_macro=round(float(np.mean([f for f, s in zip(f1, sup_b) if s > 0])), 4),
                         bit_support={b: int(s) for b, s in zip(BITS, sup_b)},
                         j8A_recall=round(a["j8"][0] / max(1, a["j8"][1]), 4), j8A_n=a["j8"][1],
                         j2A_recall=round(a["j2"][0] / max(1, a["j2"][1]), 4), j2A_n=a["j2"][1])
    return out, (wins, meta)


# ---- 3 ------------------------------------------------------------------------------------------------------------

def cow_block(block):
    """Copy-on-write views of the arrays the sweep moves (opponent y and hurt boxes); writes never reach disk."""
    block.cache.p_f32 = np.load(block.cache.root / "p_f32.npy", mmap_mode="c")
    hurt = next(n for n in block.info["dtypes"] if n[4:] == "p_hurt")
    block.x.p_hurt = np.load(block.root / f"{hurt}.npy", mmap_mode="c")


def sweep(bs, idx, lc, nets, Tn, dev, states, dys):
    """states: [(ri, t_local)] airborne-combo frames (the window ends there)."""
    for k in {idx.rows[ri][0] for ri, _ in states}:
        cow_block(bs.blocks[k])
    res = {name: {dy: [] for dy in dys} for name in nets}
    for ri, tl in states:
        k, stem, f0, f1, s, ss, se, w, v = idx.rows[ri]
        block, opp = bs.blocks[k], 1 - s
        lab = lc.get(ri)
        g_end = int(lab.g_me[tl])
        lo = int(lab.g_me[max(0, tl - Tn - 12)])
        span = np.arange(lo, g_end + 1)
        y0 = np.array(block.cache.p_f32[span, opp, 1])
        hb0 = np.array(block.x.p_hurt[span, opp])
        dy0 = float(block.cache.p_f32[g_end, opp, 1] - block.cache.p_f32[g_end, s, 1])
        win = [(ri, ss + tl - (Tn - 1), 0, False, -1, -1)]
        for dy in dys:
            d = float(round(dy - dy0))                      # whole pixels (the boxes are int16)
            block.cache.p_f32[span, opp, 1] = y0 + d
            hb = hb0.astype(np.int64)
            hb[:, :, 1] -= int(round(d))
            hb[:, :, 3] -= int(round(d))                    # screen-space box y = -world y
            block.x.p_hurt[span, opp] = np.clip(hb, -32768, 32767).astype(hb0.dtype)
            x, tg = BC.build_batch(bs, idx, lc, win, Tn)
            x["extra"][-1, :, :15] = 0.0                    # erase the previous-key input of the probed frame
            with torch.no_grad():
                for name, (net, _) in nets.items():
                    dl, _, f = heads(net, x, tg, dev)
                    pdir = torch.softmax(dl[-1], -1)
                    ent = float(-(pdir * pdir.clamp_min(1e-12).log()).sum())
                    z = torch.zeros(9, dtype=torch.long, device=dev)
                    pa = torch.sigmoid(net.btn_logits(f[-1:].expand(9, -1), z, torch.arange(9, device=dev)).float()[:, BIT_A])
                    up, dn = list(UP), list(DOWN)
                    res[name][dy].append([float(pdir[up].sum()), float(pdir[dn].sum()), float((pdir * pa).sum()),
                                          float((pdir[up] * pa[up]).sum()), ent])
        block.cache.p_f32[span, opp, 1] = y0
        block.x.p_hurt[span, opp] = hb0
    cols = ("p_up", "p_down", "p_A", "p_j8A_like", "dir_entropy")
    return {name: {str(dy): dict(zip(cols, np.round(np.mean(v, 0), 4).tolist())) for dy, v in r.items()}
            for name, r in res.items()}


def pick_states(bs, idx, lc, wins_meta, n, Tn):
    """Airborne-combo states of the slice windows (me airborne, opponent in hit stun, close), spread out."""
    wins, meta = wins_meta
    out = []
    for (ri, start, *_), (k, s, g) in zip(wins, meta):
        st, my, oy, _ = frame_state(bs.blocks[k], g, s)
        ok = np.nonzero(st & (my > 0))[0]
        if len(ok):
            tl = (start - idx.rows[ri][5]) + int(ok[-1])
            if tl >= Tn - 1:
                out.append((ri, tl))
    if len(out) > n:
        out = [out[i] for i in np.sort(np.random.default_rng(1).choice(len(out), n, replace=False))]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blocks", required=True)
    p.add_argument("--v3", default=None)
    p.add_argument("--v4", default=None)
    p.add_argument("--model", action="append", default=[], metavar="NAME=PATH",
                   help="checkpoints to compare (repeatable; --v3 / --v4 add v3= / v4=)")
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--max-windows", type=int, default=0, help="cap of slice windows (0 = all)")
    p.add_argument("--sweep-states", type=int, default=256)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--skip", default="", help="comma list of checks to skip (norms, slice, sweep)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    pairs = ([("v3", a.v3)] if a.v3 else []) + ([("v4", a.v4)] if a.v4 else []) + [m.split("=", 1) for m in a.model]
    nets = {name: load(path, dev) for name, path in pairs}
    skip = set(a.skip.split(",")) - {""}
    res = {}
    if "norms" not in skip:
        res["norms"] = norms(nets)
        print(json.dumps(dict(norms=res["norms"])), file=sys.stderr, flush=True)
    if not ({"slice", "sweep"} <= skip):
        bs = BlockSet(find_blocks(a.blocks))
        idx = BC.Index(bs, a.chunk, val_frac=a.val_frac, seed=a.seed, min_len=a.chunk + 8 + 4, **BC.NATURAL)
        lc = BC.LabelCache(bs, idx, a.seed)
        sl, wm = slice_eval(bs, idx, lc, nets, a.chunk, a.batch, dev, a.max_windows)
        if "slice" not in skip:
            res["slice"] = sl
            print(json.dumps(dict(slice=sl)), file=sys.stderr, flush=True)
        if "sweep" not in skip:
            states = pick_states(bs, idx, lc, wm, a.sweep_states, a.chunk)
            res["sweep"] = dict(states=len(states), by_dy=sweep(bs, idx, lc, nets, a.chunk, dev, states,
                                                                list(range(-120, 121, 20))))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
