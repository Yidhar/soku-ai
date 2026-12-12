"""Diagnose a v13 BC checkpoint on held-out matches (CPU, few threads).

  python tools/diag_v13.py --ckpt data/v13/bc_smoke/final_calibrated.pt --blocks D:/tmp/v13/valblk [--v12 data/v12/v12_bc_all.pt]
      [--baseline <previous checkpoint>] [--held-out: --blocks are training blocks, keep the run's validation matches]
  (--v12 needs the local replay shards D:/tmp/v13/valsh and data/ext_corpus_v2: run it on the workstation)

1. Probes with track F's protocol (scripts/audit_bc.py): 36-frame clips ending on a THREAT-BLOCK frame (the human
   guards: direct decision with direction back / down-back, while an enemy live hitbox is within 260 px or the
   opponent is attacking), measured on the last frame against the clip's own weather:
     typhoon     every frame re-observed under an active typhoon: guard probability p_back and its relative change
     bullet_rm   threat-block frames whose threat is a point-blank enemy bullet with the opponent not attacking:
                 enemy objects within 260 px removed (frame objects, ext objects, both pools, radar): delta p_back and
                 argmax direction flips
     weather specificity: total variation between the direction distributions of typhoon / sunshower / cloudy /
                 heavy fog / diamond dust (are they different from each other or one generic 'weather' shift?)
2. Usage: input x gradient attribution of log p_back by input group (threat pool, background pool, radar, the
   rest of rel, opponent, self, weather, cards, pending, GRU extra), threat-pool occupancy, weather FiLM magnitudes.
3. Onset / guard-crush metrics on the same held-out segments for v13 and a v12 checkpoint (v12 at its training
   condition: undelayed frames; v13 at its own: drifting delay 2..4), direct decisions only.
4. v13.1 acceptance (--baseline = the previous smoke, compared side by side; every probe also with the copycat cues
   blanked: GRU extra[:15] zeroed and the keyhold columns zeroed, which v13.1 does not read anyway):
     bullet_onset  frames where the human switches to guard or graze (direction back / down-back, D newly pressed,
                   or a dash intent) while the previous executed key was neither back nor D, a live enemy object is
                   within 260 px and the opponent's body is not attacking: delete enemy objects ->
                   dP(guard or graze) <= -0.12 and dir_flip >= 20%
     anticipatory  bullet-only threat-block clips whose player is not already in a guard / blockstun state:
                   dP(back) <= -0.08 (normal) and <= -0.10 (cues blanked)
     typhoon       relative dP(back) <= -12% (threat-block clips, own weather baseline)
     attribution   obj_e + rel_radar share must rise clearly vs the baseline
     hold          the model's expected hold length and P(direction / button change) vs the human (uncorrected)
   v13.2 additions: the bullet probes also on the TRUE-THREAT subset (an enemy object reaches my hurt box within
   12 frames) with a delete-all-enemy-objects control; reliance on the most recent known decision / pending slots
   at K0 and K2; change-card F1; threat-skip gate on contact vs other frames; the validation direction loss at
   6k steps from metrics.jsonl; --baseline takes several checkpoints (named by their directory).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from soku_ai import assemble_v13 as A  # noqa: E402
from soku_ai import bc_v13 as BC  # noqa: E402
from soku_ai import model_v13 as M  # noqa: E402
from soku_ai.blocks_v13 import BlockSet, find_blocks  # noqa: E402

BACK = (1, 4)
BTN_D = 3
DASH_INTENTS = (6, 7)
CLIP = 36
RADAR = [i for i, n in enumerate(A.REL_COLS) if any(n.startswith(s + "_") for s in ("near", "above", "front", "behind"))]


def load_v13(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return M.policy_from_checkpoint(ck).eval()


def blank(x):
    """Copycat cues blanked: the previous executed key in the GRU extra and the keyhold columns of the self block."""
    x = dict(x)
    x["extra"] = x["extra"].copy()
    x["extra"][..., :15] = 0.0
    x["self"] = x["self"].copy()
    x["self"][..., list(M.KEYHOLD_IDX)] = 0.0
    return x


def p_guard_graze(net, fl, il):
    """P(guard or graze) of features fl [N, 2d]: direct with direction back / down-back, or direct with D pressed
    (buttons conditioned on each direction), or a dash intent."""
    with torch.no_grad():
        pi = F.softmax(il.float(), -1)
        pd = F.softmax(net.dir_logits(fl).float(), -1)
        N = fl.shape[0]
        zero = torch.zeros(N, dtype=torch.long)
        tot = torch.zeros(N)
        for d in range(9):
            if d in BACK:
                tot += pd[:, d]
            else:
                pD = torch.sigmoid(net.btn_logits(fl, zero, torch.full((N,), d, dtype=torch.long)).float()[:, BTN_D])
                tot += pd[:, d] * pD
        return (pi[:, 0] * tot + pi[:, list(DASH_INTENTS)].sum(-1)).numpy()


def run_last(net, x, tg, grad_groups=None, with_gg=False):
    """Direction distribution (and intent) on the last frame of each clip; optional input x grad of log p_back.
    with_gg: also P(guard or graze) (4th value)."""
    xt = BC.to_torch(x, "cpu")
    tt = BC.to_torch(tg, "cpu")
    Tn, B = tt["sup"].shape
    req = {}
    if grad_groups:
        for k in grad_groups:
            xt[k] = xt[k].float().requires_grad_(True)
            req[k] = xt[k]
    with torch.set_grad_enabled(bool(grad_groups)):
        f, _, _, _ = net.forward_chunk(xt, torch.zeros(B, net.cfg["d"]))
        fl = f[-1]
        dl = F.log_softmax(net.dir_logits(fl).float(), -1)
        pb = torch.logsumexp(dl[:, list(BACK)], -1)
        attr = None
        if grad_groups:
            pb.sum().backward()
            attr = {k: (v.grad * v.detach()).abs() for k, v in req.items()}
    if with_gg:
        gg = p_guard_graze(net, fl.detach(), net.intent_logits(fl.detach()))
        return dl.detach().exp().numpy(), pb.detach().exp().numpy(), attr, gg
    return dl.detach().exp().numpy(), pb.detach().exp().numpy(), attr


def clips(bs, idx, lc, rng, n_max):
    """Threat-block / bullet-only candidate clips: windows (ri, start, 0, False, -1) whose last frame qualifies."""
    tb, br = [], []
    rows = list(range(len(idx.rows)))
    rng.shuffle(rows)
    for ri in rows:
        k, stem, f0, f1, s, ss, se, w, v = idx.rows[ri]
        lab = lc.get(ri)
        L = lab.L
        cand = np.nonzero(lab.sup & (lab.iy == 0) & np.isin(lab.dir, BACK) & lab.ready)[0]
        cand = cand[(cand >= CLIP) & (cand < L - A.K_MAX - 2)]
        if not len(cand):
            continue
        b = bs.blocks[k]
        g = lab.g_me[cand]
        go = lab.g_opp[cand]
        x = A.assemble(b, g, np.full(len(g), s), go, lab.ready[cand])
        e = x["obj_e"]
        live = (e[..., A.OBJ_COLS.index("live")] > 0.5) & x["obj_e_mask"]
        near = live & (e[..., A.OBJ_COLS.index("geo_edge")] * A.X_MAX < 260)
        oact = np.asarray(b.cache.p_u16[go, 1 - s, 0], np.int64)
        attacking = (oact >= 300) & (oact < 700)
        threat = near.any(1) | attacking
        bullet = near.any(1) & ~attacking & ~((oact >= 50) & (oact < 100))
        for c, t_, b_ in zip(cand, threat, bullet):
            win = (ri, ss + int(c) - CLIP + 1, 0, False, -1)
            if t_:
                tb.append(win)
            if b_:
                br.append(win)
        if len(tb) >= n_max and len(br) >= n_max // 2:
            break
    return tb[:n_max], br[:n_max]


def _bullet_context(b, lab, s, cand):
    """(live enemy object within 260 px, opponent body attacking, opponent in a 50..99 state - excluded like the
    bullet-only clips) at local frames cand."""
    g, go = lab.g_me[cand], lab.g_opp[cand]
    x = A.assemble(b, g, np.full(len(g), s), go, lab.ready[cand])
    e = x["obj_e"]
    live = (e[..., A.OBJ_COLS.index("live")] > 0.5) & x["obj_e_mask"]
    near = (live & (e[..., A.OBJ_COLS.index("geo_edge")] * A.X_MAX < 260)).any(1)
    oact = np.asarray(b.cache.p_u16[go, 1 - s, 0], np.int64)
    return near, (oact >= 300) & (oact < 700), (oact >= 50) & (oact < 100)


def onset_clips(bs, idx, lc, rng, n_max):
    """Bullet-onset guard / graze clips (K = 0 windows ending on the onset frame), see the module doc."""
    out = []
    rows = list(range(len(idx.rows)))
    rng.shuffle(rows)
    for ri in rows:
        k, stem, f0, f1, s, ss, se, w, v = idx.rows[ri]
        lab = lc.get(ri)
        L = lab.L
        t = np.arange(L)
        d_prev, b_prev = A.ego_key(lab.kx[t], lab.ky[t], lab.btns[t], lab.face[t])    # key executing into t
        direct = lab.sup & (lab.iy == 0)
        tgt = (direct & (np.isin(lab.dir, BACK) | (lab.bits[:, BTN_D] > 0.5))) | (lab.sup & np.isin(lab.iy, DASH_INTENTS))
        sw = tgt & ~np.isin(d_prev, BACK) & (b_prev[:, BTN_D] < 0.5) & lab.ready
        cand = np.nonzero(sw)[0]
        cand = cand[(cand >= CLIP) & (cand < L - A.K_MAX - 2)]
        if not len(cand):
            continue
        near, attacking, moving = _bullet_context(bs.blocks[k], lab, s, cand)
        for c in cand[near & ~attacking & ~moving]:
            out.append((ri, ss + int(c) - CLIP + 1, 0, False, -1))
        if len(out) >= n_max:
            break
    return out[:n_max]


DROP_ALL = 1e9      # drop_enemy_px that deletes every enemy object (control)


def _last_bullet(idx, lc, w):
    k, stem, f0, f1, s, ss, se, _, _ = idx.rows[w[0]]
    return int(lc.get(w[0]).bullet[w[1] - ss + CLIP - 1])


def _bullet_probe(net, bs, idx, lc, wins):
    x, tg = batch(bs, idx, lc, wins)
    r = dict(n=len(wins))
    for tag, px in (("", 260.0), ("dropall_", DROP_ALL)):
        xr, _ = batch(bs, idx, lc, wins, drop_enemy_px=px)
        for mode, f in (("normal", lambda v: v), ("blanked", blank)):
            d0, p0, _, g0 = run_last(net, f(x), tg, with_gg=True)
            d1, p1, _, g1 = run_last(net, f(xr), tg, with_gg=True)
            r[tag + mode] = dict(p_back=round(float(p0.mean()), 4), dP_back=round(float((p1 - p0).mean()), 4),
                                 p_gg=round(float(g0.mean()), 4), dP_gg=round(float((g1 - g0).mean()), 4),
                                 dir_flip=round(float((d0.argmax(-1) != d1.argmax(-1)).mean()), 4))
    return r


def acceptance_probes(net, bs, idx, lc, n_max, seed):
    """Bullet-onset and anticipatory point-blank probes, normal and with the copycat cues blanked, each on all
    candidate clips (enemy live object within 260 px) and on the TRUE-THREAT subset (an enemy object actually
    reaches my hurt box within 12 frames: bullet label 0 / 1 on the last frame), with the 260 px deletion and a
    delete-every-enemy-object control (dropall_*)."""
    res = {}
    on = onset_clips(bs, idx, lc, np.random.default_rng(seed), 4 * n_max)
    tb, br = clips(bs, idx, lc, np.random.default_rng(seed), 4 * n_max)
    ant = []
    for w in br:
        k, stem, f0, f1, s, ss, se, _, _ = idx.rows[w[0]]
        own = int(bs.blocks[k].cache.p_u16[f0 + w[1] + CLIP - 1, s, 0])
        if not 150 <= own <= 166:
            ant.append(w)
    for name, wins in (("bullet_onset", on), ("anticipatory", ant)):
        lab_y = np.asarray([_last_bullet(idx, lc, w) for w in wins])
        true = [w for w, y in zip(wins, lab_y) if 0 <= y <= 1]
        r = {"share_true_threat": round(float(((lab_y >= 0) & (lab_y <= 1)).mean()), 4) if len(wins) else None,
             "share_no_contact_20f": round(float((lab_y == 3).mean()), 4) if len(wins) else None}
        for sub_name, ws in (("all", wins[:n_max]), ("true_threat", true[:n_max])):
            r[sub_name] = _bullet_probe(net, bs, idx, lc, ws) if ws else dict(n=0)
        res[name] = r
    # typhoon with the cues blanked (the normal one is in probes())
    if tb:
        tb = tb[:n_max]
        x, tg = batch(bs, idx, lc, tb)
        xw, _ = batch(bs, idx, lc, tb, weather_override=(13, 13, 500))
        _, p0, _ = run_last(net, blank(x), tg)
        _, p1, _ = run_last(net, blank(xw), tg)
        res["typhoon_blanked_rel"] = round(float(p1.mean() / max(p0.mean(), 1e-9) - 1), 4)
    return res


def reliance(net, bs, idx, lc, n_windows, seed, chunk=64):
    """Clean natural held-out windows with K forced to 0 and 2: direction NLL normal and with the most recent known
    decision blanked (K0: extra[:15]; K2: the newest pending slot), with all pending key slots blanked (K2), with
    the training corruption (extra[:15] + all pending), plus change-card / spell F1, direction accuracy on
    direction changes, and the threat-skip gate on enemy-object contact frames (bullet label 0 / 1) vs others."""
    rng = np.random.default_rng([seed, 99])
    rows = [ri for ri in range(len(idx.rows)) if idx.rows[ri][6] - idx.rows[ri][5] > chunk + 10]
    base = []
    for _ in range(n_windows):
        ri = rows[int(rng.integers(len(rows)))]
        k, stem, f0, f1, s, ss, se, _, _ = idx.rows[ri]
        base.append((ri, ss + int(rng.integers(0, se - ss - (chunk + A.K_MAX + 2) + 1))))
    out = {}
    for K in (0, 2):
        x, tg = BC.build_batch(bs, idx, lc, [(ri, st, K, False, -1) for ri, st in base], chunk)
        conds = {"normal": x}
        xb = dict(x); xb["extra"] = x["extra"].copy(); xb["extra"][..., :15] = 0.0
        if K == 0:
            conds["mrkd_blanked"] = xb
        else:
            xm = dict(x); xm["pend"] = x["pend"].copy(); o = 4 + 15 * (K - 1); xm["pend"][..., o:o + 15] = 0.0
            conds["mrkd_blanked"] = xm
            xp = dict(x); xp["pend"] = x["pend"].copy(); xp["pend"][..., 4:] = 0.0
            conds["pend_blanked"] = xp
            xc = dict(xb); xc["pend"] = xp["pend"]
            conds["span_corruption"] = xc
        r = {}
        tt = BC.to_torch(tg, "cpu")
        for cname, xx in conds.items():
            stats = {}
            with torch.no_grad():
                _, parts = BC.compute_loss(net, BC.to_torch(xx, "cpu"), tt, pos_weight=1.0, stats=stats)
            rr = dict(dir_nll=round(parts["dir"], 4), dir_acc=round(stats["dir_ok"] / max(1, stats["n_direct"]), 4))
            if cname == "normal":
                for nm in ("change", "spell"):
                    tp, fp, fn = (stats.get(f"{nm}_{q}", 0) for q in ("tp", "fp", "fn"))
                    rr[f"{nm}_f1"] = round(2 * tp / max(1, 2 * tp + fp + fn), 4)
                    rr[f"{nm}_pos"] = int(tp + fn)
                rr.update({k2: round(v, 4) for k2, v in BC.extra_metrics(stats).items() if k2 == "onset_dir_acc"})
                if getattr(net, "threat_skip", False):
                    with torch.no_grad():
                        f, _, _, _ = net.forward_chunk(BC.to_torch(xx, "cpu"), torch.zeros(len(base), net.cfg["d"]))
                        g = net.skip_gate_mean(f.reshape(-1, f.shape[-1]))
                    y = tg["bullet"].reshape(-1)
                    hit = (y >= 0) & (y <= 1)
                    rr["skip_gate"] = {k2: dict(contact=round(float(v[torch.from_numpy(hit)].mean()), 4),
                                                other=round(float(v[torch.from_numpy(~hit & (y >= 0))].mean()), 4))
                                       for k2, v in g.items()}
            r[cname] = rr
        for cname in list(r):
            if cname != "normal":
                r[cname]["delta"] = round(r[cname]["dir_nll"] - r["normal"]["dir_nll"], 4)
        out[f"K{K}"] = r
    out["abs_K0_K2_dir_nll"] = round(abs(out["K0"]["normal"]["dir_nll"] - out["K2"]["normal"]["dir_nll"]), 4)
    return out


def equal_step(ckpt, step=6000):
    """Validation direction loss at `step` (or the last one before it) from the metrics.jsonl next to ckpt."""
    m = Path(ckpt).with_name("metrics.jsonl")
    if not m.is_file():
        return None
    best = None
    for line in m.open(encoding="utf8"):
        r = json.loads(line)
        if "val" in r and r["step"] <= step and (best is None or r["step"] >= best[0]):
            best = (r["step"], r["val"]["dir"])
    return dict(step=best[0], val_dir=round(best[1], 4)) if best else None


def hold_stats(net, bs, idx, lc, n_windows, seed, chunk=64):
    """Did the model get jittery? On held-out windows (data K mix, clean inputs): expected hold length of the hold
    head (teacher-forced direction / buttons) vs the human's on uncensored hold targets, and P(direction differs
    from the previous executed key) vs the human onset rate on direct decisions."""
    rng = np.random.default_rng([seed, 77])
    rows = [ri for ri in range(len(idx.rows)) if idx.rows[ri][6] - idx.rows[ri][5] > chunk + 10]
    wins = []
    for _ in range(n_windows):
        ri = rows[int(rng.integers(len(rows)))]
        k, stem, f0, f1, s, ss, se, _, _ = idx.rows[ri]
        wins.append((ri, ss + int(rng.integers(0, se - ss - (chunk + A.K_MAX + 2) + 1)), int(rng.choice(BC.K_CHOICES, p=BC.K_PROBS)),
                     False, -1))
    durs = torch.tensor(BC.HOLD_DURATIONS, dtype=torch.float32)
    m_len, h_len, m_one, h_one, m_chg, h_chg, m_bchg, h_bchg = [], [], [], [], [], [], [], []
    for i in range(0, len(wins), 32):
        x, tg = BC.build_batch(bs, idx, lc, wins[i:i + 32], chunk)
        xt, tt = BC.to_torch(x, "cpu"), BC.to_torch(tg, "cpu")
        Tn, B = tt["sup"].shape
        with torch.no_grad():
            f, _, _, _ = net.forward_chunk(xt, torch.zeros(B, net.cfg["d"]))
            f = f.reshape(Tn * B, -1)
            t = {k: v.reshape(Tn * B, *v.shape[2:]) for k, v in tt.items()}
            direct = t["sup"] & (t["iy"] == 0)
            hs = direct & t["h_sup"] & (t["cmin"] <= 1)
            ph = F.softmax(net.hold_logits(f[hs], t["dir"][hs], t["bits"][hs]).float(), -1)
            m_len.append((ph * durs).sum(-1)); h_len.append(durs[t["hold_y"][hs]])
            m_one.append(ph[:, 0]); h_one.append((t["hold_y"][hs] == 0).float())
            prev = xt["extra"].reshape(Tn * B, -1)[:, :9].argmax(-1)
            pd = F.softmax(net.dir_logits(f[direct]).float(), -1)
            m_chg.append(1 - pd.gather(1, prev[direct][:, None])[:, 0]); h_chg.append((t["dir"][direct] != prev[direct]).float())
            pbits = xt["extra"].reshape(Tn * B, -1)[:, 9:15][direct]
            pbt = torch.sigmoid(net.btn_logits(f[direct], t["iy"][direct], t["dir"][direct]).float())
            same = torch.where(pbits > 0.5, pbt, 1 - pbt).prod(-1)
            m_bchg.append(1 - same); h_bchg.append((t["bits"][direct] != pbits).any(-1).float())
    c = lambda v: float(torch.cat(v).mean())
    return dict(hold_frames=int(sum(len(v) for v in h_len)), model_mean_hold=round(c(m_len), 3),
                human_mean_hold=round(c(h_len), 3), model_p_hold1=round(c(m_one), 4), human_p_hold1=round(c(h_one), 4),
                model_p_dir_change=round(c(m_chg), 4), human_dir_change=round(c(h_chg), 4),
                model_p_btn_change=round(c(m_bchg), 4), human_btn_change=round(c(h_bchg), 4))


def batch(bs, idx, lc, wins, **kw):
    if not kw:
        return BC.build_batch(bs, idx, lc, wins, CLIP)
    orig = A.assemble
    A.assemble = lambda *a, **k2: orig(*a, **{**k2, **kw})
    try:
        return BC.build_batch(bs, idx, lc, wins, CLIP)
    finally:
        A.assemble = orig


def probes(net, bs, idx, lc, n_max, seed):
    rng = np.random.default_rng(seed)
    tb, br = clips(bs, idx, lc, rng, n_max)
    out = dict(threat_block_clips=len(tb), bullet_only_clips=len(br))
    if tb:
        x, tg = batch(bs, idx, lc, tb)
        d0, p0, _ = run_last(net, x, tg)
        res = {}
        dists = {}
        # second baseline: clear with a forecast running (21, 0, 300), the state of most fight frames (the "no weather,
        # nothing forecast" (21, 21, 0) state is pre-round only and out of distribution mid-fight)
        xc, _ = batch(bs, idx, lc, tb, weather_override=(21, 0, 300))
        dc, pc, _ = run_last(net, xc, tg)
        res["clear_ref"] = dict(p_back=round(float(pc.mean()), 4), tv_vs_own=round(float(0.5 * np.abs(dc - d0).sum(-1).mean()), 4))
        for name, wid in (("typhoon", 13), ("sunshower", 8), ("cloudy", 2), ("heavy_fog", 6), ("diamond_dust", 15)):
            # keep each clip's counter / display when it already has that weather, else an active one mid-way
            xw, _ = batch(bs, idx, lc, tb, weather_override=(wid, wid, 500))
            d1, p1, _ = run_last(net, xw, tg)
            dists[name] = d1
            res[name] = dict(p_back=round(float(p0.mean()), 4), p_back_cf=round(float(p1.mean()), 4),
                             rel=round(float(p1.mean() / max(p0.mean(), 1e-9) - 1), 4),
                             tv_vs_base=round(float(0.5 * np.abs(d1 - d0).sum(-1).mean()), 4),
                             rel_vs_clear=round(float(p1.mean() / max(pc.mean(), 1e-9) - 1), 4),
                             tv_vs_clear=round(float(0.5 * np.abs(d1 - dc).sum(-1).mean()), 4))
        names = list(dists)
        res["tv_between_weathers"] = {f"{a}~{b}": round(float(0.5 * np.abs(dists[a] - dists[b]).sum(-1).mean()), 4)
                                      for i, a in enumerate(names) for b in names[i + 1:]}
        out["weather"] = res
        # usage on the threat-block clips
        groups = ["self", "opp", "rel", "card", "pend", "weather", "obj_e", "obj_b", "extra"]
        _, _, attr = run_last(net, x, tg, groups)
        tot = {}
        for k, a in attr.items():
            if k == "rel":
                tot["rel_radar"] = float(a[..., RADAR].sum())
                tot["rel_other"] = float(a.sum()) - tot["rel_radar"]
            else:
                tot[k] = float(a.sum())
        z = sum(tot.values())
        out["attribution_share"] = {k: round(v / z, 4) for k, v in sorted(tot.items(), key=lambda kv: -kv[1])}
        last = x["obj_e_mask"][-1]
        e = x["obj_e"][-1]
        out["threat_pool_last_frame"] = dict(
            mean_tokens=round(float(last.sum(1).mean()), 2), share_nonempty=round(float(last.any(1).mean()), 3),
            share_live=round(float((e[..., A.OBJ_COLS.index("live")] > 0.5)[last].mean()), 3) if last.any() else None,
            bg_tokens=round(float(x["obj_b_mask"][-1].sum(1).mean()), 2))
        out["film"] = film_stats(net, x, tg, bs, idx, lc, tb)
    if br:
        x, tg = batch(bs, idx, lc, br)
        d0, p0, _ = run_last(net, x, tg)
        xr, _ = batch(bs, idx, lc, br, drop_enemy_px=260.0)
        d1, p1, _ = run_last(net, xr, tg)
        out["bullet_rm"] = dict(n=len(br), p_back=round(float(p0.mean()), 4), p_back_removed=round(float(p1.mean()), 4),
                                delta_p_back=round(float((p1 - p0).mean()), 4),
                                dir_flip=round(float((d0.argmax(-1) != d1.argmax(-1)).mean()), 4),
                                tv=round(float(0.5 * np.abs(d1 - d0).sum(-1).mean()), 4))
    return out


def film_stats(net, x, tg, bs, idx, lc, wins):
    """|tanh(gamma)| and |beta| of the three FiLM stages on the clips' last frames, own weather vs typhoon."""
    res = {}
    for name, xx in (("own", x), ("typhoon", batch(bs, idx, lc, wins, weather_override=(13, 13, 500))[0])):
        xt = BC.to_torch(xx, "cpu")
        last = {k: v[-1] for k, v in xt.items()}
        with torch.no_grad():
            sw = torch.cat((last["weather"], net.wa_emb(last["weather_ids"][:, 0]), net.wd_emb(last["weather_ids"][:, 1])), -1)
            film = net.film(net.film_input(net.s_weather(sw), last["weather"], last["weather_ids"])
                            if net.film_rel else net.s_weather(sw)).view(-1, 3, 2, net.cfg["d"])
        res[name] = dict(gamma=[round(float(torch.tanh(film[:, i, 0]).abs().mean()), 4) for i in range(3)],
                         beta=[round(float(film[:, i, 1].abs().mean()), 4) for i in range(3)])
    with torch.no_grad():
        w = net.film.lin.weight
        res["film_weight_rms"] = round(float(w.pow(2).mean().sqrt()), 5)
    return res


def onset_metrics(probs_dir, p_btn, p_attack, tg_rows):
    """onset_dir_acc / onset_btn_f1 / crush follow from per-frame model outputs and the human targets."""
    d_t, prev_d, bits, prev_b, crush = tg_rows
    ons = prev_d != d_t
    acc = float((probs_dir.argmax(-1)[ons] == d_t[ons]).mean()) if ons.any() else float("nan")
    new = (bits > 0.5) & ~(prev_b > 0.5)
    pred = (p_btn > 0.5) & ~(prev_b > 0.5)
    tp, fp, fn = (new & pred).sum(), (~new & pred).sum(), (new & ~pred).sum()
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return dict(onset_dir_acc=round(acc, 4), onset_n=int(ons.sum()), onset_btn_f1=round(float(f1), 4),
                crush_frames=int(crush.sum()),
                crush_follow_model=round(float(p_attack[crush].mean()), 4) if crush.any() else None)


def compare_v12(nets, v12_path, bs, idx, lc, n_seg, seed):
    """Onset / crush metrics of v13 nets {name: net} and v12 (if v12_path) on the same held-out segments (direct
    decisions, K = 0)."""
    if not isinstance(nets, dict):
        nets = {"v13": nets}
    from soku_ai import protocol as w
    from soku_ai.model import FrameTracker, features
    from soku_ai.model_v12 import NUM_INTENTS_V12, button_logits
    from soku_ai.policy import load_policy
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache_v12 import ext_bodies
    net12, w12, ck12 = load_policy(v12_path) if v12_path else (None, None, None)
    rng = np.random.default_rng(seed)
    rows = [ri for ri in range(len(idx.rows)) if idx.rows[ri][6] - idx.rows[ri][5] > 200]
    rng.shuffle(rows)
    acc = {name: [] for name in nets}
    if net12 is not None:
        acc["v12"] = []
    human_crush = []
    for ri in rows[:n_seg]:
        k, stem, f0, f1, s, ss, se, _, _ = idx.rows[ri]
        lab = lc.get(ri)
        L = lab.L - A.K_MAX - 2
        x, tg = BC.build_batch(bs, idx, lc, [(ri, ss, 0, False, -1)], L)
        xt = BC.to_torch(x, "cpu")
        outs = {}
        for name, net in nets.items():
            with torch.no_grad():
                f, _, _, _ = net.forward_chunk(xt, torch.zeros(1, net.cfg["d"]))
                f = f[:, 0]
                dl = F.softmax(net.dir_logits(f).float(), -1)
                il = F.softmax(net.intent_logits(f).float(), -1)
                bl = torch.sigmoid(net.btn_logits(f, torch.zeros(L, dtype=torch.long), dl.argmax(-1)).float())
            outs[name] = (dl, il, bl)
        t = np.arange(L)
        sup = tg["sup"][:, 0] & (tg["iy"][:, 0] == 0)
        d_t = tg["dir"][:, 0]
        bits = tg["bits"][:, 0]
        prev = x["extra"][:, 0]
        prev_d, prev_b = prev[:, :9].argmax(-1), prev[:, 9:15]
        b = bs.blocks[k]
        oact = np.asarray(b.cache.p_u16[lab.g_me[t], 1 - s, 0], np.int64)
        crush = np.zeros(L, bool)
        for c in np.nonzero(np.isin(oact, (143, 145)))[0]:
            crush[c:c + 60] = True
        human_att = (np.isin(tg["iy"][:, 0], (1, 2, 3, 4, 8)) | ((tg["iy"][:, 0] == 0) & (bits[:, :3] > 0.5).any(-1)))
        for name, (dl, il, bl) in outs.items():
            p_att13 = il[:, [1, 2, 3, 4, 8]].sum(-1).numpy() + il[:, 0].numpy() * bl[:, :3].max(-1).values.numpy()
            acc[name].append((dl.numpy()[sup], bl[:, :6].numpy()[sup], p_att13[sup],
                              (d_t[sup], prev_d[sup], bits[sup], prev_b[sup], crush[sup])))
        human_crush.append(human_att[sup & crush])
        if net12 is None:
            continue
        # v12 on the undelayed true frames of the same segment
        shard = Path("D:/tmp/v13/valsh") / f"{stem}.npz"
        frames = load(str(shard))[0]
        bodies = ext_bodies(str(Path("D:/thsoku/soku-ai/data/ext_corpus_v2") / f"{stem}.npz"))
        tr = FrameTracker(v12=True)
        h = None
        e_t, s_t = torch.tensor([2200.0]), torch.tensor([0])
        d12, b12, a12 = [], [], []
        with torch.no_grad():
            for tt in range(ss, ss + L):
                fr = frames[tt]
                ex = w.decode_ext(fr.seq, bodies[tt])
                tr.update(fr, s)
                enc = net12.encode_actor(features(fr, s, "cpu", 12, tracker=tr, ext=ex,
                                                  knowledge_version=getattr(net12, "knowledge", None)))
                h, feat = net12.actor_step(enc, e_t, s_t, h, 1.0)
                i_raw = net12.intent(feat) - torch.as_tensor(w12).log()
                ip = F.softmax(i_raw.float(), -1)[0]
                dp = F.softmax(net12.direction(feat).float(), -1)[0]
                io = F.one_hot(torch.tensor([0]), NUM_INTENTS_V12).float()
                do = F.one_hot(dp.argmax().view(1), 9).float()
                bp = torch.sigmoid(button_logits(net12, feat, io, do).float())[0]
                d12.append(dp.numpy()); b12.append(bp.numpy())
                a12.append(float(ip[[1, 2, 3, 4, 8]].sum() + ip[0] * bp[:3].max()))
        d12, b12, a12 = np.array(d12), np.array(b12), np.array(a12)
        acc["v12"].append((d12[sup], b12[sup], a12[sup], (d_t[sup], prev_d[sup], bits[sup], prev_b[sup], crush[sup])))
    out = {}
    for name, parts in acc.items():
        cat = lambda i: np.concatenate([p[i] for p in parts])
        tgr = tuple(np.concatenate([p[3][j] for p in parts]) for j in range(5))
        out[name] = onset_metrics(cat(0), cat(1)[:, :6], cat(2), tgr)
        out[name]["dir_acc"] = round(float((cat(0).argmax(-1) == tgr[0]).mean()), 4)
    hc = np.concatenate(human_crush)
    out["human_crush_follow"] = round(float(hc.mean()), 4) if len(hc) else None
    out["segments"] = min(n_seg, len(rows))
    return out


ACCEPT = dict(bullet_onset_dP_gg=-0.12, bullet_onset_flip=0.20, anticipatory_dP_back=-0.08,
              anticipatory_dP_back_blanked=-0.10, typhoon_rel=-0.12, k2_mrkd_delta=0.15, k0_k2=0.03, change_f1_k0=0.15,
              dir_change=(0.20, 0.24), onset_dir_acc=0.385, onset_btn_f1=0.53, smoke_val_dir_6k=0.512)


def acceptance(res, base=None):
    """PASS / FAIL of the v13.2 targets for one checkpoint's results; `base` = the smoke's (for the attribution)."""
    def get(r, *path):
        for p in path:
            r = r.get(p) if isinstance(r, dict) else None
        return r
    rows = []

    def row(name, path, op, thr, src=None):
        v = get(src if src is not None else res, *path)
        b = get(base, *path) if base and src is None else None
        if v is None:
            ok = False
        elif op == "<=":
            ok = v <= thr
        elif op == ">=":
            ok = v >= thr
        else:
            ok = thr[0] <= v <= thr[1]
        rows.append(dict(target=f"{name} {op} {thr}", value=v, baseline=b, ok=bool(ok)))
    for sub_name in ("all", "true_threat"):
        for mode in ("normal", "blanked"):
            row(f"bullet_onset[{sub_name}] dP(guard|graze) [{mode}]", ("accept", "bullet_onset", sub_name, mode, "dP_gg"),
                "<=", ACCEPT["bullet_onset_dP_gg"])
            row(f"bullet_onset[{sub_name}] dir_flip [{mode}]", ("accept", "bullet_onset", sub_name, mode, "dir_flip"),
                ">=", ACCEPT["bullet_onset_flip"])
        row(f"anticipatory[{sub_name}] dP(back) [normal]", ("accept", "anticipatory", sub_name, "normal", "dP_back"),
            "<=", ACCEPT["anticipatory_dP_back"])
        row(f"anticipatory[{sub_name}] dP(back) [blanked]", ("accept", "anticipatory", sub_name, "blanked", "dP_back"),
            "<=", ACCEPT["anticipatory_dP_back_blanked"])
    row("typhoon rel dP(back) [normal]", ("weather", "typhoon", "rel"), "<=", ACCEPT["typhoon_rel"])
    row("typhoon rel dP(back) [blanked]", ("accept", "typhoon_blanked_rel"), "<=", ACCEPT["typhoon_rel"])
    row("K2 dir NLL delta, most recent decision blanked", ("reliance", "K2", "mrkd_blanked", "delta"), "<=",
        ACCEPT["k2_mrkd_delta"])
    row("|K0 - K2| clean dir NLL", ("reliance", "abs_K0_K2_dir_nll"), "<=", ACCEPT["k0_k2"])
    row("change_card F1 at K0", ("reliance", "K0", "normal", "change_f1"), ">=", ACCEPT["change_f1_k0"])
    row("direction change rate (uncorrected)", ("hold", "model_p_dir_change"), "in", ACCEPT["dir_change"])
    row("onset dir acc (K0, full segments)", ("onset", "onset_dir_acc"), ">=", ACCEPT["onset_dir_acc"])
    row("onset btn F1 (K0, full segments)", ("onset", "onset_btn_f1"), ">=", ACCEPT["onset_btn_f1"])
    row("val dir NLL at 6k (smoke 0.512)", ("equal_step", "val_dir"), "<=", ACCEPT["smoke_val_dir_6k"])
    share = lambda r: (get(r, "attribution_share", "obj_e") or 0) + (get(r, "attribution_share", "rel_radar") or 0)
    rows.append(dict(target="attribution obj_e + rel_radar >= 1.5x smoke", value=round(share(res), 4),
                     baseline=round(share(base), 4) if base else None,
                     ok=bool(base and share(res) >= 1.5 * share(base))))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--blocks", required=True)
    p.add_argument("--v12", default=None)
    p.add_argument("--baseline", nargs="*", default=[],
                   help="previous checkpoints (name = their directory), e.g. bc_smoke and bc_v131 final_calibrated.pt; "
                        "the attribution target compares with the one whose directory is bc_smoke (else the first)")
    p.add_argument("--reliance-windows", type=int, default=160)
    p.add_argument("--hold-windows", type=int, default=256)
    p.add_argument("--held-out", action="store_true",
                   help="use only the training run's validation matches (bc_v13 split: --seed, 5%%) of --blocks")
    p.add_argument("--clips", type=int, default=256)
    p.add_argument("--segments", type=int, default=24)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    paths = {"new": a.ckpt}
    for b in a.baseline:
        paths[Path(b).parent.name or f"base{len(paths)}"] = b
    nets = {name: load_v13(p) for name, p in paths.items()}
    bs = BlockSet(find_blocks(a.blocks))
    idx = BC.Index(bs, CLIP, val_frac=0.05 if a.held_out else 0.0, seed=a.seed, **BC.NATURAL)
    if a.held_out:
        idx.rows = [r for r in idx.rows if r[8]]          # rows of the held-out matches only (LabelCache keys)
    lc = BC.LabelCache(bs, idx, a.seed)
    res = {}
    for name, net in nets.items():
        r = probes(net, bs, idx, lc, a.clips, a.seed)
        r["accept"] = acceptance_probes(net, bs, idx, lc, a.clips, a.seed)
        r["hold"] = hold_stats(net, bs, idx, lc, a.hold_windows, a.seed)
        r["reliance"] = reliance(net, bs, idx, lc, a.reliance_windows, a.seed)
        r["equal_step"] = equal_step(paths[name])
        res[name] = r
        print(json.dumps({name: r}), flush=True)
    onset = compare_v12(nets, a.v12, bs, idx, lc, a.segments, a.seed)
    res["onset_vs_v12"] = onset
    for name in nets:
        res[name]["onset"] = onset.get(name)
    smoke = next((n for n in nets if n == "bc_smoke"), next((n for n in nets if n != "new"), None))
    res["acceptance"] = acceptance(res["new"], res.get(smoke))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
