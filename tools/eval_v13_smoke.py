"""Smoke-acceptance metrics of a v13 BC checkpoint (docs/v13_architecture_spec.md section 5) on validation windows.

  python tools/eval_v13_smoke.py --ckpt data/v13/bc_smoke/final.pt --blocks <block root> [--windows 64] [--chunk 64]

Prints one JSON object:
  val_K0 / val_K2           losses, change_f1, spell_f1, dir_acc, intent_acc, risk_take_hit_auc, onset_dir_acc and
                            (v13.1) bullet head accuracy / AUC with K forced to 0 / 2
  bullet_removal            enemy objects within 260 px removed on every frame of the window: share of direct
                            decisions (frames that had such an object) whose most likely direction changes
  weather                   probabilities of guarding directions (back / down-back) and of the spell bit under forced
                            weathers vs clear: typhoon delta_bk (relative), total-variation delta of the direction
                            distribution for sun shower / diamond dust / cloudy / heavy fog, and the spell-bit
                            probability under cloudy on frames whose front spell is castable only thanks to cloudy
  onset                     onset_dir_acc (direct decisions where the human's direction changed), onset_btn_f1
                            (newly pressed buttons), crush_follow (attack probability within 60 frames after the
                            opponent was guard-crushed) vs the human rate
  cpu_ms_per_frame          1 thread: assembly of one sample + encoder + GRU step + autoregressive sampling
The comparison against v12_bc_all needs the v12 pipeline and is not computed here.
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
from soku_ai.weather_table import CLEAR  # noqa: E402

CLEAR_REF = (CLEAR, 0, 300)        # applied weather none, forecast Sunny at counter 300

BACK = (1, 4)          # env.DIR indices of back / down-back (guarding)


def load(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    return M.policy_from_checkpoint(ck).eval()


def run(net, x, tg):
    xt, tt = BC.to_torch(x, "cpu"), BC.to_torch(tg, "cpu")
    Tn, B = tt["sup"].shape
    with torch.no_grad():
        f, _, _, _ = net.forward_chunk(xt, torch.zeros(B, net.cfg["d"]))
        f = f.reshape(Tn * B, -1)
        dl = F.softmax(net.dir_logits(f).float(), -1)
        il = F.softmax(net.intent_logits(f).float(), -1)
        d_arg = dl.argmax(-1)
        bl = torch.sigmoid(net.btn_logits(f, torch.zeros_like(d_arg), d_arg).float())
    return dict(dir=dl.numpy(), intent=il.numpy(), btn=bl.numpy())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--blocks", required=True)
    p.add_argument("--windows", type=int, default=256,
                   help="validation windows (64 gave too few card presses: F1 0 by chance on the full run)")
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args()
    torch.set_num_threads(4)
    net = load(a.ckpt)
    bs = BlockSet(find_blocks(a.blocks))
    idx = BC.Index(bs, a.chunk, seed=a.seed, **BC.NATURAL)
    lc = BC.LabelCache(bs, idx, a.seed)
    res = {}
    base = idx.windows(0, a.windows, a.chunk, a.seed, val=True)
    for K in (0, 2):
        wins = [(ri, st, K, False, -1) for ri, st, *_ in base]
        stats, parts = {}, []
        x, tg = BC.build_batch(bs, idx, lc, wins, a.chunk)
        with torch.no_grad():
            _, pr = BC.compute_loss(net, BC.to_torch(x, "cpu"), BC.to_torch(tg, "cpu"), stats=stats)
        r = dict(pr)
        for name in ("change", "spell"):
            tp, fp, fn = (stats.get(f"{name}_{q}", 0) for q in ("tp", "fp", "fn"))
            r[f"{name}_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
        r["dir_acc"] = stats.get("dir_ok", 0) / max(1, stats.get("n_direct", 0))
        r["intent_acc"] = stats.get("intent_ok", 0) / max(1, stats.get("n_sup", 0))
        if stats.get("risk_p"):
            r["risk_take_hit_auc"] = BC.auc(torch.cat(stats["risk_p"]).numpy(), torch.cat(stats["risk_y"]).numpy())
        r.update(BC.extra_metrics(stats))          # onset_dir_acc, bullet head (v13.1)
        res[f"val_K{K}"] = {k: (round(float(v), 4) if np.isscalar(v) else v) for k, v in r.items()}
        # rare presses: F1 at 0.5 alone says little (a calibrated ~1% press rarely exceeds 0.5 on its exact frame)
        res[f"val_K{K}"]["cards"] = BC.card_bit_metrics(net, x, tg)

    # counterfactuals on K = 0 windows (same frames, modified inputs)
    wins = [(ri, st, 0, False, -1) for ri, st, *_ in base]
    x, tg = BC.build_batch(bs, idx, lc, wins, a.chunk)
    o = run(net, x, tg)
    direct = (tg["sup"] & (tg["iy"] == 0)).reshape(-1)

    def rebuild(**kw):
        orig = A.assemble
        A.assemble = lambda *args, **k2: orig(*args, **{**k2, **kw})
        try:
            return BC.build_batch(bs, idx, lc, wins, a.chunk)[0]
        finally:
            A.assemble = orig
    near = (x["obj_e_mask"] & (np.abs(x["obj_e"][..., A.OBJ_COLS.index("geo_edge")]) * A.X_MAX < 260)
            & (x["obj_e"][..., A.OBJ_COLS.index("geo_boxed")] > 0)).any(-1).reshape(-1)
    xr = rebuild(drop_enemy_px=260.0)
    orr = run(net, xr, tg)
    m = direct & near
    res["bullet_removal"] = dict(frames=int(m.sum()),
                                 dir_flip=round(float((o["dir"][m].argmax(-1) != orr["dir"][m].argmax(-1)).mean()), 4)
                                 if m.any() else None)
    # reference: clear with a forecast running (21, 0, 300) - the state of most fight frames; (21, 21, 0) "no weather,
    # nothing forecast" is 1.7% of frames (pre-round) and overriding it mid-fight is out of distribution
    clear = run(net, rebuild(weather_override=CLEAR_REF), tg)
    bk0 = clear["dir"][direct][:, BACK].sum(-1).mean()
    w = {}
    for name, wid in (("typhoon", 13), ("sunshower", 8), ("diamond_dust", 15), ("cloudy", 2), ("heavy_fog", 6)):
        ow = run(net, rebuild(weather_override=(wid, wid, 500)), tg)
        tv = 0.5 * np.abs(ow["dir"][direct] - clear["dir"][direct]).sum(-1).mean()
        w[name] = dict(delta_dir_tv=round(float(tv), 4),
                       bk=round(float(ow["dir"][direct][:, BACK].sum(-1).mean()), 4))
        if name == "typhoon":
            w[name]["delta_bk_rel"] = round(float(w[name]["bk"] / max(bk0, 1e-9) - 1.0), 4)
        if name == "cloudy":
            cols = A.CARD_SLOT
            hand = x["card"].reshape(-1, x["card"].shape[-1])
            cost0 = np.rint(hand[:, cols.index("cost")] * 5)
            n = hand[:, 0:5 * len(cols):len(cols)].sum(-1)
            spell0 = hand[:, cols.index("spell")] > 0.5
            only = direct & spell0 & (cost0 > 1) & (cost0 - 1 <= n) & (cost0 > n)
            w[name]["only_castable_frames"] = int(only.sum())
            if only.any():
                w[name]["spell_p_cloudy"] = round(float(ow["btn"][only, BC.BTN_SPELL].mean()), 4)
                w[name]["spell_p_clear"] = round(float(clear["btn"][only, BC.BTN_SPELL].mean()), 4)
    w["clear_bk"] = round(float(bk0), 4)
    res["weather"] = w

    # onsets and guard-crush follow-up
    prev_d = x["extra"][..., :9].argmax(-1).reshape(-1)
    tgt_d = tg["dir"].reshape(-1)
    ons = direct & (tgt_d != prev_d)
    prev_b = x["extra"][..., 9:15].reshape(-1, 6) > 0.5
    tgt_b = tg["bits"].reshape(-1, 6) > 0.5
    new = direct[:, None] & tgt_b & ~prev_b
    pred_new = direct[:, None] & (o["btn"] > 0.5) & ~prev_b
    tp = (new & pred_new).sum(); fp = (~new & pred_new).sum(); fn = (new & ~pred_new).sum()
    onset = dict(onset_dir_acc=round(float((o["dir"].argmax(-1)[ons] == tgt_d[ons]).mean()), 4) if ons.any() else None,
                 onset_btn_f1=round(float(2 * tp / max(1, 2 * tp + fp + fn)), 4))
    crushed = np.zeros(len(direct), bool)
    flat_opp = (np.asarray([bs.blocks[idx.rows[ri][0]].cache.p_u16[lc.get(ri).g_opp[st - idx.rows[ri][5] + np.arange(a.chunk)],
                                                                    1 - idx.rows[ri][4], 0] for ri, st, *_ in wins]).T).reshape(-1)
    hit = np.isin(flat_opp, (143, 145)).reshape(a.chunk, -1)
    for j in range(hit.shape[1]):
        ts = np.nonzero(hit[:, j])[0]
        for t0 in ts:
            crushed.reshape(a.chunk, -1)[t0:t0 + 60, j] = True
    cm = crushed & tg["sup"].reshape(-1)
    if cm.any():
        att_model = o["intent"][cm][:, [1, 2, 3, 4, 8]].sum(-1) + o["intent"][cm][:, 0] * (o["btn"][cm][:, :3].max(-1))
        att_human = (np.isin(tg["iy"].reshape(-1)[cm], (1, 2, 3, 4, 8)) | ((tg["iy"].reshape(-1)[cm] == 0) & (tgt_b[cm][:, :3].any(-1))))
        onset.update(crush_frames=int(cm.sum()), crush_follow_model=round(float(att_model.mean()), 4),
                     crush_follow_human=round(float(att_human.mean()), 4))
    res["onset"] = onset

    # CPU 1-thread latency per frame
    torch.set_num_threads(1)
    b = bs.blocks[0]
    g = np.arange(1000, 1200)
    h = torch.zeros(1, net.cfg["d"])
    t0 = time.perf_counter()
    with torch.no_grad():
        for gi in g:
            xs = A.assemble(b, np.array([gi]), np.array([0]), np.array([gi - 3]), None, np.array([2]),
                            np.zeros((1, 3, 3), np.int64))
            xs = {k: torch.from_numpy(np.asarray(v)) for k, v in xs.items()}
            xs["extra"] = torch.zeros(1, M.EXTRA)
            trunk, st = net.encode(xs)
            h = net.gru(torch.cat((trunk, xs["extra"]), -1), h)
            z = torch.cat((h, trunk), -1)
            f = net.attach_skip(z + net.fuse(net.fuse_norm(z)), st)
            net.sample(f)
    res["cpu_ms_per_frame"] = round((time.perf_counter() - t0) / len(g) * 1000, 3)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
