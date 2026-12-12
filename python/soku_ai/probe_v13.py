"""Collapse monitor ("offline check-up", user directive 2026-12-12): a fixed probe set of human combo mid-frames per
character, evaluated on a policy and its BC anchor.

A pack (tools/build_combo_probe.py) holds, per probe, the FLAT_LAYOUT vectors (ppo_v13.pack) of the W frames before
and including a mid-combo frame of a human player, with the observation lag / K training uses (lag 3, K 0). The
policy's GRU runs over the window from a zero state; at the last frame:
  p_skill  P(intent in skill motions 236 / 623 / 214 / 22 / 421) over the valid intents
  p_spell  P(button bit 5 = card use) on the direct path (intent 0, the human's direction)
  p_b, p_c P(bit 1), P(bit 2) on the same path
  h_int    intent entropy (valid intents), h_btn  summed Bernoulli entropy of the 6 bits (same path)
Alarm: p_skill or p_spell of the policy below ALARM_FRAC x the anchor's on a character where the anchor's value is at
least MIN_ANCHOR.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from . import model_v13 as M

ALARM_FRAC = 0.30
MIN_ANCHOR = 1e-3


def load_pack(path):
    """The pack, adapted to this code's FLAT_LAYOUT when the rel group's width differs (a pack built with the
    vertical-aim columns read by code without them: those columns are dropped; the other way round: zeros)."""
    from .ppo_v13 import FLAT_DIM, FLAT_LAYOUT
    z = np.load(path)
    flat = z["flat"]
    diff = flat.shape[-1] - FLAT_DIM
    if diff:
        off = 0
        for name, shape, _ in FLAT_LAYOUT:
            if name == "rel":
                break
            off += int(np.prod(shape))
        rel = int(np.prod(dict((n, s) for n, s, _ in FLAT_LAYOUT)["rel"]))
        if diff > 0:
            flat = np.concatenate((flat[..., :off + rel], flat[..., off + rel + diff:]), -1)
        else:
            pad = np.zeros(flat.shape[:-1] + (-diff,), flat.dtype)
            flat = np.concatenate((flat[..., :off + rel + diff], pad, flat[..., off + rel + diff:]), -1)
    assert flat.shape[-1] == FLAT_DIM, (flat.shape, FLAT_DIM)
    return dict(flat=flat, char=z["char"], dir=z["dir"])


@torch.no_grad()
def probe_net(net, pack, chars=None, batch=64):
    """Per character (and 'all'): mean p_skill, p_spell, p_b, p_c, h_int, h_btn of `net` (PolicyV13 / adapter)."""
    from .policy import _intent_tables
    net.eval()
    flat, ch, dr = pack["flat"], pack["char"], pack["dir"]
    sel = np.ones(len(ch), bool) if chars is None else np.isin(ch, list(chars))
    flat, ch, dr = flat[sel], ch[sel], dr[sel]
    if not len(ch):
        return {}
    valid, _, skills = _intent_tables(M.N_INTENT)
    vi = torch.tensor(valid)
    sk = torch.tensor([valid.index(s) for s in skills])
    rows = []
    for s0 in range(0, len(ch), batch):
        x = torch.from_numpy(np.ascontiguousarray(flat[s0:s0 + batch]))           # [B, W, D]
        B, W, D = x.shape
        enc = net.encode_actor([x.reshape(B * W, D)])
        h = torch.zeros(B, net.cfg["d"])
        for t in range(W):
            h, feat = net.actor_step(enc.reshape(B, W, -1)[:, t], h=h)
        d = torch.from_numpy(dr[s0:s0 + batch]).long()
        z = torch.zeros(B, dtype=torch.long)
        dl, bl, il, _ = net.ar_heads(feat, z, d, z)
        li = F.log_softmax(il.float().index_select(-1, vi), -1)
        p_skill = li.exp()[:, sk].sum(-1)
        h_int = -(li.exp() * li).sum(-1)
        pb = torch.sigmoid(bl.float())
        h_btn = -(pb * F.logsigmoid(bl.float()) + (1 - pb) * F.logsigmoid(-bl.float())).sum(-1)
        rows.append(torch.stack((p_skill, pb[:, 5], pb[:, 1], pb[:, 2], h_int, h_btn), 1))
    v = torch.cat(rows).double().numpy()
    names = ("p_skill", "p_spell", "p_b", "p_c", "h_int", "h_btn")
    out = {}
    for c in sorted(set(ch.tolist())) + ["all"]:
        m = np.ones(len(ch), bool) if c == "all" else ch == c
        out[str(c)] = dict({n: float(v[m, i].mean()) for i, n in enumerate(names)}, n=int(m.sum()))
    return out


def compare(policy, anchor):
    """Ratios policy / anchor and the alarm list (character, metric) per ALARM_FRAC / MIN_ANCHOR."""
    alarms, ratio = [], {}
    for c, a in anchor.items():
        p = policy.get(c)
        if p is None:
            continue
        ratio[c] = {k: (p[k] / a[k] if a[k] > 0 else None) for k in ("p_skill", "p_spell", "p_b", "p_c", "h_int", "h_btn")}
        if c == "all":
            continue
        for k in ("p_skill", "p_spell"):
            if a[k] >= MIN_ANCHOR and p[k] < ALARM_FRAC * a[k]:
                alarms.append([c, k, round(p[k], 5), round(a[k], 5)])
    return ratio, alarms


def run(ckpt, anchor_ckpt, pack_path, chars=None, anchor_cache=None):
    """-> dict(policy, anchor, ratio, alarms) for checkpoint paths (anchor values cached in anchor_cache if given)."""
    from .ppo_v13 import adapter_from_checkpoint
    pack = load_pack(pack_path)
    pol = probe_net(adapter_from_checkpoint(torch.load(ckpt, map_location="cpu", weights_only=False)), pack, chars)
    anc = None
    if anchor_cache:
        try:
            cached = json.load(open(anchor_cache))
            if cached.get("anchor") == str(anchor_ckpt) and cached.get("pack") == str(pack_path):
                anc = cached["values"]
        except (OSError, ValueError):
            pass
    if anc is None:
        anc = probe_net(adapter_from_checkpoint(torch.load(anchor_ckpt, map_location="cpu", weights_only=False)), pack)
        if anchor_cache:
            json.dump(dict(anchor=str(anchor_ckpt), pack=str(pack_path), values=anc), open(anchor_cache, "w"))
    anc = {c: v for c, v in anc.items() if c in pol and c != "all"}
    if anc:                                                # 'all' over the same characters as the policy's
        n = sum(v["n"] for v in anc.values())
        anc["all"] = dict({k: sum(v[k] * v["n"] for v in anc.values()) / n
                           for k in ("p_skill", "p_spell", "p_b", "p_c", "h_int", "h_btn")}, n=n)
    ratio, alarms = compare(pol, anc)
    return dict(policy=pol, anchor=anc, ratio=ratio, alarms=alarms)
