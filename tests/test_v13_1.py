"""v13.1 changes (coordinator spec 2026-12-11): keyhold inputs removed, per-frame copycat corruption of the GRU extra,
onset weighting of intent / direction / buttons (not hold), weather FiLM relative to clear without bias, weather
oversampling of training windows (validation untouched), bullet aux label / head on the enemy pool only, h_zero .20,
labels_v13.2. Uses the 8-match test block (D:/tmp/v13/blocks)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import assemble_v13 as A
from soku_ai import bc_v13 as BC
from soku_ai import model_v13 as M

B8 = Path("D:/tmp/v13/blocks")


def _bs():
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    roots = find_blocks(B8) if B8.is_dir() else []
    if not roots:
        pytest.skip("no test block")
    return BlockSet(roots)


# ---- model ------------------------------------------------------------------------------------------------------

def test_keyhold_has_no_input_slot_and_stems_stay_aligned():
    net = M.PolicyV13()
    assert not net.cfg["keyhold"] and len(M.KEYHOLD_IDX) == 8
    assert net.s_self[0].n_in == A.GROUP_DIMS["self"] - 8 + M.EMB["act"] + M.EMB["char"] == 192
    assert net.s_self[0].lin.in_features % M.ALIGN == 0 and net.s_opp[0].lin.in_features % M.ALIGN == 0
    assert M.unaligned_layers(net) == []
    torch.manual_seed(0)
    x = _rand_inputs(4)
    with torch.no_grad():
        h1, _ = net.eval().encode(x)
        x2 = dict(x)
        x2["self"] = x["self"].clone()
        x2["self"][:, list(M.KEYHOLD_IDX)] = torch.randn(4, 8) * 5
        x2["opp"] = x["opp"].clone()
        x2["opp"][:, list(M.KEYHOLD_IDX)] = 3.0
        h2, _ = net.encode(x2)
    assert torch.equal(h1, h2)


def _rand_inputs(N):
    g = A.GROUP_DIMS
    x = {k: torch.randn(N, g[k]) for k in ("self", "opp", "rel", "card", "pend", "weather")}
    x.update(ids=torch.randint(1, 20, (N, 4)), card_idx=torch.randint(1, 100, (N, 10)),
             weather_ids=torch.randint(1, 23, (N, 2)), obj_e=torch.randn(N, A.E_ENEMY, A.OBJ_DIM),
             obj_e_act=torch.randint(1, 50, (N, A.E_ENEMY)), obj_e_mask=torch.rand(N, A.E_ENEMY) < 0.2,
             obj_b=torch.randn(N, A.E_BACK, A.OBJ_DIM), obj_b_act=torch.randint(1, 50, (N, A.E_BACK)),
             obj_b_mask=torch.rand(N, A.E_BACK) < 0.2, extra=torch.zeros(N, M.EXTRA))
    return x


def test_film_is_relative_to_clear_and_identity_there():
    torch.manual_seed(1)
    net = M.PolicyV13()
    assert net.film.lin.bias is None
    with torch.no_grad():
        net.film.lin.weight.normal_()          # trained-like FiLM
        ids = torch.full((3,), M.WEATHER_NONE_ID, dtype=torch.long)
        wz = torch.zeros(3, A.GROUP_DIMS["weather"])
        wid = torch.stack((ids, ids), 1)
        sw = net.s_weather(torch.cat((wz, net.wa_emb(ids), net.wd_emb(ids)), -1))
        assert float(net.film(net.film_input(sw, wz, wid)).abs().max()) == 0.0   # clear: exact identity by construction
        assert float(net.film(net.film_input(sw)).abs().max()) < 1e-5           # unmasked difference: rounding only
        x = _rand_inputs(3)
        x["weather_ids"] = torch.tensor([[14, 22], [22, 9], [22, 22]])       # typhoon / sun shower forecast / clear
        x["weather"] = torch.zeros(3, A.GROUP_DIMS["weather"])
        x["weather"][1, 2] = 0.9                                             # forecast counter rising
        film = net.film(net.film_input(net.s_weather(torch.cat(
            (x["weather"], net.wa_emb(x["weather_ids"][:, 0]), net.wd_emb(x["weather_ids"][:, 1])), -1)),
            x["weather"], x["weather_ids"]))
        assert film[0].abs().max() > 0 and film[1].abs().max() > 0 and film[2].abs().max() == 0
        # encode level: a clear row's trunk equals the trunk of a net whose FiLM is switched off
        xe = _rand_inputs(2)
        xe["weather"] = torch.zeros(2, A.GROUP_DIMS["weather"])
        xe["weather_ids"] = torch.full((2, 2), M.WEATHER_NONE_ID)
        h1, _ = net.eval().encode(xe)
        w = net.film.lin.weight.clone()
        net.film.lin.weight.zero_()
        h0, _ = net.encode(xe)
        net.film.lin.weight.copy_(w)
        assert torch.equal(h1, h0)
    # the clear reference is what assemble_v13 emits without weather
    bs = _bs()
    b = bs.blocks[0]
    fm = np.asarray(b.cache.frame_meta[:, :2])
    g = np.nonzero((fm[:, 0] == 21) & (fm[:, 1] == 21))[0][:5]
    if len(g):
        xa = A.assemble(b, g, np.zeros(len(g), np.int64))
        assert (xa["weather_ids"] == M.WEATHER_NONE_ID).all() and (xa["weather"] == 0).all()


def test_legacy_checkpoints_load_with_their_architecture(tmp_path):
    old = M.PolicyV13(**M.ARCH_LEGACY)
    cfg = {k: v for k, v in old.cfg.items() if k not in M.ARCH}          # a v13.0 cfg has no switches
    ck = dict(model=old.state_dict(), cfg=cfg, config=dict(feature_version=13, v13=cfg))
    net = M.policy_from_checkpoint(ck)
    assert net.cfg["keyhold"] and not net.cfg["film_rel"] and net.h_bullet is None
    new = M.PolicyV13()
    ck2 = dict(model=new.state_dict(), cfg=new.cfg, config=dict(feature_version=13, v13=dict(new.cfg)))
    net2 = M.policy_from_checkpoint(ck2)
    assert not net2.cfg["keyhold"] and net2.cfg["film_rel"] and net2.h_bullet is not None
    from soku_ai.ppo_v13 import adapter_from_checkpoint
    ad = adapter_from_checkpoint(dict(ck2, config=dict(feature_version=13, v13=dict(new.cfg), input_delay=2)))
    assert ad.h_bullet is not None and ad.input_delay == 2


def test_bullet_head_reads_only_the_enemy_pool_output():
    torch.manual_seed(2)
    net = M.PolicyV13().eval()
    x = _rand_inputs(5)
    with torch.no_grad():
        _, st = net.encode(x)
    assert st["enemy"].shape == (5, 2 * M.D_EN)
    assert net.h_bullet[0].n_in == 2 * M.D_EN and net.bullet_logits(st["enemy"]).shape == (5, M.N_BULLET)


# ---- labels -----------------------------------------------------------------------------------------------------

def test_bullet_classes_buckets_and_censoring():
    L = 40
    contact = np.zeros(L, bool)
    contact[[10, 30]] = True
    ok = np.ones(L, bool)
    y = BC.bullet_classes(contact, ok)
    assert y[9] == 0 and y[5] == 0 and y[4] == 1 and y[0] == 1          # d = 1, 5 -> class 0; 6, 10 -> class 1
    assert y[10] == 2 and y[17] == 2 and y[25] == 0                     # d = 20, 13 -> class 2
    assert y[19] == 1                                                   # d = 11 -> class 1
    assert (y[31:] == -1).all()                                         # horizon leaves the segment
    contact2 = np.zeros(L, bool)
    y2 = BC.bullet_classes(contact2, ok)
    assert (y2[:L - 20] == 3).all() and (y2[L - 20:] == -1).all()
    ok3 = ok.copy()
    ok3[12] = False
    y3 = BC.bullet_classes(contact2, ok3)
    assert y3[0] == -1 and y3[11] == -1 and y3[12] == 3                 # a packet gap before any contact: unknown


def test_contact_counts_enemy_objects_only():
    bs = _bs()
    b = bs.blocks[0]
    m = b.matches[0]
    g = np.arange(m["frame_start"], m["frame_end"])
    for side in (0, 1):
        c1 = A.enemy_object_contact(b, g, side)
        assert c1.any()
        # the opponent's body boxes are not read: scrambling every fighter attack box changes nothing
        saved = b.x.p_attack
        try:
            b.x.p_attack = np.random.default_rng(0).integers(-500, 500, np.asarray(saved).shape).astype(saved.dtype)
            c2 = A.enemy_object_contact(b, g, side)
        finally:
            b.x.p_attack = saved
        assert np.array_equal(c1, c2)
        # contacts of my own objects never count: the objects read are the opponent's
        cnt = np.asarray(b.x.obj_count[g, 1 - side])
        assert not c1[np.asarray(b.x.ok[g], bool) & (cnt == 0)].any()


def test_bullet_labels_in_segment_labels_and_store():
    bs = _bs()
    idx = BC.Index(bs, 64, seed=1)
    lc = BC.LabelCache(bs, idx, 1, use_store=False)
    ys = []
    for ri in idx.train[:8]:
        lab = lc.get(ri)
        assert lab.bullet.shape == (lab.L,) and (lab.bullet[-20:] != 3).all()
        ys.append(lab.bullet)
        a = BC.segment_label_arrays(lab, 0)
        assert np.array_equal(a["bullet"], lab.bullet)
    y = np.concatenate(ys)
    assert set(np.unique(y)) <= {-1, 0, 1, 2, 3} and (y == 3).mean() > 0.5 and (y <= 2).mean() > 0.02
    assert BC.LABELS_VERSION == "labels_v13.2" and ("bullet", "i1") in BC.LABEL_FIELDS


# ---- windows / batches ------------------------------------------------------------------------------------------

def test_copycat_spans_blank_extra_and_all_pending_and_validation_clean():
    """v13.2: continuous spans (mean 12 frames, coverage ~27.5%); inside a span extra[:15] is zero and, at K > 0,
    every pending key slot (pend[4:]) too, the K one-hot pend[:4] intact; outside spans everything is clean; no
    random replacement keys."""
    bs = _bs()
    idx = BC.Index(bs, 64, seed=1)
    lc = BC.LabelCache(bs, idx, 1)
    clean = BC.Index(bs, 64, seed=1, copycat=None)
    wins = idx.windows(3, 48, 64, 1)
    assert all(w[5] >= 0 for w in wins) and idx.h_zero == 0.20 and idx.copycat == (0.275, 12.0)
    x, tg = BC.build_batch(bs, idx, lc, wins, 64)
    xc, _ = BC.build_batch(bs, clean, BC.LabelCache(bs, clean, 1), [w[:5] + (-1,) for w in wins], 64)
    e, ec = x["extra"], xc["extra"]
    assert np.array_equal(e[..., 15:], ec[..., 15:]) and np.array_equal(x["pend"][..., :4], xc["pend"][..., :4])
    zero = e[..., :9].sum(-1) == 0
    assert (ec[..., :9].sum(-1) == 1).all()
    assert (e[..., :15][zero] == 0).all() and np.array_equal(e[~zero], ec[~zero])     # masked or exactly clean
    K = np.asarray([w[2] for w in wins])
    for j in range(len(wins)):
        m = zero[:, j]
        assert np.array_equal(m, BC.copycat_spans(64, idx.copycat, wins[j][5]))
        if K[j] > 0:
            assert (x["pend"][m, j, 4:] == 0).all()
        assert np.array_equal(x["pend"][~m, j], xc["pend"][~m, j])
    assert 0.18 < zero.mean() < 0.37
    # span statistics of the generator: coverage and mean run length
    ms = np.stack([BC.copycat_spans(64, (0.275, 12.0), s) for s in range(3000)])
    assert 0.25 < ms.mean() < 0.30 and ms[:, 0].mean() > 0.2                      # stationary: spans start before
    long = BC.copycat_spans(200000, (0.275, 12.0), 7).astype(int)
    d = np.diff(np.r_[0, long, 0])
    runs = np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]
    assert 11.0 < runs.mean() < 13.0 and 0.26 < long.mean() < 0.29
    # deterministic; validation windows clean
    x2, _ = BC.build_batch(bs, idx, lc, idx.windows(3, 48, 64, 1), 64)
    assert np.array_equal(x2["extra"], e) and np.array_equal(x2["pend"], x["pend"])
    vw = idx.windows(3, 32, 64, 1, val=True)
    assert all(w[5] == -1 and w[4] == -1 and not w[3] for w in vw)
    xv, _ = BC.build_batch(bs, idx, lc, vw, 64)
    assert (xv["extra"][..., :9].sum(-1) == 1).all()


def test_onset_definition_and_weighting_only_on_direction():
    bs = _bs()
    idx = BC.Index(bs, 64, seed=1, copycat=None)
    lc = BC.LabelCache(bs, idx, 1)
    wins = [w[:2] + (0,) + w[3:] for w in idx.windows(5, 16, 64, 1)]        # K = 0: previous decision = extra
    x, tg = BC.build_batch(bs, idx, lc, wins, 64)
    prev_d = x["extra"][..., :9].argmax(-1)
    prev_b = x["extra"][..., 9:15]
    assert np.array_equal(tg["dchange"], prev_d != tg["dir"])
    expect = (prev_d != tg["dir"]) | ((tg["bits"] > 0.5) & (prev_b < 0.5)).any(-1)        # releases do not count
    assert np.array_equal(tg["onset"], expect) and 0.01 < tg["onset"].mean() < 0.5
    release_only = (prev_d == tg["dir"]) & ((tg["bits"] < 0.5) & (prev_b > 0.5)).any(-1) &         ~((tg["bits"] > 0.5) & (prev_b < 0.5)).any(-1)
    assert release_only.any() and not tg["onset"][release_only].any()
    torch.manual_seed(0)
    net = M.PolicyV13()
    xt, tt = BC.to_torch(x, "cpu"), BC.to_torch(tg, "cpu")
    with torch.no_grad():
        _, p1 = BC.compute_loss(net, xt, tt, onset_w=1.0)
        _, p3 = BC.compute_loss(net, xt, tt, onset_w=1.5)
    assert abs(p3["dir"] - p1["dir"]) > 1e-6
    for k in ("intent", "btn", "hold", "trig", "bullet", "opp8", "risk20"):
        if k in p1:
            assert abs(p3[k] - p1[k]) < 1e-6, k
    # buttons: pos_weight only (default 2.75), no onset factor
    assert BC.compute_loss.__defaults__[1] == 2.75


def test_weather_and_bullet_oversampling_training_only():
    bs = _bs()
    nat = BC.Index(bs, 64, seed=1, weather_w=None, bullet_w=None)
    wx = BC.Index(bs, 64, seed=1, bullet_w=None)
    both = BC.Index(bs, 64, seed=1)

    def shares(ix, val):
        w, q = [], []
        for st in range(40):
            for wi in ix.windows(st, 64, 64, 1, val=val):
                k, stem, f0, f1, s, ss, se, _, _ = ix.rows[wi[0]]
                w.append(int(bs.blocks[k].cache.frame_meta[f0 + wi[1] + 32, 0]))
                u = wi[1] - ss
                q.append(bool(both._bullet_q(wi[0])[u:u + 64].any()))
        w, q = np.asarray(w), np.asarray(q)
        hi = np.isin(w, BC.WEATHER_HI_IDS).mean()
        clear = (w >= 21).mean()
        return hi / max(clear, 1e-9), ((w < 21).mean() - hi) / max(clear, 1e-9), q.mean()
    hn, on, qn = shares(nat, False)
    hw, ow, _ = shares(wx, False)
    assert 2.2 < hw / hn < 3.8 and 1.3 < ow / on < 2.3
    _, _, qb = shares(both, False)
    odds = lambda p: p / (1 - p)
    assert 1.7 < odds(qb) / odds(qn) < 3.2                                   # ~2.5x (cap 4 trims weather x bullet)
    assert shares(both, True) == shares(nat, True)                           # validation: the data distribution
    wts = np.concatenate([both._start_weights(ri) for ri in both.train[:20]])
    assert wts.max() <= 4.0 and wts.min() >= 1.0
    assert both.windows(9, 8, 64, 1) == both.windows(9, 8, 64, 1)


def test_bullet_q_is_true_contact_without_opponent_attack():
    bs = _bs()
    idx = BC.Index(bs, 64, seed=1, weather_w=None, bullet_w=None)
    lc = BC.LabelCache(bs, idx, 1, use_store=False)
    for ri in idx.train[:4]:
        k, stem, f0, f1, s, ss, se, _, _ = idx.rows[ri]
        lab = lc.get(ri)
        oact = np.asarray(bs.blocks[k].cache.p_u16[f0 + ss:f0 + se, 1 - s, 0], np.int64)
        expect = (lab.bullet >= 0) & (lab.bullet <= 1) & ~((oact >= 300) & (oact < 700))
        assert np.array_equal(idx._bullet_q(ri), expect)


def test_train_cli_defaults():
    a = BC.parser().parse_args(["--blocks", "x", "--out", "y"])
    assert (a.steps, a.h_zero, a.copycat_cover, a.copycat_span, a.onset_weight, a.weather_hi, a.pos_weight,
            a.bullet_oversample, a.oversample_cap) == (6000, 0.2, 0.275, 12.0, 1.0, 3.0, 2.75, 2.5, 4.0)
    assert 1.5 <= a.weather_other <= 2.0 and a.bullet_w > 0 and not a.keyhold and a.film_rel and a.threat_skip
