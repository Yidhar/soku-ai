"""delay-8 (docs/v13_delay_netplay_proposal.md): the widened layout is the v13.2 one on the old input range, the lag /
K processes have the approved shape, and BC's pending slots under a K step are what env.InputDelay holds."""
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import assemble_v13 as A
from soku_ai import delay_v13 as D
from soku_ai import model_v13 as M
from soku_ai.env import InputDelay

REF = Path("D:/tmp/v13/ref_v2_predelay.npz")
VALBLK = Path("D:/tmp/v13/valblk")
V2 = Path("D:/thsoku/soku-ai/data/v13/bc_v132_full/final_calibrated_v2.pt")


def test_pend_layout_keeps_the_old_block_first():
    assert A.PEND_DIM == 129 and A.PEND_DIM_OLD == 49
    assert [int(A.pend_k_col(k)) for k in range(9)] == [0, 1, 2, 3, 49, 50, 51, 52, 53]
    assert [A.pend_slot_col(j) for j in range(8)] == [4, 19, 34, 54, 69, 84, 99, 114]
    cols = set()
    for j in range(8):
        cols |= set(range(A.pend_slot_col(j), A.pend_slot_col(j) + 15))
    assert cols == set(np.nonzero(A.PEND_SLOT_MASK)[0]) and len(cols) == 120


def test_widen_is_exact_and_idempotent():
    torch.manual_seed(0)
    net = M.PolicyV13().eval()
    st = net.state_dict()
    old = dict(st)
    old["s_pend.0.lin.weight"] = st["s_pend.0.lin.weight"][:, :64].clone()        # the v13.2 shape (49 -> 64)
    w = M.widen_delay8(old, net.cfg["d"])
    assert w["s_pend.0.lin.weight"].shape == st["s_pend.0.lin.weight"].shape
    assert torch.equal(w["s_pend.0.lin.weight"][:, :49], old["s_pend.0.lin.weight"][:, :49])
    assert not w["s_pend.0.lin.weight"][:, 49:].any()
    d = net.cfg["d"]
    assert not w["gru.weight_ih"][:, d + 20:].any() and torch.equal(w["gru.weight_ih"][:, :d + 20], st["gru.weight_ih"][:, :d + 20])
    w2 = M.widen_delay8(w, d)
    assert all(torch.equal(w[k], w2[k]) for k in w)


@pytest.mark.skipif(not (REF.is_file() and VALBLK.is_dir() and V2.is_file()), reason="reference / data not here")
def test_final_calibrated_v2_bit_exact_on_old_range():
    from soku_ai import bc_v13 as BC
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    ref = np.load(REF)
    bs = BlockSet(find_blocks(VALBLK))
    idx = BC.Index(bs, 16, val_frac=0.0, seed=13, weather_w=None, copycat=None)
    lc = BC.LabelCache(bs, idx, 13)
    wins = [tuple(int(v) for v in w) + (False, -1) for w in ref["wins"]]
    x, tg = BC.build_batch(bs, idx, lc, wins, 16)
    assert np.array_equal(x["pend"][..., :49], ref["x_pend"]) and not x["pend"][..., 49:].any()
    assert np.array_equal(x["extra"][..., :25], ref["x_extra"][..., :25])
    net = M.policy_from_checkpoint(torch.load(V2, map_location="cpu", weights_only=True)).eval()
    xt, tt = BC.to_torch(x, "cpu"), BC.to_torch(tg, "cpu")
    n = 16 * len(wins)
    with torch.no_grad():
        f, _, trunk, _ = net.forward_chunk(xt, torch.zeros(len(wins), 320))
        f = f.reshape(n, -1)
        t = {k: v.reshape(n, *v.shape[2:]) for k, v in tt.items()}
        assert np.array_equal(net.intent_logits(f).numpy(), ref["intent"])
        assert np.array_equal(net.dir_logits(f).numpy(), ref["dir"])
        assert np.array_equal(net.btn_logits(f, t["iy"], t["dir"]).numpy(), ref["btn"])
        assert np.array_equal(net.hold_logits(f, t["dir"], t["bits"]).numpy(), ref["hold"])
        assert np.array_equal(trunk.numpy(), ref["trunk"])


def test_net_lag_process_shape():
    a = D.net_lags(np.random.default_rng(0), 2000, 300)
    assert a.min() >= D.LAG_MIN and a.max() <= D.LAG_CAP
    assert np.diff(a, axis=1).max() <= 1                    # the confirmed frame never moves back
    assert np.diff(a, axis=1).min() < -2                     # rollbacks drop in one tick
    h = np.bincount(a.ravel(), minlength=10) / a.size
    assert h[2] + h[3] > 0.6 and np.percentile(a, 95) <= 5 and h[7:].sum() > 0.005
    n = D.NetLag(3)
    b = np.array([n.next() for _ in range(100000)])
    assert np.diff(b).max() <= 1 and abs(np.mean(b) - np.mean(a)) < 0.15


def test_k_schedule_shape():
    K, off = D.k_schedule(np.random.default_rng(1), 20000, 64)
    h = np.bincount(K[:, 0], minlength=9) / len(K)
    assert abs(h[0] - .4) < .02 and abs(h[2] - .3) < .02 and abs(h[4:].sum() - .1) < .02
    ch = K[:, 0] != K[:, -1]
    assert abs(ch.mean() - D.P_KCHANGE_WINDOW) < .02
    assert np.abs(np.diff(K, axis=1)).max() == 1 and K.min() >= 0 and K.max() <= 8
    dn = np.diff(K, axis=1) == -1
    assert (np.diff(off, axis=1)[dn] == 2).all() and (np.diff(off, axis=1)[~dn] == 1).all()


def test_bc_pending_slots_match_the_env_queue_under_k_steps():
    """Decision i's target is label frame u_i + 1 (u = off + K); simulate env.InputDelay with giuroll's semantics
    (+1: the last executed key held one more frame; -1: two frames in one tick, nothing dropped) and compare its
    queue before each push with BC's pending slots."""
    rng = np.random.default_rng(5)
    K, off = D.k_schedule(rng, 400, 40, p_change=1.0)
    pt = D.pending_targets(K, off)
    for b in range(len(K)):
        u = off[b] + K[b]
        q = InputDelay(int(K[b, 0]))
        q.q.clear()
        q.q.extend([(int(u[0] + j + 1),) for j in range(-int(K[b, 0]), 0)])
        q.last = (int(u[0] - K[b, 0]),)
        for i in range(K.shape[1]):
            if i:
                d = int(K[b, i] - K[b, i - 1])
                if d == 1:
                    q.set_frames(len(q.q) + 1)            # grow="repeat_last"
                elif d == -1:
                    q.last = q.q.popleft()                # the extra frame of this tick executes the oldest key
            assert [k[0] for k in q.q] == list(pt[b, i, :K[b, i]]), (b, i)
            q.push((int(u[i] + 1),))


@pytest.mark.skipif(not VALBLK.is_dir(), reason="no validation block")
def test_delay8_bc_windows_build():
    from soku_ai import bc_v13 as BC
    from soku_ai.blocks_v13 import BlockSet, find_blocks
    bs = BlockSet(find_blocks(VALBLK))
    idx = BC.Index(bs, 32, val_frac=0.0, seed=3, weather_w=None, delay8=(0.5, 0.5))
    lc = BC.LabelCache(bs, idx, 3)
    wins = idx.windows(7, 24, 32, 3)
    assert all(len(w) == 7 and isinstance(w[6], dict) for w in wins)
    x, tg = BC.build_batch(bs, idx, lc, wins, 32)
    K = tg["K"]
    assert K.shape == (32, 24) and K.max() <= 8
    for j, w in enumerate(wins):
        assert np.array_equal(K[:, j], w[6]["K"])
        kcol = np.asarray(A.pend_k_col(K[:, j]))
        assert (x["pend"][np.arange(32), j, kcol] == 1).all()
        assert (x["extra"][np.arange(32), j, M.EXTRA_K0 + K[:, j]] == 1).all()
        assert x["extra"][:, j, M.EXTRA_K0:M.EXTRA_K0 + 9].sum(-1).max() == 1
        if w[6]["net"]:
            lag = x["extra"][:, j, M.EXTRA_LAG] * M.LAG_SCALE
            assert lag.max() <= D.LAG_CAP
    # in the v13.2 mode nothing about the windows changed
    idx0 = BC.Index(bs, 32, val_frac=0.0, seed=3, weather_w=None)
    assert all(len(w) == 6 for w in idx0.windows(7, 8, 32, 3))


def test_device_delay8_batches_bit_identical_to_cpu():
    """gpu_pipe_v13 builds exactly bc_v13.build_batch's batches for delay-8 windows (CPU device here)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tgp", Path(__file__).with_name("test_v13_gpu_pipe.py"))
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    from soku_ai import bc_v13 as BC
    root = Path("D:/tmp/v13/valblk") if Path("D:/tmp/v13/valblk").is_dir() else T.ROOTS[0]   # VM: SOKU_V13_GPU_TEST_BLOCKS
    G, bs, idx, S, slots = T._setup(root, val_frac=0.0, delay8=(0.5, 0.5))
    lc = BC.LabelCache(bs, idx, 13)
    rows = G.DeviceRows(S, idx, slots, train=True)
    for step in (0, 5):
        wins = idx.windows(step, 24, 64, 13)
        x, tg = BC.build_batch(bs, idx, lc, wins, 64)
        xd, td = G.build_batch_t(S, rows, *G.windows_from_cpu(rows, wins, 64, idx.copycat, T.DEVICE), 64)
        for ref, dev in ((x, xd), (tg, td)):
            for k in ref:
                d = dev[k].cpu().numpy()
                assert d.shape == ref[k].shape, k
                assert T._same(k, ref[k], d), (step, k)
    sam = G.DeviceSampler(S, idx, slots, 64, 13)
    r, st, dp, drop, hz, spans = sam.windows(3, 16)
    assert isinstance(dp, dict) and dp["K"].shape == (16, 64)
    xs, ts = G.build_batch_t(S, sam.rows, r, st, dp, drop, hz, spans, 64)
    assert ts["K"].shape == (64, 16)


def test_delay_net_process_in_env_delay():
    from dataclasses import replace
    from soku_ai import protocol as w
    from soku_ai.env import Delay
    d = Delay(9, 0, 2, seed=5, process="net")
    assert d.net is not None and d.history.maxlen == 10
    f0 = w.Frame(1, 0, (w.Fighter(character=0, face=1), w.Fighter(character=1, face=-1)))
    lags = []
    for t in range(3000):
        d.push(replace(f0, seq=t + 1))
        lags.append(d.lag)
    lags = np.array(lags)
    assert lags.min() >= 2 and lags.max() <= 9 and np.diff(lags).max() <= 1
    walk = Delay(9, 0, 2, seed=1, process="walk")
    assert walk.net is None and walk.history.maxlen == 5
    kinds = {Delay(9, 0, 2, seed=s, process="mix").net is None for s in range(40)}
    assert kinds == {True, False}
    assert Delay(4, 0, 2, seed=3).net is None             # no process: the old walk, as before


class _Sock:
    def __init__(self):
        self.sent = []

    def sendall(self, b):
        self.sent.append(b)


def test_env_k_steps_follow_giuroll_semantics():
    from dataclasses import replace
    from soku_ai import delay_v13
    from soku_ai import protocol as w
    from soku_ai.env import Delay, HeadlessBattleEnv
    from soku_ai.rewards import Detector
    env = object.__new__(HeadlessBattleEnv)
    env.mode, env.sides, env.ext, env.current_ext = "vscom", range(1), False, None
    env.sock = _Sock()
    env.steps = 0
    f = w.Frame(10, 0, (w.Fighter(character=0, face=1), w.Fighter(character=1, face=-1)), match_state=2)
    frames = iter(replace(f, seq=11 + i) for i in range(10))
    env._frame = lambda: next(frames)
    env.detectors = [Detector(0)]
    env.rewards = [lambda e: 0.5]
    env.buffers = [Delay(4, 0, 2, seed=1)]
    env.buffers[0].push(f)
    kp = delay_v13.KProcess(seed=0, p_step=0.0)
    kp.K = 3
    env.k_proc = [kp, None]
    env.k_changes = [0, 0]
    env.pending = [InputDelay(3)]
    env.pending[0].q.clear()
    A_, B_, C_, Z_ = (1, 0, 1), (0, 1, 2), (-1, 0, 4), (0, -1, 8)
    env.pending[0].q.extend([A_, B_, C_])
    env.pending[0].last = Z_
    # +1: the last executed key is held one more frame (queue grows at the front), no extra game frame
    kp.step = lambda: (setattr(kp, "K", kp.K + 1), 1)[1]
    assert env._k_steps(f) is None
    assert list(env.pending[0].q) == [Z_, A_, B_, C_] and not env.sock.sent
    # -1: one extra game frame now, executing the oldest pending key; nothing dropped
    kp.step = lambda: (setattr(kp, "K", kp.K - 1), -1)[1]
    g = env._k_steps(f)
    assert g is not None and g.seq == 11 and env.current is g and env.steps == 1
    assert list(env.pending[0].q) == [A_, B_, C_] and env.pending[0].last == Z_
    assert len(env.sock.sent) == 1 and env._extra_rewards == [0.5]
    assert env.k_changes == [2, 0]
