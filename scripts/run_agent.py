"""V14 game client. A command uses the previous observation's sequence number."""
import argparse
import collections
import dataclasses
import json
import math
import queue
import select
import socket
import sys
import threading
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from soku_ai import protocol as w
from soku_ai.env import Delay, HOLD_DURATIONS, InputDelay, Macro, air_combo_lock, is_true_round_start
from soku_ai.rewards import Detector
from soku_ai.telemetry import Metrics


def rule(t, face):
    phase = t % 180
    if phase in (42, 116):
        return 0, 2, 1 if phase == 42 else 2
    if phase < 35:
        return (5 if face == 1 else 4), 0, 0
    if 55 <= phase < 85:
        return (4 if face == 1 else 5), 0, 0
    return 0, (2 if phase % 20 == 0 else 0), 0


def policy_bc(checkpoint, elo, style, temperature=None, btn_temperature=None, greedy=False, use_macro=True,
              aggression=1.0, btn_floor=None, guard_gate=None, far_a_floor=None):
    """V14 client: never convert a foreign actor or silently load an earlier policy."""
    import torch
    from soku_ai.predict_v14 import is_v14, make_predictor_v14
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not is_v14(ck):
        raise ValueError("V14 client requires a V14 checkpoint; frozen V13 opponents belong in the arena")
    from soku_ai.tables_v14 import checkpoint_variant
    expected = checkpoint_variant(ck["config"])
    predict = make_predictor_v14(ck, temperature=temperature, greedy=greedy)
    if predict.feature_variant != expected:
        raise ValueError("loaded V14 predictor feature_variant mismatch")
    return predict


class _InterruptibleReader:
    """Let Windows dispatch Ctrl+C even during a long wait in character select."""
    def __init__(self, sock):
        self.sock = sock

    def recv(self, size):
        # Poll *before each recv*, not around a whole frame: partial wire
        # headers/bodies must survive an arbitrarily long pause.
        while not select.select([self.sock], [], [], 0.25)[0]:
            pass
        return self.sock.recv(size)


def _rollback_class(action):
    # Group visual state families, not individual poses in a guard/hit string.
    if 50 <= action <= 96 or 100 <= action <= 114:
        return "hit"
    if 97 <= action <= 99:
        return "down"
    if action in (143, 145):
        return "crush"
    if 150 <= action <= 166:
        return "guard"
    if 180 <= action <= 181 or 197 <= action <= 199:
        return "tech"
    if 220 <= action <= 226:
        return "be"
    if action >= 300:
        return action // 100
    return "move" if 200 <= action < 300 else "neutral"


def _reconcile_silent_hold(macro, prev_view, frame, side):
    """Only reconcile Direct holds here. The ordinary fair-view maybe_interrupt
    below handles both reflex predicates once, with synchronized K and ext.
    """
    if not macro.q or macro._in_motion or prev_view is None:
        return
    old, cur = prev_view.players[side], frame.players[side]
    if old.face != cur.face or _rollback_class(old.action) != _rollback_class(cur.action):
        macro.q.clear()
        macro._hold_face = None


def _terminal(f):
    return max(f.p1_wins, f.p2_wins) >= 2


def _round(f):
    return f.current_round, f.p1_wins, f.p2_wins


def _effective_side(f, default_side):
    """Map netplay scenes (13=BattleServer P1, 14=BattleClient P2) automatically."""
    if f.scene_id == 13:
        return 0
    if f.scene_id == 14:
        return 1
    return default_side


class SideEcho:
    """Which fighter do the inputs we send actually drive?

    The netplay scene id does not settle it. With lobby / relay hosting the local game can run the
    BattleServer scene (13) while the local player is P2; an agent that trusts the scene then reads the
    match from the opponent's seat and picks the opponent's model. The executed inputs both fighters report
    do settle it: ours come back on one side, a fixed few frames late, and nowhere else.
    """
    WINDOW = 90           # simulated frames compared
    LAGS = range(1, 10)   # frames between sending an input and seeing it executed
    EVERY = 15            # frames between verdicts

    def __init__(self):
        self.sent = collections.deque(maxlen=self.WINDOW)
        self.seen = collections.deque(maxlen=self.WINDOW)
        self.t = 0

    def push(self, sent):
        """The input sent in reply to the frame given to the last feed()."""
        self.sent.append(tuple(sent)[:3])

    def feed(self, f):
        """Record this frame's executed inputs; return the echoing side once the evidence is one-sided."""
        self.seen.append(tuple((p.kx, p.ky, p.buttons) for p in f.players))
        self.t += 1
        if self.t % self.EVERY or len(self.seen) < self.WINDOW or len(self.sent) < self.WINDOW:
            return None
        sent, seen = list(self.sent), list(self.seen)
        # A quiet stretch (few inputs, or one held input) echoes on both sides by coincidence.
        if sum(v != (0, 0, 0) for v in sent) < 20 or sum(a != b for a, b in zip(sent, sent[1:])) < 4:
            return None
        best = [0.0, 0.0]
        for lag in self.LAGS:
            # Both hold the last WINDOW entries and seen is one frame ahead (this frame's reply is not sent
            # yet): seen[k] and sent[k + 1] belong to the same frame, so the input from `lag` frames earlier
            # is sent[k + 1 - lag].
            pairs = [(seen[k], sent[k + 1 - lag]) for k in range(lag - 1, len(seen))]
            for side in (0, 1):
                best[side] = max(best[side], sum(e[side] == v for e, v in pairs) / len(pairs))
        lead = 0 if best[0] >= best[1] else 1
        return lead if best[lead] >= .85 and best[lead] - best[1 - lead] >= .3 else None


def _controllable_frame(f):
    """Never emit inputs while spectating (15) or watching a replay (sub_mode=2)."""
    return f.sub_mode != 2 and f.scene_id != 15


def _net_stall_tick(f):
    """A netplay scene tick in which the game did not simulate a frame.

    giuroll (rollback netcode) parks BattleManager.matchState at 4 for every scene tick it spends
    waiting for the remote side or re-syncing clocks (`pause()` in its main hook). The native game
    never uses state 4 (0 fade-in, 1 round call, 2 fight, 3 KO, 5 match end: 0 of 24M corpus frames),
    so such a packet is the previous world again, not a new game frame. Stepping the policy on it
    burns hold / motion ticks the game never executes, and the 4 -> 2 return used to look like a
    round start and wiped the recurrent state: with frequent stalls the agent re-decided from
    scratch every frame (2026-12-09 netplay: 40 key changes/s, no blocks, motions broken)."""
    return f.scene_id in (13, 14) and int(f.match_state) == 4


DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "data" / "live_agent"
LOG_DIR = None   # set by main(); library / test use stays silent on disk


class _AsyncConsoleLogger:
    """Non-blocking daemon writer for periodic 60Hz status lines (P1-3: zero synchronous flush=True stalls)."""

    def __init__(self, maxsize: int = 256):
        self._q: queue.Queue[str] = queue.Queue(maxsize=maxsize)
        self._started = False
        self._lock = threading.Lock()

    def _ensure_started(self):
        if not self._started:
            with self._lock:
                if not self._started:
                    t = threading.Thread(target=self._run, name="soku-async-log", daemon=True)
                    t.start()
                    self._started = True

    def _run(self):
        while True:
            msg = self._q.get()
            try:
                sys.stdout.write(msg + "\n")
            except OSError:
                pass

    def emit(self, msg: str):
        self._ensure_started()
        try:
            self._q.put_nowait(msg)
        except queue.Full:
            pass


_ASYNC_LOG = _AsyncConsoleLogger()


def _say(msg):
    """Console line that is also appended to data/live_agent/agent.log (the console keeps ~30 lines)."""
    print(msg, flush=True)
    if LOG_DIR is None:
        return
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (LOG_DIR / "agent.log").open("a", encoding="utf8") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


class MatchDiag:
    """Per-match timing / integrity counters, so a bad live session can be diagnosed afterwards."""

    def __init__(self):
        self.packets = self.stalls = self.frames = 0
        self.resets = collections.Counter()
        self.decision_ms = []
        self.first = self.last = None
        self.tag = self.model = ""
        self.char = -1
        self.trace = []   # netplay only: (wall time, frame packet as received, input in effect)
        self.side_fixes = 0   # times the input echo contradicted the side implied by the scene
        self.net_pauses = 0   # netplay waits > 0.5 s with a continuous game clock (kept the state, no reset)
        self.v13_confirmed = 0  # v13 decisions made from the confirmed history (netplay with the kind-7 bridge)
        # netplay block of the extension packets (protocol.ExtNet), one sample per simulated frame
        self.net_frames = 0
        self.net_hist = {k: collections.Counter() for k in ("delay", "spec", "rb_depth", "rb_per_frame", "stall_run")}
        self.net_giuroll = self.net_host = None
        self.net_rollbacks = self.net_stall_ticks = 0

    def observe_net(self, ext):
        n = getattr(ext, "net", None) if ext is not None else None
        if n is None:
            return
        self.net_frames += 1
        self.net_giuroll, self.net_host = int(n.giuroll), int(n.is_host)
        h = self.net_hist
        h["delay"][int(n.local_delay)] += 1
        h["spec"][int(n.spec_frames)] += 1
        h["rb_per_frame"][int(n.rollbacks)] += 1
        if n.rollbacks:
            h["rb_depth"][int(n.rollback_depth)] += 1
        if n.stall_ticks:
            h["stall_run"][int(n.stall_ticks)] += 1
        self.net_rollbacks += int(n.rollbacks)
        self.net_stall_ticks += int(n.stall_ticks)

    def net_summary(self):
        """Per-match summary of the netplay block (None: no block seen, e.g. a local game or an older bridge).
        Histograms are {value: frames}; rb_depth counts frames with a rollback by their deepest one."""
        if not self.net_frames:
            return None

        def stats(c):
            tot = sum(c.values())
            if not tot:
                return None
            vals = sorted(c.elements())
            return dict(mean=round(sum(vals) / tot, 3), p50=vals[tot // 2], p95=vals[min(tot - 1, int(.95 * tot))],
                        max=vals[-1])

        return dict(
            frames=self.net_frames, giuroll=self.net_giuroll, is_host=self.net_host,
            rollbacks=self.net_rollbacks, rollback_frames=sum(v for k, v in self.net_hist["rb_per_frame"].items() if k),
            stall_ticks=self.net_stall_ticks,
            delay=stats(self.net_hist["delay"]), spec=stats(self.net_hist["spec"]),
            rb_depth=stats(self.net_hist["rb_depth"]),
            hist={k: {str(a): b for a, b in sorted(v.items())} for k, v in self.net_hist.items()},
        )

    def observe(self, f, now, sent):
        """Keep what the agent was shown in a netplay match (giuroll predictions included), so it can be
        compared offline with the replay, which holds what really happened."""
        if LOG_DIR is None or f.scene_id not in (13, 14):
            return
        try:
            self.trace.append((now, w.encode(f), tuple(sent) if sent is not None else (0, 0, 0)))
        except (ValueError, TypeError):
            pass

    def dump_trace(self):
        if not self.trace or LOG_DIR is None:
            return
        try:
            import numpy as np
            out = LOG_DIR / "observed"
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out / f"{time.strftime('%Y%m%d_%H%M%S')}_{self.tag}_c{self.char}.npz",
                blob=np.frombuffer(b"".join(p for _, p, _ in self.trace), np.uint8),
                size=np.array([len(p) for _, p, _ in self.trace], np.int32),
                t=np.array([t for t, _, _ in self.trace], np.float64),
                sent=np.array([s[:3] for _, _, s in self.trace], np.int16),
            )
        except (OSError, ValueError) as exc:
            print(f"[trace] not saved: {exc!r}", flush=True)
        self.trace = []

    def packet(self, now):
        self.packets += 1
        self.first = now if self.first is None else self.first
        self.last = now

    def summary(self, f):
        if not self.frames:
            return None
        d = sorted(self.decision_ms)
        pick = lambda q: d[min(len(d) - 1, int(q * len(d)))] if d else 0.0
        wall = max((self.last or 0) - (self.first or 0), 1e-6)
        return dict(
            time=time.strftime("%Y-%m-%d %H:%M:%S"), tag=self.tag, char=self.char, model=self.model,
            score=[int(f.p1_wins), int(f.p2_wins)] if f is not None else None,
            frames=self.frames, stall_ticks=self.stalls, stall_share=round(self.stalls / max(1, self.packets), 4),
            packet_hz=round(self.packets / wall, 1), frame_hz=round(self.frames / wall, 1),
            side_fixes=self.side_fixes, v13_confirmed=self.v13_confirmed,
            resets=dict(self.resets), net_pauses=self.net_pauses, decision_ms_p50=round(pick(.5), 2), decision_ms_p99=round(pick(.99), 2),
            decision_ms_max=round(d[-1], 1) if d else 0.0, slow_decisions=sum(x > 12.0 for x in d),
            net=self.net_summary(),
        )


# v13 training lags never exceed the delay process's history cap (delay_v13: 9 frames); online, a confirmed
# opponent older than that (a network stall) is not shown to the model: the speculative view is used instead.
V13_NET_LAG_CAP = 9


def confirmed_view(f, side, old):
    """The actor-side view of `f` with the opponent (and his objects) from the confirmed frame `old`, composed like
    env.Delay.push composes the delayed view (own part current, opponent hp/spirit current, no opponent inputs)."""
    p = list(f.players)
    p[1 - side] = dataclasses.replace(old.players[1 - side], hp=f.players[1 - side].hp,
                                      spirit=f.players[1 - side].spirit, cards=(65535,) * 5,
                                      kx=0, ky=0, buttons=0, flight=0, sub=0)
    objects = tuple(o for o in f.objects if o.owner == side) + tuple(o for o in old.objects if o.owner != side)
    return dataclasses.replace(f, players=tuple(p), objects=objects)

class DecidedQueue:
    """Right-padded pending-decision queue synchronized with match/round start, replace_last, and K/own_lag changes.

    Maintains the exact K world keys decided but not yet executed (oldest first), matching env.InputDelay:
      - At match/round start: initialized to K neutral (0, 0, 0) entries (right-padded, never left-aligned).
      - On replace_last (giuroll repeating frame F): rollback_last() restores the pre-F queue before re-deciding.
      - On K change (sync_k): shrink drops oldest executed keys; grow prepends last_executed (giuroll semantics).
    """

    NEUTRAL = (0, 0, 0)
    MAX_K = 8

    def __init__(self, k: int = 0):
        k = min(max(int(k), 0), self.MAX_K)
        self.q = collections.deque([self.NEUTRAL] * k)
        self.last_executed = self.NEUTRAL
        self._snap = None

    def __len__(self):
        return len(self.q)

    def pending(self) -> tuple:
        return tuple(self.q)

    def sync_k(self, new_k: int):
        new_k = min(max(int(new_k), 0), self.MAX_K)
        d = new_k - len(self.q)
        if d > 0:
            self.q.extendleft([self.last_executed] * d)
        elif d < 0:
            for _ in range(-d):
                self.last_executed = self.q.popleft()

    def rollback_last(self):
        if self._snap is not None:
            q_prev, last_prev = self._snap
            self.q = collections.deque(q_prev)
            self.last_executed = last_prev
            self._snap = None

    def clone_state(self):
        return (tuple(self.q), self.last_executed, self._snap)

    def restore_state(self, state):
        q_prev, last_prev, snap_prev = state
        self.q = collections.deque(q_prev)
        self.last_executed = last_prev
        self._snap = snap_prev

    def push(self, key):
        key = tuple(key)[:3]
        self._snap = (tuple(self.q), self.last_executed)
        if self.q:
            self.q.append(key)
            self.last_executed = self.q.popleft()
        else:
            self.last_executed = key


class Agent:
    def __init__(self, args, router=None, predict=None):
        self.args = args
        self.router = router
        self.predict = predict
        self.total = 0  # --frames bounds the invocation, including reconnects.
        self.net_side = {}  # netplay scene id -> side our inputs were seen to drive (kept for rematches)
        self.cur_ext = None  # protocol.Ext of the last frame (--ext: the bridge sends one after every frame)
        # netplay: the confirmed snapshots (kind 7) the bridge sends after the frame packets, by frame number
        self.confirmed = w.ConfirmedHistory() if hasattr(w, "ConfirmedHistory") else None

    def read_frame(self, reader):
        if getattr(self.args, "ext", False):
            if self.confirmed is not None:
                f, self.cur_ext = w.frame_ext(reader, history=self.confirmed)
            else:
                f, self.cur_ext = w.frame_ext(reader)
            return f
        return w.frame(reader)

    def v13_netplay_view(self, last_time, seg_start=None, *, clamp_stall: bool = False):
        """v13/v14 online view from the confirmed history (docs/v13_delay_netplay_proposal.md 4.1): with F = this
        packet's frame number and C = giuroll's confirmed frame, the opponent (+ his objects) comes from the confirmed
        snapshot of F - L, L = max(F - C, 2), self from the newest frame.
        When `clamp_stall=True` (V14 P1-4), stalls with `F - snap.frame > V13_NET_LAG_CAP` clamp lag to
        `V13_NET_LAG_CAP` instead of dropping `nv` to None (preventing discontinuous K / lag jumps)."""
        e, hist = self.cur_ext, self.confirmed
        if e is None or e.net is None or hist is None or hist.confirmed is None:
            return None
        F = int(e.time)
        L = max(F - int(hist.confirmed), 2)
        snap = hist.get(F - L) or hist.at_most(F - L)
        if snap is None or (seg_start is not None and snap.frame < seg_start):
            return None           # nothing confirmed yet / still the previous round: the old path (opponent unknown)
        raw_lag = F - int(snap.frame)
        if raw_lag > V13_NET_LAG_CAP:
            if not clamp_stall:
                return None       # v13 default: a stall older than training cap falls back to speculative path
            lag_eff = V13_NET_LAG_CAP
        else:
            lag_eff = raw_lag
        # a truncated snapshot (objects cut to fit) keeps the opponent's fighter state but no object list
        opp = (snap.state, None if snap.truncated else snap.ext)
        # the confirmed frame before it (same round): its opponent vy is the vertical extrapolation's gravity term
        prev = hist.get(int(snap.frame) - 1)
        opp_prev = prev.state if prev is not None and (seg_start is None or prev.frame >= seg_start) else None
        rb_depth = int(e.net.rollback_depth) if int(e.net.rollbacks) > 0 else 0
        return dict(
            opp=opp,
            opp_frame=int(snap.frame),
            lag=lag_eff,
            raw_lag=raw_lag,
            k=int(e.net.local_delay),
            replace=(last_time == F),
            opp_prev=opp_prev,
            rb_depth=rb_depth,
        )

    def finished(self):
        return bool(self.args.frames and self.total >= self.args.frames)

    def play_connection(self, sock):
        a = self.args
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if a.loop:
            _say(f"[loop] connected to bridge on port {getattr(a, 'port', 17023)}; waiting for battle...")
        reader = _InterruptibleReader(sock) if a.loop else sock
        if a.native_lockstep:
            sock.sendall(b"RL3!")
        mode, side = w.handshake(reader, bool(getattr(a, "ext", False)))
        if mode not in (1, 2, 3):
            raise RuntimeError("control refused; select a controllable match and enable agent_control")
        if mode == 2:
            sock.sendall(w.packet(4, 0, b"\x01"))
        f = self.read_frame(reader)
        while True:
            # GUI continues publishing victory frames, then goes quiet in the
            # menus. There is no second Hello or reset command on this socket.
            if not (a.loop and (_terminal(f) or not _controllable_frame(f))):
                self.play_match(sock, reader, mode, side, f)
            if self.finished() or not a.loop or mode != 1:
                return
            f = self.read_frame(reader)
            while _terminal(f) or not _controllable_frame(f):
                f = self.read_frame(reader)

    def play_match(self, sock, reader, mode, side, f):
        a = self.args
        predict = self.predict
        prev = None
        prev_side = None
        prev_view = None
        prev_ext_player = None
        v14_kn = None
        h = None
        prev_wall = None
        prev_time = None   # game frame counter (ext time) of the previous frame
        sent = None
        echo = SideEcho()
        metrics = Metrics()
        start = time.perf_counter()
        t = nonzero = matched = max_hp_loss = 0
        actions = set()
        diag = MatchDiag()
        last_seq = None   # wire seq of the previous packet (stall ticks included)
        vseq = 0          # contiguous numbering of the simulated frames the policy actually sees
        rb_ring = collections.OrderedDict()  # P1-4: frame_time -> pre-frame (h, macro, prev_view, prev_ext, pad, decided)
        last_confirmed_fed = -1
        while not _terminal(f) and not self.finished():
            if not _controllable_frame(f):
                if a.loop and mode == 1:
                    break
                prev, prev_view, prev_wall, last_seq, prev_time = None, None, None, None, None
                f = self.read_frame(reader)
                continue
            now = time.perf_counter()
            diag.packet(now)
            if _net_stall_tick(f):
                # Not a game frame: keep every clock (policy, hold/motion queue, delay line, detector)
                # where it is and re-arm the same input, which is what the next simulated frame reads.
                diag.stalls += 1
                diag.observe(f, now, sent)
                if sent is not None:
                    sock.sendall(w.packet(3, f.seq, w.INPUT.pack(*sent)))
                last_seq = f.seq
                prev_wall = time.perf_counter()
                f = self.read_frame(reader)
                continue
            diag.observe_net(self.cur_ext)
            cur_side = _effective_side(f, side)
            if f.scene_id in (13, 14):
                cur_side = self.net_side.get(f.scene_id, cur_side)
                driven = echo.feed(f)
                if driven is not None and driven != cur_side:
                    _say(f"[side] scene {f.scene_id} implied P{cur_side + 1}, but our inputs drive P{driven + 1}: "
                         f"playing as P{driven + 1} from here on")
                    self.net_side[f.scene_id] = cur_side = driven
                    diag.side_fixes += 1
                    echo = SideEcho()
            player = f.players[cur_side]
            side_changed = prev_side is not None and cur_side != prev_side
            scene_changed = prev is not None and prev.scene_id != f.scene_id
            reroute = self.router is not None and (
                prev is None
                or side_changed
                or scene_changed
                or prev.players[cur_side].character != player.character
            )
            if reroute:
                predict, info = self.router.resolve(player.character)
                sent = None
                kind = "SPECIALIST" if info.is_specialist else "FALLBACK"
                tag = f"{'NET' if f.scene_id in (13, 14) else 'LOCAL'}-P{cur_side+1}"
                gates = ""
                if any((info.btn_floor, info.guard_gate, info.far_a_floor)):
                    gates = f" fl={info.btn_floor:.2f} gg={info.guard_gate:.2f} farA={info.far_a_floor:.2f}"
                diag.tag, diag.char, diag.model = tag, int(info.char_id), info.checkpoint.name
                _say(
                    f"[router] {tag} side={cur_side} char={info.char_id}({info.char_name}) -> "
                    f"{kind} {info.checkpoint.name} (tier={info.tier} "
                    f"T={info.temperature:.2f}/{info.btn_temperature:.2f}{gates})"
                )

            # P0 #3 + P2 #11: reset on true round start (never mid-KO ms==3!), rematch/pause (>0.5s),
            # match_state regression, seq gap, scene/side change, or character reroute.
            wall_gap = prev_wall is not None and (now - prev_wall) > 0.5
            cur_time = int(self.cur_ext.time) if self.cur_ext is not None else None
            if (wall_gap and f.scene_id in (13, 14) and prev is not None and prev_time is not None
                    and cur_time is not None and 0 <= cur_time - prev_time <= 1):
                # a netplay stall (giuroll waiting for the peer, the bridge silent): the game clock went on from
                # where it was, so this is the same round - keep the GRU state, delay line, macro and history
                wall_gap = False
                diag.net_pauses += 1
            ms_regress = prev is not None and int(f.match_state) < int(prev.match_state)
            round_reset = (
                is_true_round_start(prev, f)
                or (
                    prev is not None
                    and int(prev.match_state) == 0
                    and int(f.match_state) == 0
                    and _round(prev) != _round(f)
                )
            )
            seq_gap = prev is not None and last_seq is not None and last_seq + 1 != f.seq
            reasons = [name for name, hit in (
                ("start", prev is None), ("reroute", reroute), ("side", side_changed), ("scene", scene_changed),
                ("round", round_reset), ("seq_gap", seq_gap), ("wall_gap", wall_gap), ("ms_regress", ms_regress),
            ) if hit]
            need_reset = bool(reasons)
            # The policy side sees a gap-free frame counter even when stall ticks used up wire seqs.
            vseq = f.seq if need_reset else vseq + 1
            wire_seq, last_seq = f.seq, f.seq
            if f.seq != vseq:
                f = dataclasses.replace(f, seq=vseq)
            if need_reset:
                diag.resets[reasons[0]] += 1
                expose_opp_cards = bool(getattr(predict, "expose_opp_cards", False))
                hold_durations = getattr(predict, "hold_durations", HOLD_DURATIONS)
                interruptible = bool(getattr(predict, "interruptible", False))
                v8_mode = bool(getattr(predict, "v8_mode", False))
                delay_kw = {"expose_opp_cards": True} if expose_opp_cards else {}
                net_delay = getattr(a, "netplay_delay", 0)
                # v13 was trained only with an observation delay of 2..4+ frames (env.Delay(4, min 2)); online it keeps
                # its checkpoint delay instead of --netplay-delay (0), which would show it lag-0 opponents it never saw
                v13 = getattr(predict, "feature_version", 0) >= 13
                if f.scene_id in (13, 14) and net_delay >= 0 and not v13:
                    delay = Delay(net_delay, cur_side, min_delay=net_delay, **delay_kw)
                else:
                    d_cap, d_min = getattr(predict, "delay", 14), getattr(predict, "delay_min", None)
                    if v13 and d_cap > 4:
                        # delay-8 checkpoints store the history cap (9); their training lags are the walk/net mix,
                        # mostly 2-4. A plain random walk over [2, 9] would over-lag local games (and the netplay
                        # fallback before confirmed frames arrive), so use the v13.2 walk (4, min 2) here.
                        d_cap, d_min = 4, 2
                    delay = Delay(d_cap, cur_side, min_delay=d_min, **delay_kw)
                v14_any = getattr(predict, "feature_version", 0) >= 14
                macro = Macro(
                    hold_durations=hold_durations,
                    interruptible=interruptible,
                    v8_mode=v8_mode and not v14_any,
                    v14_mode=v14_any,
                )
                # A model trained for netplay expects its inputs to land `input_delay` frames after it decides
                # them. Online the netcode already delays them by --net-input-lag frames, so only the rest is
                # added here; offline (no netcode) the agent adds all of it. Older models have input_delay 0.
                model_lag = int(getattr(predict, "input_delay", 0) or 0)
                own_lag = max(0, model_lag - getattr(a, "net_input_lag", 2)) if f.scene_id in (13, 14) else model_lag
                pad = InputDelay(own_lag)
                # Right-padded pending-decision queue matching env.InputDelay; synced on replace_last & K/own_lag.
                v13_any = getattr(predict, "feature_version", 0) >= 13
                init_k = min(max(model_lag, own_lag), DecidedQueue.MAX_K)
                decided = DecidedQueue(init_k) if (model_lag or v13_any) else None
                last_time = None
                seg_start = int(self.cur_ext.time) if self.cur_ext is not None else None
                det = Detector(cur_side)
                new_match_score = (
                    int(f.p1_wins) == 0
                    and int(f.p2_wins) == 0
                    and int(getattr(f, "current_round", 0)) == 0
                )
                had_round_progress = prev is not None and (
                    int(prev.p1_wins) > 0
                    or int(prev.p2_wins) > 0
                    or int(getattr(prev, "current_round", 0)) > 0
                )
                hard_match_reset = (
                    any(r in reasons for r in ("start", "reroute", "side", "scene"))
                    or (new_match_score and had_round_progress)
                )
                if v14_any and not hard_match_reset and isinstance(h, tuple) and len(h) == 2:
                    # V14: reset h_fast at round boundary, preserve match-persistent h_slow across rounds.
                    h = (None, h[1])
                else:
                    h = None
                reset_match_flag = bool(hard_match_reset)
                rb_ring.clear()
                last_confirmed_fed = -1
                prev_view = None
                prev_ext_player = None
            else:
                reset_match_flag = False
                metrics.add(det.update(prev, f))

            if a.verify_live:
                if mode not in (1, 3) or f.scene_id not in (5, 13, 14) or f.sub_mode == 2:
                    raise RuntimeError("not in a controllable match")
                if f.scene_id == 5 and cur_side != side:
                    raise RuntimeError("local side mismatch")
                # Router checks specialist metadata before constructing a predictor;
                # a universal fallback's training character does not constrain it.
                expected = predict.character if predict and self.router is None else None
                if expected is not None and player.character != expected:
                    raise RuntimeError(f"P{cur_side+1} character {player.character} does not match checkpoint {expected}")
                if sent is not None and any(sent):
                    nonzero += 1
                    matched += int(sent == (player.kx, player.ky, player.buttons))
                actions.add(player.action)
                max_hp_loss = max(max_hp_loss, *(10000 - p.hp for p in f.players))

            # The packet that goes with the delayed view (opponent part as old as the opponent in it).
            view = delay.push(f, self.cur_ext)
            v13_live = bool(predict) and getattr(predict, "feature_version", 0) >= 13
            v14_live = bool(predict) and getattr(predict, "feature_version", 0) >= 14
            nv = (
                self.v13_netplay_view(last_time, seg_start, clamp_stall=v14_live)
                if (v13_live and f.scene_id in (13, 14))
                else None
            )

            # Collect newly confirmed Kind-7 snapshots for V14 confirmed-only profile & public card tracking (P1-4).
            new_confirmed = ()
            if v14_live and self.cur_ext is not None and getattr(self.cur_ext, "confirmed", None):
                cands = [
                    cf for cf in self.cur_ext.confirmed
                    if (seg_start is None or int(cf.frame) >= seg_start) and int(cf.frame) > last_confirmed_fed
                ]
                if cands:
                    cands.sort(key=lambda cf: int(cf.frame))
                    last_confirmed_fed = int(cands[-1].frame)
                    new_confirmed = tuple(cands)

            # P1-4: Rewind state ring-buffer on replace_last / explicit frame rewind / silent multi-frame rollback.
            rb_depth_live = int(nv["rb_depth"]) if nv is not None else 0
            is_frame_rewind = bool(
                v14_live
                and cur_time is not None
                and last_time is not None
                and cur_time <= last_time
            )
            rewound_from_ring = False
            if v14_live and cur_time is not None:
                if (nv is not None and nv["replace"]) or is_frame_rewind:
                    snap_pre = rb_ring.get(cur_time)
                    if snap_pre is None:
                        # Pick closest saved checkpoint >= cur_time if exact key evicted
                        for k_t in sorted(rb_ring.keys()):
                            if k_t >= cur_time:
                                snap_pre = rb_ring[k_t]
                                break
                    if snap_pre is not None:
                        h, macro_st, prev_view, prev_ext_player, pad_st, dec_st = snap_pre
                        macro.restore_state(macro_st)
                        pad.restore_state(pad_st)
                        if decided is not None and dec_st is not None:
                            decided.restore_state(dec_st)
                        rewound_from_ring = True
                    # Drop checkpoints strictly newer than cur_time
                    for k_t in [k_t for k_t in rb_ring.keys() if k_t > cur_time]:
                        del rb_ring[k_t]
                elif rb_depth_live >= 1 and rb_ring:
                    # Silent giuroll multi-frame rollback (F > last_time, rb_depth >= 1):
                    # Rewind GRU only; a silent correction is not itself a hold interrupt.
                    target_t = cur_time - rb_depth_live
                    best_k = None
                    for k_t in rb_ring.keys():
                        if k_t <= target_t:
                            best_k = k_t
                    if best_k is None:
                        best_k = next(iter(rb_ring.keys()))
                    h = rb_ring[best_k][0]
                    _reconcile_silent_hold(macro, prev_view, f, cur_side)

            # Save pre-frame checkpoint in ring buffer (16-frame capacity) BEFORE mutating decided/macro/pad/h.
            if v14_live and cur_time is not None:
                rb_ring[cur_time] = (
                    h,
                    macro.clone_state(),
                    prev_view,
                    prev_ext_player,
                    pad.clone_state(),
                    decided.clone_state() if decided is not None else None,
                )
                rb_ring.move_to_end(cur_time)
                while len(rb_ring) > 16:
                    rb_ring.popitem(last=False)

            # Sync right-padded decided queue on replace_last and dynamic K / own_lag before interrupts & predict.
            if v13_live and nv is not None:
                k_eff = min(max(int(nv["k"]) + own_lag, 0), DecidedQueue.MAX_K)
                if decided is not None:
                    if nv["replace"] and not rewound_from_ring:
                        decided.rollback_last()
                    decided.sync_k(k_eff)
            elif v13_live:
                if v14_live and self.cur_ext is not None and getattr(self.cur_ext, "net", None) is not None:
                    k_eff = min(max(int(self.cur_ext.net.local_delay) + own_lag, 0), DecidedQueue.MAX_K)
                else:
                    k_eff = min(max(int(getattr(predict, "input_delay", 0) or 0), own_lag), DecidedQueue.MAX_K)
                if decided is not None:
                    decided.sync_k(k_eff)
            else:
                k_eff = model_lag
            # the reflex interrupt reads the same opponent the model sees: online the confirmed snapshot (not the
            # speculative frames giuroll may still roll back), locally the delayed view
            iview = confirmed_view(f, cur_side, nv["opp"][0]) if nv is not None else view
            cur_ext_player = self.cur_ext.players[cur_side] if self.cur_ext is not None else None
            if v14_live:
                if v14_kn is None:
                    from soku_ai.game_knowledge import knowledge
                    v14_kn = knowledge()
                macro.maybe_interrupt(
                    prev_view, iview, cur_side,
                    ext_prev=prev_ext_player, ext_cur=cur_ext_player, K=k_eff, kn=v14_kn,
                )
            else:
                macro.maybe_interrupt(prev_view, iview, cur_side)
                if getattr(predict, "air_frame_control", False):
                    # v13 trained with air-combo frame control: the same predicate on the fair view the model observes
                    # (netplay: the confirmed opponent snapshot; locally the delayed view)
                    macro.set_frame_control(air_combo_lock(iview, cur_side))
            use_defer = predict is not None and getattr(predict, "feature_version", 0) in (5, 7)
            if v13_live:
                if nv is not None:
                    # netplay with confirmed snapshots: opponent from frame F - L of the confirmed history, K =
                    # giuroll's local delay (+ own_lag) this frame, a repeated frame number replaces the newest entry
                    v14_kw = {}
                    if v14_live:
                        v14_kw = dict(
                            reset_match=reset_match_flag,
                            opp_frame=nv["opp_frame"],
                            confirmed_frames=new_confirmed,
                            rollback_depth=rb_depth_live,
                            rewind_to=(cur_time if (is_frame_rewind and cur_time < last_time) else None),
                        )
                    act, h = predict(f, cur_side, h, ext=self.cur_ext,
                                     pending=decided.pending() if decided is not None else (),
                                     lag=nv["lag"], k=k_eff, opp=nv["opp"], replace_last=nv["replace"],
                                     **({"opp_prev": nv["opp_prev"]} if nv["opp_prev"] is not None else {}),
                                     **v14_kw)
                    diag.v13_confirmed += 1
                else:
                    # v13/v14 applies the observation delay itself: true frame + packet, the delay's lag and fill state
                    v14_kw = {}
                    if v14_live:
                        v14_kw = dict(
                            reset_match=reset_match_flag,
                            confirmed_frames=new_confirmed,
                            rewind_to=(cur_time if (is_frame_rewind and cur_time < last_time) else None),
                        )
                    act, h = predict(f, cur_side, h, ext=self.cur_ext,
                                     pending=decided.pending() if (decided is not None and k_eff) else None,
                                     lag=delay.lag, ready=len(delay.history) > delay.lag,
                                     **v14_kw)
                last_time = int(self.cur_ext.time) if self.cur_ext is not None else None
            elif predict and getattr(predict, "feature_version", 0) >= 12:
                act, h = predict(view, cur_side, h, ext=delay.view_ext,
                                 pending=decided.pending() if decided is not None else None)
            elif predict:
                act, h = predict(view, cur_side, h, defer_hist=True) if use_defer else predict(view, cur_side, h)
            else:
                act = rule(t, player.face)
            key = macro.tick(act, player.face)
            if decided is not None:
                decided.push(key)
            prev_ext_player = cur_ext_player
            sent = pad.push(key)
            if use_defer and h is not None:
                h[1].update_world(sent, player.face)
            sock.sendall(w.packet(3, wire_seq, w.INPUT.pack(*sent)))
            echo.push(sent)
            diag.observe(f, now, sent)
            t += 1
            self.total += 1
            diag.frames += 1
            diag.decision_ms.append((time.perf_counter() - now) * 1000)
            if t % 60 == 0 or self.finished():
                _ASYNC_LOG.emit(
                    f"{a.policy} frame={wire_seq} side=P{cur_side+1} fps={t/max(now-start,.001):.1f} "
                    f"decision_ms={diag.decision_ms[-1]:.2f} stall_ticks={diag.stalls} "
                    f"resets={sum(diag.resets.values())} "
                    f"x={player.x:.1f} action={player.action} executed={(player.kx,player.ky,player.buttons)} "
                    f"{metrics.report()}"
                )
            if self.finished():
                if mode == 3:
                    # Last input already released the barrier. Close on its successor.
                    last = self.read_frame(reader)
                    if not _terminal(last):
                        sock.sendall(w.packet(4, last.seq, w.CONTROL.pack(2)))
                    sock.shutdown(socket.SHUT_WR)
                break
            prev_wall = time.perf_counter()
            prev_time = int(self.cur_ext.time) if self.cur_ext is not None else None
            prev, prev_side, prev_view, f = f, cur_side, iview, self.read_frame(reader)
        summary = diag.summary(f if f is not None else prev)
        diag.dump_trace()
        if summary:
            _say("[match] " + json.dumps(summary, ensure_ascii=False))
            if LOG_DIR is not None:
                try:
                    with (LOG_DIR / "matches.jsonl").open("a", encoding="utf8") as fh:
                        fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
                except OSError:
                    pass
        if a.verify_live:
            tag_side = 1 if prev_side is None else (prev_side + 1)
            print(
                f"live P{tag_side} frames={t} nonneutral_next_frame_exact={matched}/{nonzero} "
                f"distinct_actions={len(actions)} max_hp_loss={max_hp_loss}",
                flush=True,
            )
            if matched < 5 or len(actions) < 2:
                raise RuntimeError("insufficient executed-input evidence")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=("rule", "bc", "ppo"), help="required unless using --model-dir (default: ppo)")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", help="one V14 checkpoint")
    source.add_argument("--model-dir", help="V14-only roster directory with optional manifest.json")
    p.add_argument("--elo", type=float, default=None, help="Elo conditioning (default: checkpoint infer_elo for v8, 2200 for legacy)")
    p.add_argument("--aggression", type=float, default=1.0, help="v4+ pressure condition (neutral: 1.0)")
    p.add_argument("--style", type=int, choices=range(16), default=0)
    p.add_argument("--temperature", type=float, help="direction sampling temperature")
    p.add_argument("--btn-temperature", type=float, help="button Bernoulli temperature (keep ~1.0 to preserve attack rate)")
    p.add_argument("--btn-floor", type=float, default=None, help="zero out A/B/C/D noise probabilities below this floor in [0,1)")
    p.add_argument("--guard-gate", type=float, default=None, help="suppress low-prob A/B/C/D flickers below threshold when holding back")
    p.add_argument("--far-a-floor", type=float, default=None, help="suppress low-prob A whiffs below threshold when |dx|>280px")
    p.add_argument("--net-input-lag", type=int, default=2,
                   help="frames of input delay the netcode adds in netplay scenes 13/14: giuroll's own setting "
                        "([Netplay] default_delay in giuroll.ini, 2 here, changed in a match with +/-). Measured: "
                        "an input is executed 3 frames after the frame it answers online, 1 offline. A model "
                        "trained with a larger input delay gets the difference added by the agent")
    p.add_argument("--netplay-delay", type=int, default=0, help="extra observation lag in netplay scenes 13/14 (0 avoids stacking on giuroll; -1 uses checkpoint delay)")
    p.add_argument("--ext", action="store_true",
                   help="ask the bridge for its extension packets (needs a soku_bridge.dll with SOKU_BRIDGE_EXT "
                        "support and the game started with SOKU_BRIDGE_EXT=1); use a V14 / OBJ_V3 bridge")
    p.add_argument("--use-macro", action=argparse.BooleanOptionalAction, default=True, help="enable motion/hold macros (default: on; pass --no-use-macro to disable)")
    p.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=None, help="eagerly load roster checkpoints before the 60Hz loop (default: on in unlimited --loop mode)")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--native-lockstep", action="store_true", help="send the disposable child's title-stage ready marker")
    p.add_argument("--port", type=int, default=17023)
    p.add_argument("--verify-live", action="store_true", help="require matching P1 character and non-neutral next-frame readback")
    p.add_argument("--frames", type=int, default=0, help="total input frames before exit (default: unlimited)")
    p.add_argument("--loop", action="store_true", help="wait for subsequent BO3s; reconnect if the bridge disconnects")
    p.add_argument("--log-dir", default=None, help="agent.log and per-match matches.jsonl go here "
                   "(default: data/live_agent for the unlimited --loop online agent, off otherwise; empty disables)")
    a = p.parse_args(argv)
    global LOG_DIR
    # Only the long-running online agent started from the command line logs by default; bounded runs
    # and programmatic main([...]) calls (tests, smoke checks) must name a directory.
    online = argv is None and a.loop and not a.frames
    LOG_DIR = Path(a.log_dir) if a.log_dir else (DEFAULT_LOG_DIR if a.log_dir is None and online else None)
    if not math.isfinite(a.aggression) or a.aggression <= 0:
        p.error("--aggression must be positive and finite")
    if not -1 <= a.netplay_delay <= 60:
        p.error("--netplay-delay must be in -1..60")
    for flag, val in (("--btn-floor", a.btn_floor), ("--guard-gate", a.guard_gate), ("--far-a-floor", a.far_a_floor)):
        if val is not None and (not math.isfinite(val) or not 0.0 <= val < 1.0):
            p.error(f"{flag} must be finite in [0, 1)")
    if a.model_dir is not None:
        if a.policy == "rule":
            p.error("--model-dir requires --policy ppo or bc")
        a.policy = a.policy or "ppo"
    elif a.policy is None:
        p.error("--policy is required unless using --model-dir")
    router = predict = None
    if a.policy != "rule":
        if any(v is not None and not v > 0 for v in (a.temperature, a.btn_temperature)):
            p.error("checkpoint and positive temperatures required")
        if a.model_dir is not None:
            from soku_ai.router import V14RosterRouter
            router = V14RosterRouter(
                a.model_dir,
                elo=a.elo,
                style=a.style,
                greedy=a.greedy,
                use_macro=a.use_macro,
                temperature=a.temperature,
                btn_temperature=a.btn_temperature,
                aggression=a.aggression,
                btn_floor=a.btn_floor,
                guard_gate=a.guard_gate,
                far_a_floor=a.far_a_floor,
            )
            should_prewarm = (a.prewarm is True) or (a.prewarm is None and a.loop and not a.frames)
            if should_prewarm and hasattr(router, "prewarm"):
                warmed = router.prewarm()
                print(f"[router] prewarmed {len(warmed)} slot(s): {warmed}", flush=True)
        elif a.checkpoint:
            gate_kw = {
                k: v
                for k, v in (
                    ("btn_floor", a.btn_floor),
                    ("guard_gate", a.guard_gate),
                    ("far_a_floor", a.far_a_floor),
                )
                if v is not None
            }
            predict = policy_bc(
                a.checkpoint,
                a.elo,
                a.style,
                a.temperature,
                a.btn_temperature,
                a.greedy,
                a.use_macro,
                a.aggression,
                **gate_kw,
            )
        else:
            p.error("checkpoint and positive temperatures required")
    agent = Agent(a, router, predict)
    try:
        while not agent.finished():
            try:
                with socket.create_connection(("127.0.0.1", a.port), 5) as sock:
                    agent.play_connection(sock)
            except (EOFError, ConnectionError, TimeoutError) as exc:
                if not a.loop:
                    raise
                msg = f"[loop] {exc}; waiting for bridge on port {a.port}"
                if msg != getattr(agent, "_last_loop_msg", None):   # do not fill the log while the game is closed
                    _say(msg)
                    agent._last_loop_msg = msg
                else:
                    print(msg, flush=True)
            if not a.loop or agent.finished():
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        _say("Agent stopped.")


if __name__ == "__main__":
    main()
