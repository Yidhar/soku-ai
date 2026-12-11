"""Local game client. A command uses the previous observation's sequence number."""
import argparse
import collections
import dataclasses
import json
import math
import select
import socket
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from soku_ai import protocol as w
from soku_ai.env import Delay, HOLD_DURATIONS, InputDelay, Macro, is_true_round_start
from soku_ai.model_v12 import hold_lock_on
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
    """None means "use the checkpoint's InferenceSpec" (v8/v9 PPO: T=1.0, BC: T=0.6), the same
    contract evaluation and the --model-dir router use, so live play matches what was measured."""
    from soku_ai.policy import make_predictor, read_inference_checkpoint
    return make_predictor(
        read_inference_checkpoint(checkpoint),
        elo,
        style,
        temperature,
        btn_temperature,
        greedy,
        use_macro,
        aggression,
        btn_floor=btn_floor,
        guard_gate=guard_gate,
        far_a_floor=far_a_floor,
    )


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
            side_fixes=self.side_fixes,
            resets=dict(self.resets), decision_ms_p50=round(pick(.5), 2), decision_ms_p99=round(pick(.99), 2),
            decision_ms_max=round(d[-1], 1) if d else 0.0, slow_decisions=sum(x > 12.0 for x in d),
        )


class Agent:
    def __init__(self, args, router=None, predict=None):
        self.args = args
        self.router = router
        self.predict = predict
        self.total = 0  # --frames bounds the invocation, including reconnects.
        self.net_side = {}  # netplay scene id -> side our inputs were seen to drive (kept for rematches)
        self.cur_ext = None  # protocol.Ext of the last frame (--ext: the bridge sends one after every frame)

    def read_frame(self, reader):
        if getattr(self.args, "ext", False):
            f, self.cur_ext = w.frame_ext(reader)
            return f
        return w.frame(reader)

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
        prev_wall = None
        sent = None
        echo = SideEcho()
        metrics = Metrics()
        start = time.perf_counter()
        t = nonzero = matched = max_hp_loss = 0
        actions = set()
        diag = MatchDiag()
        last_seq = None   # wire seq of the previous packet (stall ticks included)
        vseq = 0          # contiguous numbering of the simulated frames the policy actually sees
        while not _terminal(f) and not self.finished():
            if not _controllable_frame(f):
                if a.loop and mode == 1:
                    break
                prev, prev_view, prev_wall, last_seq, f = None, None, None, None, self.read_frame(reader)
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
                if f.scene_id in (13, 14) and net_delay >= 0:
                    delay = Delay(net_delay, cur_side, min_delay=net_delay, **delay_kw)
                else:
                    delay = Delay(
                        getattr(predict, "delay", 14),
                        cur_side,
                        min_delay=getattr(predict, "delay_min", None),
                        **delay_kw,
                    )
                macro = Macro(
                    hold_durations=hold_durations,
                    interruptible=interruptible,
                    v8_mode=v8_mode,
                )
                # A model trained for netplay expects its inputs to land `input_delay` frames after it decides
                # them. Online the netcode already delays them by --net-input-lag frames, so only the rest is
                # added here; offline (no netcode) the agent adds all of it. Older models have input_delay 0.
                model_lag = int(getattr(predict, "input_delay", 0) or 0)
                own_lag = max(0, model_lag - getattr(a, "net_input_lag", 2)) if f.scene_id in (13, 14) else model_lag
                pad = InputDelay(own_lag)
                # v12 sees its own pending inputs (decided, not yet executed): the last model_lag decisions.
                decided = collections.deque(maxlen=model_lag) if model_lag else None
                hold_lock = bool(getattr(predict, "hold_lock", False))
                det = Detector(cur_side)
                h = None
                prev_view = None
            else:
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
            macro.maybe_interrupt(prev_view, view, cur_side)
            if hold_lock:
                # v12 hold lock, as in training: decide every frame in combos and at close range.
                macro.set_frame_control(hold_lock_on(view, cur_side, getattr(predict, "hold_lock_px", None)))
            use_defer = predict is not None and getattr(predict, "feature_version", 0) in (5, 7)
            if predict and getattr(predict, "feature_version", 0) >= 13:
                # v13 applies the observation delay itself: true frame + packet, the delay's lag and fill state
                act, h = predict(f, cur_side, h, ext=self.cur_ext,
                                 pending=tuple(decided) if decided is not None else None,
                                 lag=delay.lag, ready=len(delay.history) > delay.lag)
            elif predict and getattr(predict, "feature_version", 0) >= 12:
                act, h = predict(view, cur_side, h, ext=delay.view_ext,
                                 pending=tuple(decided) if decided is not None else None)
            elif predict:
                act, h = predict(view, cur_side, h, defer_hist=True) if use_defer else predict(view, cur_side, h)
            else:
                act = rule(t, player.face)
            key = macro.tick(act, player.face)
            if decided is not None:
                decided.append(key)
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
                print(
                    f"{a.policy} frame={wire_seq} side=P{cur_side+1} fps={t/max(now-start,.001):.1f} "
                    f"decision_ms={diag.decision_ms[-1]:.2f} stall_ticks={diag.stalls} "
                    f"resets={sum(diag.resets.values())} "
                    f"x={player.x:.1f} action={player.action} executed={(player.kx,player.ky,player.buttons)}",
                    metrics.report(),
                    flush=True,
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
            prev, prev_side, prev_view, f = f, cur_side, view, self.read_frame(reader)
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
    source.add_argument("--checkpoint")
    source.add_argument("--model-dir", help="roster directory with optional manifest.json")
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
                        "support and the game started with SOKU_BRIDGE_EXT=1); v12 models read them, without it they "
                        "see the 'missing' flag")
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
            from soku_ai.router import RosterRouter
            router = RosterRouter(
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
