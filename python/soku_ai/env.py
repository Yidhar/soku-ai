from collections import deque
from dataclasses import replace
import socket
import random
from . import protocol as w
from .frame_rules import (
    HOLD_DURATIONS_LEGACY,
    HOLD_DURATIONS_V8,
    hold_lock_on,
    is_blockstun,
    is_crushed,
    is_hitstun_v9,
    is_recoverable_exit_state,
    is_sentinel_object,
)
from .rewards import Detector, Reward, hand_spent_delta, hand_slots_spent
from .telemetry import Metrics


def flip_observation(f, width=1280):
    # SokuLib ObjectBase::speed.x is facing-relative (+ = forward), so vx does NOT invert under mirror flip.
    return replace(
        f,
        players=tuple(replace(p, x=width - p.x, face=-p.face, kx=-p.kx) for p in f.players),
        objects=tuple(replace(o, x=width - o.x) for o in f.objects),
    )


def flip_action(keys):
    x, y, b = keys
    return -x, y, b


def validate_delay(n, min_delay=None):
    if type(n) != int or not 0 <= n <= 60:
        raise ValueError("delay must be an integer in 0..60")
    if min_delay is not None and (type(min_delay) != int or not 0 <= min_delay <= n):
        raise ValueError("min_delay must be an integer in 0..delay")
    return n, min_delay


def is_active_match_state(ms_or_frame, scene_id=None) -> bool:
    """True during active fight frames (ms in {1, 2}); preserves synthetic unit-test Frames (scene_id==0, ms==0).
    Filters out real Soku fade-in (ms==0, scene_id in {5,13,14}) and dead post-KO frames (ms>=3).
    """
    if hasattr(ms_or_frame, "match_state"):
        ms = int(ms_or_frame.match_state)
        sc = int(getattr(ms_or_frame, "scene_id", 0))
        return (sc == 0 and ms == 0) or (ms in (1, 2))
    ms = int(ms_or_frame)
    if scene_id is not None and int(scene_id) == 0 and ms == 0:
        return True
    return ms in (1, 2)


def is_true_round_start(prev_f, cur_f) -> bool:
    """Detect real Round 1/2/3 start (P0 #3: NEVER triggers on the KO frame where current_round bumps at ms==3!)."""
    if prev_f is None or cur_f is None:
        return False
    pms, cms = int(prev_f.match_state), int(cur_f.match_state)
    # Post-KO dead animation (ms>=3) transitioning into Round 2/3 start (ms in {1,2})
    if pms >= 3 and cms in (1, 2):
        return True
    # Initial fade-in (ms==0) transitioning into Round 1 start (ms in {1,2})
    if pms == 0 and cms in (1, 2):
        return True
    # HP dead->alive reset into active fight (or synthetic fixture)
    if any(p.hp <= 0 for p in prev_f.players) and all(p.hp > 0 for p in cur_f.players):
        if cms in (1, 2) or (prev_f.scene_id == 0 and cur_f.scene_id == 0):
            return True
    # Synthetic unit-test fixtures (scene_id==0, match_state==0) that step current_round directly
    if (
        prev_f.scene_id == 0
        and cur_f.scene_id == 0
        and pms == 0
        and cms == 0
        and prev_f.current_round != cur_f.current_round
    ):
        return True
    return False


_UNKNOWN_EXT_FIGHTER = w.ExtFighter()


def delayed_ext(now, old, side, ready):
    """The extension packet that matches a `Delay` view: the own fighter, the own object list and the global
    fields from `now` (the packet of the newest frame), the opponent fighter and the enemy object list from `old`
    (the packet of the frame the opponent in the view comes from). Before the delay is filled (`ready` False)
    the opponent is unknown, like in the view: a default ExtFighter and no enemy objects. None without `now`."""
    if now is None:
        return None
    i = side
    if ready and old is now:
        return now
    players, objects, totals = list(now.players), list(now.objects), list(now.object_totals)
    v14 = getattr(now, "v14", None)
    if ready and old is not None:
        players[1 - i], objects[1 - i], totals[1 - i] = old.players[1 - i], old.objects[1 - i], old.object_totals[1 - i]
        if v14 is not None:
            old_v14 = getattr(old, "v14", None)
            v14_list = list(v14)
            v14_list[1 - i] = old_v14[1 - i] if old_v14 is not None else w.ExtPlayerV14()
            v14 = tuple(v14_list)
    else:
        players[1 - i], objects[1 - i], totals[1 - i] = _UNKNOWN_EXT_FIGHTER, (), 0
        if v14 is not None:
            v14_list = list(v14)
            v14_list[1 - i] = w.ExtPlayerV14()
            v14 = tuple(v14_list)
    if v14 is not None:
        return replace(now, players=tuple(players), objects=tuple(objects), object_totals=tuple(totals), v14=v14)
    return replace(now, players=tuple(players), objects=tuple(objects), object_totals=tuple(totals))


def side_ext(info, side):
    """The extension packet that goes with `side`'s (delayed) view in a reset/step info dict (None: no packet,
    or that side has no view of its own)."""
    views = info.get("ext_views")
    if views is not None:
        return views[side] if side < len(views) else None
    return info.get("ext") if side == 0 else None


def v14_stream_seed(ticket_seed, side, round_index, purpose):
    """Domain-separated, process-independent streams. Never use Python's salted hash for a match ticket."""
    import hashlib
    key = f"soku-v14:{ticket_seed}:{side}:{round_index}:{purpose}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)


class Delay:
    def __init__(self, n=14, side=0, min_delay=None, seed=None, *, expose_opp_cards=False, process=None,
                 ticket=None):
        """process (v13 delay-8, delay_v13): None = the random walk below (target in [min_delay, n] every 15-30 frames,
        +-1 per frame); "net" = the netplay-like process (lag 2..LAG_CAP, +1 per frame at most, drops in one frame);
        "walk" = the v13.2 walk (4, min 2); "mix" = net or walk with probability 1/2 (chosen here, per round). With a
        process, n is the history cap (>= delay_v13.LAG_CAP)."""
        validate_delay(n, min_delay)
        if side not in (0, 1):
            raise ValueError("side")
        if ticket is not None:
            if seed is not None:
                raise ValueError("choose legacy delay seed or ticket stream, not both")
            base, round_index = ticket
            seed = v14_stream_seed(base, side, round_index, "walk")
        self.net = None
        if process is not None:
            from . import delay_v13
            if process not in delay_v13.PROCESS_NAMES:
                raise ValueError(f"delay process {process!r}")
            pick_seed = v14_stream_seed(base, side, round_index, "mix") if ticket is not None else seed
            pick = random.Random(pick_seed).random() if pick_seed is not None else random.random()
            if process == "net" or (process == "mix" and pick < 0.5):
                n = max(n, delay_v13.LAG_CAP)
                # Preserve the legacy reader's seeded and unseeded behavior outside V14.
                net_seed = (v14_stream_seed(base, side, round_index, "net") if ticket is not None
                            else None if seed is None else (hash((seed, "net")) & 0x7FFFFFFF))
                self.net = delay_v13.NetLag(net_seed)
            else:
                n, min_delay = delay_v13.WALK
        self.process = process
        self.history = deque(maxlen=n + 1)
        # Extension packets (protocol.Ext) of the same frames, when the game sends them: the opponent's part of
        # the packet must be as old as the opponent in the view (an exact-position match of enemy objects and
        # the opponent's pose / frame tables otherwise pair a lagged frame with a current packet).
        self.ext_history = deque(maxlen=n + 1)
        self.view_ext = None
        self.side = side
        self.min_delay = min_delay
        self.expose_opp_cards = bool(expose_opp_cards)
        self.rng = random.Random(seed) if (min_delay not in (None, n) and self.net is None) else None
        self.lag = self.target = self.rng.randint(min_delay, n) if self.rng else n
        if self.net is not None:
            self.lag = self.target = self.net.L
        self.remaining = self.rng.randint(15, 30) if self.rng else 0

    def push(self, f, ext=None):
        """The delayed view of frame `f`. With `ext` (the extension packet of `f`), `self.view_ext` becomes the
        packet that goes with that view (see `delayed_ext`); without, it is None."""
        h = self.history
        if h and f.seq != h[-1].seq + 1:
            raise ValueError("non-contiguous frames; reset history")
        if self.net is not None:
            self.lag = self.target = self.net.next()       # +1 per frame at most: source time never goes back
        elif self.rng:
            if not self.remaining:
                self.target = self.rng.randint(self.min_delay, h.maxlen - 1)
                self.remaining = self.rng.randint(15, 30)
            self.remaining -= 1
            # Source time advances by 0, 1 or 2 ticks, never backwards.
            self.lag += (self.target > self.lag) - (self.target < self.lag)
        h.append(f)
        self.ext_history.append(ext)
        ready = len(h) > self.lag
        old = h[-1 - self.lag] if ready else None
        self.view_ext = delayed_ext(ext, self.ext_history[-1 - self.lag] if ready else None, self.side, ready)
        i = self.side
        p = list(f.players)
        # Warm-up uses a constant unknown opponent, not a future frame.
        q = old.players[1 - i] if ready else w.Fighter(face=0, hp=0, spirit=0)
        opp_cards = q.cards if (ready and self.expose_opp_cards) else (65535,) * 5
        p[1 - i] = replace(
            q,
            hp=f.players[1 - i].hp,
            spirit=f.players[1 - i].spirit,
            cards=opp_cards,
            kx=0,
            ky=0,
            buttons=0,
            # untech is kept (lagged like the rest of the opponent): v9 features read it; v3..v8 feature
            # builders zero the opponent untech themselves, so their inputs are unchanged.
            flight=0,
            sub=0,
        )
        objects = tuple(o for o in f.objects if o.owner == i)
        if ready:
            objects += tuple(o for o in old.objects if o.owner != i)
        return replace(f, players=tuple(p), objects=objects)


# Numpad indices are world-relative for direct movement. Motions use startup facing.
DIR = ((0, 0), (-1, 1), (0, 1), (1, 1), (-1, 0), (1, 0), (-1, -1), (0, -1), (1, -1))


def direction_world(idx, face):
    """Convert an ego-relative direction to the wire direction without loading a policy."""
    x, y = DIR[idx]
    return DIR.index((x if face >= 0 else -x, y))


_DIR_TO_IDX = {d: i for i, d in enumerate(DIR)}
MOTIONS = {1: (2, 3, 5), 2: (5, 2, 3), 3: (2, 1, 4), 4: (2, 0, 2), 6: (5, 0, 5), 7: (4, 0, 4)}
# Intent 8 encodes 421 (numpad 4, 2, 1 relative to facing).
MOTIONS[8] = (4, 2, 1)
SKILL_MOTION_INTENTS = (1, 2, 3, 4, 8)   # motions that end with the B/C trigger
HOLD_DURATIONS = HOLD_DURATIONS_LEGACY  # (1, 2, 3, 6) preserved for legacy v6/v7 tests; v8 uses HOLD_DURATIONS_V8=(1,2,3,4)


def _has_close_live_enemy_proj(frame, side: int) -> bool:
    me = frame.players[side]
    mx, my = me.x, me.y
    for o in frame.objects:
        if (
            o.owner != side
            and o.w > 0.0
            and o.h > 0.0
            and o.collision == 0
            and not is_sentinel_object(o)
            and abs(o.x - mx) < 180.0
            and abs(o.y - my) < 130.0
        ):
            return True
    return False


AIR_COMBO_DX = 200.0          # v13 air-combo frame control: horizontal distance limit (pixels)


def air_combo_lock(view, side, dx_px=AIR_COMBO_DX) -> bool:
    """v13 air-combo frame control (2026-12-12, locked variant "my air attack in my combo"): decide every frame (hold
    forced to 1) while, as the observation `view` shows it, the opponent is in hit stun (actions 50..96), MY combo
    counter runs (hits >= 1), I am off the ground (y > 0) in an attack (action 300..699) - never in hit / block stun -
    and we are closer than dx_px horizontally. Measured (3 BO3 b9 vs COM): ~3.6 % of frames, whole-match decisions
    +8 %, key changes outside it unchanged. The same predicate in training (env), evaluation and live (run_agent)."""
    me, o = view.players[side], view.players[1 - side]
    if o.face == 0 or not is_hitstun_v9(o.action) or me.hits < 1:
        return False
    if is_hitstun_v9(me.action) or 150 <= me.action <= 166:
        return False
    return me.y > 0 and 300 <= me.action < 700 and abs(o.x - me.x) < dx_px


def should_interrupt(prev_view, cur_view, side: int) -> bool:
    """Deterministic Semi-MDP reflex interrupt predicate over two consecutive actor-side fair delayed views.
    Zero future/critic leakage; fires on ~3% of frames (~1.8 events/sec) to eliminate hold lockout on combat edges:
      1. opp_crush: opp enters 143/145 guard crush
      2. opp_atk_close: opp within 320px starts or cancels into a different attack (>=300, action != prev)
      3. proj_threat: live enemy hitbox (w>0, h>0, col==0) enters close zone (|dx|<180, |dy|<130)
      4. self_connect: me.hits increases or opp enters blockstun (150..166)
      5. self_state_edge: me enters/switches/exits blockstun (150..166) or exits recoverable stun/KD/crush/tech
      6. face_flip: me.face flips (cross-up defense)
    """
    if prev_view is None or cur_view is None:
        return False
    me0, opp0 = prev_view.players[side], prev_view.players[1 - side]
    me1, opp1 = cur_view.players[side], cur_view.players[1 - side]
    opp_ok = (opp0.face != 0 and opp1.face != 0)
    # 6. Facing flip (cross-up)
    if me0.face != me1.face:
        return True
    # 5. Self blockstun entry/variant-switch/exit or recoverable stun/KD/crush/tech exit
    if is_blockstun(me1.action) and me1.action != me0.action:
        return True
    if is_blockstun(me0.action) and not is_blockstun(me1.action):
        return True
    if is_recoverable_exit_state(me0.action) and not is_recoverable_exit_state(me1.action):
        return True
    # 4a. Self combo hit increment
    if me1.hits > me0.hits:
        return True
    if not opp_ok:
        return False
    # 1. Opponent guard-crushed onset
    if not is_crushed(opp0.action) and is_crushed(opp1.action):
        return True
    # 2. Opponent starts or cancels into a new attack in close threat range (catches mid-blockstring gatlings/mixups)
    if abs(opp1.x - me1.x) < 320.0 and opp1.action >= 300 and opp1.action != opp0.action:
        return True
    # 4b. Opponent enters blockstun (block confirm)
    if not is_blockstun(opp0.action) and is_blockstun(opp1.action):
        return True
    # 3. Live enemy projectile enters close threat zone
    if not _has_close_live_enemy_proj(prev_view, side) and _has_close_live_enemy_proj(cur_view, side):
        return True
    return False


MAX_WORKERS = 128        # worker ids (ports 17200 + id, trees runtime_headless_worker<id>): 64 workers + 64 standby


class InputDelay:
    """Own inputs take effect `frames` ticks after they were decided (what netplay input delay does).
    The first `frames` ticks of a round send neutral. `frames=0` passes inputs straight through."""

    NEUTRAL = (0, 0, 0)
    # What happens to the queue when the delay changes mid-round (set_frames). Pluggable:
    #   grow by d   "repeat_last": the last executed key runs again for d more frames; "neutral": d neutral frames.
    #   shrink by d "drop_oldest": the d oldest pending keys never execute; "drop_newest": the d newest never do.
    # giuroll (Hagb 0.6.18, 2026-12-12 report) changes the delay one step at a time: +1 = the clock stops one tick
    # and the previous action is held one extra frame (= "repeat_last"); -1 = two frames are simulated in one tick,
    # no action is lost and the player misses one observation - not expressible as a queue edit (an env step that
    # executes two frames), see docs/v13_delay_netplay_proposal.md. Nothing drives set_frames yet.
    GROW = ("repeat_last", "neutral")
    SHRINK = ("drop_oldest", "drop_newest")

    def __init__(self, frames=0, grow="repeat_last", shrink="drop_oldest"):
        if type(frames) is not int or not 0 <= frames <= 10:
            raise ValueError("input delay")
        if grow not in self.GROW or shrink not in self.SHRINK:
            raise ValueError("input delay change semantics")
        self.q = deque([self.NEUTRAL] * frames)
        self.grow, self.shrink = grow, shrink
        self.last = self.NEUTRAL

    @property
    def frames(self):
        """The current delay: the number of keys decided but not executed yet."""
        return len(self.q)

    def push(self, key):
        self.q.append(key)
        self.last = self.q.popleft()
        return self.last

    def set_frames(self, frames):
        """Change the delay now (between two pushes), with this queue's change semantics."""
        if type(frames) is not int or not 0 <= frames <= 10:
            raise ValueError("input delay")
        d = frames - len(self.q)
        if d > 0:
            fill = self.last if self.grow == "repeat_last" else self.NEUTRAL
            self.q.extendleft([fill] * d)
        elif d < 0:
            for _ in range(-d):
                if self.shrink == "drop_oldest":
                    self.q.popleft()
                else:
                    self.q.pop()

    def clone_state(self):
        return (tuple(self.q), self.last)

    def restore_state(self, state):
        q_prev, last_prev = state
        self.q = deque(q_prev)
        self.last = last_prev


class Macro:
    def __init__(self, *, hold_durations=HOLD_DURATIONS, interruptible=False, v8_mode=False, v14_mode=False):
        self.q = deque()
        self.hold_durations = tuple(int(x) for x in hold_durations)
        self.interruptible = bool(interruptible)
        self.v8_mode = bool(v8_mode)
        self.v14_mode = bool(v14_mode)
        self._in_motion = False
        self._motion_face = None
        self._hold_face = None
        self._last_ego_dir = 0
        self._last_emitted_bit5 = False
        # Experiment switch: while on, a plain action is held for one frame only (decide every frame).
        self.frame_control = False

    def set_frame_control(self, on: bool):
        """Turn single-frame decisions on/off; turning them on drops a queued hold (never a motion input)."""
        if on and not self.frame_control and self.q and not self._in_motion:
            self.q.clear()
            self._hold_face = None
        self.frame_control = bool(on)

    def clear(self):
        self.q.clear()
        self._in_motion = False
        self._motion_face = None
        self._hold_face = None
        self._last_ego_dir = 0
        self._last_emitted_bit5 = False

    def clone_state(self):
        return (
            tuple(self.q),
            self._in_motion,
            self._motion_face,
            self._hold_face,
            self._last_ego_dir,
            self._last_emitted_bit5,
            self.frame_control,
        )

    def restore_state(self, state):
        (
            q_prev,
            self._in_motion,
            self._motion_face,
            self._hold_face,
            self._last_ego_dir,
            self._last_emitted_bit5,
            self.frame_control,
        ) = state
        self.q = deque(q_prev)

    def maybe_interrupt(self, prev_view, cur_view, side: int, *, ext_prev=None, ext_cur=None, K: int = 0, kn=None) -> bool:
        """Clear queued hold ticks on a fair-view reflex interrupt. NEVER interrupts a 3-frame motion input."""
        if self.interruptible and self.q and not self._in_motion:
            hit = should_interrupt(prev_view, cur_view, side)
            if not hit and self.v14_mode and prev_view is not None and cur_view is not None:
                from .v14_action import should_interrupt_v14
                hit = should_interrupt_v14(
                    prev_view.players[side], cur_view.players[side], ext_prev, ext_cur, K, kn
                )
            if hit:
                self.q.clear()
                self._hold_face = None
                return True
        return False

    def _record_world(self, key, face):
        kx, ky, btn = key
        ego = 1 if face >= 0 else -1
        self._last_ego_dir = _DIR_TO_IDX.get((int(kx) * ego, int(ky)), 0)
        self._last_emitted_bit5 = bool(int(btn) & 0x20)

    def tick(self, action, face):
        if len(action) == 3:
            direction, buttons, intent = action
            hold_idx = 0
        elif len(action) == 4:
            direction, buttons, intent, hold_idx = action
        else:
            raise ValueError("policy action")
        if not 0 <= direction < 9 or not 0 <= buttons < 64 or not 0 <= intent < 9 or not 0 <= hold_idx < len(self.hold_durations):
            raise ValueError("policy action")
        if self.q and self._in_motion and self._motion_face is not None and face != self._motion_face:
            # Crossup abort: facing flipped mid-motion, drop stale motion and execute the new action cleanly.
            self.q.clear()
            self._in_motion = False
            self._motion_face = None
        elif self.q and not self._in_motion and self._hold_face is not None and face != self._hold_face:
            # P0-3 defense-in-depth: facing flipped mid-Direct-hold (e.g. replace_last / prev_view=None).
            self.q.clear()
            self._hold_face = None
        if self.q:
            key = self.q.popleft()
            if not self.q:
                self._in_motion = False
                self._motion_face = None
                self._hold_face = None
            self._record_world(key, face)
            return key
        self._in_motion = False
        self._motion_face = None
        self._hold_face = None
        if intent in MOTIONS:
            seq = list(MOTIONS[intent])
            # P1 #6: Prepend 1 neutral frame if 22/66 repeats an already-held beat-1 direction (rising-edge dash fix).
            # V14 fix: do NOT prepend neutral before 44 (intent=7) when 4 is held/guarding (avoids guard drop on beat 1).
            if (self.v8_mode or self.v14_mode) and intent in (4, 6) and self._last_ego_dir == seq[0]:
                seq = [0] + seq
            for j, d in enumerate(seq):
                x, y = DIR[d]
                self.q.append((x * face, y, buttons if j == len(seq) - 1 and intent in SKILL_MOTION_INTENTS else 0))
            self._in_motion = len(self.q) > 1
            self._motion_face = face if self._in_motion else None
            key = self.q.popleft()
            self._record_world(key, face)
            return key
        if self.v14_mode:
            if intent == 5:
                # UseCard: exclusive owner of bit5 (Sp=0x20 or D+Sp=0x28), fixed hold=1.
                # Rising-edge pulse uses ONLY own previous emitted bit5 (ZERO memory peek).
                btn_out = (buttons & 0x08) | 0x20
                if self._last_emitted_bit5:
                    rel_key = (*DIR[direction], btn_out & ~0x20)
                    self.q.append((*DIR[direction], btn_out))
                    self._in_motion = True
                    self._motion_face = face
                    self._record_world(rel_key, face)
                    return rel_key
                key = (*DIR[direction], btn_out)
                self._record_world(key, face)
                return key
            btn_out = buttons & ~0x20
            key = (*DIR[direction], btn_out)
            if intent == 0:
                dur = 1 if self.frame_control else self.hold_durations[hold_idx]
                for _ in range(dur - 1):
                    self.q.append(key)
                self._hold_face = face if self.q else None
            self._record_world(key, face)
            return key
        btn_out = buttons if self.v8_mode else (32 if intent == 5 else buttons)
        key = (*DIR[direction], btn_out)
        if intent == 0:
            dur = 1 if self.frame_control else self.hold_durations[hold_idx]
            for _ in range(dur - 1):
                self.q.append(key)
            self._hold_face = face if self.q else None
        self._record_world(key, face)
        return key


def project_root():
    """The directory holding data/ and the runtime_headless* game trees. SOKU_AI_ROOT overrides it, so a copy
    of the Python package kept elsewhere can run the games and read the data of the real project."""
    import os
    from pathlib import Path
    override = os.environ.get("SOKU_AI_ROOT")
    return Path(override).resolve() if override else Path(__file__).resolve().parents[2]


PF_HEADER_BYTES, PF_DECK_BYTES, PF_DECK_SLOTS = 106, 41, 4   # .pf: header, then 20 characters x 4 decks x (count, 20 x u16)
_PRO_DECKS = None


def pro_decks():
    """The four tournament decks per character; every profile carries them in its four deck slots."""
    global _PRO_DECKS
    if _PRO_DECKS is None:
        import json
        from pathlib import Path
        path = project_root() / "data" / "pro_decks_v1.json"
        _PRO_DECKS = {int(c): [tuple(d["cards"]) for d in decks]
                      for c, decks in json.loads(path.read_text(encoding="utf8")).items()}
    return _PRO_DECKS


def set_profile_deck(profile, char, cards):
    """Put `cards` into deck slot 1 of `char`. A headless match goes through the native character select with
    the cursor on slot 1, so this is how a match gets a different deck: rewrite the slot before the game starts."""
    import os
    import struct
    from pathlib import Path
    profile = Path(profile)
    data = bytearray(profile.read_bytes())
    off = PF_HEADER_BYTES + char * PF_DECK_SLOTS * PF_DECK_BYTES
    if len(data) != PF_HEADER_BYTES + 20 * PF_DECK_SLOTS * PF_DECK_BYTES or data[off] != 20 or len(cards) != 20:
        raise ValueError(f"unexpected profile layout or deck size: {profile}")
    new = bytes([20]) + struct.pack("<20H", *cards)
    if bytes(data[off:off + PF_DECK_BYTES]) != new:
        data[off:off + PF_DECK_BYTES] = new
        tmp = profile.with_name(profile.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, profile)


def load_deck_pool(path):
    """{"<char>": [{"cards": [...], "weight": w}, ...]} written by scripts/build_deck_pool.py; a relative path is
    taken from the project root."""
    import json
    from pathlib import Path
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    return json.loads(p.read_text(encoding="utf8"))


def draw_pool_deck(pool, char, rng):
    """One deck of `char` from a deck pool, by weight, as a 20-card tuple."""
    decks = pool[str(int(char))]
    pick = rng.choices(decks, weights=[float(d.get("weight", 1.0)) for d in decks])[0]
    return tuple(int(c) for c in pick["cards"])


def random_skill_deck(char, rng):
    """One of the character's tournament decks with its skill cards replaced by a random set: for every skill
    slot one of the three variants is drawn (card 100 + variant * slots + slot) and the deck's skill-card count is
    filled with copies of those. The four tournament decks contain only a third of all alternative skills, so a
    model trained against them alone never meets most of the moves a human opponent can equip."""
    from .skill_table import SKILL_SLOT_MOTION
    n_slots = len(SKILL_SLOT_MOTION.get(int(char), ())) or 4
    base = list(rng.choice(pro_decks()[int(char)]))
    keep = [c for c in base if not 100 <= c < 200]
    n_skill = max(20 - len(keep), n_slots)
    while len(keep) > 20 - n_skill:
        keep.pop(rng.randrange(len(keep)))
    picks = [100 + rng.randrange(3) * n_slots + slot for slot in range(n_slots)]
    skill = list(picks)
    while len(skill) < n_skill:
        card = rng.choice(picks)
        if skill.count(card) < 4:
            skill.append(card)
    return tuple(sorted(keep + skill))


def set_match_decks(profile_dir, chars, decks):
    """Give both players their deck for the coming match. Player 2 reads profile2p.pf; player 1 reads whichever
    other profile the tree's config names (yidhar.pf in the current trees, not profile1p.pf), so every other
    profile gets P1's deck. The COM ignores profiles and keeps the game's own COM deck."""
    for pf in sorted(profile_dir.glob("*.pf")):
        side = int(pf.name == "profile2p.pf")
        deck = decks[side]          # a tournament deck slot (0-3) or an explicit list of 20 cards
        set_profile_deck(pf, chars[side], pro_decks()[chars[side]][deck] if isinstance(deck, int) else tuple(deck))


class SokuEnv:
    def __init__(self, port=17023, delay=14, horizon=3600, *, native_lockstep=False, delay_min=None,
                 expose_opp_cards=False, hold_durations=HOLD_DURATIONS, interruptible=False, v8_macro=False,
                 ext=False):
        self.delay, self.delay_min = validate_delay(delay, delay_min)
        # ext: the game was started with SOKU_BRIDGE_EXT=1; every frame comes with an extension packet
        # (protocol.Ext), handed out as info["ext"]. Off: the stream and the info dicts are as they always were.
        self.ext = bool(ext)
        self.current_ext = None
        self.port = port
        self.horizon = horizon
        self.sock = None
        self.native_lockstep = native_lockstep
        self.expose_opp_cards = bool(expose_opp_cards)
        self.hold_durations = tuple(hold_durations)
        self.interruptible = bool(interruptible)
        self.v8_macro = bool(v8_macro)
        self._last_view = None

    def reset(self, *, seed=None, options=None):
        self.close()
        self.sock = socket.create_connection(("127.0.0.1", self.port), 5)
        if self.native_lockstep:
            self.sock.sendall(b'RL3!')
            self.sock.settimeout(30)
        self.mode, self.side = w.handshake(self.sock, self.ext)
        if self.mode not in (1, 2, 3):
            self.close()
            raise RuntimeError("expected single-side control; use replay_ingest or HeadlessBattleEnv")
        if self.mode == 2:
            self.sock.sendall(w.packet(4, 0, b'\x01'))
        self.buffer = Delay(self.delay, self.side, self.delay_min, seed, expose_opp_cards=self.expose_opp_cards)
        self.macro = Macro(hold_durations=self.hold_durations, interruptible=self.interruptible, v8_mode=self.v8_macro)
        self.reward = Reward()
        self.detector = Detector(self.side)
        self.metrics = Metrics()
        self.steps = 0
        self.done = False
        self.current = self._frame()
        view = self.buffer.push(self.current, self.current_ext)
        self._last_view = view
        return view, self._info({"critic": self.current})

    def _frame(self):
        if not self.ext:
            return w.frame(self.sock)
        f, self.current_ext = w.frame_ext(self.sock)
        return f

    def _info(self, info):
        if self.ext:
            # "ext": the packet that goes with the (delayed) view, for the actor's features; "ext_now": the
            # packet of the newest frame, for whatever reads the undelayed frame (info["critic"]).
            info["ext"] = self.buffer.view_ext
            info["ext_now"] = self.current_ext
        return info

    def step(self, action):
        if self.sock is None or self.done:
            raise RuntimeError("reset before step")
        prev = self.current
        keys = self.macro.tick(action, prev.players[self.side].face)
        self.sock.sendall(w.packet(3, prev.seq, w.INPUT.pack(*keys)))
        self.current = self._frame()
        self.steps += 1
        ko = (
            max(self.current.p1_wins, self.current.p2_wins) >= 2 if self.mode == 3
            else any(p.hp <= 0 for p in self.current.players)
        )
        trunc = self.steps >= self.horizon and not ko
        e = self.detector.update(prev, self.current, trunc)
        self.metrics.add(e)
        self.done = ko or trunc
        r = self.reward(e)
        round_start = self.mode == 3 and is_true_round_start(prev, self.current)
        if round_start:
            self.buffer = Delay(self.delay, self.side, self.delay_min, expose_opp_cards=self.expose_opp_cards)
            self.macro = Macro(hold_durations=self.hold_durations, interruptible=self.interruptible, v8_mode=self.v8_macro)
            self.detector = Detector(self.side)
            self.reward = Reward()
            self._last_view = None
        view = self.buffer.push(self.current, self.current_ext)
        if not round_start:
            self.macro.maybe_interrupt(self._last_view, view, self.side)
        self._last_view = view
        return view, r, ko, trunc, self._info({
            "critic": self.current,
            "metrics": self.metrics.report(),
            "round_change": round_start,
            "true_round_start": round_start,
            "active_match_state": is_active_match_state(self.current),
        })

    def close(self):
        if self.sock:
            try:
                f = getattr(self, "current", None)
                if getattr(self, "mode", None) == 3 and f and max(f.p1_wins, f.p2_wins) < 2:
                    self.sock.sendall(w.packet(4, f.seq, w.CONTROL.pack(2)))
            except OSError:
                pass
            finally:
                self.sock.close()
                self.sock = None
                self.current = None
                self.current_ext = None


class HeadlessBattleEnv:
    """One owned local 1.10a child per BO3. Selfplay uses tuples in P1,P2 order.
    step returns (fair observation(s), reward(s), terminated, truncated, info).
    reset/close reap only this env's job; context management is recommended.

    ext=True starts the game with SOKU_BRIDGE_EXT=1: the bridge then sends an extension packet after every frame
    (what the th123_ai tool reads from game memory and the frame does not carry, see protocol.Ext). reset/step
    put the packet of the newest frame in info["ext_now"] (next to info["critic"]; what script_ai reads), and per
    controlled side the packet composed like that side's delayed view in info["ext_views"] (info["ext"]: side 0's;
    see `delayed_ext` / `side_ext`). Packets are never written to a shard.
    Off (the default): nothing changes, byte for byte.
    """

    def __init__(self, mode="vscom", *, worker=0, port=None, p1_char=0, p2_char=0,
                 difficulty=1, delay=14, delay_min=None, p2_delay=None, p2_delay_min=None,
                 horizon=100000, reward_factory=Reward, learner_wait=False,
                 p1_expose_opp_cards=False, p2_expose_opp_cards=False,
                 p1_hold_durations=HOLD_DURATIONS, p2_hold_durations=HOLD_DURATIONS,
                 p1_interruptible=False, p2_interruptible=False,
                 p1_v8_macro=False, p2_v8_macro=False, p1_v14_macro=False, p2_v14_macro=False, p1_deck=None, p2_deck=None,
                 p1_input_delay=0, p2_input_delay=0,
                 p1_combo_frame_control=False, p2_combo_frame_control=False, ext=False,
                 p1_air_frame_control=False, p2_air_frame_control=False,
                 p1_hold_lock_px=None, p2_hold_lock_px=None, p1_delay_process=None, p2_delay_process=None,
                 p1_input_delay_process=None, p2_input_delay_process=None, delay_seed=None):
        """delay-8 (v13, delay_v13): pN_delay_process = observation lag process of that side's Delay ("mix" / "net" /
        "walk", None = its walk as before); pN_input_delay_process = per-frame own input delay process (a dict of
        delay_v13.KProcess keywords, or True for the defaults): K0 drawn per match (replaces pN_input_delay), then rare
        +-1 steps with giuroll's semantics (+1: the last executed key is held one more frame; -1: two game frames in
        one step, the player sees only the second, nothing is dropped). Both None: the environment as before."""
        self.ext = bool(ext)
        # The native game has no seed API. This opt-in controls observation lag ONLY.
        if delay_seed is not None and (type(delay_seed) is not int or not 0 <= delay_seed < 1 << 63):
            raise ValueError("invalid observation-delay seed")
        self.delay_seed = delay_seed
        self._delay_round = 0
        self.delay_process = (p1_delay_process, p2_delay_process)
        self.k_process_cfg = tuple(({} if v is True else dict(v)) if v else None
                                   for v in (p1_input_delay_process, p2_input_delay_process))
        self.k_proc = [None, None]
        self.current_ext = None
        for k in (p1_deck, p2_deck):
            explicit = isinstance(k, (tuple, list)) and len(k) == 20 and all(type(c) is int and 0 <= c < 65535 for c in k)
            if k is not None and not explicit and not (type(k) is int and k in range(PF_DECK_SLOTS)):
                raise ValueError("deck")
        # Which of the character's four tournament decks each side plays (None: the first, as before).
        self.decks = (p1_deck or 0, p2_deck or 0)
        if mode not in ("vscom", "selfplay") or not 0 <= worker < MAX_WORKERS:
            raise ValueError("mode/worker")
        if any(type(i) != int or not 0 <= i < 20 for i in (p1_char, p2_char)):
            raise ValueError("character")
        if difficulty not in range(4) or horizon < 1:
            raise ValueError("difficulty/horizon")
        self.mode = mode
        self.worker = worker
        self.port = 17200 + worker if port is None else port
        if not 0 < self.port < 65536:
            raise ValueError("port")
        self.chars = (p1_char, p2_char)
        self.difficulty = difficulty
        self.horizon = horizon
        self.reward_factory = reward_factory
        self.learner_wait = learner_wait
        self.delay, self.delay_min = validate_delay(delay, delay_min)
        # An explicit P2 maximum with no minimum denotes a fixed-delay checkpoint.
        self.p2_delay, self.p2_delay_min = validate_delay(
            delay if p2_delay is None else p2_delay,
            delay_min if p2_delay is None and p2_delay_min is None else p2_delay_min,
        )
        self.expose_opp_cards = (bool(p1_expose_opp_cards), bool(p2_expose_opp_cards))
        self.hold_durations = (tuple(p1_hold_durations), tuple(p2_hold_durations))
        self.interruptible = (bool(p1_interruptible), bool(p2_interruptible))
        self.v8_macro = (bool(p1_v8_macro), bool(p2_v8_macro))
        self.v14_macro = (bool(p1_v14_macro), bool(p2_v14_macro))
        self._last_exts = None
        # Experiment switches (both off by default, which leaves the environment exactly as it was):
        # netplay-like input delay, and single-frame decisions while the opponent is in hitstun / guard crush.
        self.input_delay = (int(p1_input_delay), int(p2_input_delay))
        self.combo_frame_control = (bool(p1_combo_frame_control), bool(p2_combo_frame_control))
        self.air_frame_control = (bool(p1_air_frame_control), bool(p2_air_frame_control))
        # Optional distance rule for combo frame control. None uses only the combo rule.
        self.hold_lock_px = (p1_hold_lock_px, p2_hold_lock_px)
        for k in self.input_delay:
            InputDelay(k)
        self.sides = range(2 if mode == "selfplay" else 1)
        self.sock = self.proc = self.stack = self.current = None
        self._last_views = None
        self.done = True

    def _perspectives(self, values):
        return tuple(values) if self.mode == "selfplay" else values[0]

    def _round(self):
        ticket = None if self.delay_seed is None else (self.delay_seed, self._delay_round)
        self._delay_round += 1
        self.buffers = [Delay(self.delay, 0, self.delay_min, expose_opp_cards=self.expose_opp_cards[0],
                              process=self.delay_process[0], ticket=ticket)]
        if self.mode == "selfplay":
            self.buffers.append(Delay(self.p2_delay, 1, self.p2_delay_min, expose_opp_cards=self.expose_opp_cards[1],
                                      process=self.delay_process[1], ticket=ticket))
        self.macros = [
            Macro(
                hold_durations=self.hold_durations[i],
                interruptible=self.interruptible[i],
                v8_mode=self.v8_macro[i],
                v14_mode=self.v14_macro[i],
            )
            for i in self.sides
        ]
        # a K process keeps its current K over a round start (the delay is the match's, not the round's)
        self.pending = [InputDelay(self.k_proc[i].K if self.k_proc[i] is not None else self.input_delay[i])
                        for i in self.sides]
        self.rewards = [self.reward_factory() for i in self.sides]
        # Historical spirit v1/v2 replays retain their original reward contract.
        # Fixed V14 evaluation observes the corrected book even under minimal_v1.
        self.detectors = [
            Detector(i, slot_accounting=self.v14_macro[i] and (
                not getattr(r, "spirit_economy", False) or getattr(r, "spirit_revision", 1) == 3))
            for i, r in enumerate(self.rewards)
        ]
        self._last_views = [None for _ in self.sides]
        self._last_exts = [None for _ in self.sides]

    def reset(self, *, seed=None, options=None):
        import os, time, subprocess
        from contextlib import ExitStack
        from pathlib import Path
        from .worker import owned_game, worker_lock
        if seed is not None:
            raise ValueError("native seed control is not supported")
        self.close()
        self._delay_round = 0
        base = project_root()
        root = base / ("runtime_headless" if not self.worker else f"runtime_headless_worker{self.worker}")
        marker = root / ".soku-headless"
        # Third-party tools (the Swarm lobby client) look for processes named th123.exe and give up when
        # they see several game directories, so headless games run from a renamed copy when a tree has one.
        exe = root / "th123_rl.exe"
        if not exe.is_file():
            exe = root / "th123.exe"
        if any(p.resolve(strict=True) != p for p in (marker, exe)) or marker.read_bytes() != b"soku-headless v1\n":
            raise ValueError("unmarked or linked game tree")
        env = {k: v for k, v in os.environ.items() if not k.startswith("SOKU_BRIDGE_") and k != "SOKU_BATCH_REP"}
        settings = dict(
            PORT=self.port, HEADLESS=1, RL_LOCKSTEP=1, SIDE=0, MODE="agent_control",
            FAST_REPLAY=0, MATCH_MODE=self.mode, P1_CHAR=self.chars[0], P2_CHAR=self.chars[1],
            COM_DIFFICULTY=self.difficulty, LEARNER_WAIT=int(self.learner_wait),
        )
        env.update({"SOKU_BRIDGE_" + k: str(v) for k, v in settings.items()})
        if self.ext:
            env["SOKU_BRIDGE_EXT"] = "1"    # after the strip above: an inherited value never reaches the game
        self.stack = ExitStack()
        try:
            # Refuse another managed environment even if it chose a different port.
            self.stack.enter_context(worker_lock(root))
            # SokuModLoader pops a modal crash-recovery dialog if a prior kill
            # left currentModule.txt behind during module initialization.
            (root / "currentModule.txt").unlink(missing_ok=True)
            set_match_decks(root / "profile", self.chars, self.decks)
            with socket.socket() as probe:
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    # Linux refuses a port whose previous connection is still in TIME_WAIT unless told to reuse
                    # it; the previous game on this worker has only just exited.
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", self.port))
            si = None
            if os.name == "nt":   # elsewhere the game runs under Wine on a virtual display (worker_posix)
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                si.wShowWindow = subprocess.SW_HIDE
            self.proc = self.stack.enter_context(owned_game([exe], cwd=root, env=env, startupinfo=si))
            deadline = time.monotonic() + 60
            while self.sock is None:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"game exited: {self.proc.returncode}")
                try:
                    self.sock = socket.create_connection(("127.0.0.1", self.port), .3)
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("bridge listener")
                    time.sleep(.05)
            self.sock.settimeout(120)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock.sendall(b'RL3!')
            if w.handshake(self.sock, self.ext) != (3 + int(self.mode == "selfplay"), 0):
                raise ValueError("not native lockstep")
            self.current = self._frame()
            if self.current.seq != 1 or tuple(p.character for p in self.current.players) != self.chars:
                raise ValueError("missed first tick or wrong roster")
            self.sock.settimeout(12)
            from . import delay_v13
            self.k_proc = [delay_v13.KProcess(**self.k_process_cfg[i]) if (i in self.sides and self.k_process_cfg[i]
                                                                             is not None) else None for i in (0, 1)]
            self.k_changes = [0, 0]
            self._round()
            self.steps = 0
            self.done = False
            views = [d.push(self.current, self.current_ext) for d in self.buffers]
            self._apply_frame_control(views, at_reset=True)
            self._last_views = views
            self._last_exts = [self.current_ext.players[i] if self.current_ext is not None else None for i in self.sides]
            return self._perspectives(views), self._info({"critic": self.current})
        except BaseException as exc:
            self._abort(exc)
            raise

    def _frame(self):
        if not self.ext:
            return w.frame(self.sock)
        f, self.current_ext = w.frame_ext(self.sock)
        return f

    def _info(self, info):
        if self.ext:
            # "ext_views": per controlled side, the packet that goes with that side's (delayed) view; "ext" is
            # side 0's; "ext_now": the packet of the newest frame (for info["critic"] and the scripted AI).
            views = tuple(b.view_ext for b in self.buffers)
            info["ext"] = views[0]
            info["ext_views"] = views
            info["ext_now"] = self.current_ext
        return info

    def _apply_frame_control(self, views, at_reset=False):
        for i in self.sides:
            if self.air_frame_control[i]:
                self.macros[i].set_frame_control(air_combo_lock(views[i], i))
                continue
            # Only the distance-based rule includes the initial frame.
            if self.combo_frame_control[i] and not (at_reset and self.hold_lock_px[i] is None):
                if self.hold_lock_px[i] is None:
                    o = views[i].players[1 - i]
                    on = o.face != 0 and (is_hitstun_v9(o.action) or is_crushed(o.action))
                else:
                    on = hold_lock_on(views[i], i, self.hold_lock_px[i])
                self.macros[i].set_frame_control(on)

    def input_delay_now(self, i=0):
        """Player `i`'s current own-input delay K: the keys it has sent that have not executed yet. This can change
        within a round (InputDelay.set_frames), so a v13 player reads it every frame."""
        pending = getattr(self, "pending", None)
        return len(pending[i].q) if pending else int(self.input_delay[i])

    def pending_keys(self, i=0):
        """World keys player `i` has sent that the game has not executed yet (input delay), oldest first."""
        pending = getattr(self, "pending", None)
        return tuple(pending[i].q) if pending else ()

    def _abort(self, exc):
        if self.proc:
            exc.add_note(f'worker={self.worker} pid={self.proc.pid} exit={self.proc.poll()}')
        if self.sock:
            self.sock.close()
            self.sock = None
        self.close()

    def _card_payment(self, before, i):
        delta = hand_slots_spent if self.detectors[i].slot_accounting else hand_spent_delta
        return delta(before, self.current_ext, i)

    def step(self, action):
        if self.done or not self.sock:
            raise RuntimeError("reset before step")
        prev = self.current
        actions = (action,) if self.mode == "vscom" else action
        if len(actions) != len(self.sides):
            raise ValueError("one action per controlled player")
        active = [not m.q for m in self.macros]
        keys = [self.macros[i].tick(actions[i], prev.players[i].face) for i in self.sides]
        dual = self.mode == "selfplay"
        try:
            extra = self._k_steps(prev)
            if extra is not None:
                prev = extra              # the skipped frame (the player decided once for two frames)
            keys = [self.pending[i].push(keys[i]) for i in self.sides]
            before_ext = self.current_ext
            body = (w.DUAL_INPUT if dual else w.INPUT).pack(*(v for k in keys for v in k))
            self.sock.sendall(w.packet(5 if dual else 3, prev.seq, body))
            self.current = self._frame()
            f = self.current
            if f.seq != prev.seq + 1:
                raise ValueError("lockstep sequence mismatch")
            self.steps += 1
            terminal = max(f.p1_wins, f.p2_wins) >= 2
            trunc = self.steps >= self.horizon and not terminal
            events = [
                self.detectors[i].update(prev, f, trunc, sent=keys[i], active=active[i], intent=actions[i][2],
                                         card_spent=self._card_payment(before_ext, i),
                                         prev_ext=before_ext.players[i] if before_ext is not None else None)
                for i in self.sides
            ]
            rewards = [self.rewards[i](events[i]) for i in self.sides]
            if extra is not None:
                rewards = [r + x for r, x in zip(rewards, self._extra_rewards)]
            # P0 #3: Reset buffers/macros/detectors ONLY on true round start (ms 3->1/2), NEVER on KO frame (ms==3).
            round_start = is_true_round_start(prev, f)
            if round_start:
                self._round()
            views = [d.push(f, self.current_ext) for d in self.buffers]
            cur_exts = [self.current_ext.players[i] if self.current_ext is not None else None for i in self.sides]
            if not round_start:
                kn = None
                if any(self.v14_macro[i] for i in self.sides):
                    from .game_knowledge import knowledge
                    kn = knowledge()
                for i in self.sides:
                    if self.v14_macro[i]:
                        prev_ext = self._last_exts[i] if self._last_exts is not None else None
                        self.macros[i].maybe_interrupt(
                            self._last_views[i], views[i], i,
                            ext_prev=prev_ext, ext_cur=cur_exts[i], K=self.input_delay_now(i), kn=kn,
                        )
                    else:
                        self.macros[i].maybe_interrupt(self._last_views[i], views[i], i)
            self._apply_frame_control(views)
            self._last_views = views
            self._last_exts = cur_exts
            self.done = terminal or trunc
            info = self._info({
                "critic": f,
                "sent": keys,
                "events": events,
                "round_change": round_start,
                "true_round_start": round_start,
                "active_match_state": is_active_match_state(f),
            })
            if self.done:
                self.close()
            return self._perspectives(views), self._perspectives(rewards), terminal, trunc, info
        except BaseException as exc:
            self._abort(exc)
            raise

    def _k_steps(self, prev):
        """delay-8 own input delay processes, before this step's frame: +1 holds the last executed key one more frame
        (queue grows), -1 runs one extra game frame now that executes the oldest pending key (the other side holds
        its last executed key), so this step returns the frame after it. Returns the extra frame or None."""
        if not any(p is not None for p in self.k_proc):
            return None
        double = []
        for i in self.sides:
            kp = self.k_proc[i]
            if kp is None:
                continue
            q = self.pending[i]
            d = kp.step()
            if d == 1:
                q.set_frames(len(q.q) + 1)
                self.k_changes[i] += 1
            elif d == -1:
                if len(q.q) and int(prev.match_state) == 2:
                    double.append(i)
                    self.k_changes[i] += 1
                else:
                    kp.K += 1              # nothing pending / not fighting: the step does not happen
        if not double:
            return None
        keys = []
        for i in self.sides:
            q = self.pending[i]
            if i in double:
                q.last = q.q.popleft()
            keys.append(q.last)
        dual = self.mode == "selfplay"
        body = (w.DUAL_INPUT if dual else w.INPUT).pack(*(v for k in keys for v in k))
        self.sock.sendall(w.packet(5 if dual else 3, prev.seq, body))
        before_ext = self.current_ext
        f = self._frame()
        if f.seq != prev.seq + 1:
            raise ValueError("lockstep sequence mismatch")
        self.steps += 1
        # the extra frame's events count (damage dealt / taken in it is paid with this step's reward)
        self._extra_rewards = [self.rewards[i](self.detectors[i].update(
            prev, f, False, sent=keys[i], active=False, intent=0,
            card_spent=self._card_payment(before_ext, i),
            prev_ext=before_ext.players[i] if before_ext is not None else None)) for i in self.sides]
        if is_true_round_start(prev, f):
            self._round()
        for d in self.buffers:
            d.push(f, self.current_ext)
        self.current = f
        return f

    def close(self, abandon=False):
        """abandon=True: the caller is done with this game (end of a training run) and drops an unfinished match on
        purpose, so a game that Wine SIGKILLs (-9) on the way out loses nothing either."""
        self.done = True
        try:
            if self.sock:
                try:
                    if self.current and max(self.current.p1_wins, self.current.p2_wins) < 2:
                        self.sock.sendall(w.packet(4, self.current.seq, w.CONTROL.pack(2)))
                    self.sock.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                self.sock.close()
                self.sock = None
                if self.current and self.proc:
                    import subprocess
                    import sys
                    try:
                        code = self.proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        # The match is over and every frame is in. A game that is slow to go away (a stalled
                        # Windows box once; Wine regularly) must not take a 400-update run down with it: the
                        # owner below kills it.
                        print(f"[WARN] game on worker {self.worker} did not exit within 30 s; killing it",
                              file=sys.stderr, flush=True)
                        code = 0
                    finished = max(self.current.p1_wins, self.current.p2_wins) >= 2
                    if code == -9 and finished:
                        # every frame of a finished match is in: a game killed while exiting (Wine terminates a
                        # process whose exit stalls with SIGKILL, -9; seen on busy hosts) loses nothing - not an error
                        print(f"[WARN] game on worker {self.worker} exited with {code} after its match ended",
                              file=sys.stderr, flush=True)
                    elif code == -9 and abandon:
                        print(f"[WARN] game on worker {self.worker} exited with {code} while its unfinished match was "
                              "abandoned at shutdown", file=sys.stderr, flush=True)
                    elif code != 0:
                        raise RuntimeError(f"unclean game exit: {code}")
        finally:
            if self.stack:
                self.stack.close()
            self.stack = self.proc = self.current = None
            self.current_ext = None
            self._last_views = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
