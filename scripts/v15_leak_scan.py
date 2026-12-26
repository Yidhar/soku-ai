"""Read-only V15 perception audit. See --help. Native collection is opt-in, in a private tree."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import protocol as wire

ZERO = (0, 0, 0)
PAD = {d: ((d-1) % 3-1, 1-(d-1)//3) for d in range(1, 10)}


def low_priority(private=None):
    if os.name == "nt":
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        for proc in psutil.process_iter(["name"]):
            if not (proc.info["name"] or "").lower().startswith("th123"):
                continue
            try:
                if private and Path(proc.exe()).parent.parent == private:
                    continue
            except psutil.NoSuchProcess:
                continue
            raise RuntimeError("external th123 already running; defer tests")
    else:
        os.nice(8)


@contextmanager
def private_worker(source, out):
    """Copy, not link, even the game data. Only the new temporary directory is writable."""
    from soku_ai.trial_l5_native import RUNTIME, IMMUTABLE, MARKER, DLL
    old = os.environ.get("SOKU_AI_ROOT")
    old_test = os.environ.get("SOKU_L5_TEST")
    if (source / ".soku-headless").read_bytes() != b"soku-headless v1\n":
        raise ValueError("unmarked source")
    with tempfile.TemporaryDirectory(dir=out, prefix="private-native-") as tmp:
        dest = Path(tmp) / "runtime_headless"
        (dest.parent / "data").mkdir()
        shutil.copyfile(source.parent / "data/pro_decks_v1.json", dest.parent / "data/pro_decks_v1.json")
        for name in RUNTIME + IMMUTABLE:
            dst = dest / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, dst)
        for name in ("replay", "th105/profile", "PaletteShare", "crashes"):
            (dest / name).mkdir(exist_ok=True)
        shutil.copyfile(DLL, dest / "modules/soku_bridge/soku_bridge.dll")
        (dest / ".l5-offline").write_bytes(MARKER)
        os.environ["SOKU_AI_ROOT"] = str(Path(tmp).resolve())
        os.environ["SOKU_L5_TEST"] = "1"
        try:
            yield
        finally:
            if old_test is None:
                os.environ.pop("SOKU_L5_TEST", None)
            else:
                os.environ["SOKU_L5_TEST"] = old_test
            if old is None:
                os.environ.pop("SOKU_AI_ROOT")
            else:
                os.environ["SOKU_AI_ROOT"] = old


def play(char, moves, p2, length=85, gap=56, air=0, *, lane=0, skills=None, hand=(), x=744):
    """Real lockstep. Existing offline Trial build fixes stance, stage, clear weather.
    No hook or postprocessing for damage, stun, guard, tech, RNG or observations.
    """
    from soku_ai.env import HeadlessBattleEnv
    from soku_ai.trial_l5_native import tick
    work = Path(os.environ["SOKU_AI_ROOT"])
    low_priority(work)
    root = work / (f"runtime_headless_worker{lane}" if lane else "runtime_headless")
    marker = root / "l5-ready.txt"
    marker.unlink(missing_ok=True)
    text = [1, char, 0, 6, 21, 0, 0, 0, 0, 1, 1, x, x+gap, air, len(hand), *hand]
    text.extend(skills or [0]*4+[255]*12)
    (root / "l5-state.txt").write_text(" ".join(map(str, text))+"\n", encoding="ascii")
    # Trial addCard only finds spell definitions loaded for the deck.
    deck = (hand[0],)*4 + tuple(c for c in (0, 1, 2, 3) for _ in range(4)) if hand else None
    env = HeadlessBattleEnv("selfplay", worker=lane, port=25793+lane, p1_char=char, p2_char=0,
                            delay=0, delay_min=0, ext=True, p1_deck=deck)
    trace = []
    try:
        env.reset()
        if os.name == "nt":
            import psutil
            psutil.Process(env.proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        f = env.current

        def push(k1=ZERO, k2=ZERO):
            f, e = tick(env, k1, k2)
            trace.append((f, e, k1, k2))
            return f

        for _ in range(900):
            if marker.exists():
                break
            f = push()
        else:
            raise RuntimeError("missing native setup receipt")
        if int(marker.read_text().split()[0]) != f.seq or f.weather != 21:
            raise RuntimeError("mismatched setup")
        if skills is not None and list(env.current_ext.players[0].skills) != skills:
            raise RuntimeError("skill table mismatch")
        if hand and tuple(c for c in f.players[0].cards if c != 65535) != tuple(hand):
            raise RuntimeError("initial hand mismatch")
        trace.clear()
        for _ in range(40):
            push()
        start = len(trace)
        for t in range(length):
            direction, btn = moves.get(t, (5, 0))
            push((*PAD[direction], btn), p2(t))
        return start, trace
    finally:
        env.close(abandon=True)


def save_trace(path, trace):
    with path.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
        for f, e, a, b in trace:
            fh.write(wire.DUAL_INPUT.pack(*a, *b) + wire.encode(f) + wire.encode_ext(e))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_trace(path):
    with gzip.open(path, "rb") as fh:
        while keys := fh.read(wire.DUAL_INPUT.size):
            k = wire.DUAL_INPUT.unpack(keys)
            packets = []
            for kind, decode in ((2, wire.decode), (wire.EXT_KIND, wire.decode_ext)):
                magic, ver, typ, size, seq = wire.HEADER.unpack(fh.read(16))
                if (magic, ver, typ) != (wire.MAGIC, wire.VERSION, kind):
                    raise ValueError("not a paired wire trace")
                packets.append(decode(seq, fh.read(size)))
            yield (*packets, k[:3], k[3:])


def write_json(path, data):
    with path.open("x", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, allow_nan=False)


def collect_native(source, out, *, followup=False):
    from soku_ai.trial_l5_native import DLL
    out.mkdir(parents=True, exist_ok=False)
    runs = {}
    cases = {
        "melee": {0: (5, 1)},
        "chain": {i: (5, 1) for i in (0, 8, 18, 28, 38, 48)},
        "shot": {0: (5, 2)},
        "skill": {0: (6, 0), 1: (2, 0), 2: (3, 2)},
        "tech": {0: (3, 1)},
    }
    with private_worker(source, out):
        for ch in (5, 18):
            if followup:
                # Same guarded 5A in both worlds. Delay the 5AA just past guard
                # stun, then change exactly ONE defender input at this second hit.
                cases = {"second": {0: (5, 1), 20 if ch == 5 else 24: (5, 1)}}
            for name, moves in cases.items():
                if ch == 5 and name == "tech":
                    continue
                key = f"{ch}-{name}"
                pair = []
                runs[key] = pair
                for variant in (0, 1):
                    def defender(t):
                        if followup:
                            return (1, 0, 0) if t == 6 or (variant and t == onset) else ZERO
                        if not variant:
                            return ZERO
                        if name == "tech":
                            return (1, 0, 1 if t % 2 == 0 else 2) if 60 <= t < 72 else ZERO
                        return (1, 0, 0) if t >= onset else ZERO

                    start, tr = play(ch, moves, defender, 115)
                    if not variant:
                        onset = next((t for t, (f, *_) in enumerate(tr[start:])
                                      if f.players[0].hits or 50 <= f.players[1].action <= 96), 999)
                    path = out / f"{key}-{variant}.wire.gz"
                    digest = save_trace(path, tr)
                    changes = []
                    for t, (f, e, *_) in enumerate(tr[start:]):
                        a, b = f.players
                        row = [a.action, b.action, a.hits, b.hp]
                        if not changes or changes[-1][1:5] != row:
                            changes.append([t, *row, b.untech, round(b.y, 2)])
                    pair.append(dict(file=path.name, sha256=digest, start=start, onset=onset,
                                     frames=len(tr), changes=changes))
                    print(key, variant, onset, [c[:4] for c in changes[:14]], flush=True)
    write_json(out / "index.json", dict(bridge=hashlib.sha256(DLL.read_bytes()).hexdigest(), runs=runs))


# Replay harness. Separate the sensor contract (contact itself is given) from
# end-to-end tests where contact must be detected on two different raw wires.
from soku_ai import perception_v15 as P
from soku_ai.wire_cache import RawWireCache


def require_equal(a, b):
    if a.bits() != b.bits():
        raise AssertionError([k for k in a if a[k] != b[k]] or ["bit representation"])


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        try:
            require_equal(x, y)
        except AssertionError as exc:
            return i, exc.args[0]
    return None, []


def assess_native(folder):
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    report = {}
    for key, pair in index["runs"].items():
        traces, pairs = [], []
        for run in pair:
            path = folder/run["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != run["sha256"]:
                raise ValueError("modified native source")
            trace = list(load_trace(path))
            traces.append(trace)
            stream = [(f, e, (a, b)) for f, e, a, b in trace]
            pairs.append(list(P.offline(stream)))
        x, y = traces
        a, b = pairs
        diff, names = first_difference(a, b)
        start = pair[0]["start"]
        t = start+pair[0]["onset"]
        same_p1 = all(m[2] == n[2] for m, n in zip(x, y, strict=True))
        change_p2 = next(i for i, (m, n) in enumerate(zip(x, y)) if m[3] != n[3])
        common = dict(start=start, p1_identical=same_p1, p2_first_delta=change_p2-start,
                      first_diff=None if diff is None else diff-start, fields=names)
        if key.endswith("tech"):
            tech = next(i for i, v in enumerate(y) if v[0].players[1].action in (180, 181))
            due = next(i for i, v in enumerate(b) if v["tau"] >= tech)
            unt0 = next(i for i in range(t, tech) if not y[i][0].players[1].untech)
            common.update(tech=tech-start, untech_zero=unt0-start, due=due-start,
                          tau=[(i-start, b[i]["tau"]-start) for i in range(unt0-3, due+1)],
                          passed=same_p1 and diff == due and a[due]["opp.action"] != b[due]["opp.action"]
                          and not any(r[0].players[1].action in (180, 181) for r in x))
        else:
            deadline = t+P.CONFIRM
            passed = (same_p1 and change_p2 == t and diff == deadline
                      and a[t]["contact"] and b[t]["contact"]
                      and a[deadline]["revealed"] == (t, P.HIT, 0)
                      and b[deadline]["revealed"] == (t, P.BLOCK, 0))
            contacts = [[v["revealed"][0]-start for v in s if v["revealed"]] for s in pairs]
            if key.endswith("chain"):
                passed &= min(map(len, contacts)) >= 2 and max(z[0].players[0].hits for z in x) >= 2
            common.update(contact=t-start, due=deadline-start, queued=contacts,
                          equal_through=diff-1-start if diff is not None else None, passed=passed)
        report[key] = common
    return report


class Replay:
    def __init__(self, cache, directory, s):
        self.cache, self.s, self.a = cache, s, s["frame_start"]
        self.id = s["match_id"]
        self.n = s["frame_end"]-self.a
        with np.load(directory/(s["stem"]+".npz"), allow_pickle=False) as z:
            if int(z["n_frames"]) != self.n or str(z["match_id"]) != self.id:
                raise ValueError(f"raw/ext mismatch {self.id}")
            self.digest = str(z["rep_sha256"])
            self.data = memoryview(z["ext"])
            self.offsets = z["offsets"].tolist()
        self.live = np.asarray(cache.frame_meta[self.a:self.a+self.n, 5] == 2)
        self.u = cache.p_u16[self.a:self.a+self.n]

    def packet(self, i):
        a, b = self.offsets[i:i+2]
        f = self.cache.reconstruct_frame(self.a+i)
        hdr = wire.HEADER.unpack_from(self.data, a)
        if hdr != (wire.MAGIC, wire.VERSION, wire.EXT_KIND, b-a-16, f.seq):
            raise ValueError((self.id, i, "wire/ext misalignment", hdr))
        return f, wire.decode_ext(f.seq, self.data[a+16:b])

    def read(self, start, end):
        previous = None
        for i in range(start, end):
            previous = P.sense(*self.packet(i), previous)
            yield previous

    def segments(self, rng):
        # 4 non-overlapping 128f samples; 96f of real warm-up for each.
        starts = np.flatnonzero(np.convolve(self.live.astype(int), np.ones(128, int), "valid") == 128)
        starts = starts[starts >= 96]
        if not len(starts):
            return []
        intervals = []
        for section in np.array_split(starts, 4):
            if intervals:
                section = section[section >= intervals[-1]+128]
            if not len(section):
                return []
            intervals.append(int(rng.choice(section)))
        return intervals


def exchange(a, b, side, own):
    """Swap actual raw hidden states; don't substitute already visible events.
    Keep actual body, input, immediate timers, neutral contact origin,
    and already released result tickets. Never copy a donor's body as HUD.
    """
    def pair(x, y):
        return (x, y) if side == 0 else (y, x)

    j = 1-side
    me, self_ext = a.frame.players[side], a.ext.players[side]
    mine = a.ext.v14[side] if a.ext.v14 else None
    if own:
        me = replace(me, **{k:getattr(b.frame.players[side], k)
                            for k in (*P._RESULT_FIGHTER, "cards")})
        self_ext = replace(self_ext, **{k:getattr(b.ext.players[side], k)
                                       for k in (*P._RESULT_EXT, "card_cost")})
        if me.character == 5:
            tail = self_ext.tail
            self_ext = replace(self_ext, tail=tail[:68]+b.ext.players[side].tail[68:70]+tail[70:])
        if mine and b.ext.v14:
            mine = replace(mine, **{k:getattr(b.ext.v14[side], k) for k in P._RESULT_HUD})
    f, e = (b.frame, b.ext) if own else (a.frame, a.ext)
    frame = replace(f, seq=a.frame.seq, players=pair(me, b.frame.players[j]),
                    objects=tuple(o for o in f.objects if o.owner == side)
                            +tuple(o for o in b.frame.objects if o.owner == j))
    hud = pair(mine, b.ext.v14[j]) if mine and b.ext.v14 else a.ext.v14
    ext = replace(e, seq=a.ext.seq, players=pair(self_ext, b.ext.players[j]),
                  objects=pair(e.objects[side], b.ext.objects[j]),
                  object_totals=pair(e.object_totals[side], b.ext.object_totals[j]), v14=hud)
    return replace(a, frame=frame, ext=ext, keys=pair(a.keys[side], b.keys[j]),
                   sealed=b.sealed if own else a.sealed)


def invariant(s, prev):
    if not prev.tau <= s.tau <= s.result_t <= s.t:
        raise AssertionError((s.t, s.tau, prev.tau, s.result_t))
    if s.pending and s.tau >= min(s.pending):
        raise AssertionError("pending contact crossed")
    result = next((i-1 for i in s.pending if s.at(i).sources[s.side]), s.t)
    if s.result_t != result:
        raise AssertionError("result barrier crossed")
    if s.tau-prev.tau > 3:
        raise AssertionError("more than three ticks in one step")
    if s.last_hit > prev.tau and prev.tau >= 0:
        if s.tau > s.last_hit or s.t-min(s.last_hit-1, s.tau) < 10:
            raise AssertionError("pre-hit catch-up crossed free-will boundary")
    elif prev.tau >= 0 and prev.tau >= s.t-s.delay:
        op = prev.at(prev.tau).frame.players[1-s.side]
        if op.untech <= s.t-prev.tau and prev.tau != s.tau:
            raise AssertionError("pursuit passed earliest tech")


def mutations(a, b, original, altered, targets):
    """Deliberately use present instead of public values, one column at a
    time on BOTH runs. A kill must come from the normal *bit* comparator.
    """
    def uncloaked(state):
        cur = state.history[-1]
        fresh = replace(state, result_t=state.t, tau=state.t,
                        wx=P._weather(P._Weather(), cur.frame, state.t),
                        revealed=(state.t, *cur.sealed))
        return P._view(fresh)

    ua, ub = uncloaked(original), uncloaked(altered)
    caught = []
    for k in targets:
        if ua[k] == ub[k]:
            continue
        try:
            require_equal(P.ActorView({**a, k: ua[k]}), P.ActorView({**b, k: ub[k]}))
        except AssertionError as exc:
            if exc.args[0] == [k]:
                caught.append(k)
    return caught


def perturb(track, donor, side, lag, remaining, stats, timings, witnesses):
    # Precompute both kinds of counterfactual wire samples. The entire prefix
    # up to the FINAL tau is identical. Re-run ALL transitions from there,
    # including result release and chase; never inject the answer (new tau).
    other = [exchange(u, v, side, False) for u, v in zip(track, donor, strict=True)]
    both = [exchange(u, v, side, True) for u, v in zip(track, donor, strict=True)]
    obs = P.PerceptionV15(side, lag)
    raw = [(u.frame, u.ext, u.keys) for u in track]
    stream = P.offline(raw, side, lag)
    snap, results = [], []
    for i, u in enumerate(track):
        prev = obs.snapshot()
        tic = time.perf_counter_ns()
        ref = obs.step(*raw[i][:2], sent=u.keys)
        elapsed = time.perf_counter_ns()-tic
        if i >= 96:
            timings.append(elapsed)
        same = next(stream)
        require_equal(ref, same)
        s = obs.snapshot()
        invariant(s, prev)
        snap.append(s)
        results.append(ref)
        if i < 96:
            continue
        alt = P.PerceptionV15(side, lag)
        alt.restore(snap[s.tau])
        for h in range(s.tau+1, i+1):
            rep = both[h] if h > s.result_t else other[h]
            if h > i-P.CONFIRM and h <= s.result_t and rep.contact:
                rep = replace(rep, sealed=donor[h].sealed)
            alt.advance(rep)
        changed = alt.view()
        stats["frames"] += 1
        stats["side_"+str(side)] += 1
        stats["lag_"+str(lag)] += 1
        stats["hidden_ticks"] += i-s.tau
        stats["pending_views"] += int(bool(s.pending))
        stats["multiple_pending"] += int(len(s.pending) > 1)
        stats["pursuit_steps"] += int(s.tau > prev.tau+1)
        stats["lag_at_most_two"] += int(i-s.tau <= 2)
        stats["short_blind_gap"] += int(not (s.wx.blind or s.opp_wx.blind) and s.tau <= s.last_blind)
        stats["stopped_ahead"] += int(s.tau == prev.tau and s.tau > i-lag)
        stats["sealed_changed"] += sum(track[h].sealed != donor[h].sealed for h in s.pending)
        stats["opp_objects_swapped"] += int(bool(u.ext.objects[1-side] or donor[i].ext.objects[1-side]))
        if ref.bits() != changed.bits():
            stats["different_views"] += 1
            if stats["different_views"] == 1:
                print("DIFFERENCE", side, track[i].frame.seq, [k for k in ref if ref[k] != changed[k]],
                      flush=True)
            continue
        if s.result_t < s.t and remaining:
            for name in mutations(ref, changed, s, alt.snapshot(), remaining):
                remaining.remove(name)
                witnesses[name] = [track[i].frame.seq, donor[i].frame.seq, side]
    obs.rewind(64)
    for u, expected in zip(raw[-64:], results[-64:], strict=True):
        require_equal(obs.step(*u[:2], sent=u[2]), expected)
    stats["restored"] += 64
    stats["offline"] += len(track)


def recordings(cache, root, count, seed):
    rng = np.random.default_rng(seed)
    seen = set()
    for i in rng.permutation(len(cache.shards)):
        s = cache.shards[i]
        if not (root/(s["stem"]+".npz")).is_file():
            continue
        data = Replay(cache, root, s)
        if data.digest in seen:
            continue
        starts = data.segments(rng)
        if not starts:
            continue
        seen.add(data.digest)
        yield data, starts
        if len(seen) == count:
            return
    raise RuntimeError("not enough distinct matched raw and extension records")



def result_controls(track):
    """Supplement donor mutations for rare/constant HUD fields with a controlled
    intervention at a real prefix. Every field is tested alone. No change to
    the *real* hidden branch inputs: the wrong read is at the output boundary.
    """
    import marshal
    ob = P.PerceptionV15()
    for u in track[:80]:
        ob.advance(u)
    prefix = ob.snapshot()
    kills = {}
    targets = set(P._RESULT) | {"me.tail4.2"} | {k for k in P.OBJECT_CLOCKS if k.startswith("me.")}

    def materialize(variant, wx, disp, cnt):
        sample = track[80]
        m, q = sample.frame.players
        e, foe = sample.ext.players
        # Use two sentinel values for dormant/replay-absent channels. Never
        # change an immediate body, sent keys, or the observable contact bit.
        k = int(variant)
        m = replace(m, **{key:10+k for key in P._RESULT_FIGHTER},
                    character=5, cards=(200+k, 0, 65535, 65535, 65535))
        e = replace(e, **{key:(bytes([k])*16 if key == "skills" else 1+k)
                                       for key in P._RESULT_EXT}, card_cost=(4-2*k, 1, 65535, 65535, 65535),
                    tail_len=96, tail=bytes(68)+bytes([k,0])+bytes(90))
        hud = wire.ExtPlayerV14(**{key:bytes([k])*16 if key == "skill_levels_raw" else k
                                   for key in P._RESULT_HUD})
        box = ((1,2,3,4+k),)
        obj = wire.ExtObject(**{key:box if key in ("hurt", "attack", "attack_rot_box") else 1+k
                                for key in P.OBJECT_FIELDS})
        f = replace(sample.frame, players=(m,q), match_state=2+k, weather=wx, displayed_weather=disp,
                    weather_counter=cnt, current_round=k, p1_wins=k, p2_wins=1-k)
        ext = replace(sample.ext, players=(e, foe), objects=((obj,),()),
                      v14=(hud,wire.ExtPlayerV14()))
        source = replace(sample, frame=f, ext=ext, sources=(True,False), contact=True,
                         sealed=(P.HIT if k else P.BLOCK, 0), projectile=(True,False))
        obs = P.PerceptionV15()
        obs.restore(prefix)
        obs.advance(source)
        safe = obs.view()
        state = obs.snapshot()
        # Deliberate early reveal; using c rather than the stored result
        # barrier must not affect any other field in the comparison.
        fresh = replace(state, result_t=80, revealed=(80,*source.sealed),
                        wx=P._weather(P._Weather(), f, 80),
                        counters=state.counters[:-1]+(cnt,))
        opened = dict(P._view(fresh))
        # The barrier itself has no raw payload. Model the timing bug:
        # unlock the source timestamp immediately on hit, but not on guard.
        opened["result_t"] = 80 if k else safe["result_t"]
        return safe, opened

    for trial, (a,b) in enumerate((((21,1,810),(2,2,20)), ((21,13,900),(21,2,120)),
                                    ((11,11,310),(0,0,920)))):
        x, px = materialize(False, *a)
        y, py = materialize(True, *b)
        require_equal(x, y)
        for name in targets-kills.keys():
            key = name
            if name.startswith("me.objects."):
                key = "me.objects"
                pos = P.OBJECT_FIELDS.index(name.split(".")[-1])
                template = px[key][0]
                vals = [(template[:pos]+(row[key][0][pos],)+template[pos+1:],) for row in (px,py)]
            elif name == "me.tail4.2":
                key = "me.tail4"
                vals = [x[key][:2]+(row[key][2],)+x[key][3:] for row in (px,py)]
            else:
                vals = px[key], py[key]
            if marshal.dumps(vals[0], 2) == marshal.dumps(vals[1], 2):
                continue
            try:
                require_equal(P.ActorView({**x,key:vals[0]}), P.ActorView({**y,key:vals[1]}))
            except AssertionError as exc:
                if exc.args[0] == [key]:
                    kills[name] = trial
    return dict(targets=sorted(targets), kills=kills, missed=sorted(targets-kills.keys()))


def scan_replays(args):
    totals, timings, evidence = Counter(), [], []
    # Natural donor changes; result_controls additionally covers cold /
    # absent columns and individual object columns, one intervention per test.
    remaining = set("me.hits me.damage me.spirit me.card_gauge me.card_count me.cards "
                    "me.card_cost me.objects me.combo_limit me.combo_rate me.correction "
                    "me.hp me.limit me.untech me.max_spirit me.spirit_regen_delay me.time_with_broken_orb "
                    "me.front_cost me.front_ready me.skills me.graze_timer "
                    "opp.hp opp.spirit opp.limit opp.untech opp.action opp.frame opp.hitstop "
                    "opp.cards opp.card_gauge opp.card_count opp.card_cost opp.correction "
                    "opp.objects opp.tail4 opp.x opp.y opp.vx opp.vy weather_counter revealed".split())
    previous = None
    for rec, starts in recordings(RawWireCache(args.cache), args.ext, args.matches+1, args.seed):
        tracks = [list(rec.read(start-96, start+128)) for start in starts]
        if not previous:
            controls = result_controls(tracks[0])
        if previous:
            name, slices = previous
            stats, kills = Counter(), {}
            for n, (track, donor) in enumerate(zip(tracks, slices)):
                for side in (0, 1):
                    perturb(track, donor, side, 10+(len(evidence)+n+side)%5, remaining,
                            stats, timings, kills)
            totals.update(stats)
            evidence.append(dict(match=rec.id, rep_sha256=rec.digest, donor=name,
                                 starts=starts, stats=stats, mutant_kills=kills))
            if len(evidence)%10 == 0:
                print("perturb", len(evidence), totals["frames"], "unkilled", sorted(remaining), flush=True)
        previous = rec.id, tracks
    return dict(totals=totals, mismatches=totals["different_views"], unobserved_mutations=sorted(remaining),
                result_controls=controls,
                module_sha256=hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest(),
                latency_us=dict(zip(("p50", "p99"), np.percentile(timings, [50, 99])/1000)),
                seed=args.seed, frames_per_match=512, evidence=evidence)


def candidates(rec, side):
    """Independent labels from fighter actions & combo/damage/guard edges.
    Not based on the clock, classifier or any guessed outcome from sense().
    """
    a = rec.u[:, side, 0].astype(int)
    b = rec.u[:, 1-side, 0].astype(int)
    hits = rec.u[:, side, 8].astype(int)
    guard = (b >= 150) & (b <= 166)
    stun = (b >= 50) & (b <= 96)
    hit = stun & (np.diff(hits, prepend=0) > 0)
    chip = np.diff(rec.cache.p_i16[rec.a:rec.a+rec.n, 1-side, 0].astype(int), prepend=10000) < 0
    drain = np.diff(rec.u[:, 1-side, 4].astype(int), prepend=1000) < 0
    defend = guard & (~np.roll(guard, 1) | drain | chip)
    for i in np.flatnonzero(hit | defend).tolist():
        if i < 30 or i+8 >= rec.n or not rec.live[i-1:i+9].all():
            continue
        if not 300 <= a[i] < 600:
            continue
        if guard[i-1] or stun[i-1] or (hit[i] and hits[i] > 1):
            kind = "followup"
        elif a[i] < 400:
            if rec.cache.p_f32[rec.a+i, side, 1] > 0:
                continue
            kind = "melee"
        else:
            kind = "shot" if a[i] < 500 else "skill"
        yield i, kind, int(hit[i])


_NOW = tuple(k for k, c in P.FIELD_CLOCKS.items() if c == P.Clock.NOW)
_CHECK = ("me.hitstop", "me.x", "me.y", "me.spirit", "me.hits", "me.frame", "me.action",
          "me.card_gauge", "opp.card_gauge", "weather_counter", "can_cancel_now")


def scan_values(view, raw, side):
    """Include grouped and single components. Use levels and pre-contact deltas."""
    values = {k: view[k] for k in (*_NOW, *_CHECK)}
    for k in ("btn_held_frames", "me.tail4", "me.sanae_cd"):
        for j, v in enumerate(values[k] or (None, None)):
            values[f"{k}.{j}"] = v
    values["raw.hits"] = raw.frame.players[side].hits
    for name, who in (("me", side), ("opp", 1-side)):
        pl = raw.ext.players[who]
        values["raw."+name+".gauge"] = 500*pl.card_count+pl.card_gauge
    return values


def _symbol(name, v, *, delta=False):
    if isinstance(v, tuple):
        return tuple(_symbol(name, elem, delta=delta) for elem in v)
    if v is None:
        return None
    if name == "t":
        return v//600
    if name in ("me.x", "me.y"):
        return round(v/(4 if delta else 64))
    if name.startswith("me.tail4"):
        return round(v*100)
    if name.startswith("me.sanae_cd"):
        return v//10 if not delta else v
    if name.startswith("btn_held_frames") or name == "prefix_frames":
        return max(-20, min(20, v))
    return v


def _diff(a, b):
    if a is None or b is None:
        return None
    if isinstance(a, tuple):
        if len(a) != len(b):
            return None
        return tuple(_diff(x, y) for x, y in zip(a, b))
    return a-b


def score(entries):
    # Fixed count lookup, not a fitted model. One vote per event. For each
    # prediction exclude the *entire* fold containing the replay being scored.
    counts, held, labels = Counter(), Counter(), Counter()
    cache = []
    for fold, y, feature in entries:
        counts[feature, y] += 1
        held[fold, feature, y] += 1
        labels[fold, y] += 1
        cache.append((fold, y, feature))
    wins = sum(y for _, y, _ in cache)
    majority = max(wins, len(cache)-wins)
    correct = 0
    for fold, y, feature in cache:
        pos = counts[feature, 1] - held[fold, feature, 1]
        neg = counts[feature, 0] - held[fold, feature, 0]
        if pos == neg:
            pos = wins-labels[fold, 1]
            neg = len(cache)-wins-labels[fold, 0]
        correct += int((pos > neg) == y)
    return round(100*(correct-majority)/len(cache), 4)


def score_groups(group):
    fields = group[0][2][0].keys()
    output = {}
    # Do not subtract this from the mandated blind-guess scores. The context
    # control distinguishes selecting a high-conversion move from a change
    # to its animation caused by the hidden outcome.
    labels = [(f, y, (v[0]["me.character"],v[0]["me.action"],v[0]["me.sequence"],
                      v[0]["me.frame"],v[0]["me.hits"] > 0))
              for f,y,v in group]
    prior = score(labels)
    for k in fields:
        delta = k not in ("prefix", "t", "me.character")
        gains = {}
        for mode in (("level", "delta") if delta else ("level",)):
            sequences = []
            for fold, y, values in group:
                pre = values[0][k]
                sequence = tuple(_symbol(k, _diff(s[k], pre) if mode == "delta" else s[k],
                                         delta=mode == "delta") for s in values[1:])
                sequences.append((fold, y, sequence))
            gains[mode] = [score((f, y, seq[i]) for f, y, seq in sequences) for i in range(9)]
            gains[mode+"_trajectory"] = [score(sequences)]
        output[k] = dict(max_pp=max(max(v) for v in gains.values()), by_offset_pp=gains)
        if output[k]["max_pp"] > 3 and k in _NOW:
            output[k]["before_pp"] = score((f,y,_symbol(k,v[0][k])) for f,y,v in group)
            output[k]["worst_after_context_pp"] = max(
                score((f,y,(base,_symbol(k,v[1+i][k]))) for (f,y,base),(_,_,v)
                      in zip(labels,group)) - prior for i in range(9))
    hits = sum(y for _, y, _ in group)
    return dict(hits=hits, blocks=len(group)-hits, blind_pct=100*max(hits/len(group), 1-hits/len(group)),
                prior_move_pp=prior,
                fields=output)


def _start_scan(cache, ext):
    global _cache, _ext
    low_priority()
    _cache, _ext = RawWireCache(cache), ext


def _one_match(s):
    from collections import deque
    rec = Replay(_cache, _ext, s)
    groups, missed = defaultdict(list), Counter()
    queued = [dict(), dict()]
    needed = [set(), set()]
    for side in (0, 1):
        for i, kind, y in candidates(rec, side):
            queued[side][i+8] = kind, y
            needed[side].update(range(i-1, i+9))
    # Continuous match clocks, independent of event selection. Skip only
    # construction of views not used by any test.
    values = [deque(maxlen=10), deque(maxlen=10)]
    clocks = [P.PerceptionV15(i) for i in (0, 1)]
    events = []
    for i, u in enumerate(rec.read(0, rec.n)):
        for side in (0, 1):
            obs = clocks[side]
            obs.advance(u)
            if i not in needed[side]:
                continue
            values[side].append(scan_values(obs.view(), u, side))
            if i in queued[side]:
                kind, y = queued[side][i]
                data = tuple(values[side])
                if data[0]["t"] != i-9 or len(data) != 10:
                    raise AssertionError("non-contiguous scan")
                if not obs.snapshot().at(i-8).sources[side]:
                    missed[kind] += 1
                groups[kind].append((y, data))
                events.append([i-8, side, kind, y])
    return rec.digest, groups, missed, events


def scan_leaks(args):
    from concurrent.futures import ProcessPoolExecutor
    groups = defaultdict(list)
    evidence = []
    missed = Counter()
    shards = RawWireCache(args.cache).shards
    rng = np.random.default_rng(args.seed)
    selected = [shards[i] for i in rng.permutation(len(shards))
                if (args.ext/(shards[i]["stem"]+".npz")).is_file()][:args.matches]
    seen = set()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_start_scan,
                             initargs=(args.cache, args.ext)) as pool:
        for n, (digest, local, misses, events) in enumerate(pool.map(_one_match, selected)):
            if digest in seen:
                raise ValueError("duplicate replay")
            seen.add(digest)
            for kind, group in local.items():
                groups[kind].extend((n % 5, y, data) for y, data in group)
            missed.update(misses)
            evidence.append(dict(match=selected[n]["match_id"], rep_sha256=digest, fold=n%5, events=events))
            if n%10 == 9:
                print("leak", n+1, {k:len(v) for k,v in groups.items()}, "missing", dict(missed), flush=True)
    if set(groups) != {"melee", "shot", "skill", "followup"}:
        raise ValueError("missing cohort")
    return dict(registered_now=_NOW, seed=args.seed, evidence=evidence, sensor_misses=missed,
                module_sha256=hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest(),
                groups={k:score_groups(v) for k, v in groups.items()})




def _measure_body(s):
    rec = Replay(_cache, _ext, s)
    stats = Counter()
    coverage = Counter()
    objects = Counter()
    clocks = [P.PerceptionV15(i) for i in (0, 1)]
    for t, sensor in enumerate(rec.read(0, rec.n)):
        for side, obs in enumerate(clocks):
            prev = obs.snapshot()
            obs.advance(sensor)
            state = obs.snapshot()
            invariant(state, prev)
            if not t or not rec.live[t]:
                continue
            p, q = sensor.frame.players[side], sensor.frame.players[1-side]
            a, b = prev.history[-1].frame.players[side], prev.history[-1].frame.players[1-side]
            stale = t-state.body_t
            kind = ("stun" if 50 <= p.action <= 166 else "free" if p.action < 50 or 200 <= p.action < 300
                    else "attack" if p.action >= 300 else "other")
            for bucket in ("all", kind, "c"+str(p.character), f"c{p.character}.{kind}"):
                stats[bucket+".n"] += 1
                if stale:
                    stats[bucket+".stale"] += 1
                    stats[bucket+".5plus"] += int(stale >= 5)
            if stale:
                c = state.body_t+1
                source = state.at(c)
                if c not in state.pending or not source.sources[side]:
                    raise AssertionError("not an own attack")
                # Verify the clock against the move before the exception,
                # not against victim flags or the realized result.
                at_branch = obs._ring[-(t-c+1)]
                before = at_branch.at(at_branch.body_t) or source
                owner = before.frame.players[side]
                if not P.body_exception(owner.character, owner.action, source.projectile[side]):
                    stats["outside_exceptions"] += 1
                coverage[f"{owner.character}:{owner.action}"] += 1
            if state.last_hit > prev.tau and state.tau > prev.tau:
                for index in range(prev.tau+1, state.tau+1):
                    if index < state.last_hit:
                        stats["pre_hit_published"] += 1
                        stats["pre_hit_under10"] += int(t-index < 10)
                    else:
                        stats[f"hit_reached_at_{t-index}"] += 1
            if t >= 30 and 50 <= q.action <= 96 and q.untech > 0 and q.y > 0:
                stats["air_frames"] += 1
                stats["air_age_le_9"] += int(t-state.tau <= 9)
            events = {
                "combo": p.hits > a.hits or p.damage > a.damage,
                "hp": 50 <= q.action <= 166 and q.hp < b.hp,
                "stun": 50 <= q.action <= 96 and not 50 <= b.action <= 166,
                "block": 150 <= q.action <= 166 and not 50 <= b.action <= 166,
            }
            for name, active in events.items():
                if active:
                    stats["out."+name] += 1
                    stats["out."+name+".miss"] += int(state.result_t == t)
            if sensor.sources[1-side]:
                if not state.contact:
                    raise AssertionError("incoming contact muted")
                if sensor.sources[side]:
                    stats["trade"] += 1
                    if state.result_t == t:
                        raise AssertionError("trade bypass")
                elif prev.result_t < t-1 and state.result_t < t:
                    stats["incoming.overlap"] += 1
                else:
                    tag = {1:"hit", 2:"block"}.get(sensor.sealed[1-side], "other")
                    if any(o.collision_type == 6 for o in sensor.ext.objects[1-side]):
                        tag = "graze"
                    stats["incoming."+tag] += 1
                    # Full fresh extraction, not just a check on an age flag.
                    current = P._body(sensor, sensor, side, state.wx, state.wx.blind)
                    view = obs.view()
                    if (state.body_t != t or state.result_t != t or
                            any(view["me."+k] != v for k,v in current.items())):
                        stats["incoming.frozen"] += 1
            if sensor.sources[side] and sensor.projectile[side]:
                objects["outgoing_object"] += 1
    return dict(id=rec.id, sha256=rec.digest, counts=stats, by_exception=coverage, **objects)


def scan_body(args):
    """Same cohort and activity bins as the independent check_01.py."""
    import random
    from concurrent.futures import ProcessPoolExecutor
    candidates = [s for s in RawWireCache(args.cache).shards if (args.ext/(s["stem"]+".npz")).is_file()]
    random.Random(77).shuffle(candidates)
    selected = [s for s in candidates if {s["p1_char"],s["p2_char"]} & {5,18}][:200]
    selected += [s for s in candidates if not {s["p1_char"],s["p2_char"]} & {5,18}][:100]
    total, names, detail = Counter(), Counter(), []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_start_scan,
                             initargs=(args.cache,args.ext)) as pool:
        for i, row in enumerate(pool.map(_measure_body, selected),1):
            total.update(row["counts"])
            names.update(row["by_exception"])
            detail.append(row)
            if not i%25:
                print("body", i, total["all.n"], total["all.stale"], flush=True)
    if len({v["sha256"] for v in detail}) != 300:
        raise ValueError("need 300 unique matches")
    return dict(totals=total, by_exception=names, evidence=detail,
                module_sha256=hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest())


def move_cases():
    """Command census. Record input aliases too, but never credit an unexecuted ID."""
    from soku_ai.skill_table import SKILL_SLOT_MOTION
    from soku_ai import tables_v14 as tables
    for c in (5, 18):
        def case(name, kind, keys, ids, gap=56, *, dummy=0, length=98, **kw):
            return dict(char=c, name=f"{c}-{name}", kind=kind, keys=keys, ids=list(ids),
                        gap=gap, air=dummy, length=length, **kw)

        # Air actions: attack on ascent, before the dummy can fall out of reach.
        jump = {i: (8, 0) for i in range(6)}
        for d, a in ((5, 300), (6, 302), (2, 303), (3, 304), (4, 330)):
            yield case(f"{d}A", "melee", {0: (d, 1)}, [a])
        yield case("f5A", "melee", {0: (5, 1)}, [301], 115 if c == 5 else 140)
        if c == 5:
            yield case("f2A", "melee", {0: (2, 1)}, [311], 115)
        for d, a in ((5, 306), (6, 307), (2, 308), (8, 309)):
            yield case(f"j{d}A", "air", {**jump, 9: (d, 1)}, [a], 63, dummy=79 if d != 2 else 0)
        if c == 18:
            yield case("j2A-press", "air", {**jump, **{i:(2, 1) for i in range(11, 47)}},
                       [308, 310], 64)
        for b, a in ((1, 305), (2, 408), (4, 418)):
            yield case("66"+"ABC"[b.bit_length()-1], "dash",
                       {0: (6, 0), 1: (5, 0), **{i: (6, 0) for i in range(2, 8)}, 8: (6, b)}, [a], 128)
        inputs = (0, 20, 39, 62, 90) if c == 5 else (0, 24, 54, 79)
        for j in range(1, len(inputs)):
            yield case("5"+"A"*(j+1), "string", {t:(5, 1) for t in inputs[:j+1]},
                       [319+j], 54, target_after=inputs[j], length=inputs[j]+60, x=1162)
        for sky in (False, True):
            for button, bit in (("B", 2), ("C", 4)):
                for d in (5, 6, 2, 3, 4, 1, 7, 8, 9):
                    seq = {**jump, 9:(d, bit)} if sky else {0:(d, bit)}
                    yield case(("j" if sky else "")+str(d)+button, "shot", seq, range(400, 420),
                               90 if d != 6 else 158, dummy=110 if sky and d not in (1,2,3) else 0)
        for slot, motion in SKILL_SLOT_MOTION[c].items():
            for alt in range(3):
                base = 500+slot*20+alt*5
                skills = [0]*4+[255]*12
                if alt:
                    skills[slot], skills[slot+4*alt] = 255, 1
                for sky in (False, True):
                    if sky and not any(tables.act_row(c, base+b) for b in (2,3)):
                        continue
                    for btn, bit in (("B", 2), ("C", 4)):
                        seq = jump.copy() if sky else {}
                        path = "252" if motion == "22" else motion
                        for j, digit in enumerate(path):
                            seq[(9 if sky else 0)+j] = (int(digit), bit if j == 2 else 0)
                        gap = 150 if motion == "236" else 63
                        yield case(f"{'j' if sky else ''}{motion}-{alt}{btn}", "skill", seq,
                                   [base+2*sky, base+2*sky+1], gap, dummy=90 if sky else 0,
                                   skills=skills, length=135)
        for cid in range(200, 250):
            row = tables.card_row(c, cid)
            if not row:
                continue
            for sky in (False, True):
                if sky and not tables.CARD_HAS_AIR_ACT_V14[row]:
                    continue
                keys = {**jump, 9:(5, 32)} if sky else {0:(5, 32)}
                yield case(f"{'j' if sky else ''}SC{cid}", "spell", keys, [cid+400+50*sky],
                           70, dummy=85 if sky else 0, length=240, hand=[cid,0,0,0,0])


def _collect_move(folder, lane, case):
    """Two fresh native processes. Only P2 can differ; no edited traces."""
    folder.mkdir(exist_ok=False)
    pair = []
    onset = None
    away = 1
    for defend in (False, True):
        def guard(t):
            if t < case.get("target_after", 0):
                return (1, 0, 0) if t >= 6 else ZERO
            return (away, int(case.get("low_guard",False)), 0) if defend and t >= onset else ZERO

        opts = {k:case[k] for k in ("gap","air","length","skills","hand","x") if k in case}
        start, trace = play(case["char"], case["keys"], guard, lane=lane, **opts)
        seq = trace[start:]
        if not defend:
            onset = next((t for t,(f,e,*_) in enumerate(seq) if t >= case.get("target_after",0)
                          and (f.players[0].hits or 50 <= f.players[1].action <= 96
                               or any(o.collision_type == 1 for o in e.objects[0]))), len(seq))
            a, b = trace[start+onset-1][0].players
            away = 1 if b.x >= a.x else -1
            # Even non-hitting moves get a real guard attempt.
            if onset == len(seq):
                onset = case.get("target_after", 0)
        path = folder/("guard.wire.gz" if defend else "hit.wire.gz")
        digest = save_trace(path, trace)
        actions = sorted({f.players[0].action for f,*_ in seq if f.players[0].action >= 300})
        reaction = next(((t, f.players[1].action) for t,(f,*_) in enumerate(seq)
                         if t >= case.get("target_after", 0) and 50 <= f.players[1].action <= 166), None)
        pair.append(dict(start=start, file=path.name, sha256=digest, actions=actions,
                         reaction=reaction, hp=seq[-1][0].players[1].hp))
    write_json(folder/"pair.json", dict(case=case, pair=pair, onset=onset))
    print(case["name"], [r["actions"] for r in pair], [r["reaction"] for r in pair], flush=True)


def _move_lane(job):
    lane, base, out, cases = job
    os.environ.update(SOKU_AI_ROOT=str(base), SOKU_L5_TEST="1")
    low_priority(base)
    for case in cases:
        folder = out/case["name"]
        try:
            _collect_move(folder, lane, case)
        except Exception as exc:
            write_json(folder/"error.json", dict(error=repr(exc)))
            print(case["name"], "ERROR", exc, flush=True)
            if "external th123" in str(exc):
                raise


def collect_moves(args):
    """Use private copies only. Sharing .dat within this *new* tree saves disk IO."""
    from concurrent.futures import ProcessPoolExecutor
    from soku_ai.trial_l5_native import IMMUTABLE, DLL
    out = args.out.resolve()
    cases = list(move_cases())
    if args.cases:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        for case in cases:
            case["keys"] = {int(t):v for t,v in case["keys"].items()}
    if len(set(c["name"] for c in cases)) != len(cases) or not 1 <= args.workers <= 12:
        raise ValueError("duplicate move / bad pool width")
    if any(not c["name"].replace("-", "").isalnum() for c in cases):
        raise ValueError("not a move name")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"manifest.json", dict(bridge=hashlib.sha256(DLL.read_bytes()).hexdigest(), cases=cases))
    lanes = min(len(cases), args.workers)
    with private_worker(args.native, out):
        base = Path(os.environ["SOKU_AI_ROOT"])
        src = base/"runtime_headless"

        def copy(src_file, dest_file):
            if Path(src_file).relative_to(src).as_posix() in IMMUTABLE:
                os.link(src_file, dest_file)
            else:
                shutil.copyfile(src_file, dest_file)

        jobs = []
        for i in range(lanes):
            shutil.copytree(src, base/f"runtime_headless_worker{i+1}", copy_function=copy)
            jobs.append((i+1, base, out, cases[i::lanes]))
        with ProcessPoolExecutor(max_workers=lanes) as pool:
            list(pool.map(_move_lane, jobs))



def _body_signature(row):
    f, e = row[:2]
    return {k: getattr(source, k) for source, fields in (
        (f.players[0], P.BODY_FIGHTER), (e.players[0], P.BODY_EXT),
        (e.v14[0], P.BODY_HUD)) for k in fields}


def _verify_move(folder):
    import marshal
    result = json.loads((folder/"pair.json").read_text(encoding="utf-8"))
    spec = result["case"]
    one, two = result["pair"]
    t = one["start"]+result["onset"]
    rows = []
    for item in (one, two):
        fn = folder/item["file"]
        if hashlib.sha256(fn.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"trace modified: {fn}")
        rows.append(list(load_trace(fn)))
    x, y = rows
    if any(a[2] != b[2] for a,b in zip(x, y, strict=True)):
        raise ValueError("input mismatch")
    actual = sorted({u[0].players[0].action for u in x[:t+1] if u[0].players[0].action in spec["ids"]})
    trace = dict(actions=one["actions"], executed=actual, onset=result["onset"])
    if result["onset"] and t+9 >= len(x):
        trace["reason"] = "short_tail"
        return trace
    if not result["onset"]:
        trace["reason"] = "no_hit" if set(spec["ids"]).intersection(one["actions"]) else "no_request_match"
        return trace
    last_attack = next((f.players[0].action for f, *_ in reversed(x[:t+1])
                        if f.players[0].action >= 300), None)
    if not actual or last_attack not in actual:
        trace["reason"] = "different_move"
        return trace
    if (not 50 <= x[t][0].players[1].action <= 96 or not 150 <= y[t][0].players[1].action <= 166
            or next((i for i,(a,b) in enumerate(zip(x,y)) if a[3] != b[3]), None) != t):
        trace["reason"] = "no_opposite_outcome"
        return trace
    branch = {}
    for i in range(t,t+9):
        a,b = _body_signature(x[i]), _body_signature(y[i])
        for k in a:
            if marshal.dumps(a[k], 2) != marshal.dumps(b[k], 2):
                branch.setdefault(k, i-t)
    # Replay exactly the delivered inputs and complete birth-to-reveal history.
    vx, vy = (list(P.offline((f,e,(k1,k2)) for f,e,k1,k2 in seq[:t+10])) for seq in rows)
    diff, fields = first_difference(vx, vy)
    receipt = [v[t+9]["revealed"] for v in (vx,vy)]
    trace.update(pre_action=x[t-1][0].players[0].action, tested=last_attack, body_differences=branch,
                 first_difference=diff-t if diff is not None else None, fields=fields,
                 reveals=receipt, reason="paired",
                 passed=(diff == t+9 and receipt == [(t,P.HIT,0),(t,P.BLOCK,0)]))
    return trace


def assess_moves(folder):
    """Keep every attempt including setup failures. Never select only passing pairs."""
    cases, results = {}, {}
    for path in sorted(folder.glob("moves*/manifest.json")):
        for spec in json.loads(path.read_text(encoding="utf-8"))["cases"]:
            sub = path.parent/spec["name"]
            key = f"{path.parent.name}/{spec['name']}"
            cases[key] = spec
            results[key] = _verify_move(sub) if (sub/"pair.json").exists() else dict(reason="not_recorded")
    return dict(cases=cases, results=results, module_sha256=hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("perturb", "leaks", "collect-native", "collect-second", "check-native", "collect-moves", "check-moves", "body"))
    parser.add_argument("--cases", type=Path, help="explicit additional private move scenarios")
    parser.add_argument("--out", type=Path, required=True, help="fresh output filename or capture directory")
    parser.add_argument("--cache", type=Path, default=ROOT.parent/"soku-ai/data/cache/shards_v3_raw")
    parser.add_argument("--ext", type=Path, default=ROOT.parent/"soku-ai/data/ext_corpus_v2")
    parser.add_argument("--native", type=Path, help="source private headless tree, or recorded pair directory")
    parser.add_argument("--seed", type=int, default=1501)
    parser.add_argument("--matches", type=int, default=208)
    parser.add_argument("--workers", type=int, default=4, help="low-priority match readers (leaks only)")
    args = parser.parse_args()
    low_priority()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.mode == "collect-moves":
        collect_moves(args)
        return
    if args.mode in ("collect-native", "collect-second"):
        collect_native(args.native, args.out, followup=args.mode == "collect-second")
        return
    if args.mode == "body":
        result = scan_body(args)
        ok = not any(result["totals"][k] for k in
                     ("outside_exceptions","pre_hit_under10","incoming.frozen"))
    elif args.mode == "check-moves":
        result = assess_moves(args.native)
        paired = [v for v in result["results"].values() if v["reason"] == "paired"]
        ok = bool(paired) and all(v["passed"] for v in paired)
    elif args.mode == "check-native":
        result = assess_native(args.native)
        expected = {f"{ch}-{kind}" for ch in (5, 18) for kind in ("melee", "chain", "shot", "skill")}
        ok = (set(result) in (expected | {"18-tech"}, {"5-second", "18-second"})
              and all(v["passed"] for v in result.values()))
    elif args.mode == "perturb":
        result = scan_replays(args)
        ok = (result["mismatches"] == 0 and args.matches >= 200 and args.matches*512 >= 100000
              and not result["unobserved_mutations"] and not result["result_controls"]["missed"])
    else:
        result = scan_leaks(args)
        ok = True  # diagnostic only; >3 pp requires field-by-field human review
        for name, cohort in result["groups"].items():
            print(name, {k:v["max_pp"] for k,v in cohort["fields"].items() if v["max_pp"] > 3})
    write_json(args.out, result)
    if not ok:
        raise SystemExit("gate failed; see raw result")


if __name__ == "__main__":
    main()



