"""Checks of the V15 inputs against recordings: sources, unknown bits, mirror, rollback, V14, health, speed.

python scripts/v15_feature_probe.py <mode> --out DIR [--jobs 4] [--matches N]
Reads recordings only. No engine, no training.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"scripts")]

import v15_leak_scan as S                                              # noqa: E402
from soku_ai import features_v15 as F, perception_v15 as P, protocol as wire, v15_action as X   # noqa: E402
from soku_ai.live_v15 import LiveV15, can_start                                   # noqa: E402

CACHE = Path("D:/thsoku/soku-ai/data/cache/shards_v3_raw")
EXT = Path("D:/thsoku/soku-ai/data/ext_corpus_v2")
_WIRE = None


def cache():
    global _WIRE
    if _WIRE is None:
        S.low_priority()
        _WIRE = S.RawWireCache(CACHE)
    return _WIRE


def pick(count, seed, chars=None, foes=None):
    """[(shard index, side)] of matches with a wanted character on my side."""
    c, out = cache(), []
    order = list(range(len(c.shards)))
    random.Random(seed).shuffle(order)
    for k in order:
        s = c.shards[k]
        if not (EXT/(s["stem"]+".npz")).exists():
            continue
        ch = [int(x) for x in c.p_i8[s["frame_start"]+600, :, 1]]
        for side in (0, 1):
            if (chars is None or ch[side] in chars) and (foes is None or ch[1-side] in foes):
                out.append((k, side))
                break
        if len(out) == count:
            break
    return out


def open_match(k):
    c = cache()
    return S.Replay(c, EXT, c.shards[k])


def begin(r, side, a):
    """The last frame up to `a` on which a seat may attach."""
    while a and not can_start(r.packet(a)[0], side):
        a -= 1
    return a


def drive(plan, rng):
    """A legal random answer, so that prefixes and holds occur."""
    if plan.root is None:
        return ()
    root = rng.choice(plan.root.choices) if rng.random() < .3 else (
        "wait" if "wait" in plan.root.choices else "none")
    if root in ("none", "drop"):
        return (root, rng.choice(X.STICKS), rng.choice(X.CHORDS), rng.choice(X.HOLDS))
    return (root,)


def views(packets, side, seed=0, delay=12):
    pv, ex, rng = P.PerceptionV15(side, delay), X.Executor(), random.Random(seed)
    for f, e in packets:
        mine = ex.state.last
        v = ex.inputs(pv.step(f, e, sent=(mine, X.ZERO) if not side else (X.ZERO, mine)))
        plan = ex.plan(v)
        yield v, plan
        ex.step(v, drive(plan, rng))


def bits(out):
    return b"".join(out[k].tobytes() for k in sorted(out))


# ---- 4 registry: change one view field, only declared columns may move
def _changed(v, key):
    """A plausible different value of the same type, or None if there is nothing to change."""
    x = v[key]
    if key in ("t", "tau", "result_t", "me.character", "opp.character", "me.skills", "opp.skills", "revealed"):
        return None
    if x is None:
        return None
    if isinstance(x, bool):
        return not x
    if isinstance(x, (int, float)):
        d = {"me.face": -2*x, "opp.face": -2*x, "me.action": 3, "opp.action": 3, "match_state": 1, "w_vis": 1}
        return type(x)(x+d.get(key, 7))
    if key.endswith(".objects"):
        return tuple((o[0]+9., o[1]+9., *o[2:]) for o in x) if x else None
    if key in ("active_effects", "forecast_effects"):
        return tuple(1.0-e for e in x)
    if key.endswith(("attack", "hurt", "attack_rot_box")):
        return tuple(tuple(z+5 for z in b) for b in x)
    if key.endswith(".tail4"):
        return tuple(None if z is None else z+.25 for z in x)
    if key.endswith(".cards"):
        return (x[1], x[0], *x[2:])
    if key == "prefix":
        return (2,) if x != (2,) else (6,)
    if isinstance(x, tuple) and x and all(isinstance(z, (int, float)) for z in x):
        return tuple(z+3 for z in x)
    return None


def _sources(job):
    k, side = job
    r = open_match(k)
    a, bad, moved = F.FeaturesV15(side), Counter(), Counter()
    rng = random.Random(k)
    names = {b: [c.name for c in cols] for b, cols in F.REGISTRY.items()}
    declared = {b: [set(c.sources) for c in cols] for b, cols in F.REGISTRY.items()}
    start = begin(r, side, rng.randrange(300, max(301, r.n-4000)))
    for i, (v, plan) in enumerate(views((r.packet(j) for j in range(start, start+1500)), side, k)):
        s = a.snapshot()
        base = a.step(v, plan)
        if i < 60 or rng.random() > .03:
            continue
        for key in P.FIELD_CLOCKS:
            new = _changed(v, key)
            if new is None or new == v[key]:
                continue
            b = F.FeaturesV15(side)
            b.restore(s)
            try:
                out = b.step(P.ActorView({**v, key: new}), plan)
            except Exception as err:               # an impossible combination is not a finding by itself
                bad[f"{key} raised {type(err).__name__}: {err}"] += 1
                continue
            for block in F.REGISTRY:
                x, y = base[block].reshape(-1), out[block].reshape(-1)
                for j in np.flatnonzero(x != y).tolist():
                    moved[key] += 1
                    if key not in declared[block][j]:
                        bad[f"{key} -> {block}.{names[block][j]}"] += 1
    return bad, moved


def sources(args):
    bad, moved = Counter(), Counter()
    for b, m in pool(args, _sources, pick(args.matches, 11, (5, 18))):
        bad += b
        moved += m
    used = {s for cols in F.REGISTRY.values() for c in cols for s in c.sources}
    ids = {s for v in F.INT_BLOCKS.values() for t in v for s in t.split()}
    unread = sorted(set(P.FIELD_CLOCKS)-used-ids)
    return dict(ok=not bad, undeclared=bad.most_common(60), fields_that_moved_something=len(moved),
                never_moved=sorted(k for k in used-set(moved) if k in P.FIELD_CLOCKS), fields_not_used=unread)


# ---- unknown bits, mirror image, seat swap
def _mirror(f, e):
    w = F.WIDTH
    box = lambda bs: tuple((int(w)-r, t, int(w)-l, b) if (l, t, r, b) != (0, 0, 0, 0) else (0, 0, 0, 0) for l, t, r, b in bs)
    rot = lambda bs, n: tuple((-p, q, -r, s) for p, q, r, s in bs)

    def boxes(o):
        # A rotated box is a corner and two edges: mirror the corner itself, keep the edge lengths.
        att = []
        for i, (l, t, r, b) in enumerate(o.attack):
            att.append((int(w)-l, t, int(w)-r, b) if (l, t, r, b) != (0, 0, 0, 0) else (0, 0, 0, 0))
        return dict(hurt=box(o.hurt), attack=tuple(att), attack_rot_box=rot(o.attack_rot_box, 0))
    ps = tuple(replace(p, x=w-p.x, face=-p.face, kx=-p.kx) for p in f.players)
    es = tuple(replace(q, **boxes(q)) for q in e.players)
    ob = tuple(tuple(replace(o, x=w-o.x, direction=-o.direction, **boxes(o)) for o in objs) for objs in e.objects)
    return replace(f, players=ps), replace(e, players=es, objects=ob)


def _swap(f, e):
    return (replace(f, players=f.players[::-1], p1_wins=f.p2_wins, p2_wins=f.p1_wins),
            replace(e, players=e.players[::-1], objects=e.objects[::-1],
                    v14=e.v14[::-1] if e.v14 else None))


def _shape(job):
    k, side = job
    r = open_match(k)
    start = begin(r, side, random.Random(k).randrange(300, max(301, r.n-4000)))
    raw = [r.packet(j) for j in range(start, start+1800)]
    runs = {"base": (raw, side), "mirror": ([_mirror(*x) for x in raw], side), "swap": ([_swap(*x) for x in raw], 1-side)}
    a = {n: F.FeaturesV15(s) for n, (_, s) in runs.items()}
    gen = {n: views(ps, s, k) for n, (ps, s) in runs.items()}
    known = [(b, i, [c.name for c in cols].index(c.known)) for b, cols in F.REGISTRY.items() for i, c in enumerate(cols) if c.known]
    diff, leaky, n = {"mirror": Counter(), "swap": Counter()}, Counter(), 0
    for _ in raw:
        out = {name: a[name].step(*next(g)) for name, g in gen.items()}
        n += 1
        flat = {b: out["base"][b].reshape(-1) for b in F.REGISTRY}
        for b, i, j in known:
            if flat[b][j] == 0 and flat[b][i] != 0:
                leaky[f"{b}.{F.REGISTRY[b][i].name}"] += 1
        for name in diff:
            for b, x in out["base"].items():
                y = out[name][b]
                if x.tobytes() != y.tobytes():
                    z = np.flatnonzero(~np.isclose(x.astype(float).reshape(-1), y.astype(float).reshape(-1), atol=2e-3)).tolist()
                    for i in z:
                        diff[name][f"{b}.{F.REGISTRY[b][i].name}" if b in F.REGISTRY else b] += 1
    return n, leaky, diff["mirror"], diff["swap"]


def shape(args):
    n, leaky, mir, sw = 0, Counter(), Counter(), Counter()
    for a, b, c, d in pool(args, _shape, pick(args.matches, 12, (5, 18))):
        n += a
        leaky += b
        mir += c
        sw += d
    return dict(frames=n, ok=not (leaky or mir or sw), value_without_known=leaky.most_common(40),
                mirror=mir.most_common(60), swap=sw.most_common(60))


# ---- 3 rollback: feed wrong frames, correct them, compare with a run that never guessed
def _wrong(packets, donor, rng):
    """Another match's opponent and objects pasted over the last frames: a bad prediction."""
    out = []
    for (f, e), (g, h) in zip(packets, donor):
        j = rng.randrange(2)
        ps, es, ob = list(f.players), list(e.players), list(e.objects)
        ps[j] = replace(g.players[j], character=ps[j].character)
        es[j], ob[j] = h.players[j], h.objects[j]
        out.append((replace(f, players=tuple(ps)), replace(e, players=tuple(es), objects=tuple(ob))))
    return out


def _think(seat):
    """A stand-in for the recurrent network: any difference in any input changes it for ever."""
    def f(tick):
        import hashlib
        return hashlib.blake2b((tick.hidden or b"")+bits(tick.features)+repr(tick.plan.signature()).encode(), digest_size=16).digest()
    return f


def _rollback(job):
    (k, side), donor, seed, length = job
    r, d, rng = open_match(k), open_match(donor), random.Random(seed)
    # Start just before a round boundary or the first aurora when the match has one.
    meta = r.cache.frame_meta[r.a:r.a+r.n]
    aurora = np.flatnonzero((np.asarray(meta[:, 1]) == 19) & (np.asarray(meta[:, 0]) < 21))
    rounds = np.flatnonzero(np.diff(np.asarray(meta[:, 5]) == 2))
    marks = [int(x) for x in (aurora[:1] if len(aurora) else rounds[1:2])] or [r.n//2]
    a = min(max(0, marks[0]-length//2), max(0, r.n-length-1))
    a = begin(r, side, a)
    truth = [r.packet(i) for i in range(a, a+min(length, r.n-a))]
    guess = [d.packet(i % (d.n-1)) for i in range(400, 400+len(truth))]
    straight, live = (LiveV15(side, seed=seed, hidden=b"") for _ in range(2))
    think = _think(side)
    kinds, replayed, i, keys = Counter(), 0, 0, []
    decide = lambda tick, t: drive(tick.plan, random.Random((seed << 20) | t))
    # First the straight run; its keys are the history that a rollback must keep.
    ref, receipts = [], []
    for t, (f, e) in enumerate(truth):
        tick = straight.observe(f, e)
        h = think(tick)
        ref.append((bits(tick.features), h))
        keys.append(straight.act(decide(tick, t), h))
        receipts.append(straight.executor._ring[-1])
    while i < len(truth):
        n = min(rng.randint(1, 63), len(truth)-i)
        good = min(rng.randint(0, 40), len(truth)-i-n)
        for f, e in truth[i:i+good]:
            tick = live.observe(f, e)
            h = think(tick)
            if (bits(tick.features), h) != ref[tick.t]:
                return dict(ok=False, where=tick.t, match=r.id, kinds=kinds)
            live.act(decide(tick, tick.t), h)
        i += good
        bad = _wrong(truth[i:i+n], guess[i:i+n], rng)
        for t, (f, e) in enumerate(bad, i):
            tick = live.observe(f, e)
            # The seat answers what the straight run sent: a mask that a wrong frame changed is a different match.
            live._open = None
            live.hidden, before = think(tick), live.hidden
            live._before.append(before)
            live.executor.replay_sent(tick.view, receipts[t])
        s = live.executor.state
        kinds["inside a prefix"] += s.motion != X.NONE
        kinds["result pending"] += bool(live.perception.snapshot().pending)
        kinds["aurora hidden"] += live.perception.snapshot().wx.real == 19
        kinds["across a round"] += len({(p[0].current_round, p[0].match_state == 2) for p in truth[i:i+n]}) > 1
        live.rollback(truth[i:i+n], think)
        replayed += n
        kinds["rollbacks"] += 1
        i += n
        if live.hidden != ref[i-1][1] or live.executor.state.last != keys[i-1]:
            return dict(ok=False, where=i, match=r.id, kinds=kinds)
        if len(truth)-i < 2:
            break
    return dict(ok=True, frames=len(truth), replayed=replayed, kinds=kinds)


def rollback(args):
    jobs = pick(args.matches, 13, (5, 18))
    foes = pick(args.matches, 14, (3, 4, 15, 19))
    out = list(pool(args, _rollback, [(j, foes[i % len(foes)][0], 100+i, 6000) for i, j in enumerate(jobs)]))
    kinds = Counter()
    for o in out:
        kinds += o["kinds"]
    return dict(ok=all(o["ok"] for o in out), failed=[o for o in out if not o["ok"]][:5],
                frames=sum(o.get("frames", 0) for o in out), replayed=sum(o.get("replayed", 0) for o in out), covered=kinds)


# ---- 4 leaks: change something my seat cannot know yet; the inputs must not move before it is public
_OTHER_CARDS = (0, 1, 2, 3, 4)


def _spans(mask):
    e = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2])]


def _hands(f, e, both=True):
    ps = tuple(replace(p, cards=tuple(_OTHER_CARDS[i] if c != 65535 else c for i, c in enumerate(p.cards))) for p in f.players)
    es = tuple(replace(p, card_cost=tuple(1 if c != 65535 else c for c in p.card_cost)) for p in e.players)
    return replace(f, players=ps), replace(e, players=es)


def _leak(job):
    """-> [(kind, start, first moved frame, first frame it was allowed to move)]"""
    (k, side), donor, delay = job
    r, d, rng, out = open_match(k), open_match(donor), random.Random(k), []
    meta = r.cache.frame_meta[r.a:r.a+r.n]
    wx, shown = np.asarray(meta[:, 0]), np.asarray(meta[:, 1])
    foe = 1-side

    def compare(kind, s, change, allowed, lead=80, tail=60, swap=None, own=False):
        a = begin(r, side, max(0, s-lead))
        b = min(r.n, (s if allowed is None else allowed)+tail)
        base = _sensed([r.packet(i) for i in range(a, b)])
        if swap is None:
            other = _sensed([change(i, *r.packet(i)) if i >= s else r.packet(i) for i in range(a, b)])
        else:                                      # contacts are public: keep them, swap only what is behind them
            other = [S.exchange(u, w, side, own) if i >= s else u for i, u, w in zip(range(a, b), base, swap(a, b))]
        moved = known = None
        for i, (x, y) in enumerate(zip(_inputs(base, side, k, delay), _inputs(other, side, k, delay)), a):
            if known is None and a+x[own] >= s:
                known = i
            if x[2:] != y[2:]:
                moved = i
                break
        out.append((kind, s, moved, allowed if swap is None else known if known is not None else b))

    def opponent(a, b):
        c = rng.randrange(300, d.n-(b-a)-1)
        return _sensed([d.packet(c+i) for i in range(b-a)])

    def keys(i, f, e):
        ps = list(f.players)
        ps[foe] = replace(ps[foe], kx=-1, ky=1, buttons=5)
        return replace(f, players=tuple(ps)), e

    for _ in range(6):
        s = rng.randrange(200, r.n-200)
        compare("opponent", s, None, s+delay, swap=opponent)
    touch = [i for i, u in enumerate(_sensed([r.packet(i) for i in range(200, min(r.n, 6000))]), 200) if u.sources[side]]
    first = [i for i, j in zip(touch[1:], touch) if i-j > 30 and i < r.n-120]
    for c in rng.sample(first, min(6, len(first))):   # my attack just touched: hit, guard, combo, damage are sealed
        compare("my own result", c, None, c+12, swap=opponent, own=True)
    compare("opponent keys", rng.randrange(200, r.n-1200), keys, None, tail=1000)
    for a, b in _spans((shown == 19) & (wx < 21))[:2]:
        if b-a > 80:
            compare("aurora's real weather", a, lambda i, f, e: (replace(f, weather=(f.weather+7) % 19) if i < b else f, e), a+60)
    for a, b in _spans((wx == 11) & (shown == 11))[:2]:
        compare("hands under vapor", a, lambda i, f, e: _hands(f, e) if i < b else (f, e), None, tail=min(b-a+80, 1500))
    return out


def _sensed(packets):
    out = []
    for f, e in packets:
        out.append(P.sense(f, e, out[-1] if out else None))
    return out


def _inputs(samples, side, seed, delay):
    """-> (tau, result_t, bits of every network input, the open questions)"""
    f, pv, ex, rng = F.FeaturesV15(side), P.PerceptionV15(side, delay), X.Executor(), random.Random(seed)
    for u in samples:
        mine = ex.state.last
        pv.advance(replace(u, keys=(mine, X.ZERO) if not side else (X.ZERO, mine)))
        v = ex.inputs(pv.view())
        plan = ex.plan(v)
        yield v["tau"], v["result_t"], bits(f.step(v, plan)), repr(plan.signature())
        ex.step(v, drive(plan, rng))


def leak(args):
    """`opponent`: another match's opponent from frame s on. `None` allowed: the input may never move."""
    jobs = pick(args.matches, 18, (5, 18))
    meta = cache().frame_meta
    special = [j for j in pick(400, 19, (5, 18)) if len(_spans(_hidden_weather(meta, j[0])))][:2*args.matches]
    foes = pick(args.matches, 14, (3, 4, 15, 19))
    rows = [x for o in pool(args, _leak, [(j, foes[i % len(foes)][0], 10+i % 5) for i, j in enumerate(jobs+special)]) for x in o]
    kinds = {}
    for kind, s, moved, allowed in rows:
        q = kinds.setdefault(kind, dict(cases=0, moved_early=0, moved_later=0, never_moved=0, gap=Counter()))
        q["cases"] += 1
        early = moved is not None and (allowed is None or moved < allowed)
        q["moved_early"] += early
        q["moved_later"] += moved is not None and not early
        q["never_moved"] += moved is None
        if moved is not None and allowed is not None:
            q["gap"][moved-allowed] += 1
    for q in kinds.values():
        q["gap"] = dict(sorted(q["gap"].items())[:6])
    return dict(ok=not any(q["moved_early"] for q in kinds.values()), kinds=kinds,
                early=[x for x in rows if x[2] is not None and (x[3] is None or x[2] < x[3])][:10])


def _hidden_weather(meta, k):
    h = cache().shards[k]
    m = np.asarray(meta[h["frame_start"]:h["frame_end"], :2])
    return ((m[:, 1] == 19) & (m[:, 0] < 21)) | (m[:, 0] == 11)


# ---- 5 the same moment through V14: columns that mean the same thing must agree
def _against(job):
    from soku_ai import assemble_v14 as A, tables_v14 as T4
    from soku_ai.live_v14 import LiveV14
    k, side = job
    r = open_match(k)
    old, new = LiveV14(max_lag=16, feature_variant="v14.1"), F.FeaturesV15(side)
    names = {b: {c.name: i for i, c in enumerate(cols)} for b, cols in F.REGISTRY.items()}
    fight14 = dict(y=1, vx=2, vy=3, hp=4, spirit=5, max_spirit=6, regen_delay=7, broken_orb=8, untech_inf=9, untech=10,
                   limit=11, air=12, flight=13, graze_timer=14, graze_frame=15, ground_dash=16, hits=17, damage=18,
                   seq_frame=20, hitstop=21, n_attack=22, n_hurt=23, time_stop=24, card_count=25, card_gauge=26,
                   combo_rate=27, combo_limit=28, speed_power=29, attack_power=30, defense_power=31, sor_timer=32,
                   heal_timer=33, grimoires=34, fans=35, dolls=36, rod=37, dragon_star=38, drops=39, drop_timer=40)
    fight14.update({f"corr{i}": 41+i for i in range(8)})
    bad, n = Counter(), Counter()
    start = begin(r, side, random.Random(k).randrange(300, max(301, r.n-4000)))
    gen = views((r.packet(j) for j in range(start, start+1500)), side, k)
    lag = 0
    for j, (v, plan) in zip(range(start, start+1500), gen):
        f, e = r.packet(j)
        old.push(f, e)
        out = new.step(v, plan)
        if j-start < 40 or v["me.hp"] is None or v["opp.x"] is None or v["result_t"] != v["t"]:
            continue
        lag = v["age"]
        o = old.features(side, lag, 0, ())
        me, op, rel, cards, w = o["self"][0], o["opp"][0], o["rel"][0], o["card_slots"][0], o["weather"][0]

        def same(name, x, y, tol=2e-5):
            n[name] += 1
            if abs(float(x)-float(y)) > tol:
                bad[name] += 1
        for c, i in fight14.items():
            same("self."+c, out["self"][names["self"][c]], me[i])
            same("opp."+c, out["opp"][names["opp"][c]], op[i])
        back = out["self"][names["self"]["back_wall"]]
        same("self.x", back if v["me.face"] > 0 else 1-back, me[0])
        a0 = A.FIGHTER_DIM_V14
        i0 = names["self"]["act_known"]
        for i in range(70):
            same("self.static", out["self"][i0+i], me[a0+i])
        i0 = names["opp"]["act_known"]
        for i in range(32):
            same("opp.action row", out["opp"][i0+i], op[a0+i])
        for c, i in dict(dx=0, dy=1, adx=2, dist=3, rvx=4, rvy=5, i_face=6, they_face=7, their_wall=9).items():
            same("rel."+c, out["rel"][names["rel"][c]], rel[i])
        for i, c in enumerate(("active", "forecasting")):
            same("weather."+c, out["weather"][names["weather"][c]], w[i])
        i0 = names["weather"]["now_"+F.EFFECTS_V14[0]]
        if v["w_vis"] != 19:                       # V14 hides aurora for good, V15 for 60 frames
            for i in range(2*len(F.EFFECTS_V14)):
                same("weather.effects", out["weather"][i0+i], w[5+i])
        if not v["me.hand_hidden"] and not v["opp.hand_hidden"]:
            for h, who in ((slice(0, 5), "me"), (slice(5, 10), "opp")):
                x, y = out["cards"][h], cards[h]
                bad[who+" card semantics"] += int((np.abs(x[:, :62]-y[:, :62]) > 2e-5).sum())
                n[who+" card semantics"] += 310
                d = dict(valid=0, cost=1, ready=2, same_up=3, changes_skill=4, slot_level=5, at_max=6)
                for c, i in d.items():
                    z = F._CARD_COLS.index(c)
                    n[f"{who} card {c}"] += 5
                    bad[f"{who} card {c}"] += int((np.abs(x[:, z]-y[:, 62+i]) > 2e-5).sum())
                bad[who+" card usable"] += int((x[:, -1] != y[:, 62+13]).sum())
                n[who+" card usable"] += 5
            same("card ids", 0, float((out["card_id"] != o["card_idx"][0]).sum()))
    return bad, n


def against_v14(args):
    bad, n = Counter(), Counter()
    for b, c in pool(args, _against, pick(args.matches, 15, (5, 18))):
        bad += b
        n += c
    return dict(ok=not +bad, columns_compared=len(n), values=sum(n.values()),
                different={k: f"{v}/{n[k]}" for k, v in bad.most_common() if v})


# ---- 6 health: finite, not constant, not huge, how often the caps cut
_LIVE = [c.name for c in F.REGISTRY["obj_e"]].index("0_live")


def _health(job):
    k, side = job
    r = open_match(k)
    f = F.FeaturesV15(side)
    lo = {b: np.full(s[-1], np.inf) for b, s in F.SHAPES.items()}
    hi = {b: np.full(s[-1], -np.inf) for b, s in F.SHAPES.items()}
    seen, n, cut = Counter(), 0, Counter()
    a = begin(r, side, random.Random(k).randrange(0, max(1, r.n-args_frames)))
    for v, plan in views((r.packet(j) for j in range(a, min(r.n, a+args_frames))), side, k):
        out = f.step(v, plan)
        n += 1
        for b in F.SHAPES:
            x = out[b].reshape(-1, F.SHAPES[b][-1])
            if not np.isfinite(x).all():
                seen["not finite "+b] += 1
            np.minimum(lo[b], x.min(0), out=lo[b])
            np.maximum(hi[b], x.max(0), out=hi[b])
        for b, m in F.N_IDS.items():
            if out[b].min() < 0 or out[b].max() >= m:
                seen["id out of range "+b] += 1
        e, m = (sum(o[F._ACTION] not in F.DECOR for o in v[w+"objects"] or ()) for w in ("opp.", "me."))
        cut["enemy cut"] += e > F.E_CAP
        live = int(out["obj_e"][:, _LIVE].sum())
        cut["enemy cap full of live"] += live == F.E_CAP
        cut["own cut"] += m > F.B_CAP
        cut["install cut"] += bool(out["install"][F._N_INST*F.I_CAP] or out["install"][F._NI+F._N_INST*F.I_CAP])
        for i, name in enumerate(F.FLAGS):
            cut[name] += bool(out["flags"][i])
    return n, lo, hi, seen, cut, v["me.character"]


args_frames = 1500


def health(args):
    jobs = pick(args.matches, 16, (5,))+pick(args.matches, 17, (18,))
    n, seen, cut, lo, hi, chars = 0, Counter(), Counter(), None, None, Counter()
    for a, l, h, s, c, ch in pool(args, _health, jobs):
        n, seen, cut = n+a, seen+s, cut+c
        chars[ch] += 1
        lo = l if lo is None else {b: np.minimum(lo[b], l[b]) for b in l}
        hi = h if hi is None else {b: np.maximum(hi[b], h[b]) for b in h}
    name = lambda b, i: f"{b}.{F.REGISTRY[b][i].name}"
    native = {(b, i) for b, t in F.NATIVE_ONLY.items() for i in t}
    still = [name(b, i) for b in lo for i in np.flatnonzero(lo[b] == hi[b]) if (b, i) not in native]
    big = {name(b, i): [round(float(lo[b][i]), 2), round(float(hi[b][i]), 2)] for b in lo
           for i in np.flatnonzero((hi[b] > 10) | (lo[b] < -10))}
    return dict(ok=not seen and not big, matches=chars, frames=n, problems=seen, per_frame={k: round(v/n, 5) for k, v in cut.items()},
                never_change=still, over_10=big, native_only=sum(map(len, F.NATIVE_ONLY.values())))


# ---- 7 how fast one process turns a labelled recording into training rows
def _offline(job):
    import gc
    import time
    import v15_action_probe
    from soku_ai.live_v15 import offline as rows
    k, side = job
    r = open_match(k)
    d0 = v15_action_probe.demo(cache(), r.s, side)
    n = min(r.n, 2500)
    demo = d0._replace(**{k: getattr(d0, k)[:n] for k in d0._fields if k != "char"})
    gc.collect()
    a = time.perf_counter()
    packets = [r.packet(i) for i in range(n)]
    b = time.perf_counter()
    labels = X.label_episode(packets, side, demo).labels
    c = time.perf_counter()
    size = 0
    for out, v, plan, step in rows(packets, side, labels):
        size = sum(x.nbytes for x in out.values())
    d = time.perf_counter()
    return n, b-a, c-b, d-c, size


def offline(args):
    jobs = pick(args.matches, 20, (5, 18))
    n, read, label, feat, size = (sum(x) for x in zip(*pool(args, _offline, jobs)))
    corpus = 0
    for h in cache().shards:
        corpus += (h["frame_end"]-h["frame_start"])*((h["p1_char"] in (5, 18))+(h["p2_char"] in (5, 18)))
    per = n/(read+label+feat)
    return dict(ok=per >= 1500, frames=n, frames_per_second_per_process=round(per), us_per_frame=dict(
        read=round(1e6*read/n), labels=round(1e6*label/n), rows=round(1e6*feat/n)),
        processes=args.jobs, bytes_per_frame_float32=size//len(jobs),
        local_frames_with_my_characters=corpus, hours_on_16_processes=round(corpus/per/16/3600, 2),
        disk_gb_float16=round(corpus*(size/len(jobs))/2/1e9, 1))


def pool(args, fn, jobs):
    with ProcessPoolExecutor(min(args.jobs, len(jobs))) as ex:
        yield from ex.map(fn, jobs)


MODES = dict(sources=sources, shape=shape, rollback=rollback, v14=against_v14, health=health, leak=leak, offline=offline)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=sorted(MODES))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--matches", type=int, default=8)
    args = ap.parse_args()
    t = time.time()
    out = MODES[args.mode](args)
    out["seconds"] = round(time.time()-t, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, ensure_ascii=False, indent=1, default=str)
    (args.out/f"{args.mode}.json").write_text(text, encoding="utf-8")
    print(text[:args.jobs and 7000])


if __name__ == "__main__":
    main()
