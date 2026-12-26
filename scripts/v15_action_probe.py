"""Task 02: isolated native lockstep probes and streaming replay audit (no training)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"scripts")]
import v15_leak_scan as sensor
from soku_ai import v15_action as act
from soku_ai.perception_v15 import PerceptionV15
from soku_ai.skill_table import SKILL_SLOT_MOTION, skill_slot

ZERO = act.ZERO


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1)


def trial(case, lane, base):
    from soku_ai.env import HeadlessBattleEnv
    from soku_ai.trial_l5_native import tick
    import psutil

    sensor.low_priority(base)
    char, mode, motion, button, n = case
    folder = base/f"runtime_headless_worker{lane}"
    marker = folder/"l5-ready.txt"
    marker.unlink(missing_ok=True)
    x, gap = (42,54) if mode in ("cancel","drop") else (744,85) if mode=="turn" else (310,590)
    setup = [1,char,0,6,21,0,0,0,0,1,1,x,x+gap,0,0]+[0]*4+[255]*12
    (folder/"l5-state.txt").write_text(" ".join(map(str,setup))+"\n",encoding="ascii")
    proc = HeadlessBattleEnv("selfplay",worker=lane,port=25793+lane,p1_char=char,p2_char=0,
                             delay=0,delay_min=0,ext=True)
    stream = PerceptionV15()
    executor = act.Executor()
    history = []
    first_contact = reveal = finish = arm = guard = flip = None
    guard_ready = None
    sent = {"B":2,"C":4}.get(button,0)
    start = 12 if mode=="air" else (47 if char==5 else 93)-3 if mode=="turn" else 0
    try:
        proc.reset()
        psutil.Process(proc.proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        for _ in range(840):
            if marker.exists():
                break
            tick(proc,ZERO,ZERO)
        if not marker.exists() or int(marker.read_text().split()[0]) != proc.current.seq:
            raise ValueError("native setup failed")
        v = stream.step(proc.current,proc.current_ext,sent=(ZERO,ZERO))
        for _ in range(36):
            idle = executor.step(v,(act.NONE,5,0,1))
            f, e = tick(proc,idle.key,ZERO)
            v = stream.step(f,e,sent=(idle.key,ZERO))
        # Decide from v, then request exactly one native frame.
        for i in range(start+(104 if mode=="drop" else 41)):
            v = executor.inputs(v)
            # Capture BEFORE the tick. The old positional receipt stores
            # the resulting action, not the current public cancel window.
            public = _audit_inputs(v)
            opt = executor.plan(v)
            ans = ()
            k2 = ZERO
            if mode == "drop":
                if 6 <= i < 20:
                    k2 = (1,0,0)
                elif i >= 25:
                    attack_at = n or 39
                    k2 = (-1,0,0) if i < attack_at else (0,0,int((i-attack_at)%10 == 0))
            if v["contact"] and first_contact is None:
                first_contact = i-1
            if v["revealed"] and reveal is None:
                reveal = i-1
            if flip is None and v["me.face"] < 0:
                flip = i-1
            if mode in ("short","over"):
                # Extra physical controls, NOT skill labels: omit the
                # middle, or force 14 middle ticks. No runtime mask bypass.
                path = act.SKILL[motion]
                count = 0 if mode=="short" else 14
                index = 0 if i==0 else 1 if i<=count else 2
                if i==count+1:
                    finish = i
                ans = (act.NONE,path[index] if i<=count+1 else 5,sent if i==finish else 0,1)
            elif opt.root and opt.root.name=="prefix":
                if mode in ("drop","cancel") and i==0:
                    ans = (act.NONE,5,1,1)
                elif mode in ("drop","cancel") and i==9:
                    ans = (motion,)
                    arm = i
                elif mode in ("cast","turn","ground","air") and i==start:
                    ans = (motion,)
                    arm = i
                elif mode in ("turn","air") and i<5:
                    ans = (act.NONE,9 if mode=="turn" else 8,0,1)
                else:
                    ans = (act.NONE,4 if mode=="drop" and finish is not None else 5,0,1)
            elif opt.root:
                go = ((mode=="cast" and i >= 1+max(1,n))
                      or (mode in ("cancel","drop") and reveal is not None)
                      or (mode=="turn" and flip is not None and i>=flip+3))
                if go:
                    ans = (act.DROP,4,0,1) if mode=="drop" else (button,)
                    finish = i
                else:
                    ans = (act.WAIT,)
            step = executor.step(v,ans)
            f,e = tick(proc,step.key,k2)
            v = stream.step(f,e,sent=(step.key,k2))
            a,b = f.players
            if finish is not None and guard_ready is None and v["me.frame_flags"] & 0x10:
                guard_ready = i
            if guard is None and 150 <= a.action <= 166:
                guard = i
            history.append([i, step.key, k2, ans, a.action,b.action,a.face,
                            e.players[0].hitstop, a.hp,b.hp,v["revealed"], (a.kx,a.ky,a.buttons),
                            public])
            if mode in ("cast","short","over","cancel","turn") and finish is not None and i >= finish+15:
                break
    finally:
        proc.close(abandon=True)
    skill = next(((r[0],r[4]) for r in history if 500 <= r[4] < 600), None)
    expected = next((k for k,m in SKILL_SLOT_MOTION[char].items() if m==motion),None)
    ok = bool(skill and finish is not None and skill[0]>=finish and skill_slot(skill[1])==expected)
    if mode in ("ground","air"):
        ok = any(r[4] == n for r in history[start:])
    if mode in ("cancel","drop"):
        result = 1 if mode=="cancel" else 2
        confirmed = (first_contact is not None and reveal==first_contact+9 and finish==reveal+1
                     and history[reveal][10][1]==result)
        if mode=="drop":
            ok = (not skill and guard is not None and guard>=finish and
                  all(row[8]==10000 for row in history[:guard+1]))
        ok = ok and confirmed
    if mode=="turn":
        ok = ok and flip is not None and arm < flip < finish
    return dict(case=case,arm=arm,first_contact=first_contact,reveal=reveal,finish=finish,guard_ready=guard_ready,
                guard=guard,flip=flip,skill=skill,ok=ok,history=history)


def trials_in_lane(job):
    base, dest, lane, cases = job
    os.environ.update(SOKU_AI_ROOT=str(base), SOKU_L5_TEST="1")
    sensor.low_priority(base)
    for case in cases:
        name = "-".join(map(str,case))
        evidence = trial(case,lane,base)
        save(dest/(name+".json"),evidence)
        if not evidence["ok"] or case[1] != "cast":
            print(name, evidence["ok"], evidence["skill"], evidence["guard"], flush=True)


def native_cases(mode):
    jobs = []
    for c in (5,18):
        if mode=="guard":
            jobs.extend((c,"drop","214","-",n) for n in (25,35,39))
            continue
        for m in ("236","623","214","22"):
            for b in ("B","C"):
                if mode=="cast":
                    jobs.extend((c,"cast",m,b,i) for i in range(14))
                elif mode=="buttons":
                    jobs.extend((c,mode,m,b,0) for mode in ("short","over"))
            if mode=="native":
                jobs.append((c,"turn",m,"B",0))
                jobs.append((c,"cancel",m,"B",0))
        if mode=="native":
            jobs.append((c,"drop","214","-",0))
            for m, actions in act.MOVE_IDS.items():
                jobs.append((c,"ground",m,"-",actions[0]))
                if m in ("66","44"):
                    jobs.append((c,"air",m,"-",actions[1]))
    return jobs


def _sequence(lanes):
    for job in lanes:
        trials_in_lane(job)


def native(args):
    from soku_ai.trial_l5_native import IMMUTABLE, DLL
    modes = {"cast":"cast","buttons":"limits","native":"native-final","guard":"guard"}
    kinds = list(modes) if args.mode=="regress" else [args.mode]
    if not 1<=args.workers<=12 or any(k not in modes for k in kinds):
        raise ValueError("bad job count")
    dest = args.out
    dest.mkdir(parents=True,exist_ok=False)
    groups=[]
    for mode in kinds:
        directory=dest/modes[mode] if args.mode=="regress" else dest
        directory.mkdir(exist_ok=True)
        jobs=native_cases(mode)
        save(directory/"manifest.json",dict(jobs=jobs,bridge=hashlib.sha256(DLL.read_bytes()).hexdigest(),
                                            executor=hashlib.sha256(Path(act.__file__).read_bytes()).hexdigest()))
        groups.append((directory,jobs))
    with sensor.private_worker(args.native,dest):
        base = Path(os.environ["SOKU_AI_ROOT"])
        src = base/"runtime_headless"

        def copy(src_file, dest_file):
            if Path(src_file).relative_to(src).as_posix() in IMMUTABLE:
                os.link(src_file,dest_file)
            else:
                shutil.copyfile(src_file,dest_file)

        lanes=[]
        for i in range(args.workers):
            shutil.copytree(src,base/f"runtime_headless_worker{i+1}",copy_function=copy)
            lanes.append([(base,folder,i+1,g[i::args.workers]) for folder,g in groups])
        with ProcessPoolExecutor(len(lanes)) as pool:
            list(pool.map(_sequence,lanes))



def demo(cache, sh, side):
    start, stop = sh["frame_start"], sh["frame_end"]
    face,_,kx,ky,b = cache.p_i8[start:stop,side,:5].T.tolist()
    phase = cache.frame_meta[start:stop,5]
    return act.Demo(sh[f"p{side+1}_char"],cache.p_u16[start:stop,side,0].tolist(),
                    tuple(zip(kx,ky,b)),face,(phase==2).tolist(),
                    cache.p_cards[start:stop,side,0].tolist(),(phase==1).tolist())


def packets(cache, ext, sh):
    from soku_ai import protocol as w
    if (ext/(sh["stem"]+".npz")).exists():
        r = sensor.Replay(cache,ext,sh)
        return [r.packet(i) for i in range(r.n)], True
    # No fabricated cancellation flags, card or timer data. Still count
    # wire-only matches for direction/press coverage, including unknowns.
    frames = []
    for i in range(sh["frame_start"],sh["frame_end"]):
        f = cache.reconstruct_frame(i)
        frames.append((f,w.Ext(f.seq)))
    return frames, False


def begin(cache, ext):
    global CACHE, EXT
    sensor.low_priority()
    CACHE, EXT = sensor.RawWireCache(cache),ext


def match_stats(sh):
    from soku_ai.v14_action import label_intents_v14, SKILL_INTENTS
    from dataclasses import asdict
    result = []
    frames, ext = packets(CACHE,EXT,sh)
    for side in (0,1):
        if sh[f"p{side+1}_char"] not in (5,18):
            continue
        d = demo(CACHE,sh,side)
        kx,ky,b = zip(*d.keys)
        old = label_intents_v14(d.actions,kx,ky,d.faces,b,d.char,d.active)
        v14 = {e for k,e in old.macro_end.items() if old[k][0] in SKILL_INTENTS}
        labels = act.label_episode(frames,side,d)
        count = Counter()
        pressed = Counter()
        unsupported = Counter()
        duration = Counter()
        waits = Counter()
        errors = []
        normalized = []
        issued_skills = []
        skills = [s for s in labels.accepted if s.kind=="skill"]
        # Independent onset census. Use exactly the same denominators for
        # V14 and V15; no removing misses or unrecognized combinations.
        starts = {e for e in range(1,len(d.actions))
                  if (d.active[e-1] or d.active[e]) and 500<=d.actions[e]<600
                  and d.actions[e-1]//20!=d.actions[e]//20}
        true = starts-set(labels.skill_cards)
        claimed = {s.e for s in skills}
        if (claimed|labels.rejected.keys())!=true or len(claimed)!=len(skills):
            raise ValueError("omitted or duplicate ground truth")
        count.update(frames=len(d.keys),skill_onsets=len(starts),skill_cards=len(labels.skill_cards),
                     true=len(true),v14=len(true & v14),v14_all=len(v14),v15=len(skills),
                     v14_only=len((v14 & true)-claimed),v15_only=len(claimed-v14),
                     shifted=sum(s.first!=s.s for s in skills))
        for e, reason in labels.rejected.items():
            errors.append(dict(e=e,action=d.actions[e],reason=reason,v14=e in v14))
        for span in skills:
            pressed[str(span.p-span.first)] += 1
            waits[str(span.p-span.s-1)] += 1
            count["extra_at_p"] += d.keys[span.p][2]!=span.button
            count["old_held_before_start"] += span.p-span.first>32
            count["intermediate_press"] += any(d.keys[h][2] & ~d.keys[h-1][2]
                                               for h in range(span.s,span.p))
        marks = {s.s:s for s in labels.accepted}
        negatives = []
        by_start = {s.first:s for s in labels.accepted if s.kind=="abandon"}
        if set(by_start) != {k for k,(_,status) in labels.negatives.items() if status=="accepted"}:
            raise ValueError("negative ledger does not match replay")
        for origin, (span,status) in labels.negatives.items():
            if not 300<=d.actions[origin-1]<600:
                raise ValueError("not a self-attack at the origin")
            count["negative_candidates"]+=1
            count["negative."+status]+=1
            if status=="accepted":
                count["negative_shifted"]+=span.s!=span.first
                count["negative_motion."+span.motion]+=1
            negatives.append([origin,span.s,span.p,span.motion,status])
        current = None
        held = (0,)*6
        world = ZERO
        for i,(v,plan,step) in enumerate(act.validate_replay(frames,side,d,labels),1):
            # Input consistency including uninterruptible ticks. Use the
            # canonical perception prefix from the EXECUTED keys.
            held = tuple(held[z]+1 if world[2] & (1<<z) else 0 for z in range(6))
            if tuple(v["btn_held_frames"])!=held:
                raise ValueError("human hold state leaked")
            if i in marks:
                current = marks[i]
                if current.kind=="skill":
                    physical=[]
            raw = d.keys[i]
            world = step.key
            if current and current.kind=="skill":
                physical.append(world)
                count["skill_ticks"] += 1
                count["canonicalized"] += world!=raw
                if i==current.p:
                    k = current
                    count["false_positive"] += int(k.e not in true or not k.p<=k.e<=k.p+12 or
                        SKILL_SLOT_MOTION[d.char].get(skill_slot(d.actions[k.e]))!=k.motion)
                    if not v["prefix"] or not any(world[2]&b for b in (2,4)):
                        count["prefix_not_in_view"] += 1
                    normalized.append([k.s,k.p,k.e,d.actions[k.e],k.motion,k.button,k.first])
                    # Independent direction audit: one common e-1 basis
                    # for the *whole* executed segment, not a heading
                    # chosen anew for each edge or copied from the label.
                    basis=d.faces[k.e-1]
                    relative=[5+x*basis-3*y for x,y,_ in physical]
                    compact=[q for j,q in enumerate(relative) if not j or q!=relative[j-1]]
                    if tuple(compact)!=act.SKILL[k.motion]:
                        raise ValueError("recognition orientation mismatch")
                    issued_skills.append([k.p,k.e,d.faces[k.p-1],basis,d.faces[k.e],physical])
            elif current and current.kind=="abandon":
                count["abandon_ticks"]+=1
                count["abandon_changed"]+=world!=raw
                count["abandon_dir_changed"]+=world[:2]!=raw[:2]
                count["abandon_bits_changed"]+=world[2]!=raw[2]
                if i==current.p:
                    count["abandon_exit_error"]+=int(world!=raw or step.heads[0]!=act.DROP)
            else:
                count["ordinary"] += 1
                count["ordinary_error"] += world!=raw
                count["ordinary_literal"] += step.forced=="literal"
            if d.active[i-1]:
                count["active"] += 1
                if raw[2] not in act.CHORDS:
                    unsupported[raw[2]] += 1
                if step.heads:
                    count["decisions"] += 1
                    root = step.heads[0]
                    key = ("card" if root==act.NONE and step.heads[2]&32 else
                           "direct" if root==act.NONE else root)
                    count["head."+key] += 1
                    if len(step.heads)==4:
                        duration[str(step.heads[-1])] += 1
                else:
                    count["forced."+step.forced] += 1
                if "cancel" in step.events:
                    count["cancel_edges"] += 1
                    count["cancel_during_hold"] += step.forced=="hold"
            if current and current.p==i:
                current = None
        count["true_cancel_delay"] = sum(k=="cancel" for _,_,k in labels.true_delays)
        count["true_free_delay"] = sum(k=="free" for _,_,k in labels.true_delays)
        count["abandon"] = sum(s.kind=="abandon" for s in labels.accepted)
        count["movement"] = sum(s.kind=="move" for s in labels.accepted)
        count["abandon_filtered_walking"] = sum(v=="walking" for v in labels.skipped.values())
        count["abandon_filtered_drop"] = sum(v=="drop_mask" for v in labels.skipped.values())
        result.append(dict(match=sh["stem"],char=d.char,side=side,ext=ext,counts=count,
                           distance=pressed,unsupported=unsupported,duration=duration,waits=waits,
                           missing=errors,skills=normalized,negatives=negatives,
                           expiry_shifts=labels.expiry_shifts,issued=issued_skills))
    return result


def audit_replays(args):
    data = sensor.RawWireCache(args.cache)
    selected = [sh for sh in data.shards if {5,18}&{sh["p1_char"],sh["p2_char"]}]
    by = defaultdict(list)
    with ProcessPoolExecutor(args.workers,initializer=begin,initargs=(args.cache,args.ext)) as pool:
        for i,rows in enumerate(pool.map(match_stats,selected),1):
            for record in rows:
                by[record["char"]].append(record)
            if not i%25:
                print(i,len(selected),{k:(len(v),sum(r["counts"]["v15"] for r in v)) for k,v in by.items()},flush=True)
    summary = {}
    for char,rows in by.items():
        total = {k:Counter() for k in ("counts","distance","duration","unsupported","waits")}
        for v in rows:
            for k in total:
                total[k].update(v[k])
        summary[char] = dict(**total, perspectives=len(rows),
                            base_only=[v["match"] for v in rows if not v["ext"]])
        print(char,total["counts"],flush=True)
    return dict(unique_matches=len(selected),summary=summary,matches=by,
                source=hashlib.sha256(Path(act.__file__).read_bytes()).hexdigest())



def mask_one(sh):
    stat = {}
    rep = None
    for side in (0,1):
        d = demo(CACHE,sh,side)
        char = d.char
        labeled, missed, cards = act.extract_skills(d)
        onsets = {i for i in range(1,len(d.keys)) if (d.active[i] or d.active[i-1]) and
                  500<=d.actions[i]<600 and d.actions[i]//20!=d.actions[i-1]//20}
        candidates = onsets-set(cards)
        examples = {s.e:s for s in labeled}
        counts = Counter(onsets=len(onsets),skill_cards=len(cards),tested=len(candidates),
                         matched=len(labeled),no_complete_trace=len(missed))
        detail = []
        for e in sorted(candidates):
            motion = SKILL_SLOT_MOTION[char].get(skill_slot(d.actions[e]))
            if not motion or motion not in act.MOTION_FOR[char]:
                counts["static_block"] += 1
                detail.append([e,d.actions[e],"static"])
                continue
            if char!=15 or motion not in act.GODS:
                continue
            if rep is None:
                rep = sensor.Replay(CACHE,EXT,sh)
            match = examples.get(e)
            idx = act.GODS[motion]
            # No raw tail offsets or approximated rates. Use the approved
            # perception layer. This is a mask test, not new training input.
            start = match.s-1 if match else e-1
            obs = PerceptionV15(side)
            points = {}
            for t in range(max(0,start-18),e):
                f,ex = rep.packet(t)
                v = obs.step(f,ex,sent=(ZERO,ZERO))
                if t>=start-1:
                    points[t] = v
            counts["god_calls"] += 1
            check_at = [(e-1,"onset")]
            if match:
                check_at.extend([(match.s-1,"start"), (match.p-1,"press")])
            violations = []
            for t,kind in check_at:
                v = points[t]
                prev = act.cues(points[t-1]) if t-1 in points else None
                now = act.cues(v)
                # Same mask evaluator called by questions(); no *inferred*
                # decision at s or p when the input landmarks don't exist.
                allowed = act._ready(char,motion,now,prev,start=(kind=="start"))
                counts[kind+"_checks"] += 1
                if not allowed:
                    counts[kind+"_block"] += 1
                    violations.append([kind,t,now.cd[idx] if now.cd else None])
            if violations:
                detail.append([e,d.actions[e],motion,violations])
        stat[side] = (char,counts,detail)
    return sh["stem"],stat


def audit_masks(args):
    cache = sensor.RawWireCache(args.cache)
    totals = defaultdict(Counter)
    violations = []
    with ProcessPoolExecutor(args.workers,initializer=begin,initargs=(args.cache,args.ext)) as pool:
        for i,(stem,sides) in enumerate(pool.map(mask_one,cache.shards,chunksize=4),1):
            for side,(char,stats,detail) in sides.items():
                totals[char].update(stats)
                violations.extend((stem,side,char,x) for x in detail)
            if i%400==0:
                print(i,len(cache.shards),len(violations),flush=True)
    print("masks",len(violations),totals[15],flush=True)
    return dict(matches=len(cache.shards),by_char=totals,violations=violations)



def history_check(args):
    """Fixed sent-history causality check; mutate the entire raw input
    channel *including* t and t+1, not just an unused future suffix.
    Also restore at differently sized offsets and replay physical tickets.
    """
    from dataclasses import replace
    import marshal
    import psutil
    proc = psutil.Process()
    if hasattr(proc, "cpu_affinity"):
        proc.cpu_affinity([proc.cpu_affinity()[0]])
    cache = sensor.RawWireCache(args.cache)
    cases = []
    times = []
    totals = Counter()
    for char in (5,18):
        for slot in (0,1):
            sh = next(s for s in cache.shards if s[f"p{slot+1}_char"]==char and
                      (args.ext/(s["stem"]+".npz")).exists() and s["num_frames"] > 6500)
            rows,_ = packets(cache,args.ext,sh)
            d = demo(cache,sh,slot)
            record = act.label_episode(rows,slot,d)
            one,two = PerceptionV15(slot),PerceptionV15(slot)
            ex,alt = act.Executor(),act.Executor()
            last = ZERO
            stats = Counter()
            history = []
            for i,label in enumerate(record.labels):
                f,e = rows[i]
                contaminated = (
                    replace(f, players=tuple(replace(u, kx=1 if u.kx<=0 else -1, ky=-u.ky,
                                                      buttons=u.buttons^63) for u in f.players)),
                    replace(e, players=tuple(replace(u,keys=tuple(-v-1 for v in u.keys))
                                             for u in e.players)))
                v = ex.inputs(act._observe(one,rows[i],slot,last))
                w = alt.inputs(act._observe(two,contaminated,slot,last))
                a,b = ex.plan(v),alt.plan(w)
                if v.bits()!=w.bits() or marshal.dumps(a.signature(),2)!=marshal.dumps(b.signature(),2):
                    raise AssertionError("raw key channel changed policy inputs")
                # Both branches see the already-issued commands, NOT the
                # demonstrator's mutated/recomputed target decisions.
                start = time.perf_counter_ns()
                step = act._drive(ex,v,ex.plan(v),label)
                elapsed = time.perf_counter_ns()-start
                if label.literal is None and i>128:
                    times.append(elapsed)
                if step != act._drive(alt,w,b,label):
                    raise AssertionError("different output")
                history.append((v,step))
                stats["ticks"] += 1
                stats["root_queries"] += a.root is not None
                stats["changed_sent_vs_human"] += step.key!=d.keys[i+1]
                stats["finish_queries"] += bool(a.root and a.root.name=="finish")
                last = step.key
                if len(history)==64:
                    n = (stats["restores"]*17+31)%64+1
                    snapshot = ex.snapshot()
                    notes = ex.rewind(n)
                    for (old,actual),rcpt in zip(history[-n:],notes,strict=True):
                        output = ex.replay_sent(old,rcpt)
                        if output.key!=actual.key:
                            raise AssertionError("physical input changed on rollback")
                    if ex.snapshot()!=snapshot:
                        raise AssertionError("wrong restored state")
                    stats["restores"] += 1
                    stats["replayed"] += n
                    history.clear()
            cases.append(dict(stem=sh["stem"],side=slot,char=char,counts=stats))
            totals.update(stats)
    return dict(cases=cases,counts=totals,latency_ns=np.percentile(times,[50,99]).tolist(),
                timing_unit="ns",latency_unit="us",step_us=(np.percentile(times,[50,99])/1000).tolist(),
                n=len(times),errors=0)



def suffix_check(args):
    """Separate the online information test from an offline relabelling test.
    Changing a finish can change which historical decision is inferred.
    No future raw key or teacher decision is passed into questions().
    """
    from dataclasses import replace
    from itertools import islice
    cache = sensor.RawWireCache(args.cache)
    counts, items = Counter(), []
    for char in (5,18):
        for side in (0,1):
            sh = next(s for s in cache.shards if s[f"p{side+1}_char"]==char and
                      (args.ext/(s["stem"]+".npz")).exists() and s["num_frames"]>6500)
            d = demo(cache,sh,side)
            rep = sensor.Replay(cache,args.ext,sh)
            for m in act.extract_skills(d)[0][:6]:
                lo, hi = max(0,m.s-100), min(rep.n,m.e+24)
                part = act.Demo(char,*(x[lo:hi] for x in d[1:]))
                rows = [rep.packet(i) for i in range(lo,hi)]
                source = act.label_episode(rows,side,part)
                if not any(x.p==m.p-lo and x.kind=="skill" for x in source.accepted):
                    continue
                base = list(act.validate_replay(rows,side,part,source))
                for kind, cut in (("before",m.s-1), ("parked",m.p-1)):
                    t = cut-lo
                    if t<0:
                        continue
                    changed = rows[:t+1]
                    for f,e in rows[t+1:]:
                        changed.append((replace(f,players=tuple(replace(u,kx=0,ky=0,buttons=0)
                                                                for u in f.players)),
                                        replace(e,players=tuple(replace(u,keys=(0,)*8) for u in e.players))))
                    fixed = next(islice(act.replay_labels(changed,side,source.labels),t,None))
                    altered = part._replace(keys=part.keys[:t+1]+(ZERO,)*(hi-lo-t-1))
                    new = act.label_episode(changed,side,altered)
                    other = list(act.replay_labels(changed,side,new.labels))
                    ref = base[t]
                    def compare(candidate):
                        return (ref[0].bits()==candidate[0].bits() and
                                ref[1].signature()==candidate[1].signature())
                    if not compare(fixed):
                        raise AssertionError("suffix read by live input path")
                    same = compare(other[t])
                    same_history = source.labels[:t]==new.labels[:t]
                    if not same_history:
                        counts[kind+".changed_past"]+=1
                    elif not same:
                        raise AssertionError("different input despite identical command receipts")
                    counts[kind+".n"]+=1
                    counts[kind+".fixed_equal"]+=1
                    counts[kind+".reinferred_equal"]+=int(same)
                    items.append(dict(match=sh["stem"],side=side,t=cut,phase=kind,identical_receipts=same_history,
                                      reinferred_equal=same,changed_fields=[k for k in ref[0] if ref[0][k]!=other[t][0][k]],
                                      original=ref[1].signature(),reinferred=other[t][1].signature()))
    return dict(counts=counts,checks=items)


# 02B: warm private lockstep lanes. Ground-truth outcomes are scored only
# AFTER the proposal and mask have been recorded. No writes to source trees.
def conflict_jobs(ch, mode, seed):
    import random
    rng = random.Random(seed+ch)
    motions = tuple(SKILL_SLOT_MOTION[ch].values())
    jobs = []
    def add(tag,m,pre,w,button="B",**kw):
        jobs.append(dict(tag=tag,m=m,pre="".join(map(str,pre)),w=w,button=button,**kw))

    if mode=="landing":
        for starter in ("jump8","hj8","j5a","j2a","j5b","j6c","airdash"):
            for frame in (range(23,82) if ch==5 else range(39,112)):
                pre=[8]*4+[5]*(frame-6)
                if starter=="airdash":
                    pre[14:17]=[6,5,6]
                elif starter=="j2a":
                    pre[17]=2
                elif starter=="j6c":
                    pre[17]=6
                add("landing","22" if ch==5 else "623",pre,1,starter=starter)

    if mode in ("calibrate","grid"):
        for m in motions:
            for d in (1,2,3,4,6):
                for n in (1,3,8,20):
                    for w in (1,5,12):
                        add("held",m,[d]*n,w)
        for x in (5,4,1,2):
            for w in (1,5,12):
                for g in range(21):
                    add("gap","236",[6]*8+[x]*g,w)
        for prev in motions:
            a,b,_ = act.SKILL[prev]
            for m in motions:
                for w0 in (1,6):
                    for gap in ([],[5],[4]*2,[5]*6):
                        for w in (1,5):
                            add("given_up",m,[a]+[b]*w0+gap,w,prev=prev)
        for d in (3,6,9):
            for gap in range(1,12):
                for w in (1,2,3,5):
                    add("dash_start","623",[d]+[5]*gap,w)
        for d in (1,4,7):
            for gap in range(1,12):
                for w in (1,2,4):
                    add("dash_back","214",[d]+[5]*gap,w)
    if mode == "calibrate":
        for m in motions:
            for pre in ((2,1,4),(2,3,6),(6,2,3),(2,5,2),(4,2,1),(6,5,6),(3,2,3),
                        (6,2),(6,3),(4,2),(2,1),(2,5),(2,3),(3,5),(1,5)):
                for gap in (0,3,7,11):
                    for w in (1,4,9):
                        add("pattern",m,list(pre)+[5]*gap,w)
        for m in motions:
            for d in (1,2,3,4,5,6):
                for w in (1,5,10):
                    add("sky",m,[8]*4+[5]*10+[d]*3,w)
    if mode=="calibrate":
        for _ in range(450):
            pre=[]
            for j in range(rng.randint(1,6)):
                pre += [rng.randint(1,6)]*rng.randint(1,5)
            add("mix",rng.choice(motions),pre,rng.randint(1,12),rng.choice(("B","C")))
    if mode in ("calibrate","grid"):
        for guard in (False,True):
            for last6 in (-1,1,2,3,4,5,7):
                for press in (9,11,13,15,16):
                    if last6+3>press:
                        continue
                    pre=[5]*(press-2)
                    if last6>=0:
                        pre[last6]=6
                    add("cancel","236",pre,1,guard=guard)
    if mode=="grid":
        # Independently seeded pressure sample, reported separately from
        # both the fixed grid and the mixed random population. In particular
        # force more than 300 denied *finishes* per fighter across the two.
        for _ in range(400):
            pre=[6]*rng.randint(1,22)+[rng.choice((1,2,4,5))]*rng.randint(0,9)
            add("random_forward","236",pre,rng.randint(1,13),rng.choice(("B","C")))
        for _ in range(80):
            pre=[4,5,4]+[5]*rng.randint(58,66)
            add("random_back",rng.choice(motions),pre,rng.randint(1,13),rng.choice(("B","C")))
    if mode=="windows":
        # Last held direction vs first edge, gaps in both axes, leading dash.
        for d,m in ((6,"236"),(4,"214"),(6,"623")):
            for run in (1,4,9,14,20):
                for g in range(1,17):
                    for w in (1,3,8):
                        add("window",m,[d]*run+[5]*g,w)
        for m in motions:
            for prev in ("623","236","214","22","6236","236214","6523","1214","323","6323"):
                for g in range(0,14,2):
                    add("priority",m,list(map(int,prev))+[5]*g,2)
        for d in (4,6):
            for mid in (1,2,3,4,5,6):
                for g in (1,3,6):
                    for w in (1,4):
                        add("center","623" if d==6 else "214",[d]+[mid]*g+[5],w)
        for d in (4,6):
            for g in range(0,35):
                for m in motions:
                    add("moving",m,[d,5,d]+[5]*g,1)
        for _ in range(550):
            pre=[]
            for j in range(rng.randint(2,9)):
                pre += [rng.randint(1,6)]*rng.randint(1,3)
            add("mix",rng.choice(motions),pre,rng.randint(1,13),rng.choice(("B","C")))
        for m in motions:
            for d in (1,2,3,4,5,6):
                for w in (1,5,10):
                    add("jump",m,[8]*4+[5]*10+[d]*3,w)
    if mode=="axes":
        for first,diag,m in ((4,1,"214"),(6,3,"623"),(6,3,"236")):
            for first_hold in (0,2,6,9,12,15):
                for gap in (1,3,6):
                    for last in (1,3):
                        for w in (1,5):
                            add("axes",m,[first]*first_hold+[diag]*gap+[first]*last+[5],w)
    if mode=="timing":
        # Character-specific cancellation timing. Prior inputs are real
        # levels, not a proposed macro. Probe the exact physical override.
        for shot in ("5C","2C","5B"):
            for frame in (14,18,21,23,26,30,33,35,38,41,44,47,50,55):
                for gap in (6,9,12,14,15):
                    for held in (False,True):
                        pre = [5]*(frame-2)
                        pre[0] = int(shot[0])
                        pre[max(1,frame-gap)] = 6
                        add("shot", "236",pre,1,"C",starter=shot,early=held)
        for w in (1,3,6):
            for d in (4,6):
                for delay in (1,2,3,4):
                    landing=47 if ch==5 else 93
                    p=landing+delay
                    pre=[9]*5+[5]*(p-1-w-5)
                    pre[-3]=d
                    add("turn", "214" if d==6 else "236",pre,w)
    if mode=="random":
        for _ in range(3450):
            m = rng.choice(motions)
            btn = rng.choice(("B","C"))
            w = rng.randint(1,13)
            tag = rng.choices(("walk","crouch","dash","jump","drop","mix","cancel"),
                              (27,17,12,10,16,15,3))[0]
            if tag=="cancel":
                press=rng.randint(9,17)
                pre=[5]*(press-2)
                if rng.random()<.8:
                    pre[rng.randint(1,5)]=6
                add(tag,m,pre,1,btn,guard=bool(rng.getrandbits(1)))
                continue
            if tag=="jump":
                # Sample actual airborne casts, not ground commands at landing.
                if ch==18:
                    m=rng.choice(("236","214","22"))
                else:
                    m="22"
                pre=[rng.choice((7,8,9))]*4+[5]*rng.randint(9,19)+[rng.randint(1,6)]*rng.randint(1,4)
            elif tag=="dash":
                d=rng.choice((4,6))
                pre=[d,5,d]+[5]*(rng.randint(3,9) if d==6 else rng.randint(28,35))
            elif tag=="drop":
                previous=rng.choice(motions)
                a,b,_=act.SKILL[previous]
                pause=rng.randint(1,9)
                pre=[a]+[b]*pause+[rng.randint(1,6)]*rng.randint(1,5)
                add(tag,m,pre,w,btn,previous=previous,drop_at=pause+1)
                continue
            elif tag=="mix":
                pre=[]
                for j in range(rng.randint(2,5)):
                    pre += [rng.randint(1,6)]*rng.randint(1,4)
            else:
                pre=[rng.choice((4,6) if tag=="walk" else (1,2,3))]*rng.randint(1,20)
                pre+=[5]*rng.randint(0,9)
            add(tag,m,pre,w,btn)
    return jobs


class WarmLane:
    """One isolated child at a time. Only physical keys after Trial setup."""
    def __init__(self,base,lane,ch,kind):
        self.base,self.lane,self.ch,self.kind = base,lane,ch,kind
        self.melee=kind=="cancel"
        self.env=None
        self.opens=0

    def close(self):
        if self.env is not None:
            self.env.close(abandon=True)
            self.env=None

    def open(self):
        from soku_ai.env import HeadlessBattleEnv
        from soku_ai.trial_l5_native import tick
        import psutil
        self.close()
        sensor.low_priority(self.base)
        folder=self.base/f"runtime_headless_worker{self.lane}"
        marker=folder/"l5-ready.txt"
        marker.unlink(missing_ok=True)
        pos=(604,658,0) if self.melee else (415,1050,972)
        skills=[0]*4+[255]*12
        if self.ch==5 and self.kind=="jump":
            skills[3],skills[11]=255,1   # 22 alt2: real native 572/573
        if self.kind.startswith("slot:"):
            _,name,level=self.kind.split(":")
            slot=next(i for i,m in SKILL_SLOT_MOTION[self.ch].items() if m==name)
            alt=2 if self.ch==5 else 1
            skills[slot],skills[slot+4*alt]=255,int(level)
        if self.kind.startswith(("matrix","duel")):
            alt,lv=map(int,self.kind.split(":")[1:])
            skills=[255]*16
            skills[4*alt:4*alt+4]=[lv]*4
            if self.kind.startswith("duel"):
                pos=(520,574,0)
        spec=[1,self.ch,0,6,21,0,0,0,0,1,1,*pos,0]+skills
        (folder/"l5-state.txt").write_text(" ".join(map(str,spec))+"\n",encoding="ascii")
        self.env=HeadlessBattleEnv("selfplay",worker=self.lane,port=25900+self.lane,
                                  p1_char=self.ch,p2_char=0,delay=0,delay_min=0,ext=True)
        self.env.reset()
        psutil.Process(self.env.proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        for _ in range(900):
            if marker.exists():
                break
            tick(self.env,ZERO,ZERO)
        if not marker.exists() or int(marker.read_text().split()[0])!=self.env.current.seq:
            raise RuntimeError("trial setup missing")
        if list(self.env.current_ext.players[0].skills)!=skills:
            raise RuntimeError("different skill loadout")
        self.opens+=1

    def ready(self):
        from soku_ai.trial_l5_native import tick
        if self.env is None:
            self.open()
        calm=0
        for _ in range(2600):
            f=self.env.current
            a,b=f.players
            if max(f.p1_wins,f.p2_wins)>=1 or min(a.hp,b.hp)<1550:
                self.open()
                calm=0
                continue
            dx=b.x-a.x
            steer=0
            if self.melee and abs(dx)>61:
                steer=1 if dx>0 else -1
            if not self.melee and (a.x<290 or a.x>550):
                steer=1 if a.x<290 else -1
            good=(f.match_state==2 and not steer and a.action==0 and a.y==0
                  and a.spirit>=600 and (not self.melee or (b.action==0 and b.y==0 and b.spirit>=520)))
            calm = calm+1 if good else 0
            if calm>=32:
                return
            tick(self.env,(steer,0,0),ZERO)
        raise RuntimeError("native neutral timeout")

    def measure(self,job,calibrate):
        from soku_ai.trial_l5_native import tick
        self.ready()
        env=self.env
        ex=act.Executor()
        stream=PerceptionV15()
        v=stream.step(env.current,env.current_ext,sent=(ZERO,ZERO))
        for _ in range(16):
            ex.step(v,(act.NONE,5,0,1))
            f,e=tick(env,ZERO,ZERO)
            v=stream.step(f,e,sent=(ZERO,ZERO))
        m=job["m"]
        pre=list(map(int,job["pre"]))
        a,b,c=act.SKILL[m]
        dirs=pre+[a]+[b]*job["w"]+[c]
        p=len(dirs)-1
        first=len(pre)
        at_contact=None
        rows=[]
        prefix_ok=True
        press_ok=True
        reason=""
        for i in range(len(dirs)+18):
            v=ex.inputs(v)
            q=ex.plan(v)
            if i==first:
                prefix_ok=q.root is not None and m in q.root.choices
                if not prefix_ok:
                    reason="prefix"
            if i==p:
                press_ok=bool(prefix_ok and q.root and job["button"] in q.root.choices)
                if prefix_ok and not press_ok:
                    reason="finish"
            # Use the real conditional grammar when admitted. For a denied
            # proposal, issue the exact physical keys as an isolated control.
            if job["tag"]=="drop" and i<=job["drop_at"]:
                if i==0:
                    ans=(job["previous"],)
                elif i==job["drop_at"]:
                    ans=(act.DROP,dirs[i],0,1)
                else:
                    ans=(act.WAIT,) if q.root else ()
            elif job["tag"] in ("dash","random_back") and i<3:
                ans=(str(dirs[0])*2,) if not i else ()
            elif i<first or i>p or not prefix_ok:
                buttons=act.BC[job["button"]] if i==p else int(self.melee and i==0)
                if i==0 and job["tag"]=="highjump":
                    buttons=8
                if job["tag"]=="landing":
                    if i==0 and job["starter"]=="hj8":
                        buttons=8
                    if i==17:
                        buttons={"j5a":1,"j2a":1,"j5b":2,"j6c":4}.get(job["starter"],0)
                if job["tag"]=="shot" and i==0:
                    buttons=act.BC[job["starter"][1]]
                if job.get("early") and i==first-2:
                    buttons=4
                ans=(act.NONE,dirs[i] if i<=p else 5,buttons,1)
            elif i==first:
                ans=(m,)
            elif i==p:
                ans=(job["button"],) if press_ok else None
            elif q.root:
                ans=(act.WAIT,)
            else:
                ans=()
            if i in (first,p):
                stage=[v["me.action"],v["me.frame"],v["me.hitstop"],v["me.y"],
                       v["me.face"],v["can_cancel_now"],v["me.spirit"]]
                if i==first:
                    arm=stage
                    arm_hint=getattr(q,"clean_wait",None)
                else:
                    finish=stage
                    state_at_press=_audit_inputs(v)
                    hint=getattr(q,"clean_wait",None)
                    if not calibrate and prefix_ok:
                        verdict=act.conflict(v,ex.state,job["button"])
                        reason=verdict.reason or reason
            if ans is None:
                k=act.key(c,act.BC[job["button"]],q.now.face)
            else:
                k=ex.step(v,ans).key
            k2=(1 if f.players[1].x>=f.players[0].x else -1,0,0) if job.get("guard") and i>=6 else ZERO
            f,e=tick(env,k,k2)
            player,foe=f.players
            if (player.kx,player.ky,player.buttons)!=k:
                raise RuntimeError("native echo differs")
            if self.melee and at_contact is None and 50<=foe.action<=166:
                at_contact=[i,foe.action]
            rows.append((player.action,player.face,k))
            if i>=p and (500<=player.action<600 or
                         (400<=player.action<500 and job["tag"]!="shot" and
                          (job["tag"]!="landing" or player.action!=finish[0]))):
                break
            if i>=p and not press_ok:
                # No plan is consumed after a counterfactual physical override.
                for _ in range(17):
                    f,e=tick(env,ZERO,ZERO)
                    player=f.players[0]
                    rows.append((player.action,player.face,ZERO))
                    if 500<=player.action<600 or (400<=player.action<500 and job["tag"]!="shot"
                            and (job["tag"]!="landing" or player.action!=finish[0])):
                        break
                break
            v=stream.step(f,e,sent=(k,k2))
        onset=next((j for j in range(p,len(rows)) if
                    (500 if job["tag"]=="shot" else 400)<=rows[j][0]<600 and
                    (job["tag"]!="landing" or rows[j][0]!=finish[0])),None)
        issued=rows[onset][0] if onset is not None else None
        actual=SKILL_SLOT_MOTION[self.ch].get(skill_slot(issued)) if issued is not None else None
        moves=[[i,r[0]] for i,r in enumerate(rows) if not i or r[0]!=rows[i-1][0]]
        return dict(**job,arm=arm,finish=finish,visible=state_at_press,contact=at_contact,p=p,
                    start_hint=arm_hint,clean_wait=hint,
                    predicted=(verdict.predicted if not calibrate and prefix_ok else None),
                    recognition_lag=(verdict.lag if not calibrate and prefix_ok else None),
                    prefix_ok=prefix_ok,allowed=press_ok,reason=reason,actual=actual,
                    lag=None if onset is None else onset-p,action=issued,transitions=moves,
                    world=[r[2] for r in rows[:p+1]])


def _situations(ch):
    """Physical controls, not admissions. Keep the entire 24-tick trace:
    staying in 540 is not a new 540, entering 540 seq1 from 541 IS."""
    rows=[]
    def add(tag,prefix,m,w,alt=0):
        for b in ("B","C"):
            rows.append(dict(tag=tag,loadout=f"matrix:{alt}:{max(1,alt)}" if alt else "matrix:0:0",
                             lead=prefix,m=m,w=w,button=b))
    for start in range(1,13):
        for w in (1,4,8,11,12,13):
            for m in ("623","22"):
                add("dash",[(6,8)]*start,m,w)
    for a in (2,4):
        if ch==5:
            for delay in range(12,67):
                for w in (1,7,11,13):
                    if w+1<=delay:
                        add("after214",[(2,0),(1,0),(4,a)]+[(5,0)]*(delay-w-1),"22",w)
            for delay in (12,18,25,32):
                for extra in (38,41,44,46,48,50,52,54,56,58,60):
                    add("followup",[(2,0),(1,0),(4,a)]+[(5,0)]*delay+[(5,2)]+[(5,0)]*(extra-9),"22",8)
        for w in (1,6,10,13):
            for d in (2,4,6):
                for gap in (1,5,11):
                    add("held_shot",[(d,a)]+[(5,0)]*gap,"623" if ch==5 else "236",w)
    for hj in (7,8,9):
        jump=[(hj,8)]+[(hj,0)]*3
        for fire in (9,16,24,31,36,39,42,47,50,54):
            for gap in (0,4,12,19):
                for w in (1,6,10,13):
                    add("ja22",jump+[(5,0)]*(fire-4)+[(5,1)]+[(5,0)]*gap,"22",w)
        for b in (1,2,4):
            for w in (3,6,8):
                for gap in (3,9,14):
                    add("air44",jump+[(5,0)]*12+[(6,b)]+[(5,0)]*gap+[(4,0)]*2+[(5,0)],"214",w)
        if ch==18:
            for fire in range(9,51):
                for age in (13,21,28):
                    for w in (1,9,11):
                        add("ja236",jump+[(5,0)]*(fire-4)+[(5,1)]+[(5,0)]*(age-1-w),"236",w,1)
    # No restart per instruction: sort loadouts and wait for calm between trials.
    return sorted(rows,key=lambda q:q["loadout"])


def _edges(ch):
    rows=[]
    def put(tag,prefix,m,w,button,alt=0):
        rows.append(dict(tag=tag,loadout=f"matrix:{alt}:{min(alt,1)}",
                         lead=prefix,m=m,w=w,button=button))
    for jump in (7,8,9):
        for hj in (0,8):
            base=[(jump,hj)]+[(jump,0)]*3
            for t in range(15,61):
                if ch==5:
                    for d,b,m,w in ((2,2,"236",7),(2,2,"214",6),(5,1,"623",10),
                                    (5,2,"214",6),(5,1,"623",1)):
                        put("landing",base+[(5,0)]*(t-4)+[(d,b)],m,w,"B")
                    # 6 before j2B; vary how far before touching the ground.
                    for gap in (0,1,3):
                        put("old6",base+[(5,0)]*(t-4)+[(6,0)]*3+[(3,0)]*gap+[(2,2)],
                            "236",7,"C")
                    put("low",base+[(5,0)]*(t-4),"236",4,"B")
                    put("flight",base+[(5,0)]*12+[(2,8)]*max(t-16,1),"236",4,"B")
                else:
                    put("air44",base+[(5,0)]*(t-4)+[(4,0)]*2+[(5,0)],"214",5,"C")
                    put("pending",base+[(5,0)]*(t-4)+[(6,4)]*2+[(5,0)]*7,"623",4,"B",1)
                    put("alt22",base+[(5,0)]*(t-4)+[(5,1)]+[(5,0)]*14,"22",8,"C",1)
                    put("air_start",[(2,0)]*3+[(1,0)]*3+[(4,0)]*4+[(jump,hj)]
                        +[(jump,0)]*(t-14),"214",7,"C")
    for n in range(1,16):
        for w in (1,4,8,12,13):
            for m in ("22","623","236"):
                put("dash_age",[(6,0),(5,0),(6,0)]+[(5,0)]*n,m,w,"B")
            put("release",[(6,8)]*n+[(5,8)]*2,"22",w,"B")
            put("brake",[(6,8)]*n+[(5,0)]*5,"623",w,"B")
    return sorted(rows,key=lambda q:q["loadout"])


def _witnesses(ch):
    """State-matched attempts for remaining sparse groups. Include both
    physical successes and failures, even outside the requested phase."""
    rows=[]
    def add(tag,path,m,w,btn="B",slot="",level=1):
        kind=f"slot:{slot}:{level}" if slot else "floor"
        rows.append(dict(tag=tag,lead=path,m=m,w=w,button=btn,loadout=kind))
    for jump in (7,8,9):
        up=[(jump,8)]+[(jump,0)]*3
        for t in range(14,65,2):
            sky=up+[(5,0)]*(t-4)
            if ch==5:
                for m,slot,lv in (("236","236",2),("236","236",3),("214","214",1)):
                    for prior in ([],[(6,0)]*3):
                        add("j2b",sky+prior+[(2,2)],m,7,"C" if lv==2 else "B",slot,lv)
                add("j6c",sky+[(6,4)]+[(5,0)]*22,"22",8,"C")
                add("j5b",sky+[(5,2)],"22",9,"B")
                add("recovery",sky+[(5,2)]+[(5,0)]*9+[(6,0),(5,0)],"623",8,"C")
                add("ja",sky+[(5,1)]+[(5,0)]*26,"623",10)
                add("fall",sky+[(5,0)]*4,"236",5)
                add("flight",sky+[(2,8)]*10,"236",6,"C")
                add("flight2",sky+[(2,8)]*12,"236",6,"C","236",3)
                add("ja22",sky+[(5,1)]+[(5,0)]*6,"22",9,"C")
            else:
                # HJ, late fall, and attempted air-dash interleavings.
                add("escape",sky+[(2,4)]+[(5,0)]*20+[(6,0)]*2+[(5,0)]*7,"623",4,"B","623")
                add("fall44",sky+[(2,2)]+[(5,0)]*16+[(4,0)]*2+[(5,0)],"214",5,"C","214")
                add("late44",up+[(6,8)]*t+[(5,0)]*10+[(4,0)]*2+[(5,0)],"214",5,"C","214")
                add("late22",up+[(6,8)]*t+[(5,0)]*6,"22",9,"C")
                add("latejump",[(2,0)]*2+[(1,0)]*3+[(4,0)]*4+[(jump,8)]*3,"214",t%13+1,"C")
    if ch==5:
        for t in range(5,60):
            for w in (4,8,12):
                p=[(6,8)]*5+[(6,9)]+[(5,0)]*t
                add("da",p,"22",w)
                add("da6",p+[(6,0),(5,0)],"623",w)
                add("alt214",[(2,0),(1,0),(4,2)]+[(5,0)]*t,"22",w,"B","214")
    return sorted(rows,key=lambda item:item["loadout"])


def _control(warm,job):
    from soku_ai.trial_l5_native import tick
    warm.ready()
    env=warm.env
    f,e=env.current,env.current_ext
    stream=PerceptionV15()
    v=stream.step(f,e,sent=(ZERO,ZERO))
    ex=act.Executor()
    for d,btn in [(5,0)]*16+job["lead"]:
        k=ex.step(v,(act.NONE,d,btn,1)).key
        f,e=tick(env,k,ZERO)
        v=stream.step(f,e,sent=(k,ZERO))
    m=job["m"]
    prefix=m in ex.plan(v).root.choices
    for n in range(job["w"]+1):
        if prefix:
            ans=(m,) if not n else () if ex.plan(v).root is None else (act.WAIT,)
        else:
            ans=(act.NONE,act.SKILL[m][int(n!=0)],0,1)
        k=ex.step(v,ans).key
        f,e=tick(env,k,ZERO)
        v=stream.step(f,e,sent=(k,ZERO))
    plan=ex.plan(v)
    b=job["button"]
    allowed=bool(prefix and plan.root and b in plan.root.choices)
    if allowed:
        k=ex.step(v,(b,)).key
    else:
        k=act.key(act.SKILL[m][-1],act.BC[b],v["me.face"])
    track=[_scene(f,e)]
    for n in range(24):
        world=k if not n else ZERO
        f,e=tick(env,world,ZERO)
        if (f.players[0].kx,f.players[0].ky,f.players[0].buttons)!=world:
            raise RuntimeError("control command echo")
        track.append(_scene(f,e))
        if f.match_state!=2:
            break
    row=dict(**job,allowed=allowed,prefix=prefix,pre=_audit_inputs(v),
             a=track[0][0],seq=track[0][1],origin=0,track=track,key=k,
             h=act._dirs(ex.state.history if not allowed else ex.state.history[:-1],v["me.face"]))
    _classify(row,warm.ch)
    return row


def conflict_lane(spec):
    lane,base,dest,ch,mode,jobs=spec
    os.environ.update(SOKU_AI_ROOT=str(base), SOKU_L5_TEST="1")
    sensor.low_priority(base)
    game=None
    try:
        with (dest/f"lane-{lane}.jsonl").open("x",encoding="utf-8") as fh:
            for j,job in enumerate(jobs):
                kind=job.get("loadout",job["tag"] if job["tag"] in ("cancel","jump") else "floor")
                if game is None or game.kind!=kind:
                    if game is not None:
                        game.close()
                    game=WarmLane(base,lane,ch,kind)
                if j%50==0:
                    sensor.low_priority(base)
                result=(_control(game,job) if mode in ("situations","edges","witness") else
                        game.measure(job,mode in ("calibrate","windows","timing","axes","air-table")))
                fh.write(json.dumps(dict(char=ch,**result),separators=(",",":"))+"\n")
                fh.flush()
                if (j+1)%100==0:
                    print("lane",lane,j+1,len(jobs),flush=True)
    finally:
        if game is not None:
            game.close()


def warm_native(args):
    from soku_ai.trial_l5_native import IMMUTABLE,DLL
    if not 2<=args.workers<=12 or args.workers%2:
        raise ValueError("need even number of private workers")
    dest=args.out
    dest.mkdir(parents=True,exist_ok=False)
    n=args.workers//2
    cases={ch:(_witnesses(ch) if args.mode=="witness" else
               _situations(ch) if args.mode=="situations" else _edges(ch) if args.mode=="edges"
               else conflict_jobs(ch,args.mode,args.seed))
           for ch in (5,18)}
    if args.mode=="air-table":
        if n != 6:
            raise ValueError("one private lane per character x variant x level")
        for ch in cases:
            cases[ch]=[dict(tag=kind,m=motion,button=button,pre=pre,w=w,loadout=f"matrix:{alt}:{lv}")
                       for kind,pre in (("ground",""),("jump","88885555555555"),
                                        ("highjump","88888855555555555555555"))
                       for w in (1,4,8) for motion in SKILL_SLOT_MOTION[ch].values()
                       for button in act.BC for alt,lv in ((0,0),(0,4),(1,1),(1,4),(2,1),(2,4))]
    save(dest/"manifest.json",dict(source=hashlib.sha256(Path(act.__file__).read_bytes()).hexdigest(),
         mode=args.mode,seed=args.seed,bridge=hashlib.sha256(DLL.read_bytes()).hexdigest(),
         requested={ch:len(payload) for ch,payload in cases.items()}))
    with sensor.private_worker(args.native,dest):
        base=Path(os.environ["SOKU_AI_ROOT"])
        src=base/"runtime_headless"
        def copy(path,target):
            if Path(path).relative_to(src).as_posix() in IMMUTABLE:
                os.link(path,target)
            else:
                shutil.copyfile(path,target)
        lanes=[]
        for ch in (5,18):
            ordered=(cases[ch] if args.mode=="air-table" else
                     sorted(cases[ch],key=lambda x:{"jump":1,"cancel":2}.get(x["tag"],0)))
            for i in range(n):
                lane=len(lanes)+1
                shutil.copytree(src,base/f"runtime_headless_worker{lane}",copy_function=copy)
                lanes.append((lane,base,dest,ch,args.mode,ordered[i::n]))
        with ProcessPoolExecutor(len(lanes)) as pool:
            list(pool.map(conflict_lane,lanes))


# 02C. An independent census at actual key/recognition frames. No BC
# cache; retain only per-event audits, never trajectory tensors.
def _audit_inputs(v):
    keys=("character","action","sequence","frame","pose","sub","x","y","vx","vy",
          "face","hitstop","spirit","frame_flags","attack_flags","air","charged_attack")
    fields={k:v["me."+k] for k in keys}
    fields["skills"]=list(v["me.skills"] or ())
    fields["cancel"]=v["can_cancel_now"]
    fields["contact"]=v["contact"]
    fields["age"]=v["t"]-v["result_t"]
    return fields


def _census_shard(job):
    from soku_ai import protocol as wire
    item,sh=job
    d=demo(CACHE,sh,item["side"])
    windows=[]
    rec=sensor.Replay(CACHE,EXT,sh) if item["ext"] else None
    for s,p,e,action,m,b,first in item["skills"]:
        side=item["side"]
        if not (0<s<p<=e and d.actions[e]==action):
            raise ValueError("source alignment")
        stream=PerceptionV15(side)
        views={}
        for u in range(max(0,s-28),e):
            if rec:
                f,ex=rec.packet(u)
            else:
                f=CACHE.reconstruct_frame(sh["frame_start"]+u)
                ex=wire.Ext(f.seq)
            v=stream.step(f,ex,sent=(ZERO,ZERO))
            if u in (s-1,p-1,e-1):
                views[u]=_audit_inputs(v)
        end=views[p-1]
        occurrence=views[e-1]
        sig=d.keys[max(0,s-16):s]
        # Reconstruct the previously emitted macro, not human pre-roll.
        past=sig+tuple(act.key(int(k),0,d.faces[h-1]) for h,k in
                        enumerate(str(act.SKILL[m][0])+str(act.SKILL[m][1])*(p-s-1),s))
        windows.append(dict(match=item["match"],side=side,s=s,p=p,e=e,action=action,
                            motion=m,button=b,variant=(action-500)%20//5,start=views[s-1],
                            pressed=end,recognized=occurrence,history=past[-16:],ext=item["ext"]))
    return windows


def census(args):
    # Task 02B is frozen. The new code must not drop any of these positives.
    root=ROOT.parent/"v15-review/phase0/action-b/replay.json"
    old=json.loads(root.read_text(encoding="utf-8"))
    cache=sensor.RawWireCache(args.cache)
    jobs=[(item,cache.shard_for(item["match"])) for items in old["matches"].values() for item in items]
    with ProcessPoolExecutor(args.workers,initializer=begin,initargs=(args.cache,args.ext)) as pool:
        groups=list(pool.map(_census_shard,jobs))
    return dict(sha256=hashlib.sha256(root.read_bytes()).hexdigest(),windows=[u for g in groups for u in g])


# Task 02C: continuous hostile native games. There is no neutral reset
# between attempts and the opponent remains active during the scoring tail.
def result24(start, transitions):
    previous = start
    for step, move, seq in transitions:
        if ((move != previous[0] or seq < previous[1]) and
                (400 <= move < 600 or 200 <= move <= 203)):
            return step, move
        previous = move, seq
    return None, None


def group_of(move, cancel):
    if 50 <= move < 150:
        return "hit"
    if 150 <= move <= 166:
        return "guard"
    if 180 <= move < 200:
        return "tech"
    if 200 <= move <= 215:
        return "mobility"
    if move >= 500:
        return "skill"
    if move >= 400:
        return "shot"
    if move >= 300:
        return "melee_cancel" if cancel else "melee_other"
    return "free"


def _foe(frame, rng, drive):
    """Independent dummy. Its directions and random stream never feed the mask."""
    if drive[0]==0:
        p,q=frame.players
        delta=p.x-q.x
        front=1 if delta>0 else -1
        n=rng.randrange(100)
        if abs(delta)>140:
            if n<66:
                key=(front,0,0)
            elif n<76:
                key=(front,-1,0)
            elif n<93:
                key=(0,0,rng.choice((2,4)))
            else:
                key=(-front,rng.randrange(2),0)
        elif n<24:
            key=(-front,rng.randrange(2),0)
        elif n<38:
            key=(front,0,0)
        elif n<87:
            key=rng.choice(((0,0,1),(0,1,1),(0,0,1),(front,0,1),(0,0,2),(0,0,4)))
        else:
            key=(0,0,0)
        drive[:]=[rng.randint(3,11),key]
    drive[0]-=1
    x,y,b=drive[1]
    return (x,y,b if drive[0] else 0)


def _propose(v, ex, query, rng, wait, force, style):
    if not query.root:
        return (), wait, False
    if query.root.name=="finish":
        available=[x for x in act.BC if x in query.root.choices]
        if ex.state.sent-1>=wait:
            if available:
                return (rng.choice(available),), wait, False
            if force and rng.random()<0.15:
                return (rng.choice(tuple(act.BC)),),wait,True
        if act.DROP in query.root.choices and rng.random()<.12:
            return (act.DROP,rng.choice((1,2,4,5,6)),0,rng.choice((1,2,4))),wait,False
        return (act.WAIT,),wait,False
    a=v["me.action"] or 0
    air=(v["me.y"] or 0)>0
    busy=a>=300 or 50<=a<=199
    r=rng.random()
    offered=[m for m in query.root.choices if m in act.SKILL]
    if style=="rush" and offered:
        if a in (200,201,202,203,204) and rng.random()<.8:
            return (rng.choice(offered),),rng.choice((1,1,2,3)),False
        if not busy and r<.76:
            return (rng.choice(("66","44","66","66","HJ9")),),wait,False
    # Two stress regimes are interleaved with free brawls. No filter
    # on which skills to try: all versions are proposed in all states.
    if style=="defend":
        if not busy and not air and r<.87:
            return (act.NONE,rng.choice((1,4,4)),0,rng.choice((3,5,8))),wait,False
        if 150<=a<=166 and offered and rng.random()<.75:
            return (rng.choice(offered),),rng.choice((1,1,2,3)),False
    if style=="air":
        if not busy and not air and r<.65:
            if r<.34:
                return (rng.choice(("HJ7","HJ8","HJ9")),),wait,False
            return (act.NONE,rng.choice((7,8,8,9)),0,rng.randint(3,6)),wait,False
        if a in (6,7,8,9,208,209,210,211,212) and air and rng.random()<.6:
            return (act.NONE,5,rng.choice((1,1,1,1,2,4)),rng.randint(1,4)),wait,False
        if busy and air and offered and rng.random()<.66:
            return (rng.choice(offered),),rng.choice((1,1,2,3)),False
    if style=="melee":
        if not busy and not air and rng.random()<.86:
            return (act.NONE,rng.choice((2,4,5,5,6)),1,rng.randint(1,4)),wait,False
        if 300<=a<400 and offered and rng.random()<.82:
            return (rng.choice(offered),),rng.choice((1,1,3,6)),False
    # Ask for all motions even in air, hitstun and recovery. No fallback
    # to a known-compatible slot: it is the mask, not the sampler, under test.
    if offered and r<(0.43 if busy else 0.23 if air else 0.16):
        return (rng.choice(offered),),rng.choice((1,1,1,1,2,3,4,6,8,11,13)),False
    if not busy and r<(.43 if style=="air" else .31):
        opts=("44","66","66") if air else ("66","44","HJ7","HJ8","HJ9")
        return (rng.choice(opts),),wait,False
    if not busy and r<(.68 if style!="defend" else .47):
        btn=rng.choice((1,1,1,2,4,8))
        direction=rng.choice((2,4,5,5,6)) if not air else rng.choice((2,5,5,6,8))
        return (act.NONE,direction,btn,rng.randint(1,4)),wait,False
    if style=="defend" and rng.random()<.7:
        return (act.NONE,rng.choice((1,4)),0,8),wait,False
    return (act.NONE,rng.choice((1,2,3,4,4,5,6,6,7,8,9)),0,rng.choice((1,2,3,5,8))),wait,False


def _finish_sample(game, frame, v, ex, button, forced, number):
    own=frame.players[0]
    fields=_audit_inputs(v)
    fields.update(max_spirit=v["me.max_spirit"],flight=v["me.flight"],time_stop=v["me.time_stop"])
    return dict(t=number,m=ex.state.motion,b=button,forced=forced,pre=fields,
                a=own.action,seq=own.sequence,y=own.y,wx=frame.displayed_weather,
                h=act._dirs(ex.state.history,ex.state.facing),keys=ex.state.history,
                sent=ex.state.sent,face=ex.state.facing,game=game,changes=[],
                reason=act.conflict(v,ex.state,button).reason)


def _duel_match(proc, ch, stream, number, limit, rng, p2_rng, force, style, game, log, stats):
    from collections import deque
    from soku_ai.trial_l5_native import tick
    ex=act.Executor()
    f=proc.current
    past=deque([_scene(f,proc.current_ext)],maxlen=22)
    v=stream.step(f,proc.current_ext,sent=(ZERO,ZERO))
    wait=1
    drive=[0,ZERO]
    watch=None
    start=number
    while f.match_state==2 and (number<limit or watch is not None):
        v=ex.inputs(v)
        query=ex.plan(v)
        if watch is None:
            ans,wait,override=_propose(v,ex,query,rng,wait,force,style)
            if ans and ans[0] in act.BC:
                watch=_finish_sample(game,f,v,ex,ans[0],override,number)
                _press_geometry(watch,v,past)
                previous=(watch["a"],watch["seq"])
            if ans:
                stats["ask."+str(ans[0])]+=1
        else:
            ans=(act.NONE,5,0,1)
            override=False
        if override:
            # Separate forced cohort. Never relax Plan or mutate production
            # masks. Expose the exact denied key to the private game only.
            key=act.key(act.SKILL[ex.state.motion][-1],act.BC[ans[0]],act.command_face(v,query.now))
            ex._commit(act.State(v["t"],query.now,key),act.Step(key,ans,query.edges,"probe"))
        else:
            key=ex.step(v,ans).key
        other=_foe(f,p2_rng,drive)
        f,e=tick(proc,key,other)
        past.append(_scene(f,e))
        number+=1
        p=f.players[0]
        if (p.kx,p.ky,p.buttons)!=key:
            raise RuntimeError("physical echo mismatch")
        stats["foe_guard"]+=150<=f.players[1].action<=166
        stats["foe_attack"]+=300<=f.players[1].action<600
        if watch is not None:
            watch["track"].append(past[-1])
            if "key" not in watch:
                watch["key"]=key
            now=(p.action,p.sequence)
            elapsed=number-watch["t"]
            if now!=previous:
                watch["changes"].append((elapsed,*now))
                previous=now
            if elapsed==24 or f.match_state!=2:
                trigger,actual=result24((watch["a"],watch["seq"]),watch["changes"])
                got=(SKILL_SLOT_MOTION[ch].get(skill_slot(actual)) if actual and actual>=500 else
                     "dash" if actual and actual<300 else "shot" if actual else None)
                status="none" if not actual else "right" if got==watch["m"] else "wrong"
                watch.update(window=elapsed,result=status,actual=actual,got=got,trigger=trigger,
                             group=group_of(watch["a"],watch["pre"]["cancel"]))
                log.write(json.dumps(watch,separators=(",",":"))+"\n")
                if elapsed<24:
                    stats["censored"]+=1
                else:
                    stats["forced" if watch["forced"] else "allowed"]+=1
                watch=None
        v=stream.step(f,e,sent=(key,other))
    stats["frames"]+=number-start
    return number


def _duel_lane(job):
    import random
    from soku_ai.env import HeadlessBattleEnv
    from soku_ai.trial_l5_native import tick
    import psutil
    base,dest,lane,ch,mode,seed,limit,force=job
    os.environ.update(SOKU_AI_ROOT=str(base))
    if mode:
        os.environ["SOKU_L5_TEST"]="1"
    else:
        os.environ.pop("SOKU_L5_TEST",None)
    rng=random.Random(seed)
    enemy=random.Random(seed+91991)
    stats=Counter()
    t,game=0,0
    with (dest/f"{ch}-{lane}.jsonl").open("x",encoding="utf-8") as log:
        while t<limit:
            sensor.low_priority(base)
            game+=1
            warm=WarmLane(base,lane,ch,f"duel:{mode}:1")
            try:
                if mode:
                    warm.open()
                else:
                    warm.env=HeadlessBattleEnv("selfplay",worker=lane,port=25900+lane,p1_char=ch,
                        p2_char=0,delay=0,delay_min=0,ext=True)
                    warm.env.reset()
                    psutil.Process(warm.env.proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                proc=warm.env
                if mode:
                    # Unpin the Trial dummy through real contact before
                    # scoring. No steering/reset hook is active in the bout.
                    for j in range(120):
                        f,e=tick(proc,(0,0,int(j==10)),ZERO)
                        if 50<=f.players[1].action<=166:
                            break
                    else:
                        raise RuntimeError("dummy not released")
                while t<limit:
                    for _ in range(1700):
                        if max(proc.current.p1_wins,proc.current.p2_wins)>=2 or proc.current.match_state==2:
                            break
                        tick(proc,ZERO,ZERO)
                    if max(proc.current.p1_wins,proc.current.p2_wins)>=2 or proc.current.match_state!=2:
                        break
                    if mode:
                        equipped=proc.current_ext.players[0].skills
                        if any(equipped[mode*4+i]==255 for i in range(4)):
                            raise RuntimeError("loadout lost")
                    style=("mixed","defend","air","melee","rush","air","defend","melee",
                           "rush","air","melee")[(stats["rounds"]+lane+game)%11]
                    t=_duel_match(proc,ch,PerceptionV15(),t,limit,rng,enemy,force,style,game,log,stats)
                    stats["rounds"]+=1
                    log.flush()
                    if mode:
                        break  # new private setup for the next alt round
            finally:
                warm.close()
            print(ch,lane,game,t,stats["allowed"],stats["forced"],flush=True)
    save(dest/f"{ch}-{lane}.json",dict(stats=stats,ch=ch,seed=seed,games=game))


def _scene(f,e):
    me,op=f.players
    return [me.action,me.sequence,e.players[0].frame,me.face,me.x,me.y,
            op.x,op.y,op.action,op.face,op.vx]


def _press_geometry(row, v, past):
    # Adjudication only. Keep a copy of what was PUBLIC at the key and
    # independently log the real path, including both sides of the turn.
    row.update(public_x=v["me.x"],visible_x=v["opp.x"],visible_vx=v["opp.vx"],
               tau=v["tau"],view_t=v["t"],seen_face=v["me.face"],
               track=list(past),origin=len(past)-1)
    if 0<=v["t"]-v["tau"]<len(past) and v["tau"]>=0:
        if past[-1-(v["t"]-v["tau"])][6]!=v["opp.x"]:
            raise ValueError("visible opponent timestamp mismatch")


def _classify(row, ch):
    start=row["a"],row["seq"]
    trace=row["track"][row["origin"]+1:]
    transitions=[(i,t[0],t[1]) for i,t in enumerate(trace,1)]
    trigger,actual=result24(start,transitions)
    got=(SKILL_SLOT_MOTION[ch].get(skill_slot(actual)) if actual and actual>=500 else
         "dash" if actual and actual<300 else "shot" if actual else None)
    row.update(window=len(trace),trigger=trigger,actual=actual,got=got,
               result="none" if not actual else "right" if got==row["m"] else "wrong",
               group=group_of(row["a"],row["pre"]["cancel"]))


def _wake_round(env, ch, lane, rng, serial, quota, calibrate, logfile, totals, game, repeat=False, late=False):
    """P2 physically knocks P1 down with Reimu's 3A, then idles,
    attacks or crosses by jumping. No stun/face/position injection."""
    from collections import deque
    from soku_ai.trial_l5_native import tick
    ex=act.Executor()
    stream=PerceptionV15()
    f,e=env.current,env.current_ext
    v=stream.step(f,e,sent=(ZERO,ZERO))
    past=deque([_scene(f,e)],maxlen=22)
    target=watch=None
    rolling=0
    last_sweep=-999
    last_jump=-999
    last_away=0
    prev=None
    for n in range(13000):
        if f.match_state!=2 or (totals["allowed"]>=quota and not watch):
            break
        v=ex.inputs(v)
        q=ex.plan(v)
        a=v["me.action"]
        awake=197<=a<=199
        if a==98 and prev!=98:
            # Forward/backward roll and no roll. A dash key, not just a
            # horizontal direction, is required for a moving recovery.
            j=(serial+lane)%10
            rolling=0 if repeat or late else (1 if j in (0,1,2,3,4) else -1 if j==5 else 0)
        if awake and not (prev is not None and 197<=prev<=199):
            serial+=1
            end=(24 if ch==5 else 19) if a==199 else (56 if ch==5 else 54)
            behavior=rng.choice(("jump","walk","press","still"))
            if a==199:
                behavior=rng.choice(("jump","walk","press","walk","still","jump"))
            if not calibrate and a==197:
                behavior=rng.choice(("jump","jump","jump","still","walk"))
            # Exercise both sides of the last pose change, including
            # requests made before a forced turn and on the unlock tick.
            lag=rng.choice((0,1,2,3,4,5,6,7,8,10))
            wait=rng.randint(1,min(7,13-lag))
            m=rng.choice(("236","214","623","22"))
            if calibrate:
                m=rng.choice(("236","214","623"))
                lag=rng.choice((1,2,5,6,7,8))
                wait=1
            target=dict(start=n,face0=v["me.face"],wake=a,style=behavior,end=end,lag=lag,
                        begin=end-lag-wait-1,wait=wait,m=m,b=rng.choice(tuple(act.BC)),
                        inverted=calibrate and bool(rng.randrange(2)),number=serial,
                        history=[],sent_keys=[],start_x=v["me.x"])
            if repeat:
                target.update(m="236",b="C",inverted=False,style="still",begin=end-16,
                              variant=(serial+lane)%4)
            if late:
                # Separate stratum: a jump timed to cross after the key.
                # All attacks have horizontal direction, no 22 padding.
                lag=rng.choice((6,7,8,9,10))
                wait=rng.choice((1,2,3))
                target.update(m=rng.choice(("623","214","236")),style="late_jump",wait=wait,
                              begin=end-lag-wait-1)
        if target:
            t=n-target["start"]
            target["history"].append(_scene(f,e))
        answer=(act.NONE,5,0,1)
        if late and not watch and a<=5 and not 565<=v["me.x"]<=715:
            right=v["me.x"]<565
            answer=(act.NONE,6 if right==(q.now.face>0) else 4,0,1)
        if a==98 and rolling and not watch:
            answer=(act.NONE,6 if rolling>0 else 4,8,1)
        raw=None
        if target and not watch and awake:
            u=t-target["begin"]
            m=target["m"]
            if repeat and 0<=u<=16:
                # Original double quarter-circle, normalized second
                # attempt and two matched controls without first press.
                variant=target["variant"]
                path="66522223666222336" if variant%2==0 else "66522223666233336"
                bits=4 if u==16 or (variant<2 and (u==10 or not variant and 10<u<=13)) else 0
                answer=(act.NONE,int(path[u]),bits,1)
                if u==16:
                    raw=act.key(6,4,q.now.face)
            elif calibrate and 0<=u<=target["wait"]+1:
                # Physical control, deliberately independent of the policy.
                face=target["face0"]*(-1 if target["inverted"] else 1)
                done=u==target["wait"]+1
                d=act.SKILL[m][2 if done else int(u!=0)]
                raw=act.key(d,act.BC[target["b"]] if done else 0,face)
                answer=(act.NONE,act.direction(raw,q.now.face),raw[2],1)
            elif not calibrate:
                if u==0 and m in q.root.choices:
                    answer=(m,)
                elif q.root is None:
                    answer=()
                elif q.root.name=="finish":
                    if u>=target["wait"]+1 and target["b"] in q.root.choices:
                        answer=(target["b"],)
                    elif u>=target["wait"]+1:
                        target.setdefault("blocked",[]).append([t,act.conflict(v,ex.state,target["b"]).reason])
                        answer=(act.WAIT,)
                    else:
                        answer=(act.WAIT,)
        if not awake and (not q.root or q.root.name=="finish"):
            answer=() if not q.root else ((act.DROP,5,0,1) if act.DROP in q.root.choices else (act.WAIT,))
        release=(raw is not None and raw[2]) or (answer and answer[0] in act.BC)
        if release:
            watch=_finish_sample(game,f,v,ex,target["b"],False,n)
            watch.update(m=target["m"],wake=target["wake"],mode=target["style"],
                         number=serial,face0=target["face0"],inverted=target["inverted"],
                         at=t,calibration=calibrate,lead=target["history"][:],
                         variant=target.get("variant"),
                         emitted=target["sent_keys"][:],blocked=target.get("blocked",[]))
            _press_geometry(watch,v,past)
        k=ex.step(v,answer).key
        if raw is not None and k!=raw:
            raise RuntimeError("calibration input changed")
        if release:
            watch["emitted"].append(k)
        if awake and target and t>=target["begin"]:
            target["sent_keys"].append(k)
        # P2's controller and the outcome recorder have no path into ex.
        me,foe=f.players
        dx=me.x-foe.x
        sign=1 if dx>0 else -1
        distance=abs(dx)
        k2=ZERO
        if late and (awake or a==98):
            # Ordinary jump *before* the turn. Use the recovery pose,
            # not predicted contact, to set the opponent's input.
            if n-last_jump>60 and ((ch==5 and a==199 and 3<=t<=5) or
                                   (ch==18 and a==98 and v["me.frame"]>=4)):
                last_jump=n
                last_away=sign
            if n-last_jump<5:
                k2=(last_away,-1,0)
            elif distance>42 and a==98:
                k2=(sign,0,0)
        elif target and awake:
            remain=target["end"]-t
            if target["style"]=="jump":
                # Try to overfly the rising player, not just jump next
                # to a roll whose horizontal displacement is already over.
                launch=(3<=t<=8 if a==197 and not calibrate else 9<=remain<=18)
                if launch and n-last_jump>60 and foe.action<=5:
                    last_jump=n
                    last_away=sign
                if n-last_jump<5:
                    k2=(last_away,-1,0)
                elif remain>18 and distance>46:
                    k2=(sign,0,0)
            elif target["style"]=="press" and 1<=remain<=6 and distance<96:
                k2=(0,0,1)
            elif target["style"] in ("walk","press") and distance>42:
                k2=(sign,0,0)
        elif not watch:
            if late and me.action<=5 and not 565<=me.x<=715:
                if distance<155:
                    k2=(1 if me.x<565 else -1,0,0)
            elif me.action<=5 and foe.action<=5 and distance<73 and n-last_sweep>48:
                k2=(sign,1,1)
                last_sweep=n
                totals["sweep"]+=1
            elif distance>47 and (foe.action<=5 or foe.action==200):
                k2=(sign,0,8 if distance>175 and foe.spirit>=240 else 0)
        if target and not awake:
            if not watch:
                totals["no_press"]+=1
            target=None
        prev=a
        f,e=tick(env,k,k2)
        if (f.players[0].kx,f.players[0].ky,f.players[0].buttons)!=k:
            raise RuntimeError("wake physical echo")
        snap=_scene(f,e)
        past.append(snap)
        if watch:
            watch["track"].append(snap)
            if n-watch["t"]==23 or f.match_state!=2:
                _classify(watch,ch)
                logfile.write(json.dumps(watch,separators=(",",":"))+"\n")
                if watch["window"]==24:
                    totals["allowed"]+=1
                else:
                    totals["censored"]+=1
                watch=None
                target=None
        v=stream.step(f,e,sent=(k,k2))
    totals["ticks"]+=n
    logfile.flush()
    return serial


def _wake_lane(job):
    import random,psutil
    from soku_ai.env import HeadlessBattleEnv
    from soku_ai.trial_l5_native import tick
    base,dest,lane,ch,mode,seed,limit,force=job
    os.environ["SOKU_AI_ROOT"]=str(base)
    os.environ.pop("SOKU_L5_TEST",None)
    rng=random.Random(seed)
    stats=Counter()
    serial=0
    game=0
    with (dest/f"{ch}-{lane}.jsonl").open("x",encoding="utf-8") as log:
        while stats["allowed"]<limit:
            sensor.low_priority(base)
            game+=1
            if game>max(5,limit//3):
                raise RuntimeError("wake quota not progressing")
            env=HeadlessBattleEnv("selfplay",worker=lane,port=25900+lane,p1_char=ch,
                                  p2_char=0,delay=0,delay_min=0,ext=True)
            try:
                env.reset()
                psutil.Process(env.proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                while stats["allowed"]<limit:
                    for _ in range(1500):
                        if env.current.match_state==2 or max(env.current.p1_wins,env.current.p2_wins)>=2:
                            break
                        tick(env,ZERO,ZERO)
                    if env.current.match_state!=2 or max(env.current.p1_wins,env.current.p2_wins)>=2:
                        break
                    serial=_wake_round(env,ch,lane,rng,serial,limit,force,log,stats,game,mode==-1,mode==-2)
            finally:
                env.close(abandon=True)
            print(ch,lane,game,serial,stats,flush=True)
    save(dest/f"{ch}-{lane}.json",dict(stats=stats,ch=ch,seed=seed,games=game))


def _guard_controls(job):
    """Reimu 3A vs live standing guard: replay 6 before 236, with and
    without the forward border escape, independently of mask admission."""
    base,dest,lane,ch,mode,seed,limit,force=job
    from soku_ai.trial_l5_native import tick
    import random
    rng=random.Random(seed)
    os.environ.update(SOKU_AI_ROOT=str(base),SOKU_L5_TEST="1")
    warm=WarmLane(base,lane,ch,"duel:0:0")
    stats=Counter()
    with (dest/f"{ch}-{lane}.jsonl").open("x") as log:
        try:
            for index in range(3):
                warm.open()
                env=warm.env
                for i in range(105):
                    f,e=tick(env,(0,0,int(i==10)),ZERO)
                last=guard=-999
                pending=watch=None
                ob=PerceptionV15()
                v=ob.step(f,e,sent=(ZERO,ZERO))
                prev=False
                keys=[]
                for t in range(6500):
                    if f.match_state!=2 or stats["n"]>=limit:
                        break
                    p,o=f.players
                    dx=p.x-o.x
                    sign=1 if dx>0 else -1
                    k2=ZERO
                    if abs(dx)>59 and o.action<=5:
                        k2=(sign,0,8 if abs(dx)>203 else 0)
                    if p.action<=5 and o.action<=5 and abs(dx)<=65 and t-last>=85:
                        k2=(sign,1,1)
                        last=t
                    held=150<=p.action<=166
                    if held and not prev and not watch:
                        guard=t
                        stats["guard"]+=1
                        escape=bool(stats["guard"]%2)
                        pending=None
                        if not escape:
                            pending=(t+rng.randint(25,31),rng.choice((1,4,6,9,11)))
                    prev=held
                    d,b=4,0
                    if 0<=t-guard<34 and escape and not watch:
                        d,b=6,8 if (t-guard)%4<2 else 0
                    if p.action==223 and pending is None and not watch:
                        pending=(t+rng.randint(12,25),rng.choice((1,4,5,6)))
                    if pending:
                        goal,w=pending
                        u=goal-t
                        if u<=w+5:
                            d=6 if u>w+1 else 2 if u==w+1 else 3 if u else 6
                            if not u:
                                b=rng.choice((2,4))
                                watch=dict(a=p.action,seq=p.sequence,t=t,m="236",origin=0,
                                    button="B" if b==2 else "C",tag="guard",pre=_audit_inputs(v),
                                    track=[_scene(f,e)],h=act._dirs(tuple(keys),p.face))
                                pending=None
                    elif watch:
                        d,b=5,0
                    k=act.key(d,b,p.face)
                    keys=keys[-15:]+[k]
                    f,e=tick(env,k,k2)
                    if (f.players[0].kx,f.players[0].ky,f.players[0].buttons)!=k:
                        raise RuntimeError("guard control echo")
                    if watch:
                        watch["track"].append(_scene(f,e))
                        if t-watch["t"]==23:
                            _classify(watch,ch)
                            log.write(json.dumps(watch,separators=(",",":"))+"\n")
                            stats["n"]+=1
                            watch=None
                    v=ob.step(f,e,sent=(k,k2))
                log.flush()
                if stats["n"]>=limit:
                    break
        finally:
            warm.close()
    save(dest/f"{ch}-{lane}.json",dict(stats=stats,seed=seed))


def _border_lane(job):
    """Trial build, actual guarded 3A -> double D -> action 220/222.
    Inputs alone advance the game; no injected hitstun or cancellation."""
    import random
    from soku_ai.trial_l5_native import tick
    base,dest,lane,ch,mode,seed,limit,force=job
    os.environ.update(SOKU_AI_ROOT=str(base),SOKU_L5_TEST="1")
    rng=random.Random(seed)
    game=WarmLane(base,lane,ch,"duel:1:1")
    stats=Counter()
    with (dest/f"{ch}-{lane}.jsonl").open("x",encoding="utf-8") as log:
        try:
            for game_no in range(4):
                game.open()
                env=game.env
                for i in range(105):
                    f,e=tick(env,(0,0,int(i==10)),ZERO)
                stream=PerceptionV15()
                ex=act.Executor()
                v=stream.step(f,e,sent=(ZERO,ZERO))
                trigger=guard=-1000
                plan=None
                watch=None
                for t in range(4900):
                    if f.match_state!=2 or stats["cases"]>=limit:
                        break
                    p,o=f.players
                    v=ex.inputs(v)
                    q=ex.plan(v)
                    a=v["me.action"]
                    dx=p.x-o.x
                    sign=1 if dx>0 else -1
                    k2=ZERO
                    if abs(dx)>60 and o.action<=5:
                        k2=(sign,0,8 if abs(dx)>205 else 0)
                    if p.action<=5 and o.action<=5 and abs(dx)<63 and t-trigger>85:
                        k2=(sign if lane%2 else 0,1,1)
                        trigger=t
                    back=4 if lane%2 else 1
                    ans=(act.NONE,back,0,1)
                    if 150<=a<=166 and t-guard>46:
                        guard=t
                        side=rng.choice((1,2,3))
                        stats["guards"]+=1
                    if 150<=a<=166 and 0<=t-guard<=29:
                        ans=(act.NONE,side if t-guard>=3 else back,8 if (t-guard)%4<2 else 0,1)
                        stats[f"guard.{a}.{v['me.hitstop']}"]+=1
                    if 220<=a<=223 and plan is None and not watch:
                        stats["escapes"]+=1
                        wait=rng.choice((1,5,8,10,12))
                        age=rng.choice((22,26,28,31,34,36,38,40))
                        plan=(t+age,wait)
                    if plan:
                        goal,wait=plan
                        ans=(act.NONE,5,0,1)
                        if t==goal-wait-1 and "623" in q.root.choices:
                            ans=("623",)
                        elif not q.root:
                            ans=()
                        elif q.root.name=="finish":
                            if t==goal:
                                button=rng.choice(tuple(act.BC))
                                if button in q.root.choices:
                                    ans=(button,)
                                    watch=_finish_sample(game_no,f,v,ex,button,False,t)
                                    watch.update(track=[_scene(f,e)],origin=0)
                                else:
                                    ans=(act.WAIT,)
                            else:
                                ans=(act.WAIT,)
                        if t>=goal:
                            plan=None
                    elif not q.root:
                        ans=()
                    elif q.root.name=="finish":
                        ans=(act.WAIT,)
                    elif watch:
                        ans=(act.NONE,5,0,1)
                    k=ex.step(v,ans).key
                    f,e=tick(env,k,k2)
                    if (f.players[0].kx,f.players[0].ky,f.players[0].buttons)!=k:
                        raise RuntimeError("escape command echo")
                    if watch:
                        watch["track"].append(_scene(f,e))
                        if t-watch["t"]==23:
                            _classify(watch,ch)
                            log.write(json.dumps(watch,separators=(",",":"))+"\n")
                            stats["cases"]+=1
                            watch=None
                    v=stream.step(f,e,sent=(k,k2))
                log.flush()
                if stats["cases"]>=limit or not stats["guards"] or not stats["escapes"]:
                    break
        finally:
            game.close()
    print(lane,stats,flush=True)
    save(dest/f"{ch}-{lane}.json",dict(stats=stats,seed=seed))



def duel(args):
    from soku_ai.trial_l5_native import DLL,IMMUTABLE
    if args.workers%2 or not 2<=args.workers<=12 or args.frames<=0:
        raise ValueError("even number of 2-12 lanes and positive frame quota required")
    dest=args.out
    dest.mkdir(parents=True,exist_ok=False)
    alt=1 if args.mode in ("border","guard_controls") else args.loadout
    dll=DLL if alt else args.native/"modules/soku_bridge/soku_bridge.dll"
    save(dest/"manifest.json",dict(mode=args.mode,seed=args.seed,frames=args.frames,lanes=args.workers,force=args.force,
        loadout=alt,bridge=hashlib.sha256(dll.read_bytes()).hexdigest(),
        source=hashlib.sha256(Path(act.__file__).read_bytes()).hexdigest()))
    with sensor.private_worker(args.native,dest):
        base=Path(os.environ["SOKU_AI_ROOT"])
        src=base/"runtime_headless"
        def copy(src_file,dst_file):
            if Path(src_file).relative_to(src).as_posix() in IMMUTABLE:
                os.link(src_file,dst_file)
            else:
                shutil.copyfile(src_file,dst_file)
        jobs=[]
        for lane in range(1,args.workers+1):
            folder=base/f"runtime_headless_worker{lane}"
            shutil.copytree(src,folder,copy_function=copy)
            if not alt:
                shutil.copyfile(dll,folder/"modules/soku_bridge/soku_bridge.dll")
            ch=18 if args.mode in ("border","repeat") else 5 if args.mode=="guard_controls" else (5,18)[lane%2]
            jobs.append((base,dest,lane,ch,{"repeat":-1,"late":-2}.get(args.mode,alt),
                         args.seed+lane*317,args.frames,args.force))
        with ProcessPoolExecutor(len(jobs)) as pool:
            work={"wake":_wake_lane,"repeat":_wake_lane,"late":_wake_lane,
                  "border":_border_lane,"duel":_duel_lane,"guard_controls":_guard_controls}
            list(pool.map(work[args.mode],jobs))


def _isolation_job(job):
    """Rebuild post-tau raw frames from the same causal prefix. Change
    enemy positions and action IDs, not the observable contact edges."""
    from dataclasses import replace
    import marshal
    from soku_ai.protocol import Ext
    sh,events=job
    ext=(EXT/(sh["stem"]+".npz")).exists()
    raw=sensor.Replay(CACHE,EXT,sh) if ext else None
    rows=[]
    for side,p,motion in events:
        start=max(0,p-66)
        inputs=[]
        for t in range(start,p):
            if raw:
                f,e=raw.packet(t)
            else:
                f=CACHE.reconstruct_frame(sh["frame_start"]+t)
                e=Ext(f.seq)
            inputs.append((f,e))

        def run(tau=None):
            ob=PerceptionV15(side)
            ex=act.Executor()
            prev=ZERO
            changed=0
            for i,(f,e) in enumerate(inputs):
                if tau is not None and i>tau:
                    pair=list(f.players)
                    foe=pair[1-side]
                    a=foe.action
                    # Same public contact class, no added hit/block
                    # edge or change to an already unsealed outcome.
                    b=(51 if a==50 else 50 if 50<=a<=96 else
                       151 if a==150 else 150 if 150<=a<=166 else
                       143 if a==100 else 100 if a in (143,145) else
                       98 if a==97 else 97 if 97<=a<=149 else
                       500 if a!=500 else 302)
                    pair[1-side]=replace(foe,x=40. if foe.x>=640 else 1240.,
                                         vx=-foe.vx+31.,action=b)
                    f=replace(f,players=tuple(pair))
                    changed+=1
                v=ex.inputs(act._observe(ob,(f,e),side,prev))
                plan=ex.plan(v)
                if i==len(inputs)-1:
                    stamp=marshal.dumps((plan.signature(),act.command_face(v,plan.now)),2)
                    return v,stamp,changed
                answer=() if not plan.root else ((motion,) if i==len(inputs)-3
                                                else (act.NONE,5,0,1))
                prev=ex.step(v,answer).key

        clean,mask,_=run()
        altered,mask2,delta=run(clean["tau"])
        rows.append(dict(match=sh["stem"],side=side,p=p,char=clean["me.character"],
                         a=clean["me.action"],m=motion,age=clean["t"]-clean["tau"],
                         changed=delta,view=clean.bits()==altered.bits(),mask=mask==mask2))
    return rows


def audit_isolation(args):
    cache=sensor.RawWireCache(args.cache)
    ref=ROOT.parent/"v15-review/phase0/action-b/replay.json"
    by=defaultdict(list)
    from random import Random
    rng=Random(args.seed)
    for group in json.loads(ref.read_text())["matches"].values():
        for r in group:
            sh=cache.shard_for(r["match"])
            for _,p,e,_,m,*rest in r["skills"]:
                t=sh["frame_start"]+p-1
                if 197<=cache.p_u16[t,r["side"],0]<=199 or rng.random()<.035:
                    by[r["match"]].append((r["side"],p,m))
    jobs=[(cache.shard_for(k),v) for k,v in sorted(by.items())]
    with ProcessPoolExecutor(args.workers,initializer=begin,initargs=(args.cache,args.ext)) as pool:
        rows=[r for batch in pool.map(_isolation_job,jobs) for r in batch]
    return dict(seed=args.seed,source=hashlib.sha256(Path(act.__file__).read_bytes()).hexdigest(),
                rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("cast","native","buttons","guard","replay","masks","history","suffix","isolation","witness","guard_controls",
                                       "calibrate","windows","grid","random","timing","axes","regress","air-table","census","landing","duel","wake","situations","edges","border","repeat","late"))
    parser.add_argument("--frames",type=int,default=12000)
    parser.add_argument("--loadout",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--force",action="store_true")
    parser.add_argument("--seed",type=int,default=1502)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--native",type=Path,default=ROOT.parent/"ft-youmu-cornerfix-1218/root/runtime_headless_worker28")
    parser.add_argument("--cache",type=Path,default=ROOT.parent/"soku-ai/data/cache/shards_v3_raw")
    parser.add_argument("--ext",type=Path,default=ROOT.parent/"soku-ai/data/ext_corpus_v2")
    args = parser.parse_args()
    sensor.low_priority()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.mode in ("duel","wake","border","repeat","late","guard_controls"):
        duel(args)
    elif args.mode in ("calibrate","windows","grid","random","timing","axes","air-table","landing","situations","edges","witness"):
        warm_native(args)
    elif args.mode in ("native","cast","buttons","guard","regress"):
        native(args)
    elif args.mode == "replay":
        save(args.out, audit_replays(args))
    elif args.mode == "masks":
        save(args.out,audit_masks(args))
    elif args.mode == "history":
        save(args.out,history_check(args))
    elif args.mode == "suffix":
        save(args.out,suffix_check(args))
    elif args.mode=="census":
        save(args.out,census(args))
    elif args.mode=="isolation":
        save(args.out,audit_isolation(args))


if __name__ == "__main__":
    main()

