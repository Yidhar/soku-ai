"""Replay one verified manifest entry per isolated child process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import tempfile
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from prepare_headless import tree, checked
from prepare_gui_preview import GUI, check_gui
from worker_guard import owned_game

from set_bridge_mode import ROOT
sys.path.insert(0,str(ROOT/"python"))
from soku_ai.worker import worker_lock
from soku_ai.replay_ingest import capture,metadata,load

def current_desktop():
    import ctypes as c
    from ctypes import wintypes as w
    u=c.WinDLL("user32",use_last_error=True)
    u.GetThreadDesktop.argtypes=[w.DWORD];u.GetThreadDesktop.restype=w.HANDLE
    u.GetUserObjectInformationW.argtypes=[w.HANDLE,c.c_int,w.LPVOID,w.DWORD,c.POINTER(w.DWORD)]
    h=u.GetThreadDesktop(c.windll.kernel32.GetCurrentThreadId())
    name=c.create_unicode_buffer(512);needed=w.DWORD()
    if not u.GetUserObjectInformationW(h,2,name,c.sizeof(name),c.byref(needed)):
        raise c.WinError(c.get_last_error())
    return name.value

def verified_existing(path,row,raw):
    if not path.exists():return False
    m=metadata(path)
    if (hashlib.sha256(raw.read_bytes()).hexdigest()!=row["sha256"] or
        m.get("sha256")!=row["sha256"] or m.get("source_rep")!=row["file"] or
        str(m.get("match_id"))!=str(row["id"])):
        raise ValueError(f"resume refused: provenance mismatch for {path.name}")
    chars=(row["serverCharacter"],row["clientCharacter"])
    score=(row["serverRounds"],row["clientRounds"])
    frames,_,_=load(path)
    if (not frames or (frames[0].p1_wins,frames[0].p2_wins)!=(0,0) or
        (frames[-1].p1_wins,frames[-1].p2_wins)!=score or max(score)!=2 or
        (m["p1_char"],m["p2_char"])!=chars or (m["p1_rounds"],m["p2_rounds"])!=score or
        any(f.seq!=n or f.scene_id!=5 or f.sub_mode!=2 or tuple(p.character for p in f.players)!=chars
            for n,f in enumerate(frames,1))):
        raise ValueError(f"resume refused: invalid replay stream for {path.name}")
    return True

def one(row,out,port,timeout,*,worker=None,fast=False):
    name=Path(row["file"]).name
    root=GUI if worker is None else tree(worker)
    check=check_gui if worker is None else lambda p: checked(root,p)
    if worker is None and not GUI.is_dir():
        raise ValueError("prepare fixed visible replay tree: python scripts/prepare_gui_preview.py")
    rep=check(root/"replay/dataset_v1"/name)
    if hashlib.sha256(rep.read_bytes()).hexdigest()!=row["sha256"]:
        raise ValueError("replay SHA mismatch")
    # After a killed/timed-out child the port can sit in TIME_WAIT for minutes; an exclusive bind then
    # fails with WSAEADDRINUSE. Wait for it instead of burning through this worker's whole queue.
    deadline=time.monotonic()+300
    while True:
        try:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
                probe.bind(("127.0.0.1",port))
            break
        except OSError as ex:
            if getattr(ex,"winerror",None)!=10048 or time.monotonic()>deadline:raise
            time.sleep(5)
    meta=dict(match_id=str(row["id"]),source_rep=row["file"],winner=row["winner"],sha256=row["sha256"])
    for n,key in enumerate(("server","client"),1):
        for suffix,field in (("char","Character"),("elo","UserElo"),("rounds","Rounds")):
            meta[f"p{n}_{suffix}"]=row[key+field]
    env={**os.environ,"SOKU_BATCH_REP":name,"SOKU_BRIDGE_MODE":"telemetry_only",
         "SOKU_BRIDGE_PORT":str(port),"SOKU_BRIDGE_SIDE":"0",
         "SOKU_BRIDGE_HEADLESS":str(int(worker is not None)), "SOKU_BRIDGE_FAST_REPLAY":str(int(fast))}
    startup=subprocess.STARTUPINFO()
    if worker is not None:
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
    crashes=root/"crashes"
    old=set(crashes.glob("*.dmp"))
    for name in ("VSCOM_SMOKE","MATCH_MODE","RL_LOCKSTEP","COM_DIFFICULTY","P1_CHAR","P2_CHAR"):
        env.pop("SOKU_BRIDGE_"+name,None)
    with (worker_lock(root) if worker is not None else nullcontext()), owned_game([check(root/"th123.exe")],cwd=root,env=env,startupinfo=startup) as proc:
        return read_child(proc,root,out,port,timeout,meta,worker,crashes,old)

def read_child(proc,root,out,port,timeout,meta,worker,crashes,old):
    print(f"  pid={proc.pid} port={port} runtime={root.name}",flush=True)
    stop=Event();fault=[]
    def watch():
        while not stop.wait(.25):
            new=set(crashes.glob("*.dmp"))-old
            if new:
                fault.append("game crash dump: "+str(max(new,key=lambda p:p.stat().st_mtime_ns)))
                # Let the loader finish MiniDumpWriteDump before reclaiming its modal process.
                if stop.wait(2):break
                if proc.poll() is None:proc.terminate()
                break
    watcher=Thread(target=watch,daemon=True)
    try:
        if worker is not None:watcher.start()
        start=time.monotonic()
        while True:
            if proc.poll() is not None:raise RuntimeError(f"game exited: {proc.returncode}")
            try:
                sock=socket.create_connection(("127.0.0.1",port),0.5)
                break
            except OSError:
                if time.monotonic()-start>min(30,timeout):raise TimeoutError("no bridge listener")
                time.sleep(.1)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            staged=Path(tmp)/out.name
            with sock:
                sock.sendall(b"REP2")
                result=capture(staged,port=port,elo=meta["p1_elo"],metadata=meta,
                               deadline=start+timeout,timeout=min(timeout,45),connection=sock)
            try:rc=proc.wait(timeout=8)
            except subprocess.TimeoutExpired as ex:raise TimeoutError("child did not exit after terminal frame") from ex
            if rc or fault or set(crashes.glob("*.dmp"))-old:raise RuntimeError(f"unclean game exit {rc}")
            os.link(staged,out)
        return result
    except (ValueError,RuntimeError,OSError,EOFError) as ex:
        if fault:raise RuntimeError(fault[0]) from ex
        if proc.poll() is not None:raise RuntimeError(f"game exit {proc.returncode}: {ex}") from ex
        raise
    finally:
        stop.set()
        if watcher.is_alive():watcher.join()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--character");g.add_argument("--all",action="store_true")
    g.add_argument("--match-id",type=int)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--gui",action="store_true");g.add_argument("--headless",action="store_true")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--worker-offset",type=int,default=0,help="first private tree and port offset")
    p.add_argument("--base-port",type=int)
    p.add_argument("--original-speed",action="store_true")
    p.add_argument("--require-hidden-desktop",action="store_true")
    p.add_argument("--reference",action="store_true",help="separate original-speed output for deterministic comparisons")
    p.add_argument("--audit",action="store_true",help="recapture and compare the complete wire stream with an existing training shard")
    p.add_argument("--limit",type=int);p.add_argument("--resume",action="store_true")
    p.add_argument("--timeout",type=float,default=900)
    a=p.parse_args()
    desktop=current_desktop()
    print(f"launcher desktop={desktop}",flush=True)
    if a.require_hidden_desktop and desktop.lower()=="default":p.error("refusing to run on Default")
    port=a.base_port if a.base_port is not None else 17100 if a.headless else 17023
    if a.worker_offset<0 or not 1<=a.workers<=64-a.worker_offset or not 1<=port<=65536-a.workers-a.worker_offset:p.error("invalid worker/port range")
    if a.workers!=1 and not a.headless:p.error("workers require headless")
    if a.audit and (a.resume or a.reference):p.error("audit requires a fresh, independent capture")
    data=ROOT/"data";out=data/("shards_audit" if a.audit else "shards_reference" if a.reference else "shards_v3");out.mkdir(exist_ok=True)
    rows=[json.loads(s) for s in (data/"replays/manifest.jsonl").read_text().splitlines()]
    rows=[r for r in rows if a.all or a.match_id==int(r["id"]) or a.character and a.character.lower() in
          (r["serverCharacterName"],r["clientCharacterName"])]
    if not rows:p.error("no matching replays")
    if a.timeout<=0 or a.limit is not None and a.limit<=0:p.error("positive timeout/limit required")
    rows=rows[:a.limit]
    if a.resume:
        total=len(rows)
        rows=[r for r in rows if not verified_existing(out/f"{int(r['id'])}.npz",r,
              data/"replays/raw"/Path(r["file"]).name)]
        print(f"resume: independently validated {total-len(rows)} existing matches")
    stop=Event()
    def work(idx):
        successes=frames=failures=0
        for r in rows[idx::a.workers]:
            if stop.is_set():break
            print(f"[worker {idx}] {r['file']}",flush=True)
            try:
                path=out/f"{int(r['id'])}.npz"
                if path.exists() and not a.audit:raise FileExistsError(path)
                start=time.monotonic()
                slot=idx+a.worker_offset
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    staged=Path(tmp)/path.name
                    n=one(r,staged,port+slot,a.timeout,worker=slot if a.headless else None,
                          fast=a.headless and not(a.original_speed or a.reference))
                    if a.audit:
                        import numpy as np
                        with np.load(staged,allow_pickle=False) as actual,np.load(data/"shards_v3"/path.name,allow_pickle=False) as expected:
                            if not np.array_equal(actual["wire"],expected["wire"]):
                                raise ValueError("repeat capture differs from training wire")
                    if not a.audit or not path.exists():os.link(staged,path)
                elapsed=time.monotonic()-start
                frames+=n;successes+=1
                print(f"  {path.name}: {n} frames / {elapsed:.2f}s = {n/elapsed:.1f} fps",flush=True)
            except (ValueError,RuntimeError,OSError,EOFError) as ex:
                print(f"  FAILED {r['file']}: {ex!r}",flush=True);failures+=1
        return successes,frames,failures
    start=time.monotonic()
    with ThreadPoolExecutor(a.workers) as pool:
        try:results=list(pool.map(work,range(a.workers)))
        finally:stop.set()
    successes,frames,failures=map(sum,zip(*results))
    elapsed=time.monotonic()-start
    print(f"{successes}/{len(rows)} new matches; {frames} frames / {elapsed:.2f}s = {frames/elapsed:.1f} fps")
    return int(bool(failures))

if __name__=="__main__":raise SystemExit(main())
