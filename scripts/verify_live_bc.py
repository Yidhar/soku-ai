"""Launch a bounded private VS COM game and run the real BC client against it."""
import argparse
import os
import socket
import subprocess
import sys
import time
import ctypes as c
from ctypes import wintypes as w
from worker_guard import owned_game
from prepare_headless import BASE,ROOT,checked
from extract_replays import current_desktop

def attest_mods(game):
    """Read only two documented 1.10a patch sites in our own worker, not process enumeration."""
    read=c.WinDLL("kernel32",use_last_error=True).ReadProcessMemory
    read.argtypes=[w.HANDLE,w.LPCVOID,w.LPVOID,c.c_size_t,c.POINTER(c.c_size_t)]
    sites=[("FixMeiling236.Initialize",0x724316,bytes.fromhex("66 B9 0F 00")),
           ("MemoryPatch.AllowMultiInstance",0x7FB5C8,bytes.fromhex("B8"))]
    start=time.monotonic()
    for name,addr,expected in sites:
        buf=c.create_string_buffer(len(expected));n=c.c_size_t()
        while not (read(int(game._handle),addr,buf,len(expected),c.byref(n)) and
                   n.value==len(expected) and buf.raw==expected):
            if game.poll() is not None or time.monotonic()-start>15:
                raise RuntimeError(f"{name}: expected {expected.hex()}, saw {buf.raw.hex()}")
            time.sleep(.05)
        print(f"active {name}: {buf.raw.hex()}",flush=True)

def verify(frames,port,timeout):
    if not (ROOT/"data/reimu_bc_v3.pt").is_file():raise FileNotFoundError("data/reimu_bc_v3.pt")
    print("launcher desktop="+current_desktop(),flush=True)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1);probe.bind(("127.0.0.1",port))
    env={**os.environ,"SOKU_BRIDGE_PORT":str(port),"SOKU_BRIDGE_MODE":"agent_control",
         "SOKU_BRIDGE_SIDE":"0","SOKU_BRIDGE_HEADLESS":"1","SOKU_BRIDGE_FAST_REPLAY":"0",
         "SOKU_BRIDGE_VSCOM_SMOKE":"1"}
    env.pop("SOKU_BATCH_REP",None)
    for key in ("MATCH_MODE","RL_LOCKSTEP","P1_CHAR","P2_CHAR","COM_DIFFICULTY"):
        env.pop("SOKU_BRIDGE_"+key,None)
    si=subprocess.STARTUPINFO();si.dwFlags|=subprocess.STARTF_USESHOWWINDOW;si.wShowWindow=subprocess.SW_HIDE
    with owned_game([checked(BASE,BASE/"th123.exe")],cwd=BASE,env=env,startupinfo=si) as game:
        attest_mods(game)
        subprocess.run([sys.executable,"scripts/run_agent.py","--policy","bc","--checkpoint",
                        "data/reimu_bc_v3.pt","--verify-live","--port",str(port),"--frames",str(frames)],
                       cwd=ROOT,check=True,timeout=timeout)
    print(f"reclaimed VS COM pid={game.pid}",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--frames",type=int,default=900)
    p.add_argument("--timeout",type=int,default=80);p.add_argument("--port",type=int,default=17130)
    verify(**vars(p.parse_args()))
