"""Adversarial timing checks on our own disposable lockstep child, NOT a simulated server."""
import argparse,select,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from soku_ai.env import HeadlessBattleEnv
from soku_ai import protocol as w

def check(worker):
    for fault,code in (("stale",76),("timeout",74)):
        with HeadlessBattleEnv(worker=worker,p1_char=2,p2_char=3,difficulty=2) as env:
            _,info=env.reset();f=info["critic"];sock=env.sock
            assert not select.select([sock],[],[],.20)[0],"advanced without action"
            packet=w.packet(3,f.seq,w.INPUT.pack(1,0,2))
            sock.sendall(packet[:-1])
            assert not select.select([sock],[],[],.15)[0],"advanced on partial action"
            sock.sendall(packet[-1:]);g=w.frame(sock);assert g.seq==f.seq+1
            start=time.monotonic()
            if fault=="stale":sock.sendall(packet)
            assert env.proc.wait(timeout=13)==code
            elapsed=time.monotonic()-start
            if fault=="timeout":assert 9.8<=elapsed<=13
            # Intentional protocol failure has already exited; do not request normal shutdown.
            env.current=None
            print(f"{fault}: seq={f.seq}->{g.seq} exit={code} elapsed={elapsed:.3f}s",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=int,default=0);check(**vars(p.parse_args()))
