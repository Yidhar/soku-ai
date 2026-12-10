"""Play native BO3s with a cheap deterministic controller, not a mock or BC benchmark."""
from collections import defaultdict
import argparse,ctypes as c,json,sys,time
from pathlib import Path
from ctypes import wintypes as w
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from soku_ai.env import HeadlessBattleEnv

def level(proc):
    read=c.WinDLL("kernel32",use_last_error=True).ReadProcessMemory
    read.argtypes=[w.HANDLE,w.LPCVOID,w.LPVOID,c.c_size_t,c.POINTER(c.c_size_t)]
    v=c.c_int();n=c.c_size_t()
    if not read(int(proc._handle),0x8971D4,c.byref(v),4,c.byref(n)) or n.value!=4:
        raise c.WinError(c.get_last_error())
    return v.value

def play(mode,difficulty,p2_char,worker,p1_char=0,checkpoint=None):
    from run_agent import policy_bc
    predict=policy_bc(checkpoint,2200,0,.6,1.0,use_macro=True) if checkpoint else None
    h=None;macro_starts=[0]*8
    with HeadlessBattleEnv(mode,worker=worker,p1_char=p1_char,difficulty=difficulty,p2_char=p2_char) as env:
        t=time.perf_counter();view,info=env.reset();f=info["critic"];start=time.perf_counter()
        d=level(env.proc);pid=env.proc.pid
        if d!=difficulty:raise ValueError("battle difficulty readback")
        states=defaultdict(lambda:[0,0,0]);distinct=[0,0];exact=[0,0];attack_onsets=0
        ranges={k:[65535,0] for k in ("max_spirit","spirit_regen_delay","time_with_broken_orb")}
        for i in range(env.horizon):
            state=f.match_state;p,q=f.players
            # P1 closes and repeatedly presses melee. P2 alternates crouch/shot.
            dx=(q.x>p.x)-(q.x<p.x)
            p1=(5 if dx>0 else 4 if dx<0 else 0,1 if i%5<2 else (2 if i%47==0 else 0),0)
            p2=(2 if i%18<10 else 0,4 if i%31<4 else 0,0)
            if predict:
                p1,h=predict(view if mode=="vscom" else view[0],0,h)
                if not env.macros[0].q:macro_starts[p1[2]]+=1
            prior_round=f.current_round
            view,_,done,trunc,info=env.step((p1,p2) if mode=="selfplay" else p1)
            f=info["critic"]
            if f.current_round!=prior_round:h=None
            attack_onsets+=int(f.players[1].action>=300 and f.players[1].action!=q.action)
            if mode=="selfplay" and info["sent"][0]!=info["sent"][1]:
                pair=[(p.kx,p.ky,p.buttons) for p in f.players]
                cmd=info["sent"];row=states[(state,f.match_state)]
                row[0]+=1;row[1]+=int(pair==cmd);row[2]+=int(pair==cmd[::-1])
            for j,k in enumerate(info["sent"]):
                if mode=="selfplay" and k==info["sent"][1-j]:continue
                if not any(k):continue
                distinct[j]+=1
                a=f.players[j];exact[j]+=int(tuple(k)==(a.kx,a.ky,a.buttons))
            for k,r in ranges.items():
                vals=[getattr(a,k) for a in f.players];r[:]=min(r[0],*vals),max(r[1],*vals)
            if done:break
            if trunc:raise RuntimeError("no BO3 terminal before cap")
        elapsed=time.perf_counter()-start
        if mode=="selfplay":
            total,correct,swapped=states[2,2]
            if total<100 or correct!=total or swapped:
                raise RuntimeError(f"active distinct dual readback: {correct}/{total}, swapped={swapped}")
        if not all(exact[j]>=100 for j in env.sides):raise ValueError(f"insufficient readback: {exact}")
        root=Path(__file__).resolve().parents[1]/("runtime_headless" if not worker else f"runtime_headless_worker{worker}")
        audit=(root/"rl_last_match.log").read_text().splitlines()
        print(json.dumps(dict(mode=mode,pid=pid,native_level=d,chars=env.chars,reset_s=start-t,
              frames=i+1,battle_s=elapsed,fps=(i+1)/elapsed,score=[f.p1_wins,f.p2_wins],
              distinct_nonzero=distinct,next_exact=exact,p2_attack_onsets=attack_onsets,
              checkpoint=checkpoint,macro_starts=macro_starts if predict else None,native_audit=audit,distinct_by_state={str(k):v for k,v in states.items()},ranges=ranges)),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("vscom","selfplay"),default="vscom")
    p.add_argument("--difficulty",type=int,default=3);p.add_argument("--matches",type=int,default=1)
    p.add_argument("--checkpoint",help="use actual BC P1 with sampled macro head rather than timing controller")
    p.add_argument("--p1-char",type=int,default=0)
    p.add_argument("--p2-char",type=int,default=0);p.add_argument("--worker",type=int,default=0)
    a=p.parse_args()
    for _ in range(a.matches):play(a.mode,a.difficulty,a.p2_char,a.worker,a.p1_char,a.checkpoint)
