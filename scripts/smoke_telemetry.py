import argparse,socket,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from soku_ai import protocol as w
from soku_ai.rewards import Detector
from soku_ai.telemetry import Metrics

def main():
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=17023)
    p.add_argument("--every",type=int,default=60);p.add_argument("--frames",type=int,default=0);a=p.parse_args()
    if a.every<1:p.error("--every must be positive")
    with socket.create_connection(("127.0.0.1",a.port),10) as s:
        s.settimeout(None)
        print("Connected; enter a battle or start replay playback for handshake.",flush=True)
        mode,side=w.handshake(s);print("Handshake:",mode,side,flush=True)
        det=Detector(side);metrics=Metrics();prev=None;i=0
        if mode==2:s.sendall(w.packet(4,0,b'\x01'))
        while not a.frames or i<a.frames:
            f=w.frame(s)
            if prev is not None:metrics.add(det.update(prev,f))
            if i%a.every==0:
                print("frame",f.seq,"weather",(f.weather,f.displayed_weather,f.weather_counter),"round/state/wins",(f.current_round,f.match_state,f.p1_wins,f.p2_wins),"hits/damage/graze_frame/timer",[(p.hits,p.damage,p.graze_frame,p.graze_timer) for p in f.players],"(x,y,hp,action)",
                    [(p.x,p.y,p.hp,p.action) for p in f.players],"objects",len(f.objects),metrics.report(),flush=True)
            prev=f;i+=1
            if mode==2 and (not a.frames or i<a.frames):s.sendall(w.packet(3,f.seq,w.INPUT.pack(1,0,1)))
if __name__=="__main__":main()
