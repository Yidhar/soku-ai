"""Print measured v3 fields and optionally compare raw frame bytes against a second run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from soku_ai.replay_ingest import load
from soku_ai.rewards import Detector

def report(path,reference=None):
    frames,_,_=load(path)
    det=[Detector(i) for i in range(2)]
    combos=[[],[]];grazes=[0,0]
    for prev,cur in zip(frames,frames[1:]):
        for i,d in enumerate(det):
            e=d.update(prev,cur)
            if e.combo_end:combos[i].append(e.combo_end)
            grazes[i]+=int(e.graze)
    with np.load(path,allow_pickle=False) as z:
        digest=hashlib.sha256(z["wire"]).hexdigest()
    results=dict(frames=len(frames),score=[frames[-1].p1_wins,frames[-1].p2_wins],
        wire_sha256=digest,max_objects=max(len(f.objects) for f in frames),
        weather=sorted({f.weather for f in frames}),displayed_weather=sorted({f.displayed_weather for f in frames}),
        weather_counter_range=[op(f.weather_counter for f in frames) for op in (min,max)],
        max_hits=[max(f.players[i].hits for f in frames) for i in range(2)],
        max_damage=[max(f.players[i].damage for f in frames) for i in range(2)],
        max_completed_combo_damage=[max(x,default=0) for x in combos],completed_combos=list(map(len,combos)),
        graze_event_edges=grazes,graze_flag_frames=[sum(f.players[i].graze_frame for f in frames) for i in range(2)],
        max_graze_timer=[max(f.players[i].graze_timer for f in frames) for i in range(2)])
    for field in ("max_spirit","spirit_regen_delay","time_with_broken_orb","ground_dash_count"):
        results[field+"_range"]=[op(getattr(p,field) for f in frames for p in f.players) for op in (min,max)]
    print(json.dumps(results,indent=2))
    if reference:
        with np.load(reference,allow_pickle=False) as z:
            if hashlib.sha256(z["wire"]).hexdigest()!=digest:
                ref,_,_=load(reference)
                first=next((a.seq for a,b in zip(frames,ref) if a!=b),min(len(frames),len(ref))+1)
                raise ValueError(f"wire differs (first unequal decoded frame {first}); reference frames={len(ref)}")
        print("Identical wire stream, including per-frame telemetry and inputs.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("path",type=Path)
    p.add_argument("--reference",type=Path);report(**vars(p.parse_args()))
