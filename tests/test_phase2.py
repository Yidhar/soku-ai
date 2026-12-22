import importlib.util
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from soku_ai import protocol as w
from soku_ai.mock_server import Server, Handler
from soku_ai.replay_ingest import capture, metadata
from soku_ai.train_bc import split, train
from soku_ai.rewards import Detector
from dataclasses import replace

ROOT=Path(__file__).resolve().parents[1]

def test_completed_combo_and_consumed_projectile():
    p=w.Fighter(hits=5,damage=1252);q=w.Fighter(action=56)
    o=w.Object(10,20,0,0,1,1,1,1,1,0)
    a=w.Frame(0,21,(p,q),(o,))
    b=replace(a,seq=1,players=(p,replace(q,action=0)),objects=(replace(o,graze_count=1),))
    c=replace(b,seq=2,players=(replace(p,hits=0,damage=0),q))
    det=Detector();e=det.update(a,b)
    assert e.combo_end==1252 and e.graze
    e=det.update(b,c)
    assert not e.combo_end and not e.graze
    # A graze-capable animation is not itself an interaction.
    assert not Detector().update(a,replace(a,players=(replace(p,graze_frame=1,graze_timer=3),q))).graze

def test_mode_guard(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location("bridge_mode",ROOT/"scripts/set_bridge_mode.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rt=tmp_path/"runtime";target=rt/"modules/soku_bridge/soku_bridge.ini"
    target.parent.mkdir(parents=True)
    target.write_text("[bridge]\nport=17023\n")
    (rt/".soku-isolated").write_text("soku-ai runtime v1\n")
    monkeypatch.setattr(mod,"RUNTIME",rt);monkeypatch.setattr(mod,"INI",target)
    with pytest.raises(ValueError):mod.configure("agent_control",path=tmp_path/"original.ini")
    mod.configure("agent_control",side=1,path=target)
    assert "side=1" in target.read_text() and "port=17023" in target.read_text()
    with pytest.raises(ValueError):mod.configure("agent_control",path=target,fast_replay=1)

LEGACY_LIVE = pytest.mark.skip(reason="run_agent.py is V14-only since V14.1 (Mushin 1); pre-V14 checkpoints are no longer served live")


@LEGACY_LIVE
def test_group_split_two_perspectives_and_agents(tmp_path):
    with Server(("127.0.0.1",0),Handler) as server:
        t=threading.Thread(target=server.serve_forever);t.start()
        try:
            port=server.server_address[1]
            for i,(mid,chars) in enumerate([("A",(0,0)),("B",(1,0)),("B",(0,1))]):
                path=tmp_path/f"{i}.npz";capture(path,10,port,1700)
                with np.load(path) as z:values=dict(z)
                values.update(match_id=mid,p1_char=chars[0],p2_char=chars[1])
                np.savez(path,**values)
            tr,val=split(tmp_path,0,7)
            assert {m["match_id"] for _,m,_ in tr}.isdisjoint(m["match_id"] for _,m,_ in val)
            assert [s for _,_,s in sorted(tr+val)]==[[0,1],[1],[0]]
            ck=tmp_path/"ck.pt";train(tmp_path,out=ck,chunk=3,character=0)
            saved=torch.load(ck,weights_only=True)
            assert saved["train_metrics"]["samples"]==sum(18*len(s) for _,_,s in tr)
            assert saved["val_metrics"]["samples"]==sum(18*len(s) for _,_,s in val)
            for policy in ("rule","bc"):
                r=subprocess.run([sys.executable,str(ROOT/"scripts/run_agent.py"),"--port",str(port),
                    "--policy",policy,"--frames","120","--checkpoint",str(ck)],capture_output=True,text=True,timeout=45,check=True)
                assert f"{policy} frame=119" in r.stdout
        finally:server.shutdown();t.join()

@pytest.mark.parametrize("complete",[False,True])
def test_replay_score_boundary(tmp_path,complete):
    import socket
    a,b=socket.socketpair();path=tmp_path/"match.npz"
    m=dict(match_id="123",source_rep="123.rep",winner="server",p1_char=0,p2_char=0,
           p1_elo=1700,p2_elo=2000,p1_rounds=2,p2_rounds=0)
    with b:
        b.sendall(w.packet(1,0,w.HELLO.pack(0,0,128)))
        for i in range(3):
            b.sendall(w.encode(w.Frame(i+1,21,(w.Fighter(),w.Fighter(hp=0)),scene_id=5,sub_mode=2,
                                       current_round=i,p1_wins=i if complete else 0)))
        if complete:
            assert capture(path,n=3,metadata=m,connection=a)==3
            assert metadata(path)["p2_elo"]==2000
            with np.load(path) as z:assert z['round_offsets'].tolist()==[0,1,2,3]
        else:
            with pytest.raises(TimeoutError):capture(path,n=3,metadata=m,connection=a)
            assert not path.exists()
