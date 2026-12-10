import math,threading
import torch
import pytest
from dataclasses import replace
from soku_ai.protocol import *
from soku_ai.env import Delay,Macro,SokuEnv,flip_observation,flip_action
from soku_ai.model import SokuActorCritic,features
from soku_ai.mock_server import Server,Handler
from soku_ai.replay_ingest import capture,load
from soku_ai.train_bc import train
from soku_ai.rewards import Event,Reward
from soku_ai.telemetry import Metrics

def state(t,n=2):
    p=Fighter(x=300+t,vx=3,kx=1,buttons=3,cards=(1,2,3,4,5))
    return Frame(t,2,(p,replace(p,x=900+t,action=400+t,face=-1)),
        tuple(Object(t+i,0,1,2,3,4,i%2,1,1,0) for i in range(n)))

def test_fair_view():
    d=Delay()
    for t in range(40):
        f=state(t);a=d.push(f)
        assert a.players[0]==f.players[0] and a.objects[0]==f.objects[0]
        if t<14: assert len(a.objects)==1 and a.players[1].face==0
        else:
            assert (a.players[1].x,a.players[1].action)==(900+t-14,400+t-14)
            assert a.objects[1]==state(t-14).objects[1]
            assert a.players[1].buttons==0 and a.players[1].cards==(65535,)*5
    with pytest.raises(ValueError):d.push(state(41))

def test_mirror_and_motions():
    f=state(20);m=flip_observation(f)
    # SokuLib speed.x is facing-relative (+ = forward), so mirror preserves vx while flipping x, face, kx.
    assert (m.players[0].x,m.players[0].vx,m.players[0].face,m.players[0].kx)==(960,3,-1,-1)
    assert m.objects[0].x==1260 and m.objects[0].vx==1
    assert flip_observation(m)==f
    assert flip_action((1,-1,9))==(-1,-1,9)
    for intent,expected in [(1,[(0,1),(-1,1),(-1,0)]),(2,[(-1,0),(0,1),(-1,1)]),
        (3,[(0,1),(1,1),(1,0)]),(4,[(0,1),(0,0),(0,1)])]:
        macro=Macro()
        assert [macro.tick((0,1,intent),-1) for _ in expected]==[(*d,int(i==len(expected)-1)) for i,d in enumerate(expected)]

def test_no_copycat_leak_and_mirror_equivariance():
    f=state(20,n=4)
    # 1. Mutating previous pressed keys on both fighters must produce ZERO feature change (blocks copycat shortcut).
    f_keys=replace(f,players=(
        replace(f.players[0],kx=-1,ky=1,buttons=63),
        replace(f.players[1],kx=1,ky=-1,buttons=42),
    ))
    s0=features(f,0,"cpu"); sk=features(f_keys,0,"cpu")
    for a,b in zip(s0,sk):
        assert torch.equal(a,b)
    # 2. Horizontal mirror must produce identical ego-centric features (exact left/right equivariance).
    sm=features(flip_observation(f),0,"cpu")
    for a,b in zip(s0,sm):
        assert torch.allclose(a.float(),b.float(),atol=1e-5)

@pytest.mark.parametrize("n",[0,1,64,150])
def test_model(n):
    f=state(0,n);net=SokuActorCritic();s=features(f,0,"cpu")
    def forward(critic):
        return net(s,critic,torch.tensor([1600]),torch.tensor([2]))
    heads,value,h=forward(s)
    z=features(state(10,n),0,"cpu");heads2,v2,_=forward(z)
    assert all(torch.equal(x,y) for x,y in zip(heads,heads2))
    assert [x.shape[-1] for x in heads]==[9,6,8] and value.shape==(1,1)
    (sum(x.square().mean() for x in heads)+value.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

def test_shaping_metrics():
    r=Reward(); scores=[r(Event(move=300,dealt=300)) for _ in range(8)]
    assert scores[-1]<scores[0]
    assert Reward()(Event(dealt=300,hits=4,counter=True))>Reward()(Event(dealt=300))
    assert Reward()(Event(hits=4,counter=True,graze=True))==0
    assert [r(Event(retreat=True)) for _ in range(21)][-1]<0
    assert Reward()(Event(result=1))==1 and Reward()(Event(time_up=True))<0
    m=Metrics()
    for i in range(4):m.add(Event(move=i,distance=200,graze=i==0,counter=i==1,
        combo_end=600 if i==2 else 0,time_up=i==3))
    assert m.report()==dict(entropy=2,top3=.75,distance=200,time_up=1,graze_counter=1,combo_damage=600)

@pytest.fixture
def port():
    with Server(("127.0.0.1",0),Handler) as s:
        th=threading.Thread(target=s.serve_forever);th.start()
        try:yield s.server_address[1]
        finally:s.shutdown();th.join()

def test_tcp_env(port):
    e=SokuEnv(port,horizon=18)
    try:
        a,info=e.reset();assert info["critic"].seq==0
        for t in range(1,19):
            a,r,done,trunc,info=e.step((5,1,0))
            assert info["critic"].players[1].hp==10000-100*t
            assert a.players[0].x==320+4*t and not done and trunc==(t==18)
            assert a.players[1].hp==info["critic"].players[1].hp
            if t>=14:assert a.players[1].x==800+t-14
        assert e.reset()[1]["critic"].players[1].hp==10000
    finally:e.close()

def test_bc_step(port,tmp_path):
    p=tmp_path/"shard.npz";capture(p,20,port,1700)
    frames,elo,_=load(p);assert len(frames)==20 and elo==1700
    ck=tmp_path/"bc.pt";loss=train(p,1,ck)
    assert len(loss)==1 and math.isfinite(loss[0]) and ck.stat().st_size>0
    print("TCP -> NPZ -> mirrored BC: loss =",loss[0])
