from dataclasses import replace
import socket
import pytest
from soku_ai import protocol as w
from soku_ai.env import DIR,MOTIONS,Macro,HeadlessBattleEnv
from soku_ai.train_bc import label_intents

@pytest.mark.parametrize("face",[-1,1])
@pytest.mark.parametrize("intent",range(1,8))
def test_macro_onset_and_release(face,intent):
    xy=MOTIONS.get(intent,(0,))
    frames=[w.Frame(0,0,(w.Fighter(face=face,character=1),w.Fighter()))]
    native=500 if intent<5 else {5:602,6:200,7:201}[intent]
    macro=Macro()
    for t,direction in enumerate(xy,1):
        x,y=DIR[direction];last=t==len(xy)
        buttons=(4 if intent<5 else 32 if intent==5 else 0) if last else 0
        cmd=macro.tick((0,4,intent if t==1 else 0),face)
        assert cmd==(x*face,y,buttons)
        a=replace(frames[0].players[0],kx=cmd[0],ky=y,buttons=buttons,action=native if last else 0)
        frames.append(replace(frames[0],seq=t,players=(a,w.Fighter())))
    # Next frame may immediately change BOTH direction and D.
    assert macro.tick((8,8,0),-face)==(1,-1,8)
    labels=label_intents(frames,0)
    assert labels[0][0]==intent and all(k==0 for k,_ in labels[1:])
    if intent!=5:
        last=frames[-1]
        assert not any(i for i,_ in label_intents(frames[:-1]+[replace(last,seq=98)],0))
        assert not any(i for i,_ in label_intents(frames[:-1]+[replace(last,current_round=1)],0))
        unconfirmed=replace(last,players=(replace(last.players[0],action=0),last.players[1]))
        assert not any(i for i,_ in label_intents(frames[:-1]+[unconfirmed],0))

@pytest.mark.parametrize("mode",["vscom","selfplay"])
def test_native_client_round_contract(mode):
    # Transport unit test only, not a native benchmark. KO must not truncate BO3.
    env=HeadlessBattleEnv(mode)
    f=w.Frame(1,0,(w.Fighter(),w.Fighter(face=-1)))
    a,b=socket.socketpair()
    with a,b:
        env.sock=a;env.steps=0;env.done=False;env.current=f;env._round()
        for d in env.buffers:d.push(f)
        b.sendall(w.encode(replace(f,seq=2,p1_wins=1,players=(f.players[0],replace(f.players[1],hp=0)))))
        act=(5,3,0)
        _,_,done,trunc,_=env.step(act if mode=="vscom" else (act,(4,4,0)))
        assert not (done or trunc)
        k,seq,data=w.receive(b);assert seq==1
        if mode=="vscom":assert (k,w.INPUT.unpack(data))==(3,(1,0,3))
        else:assert (k,w.DUAL_INPUT.unpack(data))==(5,(1,0,3,-1,0,4))
        b.sendall(w.encode(replace(f,seq=3,p1_wins=2)))
        assert env.step(act if mode=="vscom" else (act,act))[2]
        assert env.sock is None

def test_fighter_spirit_features_both_sides_and_key_invariance():
    import torch
    from soku_ai.env import flip_observation
    from soku_ai.model import features
    a=w.Fighter(x=200,y=0,spirit=399,max_spirit=600,spirit_regen_delay=60,
                time_with_broken_orb=150,ground_dash_count=1)
    b=w.Fighter(x=1000,y=10,face=-1,spirit=199,max_spirit=800)
    f=w.Frame(1,0,(a,b))
    expected=([1,.2,1,.4,.5,.5,.5],[0,0,0,.2,0,0,0])
    for side in (0,1):
        s=features(f,side,"cpu")
        assert s[0][0,31:38].tolist()==pytest.approx(expected[side])
        assert s[0][0,55:62].tolist()==pytest.approx(expected[1-side])
        for modified in (flip_observation(f),replace(f,players=(replace(a,kx=-1,ky=1,buttons=63),
                                                                  replace(b,kx=1,ky=-1,buttons=1)))):
            assert all(torch.equal(x,y) for x,y in zip(s,features(modified,side,"cpu")))

def test_prior_class_weights_are_not_macro_sampling_rates():
    import torch
    from soku_ai.model import human_policy_logits
    w=torch.tensor([1.,64.,8.,32.,4.,2.,16.,128.])
    human=torch.tensor([.93,.01,.01,.01,.01,.01,.01,.01])
    raw=(human*w).log()[None,:]
    d,b=torch.zeros(1,9),torch.zeros(1,6)
    dd,bb,i=human_policy_logits((d,b,raw),w)
    assert dd is d and bb is b and torch.allclose(i.softmax(1)[0],human)

def test_reimu_rolling_dp_not_trailing_quarter_circle():
    # 6->3->2->3->6 may also match 236; the observed native skill slot disambiguates.
    frames=[w.Frame(0,0,(w.Fighter(),w.Fighter()))]
    for i,d in enumerate((5,3,2,3,5),1):
        x,y=DIR[d];a=w.Fighter(kx=x,ky=y,buttons=2 if i==5 else 0,action=560 if i==5 else 0)
        frames.append(w.Frame(i,0,(a,w.Fighter())))
    assert label_intents(frames,0)==[(2,2)]+[(0,0)]*5

def test_v2_shard_fails_explicitly(tmp_path):
    import numpy as np
    from soku_ai.replay_ingest import load
    p=tmp_path/"old.npz"
    m=w.HEADER.pack(w.MAGIC,2,2,135,1)+bytes(135)
    np.savez(p,offsets=[0,len(m)],wire=np.frombuffer(m,"u1"))
    with pytest.raises(ValueError,match="wire v2.*re-extract"):load(p)
