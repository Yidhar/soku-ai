"""3B numerical/contract tests. No mocks here count as native matches."""
from dataclasses import replace
from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest
import torch
from soku_ai import protocol as w
from soku_ai.env import DIR, HeadlessBattleEnv
from soku_ai.model import SokuActorCritic, features, human_policy_logits, FEATURE_VERSION
from soku_ai.policy import act, direction_world, load_policy, log_prob, policy_stats
from soku_ai.ppo import gae, objective, reset_hidden, update
from soku_ai.rewards import Detector, Event, RLReward
from soku_ai.rollout import pfsp_weights, Sampler
from soku_ai.telemetry import Metrics
from soku_ai.train_bc import collate
from soku_ai.train_ppo import atomic_save, training_state, freeze_input, record_validation


def test_outcomes_and_trade():
    r=RLReward()
    assert r(Event(result=1,hp=10000,match_result=1))==pytest.approx(2.15)
    assert r(Event(result=1,hp=5000))==pytest.approx(1.10)
    assert r(Event(result=-1,match_result=-1))==-1.5
    assert r(Event(dealt=1000))==pytest.approx(.055)
    assert r(Event(taken=1000))==pytest.approx(-1.25*.055)
    assert r(Event(graze=True,counter=True,hits=10))==0
    assert r(Event(dealt=1000,counter=True,hits=10))==pytest.approx(.055*1.35)


def test_stale_and_passive():
    r=RLReward()
    score=[r(Event(move=300,dealt=500)) for _ in range(12)]
    assert score[0]>score[3]>score[-1]
    assert r(Event(move=300))<0
    assert r(Event(move=301,dealt=500))==score[0]
    assert all(r(Event(passive=True))==0 for _ in range(29))
    assert r(Event(passive=True))<0 and r(Event())==0


def test_resource_events_and_telemetry():
    p=w.Fighter(spirit=199,x=40)
    f=w.Frame(1,0,(p,w.Fighter(x=900)))
    g=replace(f,seq=2,players=(p,replace(f.players[1],max_spirit=600)))
    d=Detector()
    assert not d.update(f,f,sent=(0,0,4)).empty_fire
    assert not d.update(f,f,sent=(0,0,4)).empty_fire
    e=d.update(f,g,sent=(0,0,4),active=False,intent=1)
    assert e.passive and not e.macro_trigger and RLReward()(e)==pytest.approx(.30-.0008)
    assert RLReward()(Detector(1).update(f,g))==pytest.approx(-.30)
    for buttons in (0,1,8,16):
        assert not Detector().update(f,g,sent=(-1,0,buttons)).empty_fire
    rich=replace(f,players=(replace(p,spirit=200),f.players[1]))
    assert not Detector().update(rich,g,sent=(0,0,32)).empty_fire
    assert not d.update(f,replace(g,players=(replace(p,action=602),g.players[1])),sent=(0,0,32)).empty_fire
    m=Metrics();m.add(e)
    other=Metrics();other.add(Event(result=1,hp=10000,macro_trigger=True,self_orb_breaks=1))
    m.merge(other)
    report=m.report(extended=True)
    assert report["empty_spirit_rate"]==.5 and report["self_orb_breaks"]==1
    assert report["opp_orb_breaks"]==2 and report["perfect_rounds"]==1
    assert report["avg_win_hp"]==10000 and report["macro_trigger_rate"]==1


def test_final_ko_credit_only_once():
    f=w.Frame(1,0,(w.Fighter(),w.Fighter()),p1_wins=1)
    ko=replace(f,seq=2,players=(f.players[0],replace(f.players[1],hp=0)))
    det=Detector()
    event=det.update(f,ko)
    assert (event.result,event.match_result,event.hp)==(1,1,10000)
    later=det.update(ko,replace(ko,seq=3,p1_wins=2))
    assert later.result==later.match_result==0


@pytest.mark.parametrize("face",[-1,0,1])
def test_ego_world(face):
    for d,(x,y) in enumerate(DIR):
        world=direction_world(d,face)
        assert DIR[world]==(x*(1 if face>=0 else -1),y)
        assert direction_world(world,face)==d


def test_env_executed_macro_mask():
    env=HeadlessBattleEnv()
    f=w.Frame(1,0,(w.Fighter(),w.Fighter()))
    a,b=socket.socketpair()
    with a,b:
        env.sock=a;env.steps=0;env.done=False;env.current=f;env._round()
        env.buffers[0].push(f)
        for j,(active,trigger) in enumerate([(True,True),(False,False),(False,False),(True,False)]):
            b.sendall(w.encode(replace(f,seq=j+2)))
            *_,info=env.step((0,2,1 if j<3 else 0))
            w.receive(b)
            e=info["events"][0]
            assert (e.active_decision,e.macro_trigger)==(active,trigger)


def test_sampler_cache_cuts_ko_and_round_switch(tmp_path):
    net=SokuActorCritic(16)
    path=tmp_path/"bc.pt"
    cfg=dict(wire_version=w.VERSION,feature_version=FEATURE_VERSION,delay=14,d=16,
             ego_dir=True,intent_loss_weights=[1]+[12]*7)
    atomic_save(path,dict(config=cfg,model_state_dict=net.state_dict()))
    sampler=Sampler(0,path,7)
    f=w.Frame(1,0,(w.Fighter(),w.Fighter(face=-1)))
    ko=replace(f,seq=2,p1_wins=1,players=(f.players[0],replace(f.players[1],hp=0)))
    restart=replace(f,seq=3,p1_wins=1,current_round=1)
    with _scripted_socket(ko,restart,replace(restart,seq=4)) as sock:
        env=HeadlessBattleEnv(reward_factory=RLReward)
        env.sock=sock;env.proc=SimpleNamespace(pid=1);env.steps=0;env.done=False;env.current=f;env._round()
        sampler.env=env;sampler.view=env.buffers[0].push(f);sampler.info={"critic":f}
        sampler.h=sampler.ah=sampler.oh=sampler.opponent=sampler.opponent_path=None
        sampler.ep_reward=0.
        r=sampler.collect(path,3,{"aggressive":False})
    assert r["done"]==[True,True,False] and not r["hidden"].any()
    assert r["reward"][0]>1.45 and math.isfinite(r["bootstrap"])


@contextmanager
def _scripted_socket(*frames):
    a,b=socket.socketpair()
    with a,b:
        b.sendall(b"".join(w.encode(f) for f in frames))
        yield a


def test_gae_bootstrap_and_boundary():
    rewards=torch.tensor([[1.,2.,500.]])
    v=torch.tensor([[.1,.2,3.]])
    adv,returns=gae(rewards,v,torch.tensor([[False,True,False]]),torch.tensor([7.]),1.,1.)
    assert torch.allclose(returns,torch.tensor([[3.,2.,507.]]))
    assert torch.allclose(adv,returns-v)
    h=torch.randn(2,8)
    r=reset_hidden(h,torch.tensor([True,False]))
    assert not r[0].any() and torch.equal(r[1],h[1])


def test_curriculum_requires_consecutive_validation_suites():
    state=dict(best=None,stage=0,streak=0)
    results=[]
    for win_rate in (.75,.5,.875,.75):
        results.append(record_validation(state,[1,win_rate,0],"vscom",3,.75,2))
    assert results==[True,False,True,False]
    assert (state["stage"],state["streak"])==(1,0)
    assert not record_validation(state,[1,.125,-3000],"league",3,.75,2)
    assert state["stage"]==1


def test_corrected_analytic_kl_and_masked_gradients():
    weights=torch.tensor([1.,8.,16.,3.,1.,4.,12.,25.])
    raw=[torch.randn(3,n,requires_grad=True) for n in (9,6,8)]
    heads=human_policy_logits(raw,weights)
    ref=tuple(x.detach() for x in heads)
    kl,ent=policy_stats(heads,ref)
    assert kl.abs().max()<1e-6 and (ent>0).all()
    assert policy_stats(heads,raw)[0][:,2].min()>0
    actions=torch.tensor([[0,3,2],[2,0,0],[1,5,0]])
    old=log_prob(heads,actions).detach()
    mask=torch.tensor([True,False,True])
    prior=tuple(t+torch.randn_like(t) for t in ref)
    pg,k,e=objective(heads,prior,actions,old,torch.tensor([1.,1e8,-2.]),mask,.2)
    assert pg.item()==pytest.approx(.5)
    (pg+.1*k-.01*e.sum()).backward()
    assert all(t.grad[1].abs().sum()==0 and t.grad[0].abs().sum()>0 for t in raw)


def test_pfsp_and_full_recurrent_update_resume_gui(tmp_path):
    rates=pfsp_weights([(0,10),(0,0),(10,10)])
    assert sum(rates)==pytest.approx(1) and rates[0]>rates[1]>rates[2]>0
    torch.manual_seed(2);torch.set_num_threads(1)
    net=SokuActorCritic(16);weights=torch.tensor([1.]+[12.]*7)
    opt=torch.optim.Adam(net.parameters(),lr=3e-4)
    f=w.Frame(1,0,(w.Fighter(x=300),w.Fighter(x=800)))
    roll=[];elo=torch.tensor([2200.]);style=torch.tensor([0])
    for worker in range(2):
        rows=[];hidden=[];old=[];ref=[];actions=[];value=[]
        done=[False,True,False,False]
        h=torch.zeros(1,16)
        with torch.no_grad():
            for j in range(4):
                obj=(w.Object(2,3,0,0,10,10,1,1,0,0),) if worker and j%2 else ()
                x=features(replace(f,objects=obj),0,"cpu")
                rows.append(x);hidden.append(h)
                heads,v,h=net(x,x,elo,style,h)
                ego,_=act(heads,weights,-1)
                actions.append(ego);heads=human_policy_logits(heads,weights)
                old.append(log_prob(heads,torch.tensor([ego])).item());ref.append(torch.cat(heads,1))
                value.append(v.item())
                if done[j]:h=torch.zeros_like(h)
        packed=[t.numpy() for t in collate(rows)]
        roll.append(dict(actor=packed,critic=packed,hidden=torch.cat(hidden),old=old,
                         prior=torch.cat(ref),action=actions,value=value,reward=[0.,1.,0.,-.5],
                         done=done,active=[True,False,True,True],bootstrap=.2))
    before=net.direction.weight.detach().clone()
    stats=update(net,weights,opt,roll,chunk=4,batch_chunks=2,epochs=1)
    assert all(math.isfinite(v) for v in stats.values() if isinstance(v,(int,float))) and stats["grad_norm"]>0
    # Same behaviour, corrected anchor, causal reset at t=2, batched object padding.
    assert abs(stats["kl"])<1e-6 and abs(stats["policy_loss"])<1e-5
    assert not torch.equal(before,net.direction.weight)
    path=tmp_path/"latest.pt"
    cfg=dict(wire_version=w.VERSION,feature_version=FEATURE_VERSION,delay=14,d=16,
             ego_dir=True,intent_loss_weights=weights.tolist())
    state=dict(global_steps=8,updates=1,stage=1,streak=1,pool={"frozen":[1,2]})
    atomic_save(path,dict(config=cfg,model_state_dict=net.state_dict(),optimizer=opt.state_dict(),
                          training=state,rng=torch.get_rng_state()))
    net2,w2,ck=load_policy(path)
    opt2=torch.optim.Adam(net2.parameters())
    assert training_state(ck,opt2)==state
    assert torch.equal(opt.state[net.direction.weight]["exp_avg"],opt2.state[net2.direction.weight]["exp_avg"])
    frozen=Path(freeze_input(path,tmp_path))
    assert frozen!=path and frozen.read_bytes()==path.read_bytes()
    script=Path(__file__).resolve().parents[1]/"scripts/run_agent.py"
    spec=importlib.util.spec_from_file_location("phase3b_gui",script)
    gui=importlib.util.module_from_spec(spec);spec.loader.exec_module(gui)
    cmd,h=gui.policy_bc(path,2200,0,1.,greedy=True,use_macro=True)(f,0,None)
    with torch.no_grad():
        heads,want_h=net2.policy_encoded(net2.actor(features(f,0,"cpu")),elo,style,None)
        assert cmd==act(heads,w2,1,greedy=True)[1] and torch.allclose(h,want_h)
