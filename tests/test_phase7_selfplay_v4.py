"""Phase 7A contracts. All checkpoints, replay packets and matches are synthetic."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from soku_ai import evaluation, policy, protocol as w, rollout, train_bc, train_ppo
from soku_ai.env import Delay, HeadlessBattleEnv
from soku_ai.model import features, SokuActorCritic
from soku_ai.rewards import Detector, Event, RLReward
from soku_ai.telemetry import Metrics


def frame(t=0, **kw):
    return w.Frame(t,0,(w.Fighter(x=t,**kw),w.Fighter(x=1200-t,face=-1)))


def save(path, version, char, *, trained=False):
    d=64 if version==3 else 128
    cfg=dict(wire_version=w.VERSION,feature_version=version,ego_dir=True,character=char,
             delay=14 if version==3 else 4,d=d,intent_loss_weights=[1.]*8)
    if version==4:cfg["delay_min"]=1
    ck=dict(config=cfg,model_state_dict=SokuActorCritic(d,version).state_dict())
    if trained:ck["training"]={}
    torch.save(ck,path)
    return path


@pytest.mark.parametrize("side",[0,1])
def test_delay_is_bounded_causal_and_seeded(side):
    def trace():
        d=Delay(4,side,min_delay=1,seed=123)
        seen=[];lags=[]
        for t in range(1200):
            view=d.push(frame(t))
            opp=view.players[1-side]
            if not opp.face:
                assert not seen
                continue
            source=opp.x if side else 1200-opp.x
            seen.append(source);lags.append(t-source)
        assert seen==sorted(seen) and set(lags)=={1,2,3,4}
        assert all(abs(a-b)<=1 for a,b in zip(lags,lags[1:]))
        return seen
    assert trace()==trace()
    fixed,equal=Delay(14,side),Delay(14,side,14,seed=67)
    for t in range(25):assert fixed.push(frame(t))==equal.push(frame(t))
    env=HeadlessBattleEnv("selfplay",delay=4,delay_min=1)
    env._round()
    assert [(d.history.maxlen,d.min_delay) for d in env.buffers]==[(5,1),(5,1)]


def test_versioned_features_exact_prefix_and_mask():
    f=frame(spirit=399,action=197,cards=(1,65535,2,3,65535))
    f=replace(f,players=(f.players[0],replace(f.players[1],action=150)))
    old,new=(features(f,0,"cpu",v) for v in (3,4))
    assert old[0].shape==(1,62) and new[0].shape==(1,74)
    assert torch.equal(old[0],new[0][:,:62])
    assert all(torch.equal(a,b) for a,b in zip(old[1:],new[1:]))
    assert new[0][0,62:].tolist()==pytest.approx([1,1,0,1,0,0,0,1,0,0,.6,1])
    unknown=replace(f,players=(f.players[0],replace(f.players[1],face=0)))
    assert not features(unknown,0,"cpu")[0][0,[63,67,68,69,71]].any()


@pytest.mark.skip(reason="run_agent.py is V14-only since V14.1 (Mushin 1); pre-V14 checkpoints are no longer served live")
def test_live_cli_switches_delay_and_passes_condition(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location("phase7_live",Path(__file__).parents[1]/"scripts/run_agent.py")
    gui=importlib.util.module_from_spec(spec);spec.loader.exec_module(gui)
    for char,v in enumerate((3,4)):
        path=save(tmp_path/f"char_{char}.pt",v,char)
        net,_,ck=policy.load_policy(path)
        d=ck["config"]["d"]
        assert (net.actor.query[0].in_features,net.gru.input_size)==((142,d+9) if v==3 else (154,d+10))
        a=policy.make_predictor(ck,2200,0,1.,greedy=True)
        b=policy.make_predictor(ck,2200,0,1.,greedy=True,aggression=1.8)
        assert (b.feature_version,b.character,b.aggression)==(v,char,1.8)
        assert torch.equal(a(frame(),0,None)[1],b(frame(),0,None)[1])==(v==3)

    stream=io.BytesIO(w.packet(1,0,w.HELLO.pack(1,0,w.CAP))+
                      w.encode(frame(1,character=0))+w.encode(frame(2,character=1)))
    sock=MagicMock();sock.__enter__.return_value=sock;sock.recv.side_effect=stream.read
    monkeypatch.setattr(gui.socket,"create_connection",lambda *_:sock)
    delays=[];conditions=[]
    def buffer(n,side,min_delay=None):
        delays.append((n,side,min_delay))
        return Delay(n,side,min_delay)
    original=SokuActorCritic.policy_encoded
    def record(self,a,elo,style,h=None,aggression=None):
        conditions.append((self.feature_version,float(aggression),h))
        return original(self,a,elo,style,h,aggression)
    monkeypatch.setattr(gui,"Delay",buffer)
    monkeypatch.setattr(SokuActorCritic,"policy_encoded",record)
    gui.main(["--model-dir",str(tmp_path),"--frames","2","--aggression","1.8"])
    assert delays==[(14,0,None),(4,0,1)]
    assert [(v,h) for v,_,h in conditions]==[(3,None),(4,None)]
    assert conditions[-1][1]==pytest.approx(1.8)


@pytest.mark.parametrize("n,lo",[(61,None),(-1,None),(4,5),(4,-1),(4,2.5)])
def test_checkpoint_rejects_invalid_delay(n,lo):
    with pytest.raises(ValueError):policy.checkpoint_delay({"config":{"delay":n,"delay_min":lo}})


@pytest.mark.parametrize("profile,ranged,hit,guard",[
    ("human_sp",.72,.006,.003),("anti_zoning",.50,.008,.004)])
def test_combat_reward(profile,ranged,hit,guard):
    def score(e,agg=1.):
        return RLReward.factory(profile,agg)()(e)
    f=frame(spirit=150);p,q=f.players
    def detect(a,b,c=q):
        return Detector().update(replace(f,players=(a,q)),replace(f,seq=1,players=(b,c)))
    dry=detect(p,replace(p,buttons=4))
    assert dry.dry_bc_onset and dry.bc_onset and dry.btn_bc and not dry.empty_fire
    burn=detect(replace(p,spirit=200),p)
    assert burn.burn_empty
    assert not detect(replace(p,spirit=200),p,replace(q,max_spirit=800)).burn_empty
    for confirmed in (detect(p,replace(p,buttons=4,hits=1)),detect(p,replace(p,buttons=4),replace(q,hp=9000))):
        assert not confirmed.dry_bc_onset
    base=Event(distance=300,dealt=1000)
    for ag in (.5,1.,1.8):
        assert score(dry,ag)==pytest.approx(-.025)
        assert score(burn,ag)==pytest.approx(-.015)
        assert score(replace(base,distance=400),ag)==pytest.approx(.055*ranged)
        combo=replace(base,hits=7,hit_gain=6)
        assert score(combo,ag)-score(replace(combo,hit_gain=0),ag)==pytest.approx(3*hit*ag)
        assert score(replace(combo,dealt=0),ag)==0
        block=Event(distance=259,opp_cornered=True,opp_blockstun=True)
        assert score(block,ag)==score(replace(block,distance=260,btn_a=True),ag)==0
        assert score(replace(block,btn_a=True),ag)==pytest.approx(guard*ag)
    close=replace(base,distance=249)
    corner=replace(close,opp_cornered=True)
    assert score(corner)>score(close)>score(base)
    for e in (corner,replace(base,counter=True),Event(taken=1000)):
        assert score(e,1.8)>score(e,.5)


def test_combo_closure_and_merged_metrics():
    det=Detector();start=frame()
    p,q=start.players
    combo=replace(start,players=(replace(p,hits=5,damage=850),replace(q,action=65)))
    assert det.update(start,combo).hit_gain==5
    end=replace(combo,players=(combo.players[0],q))
    e=det.update(combo,end)
    assert (e.combo_hits,e.combo_end)==(5,850)
    assert det.update(end,start).combo_hits==det.peak_hits==0
    m=Metrics();other=Metrics()
    m.add(replace(e,dealt=100,distance=249,btn_a=True,btn_bc=True,bc_onset=True,dry_bc_onset=True))
    other.add(Event(dealt=300,distance=400,opp_cornered=True,btn_bc=True,bc_onset=True,combo_end=900,combo_hits=3))
    other.add(Event(dealt=100,distance=350))
    m.merge(other)
    assert set(m.report(extended=False))=={"entropy","top3","distance","time_up","graze_counter","combo_damage"}
    report=m.report(extended=True)
    for k,v in dict(max_combo_damage=900,max_combo_hits=5,bc_to_a_ratio=2.,dry_bc_rate=.5,
                    corner_close_rate=.5,ranged_dmg_share=.6).items():
        assert report[k]==pytest.approx(v)
    assert (m.dmg_close,m.dmg_ranged)==(100,300)


def test_bc_cli_trains_real_v4_condition(tmp_path,monkeypatch):
    frames=[replace(frame(t,buttons=1),players=(w.Fighter(x=100,buttons=1),w.Fighter(x=200,buttons=2)))
            for t in range(9)]
    packets=list(map(w.encode,frames))
    shard=tmp_path/"replay.npz";out=tmp_path/"bc.pt"
    np.savez(shard,wire=np.frombuffer(b"".join(packets),dtype="u1"),offsets=np.cumsum([0,*map(len,packets)]),
             elo=1700,side=0,wire_version=w.VERSION,p1_char=0,p2_char=0,p1_elo=1700,p2_elo=1700,match_id="fixture")
    seen=[];original=SokuActorCritic.policy_encoded
    def record(self,a,elo,style,h=None,aggression=None):
        seen.append(aggression.tolist())
        return original(self,a,elo,style,h,aggression)
    monkeypatch.setattr(train_bc,"device",lambda:"cpu")
    monkeypatch.setattr(SokuActorCritic,"policy_encoded",record)
    train_bc.main([str(shard),"--out",str(out),"--delay","4","--delay-min","1","--d","128",
                   "--feature-version","4","--steps","1","--epochs","1","--no-mirror"])
    net,_,ck=policy.load_policy(out)
    assert policy.checkpoint_delay(ck)==(4,1) and net.feature_version==4 and net.gru.hidden_size==128
    assert all(.6<=z[1]<z[0]<=1.4 for z in seen)


def test_pure_training_and_frozen_validation_replay(tmp_path,monkeypatch):
    learner=save(tmp_path/"v4.pt",4,1)
    bc=save(tmp_path/"v3.pt",3,2)
    ppo=save(tmp_path/"ppo.pt",4,3,trained=True)
    episodes=[];matches=[];seen_conditions=[];temperatures=[]

    class Duel:
        def __init__(self,mode,*,p1_char,p2_char,difficulty,delay,delay_min,p2_delay,p2_delay_min,
                     reward_factory=None,**kw):
            assert mode=="selfplay" and (delay,delay_min)==(4,1)
            self.mode,self.chars,self.difficulty=mode,(p1_char,p2_char),difficulty
            assert (p2_delay,p2_delay_min)==((14,None) if p2_char==2 else (4,1))
            self.proc=SimpleNamespace(pid=1,poll=lambda:0)
            self.reward=reward_factory() if reward_factory else None
            if self.reward:episodes.append(self.reward.aggression)
            else:matches.append(p2_char)
        def reset(self):
            self.f=frame();self.done=False
            return (self.f,self.f),{"critic":self.f}
        def step(self,cmd):
            assert len(cmd)==2
            score=self.f.p1_wins+1
            self.f=replace(self.f,p1_wins=score)
            self.done=score==2
            e=Event(result=1,hp=9000,hp_diff=9000,dealt=500,distance=200)
            r=self.reward(e) if self.reward else 0.
            return (self.f,self.f),(r,-r),self.done,False,dict(critic=self.f,events=[e],round_change=True)
        def close(self):pass
        def __enter__(self):return self
        def __exit__(self,*exc):self.close()

    for mod in (rollout,evaluation):
        monkeypatch.setattr(mod,"HeadlessBattleEnv",Duel)
        def sample(*args,**kw):
            if "temperature" in kw:temperatures.append(kw["temperature"])
            return policy.act(*args,**kw)
        monkeypatch.setattr(mod,"act",sample)
    for mod in (train_ppo,evaluation):
        monkeypatch.setattr(mod,"ProcessPoolExecutor",ThreadPoolExecutor)
    original=train_ppo.update
    def inspect(net,weights,opt,rolls,**kw):
        expected=[x for ep in episodes for x in (ep,ep)]
        assert len(episodes)==2 and episodes[0]!=episodes[1] and all(.5<=x<=1.8 for x in episodes)
        assert rolls[0]["aggression"]==expected
        encoded=net.policy_encoded
        def record(a,elo,style,h=None,aggression=None):
            seen_conditions.extend(aggression.tolist())
            return encoded(a,elo,style,h,aggression)
        with monkeypatch.context() as patch:
            patch.setattr(net,"policy_encoded",record)
            stats=original(net,weights,opt,rolls,**kw)
        assert sorted(seen_conditions)==pytest.approx(sorted(expected))
        assert abs(stats["approx_kl"])<1e-6
        return stats
    monkeypatch.setattr(train_ppo,"update",inspect)
    out=tmp_path/"run"
    args=train_ppo.parser().parse_args(["--out-dir",str(out),"--init-from",str(learner),"--kl-anchor",str(bc),
        "--workers","1","--train-threads","1","--p1-char","1","--updates","1","--epochs","1","--rollout-steps","4",
        "--chunk","2","--com-fraction","0.0","--eval-pool",str(bc),str(ppo),"--eval-every","1","--eval-matches","2","--allow-eval-overlap",
        "--reward-profile","human_sp","--aggression-range","0.5,1.8","--aggression","1.3"])
    train_ppo.train(args)
    ck=torch.load(out/"best.pt",weights_only=True)
    frozen=ck["training"]["settings"]["eval_pool"]
    assert all(Path(p).parent==out/"frozen" for p in frozen)
    val=json.loads((out/"validation_4.json").read_text())
    assert matches==[2,3] and val["eval_pool"]==frozen
    assert [m["target"] for m in val["matches"]]==frozen
    assert val["bo3_win_rate"]==1. and val["avg_hp_diff"]==9000 and val["aggression"]==1.3
    assert temperatures==[.6]*4+[1.,.6]*2+[1.,1.]*2
