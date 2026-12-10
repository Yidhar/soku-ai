"""3C trainer contracts. Native smoke results are separate from these CPU tests."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import math
from types import SimpleNamespace

import pytest
import torch

from soku_ai import protocol as w
from soku_ai import train_ppo
from soku_ai.evaluation import evaluate
from soku_ai.model import FEATURE_VERSION, SokuActorCritic, features, human_policy_logits
from soku_ai.policy import act, load_policy, log_prob
from soku_ai.ppo import parameter_groups, update
from soku_ai.rewards import Event
from soku_ai.rollout import Sampler
from soku_ai.telemetry import Metrics
from soku_ai.train_bc import collate
from soku_ai.train_ppo import (DEFAULTS, com_weights, initialize_critic, parser,
                               record_episodes, training_state)


def copies(params):
    return [p.detach().clone() for p in params]


def same(params, saved):
    return all(torch.equal(p,q) for p,q in zip(params,saved,strict=True))


def test_bc_hot_start_and_explicit_reset():
    torch.manual_seed(5)
    net=SokuActorCritic(16)
    actor=copies(net.actor.parameters())
    head=copies(net.value.parameters())
    assert not initialize_critic(net,{"training":{}})
    assert not same(net.critic.parameters(),actor)
    assert initialize_critic(net,{})
    assert same(net.critic.parameters(),actor) and same(net.value.parameters(),head)
    assert initialize_critic(net,{"training":{}},reinit=True)
    assert not same(net.value.parameters(),head)
    with torch.no_grad():
        next(net.critic.parameters()).add_(1)
    assert same(net.actor.parameters(),actor)  # copied, not shared storage


def test_optimizer_group_migration_and_resume():
    net=SokuActorCritic(16)
    old=torch.optim.Adam(net.parameters())
    opt=torch.optim.Adam([{"params":ps} for ps in parameter_groups(net)])
    state={"updates":57,"stage":1,"pool":{}}
    ck=dict(training=state,optimizer=old.state_dict(),rng=torch.get_rng_state())
    assert training_state(ck,opt)==state and not opt.state and len(opt.param_groups)==2
    params=[g["params"][0] for g in opt.param_groups]
    for p in params:
        p.grad=torch.ones_like(p)
    opt.step()
    ck["optimizer"]=opt.state_dict()
    new=torch.optim.Adam([{"params":ps} for ps in parameter_groups(net)])
    assert training_state(ck,new)==state
    assert all(torch.equal(new.state[p]["exp_avg"],opt.state[p]["exp_avg"]) for p in params)
    fresh=torch.optim.Adam([{"params":ps} for ps in parameter_groups(net)])
    assert training_state(ck,fresh,True)["updates"]==0 and not fresh.state


@torch.no_grad()
def rollout(net):
    # A fixed, perfectly observable terminal target; no GAE drift between updates.
    frames=[w.Frame(j,0,(w.Fighter(hp=1000+j*1200,x=100+j*100),w.Fighter(x=900)))
            for j in range(8)]
    x=collate([features(f,0,"cpu") for f in frames])
    h=torch.zeros(8,net.gru.hidden_size)
    heads,v,_=net(x,x,torch.full((8,),2200.),torch.zeros(8,dtype=torch.long),h)
    actions=torch.zeros(8,3,dtype=torch.long)
    return dict(actor=[t.numpy() for t in x],critic=[t.numpy() for t in x],hidden=h,
                action=actions,old=log_prob(heads,actions),prior=torch.cat(heads,1),
                value=v.flatten(),reward=torch.linspace(-.5,.5,8),active=[True]*8,
                done=[True]*8,bootstrap=0.)


def test_warmup_improves_fixed_target_ev_without_actor_or_adam_drift():
    torch.manual_seed(17);torch.set_num_threads(1)
    net=SokuActorCritic(16);initialize_critic(net,{})
    actor,critic=parameter_groups(net)
    opt=torch.optim.Adam([dict(params=actor,lr=.001),dict(params=critic,lr=.003)])
    def step(r,warm):
        return update(net,torch.ones(8),opt,[r],chunk=1,batch_chunks=8,epochs=1,critic_only=warm)
    step(rollout(net),False)  # existing Adam moments cannot move actor during warmup
    before=copies(actor);cb=copies(critic)
    scores=[]
    for _ in range(20):
        r=rollout(net);s=step(r,True);scores.append(s["explained_variance"])
        assert s["explained_variance"]==pytest.approx(
            1-float((r["reward"]-r["value"]).var(unbiased=False)/r["reward"].var(unbiased=False)))
        assert s["actor_grad_norm"]==0 and s["critic_grad_norm"]>0
    assert same(actor,before) and not same(critic,cb)
    assert scores[-1]>scores[0]+.5
    step(rollout(net),False)
    assert not same(actor,before)


@pytest.mark.parametrize("scale",[0.,.25,1.])
def test_btn_penalty_vs_unscaled_kl_and_ratio_diagnostics(scale):
    torch.manual_seed(3);torch.set_num_threads(1)
    net=SokuActorCritic(16);r=rollout(net)
    r["prior"][:,9:15]+=2.
    r["reward"]=r["value"].clone()  # zero advantage
    mask=torch.arange(8)%2==0;r["active"]=mask
    r["old"][mask]-=math.log(1.5)
    r["old"][~mask]+=20.
    # Small KL coefficient keeps the policy gradient below the clip threshold.
    opt=torch.optim.SGD(net.parameters(),lr=.1)
    before=net.buttons.bias.detach().clone()
    s=update(net,torch.ones(8),opt,[r],chunk=1,batch_chunks=8,epochs=1,
             kl_coef=.001,entropy_coef=0.,kl_btn_scale=scale)
    assert s["kl"]==pytest.approx(s["kl_btn"]) and s["kl_btn"]>.5
    assert s["clip_frac"]==1. and s["approx_kl"]==pytest.approx(.5-math.log(1.5),abs=1e-6)
    b=r["prior"][mask,9:15]-2
    expected=(-2*b.sigmoid()*(1-b.sigmoid())).mean(0)
    assert torch.allclose(net.buttons.bias-before,-.1*.001*scale*expected,atol=2e-8)


@pytest.mark.parametrize("side",[0,1])
def test_collect_masks_only_after_ko(side,monkeypatch):
    net=SokuActorCritic(16);weights=torch.ones(8)
    monkeypatch.setattr("soku_ai.rollout.load_policy",lambda _: (net,weights,{}))
    sampler=Sampler(0,"bc",7)
    f=w.Frame(1,0,(w.Fighter(),w.Fighter()))
    players=list(f.players);players[side]=replace(players[side],hp=0)
    ko=replace(f,players=tuple(players))
    sequence=iter([(ko,True),(ko,True),(f,True),(f,False),(f,True)])
    def step(cmd):
        nxt,active=next(sequence)
        return nxt,0.,False,False,{"critic":nxt,"events":[Event(active_decision=active)],"round_change":False}
    sampler.env=SimpleNamespace(step=step,done=False,proc=SimpleNamespace(pid=42),difficulty=3,chars=(0,4))
    sampler.view=f;sampler.info={"critic":f}
    sampler.h=sampler.ah=sampler.oh=sampler.opponent=sampler.opponent_path=None
    sampler.ep_reward=0.
    r=sampler.collect("learner",5,{"aggressive":False})
    assert r["active"]==[True,False,False,False,True]


def test_com_pfsp_cross_game_stage_and_truncation():
    state={"pool":{"snapshot":[0,0]}}
    def ep(c,win,**kw):
        return dict(dict(opponent_char=c,win=win,complete=True,mode="vscom",
                         difficulty=3,opponent=None),**kw)
    assert DEFAULTS["prioritize_com"] is False
    assert parser().parse_args(["--out-dir","out","--prioritize-com"]).prioritize_com
    record_episodes(state,[ep(4,False)],False)
    assert "com_pool" not in state
    for _ in range(2):
        record_episodes(state,[ep(4,False),ep(2,True),ep(2,False,complete=False)],True)
    record_episodes(state,[ep(4,True,difficulty=1),ep(2,True,mode="selfplay",opponent="snapshot")],True)
    assert state["com_pool"]=={(3,4):[0,2],(3,2):[2,2],(1,4):[1,1]}
    assert state["pool"]["snapshot"]==[1,1]
    hard,easy,new=com_weights(state,3,[4,2,17])
    assert 3<hard/easy<4 and easy<new<hard
    assert com_weights(state,2,[4,2])==[.5,.5]


def test_eval_temperatures_default_and_per_head():
    heads=tuple(torch.linspace(-1.,1.,n)[None,:] for n in (9,6,8))
    weights=torch.arange(1.,9.)
    def sample(**kw):
        torch.manual_seed(12)
        return [act(heads,weights,-1,**kw) for _ in range(12)]
    assert sample()==sample(temperature=1.,btn_temperature=1.)
    outputs=sample(temperature=.25,btn_temperature=.5)
    d,b,i=human_policy_logits(heads,weights)
    torch.manual_seed(12)
    for ego,_ in outputs:
        direction=torch.multinomial((d/.25).softmax(-1),1)
        bits=torch.bernoulli((b/.5).sigmoid())[0]
        intent=torch.multinomial(i.softmax(-1),1)
        assert ego==(int(direction),sum(int(v)<<j for j,v in enumerate(bits)),int(intent))
    for kw in ({"temperature":0},{"btn_temperature":float("nan")}):
        with pytest.raises(ValueError,match="temperature"):
            evaluate("unused",**kw)


@pytest.mark.parametrize("schedule",["vscom","league"])
def test_training_loop_resume_mid_warmup_and_next_com_plan(schedule,tmp_path,monkeypatch):
    # Exercise the actual trainer/optimizer/checkpoint loop; replace only native sampling.
    torch.manual_seed(8)
    bc=tmp_path/"bc.pt";out=tmp_path/"out"
    initial=SokuActorCritic(16)
    torch.save(dict(config=dict(wire_version=w.VERSION,feature_version=FEATURE_VERSION,
                    delay=14,ego_dir=True,d=16,intent_loss_weights=[1.]*8),
                    model_state_dict=initial.state_dict()),bc)
    original=copies(parameter_groups(initial)[0])
    samples=[]
    def collect(path,steps,plan):
        net,_,_=load_policy(path)
        if not samples:
            assert same(net.critic.parameters(),copies(initial.actor.parameters()))
        assert not plan["dual"] and steps==8
        samples.append(plan["com_weights"])
        r=rollout(net);m=Metrics();m.frames=8
        ep=dict(opponent_char=4,win=False,complete=True,mode="vscom",
                difficulty=3,opponent=None,reward=0.)
        return dict(r,episodes=[ep],pids=[],opponents=[],metrics=m)
    monkeypatch.setattr(train_ppo,"ProcessPoolExecutor",ThreadPoolExecutor)
    monkeypatch.setattr(train_ppo,"initialize",lambda *args:None)
    monkeypatch.setattr(train_ppo,"collect",collect)
    monkeypatch.setattr(train_ppo,"close_slot",lambda:None)
    args=["--out-dir",str(out),"--updates","1"]
    train_ppo.train(parser().parse_args(args+["--init-from",str(bc),"--kl-anchor",str(bc),
        "--schedule",schedule,"--difficulties","3","--opponents","4,2","--com-fraction","1",
        "--workers","1","--train-threads","1","--rollout-steps","8","--chunk","1",
        "--critic-warmup","2","--prioritize-com","--eval-every","0"]))
    latest=out/"latest.pt"
    for i in (1,2,3):
        if i>1:
            train_ppo.train(parser().parse_args(args+["--init-from",str(latest)]))
        net,_,ck=load_policy(latest)
        assert ck["training"]["com_pool"]=={(3,4):[0,i]}
        assert same(parameter_groups(net)[0],original)==(i<=2)
        assert [g["lr"] for g in ck["optimizer"]["param_groups"]]==[3e-5,5e-4]
    assert samples[0]==[.5,.5] and samples[2][0]>samples[1][0]>.5


def test_async_sampling_submits_next_rollout_with_pre_update_weights(tmp_path, monkeypatch):
    torch.manual_seed(9)
    bc = tmp_path / "bc.pt"; out = tmp_path / "out"
    initial = SokuActorCritic(16)
    torch.save(dict(config=dict(wire_version=w.VERSION, feature_version=FEATURE_VERSION,
                    delay=14, ego_dir=True, d=16, intent_loss_weights=[1.] * 8),
                    model_state_dict=initial.state_dict()), bc)
    paths = []

    def collect(path, steps, plan):
        paths.append(path)
        net, _, _ = load_policy(path)
        r = rollout(net); m = Metrics(); m.frames = 8
        ep = dict(opponent_char=4, win=False, complete=True, mode="vscom", difficulty=3, opponent=None, reward=0.)
        return dict(r, episodes=[ep], pids=[], opponents=[], metrics=m)

    monkeypatch.setattr(train_ppo, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(train_ppo, "initialize", lambda *args: None)
    monkeypatch.setattr(train_ppo, "collect", collect)
    monkeypatch.setattr(train_ppo, "close_slot", lambda: None)
    train_ppo.train(parser().parse_args([
        "--out-dir", str(out), "--updates", "3", "--init-from", str(bc), "--kl-anchor", str(bc),
        "--schedule", "vscom", "--difficulties", "3", "--opponents", "4", "--com-fraction", "1",
        "--workers", "1", "--train-threads", "1", "--rollout-steps", "8", "--chunk", "1",
        "--eval-every", "0", "--async-sampling"]))
    # Exactly one collection per update (no extra prefetch after the last update), each one policy
    # version behind: [init, init, behaviour after update 1].
    assert len(paths) == 3
    assert paths[0] == paths[1]
    assert paths[2].endswith("_behaviour_1.pt")
    _, _, ck = load_policy(out / "latest.pt")
    assert ck["training"]["updates"] == 3
