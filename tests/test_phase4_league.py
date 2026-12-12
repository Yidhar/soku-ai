"""Mixed-character routing tests; the scripted match is not a native benchmark."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest
import torch

from soku_ai import evaluation, protocol as w, rollout, train_bc, train_ppo
from soku_ai.model import FEATURE_VERSION, SokuActorCritic
from soku_ai.policy import checkpoint_character
from soku_ai.rewards import Event


@pytest.fixture
def bc(tmp_path):
    path=tmp_path/"roster.pt"
    cfg=dict(character=-1,d=16,delay=14,wire_version=w.VERSION,feature_version=FEATURE_VERSION,
             ego_dir=True,intent_loss_weights=[1.]*8)
    torch.save(dict(config=cfg,model_state_dict=SokuActorCritic(16).state_dict(),
                    stats={"train_ids":["seen"]}),path)
    return path


def test_character_metadata():
    for c in range(20):
        assert checkpoint_character({"config":{"character":c}})==c
    for c in (True,None,4.0,"4",-1,20):
        assert checkpoint_character({"config":{"character":c}},8)==8
    assert checkpoint_character({})==0


class DualMatch:
    """Two one-frame rounds; expose the arguments actually given to the env."""
    def __init__(self,mode,*,p1_char,p2_char,difficulty,**kwargs):
        assert mode=="selfplay"
        self.mode,self.chars,self.difficulty=mode,(p1_char,p2_char),difficulty
        self.proc=SimpleNamespace(pid=42,poll=lambda:0)
        self.f=w.Frame(1,0,(w.Fighter(character=p1_char),w.Fighter(character=p2_char,face=-1)))
        self.done=False

    def reset(self):
        return (self.f,self.f),{"critic":self.f}

    def step(self,cmd):
        assert len(cmd)==2
        n=self.f.p1_wins+1
        self.f=replace(self.f,p1_wins=n)
        self.done=n==2
        return (self.f,self.f),(1.,-1.),self.done,False,dict(
            critic=self.f,events=[Event(result=1,hp=10000)],round_change=True)

    def close(self): pass
    def __enter__(self): return self
    def __exit__(self,*exc): self.close()


def test_mixed_league_checkpoint_resume_and_pfsp(bc,tmp_path,monkeypatch):
    boss=tmp_path/"boss.pt"
    ck=torch.load(bc,weights_only=True)
    ck["config"]["character"]=8
    torch.save(ck,boss)
    seen=[]
    def match(mode,**kw):
        env=DualMatch(mode,**kw)
        seen.append(env.chars)
        return env
    monkeypatch.setattr(rollout,"HeadlessBattleEnv",match)
    monkeypatch.setattr(train_ppo,"ProcessPoolExecutor",ThreadPoolExecutor)
    # With equal PFSP weights seed 2 selects the second entry (the boss).
    out=tmp_path/"rl"
    args=["--out-dir",str(out),"--updates","1"]
    train_ppo.train(train_ppo.parser().parse_args(args+["--init-from",str(bc),"--kl-anchor",str(bc),
        "--opponent-pool",str(boss),"--schedule","league","--com-fraction","0","--p1-char","4",
        "--seed","2","--workers","1","--rollout-steps","2","--chunk","1","--epochs","1","--eval-every","0"]))
    latest=out/"latest.pt"
    saved=torch.load(latest,weights_only=True)
    ep=json.loads((out/"metrics.jsonl").read_text())["episodes"][0]
    assert seen==[(4,8)] and ep["opponent_char"]==8
    assert saved["training"]["pool"][ep["opponent"]]==[1,1]
    assert saved["config"]["character"]==saved["training"]["settings"]["p1_char"]==4
    with pytest.raises(ValueError,match="fresh"):
        train_ppo.train(train_ppo.parser().parse_args(args+["--init-from",str(latest),"--p1-char","2"]))


@pytest.mark.parametrize("override",[[],["--target-char","0"]])
def test_eval_cli(bc,tmp_path,monkeypatch,override):
    ck=torch.load(bc,weights_only=True)
    ck["config"]["character"]=4
    torch.save(ck,bc)
    seen=[]
    def match(mode,**kw):
        env=DualMatch(mode,**kw)
        seen.append(env.chars)
        return env
    monkeypatch.setattr(evaluation,"HeadlessBattleEnv",match)
    monkeypatch.setattr(evaluation,"ProcessPoolExecutor",ThreadPoolExecutor)
    output=tmp_path/"eval.json"
    script=Path(__file__).resolve().parents[1]/"scripts/eval_lunatic.py"
    monkeypatch.setattr(sys,"argv",[str(script),"--checkpoint",str(bc),"--target",str(bc),
                        "--p1-char","2","--matches","1","--output",str(output),*override])
    runpy.run_path(str(script),run_name="__main__")
    r=json.loads(output.read_text())
    target=0 if override else 4
    assert seen==[(2,target)] and (r["p1_char"],r["target_char"])==seen[0]
    assert r["matches"][0]["opponent"]==target


def test_transfer_overlap_provenance(bc,tmp_path,monkeypatch):
    monkeypatch.setattr(train_bc,"split",lambda *args:(
        [(None,{"match_id":"new"},[1])],[(None,{"match_id":"seen"},[0])]))
    monkeypatch.setattr(train_bc,"run_epoch",lambda *a,**kw:{"loss":1.})
    out=tmp_path/"tuned.pt"
    args=dict(path=tmp_path,init_from=bc,character=4,out=out)
    with pytest.raises(ValueError,match="held-out"):
        train_bc.train(**args)
    train_bc.train(**args,allow_transfer_overlap=True)
    ck=torch.load(out,weights_only=True)
    assert ck["config"]["character"]==4
    assert ck["stats"]==dict(train_ids=["new","seen"],val_ids=["seen"],
                             finetune_train_ids=["new"],transfer_overlap_ids=["seen"])


def test_exploiter_targets_may_be_several_and_change_on_resume(bc,tmp_path,monkeypatch):
    """population league: a main exploiter draws one of several targets per match and is pointed at newer Main
    snapshots between blocks (resume with other --target paths)."""
    a_,b_,c_=(tmp_path/f"{n}.pt" for n in "abc")
    for p,ch in ((a_,8),(b_,4),(c_,2)):
        ck=torch.load(bc,weights_only=True); ck["config"]["character"]=ch; ck["training"]={}; torch.save(ck,p)
    seen=[]
    def match(mode,**kw):
        env=DualMatch(mode,**kw); seen.append(env.chars); return env
    monkeypatch.setattr(rollout,"HeadlessBattleEnv",match)
    monkeypatch.setattr(train_ppo,"ProcessPoolExecutor",ThreadPoolExecutor)
    out=tmp_path/"x"
    base=["--out-dir",str(out),"--updates","2","--workers","1","--rollout-steps","2","--chunk","1","--epochs","1",
          "--eval-every","0","--seed","3"]
    train_ppo.train(train_ppo.parser().parse_args(base+["--init-from",str(bc),"--kl-anchor",str(bc),"--schedule",
        "exploiter","--target",str(a_),str(b_),"--p1-char","0"]))
    saved=torch.load(out/"latest.pt",weights_only=True)["training"]["settings"]["target"]
    assert isinstance(saved,list) and len(saved)==2
    train_ppo.train(train_ppo.parser().parse_args(base+["--init-from",str(out/"latest.pt"),"--target",str(c_)]))
    assert seen[-1][1]==2 and {c[1] for c in seen[:2]}<={8,4}
