"""Offline regression tests for the opt-in curriculum; no native games/real networks."""
from collections import Counter
from pathlib import Path
import json
import subprocess

import pytest
from soku_ai import mx_curriculum as mx, train_ppo
from test_v13_league import L, _plan, _sample, _pop, _strength, _queue_world, _Killed, FakeRunner, no_l4

U, Y = "main_utsuho", "main_youmu"


def snap(name, block, gen=1):
    return f"snapshots/{name}/g{gen}r0_b{block}.pt"


def group():
    return mx.make_lines([(snap(U, 9), "u9"), (snap(Y, 10), "y10")],
                         [(snap(U, 1), "u1"), (snap(U, 4), "u4"), (snap(U, 8), "u8"),
                          (snap(Y, 8), "y8")], "bc")


def probs(lines, book):
    draw, _ = mx.probabilities(lines, book)
    return dict(zip(*draw))


@pytest.mark.parametrize("wins,expected", [(0,.25), (4,.25), (5,.5), (20,.5)])
def test_gate_includes_20_percent_and_keeps_two_independent_lines(wins, expected):
    weights = probs(group(), {"u9":[1]*wins+[0]*(20-wins), "y10":[0]*12})
    assert weights["u9"] == expected
    assert sum(p for name,p in weights.items() if name.startswith("u")) == pytest.approx(.5)
    assert weights["y10"] == weights["y8"] == .25
    assert "bc" not in weights


def test_history_variance_not_hard_pfsp_and_no_duplicate_mass():
    g = group()
    book = {"u1":[1]*64, "u4":[0,1]*32, "u8":[0]*64}
    w = probs(g, book)
    assert w["u1"] == pytest.approx(w["u8"])
    assert w["u4"] > 10*w["u1"]
    assert sum(w.values()) == pytest.approx(1)
    lines = mx.make_lines([(snap(U, 9),"A")],[(snap(U,4),"A"),(snap(Y,8),"Y"),(snap(U,1),"bc")],"bc")
    assert probs(lines,{}) == {"A":1}
    with pytest.raises(ValueError):
        mx.make_lines([(snap(U,8),"same"),(snap(Y,8),"same")], [], "bc")
    with pytest.raises(ValueError):
        mx.make_lines([(snap("main_universal",8),"x")], [], "bc")


def test_worker_draws_enforce_probabilities_even_with_anchor_and_mirrors():
    draw, _=mx.probabilities(group(), {"y10":[1,1,1,0]})
    plan=_plan(mx_draw=draw, pool={"bc":[0,80]}, anchor_path="bc", bc_anchor_frac=.99, mirror_keep=.1,
               p1_char=18, pfsp_hard_frac=.7)
    stats=Counter(r['opp_path'] for r in _sample(
        {k: (18 if k[0]=="u" else 5) for k in draw[0]},plan,10000,seed=173))
    assert .23<stats["u9"]/10000<.27
    assert .48<stats["y10"]/10000<.52
    assert not stats["bc"] and not stats["y8"] and len(stats)==5


def test_record_latest_only_and_sliding_window_after_resume():
    lines = group()
    book = {}
    def episode(k, win=True, complete=True):
        return dict(opponent=k, win=win, complete=complete)
    amounts = mx.record(lines,book,[episode("u4")]*50+[episode("u9",False)]*4+
                        [episode("bc"),episode("u9",complete=False),episode("y10")])
    assert amounts[U]=={"latest":[0,4],"history":[50,50]}
    assert amounts[Y]=={"latest":[1,1],"history":[0,0]}
    assert set(book)=={"u4","u9","y10"}
    assert probs(lines,book)["u9"]==.25
    # An independent checkpoint round-trip, a fresh target and finally a full rolling window.
    resumed=json.loads(json.dumps(book))
    assert probs(lines,resumed)==probs(lines,book)
    mx.record(lines,resumed,[episode("u9")]*mx.WINDOW)
    assert len(resumed["u9"])==mx.WINDOW and probs(lines,resumed)["u9"]==.5
    after=mx.make_lines([(snap(U,10),"u10")],[(snap(U,9),"u9")],"bc")
    assert probs(after,resumed)=={"u10":.5,"u9":.5}


def test_ladder_keeps_early_rungs_but_never_crosses_generation_or_role():
    def pool(blocks):
        return {"entries":[dict(kind="main",owner=n,path=snap(n,b))
                           for n in (U,Y,"main_universal") for b in blocks] +
                [dict(kind="frozen_exploiter",owner=U,path=snap(U,2)),
                 dict(kind="main",owner=U,path=snap(U,99,0))]}
    earlier=L.mx_history([snap(U,9)],pool([1,4,8,9]))
    assert earlier==[snap(U,i) for i in (1,4,8)]
    new=L.mx_history([snap(U,14)],pool([9,11,12,14,15]),earlier,exclude=[snap(U,11)])
    assert new==[snap(U,i) for i in (1,4,9,12)]
    assert L.mx_history([snap(U,14)],None,new)==new
    assert L.mx_history([snap(U,15,2)],pool([1,4,8]),new)==[]
    assert L.mx_history([snap(U,9)],None,["../outside.pt",snap(Y,2),snap(U,0,0)])==[]


def test_sync_mirrors_pinned_files_only_to_mx(tmp_path,monkeypatch):
    st=L.Store(tmp_path/"st")
    st.write_json("targets.json",dict(main_exploiter_targets=[snap(U,9)],mx_history=[snap(U,b) for b in (1,4,8)]))
    calls=[]
    def fake(args,**kw):
        calls.append(args)
        return 0
    monkeypatch.setattr(subprocess,"call",fake)
    cfg=dict(placement={"main":[U],"mx":["mx_pressure"]},coordinator_host="coord")
    for host in ("main","mx"):
        calls.clear()
        L.sync_once(st.root,"gs://fake/lg",cfg,host)
        downloaded={a[-2] for a in calls if a[-2].endswith(".pt")}
        if host=="mx":
            assert downloaded=={"gs://fake/lg/"+snap(U,i) for i in (1,4,8,9)}
        else:
            assert not downloaded


def test_off_by_default_and_existing_overrides_do_not_harden_alpha(tmp_path,no_l4):
    st,cfg,lr,c=_pop(tmp_path,FakeRunner(_strength))
    mxlr=lr["mx_pressure"]
    plain=mxlr.args([], [snap(U,9)], 50)
    assert "--alpha-exploiter" not in plain
    for name in ("mx_pressure","mx_hybrid","mx_zoning","mx_special","mx_pressure2","lx_1","lx_2"):
        if name=="mx_pressure2":
            cfg["learners"].append(dict(L.learner_spec(cfg,"mx_pressure"),name=name))
            cfg["placement"]=dict(cfg["placement"], vm9=[name])
            st.write_json("config.json",cfg)
            lr[name]=L.Learner(st,name,tmp_path/"work",FakeRunner(_strength))
        actor=lr[name]
        actor.cfg["alpha_curriculum"]=True
        args=list(map(str,actor.args([], [snap(U,9)], 50, [snap(U,1)])))
        a=train_ppo.parser().parse_args(args)
        f=actor.work/"overrides.json"
        old=dict(kl_coef=.05,kl_final=.03,bc_anchor_frac=.15,entropy_coef=.0025,pfsp_hard_frac=0.)
        f.write_text(json.dumps(old))
        valid=train_ppo.apply_overrides(a)
        assert a.alpha_exploiter and a.entropy_coef==.0025 and "kl_coef" not in valid
        if name.startswith('mx_'):
            assert a.target==[str(st.path(snap(U,9)))] and a.mx_history==[str(st.path(snap(U,1)))]
            assert a.bc_anchor_frac==0
            assert (a.kl_coef,a.kl_final)==((.02,.01) if name=='mx_special' else (.025,.015))
        else:
            assert not a.mx_history and (a.kl_coef,a.kl_final)==(.03,.015) and a.pfsp_hard_frac==0
        assert json.loads(f.read_text())==old
    main=lr[U]
    main.cfg["alpha_curriculum"]=True
    assert "--alpha-exploiter" not in main.args([],[],50)


def test_missing_latest_waits_and_missing_history_degrades_to_latest(tmp_path,no_l4):
    runner=FakeRunner(_strength)
    st,cfg,lr,c=_pop(tmp_path,runner,alpha_curriculum=True)
    live=[snap(U,9),snap(Y,10)]
    st.write_json('targets.json',dict(main_exploiter_targets=live,mx_history=[snap(U,1)]))
    st.path(live[0]).parent.mkdir(parents=True)
    st.path(live[0]).write_bytes(b"u")
    assert lr["mx_pressure"].step()=="wait"
    st.path(live[1]).parent.mkdir(parents=True)
    st.path(live[1]).write_bytes(b"y")
    assert lr["mx_pressure"].step() is True
    assert '--mx-history' not in runner.calls[-1][1]
    st.path(snap(U,1)).write_bytes(b"old")
    assert lr["mx_pressure"].step() is True
    assert '--mx-history' in runner.calls[-1][1]


def test_history_never_enters_priority_or_formal_freeze_test(tmp_path, no_l4):
    st, cfg, lr, coord = _pop(tmp_path, FakeRunner(_strength), alpha_curriculum=True)
    actor=lr["mx_pressure"]
    actor.out.mkdir()
    metrics = actor.out/'metrics.jsonl'
    metrics.write_text(json.dumps(dict(global_steps=1,rounds_played=10,round_win_rate=1.,
        mx_bo3={U:dict(latest=[1,10],history=[100,100]),Y:dict(latest=[0,5],history=[50,50])}))+'\n')
    stats = actor.train_stats()
    assert stats["latest_bo3_games"]==15 and stats["latest_wr"]==1/15
    lr[U].step();lr[Y].step();coord.step()
    actor.step()
    assert coord.queue()[0][0]==coord.PRIORITY['main_exploiter']
    latest=st.read_json('targets.json')['main_exploiter_targets']
    actor_evt=next(e for e in coord.step() if e["event"]=="exploiter_check")
    assert actor_evt['targets']==latest


def test_early_stop_keeps_guards_but_does_not_lock_mx_to_strong_kl(tmp_path,no_l4):
    runner=FakeRunner(_strength,fail={'mx_pressure':[0,2]})
    st,cfg,lr,coord=_pop(tmp_path,runner,alpha_curriculum=True)
    lr[U].step();coord.step()
    mxlr=lr['mx_pressure']
    mxlr.step();mxlr.step()
    assert mxlr.s['restarts']==1 and not mxlr.s.get('hardened')
    assert 'kl_coef' not in json.loads((mxlr.work/'overrides.json').read_text())
    events=coord.step()
    assert any(e['event']=='exploiter_skipped' for e in events)
    assert not coord.s['frozen']


@pytest.mark.parametrize('mx_name,win', [('mx_pressure',True),('mx_zoning',False)])
def test_timeout_restarts_immediately_and_late_eval_does_not_reset_again(tmp_path,no_l4,mx_name,win):
    runner=FakeRunner(_strength)
    st,cfg,lr,coord=_pop(tmp_path,runner,alpha_curriculum=True,mx_max_blocks=2)
    lr[U].step();coord.step()
    a=lr[mx_name]
    a.step();a.step()
    assert a.s['restarts']==1 and a.s['block']==0
    assert a.s['milestones'][-1]['mx_timeout']
    # New trainer already started, but coordinator has not seen the capped candidate.
    a=L.Learner(st,mx_name,tmp_path/'work',runner)
    a.step()
    cmd=runner.calls[-1][1]
    assert cmd[cmd.index('--init-from')+1]==str(st.path(cfg['anchor_rel']))
    assert '--fresh' in cmd and cmd[cmd.index('--kl-anchor')+1]==str(st.path(cfg['anchor_rel']))
    assert coord.queue()[0][-1]['mx_timeout']
    ev=coord.step()
    assert any(e.get('timeout') for e in ev)
    assert bool(coord.s['frozen'])==win
    assert not st.read_json('control/'+mx_name+'.json',{})
    assert a.s['block']==1 and a.s['restarts']==1
    assert coord.queue()[0][-1]['path'].endswith('g0r1_b1.pt')


@pytest.mark.parametrize('prob,reset',[(0.,False),(1.,True)])
def test_lx_freeze_reset_or_continue(tmp_path,no_l4,prob,reset):
    runner=FakeRunner(_strength)
    st,cfg,lr,c=_pop(tmp_path,runner,alpha_curriculum=True,lx_reset_prob=prob)
    lr[U].step();c.step()
    a=lr['lx_1']
    a.step()
    ev=c.step()
    assert any(e['event']=='league_exploiter_frozen' for e in ev)
    assert bool(st.read_json('control/lx_1.json',{}).get('generation'))==reset
    a.step()
    cmd=runner.calls[-1][1]
    assert (cmd[cmd.index('--init-from')+1]==str(st.path(cfg['anchor_rel'])))==reset
    assert ('--fresh' in cmd)==reset
    assert cmd[cmd.index('--kl-anchor')+1]==str(st.path(cfg['anchor_rel']))
    assert a.s['generation']==int(reset) and a.s['block']==(1 if reset else 2)


def test_lx_default_reset_draw_is_repeatable_near_quarter(tmp_path,no_l4):
    st,_,_,c=_pop(tmp_path,FakeRunner(_strength),alpha_curriculum=True)
    c2=L.Coordinator(st,tmp_path/'work',FakeRunner(_strength))
    def draws(coord):
        return [coord._task_rng('lx_reset','lx_1',snap('lx_1',i)).random()<.25 for i in range(4000)]
    arr=draws(c)
    assert arr==draws(c2)
    assert .22<sum(arr)/len(arr)<.28


@pytest.mark.parametrize('cut', ['before_signal','after_signal'])
def test_lx_hard_stop_does_not_increment_twice(tmp_path,monkeypatch,no_l4,cut):
    world,factory=_queue_world(tmp_path,monkeypatch)
    st,_,lr,c=_pop(tmp_path,factory(),alpha_curriculum=True,lx_reset_prob=1.)
    world['store']=st
    st.write_json('control/evalq.json',dict(enabled=True,local=False,chunk=4,seed_chunk=8,window=8))
    lr[U].step();c.step()
    name='lx_1'
    lr[name].step()
    write=st.write_json
    def stop(rel,obj,*args,**kw):
        if rel=='control/lx_1.json' and obj['generation']==1:
            if cut=='after_signal':
                write(rel,obj,*args,**kw)
            raise _Killed()
        write(rel,obj,*args,**kw)
    with monkeypatch.context() as patch:
        patch.setattr(st,'write_json',stop)
        with pytest.raises(_Killed):
            c.step()
    played=world['played'].copy()
    for _ in range(2):
        c=L.Coordinator(st,tmp_path/'work',factory(),log=lambda s:None)
        c.reconcile();c.step()
        assert len(c.s['frozen'])==1
        assert c.s['generation'][name]==st.read_json('control/lx_1.json')['generation']==1
        assert world['played']==played


def test_bounded_legacy_book_bootstrap_is_idempotent(tmp_path):
    state = dict(updates=2)
    metrics = tmp_path/'metrics.jsonl'
    def row(u, win):
        return json.dumps(dict(update=u, episodes=[dict(complete=True, opponent='u9', win=win)]))+'\n'
    metrics.write_text(row(1,1) + row(2,1) + row(2,0) + row(3,1) + '{"incomplete":', encoding='utf8')
    assert mx.init_book(state,group(),metrics)=={'u9':[1,0]}
    metrics.write_text(row(2,1))
    assert mx.init_book(state,group(),metrics)=={'u9':[1,0]}
    assert mx.init_book({'updates':0},group(),metrics)=={}


def test_only_accepted_snapshots_can_be_pinned_on_adoption(tmp_path):
    st,_,_,coord=_pop(tmp_path,FakeRunner(_strength),alpha_curriculum=True)
    for b in [1,2,3,4,6,8,9,10]:
        f=st.path(snap(U,b))
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_bytes(b'x')
    st.write_json('eval/events.json',[dict(event='main_milestone',milestone=snap(U,1)),
                                      dict(event='main_unhealthy',milestone=snap(U,2)),
                                      dict(event='main_milestone',milestone=snap(U,3)),
                                      dict(event='main_milestone',milestone=snap(U,4))])
    coord.s['unhealthy']=[snap(U,3)]
    pool={'entries':[dict(kind='main',owner=U,path=snap(U,b)) for b in (6,8,9,10)]}
    coord._publish_targets(pool)
    meta=st.read_json('targets.json')
    assert meta['main_exploiter_targets']==[snap(U,10)]
    assert meta['mx_history']==[snap(U,b) for b in (1,4,6,8,9)]
    assert st.read_json('pool.json')==pool
    coord._publish_targets(pool)
    assert st.read_json('targets.json')['mx_history']==meta['mx_history']


def test_runtime_rejects_future_and_wrong_generation_history():
    h=[(snap(U,2,0),'g0'),(snap(U,11),'future'),(snap(U,8),'prev'),(snap(U,5,2),'g2')]
    lines=mx.make_lines([(snap(U,10),'current')],h,'anchor')
    assert probs(lines,{})=={'prev':.5,'current':.5}


def test_successful_mx_freeze_before_cap_resets_once(tmp_path, no_l4):
    runner=FakeRunner(_strength)
    st,_,lr,c=_pop(tmp_path,runner,alpha_curriculum=True)
    lr[U].step();c.step()
    a=lr['mx_pressure'];a.step()
    assert any(e['event']=='exploiter_frozen' for e in c.step())
    assert a.step() and a.s['generation']==1 and a.s['block']==1
    assert '--fresh' in runner.calls[-1][1]
    a.step()
    assert '--fresh' not in runner.calls[-1][1]
    assert a.s['block']==2
    assert a.s['restarts']==0
