"""Exercise a rolling evaluation upgrade on the in-memory league, no external accounts or games."""
import pytest

from test_v13_league import L, _queue_world, _pop, _Killed, no_l4


def league(tmp_path, monkeypatch, **opts):
    world, runner = _queue_world(tmp_path, monkeypatch)
    st, cfg, learners, coord = _pop(tmp_path, runner())
    world['store'] = st
    st.write_json('control/evalq.json', dict(enabled=True, local=False, **opts))
    coord.poll_s = 0
    return world, runner, st, learners, coord


def test_pick_up_eight_game_registry_after_upgrade_and_new_snapshot(tmp_path, monkeypatch, no_l4):
    world, runner, st, learners, coord = league(tmp_path, monkeypatch, chunk=8)
    learners['main_utsuho'].step()
    world['kill_at'] = 2
    with pytest.raises(_Killed):
        coord.step()
    before = st.read_json('coordinator.json')
    assert world['played'] and before['batches']
    # Simulate the deployed v2 registry without a persisted plan or chunk fields.
    before.pop('admitted', None)
    for r in before['batches'].values():
        r.pop('chunk', None)
        r.pop('seed_chunk', None)
    st.write_json('coordinator.json',before)
    old = {r['batch'] for r in before['batches'].values()}
    learners['main_utsuho'].step()
    st.write_json('control/evalq.json',dict(enabled=True,local=False,chunk=4,seed_chunk=8))
    new = L.Coordinator(st,tmp_path/'work',runner(),log=lambda s:None)
    events = new.step()
    assert events[0]['milestone'].endswith('_b1.pt')
    assert {batch for batch,_ in world['played']}==old
    assert len(set(world['played']))==len(world['played'])
    assert new.step()[0]['milestone'].endswith('_b2.pt')


def test_live_main_joins_lx_before_the_next_pass(tmp_path, monkeypatch, no_l4):
    world, _, st, learners, coord = league(tmp_path, monkeypatch, chunk=4, seed_chunk=8, main_refresh_s=.000001)
    learners['lx_1'].step()
    orig = coord.runner.tick
    overlap = []
    def tick(batches):
        if not world['ticks']:
            learners['main_youmu'].step()
            learners['main_youmu'].step()
        if len(batches)>1:
            overlap.append([b.batch[:2] for b in batches])
        orig(batches)
    coord.runner.tick=tick
    events=coord.step()
    assert any('p0' in batch and 'p3' in batch for batch in overlap)
    assert [e['milestone'] for e in events if e['event']=='main_milestone']==['snapshots/main_youmu/g0r0_b2.pt']
    assert not coord.queue()
    assert not coord.s.get('admitted')


def test_resume_after_live_insert_keeps_old_work_and_order(tmp_path,monkeypatch,no_l4):
    world, runner, st, learners, coord = league(tmp_path, monkeypatch, chunk=4, main_refresh_s=.000001)
    learners['lx_2'].step()
    orig = coord.runner.tick
    def tick(batches):
        if not world['ticks']:
            learners['main_utsuho'].step()
        orig(batches)
    coord.runner.tick=tick
    world['kill_at']=3
    with pytest.raises(_Killed):
        coord.step()
    assert [n for n,m in st.read_json('coordinator.json')['admitted']]==['lx_2','main_utsuho']
    learners['lx_2'].step()
    new=L.Coordinator(st,tmp_path/'work',runner(),log=lambda s:None)
    ev=new.step()
    assert any(e.get('milestone','').endswith('lx_2/g0r0_b1.pt') for e in ev)
    assert len(world['played'])==len(set(world['played']))
    assert new.queue()[0][4]['path'].endswith('lx_2/g0r0_b2.pt')


def test_frozen_file_exists_on_remote_before_referencing_jobs(tmp_path,monkeypatch,no_l4):
    world, _, st, learners, coord = league(tmp_path, monkeypatch, chunk=4)
    rel='frozen/mx_special_g2r0_b2.pt'
    st.path(rel).parent.mkdir(parents=True,exist_ok=True)
    st.path(rel).write_bytes(b'new frozen checkpoint')
    q=coord.runner
    ckpt=st.path('snapshots/actor.pt')
    job=[0,'neural',5,str(st.path(rel)),{'p1_char':18}]
    b=q.submit(ckpt,[job],item='test')
    assert world['g'].size('league/'+rel)==len(b'new frozen checkpoint')
    assert b.payload[0]['jobs'][0][3]=='league:'+rel
    b.drop()
