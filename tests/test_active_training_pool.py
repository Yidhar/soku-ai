"""Active membership changes at a block boundary; historical PFSP counters survive."""
import pytest

from soku_ai.train_ppo import active_training_pool, record_episodes, freeze_input


@pytest.mark.parametrize('role', ['main', 'league_exploiter'])
def test_retirement_reactivation_and_hash_dedup(role, tmp_path):
    (tmp_path / 'run').mkdir()

    def frozen(name, payload):
        src = tmp_path / name
        src.write_bytes(payload)
        return freeze_input(src, tmp_path / 'run')

    anchor = frozen('anchor.pt', b'anchor')
    old = frozen('dropped.pt', b'old')
    keep = frozen('snapshot.pt', b'keep')
    alias = frozen('gen0-copy.pt', b'keep')
    assert keep == alias
    state = {'pool': {anchor: [1, 1], old: [2, 8], keep: [3, 5]},
             'pool_chars': {old: {'5': [2, 8]}, keep: {'5': [3, 5]}}}

    def select(items):
        return active_training_pool(state['pool'], items, is_v13=True, schedule='league', role=role)

    active = select([anchor, keep, alias])
    assert list(active) == [anchor, keep]
    record_episodes(state, [dict(complete=True, mode='selfplay', opponent=keep, win=True,
                                 opponent_char=5, p1_char=18)], False, per_char=True)
    assert active[keep] == [4, 6] and state['pool_chars'][keep]['5'] == [4, 6]
    assert select([anchor, old])[old] == [2, 8]
    assert state['pool_chars'][old]['5'] == [2, 8]
    assert list(select([anchor])) == [anchor]


@pytest.mark.parametrize('v13,schedule,role', [(False,'league','main'), (True,'league',None),
                                                (True,'exploiter','main_exploiter')])
def test_independent_runs_and_mx_keep_original_semantics(v13, schedule, role):
    history = {'anchor':[0,0], 'selfplay.pt':[1,2]}
    assert active_training_pool(history, ['anchor'], is_v13=v13, schedule=schedule, role=role) is history
