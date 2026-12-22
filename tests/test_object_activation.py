"""Object-table equivalence and an isolated V14 reader with legacy policy imports forbidden."""
import hashlib
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np

from soku_ai import object_activation as shared


def _sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def test_unchanged_dense_vocabulary_and_system_cards():
    from soku_ai import tables_v14 as tables
    keys = shared.OBJ_ACT_KEYS
    ids = shared.OBJ_ACT_IDS
    assert len(keys) == 889 and shared.OBJ_ACT_VOCAB == 890
    assert _sha(np.stack([keys, ids], 1).astype("<i8")) == (
        "5971b08aba60176851ba3b2fbde18edb087fbfe48ea9aaf21893767bc55fb1c4")
    chars, actions = np.divmod(keys, 65536)
    np.testing.assert_array_equal(shared.obj_action_ids(chars, actions), ids)
    np.testing.assert_array_equal(tables.obj_act_index(chars, actions), ids)
    assert all(tables.obj_act_row(int(c), int(a)) == i for c, a, i in zip(chars, actions, ids))
    np.testing.assert_array_equal(tables.obj_act_index([0, 19, 3], [1016, 1020, 65535]), [890, 891, 0])
    assert shared.obj_action_id(3, 65535) == 0


def test_frozen_numeric_oracle_for_all_activation_keys():
    # Hashes measured before extraction, not computed by comparing two aliases.
    t = shared.activation_table()
    assert len(t.keys) == 493 and t.global_p_hit == .157215
    assert _sha(np.stack([t.keys, t.p_hit, t.p50, t.p90, t.countdown], 1).astype("<f8")) == (
        "8374a7545abf7c513abc95a8512e9fc3fff54306a50dd2e756825961e2f1cd24")
    keys = np.r_[t.keys, -65536, 0, 65535, 20 << 16]
    matched = np.repeat([False, True], 7 * len(keys))
    chars, actions = np.divmod(np.tile(keys, 14), 65536)
    frames = np.tile(np.repeat([0, 1, 7, 19, 60, 119, 999], len(keys)), 2)
    out = shared.object_activation(matched, chars, actions, frames, np.zeros(len(matched), int))
    assert out.dtype == np.float32 and out.shape == (6958, 3)
    assert _sha(out.astype("<f4")) == "cc3059ae00637ad0ac73e6f48d4d88f95e54955da514c7524c949138f6442234"
    assert _sha(out.astype("<f2")) == "cd5994dbb9087dd72ccfc19f293439d23267e3362a08595b1981c9df8587c9ec"
    assert shared.object_activation([], [], [], [], []).shape == (0, 3)


def test_original_module_reexports_the_same_code_and_singleton():
    from soku_ai import model_v12 as old
    for name in ("OBJ_ACT_KEYS", "OBJ_ACT_IDS", "OBJ_RAW_COLS", "OBJ_BASE_RAW_COLS", "OBJ_GEO_RAW_COLS",
                 "NO_GEO_RAW", "NO_OBJ_RAW", "ActivationTable", "obj_action_ids", "obj_action_id",
                 "activation_table", "load_activation_table", "object_activation"):
        assert getattr(old, name) is getattr(shared, name)
    assert old.activation_table() is shared.activation_table()
    assert len(shared.OBJ_RAW_COLS) == len(shared.NO_OBJ_RAW) == 17


def test_no_legacy_policy_on_live_cache_or_vocab_paths():
    root = Path(__file__).resolve().parents[1]
    script = r"""
        import importlib.abc, runpy, sys
        from pathlib import Path
        root = Path(sys.argv[1])
        sys.path.insert(0, str(root / "python"))
        class RejectLegacy(importlib.abc.MetaPathFinder):
            def find_spec(self, name, *args):
                if name in ("soku_ai.model_v12", "soku_ai.wire_cache_v12"):
                    raise AssertionError("V14 attempted to import " + name)
        sys.meta_path.insert(0, RejectLegacy())
        from soku_ai import object_activation as shared, tables_v14 as tables
        assert "torch" not in sys.modules
        assert tables.obj_act_row(10,847) == tables.obj_act_index([10], [847])[0] == 446
        from soku_ai import protocol as w, assemble_v14 as a
        from soku_ai.live_v14 import LiveV14
        from soku_ai.object_triggers import FC_DIM
        import numpy as np
        f = w.Frame(1,21,(w.Fighter(character=6,x=300),w.Fighter(character=10,x=670,face=-1)),
                    match_state=2,displayed_weather=21)
        e = w.Ext(1,1,flags=w.EXT_V14|w.EXT_OBJ_V2|w.EXT_OBJ_V3,v14=(w.ExtPlayerV14(),w.ExtPlayerV14()),
                  objects=((),(w.ExtObject(active=1,image=700,action=847,frame=8,frame_flags=2,collision_limit=1),)),
                  object_totals=(0,1))
        v = LiveV14()
        v.push(f,e)
        assert int(v.features(0)["obj_e_mask"].sum()) == 1
        data = {k: np.array([getattr(e.objects[1][0], k)]) for k in
                ("action","image","frame","frame_flags","attack_flags","n_hurt")}
        _, act, _ = a._object_knowledge_v14(data, np.zeros((1,10),np.int64), np.array([10]),
                           np.array([0]),np.array([1]),np.zeros((1,2,FC_DIM),np.int64),
                           np.zeros((1,2,2)),np.zeros((1,4)))
        np.testing.assert_array_equal(act, shared.object_activation([1],[10],[847],[8],[0]))
        ns = runpy.run_path(str(root / "scripts/build_v14_stores.py"))
        assert ns["object_activation"] is shared.object_activation
    """
    subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(script), str(root)], check=True)
