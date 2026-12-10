import importlib.util,json
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location("prepare",Path(__file__).resolve().parents[1]/"scripts/prepare_runtime.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def test_isolation_copy_only(tmp_path):
    src=tmp_path/"source";src.mkdir();(src/"modules").mkdir()
    cfg='{"modules":{"old.dll":{"enabled":true}}}'
    (src/"ModLoaderSettings.json").write_text(cfg)
    (src/"SWRSToys.ini").write_text("original")
    data=src/"score.dat";data.write_bytes(b"score")
    # Use the actual built DLL, not an ersatz binary.
    dll=mod.ROOT/"build/native/soku_bridge.dll";ini=mod.ROOT/"cpp/soku_bridge/soku_bridge.ini"
    dst=tmp_path/"runtime";mod.prepare(src,dst,dll,ini)
    assert (dst/".soku-isolated").exists()
    (dst/"score.dat").write_bytes(b"changed");assert data.read_bytes()==b"score"
    assert (src/"ModLoaderSettings.json").read_text()==cfg and (src/"SWRSToys.ini").read_text()=="original"
    assert not json.loads((dst/"ModLoaderSettings.json").read_text())["modules"]["old.dll"]["enabled"]
    for target in (src,src/"child",dst):
        with pytest.raises(ValueError):mod.prepare(src,target,dll,ini)
