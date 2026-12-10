from pathlib import Path
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from prepare_headless import checked,tree,MARKER
from soku_ai.train_bc import windows

def test_ram_com_abi():
    exe=ROOT/"build/native/null_fixture.exe"
    assert "stateblock OK" in subprocess.check_output([exe],cwd=exe.parent,text=True)

def test_worker_tree_guard(tmp_path):
    for index in (-1,64):
        with pytest.raises(ValueError):tree(index)
    assert tree(0)!=tree(1)
    root=tmp_path/"worker";root.mkdir()
    (root/MARKER).write_bytes(b"soku-headless v1\n")
    file=root/"test";file.touch()
    assert checked(root,file)==file
    with pytest.raises(ValueError):checked(root,tmp_path)
    (root/MARKER).write_bytes(b"wrong")
    with pytest.raises(ValueError):checked(root,file)

def test_stratified_clips():
    spans=windows(10000,768,32,123)
    assert spans==windows(10000,768,32,123)
    assert spans!=windows(10000,768,32,456)
    assert sum(b-a for a,b in spans)==768
    assert all(0<=a<b<=10000 for a,b in spans)
    assert all(b<=c for (_,b),(c,_) in zip(spans,spans[1:]))
    assert windows(10,768,32,123)==[(0,10)]
