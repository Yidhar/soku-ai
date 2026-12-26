"""Expert blocks: the same recording read through a block and through the local cache must give the same training file."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"scripts")]
V = pytest.importorskip("v15_feature_probe")
from soku_ai import bc_data_v15 as B, blocks_v15 as BL  # noqa: E402

SHARDS, EXT = Path("D:/thsoku/soku-ai/data/shards_v3"), Path("D:/thsoku/soku-ai/data/ext_corpus_v2")


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("block")
    k, side = V.pick(1, 41, (5,))[0]
    stem = V.cache().shards[k]["stem"]
    if not (SHARDS/f"{stem}.npz").exists() or not (EXT/f"{stem}.npz").exists():
        pytest.skip("source recordings are not on this machine")
    for sub, src in (("shards", SHARDS), ("ext", EXT)):
        (d/sub).mkdir()
        shutil.copy(src/f"{stem}.npz", d/sub)
    subprocess.run([sys.executable, "-B", str(ROOT/"scripts"/"build_cache_blocks.py"), "--shards", str(d/"shards"), "--ext", str(d/"ext"),
                    "--out", str(d/"out"), "--prefix", "t", "--workers", "1"], check=True, capture_output=True)
    return next((d/"out").glob("*/block.json")).parent, k, side, stem


def test_a_block_gives_back_the_recorded_packets(made):
    root, k, _, stem = made
    block, rows = BL.matches(root)
    a, b = V.open_match(k), BL.BlockReplay(block, stem)
    assert [m["stem"] for m in rows] == [stem] and a.n == b.n
    for i in (*range(0, a.n, 3), a.n-1, 0):                            # also backwards, across decoded batches
        assert a.packet(i)[:2] == b.packet(i)


def test_a_training_file_is_the_same_from_a_block_and_from_the_cache(made, tmp_path):
    root, k, side, stem = made
    (tmp_path/"block").mkdir()
    (tmp_path/"cache").mkdir()
    one = B._job((("block", str(root)), stem, stem, side, str(tmp_path/"block")))
    src = next(q for q in B._local(V.CACHE, EXT) if q[1] == k)
    two = B._job((src[0], k, src[2], side, str(tmp_path/"cache")))
    assert "error" not in one and "error" not in two, (one, two)
    assert (one["match"], one["rows"], one["sup"], one["delay"]) == (two["match"], two["rows"], two["sup"], two["delay"])
    x, y = np.load(tmp_path/"block"/one["file"]), np.load(tmp_path/"cache"/two["file"])
    assert set(x.files) == set(y.files) and all(np.array_equal(x[n], y[n]) for n in y.files)


def test_holding_out_goes_by_player_and_does_not_depend_on_who_is_named_first():
    rng = np.random.default_rng(0)
    pairs = rng.integers(1, 3000, (4000, 2)).tolist()
    held = [B.held_out(f"m{i}", p) for i, p in enumerate(pairs)]
    assert held == [B.held_out("another", p[::-1]) for p in pairs]     # the match name plays no part once players are known
    checked = {q for p, h in zip(pairs, held) if not h for q in p}     # players seen in training
    alone = [q for q in range(1, 3000) if B.held_out("x", (q,))]
    assert not checked & set(alone) and 30 < len(alone) < 90
    assert B.held_out("m1", (0, 0)) == B.held_out("m1") and .03 < np.mean([B.held_out(f"m{i}") for i in range(4000)]) < .07


def test_both_seats_and_both_tools_agree_on_what_is_held_out():
    """The generator's --held-out and the trainer's split must name the same matches."""
    head = Path("D:/thsoku/v15-data/bc1/seats.jsonl")
    if not head.exists():
        pytest.skip("no generated data here")
    from soku_ai import bc_v15 as BC
    rows = [json.loads(q) for q in head.read_text(encoding="utf-8").splitlines()]
    want = {q["file"] for q in rows if "error" not in q and B.held_out(q["match"], (q.get("pid"), q.get("foe_pid")))}
    train, val = BC.seats(head.parent)
    assert {q["file"] for q in val} == want and not want & {q["file"] for q in train}


def test_a_killed_generator_loses_nothing(tmp_path):
    """Listed and complete: kept. Written but not listed, failed, or half a line: made again."""
    names = ["a", "b", "c", "d"]
    seats = [(("block", "x"), n, n, 0, str(tmp_path)) for n in names]
    assert B._missing(tmp_path, seats) == seats
    for n in names:
        (tmp_path/f"{n}-0.npz").write_bytes(b"")
    log = tmp_path/"seats.jsonl"
    log.write_text(json.dumps({"file": "a-0.npz"})+"\n"+json.dumps({"file": "c-0.npz", "error": "x"})+"\n"+'{"file": "d-0', encoding="utf-8")
    assert [q[1] for q in B._missing(tmp_path, seats)] == ["b", "c", "d"]
    assert [json.loads(q)["file"] for q in log.read_text(encoding="utf-8").splitlines()] == ["a-0.npz", "c-0.npz"]


def test_training_reads_several_generated_directories(tmp_path):
    from soku_ai import bc_v15 as BC
    for d, n in (("one", "m1"), ("two", "m2"), ("two", "m3")):
        (tmp_path/d).mkdir(exist_ok=True)
        with open(tmp_path/d/"seats.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(file=f"{n}-0.npz", match=n, char=5))+"\n")
    got = [q for part in BC.seats(tmp_path) for q in part]
    assert {Path(q["path"]) for q in got} == {tmp_path/"one"/"m1-0.npz", tmp_path/"two"/"m2-0.npz", tmp_path/"two"/"m3-0.npz"}
    assert len(BC.seats(tmp_path/"two")[0]+BC.seats(tmp_path/"two")[1]) == 2
    with pytest.raises(FileNotFoundError):
        BC.seats(tmp_path/"three")
