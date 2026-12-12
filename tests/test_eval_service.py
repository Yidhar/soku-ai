"""Resident evaluator (soku_ai.eval_service): worker processes x game threads play the games of chunks claimed from
the shared queue (fake game env injected into the worker processes); rows equal what eval_worker_jobs gives
in-process for the same chunk seeds (same games); a chunk withdrawn before it is claimed is never played; a failing
chunk is given back and, after max_fail failures, reported to the coordinator as an error result."""
import json
import time

from soku_ai import evalq, evaluation
from soku_ai.eval_service import ChunkRunner, GameService

import test_eval_fast as TF
from test_evalq import FakeGCS


def test_resident_service_plays_claimed_chunks(tmp_path, monkeypatch):
    TF._need()
    p1, p2 = TF._ckpts(tmp_path)
    g = FakeGCS()
    pub = evalq.Queue(g, "league/evalq2", "coord")
    jobs = [[i, "neural", 5, "league:best.pt", dict(p1_char=18, target_char=5, p1_k=2 * (i % 2), p2_k=2 * (i % 2),
                                                     tag="h2h")] for i in range(6)]
    chunks = [dict(ckpt="league:cand.pt", jobs=c, script_com=False, difficulty=3, seed=100 + k, local_only=False,
                   infer="hub", v=2) for k, c in enumerate(evalq.chunk_jobs(jobs, 3))]
    batch = evalq.new_batch_id(0)
    pub.publish(batch, chunks)
    pub.publish_chunk(batch, 2, dict(chunks[0], ckpt="league:missing.pt"))     # cannot be played
    pub.publish_chunk(batch, 3, dict(chunks[0]))
    pub.withdraw(batch, 3)                                                    # withdrawn before any claim
    files = {"league:cand.pt": p1, "league:best.pt": p2, "league:missing.pt": str(tmp_path / "missing.pt")}
    svc = GameService([60, 61, 62, 63], threads=2, infer="hub", patch_env="test_eval_fast:FakeV13Env")
    log = []
    try:
        runner = ChunkRunner(evalq.Queue(g, "league/evalq2", "ws"), svc, lambda e: files.get(e, e), max_fail=1,
                             say=lambda **kw: log.append(kw))
        t0 = time.time()
        while time.time() - t0 < 300:
            runner.tick()
            if len(pub.results(batch)) == 3 and runner.idle():
                break
            time.sleep(0.5)
        assert svc.alive() == 2
    finally:
        svc.close()
    res = pub.results(batch)
    assert sorted(res) == [0, 1, 2]
    assert res[2]["error"] and res[2]["rows"] == []
    assert not any(e.get("chunk", "").endswith("0003.json") for e in log)
    rows = res[0]["rows"] + res[1]["rows"]
    assert [x["index"] for x in rows] == list(range(6)) and all(x["target"] == "league:best.pt" for x in rows)
    assert {x["infer"] for x in rows} == {"hub"}
    # the same games as eval_worker_jobs in this process (frozen batch-1 decisions, same chunk seeds)
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", TF.FakeV13Env)
    for k, ch in enumerate(chunks):
        ref = evaluation.eval_worker_jobs(p1, 0, [tuple([*j[:3], p2, *j[4:]]) for j in ch["jobs"]], 3, False, False,
                                          ch["seed"], v13_infer="fused")
        for (a, _, _), b in zip(ref, res[k]["rows"]):
            for key in ("index", "score", "frames", "hold_hist", "p1_k", "p2_k", "tag", "p1_char", "opponent"):
                assert json.loads(json.dumps(a[key])) == b[key], (k, key)      # rows travel as JSON
