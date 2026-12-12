"""Resident evaluator prefetch and local telemetry. No game, network, or clock sleeps."""
import json
import queue
import threading
import time

import pytest

from soku_ai import evalq
from soku_ai.eval_service import ChunkRunner, GameService, PERF_GAME_LIMIT
from test_evalq import FakeGCS


def service(slots):
    # Exercise GameService's real submit and poll protocol without starting workers.
    svc = GameService.__new__(GameService)
    svc.slots, svc.procs = slots, []
    svc.inq, svc.outq = queue.Queue(), queue.Queue()
    svc.started, svc.submitted, svc._submitted_at = {}, set(), {}
    svc.cancelled = [0] * (slots * 2)
    return svc


def publish(n, chunks=1):
    q = evalq.Queue(FakeGCS(), "q", "local")
    for c in range(chunks):
        jobs = [[c * n + i, "neural", 5, "league:best.pt", {}] for i in range(n)]
        q.publish_chunk("B", c, dict(jobs=jobs, seed=123 + c, ckpt="league:cand.pt"))
    return q


@pytest.mark.parametrize("capacity,expected", [(None, 4), (2, 2), (6, 6), (3, 4)])
def test_whole_chunk_refill_threshold_and_seed(capacity, expected):
    q, svc = publish(2, chunks=5), service(4)
    runner = ChunkRunner(q, svc, str, capacity=capacity)
    assert runner.tick() and not runner.tick()
    assert runner.capacity == (4 if capacity is None else capacity)
    assert svc.backlog == expected
    for _ in range(expected):
        tid, task = svc.inq.get_nowait()
        assert task["job"][0] == tid and task["seed"] == 123 + tid // 2


def test_poll_timings_are_per_chunk_and_do_not_change_results(tmp_path):
    q, svc = publish(2), service(2)
    events, stats = [], tmp_path / "stats.jsonl"
    runner = ChunkRunner(q, svc, lambda ref: ref.split(":")[1], say=lambda **e: events.append(e), stats_file=stats)
    runner.tick()
    # Out of order completion in separate polls. Queue time excludes runtime, runtime excludes poll delay.
    for i in (1, 0):
        row = dict(index=i, target="best.pt", score=[2, i], frames=100 + i)
        svc._submitted_at[i] = 10.0
        svc.outq.put(("start", i, 77))
        svc.outq.put(("done", i, True, row, 9 + i, 10.25 + i, 13.25 + 2 * i))
        runner.tick(claim=False)
    assert svc.poll() == [] and not svc.last_timings and not svc._submitted_at
    assert runner.games_done == 2
    assert q.results("B")[0]["rows"] == [
        dict(index=i, target="league:best.pt", score=[2, i], frames=100 + i) for i in range(2)]
    assert [e["event"] for e in events] == ["chunk_start", "chunk_done"]
    perf = events[-1]["perf"]
    assert json.loads(stats.read_text())["perf"] == perf
    assert perf == dict(planned=2, frames=201, rounds=5, max_queue_s=1.25, max_run_s=4.0, omitted=0,
                        games=[dict(k=i, index=i, worker=9 + i, queue_s=.25 + i, run_s=3.0 + i,
                                    frames=100 + i, score=[2, i], rounds=2 + i) for i in range(2)])


def test_withdrawn_games_keep_local_timings_but_not_throughput(tmp_path):
    q, svc = publish(2), service(2)
    events, stats = [], tmp_path / "stats.jsonl"
    runner = ChunkRunner(q, svc, str, say=lambda **e: events.append(e), stats_file=stats)
    runner.tick()
    q.withdraw("B", 0)
    runner.tick()
    assert svc.cancelled[:2] == [1, 2]
    svc._submitted_at.update({0: 1.0, 1: 1.0})
    svc.outq.put(("done", 0, True, dict(index=0, score=[1, 2], frames=480), 3, 1.05, 8.05))
    svc.outq.put(("done", 1, False, "cancelled", 3, 8.1, None))
    runner.tick()
    e = events[-1]
    assert e["event"] == "chunk_withdrawn" and e["games"] == 1 and e["seconds"] >= 0
    assert e["perf"]["planned"] == 2 and e["perf"]["frames"] == 480 and e["perf"]["rounds"] == 3
    assert e["perf"]["games"][1]["run_s"] is None and e["perf"]["max_queue_s"] == 7.1
    assert runner.idle() and runner.games_done == 0 and not q.results("B") and not stats.exists()


def test_legacy_results_without_timing_and_bounded_details():
    n = PERF_GAME_LIMIT + 2
    q, svc = publish(n), service(n)
    events = []
    runner = ChunkRunner(q, svc, str, say=lambda **e: events.append(e))
    runner.tick()
    for i in range(n):
        svc.outq.put(("done", i, True, dict(index=i, score=[2, 0])))
    runner.tick(claim=False)
    perf = events[-1]["perf"]
    assert len(perf["games"]) == PERF_GAME_LIMIT and perf["omitted"] == 2
    assert perf["max_run_s"] is None and perf["max_queue_s"] is None
    assert perf["rounds"] == n * 2 and len(q.results("B")[0]["rows"]) == n


def test_withdrawal_before_poll_discards_even_an_already_finished_game():
    q, svc = publish(1), service(1)
    runner = ChunkRunner(q, svc, str)
    runner.tick()
    svc.outq.put(("done", 0, True, dict(index=0, score=[2, 1], frames=500)))
    q.withdraw("B", 0)
    runner.tick()
    assert runner.idle() and runner.games_done == 0 and not q.results("B") and not runner.fails


def test_inflight_withdrawal_keeps_hub_peer_and_reuses_the_same_worker(tmp_path, monkeypatch):
    """Use _serve's real two-thread Hub and recorded frames. Explicit barriers avoid timing assumptions."""
    import test_eval_fast as tf
    from soku_ai import eval_fast, eval_service, evaluation

    tf._need()
    ckpt, rival = tf._ckpts(tmp_path)
    entered = [threading.Event() for _ in range(3)]
    resume = [threading.Event() for _ in range(3)]
    closed, hubs = [], []

    class TrackHub(eval_fast.HubDecider):
        def __init__(self, **kw):
            super().__init__(**kw)
            hubs.append(self)

    class Env(tf.FakeV13Env):
        def step(self, cmd):
            result = super().step(cmd)
            if self.i == 2:
                game = self.kw["difficulty"]
                entered[game].set()
                assert resume[game].wait(60)
            return result

        def close(self):
            closed.append((self.kw["difficulty"], self.kw["worker"], len(self.sent), hubs[0].running, self.sent))
            super().close()

    monkeypatch.setattr(eval_fast, "HubDecider", TrackHub)
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", Env)
    q, svc = evalq.Queue(FakeGCS(), "q", "local"), service(2)
    events = []
    runner = ChunkRunner(q, svc, str, say=lambda **e: events.append(e))
    jobs = [[i, "neural", 5, rival, dict(p1_char=18, target_char=5, difficulty=i)] for i in range(3)]

    def start(i):
        q.publish_chunk("B", i, dict(jobs=[jobs[i]], ckpt=ckpt, seed=77))
        assert runner.tick()

    def wait_for(predicate):
        stop = time.monotonic() + 60
        while not predicate():
            assert time.monotonic() < stop, events
            runner.tick(claim=False)
            time.sleep(0.01)

    # Run the actual worker entry point in this test process so the two game threads share
    # barriers with the test. No native game, external queue or extra worker process involved.
    worker = threading.Thread(target=eval_service._serve, daemon=True,
                              args=(svc.inq, svc.outq, [60, 61], dict(below_normal=False), svc.cancelled))
    worker.start()
    try:
        start(0)
        start(1)
        assert entered[0].wait(60) and entered[1].wait(60)
        q.withdraw("B", 0)
        runner.tick(claim=False)
        resume[0].set()
        wait_for(lambda: any(e["event"] == "chunk_withdrawn" for e in events))
        # close ran at a frame boundary, unregistered from the Hub while the peer stayed alive.
        assert len(closed) == 1 and closed[0][0] == 0 and closed[0][2:4] == (2, 1)
        assert not q.results("B") and not runner.fails and runner.games_done == 0
        assert events[-1]["perf"]["games"][0]["run_s"] is not None
        start(2)                                      # only the withdrawn worker is free
        assert entered[2].wait(60)
        resume[1].set()
        resume[2].set()
        wait_for(runner.idle)
    finally:
        for gate in resume:
            gate.set()
        svc.inq.put(None)
        svc.inq.put(None)
        worker.join(30)
    assert not worker.is_alive() and len(hubs) == 1 and hubs[0].running == 0 and not hubs[0].pending
    assert len(closed) == 3 and not svc.started and not svc.submitted
    by_game = {c[0]: c for c in closed}
    assert by_game[0][1] == by_game[2][1] != by_game[1][1]
    assert sorted(q.results("B")) == [1, 2] and runner.games_done == 2 and not runner.fails
    # No lost or additional action draws: both surviving BO3s agree frame for frame with
    # independent fused evaluation using their original seed and index.
    for i in (1, 2):
        evaluation.eval_worker_jobs(ckpt, 0, [jobs[i]], 3, False, False, 77, v13_infer="fused")
        assert by_game[i][4] == closed[-1][4]
