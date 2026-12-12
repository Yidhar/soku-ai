"""evalq transport (2026-12-12 workstation fix): keep-alive connections (one TLS / CONNECT per thread, not per call),
through an HTTP proxy tunnel, short timeouts with fast retries, a cancel Event that ends a stalled call at once,
idempotent claim / renew when a conditional write landed but its answer was lost; ChunkRunner background mode keeps
the caller's loop free of network calls and renews leases at lease / 3.
A local fake GCS JSON API server (HTTP/1.1) and a CONNECT proxy stand in for storage.googleapis.com and 127.0.0.1:7890."""
import json
import select
import socket
import socketserver
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from soku_ai import evalq
from soku_ai.eval_service import ChunkRunner


class FakeAPI:
    def __init__(self):
        self.o, self.n = {}, 0
        self.lock = threading.Lock()
        self.connections = 0
        self.requests = 0
        self.faults = []                  # per request: None | "stall" | "503" | "drop_after_apply"

    def start(self):
        api = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                with api.lock:
                    api.connections += 1

            def log_message(self, *a):
                pass

            def _send(self, code, body=b"", headers=()):
                self.send_response(code)
                for k, v in headers:
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _fault(self):
                with api.lock:
                    api.requests += 1
                    return api.faults.pop(0) if api.faults else None

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                f = self._fault()
                if f == "stall":
                    time.sleep(2.0)
                if f == "503":
                    return self._send(503, b"busy")
                q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))
                name = q["name"]
                with api.lock:
                    cur = api.o.get(name)
                    if "ifGenerationMatch" in q and (cur[1] if cur else 0) != int(q["ifGenerationMatch"]):
                        return self._send(412)
                    api.n += 1
                    api.o[name] = (body, api.n)
                    gen = api.n
                if f == "drop_after_apply":               # the write landed, the answer is lost
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                self._send(200, json.dumps(dict(generation=str(gen))).encode())

            def do_GET(self):
                f = self._fault()
                if f == "stall":
                    time.sleep(2.0)
                if f == "503":
                    return self._send(503, b"busy")
                u = urllib.parse.urlsplit(self.path)
                q = dict(urllib.parse.parse_qsl(u.query))
                parts = u.path.split("/o/", 1)
                if len(parts) == 1:                            # list, 3 per page
                    with api.lock:
                        names = sorted(k for k in api.o if k.startswith(q.get("prefix", "")))
                    i = int(q.get("pageToken", 0))
                    d = dict(items=[dict(name=n) for n in names[i:i + 3]])
                    if i + 3 < len(names):
                        d["nextPageToken"] = str(i + 3)
                    return self._send(200, json.dumps(d).encode())
                name = urllib.parse.unquote(parts[1])
                with api.lock:
                    cur = api.o.get(name)
                if cur is None:
                    return self._send(404)
                if q.get("alt") == "media":
                    return self._send(200, cur[0], [("x-goog-generation", str(cur[1]))])
                self._send(200, json.dumps(dict(generation=str(cur[1]), size=str(len(cur[0])))).encode())

            def do_DELETE(self):
                self._fault()
                name = urllib.parse.unquote(self.path.split("/o/", 1)[1])
                with api.lock:
                    api.o.pop(name, None)
                self._send(204)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.srv.server_address[1]}"


class Proxy:
    """HTTP CONNECT tunnel; counts tunnels."""

    def __init__(self):
        self.tunnels = 0
        proxy = self

        class H(socketserver.BaseRequestHandler):
            def handle(self):
                c = self.request
                head = b""
                while b"\r\n\r\n" not in head:
                    head += c.recv(4096)
                host, port = head.split(b" ")[1].decode().split(":")
                up = socket.create_connection((host, int(port)))
                proxy.tunnels += 1
                c.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                socks = [c, up]
                while True:
                    r, _, _ = select.select(socks, [], [], 5)
                    if not r:
                        continue
                    for s in r:
                        data = s.recv(65536)
                        if not data:
                            return
                        (up if s is c else c).sendall(data)

        class S(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.srv = S(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"


def _gcs(base, **kw):
    g = evalq.GCS("b", api=base, **kw)
    g.token = lambda: "tok"
    return g


def test_keep_alive_through_a_proxy_tunnel_and_pagination():
    api, px = FakeAPI(), Proxy()
    base = api.start()
    g = _gcs(base, proxy=px.url)
    for i in range(8):
        assert g.put_json(f"p/jobs/B/{i:04d}.json", dict(i=i), if_generation=0)
    assert g.put_json("p/jobs/B/0000.json", {}, if_generation=0) is None          # 412: an answer, not an error
    assert len(g.list("p/jobs/")) == 8                                             # 3 pages
    d, gen = g.get_json("p/jobs/B/0003.json")
    assert d == dict(i=3) and gen == api.o["p/jobs/B/0003.json"][1]
    assert g.get_json("p/jobs/B/0099.json") == (None, None) and g.size("p/jobs/B/0001.json") == len(b'{"i": 1}')
    g.delete("p/jobs/B/0001.json")
    assert px.tunnels == 1 and api.connections == 1 and g.pool.connects == 1        # one tunnel for 15 calls
    # one connection per thread
    t = threading.Thread(target=lambda: g.list("p/"))
    t.start()
    t.join()
    assert px.tunnels == 2


def test_stalls_and_server_errors_are_retried_fast_and_cancel_ends_a_call():
    api = FakeAPI()
    base = api.start()
    g = _gcs(base, proxy=None, read_timeout=0.5, connect_timeout=1.0)
    api.faults = ["stall", "503"]
    t0 = time.time()
    assert g.put_json("x", {}) and time.time() - t0 < 3.0 and g.stats["retries"] == 2
    # a server that keeps stalling: bounded by the call deadline, not minutes
    g2 = _gcs(base, proxy=None, read_timeout=0.3, deadline=2.0)
    api.faults = ["stall"] * 50
    t0 = time.time()
    with pytest.raises(OSError):
        g2.get("x")
    assert time.time() - t0 < 4.0
    # cancel: a call in its retry loop gives up at once
    ev = threading.Event()
    g3 = _gcs(base, proxy=None, read_timeout=0.3, deadline=60.0, cancel=ev)
    api.faults = ["stall"] * 50
    threading.Timer(0.5, ev.set).start()
    t0 = time.time()
    with pytest.raises(evalq.Cancelled):
        g3.get("x")
    assert time.time() - t0 < 2.5
    api.faults = []


def test_claim_and_renew_survive_a_lost_answer():
    api = FakeAPI()
    base = api.start()
    g = _gcs(base, proxy=None)
    pub, me, other = (evalq.Queue(g, "q", o, lease_s=300) for o in ("coord", "ws", "other"))
    pub.publish("B", [dict(ckpt="c", jobs=[], seed=1), dict(ckpt="c", jobs=[], seed=2)])
    api.faults = ["drop_after_apply"]                 # the lease write lands, its answer is lost; the retry gets 412
    c = me.claim("q/jobs/B/0000.json")
    assert c and c[1] == api.o["q/leases/B/0000.json"][1]
    assert other.claim("q/jobs/B/0000.json") is None
    api.faults = ["drop_after_apply"]                 # same for a renewal
    g2 = me.renew(c[2], c[1])
    assert g2 and g2 == api.o["q/leases/B/0000.json"][1] and g2 != c[1]
    assert other.renew(c[2], c[1]) is None            # a stale generation that is not its lease
    me.complete(c[0], [], 1.0)
    assert "q/jobs/B/0000.json" not in me.open_chunks()


class FakeService:
    """GameService stand-in: every submitted game finishes `game_s` later."""

    def __init__(self, slots=4, game_s=0.3):
        self.slots, self.game_s = slots, game_s
        self.pending, self.submitted, self.procs = {}, set(), [object()]

    @property
    def backlog(self):
        return len(self.submitted)

    def submit(self, tid, task):
        self.submitted.add(tid)
        self.pending[tid] = (time.time() + self.game_s, task)

    def poll(self, timeout=0.0):
        out = [(tid, True, dict(index=t["job"][0], score=[2, 0], target=t["job"][3]))
               for tid, (due, t) in list(self.pending.items()) if due <= time.time()]
        for tid, _, _ in out:
            self.pending.pop(tid)
            self.submitted.discard(tid)
        return out

    def cancel(self, tids):
        pass

    def alive(self):
        return 1


def test_background_runner_never_blocks_the_loop_and_renews_at_a_third_of_the_lease(tmp_path):
    api = FakeAPI()
    base = api.start()
    pubg = _gcs(base, proxy=None)
    pub = evalq.Queue(pubg, "q", "coord")
    for i in range(3):
        pub.publish_chunk("B", i, dict(ckpt="c", jobs=[[i * 2 + k, "neural", 1, "r", {}] for k in range(2)], seed=i,
                                       difficulty=3, script_com=False))
    g = _gcs(base, proxy=None, read_timeout=0.4, deadline=30.0)
    svc = FakeService(game_s=2.0)
    log = []
    runner = ChunkRunner(evalq.Queue(g, "q", "ws", lease_s=3), svc, lambda e: e, say=lambda **kw: log.append(kw))
    assert runner.renew_s == 1.0                       # lease / 3
    api.faults = ["stall"] * 6                         # the claimer's first calls hit a stalling proxy
    runner.start(poll=0.2)
    worst = 0.0
    t0 = time.time()
    while time.time() - t0 < 20 and len(pub.results("B")) < 3:
        s = time.time()
        runner.pump()                                  # the caller's loop: never waits on the network
        worst = max(worst, time.time() - s)
        time.sleep(0.05)
    runner.shutdown(join_s=5, flush_s=5)
    assert worst < 0.1
    res = pub.results("B")
    assert sorted(res) == [0, 1, 2] and [r["index"] for r in res[1]["rows"]] == [2, 3]
    assert runner.net_stats["renews"] >= 1 and not any(e["event"] == "lease_lost" for e in log)
    assert not [k for k in api.o if "/leases/" in k]   # every lease released after its upload
    # STOP while the network is dead: shutdown is bounded
    pub.publish_chunk("C", 0, dict(ckpt="c", jobs=[[0, "neural", 1, "r", {}]], seed=0, difficulty=3, script_com=False))
    g4 = _gcs(base, proxy=None, read_timeout=0.3, deadline=600.0)
    runner = ChunkRunner(evalq.Queue(g4, "q", "ws2", lease_s=300), FakeService(), lambda e: e)
    api.faults = ["stall"] * 10000
    runner.start(poll=0.2)
    time.sleep(1.0)
    t0 = time.time()
    runner.shutdown(join_s=3, flush_s=3)
    assert time.time() - t0 < 8
    api.faults = []


def test_background_runner_survives_an_outage_and_resumes_by_itself():
    """The proxy loses Google for a while (calls stall, the token cannot be refreshed: not even an OSError): the
    claimer backs off, the loop goes on, and the queue is served once the network is back - no restart."""
    api = FakeAPI()
    base = api.start()
    pub = evalq.Queue(_gcs(base, proxy=None), "q", "coord")
    pub.publish_chunk("B", 0, dict(ckpt="c", jobs=[[0, "neural", 1, "r", {}]], seed=0, difficulty=3, script_com=False))
    g = _gcs(base, proxy=None, read_timeout=0.3, deadline=1.0)
    down = {"on": True}

    def token():
        if down["on"]:
            raise RuntimeError("gcloud auth print-access-token timed out")
        return "tok"
    g.token = token
    log = []
    runner = ChunkRunner(evalq.Queue(g, "q", "ws", lease_s=30), FakeService(game_s=0.2), lambda e: e,
                         say=lambda **kw: log.append(kw))
    runner.start(poll=0.2)
    t0 = time.time()
    while time.time() - t0 < 2.0:
        runner.pump()
        time.sleep(0.05)
    assert sum(e["event"] == "net_error" for e in log) >= 2 and all(t.is_alive() for t in runner.threads)
    down["on"] = False
    api.faults = ["stall"] * 3                          # and a few stalls on the way back
    t0 = time.time()
    while time.time() - t0 < 20 and not pub.results("B"):
        runner.pump()
        time.sleep(0.05)
    runner.shutdown(join_s=3, flush_s=3)
    assert pub.results("B")[0]["rows"][0]["index"] == 0
    assert any(e["event"] == "net_recovered" for e in log)
