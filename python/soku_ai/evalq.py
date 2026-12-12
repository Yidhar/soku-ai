"""Shared evaluation queue of the population league (scripts/run_v13_league.py), in the league bucket.

The coordinator splits every evaluate_jobs call into chunks of a few BO3 jobs and publishes them; any evaluator (the
coordinator's own subprocesses, scripts/league_evaluator.py on other machines) claims a chunk with a lease, plays it
with soku_ai.evaluation.evaluate_jobs exactly as the coordinator would (same jobs, K / delay options, seeds derived
from the batch seed) and uploads the rows. A lease that is not renewed expires and the chunk goes back to the queue.

Bucket layout below <prefix> (version 2, 2026-12-12: gs://soku-league-v13-as2/league/evalq2; the first version used
.../evalq and is left to old evaluators):
  jobs/<batch>/<chunk>.json     dict(batch, chunk, ckpt, jobs, script_com, difficulty, seed, local_only, infer, v, t);
                                per-job options may set script_com / difficulty / tag (L1 + L2 in one batch)
  leases/<batch>/<chunk>.json   dict(owner, expires) - created with ifGenerationMatch=0 (one winner), renewed and
                                stolen (after `expires`) with ifGenerationMatch=<generation read>
  results/<batch>/<chunk>.json  dict(owner, rows, seconds, games) or dict(owner, rows=[], error) (failed max_fail times)
Batch ids start with p<priority>- (new_batch_id): claimers take chunks in name order, i.e. Main milestones first. The
coordinator withdraws (deletes) unfinished chunks whose sequential test decided (Queue.withdraw).
Checkpoint paths inside a chunk are "league:<store-relative path>" (an evaluator downloads league/<path> once into its
cache; the legacy yardsticks are under league/legacy/); any other path makes the chunk local_only (the coordinator
plays it itself).

Transport: the GCS JSON API over http.client with keep-alive connections (one per thread; through the env / system
proxy by a CONNECT tunnel when one is configured, e.g. the workstation's 127.0.0.1:7890), short connect (6 s) and read
(25 s) timeouts, fast retries with jitter, a bounded total time per call and an optional cancel Event checked between
attempts (2026-12-12: a urllib call per request = a TLS handshake through the proxy each, 60 s timeouts x 4 tries,
stalled the workstation evaluator for minutes). Token: the GCE metadata server (VMs, containers) or
`gcloud auth print-access-token` (workstation).
"""
import http.client
import json
import os
import random
import socket
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://storage.googleapis.com"


class Cancelled(Exception):
    """A GCS call gave up because its cancel Event was set (evaluator stopping)."""


class HTTPStatusError(OSError):
    def __init__(self, code, body=b""):
        super().__init__(f"HTTP {code}: {body[:200]!r}")
        self.code = code


_RETRY_CODES = {408, 429, 500, 502, 503, 504}
_NET_ERRORS = (OSError, http.client.HTTPException, ssl.SSLError, socket.timeout)


class _Pool:
    """Keep-alive HTTP(S) connections to one host, one per thread, optionally through an HTTP proxy (CONNECT)."""

    def __init__(self, base=API, proxy="auto", connect_timeout=6.0, read_timeout=25.0):
        u = urllib.parse.urlsplit(base)
        self.https = u.scheme == "https"
        self.host, self.port = u.hostname, u.port or (443 if self.https else 80)
        if proxy == "auto":
            proxy = None
            if not urllib.request.proxy_bypass(self.host):
                proxy = urllib.request.getproxies().get(u.scheme)
        self.proxy = urllib.parse.urlsplit(proxy if "://" in str(proxy) else f"http://{proxy}") if proxy else None
        self.connect_timeout, self.read_timeout = float(connect_timeout), float(read_timeout)
        self.local = threading.local()
        self.ctx = ssl.create_default_context() if self.https else None
        self.connects = 0

    def _new(self):
        kw = dict(timeout=self.connect_timeout)
        if self.https:
            kw["context"] = self.ctx
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        if self.proxy is not None:
            c = cls(self.proxy.hostname, self.proxy.port or 80, **kw)
            c.set_tunnel(self.host, self.port)
        else:
            c = cls(self.host, self.port, **kw)
        c.connect()                                   # TCP + CONNECT + TLS handshake, each bounded by connect_timeout
        c.sock.settimeout(self.read_timeout)
        self.connects += 1
        return c

    def drop(self):
        c = getattr(self.local, "c", None)
        self.local.c = None
        if c is not None:
            try:
                c.close()
            except Exception:                            # noqa: BLE001
                pass

    def request(self, method, path, body=None, headers=None, read_timeout=None):
        """-> (status, headers dict (lower-case), body). Raises network errors (the connection is dropped)."""
        c = getattr(self.local, "c", None)
        fresh = c is None
        if fresh:
            c = self.local.c = self._new()
        try:
            c.sock.settimeout(read_timeout or self.read_timeout)
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            data = r.read()
            hdr = {k.lower(): v for k, v in r.getheaders()}
            if r.will_close:
                self.drop()
            return r.status, hdr, data
        except _NET_ERRORS as exc:
            self.drop()
            if not fresh and isinstance(exc, (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError,
                                              http.client.CannotSendRequest, http.client.ResponseNotReady)):
                raise _Stale() from exc               # an idle keep-alive connection the server closed: retry now
            raise


class _Stale(Exception):
    pass


class GCS:
    """The few GCS JSON API calls the queue needs. Thread-safe (connections and token per instance, connections per
    thread). cancel: a threading.Event; set, every call gives up at its next retry point (raises Cancelled)."""

    def __init__(self, bucket, *, api=API, proxy="auto", connect_timeout=6.0, read_timeout=25.0, tries=6,
                 deadline=90.0, cancel=None):
        self.bucket = bucket
        self.api = api
        self.pool = _Pool(api, proxy, connect_timeout, read_timeout)
        self.tries, self.deadline = int(tries), float(deadline)
        self.cancel = cancel
        self._tok, self._tok_t = None, 0.0
        self._tok_lock = threading.Lock()
        self._no_metadata = False
        self.stats = dict(calls=0, retries=0, errors=0)

    def token(self):
        with self._tok_lock:
            if self._tok and time.time() - self._tok_t < 1500:
                return self._tok
            tok = None
            if not self._no_metadata:
                try:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never via a proxy
                    r = urllib.request.Request("http://metadata.google.internal/computeMetadata/v1/instance/"
                                               "service-accounts/default/token", headers={"Metadata-Flavor": "Google"})
                    tok = json.load(opener.open(r, timeout=3))["access_token"]
                except (OSError, ValueError):
                    self._no_metadata = True          # not on GCE: gcloud from now on
            if tok is None:
                gc = "gcloud.cmd" if os.name == "nt" else "gcloud"
                tok = subprocess.run([gc, "auth", "print-access-token"], capture_output=True, text=True, check=True,
                                     timeout=120).stdout.strip()
            self._tok, self._tok_t = tok, time.time()
            return tok

    def _cancelled(self):
        return self.cancel is not None and self.cancel.is_set()

    def _req(self, method, url, data=None, ctype=None, ok404=False, tries=None, deadline=None, read_timeout=None,
             want_headers=False):
        """One API call with retries: network errors / 408 / 429 / 5xx retried after 0.3 s .. 5 s (doubling, with
        jitter), a server-closed keep-alive connection at once; 401 refreshes the token; at most `tries` attempts and
        `deadline` seconds in total. 404 (ok404), 409 and 412 are answers, not errors."""
        tries = self.tries if tries is None else tries
        t_end = time.monotonic() + (self.deadline if deadline is None else deadline)
        path = url[len(self.api):] if url.startswith(self.api) else url
        last = None
        k = 0
        while True:
            if self._cancelled():
                raise Cancelled(path)
            self.stats["calls"] += 1
            h = {"Authorization": "Bearer " + self.token()}
            if ctype:
                h["Content-Type"] = ctype
            if data is not None:
                h["Content-Length"] = str(len(data))
            try:
                st, hdr, body = self.pool.request(method, path, data, h, read_timeout)
                if 200 <= st < 300:
                    return (st, body, hdr) if want_headers else (st, body)
                if st == 404 and ok404:
                    return (404, b"", hdr) if want_headers else (404, b"")
                if st in (409, 412):
                    return (st, b"", hdr) if want_headers else (st, b"")
                if st == 401:
                    self._tok = None
                elif st not in _RETRY_CODES:
                    raise HTTPStatusError(st, body)
                last = HTTPStatusError(st, body)
            except _Stale:
                continue                              # reconnect right away (does not count as a try)
            except HTTPStatusError:
                raise
            except _NET_ERRORS as exc:
                last = exc
            k += 1
            self.stats["retries"] += 1
            pause = min(5.0, 0.3 * 2 ** (k - 1)) * random.uniform(0.7, 1.3)
            if k >= tries or time.monotonic() + pause > t_end:
                self.stats["errors"] += 1
                raise last
            end = time.monotonic() + pause
            while time.monotonic() < end:             # cancellable pause
                if self._cancelled():
                    raise Cancelled(path)
                time.sleep(min(0.2, max(0.0, end - time.monotonic())))

    def _o(self, name):
        return f"{self.api}/storage/v1/b/{self.bucket}/o/{urllib.parse.quote(name, safe='')}"

    def put(self, name, data, if_generation=None, ctype="application/json", **kw):
        """Upload; if_generation 0 = only if absent. -> generation, or None when the precondition failed."""
        q = {"uploadType": "media", "name": name}
        if if_generation is not None:
            q["ifGenerationMatch"] = str(if_generation)
        if len(data) > 1 << 20:                       # checkpoints: allow time for the body
            kw.setdefault("read_timeout", 300.0)
            kw.setdefault("deadline", 1800.0)
        st, body = self._req("POST", f"{self.api}/upload/storage/v1/b/{self.bucket}/o?" + urllib.parse.urlencode(q),
                             data=data, ctype=ctype, **kw)
        return int(json.loads(body)["generation"]) if st == 200 else None

    def put_json(self, name, obj, if_generation=None, **kw):
        return self.put(name, json.dumps(obj).encode(), if_generation, **kw)

    def get(self, name, **kw):
        """-> (bytes, generation) or (None, None). One call: the media GET carries x-goog-generation."""
        st, body, hdr = self._req("GET", self._o(name) + "?alt=media", ok404=True, want_headers=True, **kw)
        if st != 200:
            return None, None
        gen = hdr.get("x-goog-generation")
        if gen is None:                               # (not expected from GCS) fall back to the metadata
            st, meta = self._req("GET", self._o(name), ok404=True, **kw)
            if st == 404:
                return None, None
            gen = json.loads(meta)["generation"]
        return body, int(gen)

    def get_json(self, name, **kw):
        b, g = self.get(name, **kw)
        return (json.loads(b), g) if b is not None else (None, None)

    def list(self, prefix, **kw):
        out, tok = [], None
        while True:
            q = {"prefix": prefix, "fields": "items(name),nextPageToken"}
            if tok:
                q["pageToken"] = tok
            st, body = self._req("GET", f"{self.api}/storage/v1/b/{self.bucket}/o?" + urllib.parse.urlencode(q), **kw)
            d = json.loads(body)
            out += [it["name"] for it in d.get("items", [])]
            tok = d.get("nextPageToken")
            if not tok:
                return out

    def delete(self, name, **kw):
        self._req("DELETE", self._o(name), ok404=True, **kw)

    def size(self, name, **kw):
        """Object size in bytes, None when absent."""
        st, meta = self._req("GET", self._o(name), ok404=True, **kw)
        return None if st == 404 else int(json.loads(meta)["size"])

    def upload(self, name, src):
        """Upload a local file (checkpoints: the legacy yardsticks) unless an object of the same size is there."""
        src = Path(src)
        if self.size(name) == src.stat().st_size:
            return False
        self.put(name, src.read_bytes(), ctype="application/octet-stream")
        return True

    def download(self, name, dst):
        b, _ = self.get(name, read_timeout=120.0, deadline=1800.0)
        if b is None:
            raise FileNotFoundError(f"gs://{self.bucket}/{name}")
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + f".{os.getpid()}.tmp")
        tmp.write_bytes(b)
        tmp.replace(dst)
        return dst


def split_remote(remote):
    """gs://bucket/path -> (bucket, path)."""
    assert remote.startswith("gs://"), remote
    b, _, p = remote[5:].partition("/")
    return b, p.rstrip("/")


class Queue:
    def __init__(self, gcs, prefix, owner, lease_s=300):
        self.g, self.p, self.owner, self.lease_s = gcs, prefix.rstrip("/"), owner, lease_s

    # -- publisher (coordinator)
    def publish(self, batch, chunks):
        for i, ch in enumerate(chunks):
            self.publish_chunk(batch, i, ch)

    def publish_chunk(self, batch, i, ch):
        self.g.put_json(f"{self.p}/jobs/{batch}/{i:04d}.json", dict(ch, batch=batch, chunk=i, t=time.time()))

    def withdraw(self, batch, i):
        """Take an unfinished chunk back (a sequential test stopped): evaluators no longer list it; one that claimed
        it already finishes it and its result is ignored."""
        self.g.delete(f"{self.p}/jobs/{batch}/{i:04d}.json")

    def results(self, batch, skip=()):
        """{chunk: result} of a batch; chunks in `skip` (already read) are not downloaded again."""
        out = {}
        for name in self.g.list(f"{self.p}/results/{batch}/"):
            i = int(Path(name).stem)
            if i in skip:
                continue
            r, _ = self.g.get_json(name)
            if r is not None:
                out[i] = r
        return out

    def drop(self, batch):
        for kind in ("jobs", "leases", "results"):
            for name in self.g.list(f"{self.p}/{kind}/{batch}/"):
                self.g.delete(name)

    # -- claimers
    def open_chunks(self, batch=None, include_local_only=False):
        """Chunks without a result, oldest batch first (job names sort by batch time)."""
        jobs = self.g.list(f"{self.p}/jobs/{batch + '/' if batch else ''}")
        done = {n.replace("/results/", "/jobs/") for n in self.g.list(f"{self.p}/results/{batch + '/' if batch else ''}")}
        return [n for n in sorted(jobs) if n not in done]

    def claim(self, job_name, accept_local_only=False):
        """Try to take one chunk: its lease is absent or expired. -> (chunk, lease generation, lease name) or None.
        A retried conditional write whose first attempt did land answers 412: a lease that names this owner is ours."""
        lease = job_name.replace("/jobs/", "/leases/")
        now = time.time()
        rec = dict(owner=self.owner, expires=now + self.lease_s)
        gen = self.g.put_json(lease, rec, if_generation=0)
        if gen is None:
            cur, cg = self.g.get_json(lease)
            if cur is not None and cur.get("owner") == self.owner:
                gen = cg                                  # our own write (a retry after a lost response)
            elif cur is None or cur.get("expires", 0) > now:
                return None
            else:
                gen = self.g.put_json(lease, rec, if_generation=cg)        # steal an expired lease
                if gen is None:
                    cur, cg = self.g.get_json(lease)
                    if cur is None or cur.get("owner") != self.owner:
                        return None
                    gen = cg
        ch, _ = self.g.get_json(job_name)
        if ch is None:
            self.g.delete(lease)                          # withdrawn meanwhile
            return None
        if ch.get("local_only") and not accept_local_only:
            self.g.delete(lease)                         # not ours to play: give it back at once
            return None
        if self.g.size(job_name.replace("/jobs/", "/results/")) is not None:
            self.g.delete(lease)
            return None
        return ch, gen, lease

    def renew(self, lease, gen):
        """Extend our lease -> its new generation, or None when it is no longer ours (stolen after expiry)."""
        g = self.g.put_json(lease, dict(owner=self.owner, expires=time.time() + self.lease_s), if_generation=gen)
        if g is None:
            cur, cg = self.g.get_json(lease)
            if cur is not None and cur.get("owner") == self.owner:
                return cg                                 # our renewal landed, its answer was lost / gen was stale
        return g

    def complete(self, ch, rows, seconds, **kw):
        self.g.put_json(f"{self.p}/results/{ch['batch']}/{ch['chunk']:04d}.json",
                        dict(owner=self.owner, rows=rows, seconds=seconds, games=len(rows)), **kw)


def chunk_jobs(jobs, size):
    return [jobs[i:i + size] for i in range(0, len(jobs), size)]


def new_batch_id(prio=None):
    """Batch ids sort by priority first (claimers take chunks in name order: p0 = Main milestones first), then by
    time. prio None: the plain time id of the first queue version."""
    t = time.strftime("%Y%m%d-%H%M%S") + f"-{random.randrange(1 << 20):05x}"
    return t if prio is None else f"p{int(prio)}-{t}"


# Queue version 2 (2026-12-12 evaluation speed-up): chunks may mix script / COM / neural jobs (per-job options
# script_com, difficulty, tag), carry `infer`, and are played by resident evaluators (soku_ai.eval_service). It lives
# under its own prefix so evaluators of the first version (which ignore per-job script_com) never see it.
PREFIX_V2 = "evalq2"
EVAL_CODE = ("import json,sys; from soku_ai.evaluation import evaluate_jobs; a=json.load(open(sys.argv[1]));"
             "rows=evaluate_jobs(a['ckpt'],[tuple(j) for j in a['jobs']],worker_ids=a['worker_ids'],"
             "difficulty=a['difficulty'],seed=a['seed'],script_com=a['script_com'],"
             "**({'v13_infer':a['infer']} if a.get('infer') else {}));"
             "json.dump(rows,open(sys.argv[2],'w'))")
