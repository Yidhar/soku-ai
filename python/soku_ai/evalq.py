"""Shared evaluation queue of the population league (scripts/run_v13_league.py), in the league bucket.

The coordinator splits every evaluate_jobs call into chunks of a few BO3 jobs and publishes them; any evaluator (the
coordinator's own subprocesses, scripts/league_evaluator.py on other machines) claims a chunk with a lease, plays it
with soku_ai.evaluation.evaluate_jobs exactly as the coordinator would (same jobs, K / delay options, seeds derived
from the batch seed) and uploads the rows. A lease that is not renewed expires and the chunk goes back to the queue.

Bucket layout below <prefix> (gs://soku-league-v13-as2/league/evalq):
  jobs/<batch>/<chunk>.json     dict(batch, chunk, ckpt, jobs, script_com, difficulty, seed, local_only, t)
  leases/<batch>/<chunk>.json   dict(owner, expires) - created with ifGenerationMatch=0 (one winner), renewed and
                                stolen (after `expires`) with ifGenerationMatch=<generation read>
  results/<batch>/<chunk>.json  dict(owner, rows, seconds, games)
Checkpoint paths inside a chunk are "league:<store-relative path>" (an evaluator downloads league/<path> once into its
cache); other paths (the coordinator's legacy pool) make the chunk local_only (the coordinator plays it itself).

Transport: the GCS JSON API over urllib (no client library). Token: the GCE metadata server (VMs, containers) or
`gcloud auth print-access-token` (workstation).
"""
import json
import os
import random
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://storage.googleapis.com"


class GCS:
    def __init__(self, bucket):
        self.bucket = bucket
        self._tok, self._tok_t = None, 0.0

    def token(self):
        if self._tok and time.time() - self._tok_t < 1500:
            return self._tok
        try:
            r = urllib.request.Request("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/"
                                       "default/token", headers={"Metadata-Flavor": "Google"})
            self._tok = json.load(urllib.request.urlopen(r, timeout=3))["access_token"]
        except (OSError, ValueError):
            gc = "gcloud.cmd" if os.name == "nt" else "gcloud"
            self._tok = subprocess.run([gc, "auth", "print-access-token"], capture_output=True, text=True,
                                       check=True).stdout.strip()
        self._tok_t = time.time()
        return self._tok

    def _req(self, method, url, data=None, ctype=None, ok404=False, tries=4):
        for k in range(tries):
            h = {"Authorization": "Bearer " + self.token()}
            if ctype:
                h["Content-Type"] = ctype
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data=data, method=method, headers=h),
                                            timeout=60) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404 and ok404:
                    return 404, b""
                if e.code in (412, 409):
                    return e.code, b""
                if e.code == 401:
                    self._tok = None
                if e.code < 500 and e.code not in (401, 429) or k == tries - 1:
                    raise
            except OSError:
                if k == tries - 1:
                    raise
            time.sleep(1.5 * (k + 1))

    def put(self, name, data, if_generation=None, ctype="application/json"):
        """Upload; if_generation 0 = only if absent. -> generation, or None when the precondition failed."""
        q = {"uploadType": "media", "name": name}
        if if_generation is not None:
            q["ifGenerationMatch"] = str(if_generation)
        st, body = self._req("POST", f"{API}/upload/storage/v1/b/{self.bucket}/o?" + urllib.parse.urlencode(q),
                             data=data, ctype=ctype)
        return int(json.loads(body)["generation"]) if st == 200 else None

    def put_json(self, name, obj, if_generation=None):
        return self.put(name, json.dumps(obj).encode(), if_generation)

    def get(self, name):
        """-> (bytes, generation) or (None, None)."""
        st, meta = self._req("GET", f"{API}/storage/v1/b/{self.bucket}/o/{urllib.parse.quote(name, safe='')}",
                             ok404=True)
        if st == 404:
            return None, None
        gen = int(json.loads(meta)["generation"])
        st, body = self._req("GET", f"{API}/storage/v1/b/{self.bucket}/o/{urllib.parse.quote(name, safe='')}"
                                    f"?alt=media&generation={gen}", ok404=True)
        return (body, gen) if st == 200 else (None, None)

    def get_json(self, name):
        b, g = self.get(name)
        return (json.loads(b), g) if b is not None else (None, None)

    def list(self, prefix):
        out, tok = [], None
        while True:
            q = {"prefix": prefix, "fields": "items(name,generation),nextPageToken"}
            if tok:
                q["pageToken"] = tok
            st, body = self._req("GET", f"{API}/storage/v1/b/{self.bucket}/o?" + urllib.parse.urlencode(q))
            d = json.loads(body)
            out += [it["name"] for it in d.get("items", [])]
            tok = d.get("nextPageToken")
            if not tok:
                return out

    def delete(self, name):
        self._req("DELETE", f"{API}/storage/v1/b/{self.bucket}/o/{urllib.parse.quote(name, safe='')}", ok404=True)

    def download(self, name, dst):
        b, _ = self.get(name)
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
            self.g.put_json(f"{self.p}/jobs/{batch}/{i:04d}.json", dict(ch, batch=batch, chunk=i, t=time.time()))

    def results(self, batch):
        out = {}
        for name in self.g.list(f"{self.p}/results/{batch}/"):
            r, _ = self.g.get_json(name)
            if r is not None:
                out[int(Path(name).stem)] = r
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
        """Try to take one chunk: its lease is absent or expired. -> (chunk, lease generation) or None."""
        lease = job_name.replace("/jobs/", "/leases/")
        now = time.time()
        rec = dict(owner=self.owner, expires=now + self.lease_s)
        gen = self.g.put_json(lease, rec, if_generation=0)
        if gen is None:
            cur, cg = self.g.get_json(lease)
            if cur is None or cur.get("expires", 0) > now:
                return None
            gen = self.g.put_json(lease, rec, if_generation=cg)        # steal an expired lease
            if gen is None:
                return None
        ch, _ = self.g.get_json(job_name)
        if ch is None:
            return None
        if ch.get("local_only") and not accept_local_only:
            self.g.delete(lease)                         # not ours to play: give it back at once
            return None
        res, _ = self.g.get_json(job_name.replace("/jobs/", "/results/"))
        if res is not None:
            return None
        return ch, gen, lease

    def renew(self, lease, gen):
        return self.g.put_json(lease, dict(owner=self.owner, expires=time.time() + self.lease_s), if_generation=gen)

    def complete(self, ch, rows, seconds):
        self.g.put_json(f"{self.p}/results/{ch['batch']}/{ch['chunk']:04d}.json",
                        dict(owner=self.owner, rows=rows, seconds=seconds, games=len(rows)))


def chunk_jobs(jobs, size):
    return [jobs[i:i + size] for i in range(0, len(jobs), size)]


def new_batch_id():
    return time.strftime("%Y%m%d-%H%M%S") + f"-{random.randrange(1 << 20):05x}"


EVAL_CODE = ("import json,sys; from soku_ai.evaluation import evaluate_jobs; a=json.load(open(sys.argv[1]));"
             "rows=evaluate_jobs(a['ckpt'],[tuple(j) for j in a['jobs']],worker_ids=a['worker_ids'],"
             "difficulty=a['difficulty'],seed=a['seed'],script_com=a['script_com']);"
             "json.dump(rows,open(sys.argv[2],'w'))")
