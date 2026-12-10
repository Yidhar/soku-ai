"""Fetch files from the H200 server over several SSH connections at once: one connection gives tens of KB/s
and sometimes stalls, so every file is cut into 1 MiB ranges that are fetched in parallel, each with a timeout
and retries, then joined and checked against the remote size.

usage: python scripts/remote/par_download.py <remote path relative to /nfs/datas/soku-ai> [more paths ...] [-n STREAMS]
Files that already exist locally with the remote size are skipped."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = "D:/thsoku/soku-ai"; DEST = "/nfs/datas/soku-ai"; HOST = "h200"; BASH = "C:/Program Files/Git/bin/bash.exe"
args = sys.argv[1:]
N = 8
if "-n" in args:
    i = args.index("-n"); N = int(args[i + 1]); del args[i:i + 2]
def ssh_bytes(remote_cmd, timeout):
    try:
        r = subprocess.run([BASH, "-c", f"ssh -o BatchMode=yes -o ConnectTimeout=20 -o Compression=no {HOST} '{remote_cmd}'"], capture_output=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except subprocess.TimeoutExpired:
        return None
sizes = {}
out = ssh_bytes("cd " + DEST + " && stat -c \"%s %n\" " + " ".join(args) + " 2>/dev/null", 60)
for line in (out or b"").decode("utf8", "replace").splitlines():
    s, _, p = line.partition(" "); sizes[p] = int(s)
jobs = []
for p in args:
    if p not in sizes: print("missing on server:", p, flush=True); continue
    local = f"{ROOT}/{p}"
    if os.path.isfile(local) and os.path.getsize(local) == sizes[p]: continue
    jobs += [(p, k) for k in range((sizes[p] + 2**20 - 1) // 2**20)]
print(f"{len(sizes)} files on server, {len(jobs)} MiB-ranges to fetch with {N} streams", flush=True)
parts = {}
def fetch(job):
    p, k = job
    want = min(2**20, sizes[p] - k * 2**20)
    for attempt in range(6):
        data = ssh_bytes(f"dd if={DEST}/{p} bs=1M skip={k} count=1 status=none", 180)
        if data is not None and len(data) == want: return job, data
        time.sleep(2 + attempt)
    return job, None
t0 = time.time(); bad = []
with ThreadPoolExecutor(N) as ex:
    for n, (job, data) in enumerate(ex.map(fetch, jobs), 1):
        if data is None: bad.append(job)
        else: parts[job] = data
        if n % 16 == 0 or n == len(jobs): print(f"{n}/{len(jobs)} ranges, {time.time() - t0:.0f}s, failed {len(bad)}", flush=True)
for p in args:
    ks = sorted(k for (q, k) in parts if q == p)
    if p in sizes and ks and len(ks) == (sizes[p] + 2**20 - 1) // 2**20:
        local = f"{ROOT}/{p}"; os.makedirs(os.path.dirname(local), exist_ok=True)
        with open(local + ".part", "wb") as fh:
            for k in ks: fh.write(parts[(p, k)])
        if os.path.getsize(local + ".part") == sizes[p]: os.replace(local + ".part", local); print("ok", p, sizes[p], flush=True)
        else: print("SIZE MISMATCH", p, flush=True)
print("failed ranges:", bad)
sys.exit(1 if bad else 0)
