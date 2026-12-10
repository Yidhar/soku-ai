"""Upload files to the H200 server over many SSH connections at once (one connection tops out near 300 KB/s).
Small files go in tar streams; big files are sent as 48 MiB ranges written in place with dd seek. Only files whose
remote size differs from the local size are sent."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = "/d/thsoku/soku-ai"; DEST = os.environ.get("UP_DEST", "/nfs/datas/soku-ai"); HOST = os.environ.get("UP_HOST", "h200"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
CHUNK_MB = 48
files = [l.strip() for l in open(sys.argv[1], encoding="utf8") if l.strip()]
def sh(cmd, **kw): return subprocess.run(["C:/Program Files/Git/bin/bash.exe", "-c", cmd], capture_output=True, text=True, encoding="utf8", errors="replace", **kw)
listing = sh(f"ssh -o BatchMode=yes {HOST} 'cd {DEST} && find data python scripts runtime_headless -type f -printf \"%s %p\n\"'").stdout
remote = {}
for line in listing.splitlines():
    size, _, path = line.partition(" "); remote[path] = int(size)
todo = [(f, os.path.getsize(os.path.join("D:/thsoku/soku-ai", f))) for f in files]
todo = [(f, s) for f, s in todo if remote.get(f) != s]
big = [(f, s) for f, s in todo if s > 32 * 2**20]; small = [(f, s) for f, s in todo if s <= 32 * 2**20]
print(f"{len(files)} files in the set, {len(todo)} to send: {len(small)} small ({sum(s for _, s in small)/2**20:.0f} MB), "
      f"{len(big)} big ({sum(s for _, s in big)/2**20:.0f} MB)", flush=True)
jobs = []
groups = [[] for _ in range(N)]
for i, (f, s) in enumerate(sorted(small, key=lambda x: -x[1])): groups[i % N].append(f)
for i, g in enumerate(groups):
    if not g: continue
    lst = f"/tmp/_up_list_{i}.txt"; open(lst.replace("/tmp", os.environ.get("TEMP", "C:/Temp")) if False else lst, "w", newline="\n", encoding="utf8").write("\n".join(g) + "\n")
    jobs.append((f"small group {i} ({len(g)} files)", f"cd {ROOT} && tar -cf - -T /d{lst} | xz -1 -T2 | ssh -o BatchMode=yes -o Compression=no {HOST} 'xz -d | tar -C {DEST} -xf -'"))
for f, s in big:
    d = os.path.dirname(f)
    sh(f"ssh -o BatchMode=yes {HOST} 'mkdir -p \"{DEST}/{d}\" && truncate -s {s} \"{DEST}/{f}\"'")
    for k in range(0, (s + CHUNK_MB * 2**20 - 1) // (CHUNK_MB * 2**20)):
        jobs.append((f"{f} chunk {k}", f"cd {ROOT} && dd if=\"{f}\" bs=1M skip={k*CHUNK_MB} count={CHUNK_MB} status=none | xz -1 -T2 | "
                     f"ssh -o BatchMode=yes -o Compression=no {HOST} 'xz -d | dd of=\"{DEST}/{f}\" bs=1M seek={k*CHUNK_MB} conv=notrunc iflag=fullblock status=none'"))
t0 = time.time(); done = 0; failed = []
def run(job):
    name, cmd = job
    for attempt in range(3):
        r = sh(cmd)
        if r.returncode == 0: return name, True
        time.sleep(2)
    return name, False
with ThreadPoolExecutor(N) as ex:
    for name, ok in ex.map(run, jobs):
        done += 1
        if not ok: failed.append(name)
        if done % 8 == 0 or done == len(jobs): print(f"{done}/{len(jobs)} jobs, {time.time()-t0:.0f}s, failed {len(failed)}", flush=True)
print("failed:", failed)
