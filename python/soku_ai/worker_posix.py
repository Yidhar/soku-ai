"""Linux counterparts of worker.py: the game is a Windows program, so it runs under Wine on a virtual display."""
import fcntl
import os
import signal
from contextlib import contextmanager
from pathlib import Path
from subprocess import Popen


def _lock_holders(path):
    """PIDs holding a flock on `path` (/proc/locks), for the error message."""
    try:
        ino = os.stat(path).st_ino
        out = []
        for line in open("/proc/locks"):
            parts = line.split()
            if len(parts) > 5 and parts[1] == "FLOCK" and parts[5].split(":")[-1] == str(ino):
                out.append(int(parts[4]))
        return out
    except (OSError, ValueError):
        return []


def _start_ticks(pid):
    """Process start time (clock ticks since boot, /proc/<pid>/stat field 22) or None."""
    try:
        return int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _ancestors():
    out, pid = set(), os.getpid()
    while pid > 1:
        out.add(pid)
        try:
            pid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def reap_orphan_holders(path, log=print):
    """Kill the holders of `path`'s lock that are leftovers of an earlier run: started before this process and not
    one of its ancestors. /proc/locks lists pids of this pid namespace only, i.e. of this container, so another
    learner's processes are never seen. -> killed pids."""
    me = _start_ticks(os.getpid())
    anc = _ancestors()
    killed = []
    for pid in _lock_holders(path):
        st = _start_ticks(pid)
        if pid in anc or st is None or me is None or st >= me:
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except ProcessLookupError:
            pass
    if killed:
        log(f"worker_lock: killed leftover holder(s) {killed} of {path}")
    return killed


@contextmanager
def worker_lock(root, wait=None):
    """One managed environment per game tree, as on Windows. A tree still held by the previous block's game (its
    processes take a few seconds to exit after the trainer that owned them) is waited for up to `wait` seconds
    (SOKU_WORKER_LOCK_WAIT, default 90) before it counts as in use."""
    import time
    path = root / ".rl-worker.lock"
    if path.resolve() != path:
        raise ValueError("linked worker lock")
    wait = float(os.environ.get("SOKU_WORKER_LOCK_WAIT", 90)) if wait is None else wait
    deadline = time.monotonic() + wait
    reap_after = time.monotonic() + min(20.0, wait / 2)       # a normal predecessor exits well within this
    with path.open("a+b") as f:
        while True:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() >= reap_after:
                    reap_orphan_holders(path)                 # leftovers of a killed earlier run (same container)
                    reap_after = float("inf")
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"worker already in use: {root} (held by pid {_lock_holders(path)})") from exc
                time.sleep(1.0)
        yield


@contextmanager
def owned_game(args, **kwargs):
    """Start `args` (the game exe) under Wine in its own process group and take the whole group down on exit.

    An existing DISPLAY (e.g. one shared `Xvfb :99`) is used as is; without one every game gets its own
    xvfb-run. All games share one Wine prefix (and wineserver) next to the game trees.
    """
    kwargs.pop("startupinfo", None)
    env = dict(kwargs.pop("env", None) or os.environ)
    env.setdefault("WINEDEBUG", "-all")
    env.setdefault("WINEPREFIX", str(Path(__file__).resolve().parents[2] / "wineprefix"))
    # The mod loader is the d3d9.dll in the game directory; mono/gecko prompts must never appear.
    env.setdefault("WINEDLLOVERRIDES", "mscoree,mshtml=;d3d9=n,b")
    cmd = ["wine", *(str(a) for a in args)]
    if not env.get("DISPLAY"):
        cmd = ["xvfb-run", "-a", *cmd]
    proc = Popen(cmd, env=env, start_new_session=True, **kwargs)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait()
