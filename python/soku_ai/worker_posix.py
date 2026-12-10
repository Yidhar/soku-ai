"""Linux counterparts of worker.py: the game is a Windows program, so it runs under Wine on a virtual display."""
import fcntl
import os
import signal
from contextlib import contextmanager
from pathlib import Path
from subprocess import Popen


@contextmanager
def worker_lock(root):
    """One managed environment per game tree, as on Windows."""
    path = root / ".rl-worker.lock"
    if path.resolve() != path:
        raise ValueError("linked worker lock")
    with path.open("a+b") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"worker already in use: {root}") from exc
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
