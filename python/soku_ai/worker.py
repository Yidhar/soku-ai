"""Windows kill-on-close job for the replay child we started (no PID lookup)."""
import ctypes as c
from ctypes import wintypes as w
from contextlib import contextmanager
from subprocess import Popen

class Basic(c.Structure):
    _fields_=[("process_time",c.c_int64),("job_time",c.c_int64),("flags",w.DWORD),
              ("min_ws",c.c_size_t),("max_ws",c.c_size_t),("active",w.DWORD),
              ("affinity",c.c_size_t),("priority",w.DWORD),("scheduling",w.DWORD)]

class Extended(c.Structure):
    _fields_=[("basic",Basic),("io",c.c_uint64*6),("memory",c.c_size_t*4)]

@contextmanager
def worker_lock(root):
    """Coordinate replay capture and RL even when custom TCP ports differ."""
    import msvcrt
    path=root/".rl-worker.lock"
    if path.resolve()!=path:raise ValueError("linked worker lock")
    with path.open("a+b") as f:
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:raise RuntimeError(f"worker already in use: {root}") from exc
        yield

@contextmanager
def owned_game(*args,**kwargs):
    k=c.WinDLL("kernel32",use_last_error=True)
    k.CreateJobObjectW.argtypes=[w.LPVOID,w.LPCWSTR];k.CreateJobObjectW.restype=w.HANDLE
    k.SetInformationJobObject.argtypes=[w.HANDLE,c.c_int,w.LPVOID,w.DWORD]
    k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
    k.CloseHandle.argtypes=[w.HANDLE]
    job=k.CreateJobObjectW(None,None)
    if not job:raise c.WinError(c.get_last_error())
    proc=None
    try:
        limits=Extended();limits.basic.flags=0x2000 # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(job,9,c.byref(limits),c.sizeof(limits)):
            raise c.WinError(c.get_last_error())
        proc=Popen(*args,**kwargs)
        if not k.AssignProcessToJobObject(job,int(proc._handle)):
            raise c.WinError(c.get_last_error())
        yield proc
    finally:
        k.CloseHandle(job)
        if proc is not None:
            if proc.poll() is None:proc.terminate()
            proc.wait()

if __import__("os").name != "nt":   # the game is a Windows program: elsewhere it runs under Wine
    from .worker_posix import owned_game, worker_lock  # noqa: E402,F811
