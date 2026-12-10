"""Configure only the marked project runtime, never the source installation."""
import argparse
import configparser
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
INI = RUNTIME / "modules/soku_bridge/soku_bridge.ini"

def isolated(path):
    path = Path(path).absolute()
    if not path.is_relative_to(RUNTIME) or path.resolve(strict=True) != path:
        raise ValueError(f"not an ordinary isolated path: {path}")
    marker = RUNTIME / ".soku-isolated"
    if marker.resolve(strict=True) != marker or marker.read_text().strip() != "soku-ai runtime v1":
        raise ValueError("invalid runtime marker")
    return path

def replace_file(path, data):
    isolated(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)

def configure(mode, side=None, port=None, fast_replay=None, path=INI):
    if path != INI or mode not in ("agent_control","telemetry_only"):
        raise ValueError("invalid target or mode")
    if side not in (0,1,None) or port is not None and not 1<=port<=65535 or fast_replay not in (None,0):
        raise ValueError("invalid side/port or unsupported replay speed")
    cfg=configparser.ConfigParser()
    cfg.read(isolated(path),encoding="ascii")
    for key,value in dict(mode=mode,side=side,port=port,fast_replay=fast_replay).items():
        if value is not None: cfg["bridge"][key]=str(value)
    import io
    out=io.StringIO()
    cfg.write(out,space_around_delimiters=False)
    replace_file(path,out.getvalue().encode("ascii"))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("agent_control","telemetry_only"))
    p.add_argument("--side",type=int,choices=(0,1))
    p.add_argument("--port",type=int)
    p.add_argument("--fast-replay",type=int,choices=(0,))
    configure(**vars(p.parse_args()))
    print("Updated",INI,"(restart game to apply)")
