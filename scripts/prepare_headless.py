"""Build a private headless tree without writing through to either game installation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from prepare_runtime import ROOT, ordinary
from set_bridge_mode import RUNTIME, isolated

MODS = ("modules/soku_bridge/soku_bridge.dll", "modules/FixMeiling236/FixMeiling236.dll",
        "modules/MemoryPatch/MemoryPatch.dll")
READONLY_DATS = ("th123a.dat", "th123b.dat", "th123c.dat")
BASE = ROOT / "runtime_headless"
MARKER = ".soku-headless"


def tree(index):
    if not 0 <= index < 128:
        raise ValueError("worker index outside 0..63")
    return BASE if index == 0 else ROOT / f"runtime_headless_worker{index}"


def checked(root, path):
    root, path = Path(root), Path(path)
    if path.resolve(strict=True) != path or not path.is_relative_to(root):
        raise ValueError(f"unsafe headless path: {path}")
    marker = root / MARKER
    if marker.resolve(strict=True) != marker or marker.read_bytes() != b"soku-headless v1\n":
        raise ValueError("not a prepared headless runtime")
    return path


def hardlink_dats(dst, *, source=BASE):
    """Hardlink ONLY read-only top-level th123{a,b,c}.dat from worker 0 (BASE) into worker >= 1.

    Never touches runtime/runtime_gui_fixed/external installs; keeps .exe/.dll/.ini/profile/.soku-headless strictly private.
    Cuts multi-worker mechanical HDD & Windows standby file-cache footprint from W*1.12 GB to 1.12 GB.
    """
    source, dst = Path(source), Path(dst)
    if dst.resolve() == source.resolve():
        return 0
    checked(source, source / "th123.exe")
    checked(dst, dst / "th123.exe")
    linked = 0
    for name in READONLY_DATS:
        src = checked(source, source / name)
        ordinary(src)
        if not src.is_file():
            continue
        target = dst / name
        if target.exists():
            ordinary(target)
            if os.path.samefile(src, target):
                continue
            tmp = dst / f".{name}.hl_tmp"
            tmp.unlink(missing_ok=True)
            try:
                os.link(src, tmp)
                tmp.replace(target)
                linked += 1
            finally:
                tmp.unlink(missing_ok=True)
        else:
            os.link(src, target)
            linked += 1
    return linked


def prepare(index=0, *, hardlink_dat=False):
    dst = tree(index)
    # ModLoader rewrites files relative to the executable, not just CWD.
    # Give each concurrent game a complete private tree, including profiles.
    source = RUNTIME if index == 0 else BASE
    if index == 0:
        isolated(source / "th123.exe")
    else:
        checked(source, source / "th123.exe")
    for directory, dirs, files in os.walk(source):
        for name in dirs + files:
            ordinary(Path(directory) / name)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)

    def _copy(src_str, dst_str):
        sp = Path(src_str)
        if index > 0 and hardlink_dat and sp.parent == source and sp.name in READONLY_DATS:
            os.link(src_str, dst_str)
            return dst_str
        return shutil.copyfile(src_str, dst_str)

    with tempfile.TemporaryDirectory(dir=ROOT, prefix="runtime_headless_stage_") as temp:
        stage = Path(temp) / "game"
        shutil.copytree(source, stage, copy_function=_copy)
        if index == 0:
            settings = stage / "ModLoaderSettings.json"
            cfg = json.loads(settings.read_text(encoding="utf-8-sig"))
            entries = {Path(k).as_posix(): v for k, v in cfg["modules"].items()}
            for name, mod in entries.items():
                mod["enabled"] = name in MODS
            for name in MODS:
                if not entries[name]["enabled"] or not (stage / name).is_file():
                    raise ValueError(f"missing required mod: {name}")
            settings.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            (stage / "SWRSToys.ini").write_text("[Module]\n" + "".join(
                f"Mod{i}={name}\n" for i, name in enumerate(MODS)), encoding="ascii")
            shutil.copyfile(ROOT / "build/native/soku_bridge.dll", stage / MODS[0])
            shutil.copyfile(ROOT / "build/native/soku_null.dll", stage / "soku_null.dll")
            reps = stage / "replay/dataset_v1"
            reps.mkdir(parents=True, exist_ok=True)
            for rep in (ROOT / "data/replays/raw").glob("*.rep"):
                ordinary(rep)
                shutil.copyfile(rep, reps / rep.name)
            (stage / MARKER).write_bytes(b"soku-headless v1\n")
        stage.rename(dst)
    return dst


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 65), metavar="1..64")
    p.add_argument("--sync-binaries", action="store_true", help="update only the two project-built DLLs")
    p.add_argument("--sync-replays", action="store_true", help="copy any new data/replays/raw/*.rep into replay/dataset_v1")
    p.add_argument(
        "--hardlink-dat",
        action="store_true",
        help="NTFS-hardlink read-only th123{a,b,c}.dat from worker 0 into worker 1..N-1 (keeps exe/dll/ini/profile private)",
    )
    args = p.parse_args()
    for i in range(args.workers):
        path = tree(i)
        if path.exists():
            checked(path, path / "th123.exe")
            if args.sync_binaries:
                for name in (MODS[0], "soku_null.dll"):
                    target = checked(path, path / name)
                    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                        tmp = Path(f.name)
                    try:
                        shutil.copyfile(ROOT / "build/native" / target.name, tmp)
                        tmp.replace(target)
                    finally:
                        tmp.unlink(missing_ok=True)
            if args.hardlink_dat and i > 0:
                n_hl = hardlink_dats(path)
                if n_hl:
                    print(f"{path}: hardlinked {n_hl} read-only .dat file(s) to {BASE}", flush=True)
            if args.sync_replays:
                reps = path / "replay/dataset_v1"
                reps.mkdir(parents=True, exist_ok=True)
                added = 0
                for rep in (ROOT / "data/replays/raw").glob("*.rep"):
                    ordinary(rep)
                    dst = reps / rep.name
                    if not dst.exists() or dst.stat().st_size != rep.stat().st_size:
                        shutil.copyfile(rep, dst)
                        added += 1
                print(f"{path}: synced {added} new replays", flush=True)
        else:
            prepare(i, hardlink_dat=args.hardlink_dat)
        print(path, flush=True)
