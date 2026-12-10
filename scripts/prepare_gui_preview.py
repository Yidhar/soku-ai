"""Create a separate visible seven-mod preview. Never update existing game trees."""
import json
import os
from pathlib import Path
import shutil
import tempfile
from prepare_runtime import ROOT, SAFE_RUNTIME_MODS, ordinary
from set_bridge_mode import RUNTIME, isolated

GUI=ROOT/"runtime_gui_fixed"
BRIDGE="modules/soku_bridge/soku_bridge.dll"
MARK=".soku-gui-preview"
def check_gui(path):
    if (not path.is_relative_to(GUI) or path.resolve(strict=True)!=path or
        (GUI/MARK).resolve(strict=True)!=GUI/MARK or (GUI/MARK).read_bytes()!=b"preview v1\n"):
        raise ValueError("unmarked GUI preview")
    return path

def prepare():
    if GUI.exists():return check_gui(GUI/"th123.exe")
    isolated(RUNTIME/"th123.exe")
    for directory,dirs,files in os.walk(RUNTIME):
        for n in dirs+files:ordinary(Path(directory)/n)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="runtime_gui_stage_") as temp:
        dst=Path(temp)/"game"
        shutil.copytree(RUNTIME,dst,copy_function=shutil.copyfile)
        shutil.copyfile(ROOT/"build/native/soku_bridge.dll",dst/BRIDGE)
        settings=dst/"ModLoaderSettings.json"
        cfg=json.loads(settings.read_text(encoding="utf-8-sig"))
        expected={BRIDGE,*SAFE_RUNTIME_MODS}
        enabled=set()
        for name,mod in cfg["modules"].items():
            rel=Path(name).as_posix()
            mod["enabled"]=rel in expected
            if mod["enabled"]:
                if not (dst/rel).is_file():raise FileNotFoundError(rel)
                enabled.add(rel)
        if enabled!=expected:raise ValueError("missing GUI mod entries")
        settings.write_text(json.dumps(cfg,indent=2),encoding="utf-8")
        (dst/"SWRSToys.ini").write_text("[Module]\n"+"".join(f"Mod{i}={name}\n" for i,name in enumerate(sorted(enabled))),encoding="ascii")
        (dst/MARK).write_bytes(b"preview v1\n")
        dst.rename(GUI)
    return check_gui(GUI/"th123.exe")
def sync_bridge():
    """Never change the GUI's ModLoader profile or enable the headless renderer."""
    target=check_gui(GUI/BRIDGE)
    cfg=json.loads(check_gui(GUI/"ModLoaderSettings.json").read_text(encoding="utf-8-sig"))
    actual={Path(k).as_posix() for k,v in cfg["modules"].items() if v["enabled"]}
    if actual!={BRIDGE,*SAFE_RUNTIME_MODS}:raise ValueError(f"unexpected GUI mods: {actual}")
    for rel in actual:check_gui(GUI/rel)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:tmp=Path(f.name)
    try:
        shutil.copyfile(ROOT/"build/native/soku_bridge.dll",tmp)
        try:tmp.replace(target)
        except PermissionError:
            # An active Windows image section prohibits deleting the destination,
            # but can permit renaming the still-mapped DLL. Preserve it for the
            # old process, never unload it and never alter the module list.
            import hashlib
            digest=hashlib.sha256(target.read_bytes()).hexdigest()[:12]
            backup=target.with_name(target.name+"."+digest+".loaded")
            target.rename(backup)  # fail closed if Windows denies rename too
            try:tmp.rename(target)
            except BaseException:
                backup.rename(target);raise
            print("Old running image retained at",backup)
    finally:tmp.unlink(missing_ok=True)
    print("GUI enabled mods:",sorted(actual))
    return target

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--sync-binaries",action="store_true")
    print(sync_bridge() if p.parse_args().sync_binaries else prepare())
