"""Copy, never link. Existing destinations are never merged, reused or overwritten."""
import argparse,json,os,shutil,stat
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PACK=Path(r"D:\thsoku\【完整包】非想天则整合包2026-06-15\th123")

def ordinary(path):
    if path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"reparse point not allowed: {path}")

SAFE_RUNTIME_MODS = (
    "modules/FixMeiling236/FixMeiling236.dll",
    "modules/MemoryPatch/MemoryPatch.dll",
    "modules/SokuDirectXOptimizations/SokuDirectXOptimizations.dll",
    "modules/th123intl/th123intl.dll",
    "modules/WindowResizer/WindowResizer.dll",
    "modules/ReplayLabelEx/ReplayLabelEx.dll",
)

def apply_safe_mod_profile(dst: Path) -> list[str]:
    rel = "modules/soku_bridge/soku_bridge.dll"
    settings = dst / "ModLoaderSettings.json"
    obj = json.loads(settings.read_text(encoding="utf-8-sig"))
    enabled_list = [rel]
    for path_key, mod in obj["modules"].items():
        keep = path_key in SAFE_RUNTIME_MODS and (dst / path_key).is_file()
        mod["enabled"] = keep
        if keep:
            enabled_list.append(path_key)
    obj["modules"][rel] = {"enabled": True, "priority": 0}
    settings.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    lines = ["[Module]"] + [f"Mod{i}={m}" for i, m in enumerate(enabled_list)]
    (dst / "SWRSToys.ini").write_text("\n".join(lines) + "\n", encoding="ascii")
    return enabled_list

def prepare(src,dst,dll,ini):
    src=src.resolve(strict=True)
    if dst.exists() or dst.is_symlink() or dst.resolve().is_relative_to(src):
        raise ValueError(f"unsafe or existing destination: {dst}")
    # Refuse linked entries before copying. No external mod executable is run here.
    for base,ds,fs in os.walk(src):
        for name in ds+fs:ordinary(Path(base)/name)
    if not dll.is_file():raise FileNotFoundError(dll)
    shutil.copytree(src,dst,copy_function=shutil.copyfile)
    module=dst/"modules"/"soku_bridge";module.mkdir()
    shutil.copyfile(dll,module/"soku_bridge.dll");shutil.copyfile(ini,module/"soku_bridge.ini")
    apply_safe_mod_profile(dst)
    (dst/".soku-isolated").write_text("soku-ai runtime v1\n",encoding="ascii")
if __name__=="__main__":
    prepare(PACK,ROOT/"runtime",ROOT/"build/native/soku_bridge.dll",ROOT/"cpp/soku_bridge/soku_bridge.ini")
    print("Prepared isolated game:",ROOT/"runtime/th123.exe")
