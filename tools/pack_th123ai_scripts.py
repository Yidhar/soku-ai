"""Pack the th123_ai Lua scripts into one archive that travels with the Python package.

The script files have Shift-JIS names (stored on this machine as their GBK misreading); copy tools, zip programs
and other operating systems do not all keep such names, so the scripts are shipped as
python/soku_ai/th123ai_scripts.zip with ASCII entry names and an index of the real names.

  python tools/pack_th123ai_scripts.py [--script-dir third_party/th123ai/script] [--out python/soku_ai/th123ai_scripts.zip]

The archive is deterministic (sorted entries, fixed timestamps): the same scripts give the same bytes.
"""
import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--script-dir", type=Path, default=ROOT / "third_party" / "th123ai" / "script")
    ap.add_argument("--out", type=Path, default=ROOT / "python" / "soku_ai" / "th123ai_scripts.zip")
    a = ap.parse_args()
    files = sorted(p for p in a.script_dir.iterdir() if p.is_file())
    index = [[f"f/{i:03d}", p.name] for i, p in enumerate(files)]
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def add(name, data):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
        add("index.json", json.dumps(index, ensure_ascii=True, indent=0).encode("ascii"))
        for (entry, _), p in zip(index, files):
            add(entry, p.read_bytes())
    print(f"wrote {a.out}: {len(files)} files, {sum(p.stat().st_size for p in files)} -> {a.out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
