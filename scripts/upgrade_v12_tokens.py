"""Alias of scripts/upgrade_v12_knowledge.py (the first version only added the object activation dims):

  python scripts/upgrade_v12_tokens.py SRC DST [--check-frames N] [--old-code <tree>/python]
"""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("upgrade_v12_knowledge.py")), run_name="__main__")
