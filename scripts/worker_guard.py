"""Compatibility import for the standalone replay launcher."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from soku_ai.worker import owned_game
