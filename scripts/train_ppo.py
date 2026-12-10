"""Run from the project checkout without installing the package."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from soku_ai.train_ppo import parser, train

if __name__=="__main__":
    train(parser().parse_args())
