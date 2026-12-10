"""Linux launcher for soku_ai.train_ppo: worker processes must be spawned, not forked, once torch has threads."""
import multiprocessing as mp
import runpy
import sys

if __name__ == "__main__":
    mp.set_start_method("spawn")
    sys.argv = ["soku_ai.train_ppo", *sys.argv[1:]]
    runpy.run_module("soku_ai.train_ppo", run_name="__main__", alter_sys=True)
