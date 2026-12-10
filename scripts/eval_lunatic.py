"""Evaluate a BC/PPO policy on a fixed native roster; includes startup/clean exit."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from soku_ai.evaluation import evaluate, ROSTER
from soku_ai.policy import positive_aggression


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--p1-char",type=int,choices=range(20),default=0)
    neural=p.add_mutually_exclusive_group()
    neural.add_argument("--target",help="neural opponent checkpoint instead of COM")
    neural.add_argument("--eval-pool",nargs="+",help="round-robin neural opponents instead of COM")
    p.add_argument("--aggression",type=positive_aggression,default=1.)
    p.add_argument("--target-char",type=int,choices=range(20),help="override the neural opponent character")
    p.add_argument("--matches",type=int,default=8)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--difficulty",type=int,choices=range(4),default=3)
    p.add_argument("--opponents",type=lambda s:tuple(map(int,s.split(","))),default=ROSTER)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--temperature",type=float,default=1.,help="evaluated policy direction temperature")
    p.add_argument("--btn-temperature",type=float,default=1.,help="evaluated policy button temperature")
    p.add_argument("--use-macro",action="store_true")
    p.add_argument("--deterministic",action="store_true")
    p.add_argument("--output",type=Path,default=Path("data/eval_lunatic.json"))
    args=vars(p.parse_args())
    output=args.pop("output")
    r=evaluate(**args)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf8")
    print("game  opponent  score   frames  perfect   move H    top3   empty spirit")
    for row in r.pop("matches"):
        a,b=row["score"]
        print(f"{row['index']+1:4}  {row['opponent']:8}  {a}:{b}  {row['frames']:7}  "
              f"{row['perfect_rounds']:7}  {row['entropy']:7.3f}  {row['top3']:6.1%}  {row['empty_spirit_rate']:9.1%}")
    print(json.dumps(r,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
