"""Audit actual runtime calls and preserved assets using isolated samples."""
import argparse
from contextlib import redirect_stdout
import cProfile
import csv
import os
from pathlib import Path
import pstats

from .adapters import ROOT,prepare,make
from .design import FLEX,QUINT,Spec,opponents
from .engine import run,ShoeEmpty


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sandbox",type=Path,required=True)
    p.add_argument("--games",type=int,default=24)
    a=p.parse_args()
    sandbox=a.sandbox.resolve();prepare(sandbox);os.chdir(sandbox)
    profile=cProfile.Profile()
    with open(os.devnull,"w") as quiet,redirect_stdout(quiet):
        profile.enable()
        for j in range(a.games):
            seed=1750000000+j
            spec=[Spec(QUINT,seed),Spec(FLEX,seed+1)]+opponents(j%24,seed,4)
            try:
                run(spec,seed)
            except ShoeEmpty:
                pass
        profile.disable()
    res=pstats.Stats(profile).stats
    with (ROOT/"round6/results/model_calls.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("file","line","function","calls","self_seconds","cumulative_seconds"))
        for (name,line,fn),(prim,calls,own,total,_) in sorted(res.items()):
            src=Path(name)
            if src.is_relative_to(sandbox/"quint"):
                w.writerow((src.name,line,fn,calls,own,total))
    print("profiled actual function calls through the six-expert graph")


if __name__=="__main__":
    main()

