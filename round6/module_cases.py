"""Isolate the active module at a real public state, then keep Quint continuation fixed."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from .adapters import make,prepare,ROOT
from .cases import Two,LAYER
from .design import Spec,FLEX,QUINT,opponents,rng
from .engine import run,ShoeEmpty
from .run import atomic

OUT=ROOT/"round6/results/module_cases"


class Three(Two):
    def __init__(self,original,alternative,case,drop):
        super().__init__(*original,case["prefix"],(case["hand"],case["stage"]),1,1)
        self.alternative=alternative
        self.drop=drop
        self.new=None
        self.old=None
    def act(self,o):
        orig=super().act(o)
        modified=self.alternative.act(o)
        if (self.t,o["stage"])==self.target:
            self.old=orig
            self.new=modified
            return modified if self.drop else orig
        return orig


def trial(params):
    c,arm,rep,block,drop=params
    s=c["seed"]
    specs=[Spec(FLEX,s)]+opponents(c["family"],s,5)
    players=[make(v,i) for i,v in enumerate(specs)]
    player=Three([players[0],make(Spec(QUINT,s+1),0)],
                 make(Spec(arm,s+1),0),c,drop)
    seed=int(rng(s,901,block,rep,c["hand"]).integers(2**32,dtype=np.uint32))
    when=(c["hand"],seed) if c["stage"]=="bet" else (c["hand"],seed,"first_act")
    try:
        with open(os.devnull,"w") as quiet,redirect_stdout(quiet):
            result=run(specs,s,existing=[player,*players[1:]],future=when)
    except ShoeEmpty:
        return (rep,int(drop),None,None,None)
    assert player.snap==c["public_hash"]
    assert player.old==c["second"]
    return (rep,int(drop),result["rank"][0],player.old,player.new)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sandbox",type=Path,required=True)
    p.add_argument("--count",type=int,default=48)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--extend",action="store_true")
    a=p.parse_args()
    sandbox=a.sandbox.resolve()
    prepare(sandbox);os.chdir(sandbox);torch.set_num_threads(1)
    make(Spec(QUINT,0),0)
    scan=json.loads((ROOT/"round6/results/cases/scan.json").read_text())
    cases={}
    for r in scan["rows"]:
        k=r["route"]
        if k in LAYER and k not in cases:
            cases[k]=r
    OUT.mkdir(exist_ok=True,parents=True)
    if a.extend:
        cases={k:cases[k] for k in ("Reach","Protect","Budget")}
    details={}
    with ProcessPoolExecutor(a.jobs,mp_context=mp.get_context("fork")) as pool:
        for route,c in cases.items():
            prefix="extended_" if a.extend else ""
            path=OUT/f"{prefix}{route}.json"
            if path.exists():
                records=json.loads(path.read_text())
            else:
                detect=trial((c,LAYER[route],0,1,False))
                if detect[-1] is None or detect[-1]==detect[-2]:
                    records=[detect]
                else:
                    count,block=(192,3) if a.extend else (a.count,2)
                    records=list(pool.map(trial,[(c,LAYER[route],r,block,d) for r in range(count) for d in (False,True)]))
                atomic(path,json.dumps(records).encode())
            details[route]=(c,records)
    with (OUT/("extended.csv" if a.extend else "summary.csv")).open("w",newline="") as f:
        fields="route seed hand stage original ablated pairs effect_of_module lo95 hi95".split()
        w=csv.writer(f,lineterminator="\n");w.writerow(fields)
        for route,(c,records) in details.items():
            pair=defaultdict(dict)
            first,second=records[0][-2:]
            for rep,drop,rank,*_ in records:
                if rank is not None:pair[rep][drop]=rank
            d=np.array([v[1]-v[0] for v in pair.values() if len(v)==2])
            boot=np.random.default_rng(411).choice(d,(10000,len(d))).mean(axis=1) if len(d) else []
            w.writerow([route,c["seed"],c["hand"],c["stage"],first,second,len(d),
                        *( [d.mean(),*np.quantile(boot,[.025,.975])] if len(d) else ["","",""])])
    print("Verified module interventions",len(details))


if __name__=="__main__":
    main()

