"""Record branch guards and same-state action changes in original Quint-HR."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import csv
from functools import lru_cache
import io
import multiprocessing as mp
import os
from pathlib import Path
import sys

import torch
from blackjack import Player

from .adapters import ROOT,make,prepare
from .design import QUINT,Spec,opponents
from .engine import ShoeEmpty,run,trace_hash
from .run import atomic

RESULT=ROOT/"round6/results"
RULES={
    "qhr_budget": {
        "if label in":("Reach","tested"),
        'price,limit,label=native,ceiling,"Reach"':("Reach","entered"),
        "if len(close)>=2":("Pursuit","tested"),
        'label = "Pursuit"':("Pursuit","entered"),
        "if len(above)<=2":("Protect","tested"),
        'label = "Protect"':("Protect","entered"),
        'limit = min(limit,cushion)':("Protect","double_cap"),
        "if a.t == 100:":("Final","tested"),
        "return (*qhr_end.choose":("Final","entered"),
    },
    "qh_budget": {
        "if alternative and not uncertain:":("Mirror","tested"),
        'return alternative, "Cloud"':("Mirror","entered"),
        'if alternative and not uncertain and not drawdown':("Mirror","tested"),
        'bid, label = alternative, "Mirror"':("Mirror","entered"),
        "if bid > limit":("Budget","tested"),
        "if t >= 98 and quotes":("Budget","entered"),
        "if shock or uncertain or drawdown":("Drawdown","tested"),
        "owner = \"Cloud\"":("Drawdown","cloud_gate"),
    },
    "qh_play": {
        'if (t in (98, 99)':("Swerve","tested"),
        "return _solve(a, allowed, 'Swerve'":("Swerve","entered"),
        "if informative or tight":("Balance","tested"),
        "return _solve(a, allowed, 'Balance'":("Balance","entered"),
        "estimate = _count(a":("Count","tested"),
        "return _solve(a, allowed, 'Count'":("Count","entered"),
    },
    "qhr_play": {
        "if (t not in (97":("CloseRank","tested"),
        "return qh_play._solve(a, allowed, 'CloseRank'":("CloseRank","entered"),
    },
    "qh_adapt": {
        "if shock or not matched":("Shock","tested"),
    },
    "frontier": {
        "if kind not in":("Weigh","tested"),
        "if protect:":("Weigh","protect"),
    },
}
VARIANTS=("Mirror","Reach","Pursuit","Protect","CloseRank","Swerve","Balance","Count",
          "Budget","Shock","Final","Drawdown","Weigh")


def markers(sandbox):
    found={}
    for mod,lines in RULES.items():
        path=sandbox/"quint"/f"{mod}.py"
        source=path.read_text(encoding="utf-8").splitlines()
        mapped={}
        for pattern,label in lines.items():
            where=[i for i,line in enumerate(source,1) if line.strip().startswith(pattern)]
            assert where,(mod,pattern)
            if mod=="frontier" and label[1]=="protect":
                where=where[:1]
            for line in where:mapped[line]=label
        found[str(path)]=mapped
    return found


class Probe(Player):
    def __init__(self,original,variants,cloud,watches):
        self.original=original
        self.variants=variants
        self.cloud=cloud
        self.counts=Counter()
        @lru_cache(maxsize=None)
        def file(code):
            return watches.get(code.co_filename)

        def local(frame,event,arg):
            if event=="line":
                line=file(frame.f_code).get(frame.f_lineno)
                if line:
                    name,kind=line
                    if name=="Weigh" and frame.f_locals.get("kind")!="Weigh":return local
                    if name=="Drawdown" and kind=="cloud_gate" and not frame.f_locals.get("drawdown"):
                        return local
                    self.counts[line]+=1
                    if name=="Shock" and frame.f_locals.get("shock"):
                        self.counts[name,"entered"]+=1
            return local

        def global_(frame,event,arg):
            return local if file(frame.f_code) else None

        self.tracer=global_

    def act(self,obs):
        stage=obs["stage"]
        timed=stage in ("bet","first_act","act")
        if timed:sys.settrace(self.tracer)
        try:
            actual=self.original.act(obs)
        finally:
            if timed:sys.settrace(None)
        base=self.cloud.act(obs)
        for module,policy in self.variants.items():
            modified=policy.act(obs)
            if timed:
                self.counts[module,f"compared_{stage}"]+=1
                self.counts[module,f"changed_{stage}"]+=int(actual!=modified)
                self.counts[module,f"changed_vs_cloud_{stage}"]+=int(actual!=modified and actual!=base)
        return actual


def one(task):
    i,sandbox=task
    seed=1741000000+i
    specs=[Spec(QUINT,seed)]+opponents(i%24,seed,5)
    players=[make(s,j) for j,s in enumerate(specs)]
    p=Probe(players[0],{k:make(Spec("no_"+k,seed),0) for k in VARIANTS},
            make(Spec("Cloud",seed),0),markers(sandbox))
    try:
        with open(os.devnull,"w") as quiet,redirect_stdout(quiet):
            observed=run(specs,seed,trace=True,existing=[p,*players[1:]])
            baseline=run(specs,seed,trace=True)
    except ShoeEmpty:
        return seed,None
    assert trace_hash(observed)==trace_hash(baseline),seed
    return seed,p.counts


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sandbox",type=Path,required=True)
    p.add_argument("--count",type=int,default=48)
    p.add_argument("--jobs",type=int,default=2)
    a=p.parse_args()
    sandbox=a.sandbox.resolve()
    prepare(sandbox)
    os.chdir(sandbox)
    torch.set_num_threads(1)
    total=Counter();failed=[]
    with ProcessPoolExecutor(a.jobs,mp_context=mp.get_context("fork")) as pool:
        for seed,result in pool.map(one,[(i,sandbox) for i in range(a.count)]):
            if result is None:failed.append(seed)
            else:total.update(result)
    f=io.StringIO(newline="")
    w=csv.writer(f,lineterminator="\n")
    w.writerow(("module","statistic","count","games","failed_seeds"))
    for (name,key),n in sorted(total.items()):
        w.writerow((name,key,n,a.count-len(failed)," ".join(map(str,failed))))
    atomic(RESULT/"module_branch_audit.csv",f.getvalue().encode())
    print(f"{a.count-len(failed)} behavior-equivalent official games, {len(failed)} failures",flush=True)


if __name__=="__main__":
    main()
