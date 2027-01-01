"""Public-prefix replay and shared-continuation counterfactuals."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch
from blackjack import Player

from .adapters import ROOT, make, prepare
from .design import FLEX,QUINT,Spec,opponents,rng,seed_for
from .engine import run,ShoeEmpty,snapshot
from .run import atomic

OUT=ROOT/"round6/results/cases"
LAYER={"Pursuit":"no_Pursuit","Reach":"no_Reach","Mirror":"no_Mirror",
       "Protect":"no_Protect","CloseRank":"no_CloseRank","Swerve":"no_Swerve",
       "Balance":"no_Balance","Count":"no_Count","Budget":"no_Budget"}


class Two(Player):
    """Both strategies observe the same actual public stream through the fork."""
    def __init__(self, first, second, prefix, target=None, arm=None, fixed=None):
        self.first=first
        self.second=second
        self.prefix=prefix
        self.target=target
        self.arm=arm
        self.fixed=fixed
        self.cases=[]
        self.log=hashlib.sha256()
        self.closed=False
        self.snap=None
        self.t=0

    def act(self,o):
        stage=o["stage"]
        a=self.first.act(o);b=self.second.act(o)
        if stage=="bet":
            self.t+=1
        h=self.t
        if not self.closed:
            self.log.update(repr(snapshot(o)).encode())
        if stage=="bet" and h in (65,80,92,93,96,97,98,99,100):
            cash=self.first.cash
            peers=list(self.first.prev)
            obs=[self.first.est[i] for i in peers]
            bets=[e.last for e in obs]
            means=sorted([e.mu for e in obs],reverse=True)
            gap=cash-means[0] if means else 0.
            rank=1+sum(m>cash for m in means)
            lead2=(rank==2 and gap>=-25)
            categories=[]
            if gap>100:categories.append("large_lead")
            if 0<gap<=20:categories.append("slight_lead")
            if sum(abs(m-cash)<=30 for m in means)>=3:categories.append("tight_table")
            if lead2:categories.append("near_first")
            if rank in (3,4):categories.append("middle")
            if cash<150:categories.append("near_ruin")
            if gap<-200:categories.append("far_behind")
            if rank==6 and any(cash+2*x>=means[-1] for x in (a,b)):categories.append("last_with_path")
            if sum(x>=60 for x in bets)>=2:categories.append("multiple_large_bets")
            if bets and max(bets)>=80 and self.first.smooth<15:categories.append("sudden_spike")
            if bets and max(bets)==1 and self.first.smooth>=8:categories.append("sudden_quiet")
            if bets and max(bets)==1 and self.first.age>=10:categories.append("persistently_small")
            owner=getattr(self.second,"owner","")
            route=getattr(self.second,"route",[])
            mode=route[-1] if route else ""
            if getattr(self.second,"_losses",0)>=2:categories.append("recent_losses")
            if self.first.cash>=self.older+3:categories.append("recent_gain")
            if max((e.var for e in obs),default=0)>=100:categories.append("uncertain_observation")
            if sum(cash+max(a,b)>=m>cash for m in means)>=2:categories.append("jump_tiers")
            self.older=self.first.cash
            if mode in LAYER:categories.append("module_"+mode)
            if a!=b:
                self.cases.append(dict(hand=h,stage=stage,first=int(a),second=int(b),cash=cash,rank=rank,
                    bets=bets,lead=gap,categories=categories,route=mode,owner=owner,public_hash=self.log.hexdigest()))
        if stage=="meta":
            self.older=1000
        if stage=="first_act" and h>=97 and a!=b:
            special=getattr(self.second,"play_route",[])
            label=special[-1] if special else ""
            self.cases.append(dict(hand=h,stage=stage,first=a,second=b,cash=self.first.cash,rank=0,
                      bets=[],lead=0,categories=["hand_disagreement","double_leverage"] if "Double" in (a,b)
                                   else ["hand_disagreement"],route=label,owner="",
                      public_hash=self.log.hexdigest()))
        if self.target is not None and (h,stage)==self.target:
            self.snap=self.log.hexdigest()
            self.closed=True
            if self.fixed is not None:
                return (a,b)[self.fixed]
        use=self.arm if self.closed and self.arm is not None else self.prefix
        return (a,b)[use]


def discover_one(task):
    j=task
    k=j%24;s=seed_for("case",k,j)
    spec=[Spec(FLEX,s)]+opponents(k,s,5)
    inner=[make(z,i) for i,z in enumerate(spec)]
    a=Two(inner[0],make(Spec(QUINT,s+1),0),j%2)
    try:
        with open(os.devnull,"w") as quiet, redirect_stdout(quiet):
            run(spec,s,existing=[a,*inner[1:]])
    except ShoeEmpty:
        return [],0,s
    return [dict(seed=s,family=k,j=j,prefix=j%2,**c) for c in a.cases],len(a.cases),None


def rollout(task):
    c,rep,block,kind,arm,opposed=task
    s,k,first=c["seed"],c["family"],c["prefix"]
    draws=int(rng(s,906,block,rep,c["hand"]).integers(2**32,dtype=np.uint32))
    spec=[Spec(FLEX,s)]+opponents(k,s,5)
    inn=[make(z,i) for i,z in enumerate(spec)]
    a=Two(inn[0],make(Spec(QUINT,s+1),0),first,(c["hand"],c["stage"]),
          arm if kind=="complete" else 0,None if kind=="complete" else arm)
    try:
        with open(os.devnull,"w") as quiet,redirect_stdout(quiet):
            g=run(spec,s,existing=[a,*inn[1:]],future=(c["hand"],draws) if c["stage"]=="bet" else
                  (c["hand"]+1,draws))
    except ShoeEmpty:
        return [rep,kind,arm,None]
    # Replayed identical callback inputs through the intervention. For a
    # hand action we hold this opening and its remaining actual sequence.
    assert a.snap==c["public_hash"],(s,c["hand"],c["stage"],a.snap)
    return [rep,kind,arm,g["rank"][0],g["cash"][0]]


def select_unique(rows, cap):
    bycat={}
    for c in rows:
        for cat in c["categories"]:
            if cat not in bycat:
                bycat[cat]=c
    result=[]
    used=set()
    for c in bycat.values():
        key=(c["seed"],c["hand"],c["stage"])
        if key not in used:
            result.append(c)
            used.add(key)
    return result[:cap]


def trailing_candidates(rows):
    return sorted((c for c in rows if c["hand"]==100 and c["stage"]=="bet"
                   and 2<=c["rank"]<=5 and c["first"]>=30 and c["second"]<.35*c["first"]
                   and -500<=c["lead"]<-10),key=lambda c:c["seed"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sandbox",type=Path,required=True)
    p.add_argument("--discover",type=int,default=240)
    p.add_argument("--futures",type=int,default=12)
    p.add_argument("--heldout",type=int,default=48)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--extend",action="store_true")
    p.add_argument("--final-leaders",action="store_true")
    p.add_argument("--final-trailers",action="store_true")
    args=p.parse_args()
    folder=args.sandbox.resolve()
    prepare(folder);os.chdir(folder);torch.set_num_threads(1)
    make(Spec(FLEX,0),0);make(Spec(QUINT,0),0)
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.jobs,mp_context=mp.get_context("fork")) as pool:
        scan=OUT/"scan.json"
        if scan.exists():
            prior=json.loads(scan.read_text()); rows=prior["rows"];fail=prior["fail"]
        else:
            done=list(pool.map(discover_one,range(args.discover)))
            rows=[c for r,_,_ in done for c in r]
            fail=[s for _,_,s in done if s is not None]
            atomic(scan,json.dumps(dict(n=args.discover,rows=rows,fail=fail)).encode())
        print("cases found",len(rows),"failed prefixes",len(fail),flush=True)
        if args.final_trailers:
            confirmed=[]
            for c in trailing_candidates(rows):
                path=OUT/f"trailer_confirm_{c['seed']}.json"
                if path.exists():
                    result=json.loads(path.read_text())
                else:
                    result=list(pool.map(rollout,[(c,rep,5,kind,arm,None)
                                for rep in range(96) for kind in ("current","complete") for arm in (0,1)]))
                    atomic(path,json.dumps(result).encode())
                confirmed.append(aggregate(c,result))
            dump(OUT/"trailers_confirmed.csv",confirmed)
            return
        if args.final_leaders:
            # Risk-direction search on actual final-hand leaders. The main
            # comparison is locked and these case continuations are separate.
            candidates=sorted((c for c in rows if c["hand"]==100 and c["stage"]=="bet"
                               and c["rank"]<=2 and c["second"]>2*c["first"]),
                              key=lambda c:(c["seed"],c["hand"]))[:12]
            assert candidates
            screened=[]
            for c in candidates:
                path=OUT/f"leader_screen_{c['seed']}.json"
                if path.exists():
                    result=json.loads(path.read_text())
                else:
                    result=list(pool.map(rollout,[(c,rep,3,"current",arm,None)
                                                  for rep in range(12) for arm in (0,1)]))
                    atomic(path,json.dumps(result).encode())
                screened.append(aggregate(c,result))
            dump(OUT/"leaders_screen.csv",screened)
            confirmed=[]
            for c in sorted(screened,key=lambda z:z["current_delta"])[:2]:
                path=OUT/f"leader_confirm_{c['seed']}.json"
                if path.exists():
                    result=json.loads(path.read_text())
                else:
                    result=list(pool.map(rollout,[(c,rep,4,kind,arm,None)
                        for rep in range(192) for kind in ("current","complete") for arm in (0,1)]))
                    atomic(path,json.dumps(result).encode())
                confirmed.append(aggregate(c,result))
            dump(OUT/"leaders_confirmed.csv",confirmed)
            return
        if args.extend:
            # Confirm the next two Flex-favoring screening candidates that
            # illustrate distinguishable late modules, using fresh futures.
            targets={(1710000048,97,"bet"),(1710800008,97,"bet")}
            selected=[c for c in rows if (c["seed"],c["hand"],c["stage"]) in targets]
            assert len(selected)==len(targets)
            extended=[]
            for c in selected:
                path=OUT/f"extended_{c['seed']}_{c['hand']}.json"
                if path.exists():
                    result=json.loads(path.read_text())
                else:
                    tasks=[(c,rep,2,kind,arm,None) for rep in range(192)
                           for kind in ("current","complete") for arm in (0,1)]
                    result=list(pool.map(rollout,tasks))
                    atomic(path,json.dumps(result).encode())
                extended.append(aggregate(c,result))
            dump(OUT/"extended.csv",extended)
            return
        selected=select_unique(rows,24)
        scores=[]
        for i,c in enumerate(selected):
            path=OUT/f"branches_{i:02d}.json"
            if path.exists():
                result=json.loads(path.read_text())
            else:
                result=list(pool.map(rollout,[(c,rep,0,kind,arm,None) for rep in range(args.futures)
                                              for kind in ("current","complete") for arm in (0,1)]))
                atomic(path,json.dumps(result).encode())
            a=aggregate(c,result)
            scores.append(a)
        summary=OUT/"exploratory.csv"
        dump(summary,scores)
        best=sorted(range(len(scores)),key=lambda i:scores[i]["current_delta"])
        indices=list(dict.fromkeys([best[0],best[-1],min(best,key=lambda i:abs(scores[i]["current_delta"]))]))
        confirmed=[]
        for i in indices:
            c=selected[i]
            path=OUT/f"confirm_{i:02d}.json"
            if path.exists():
                result=json.loads(path.read_text())
            else:
                result=list(pool.map(rollout,[(c,rep,1,kind,arm,None) for rep in range(args.heldout)
                                              for kind in ("current","complete") for arm in (0,1)]))
                atomic(path,json.dumps(result).encode())
            confirmed.append(aggregate(c,result))
        dump(OUT/"confirmed.csv",confirmed)


def aggregate(case,result):
    c={**case}
    for variant in ("current","complete"):
        pair={}
        for rep,group,arm,rank,*rest in result:
            if group==variant and rank is not None:
                pair.setdefault(rep,{})[arm]=rank
        differences=[p[0]-p[1] for p in pair.values() if len(p)==2]
        d=np.array(differences,dtype=float)
        c[variant+"_n"]=len(d)
        c[variant+"_delta"]=float(d.mean()) if len(d) else np.nan
        c[variant+"_se"]=float(d.std(ddof=1)/np.sqrt(len(d))) if len(d)>1 else np.nan
    return c


def dump(path,rows):
    buffer=io.StringIO(newline="")
    w=csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic(path,buffer.getvalue().encode())


if __name__=="__main__":
    main()

