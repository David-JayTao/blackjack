"""Run fixed, restartable seed blocks using the official game loop."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import csv
from dataclasses import replace
import fcntl
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .adapters import prepare, make, ROOT
from .ablate import VARIANTS
from .design import FLEX,QUINT,SWISS,FAMILIES,POP,MIX,Spec,novel_opponents,opponents,rng,seed_for
from .engine import run,ShoeEmpty

BASE=ROOT/"round6"
FIELDS=("phase","family","index","seed","seating","arm","rank","place","first","sole","share","top2","top3","top5","last","zero","cash","up","tie","down","games","worlds_run","strong","strong_rank","r1","r2","r3","r4","r5")
OUT=None
SMALL_ABL=("Flex","Quint-HR","Cloud","no_CloseRank","no_Hand","no_Budget","no_Final",
           "cloud_only","quint_upper","flex_upper")
COMBOS=("Flex","Quint-HR","no_Budget_Final","no_Reach_Pursuit","no_Protect_CloseRank","no_Mirror_Shock")


def mean(x):
    return sum(x)/len(x) if x else 0.


def group(g,ids,other):
    ranks=g["rank"]; money=g["cash"]
    nfirst=ranks.count(1)
    vector=[ranks[i] for i in ids]
    d=[ranks[j]-ranks[i] for i in ids for j in other]
    return dict(rank=mean(vector),place=mean(vector),first=mean([r==1 for r in vector]),
        sole=mean([r==1 and nfirst==1 for r in vector]),share=mean([(r==1)/nfirst for r in vector]),
        top2=mean([r<=2 for r in vector]),top3=mean([r<=3 for r in vector]),
        top5=mean([r<=5 for r in vector]),last=mean([r==max(ranks) for r in vector]),
        zero=mean([money[i]<=0 for i in ids]),cash=mean([money[i] for i in ids]),
        up=mean([x>0 for x in d]),tie=mean([x==0 for x in d]),down=mean([x<0 for x in d]),
        games=1)


def name(n,seed,tag):
    return Spec(n,int(rng(seed,817,tag).integers(2**31)))


def game(spec,seed,mirror=False,mode="tape",watched=(),rules=(6,60,100,1000)):
    return run(spec,seed,mode,mirror,watched,fast=mode!="native",rules=rules)


def row(phase,k,j,s,mirror,n,g):
    return dict(phase=phase,family=k,index=j,seed=s,seating=int(mirror),arm=n,**g)


def trace_summary(result, key, counts):
    t=result["players"][0].inner
    for turn,quotes,decision,dd,sh,mir,alt in t.telemetry:
        b,owner,limit,label,_=decision
        counts[(key,turn,"bet_total","all")]+=1
        for i,price in enumerate(quotes):
            counts[(key,turn,"quote_sum",tuple(t.experts)[i])]+=price
        counts[(key,turn,"route",label)]+=1
        counts[(key,turn,"owner",owner)]+=1
        counts[(key,turn,"disagree","any")]+=int(len(set(quotes))>1)
        counts[(key,turn,"diff_cloud","any")]+=int(b!=quotes[0])
        counts[(key,turn,"diff_flex","any")]+=int(b!=quotes[3])
        counts[(key,turn,"mirror_condition","match")]+=int(mir)
        counts[(key,turn,"mirror_condition","priced")]+=int(alt>0)
        counts[(key,turn,"shock","true")]+=int(sh)
        counts[(key,turn,"drawdown","true")]+=int(dd)
    for turn,label in enumerate(t.play_route,start=1):
        counts[(key,turn,"hand_route",label)]+=1
    counts[(key,0,"hand_changes","vs_cloud")]+=t.play_changes


def direct(phase,k,j,s):
    if phase=="e1":
        nf=[3,1,5,2,4][k]
        spec=[name(FLEX,s,i) for i in range(nf)]+[name(QUINT,s,i+nf) for i in range(6-nf)]
        a=list(range(nf));b=list(range(nf,6))
    else:
        spec=[name(FLEX,s,0),name(QUINT,s,1)]+opponents(k,s,4)
        a=[0];b=[1]
    lines=[]
    for m in (False,True):
        g=game(spec,s,mirror=m)
        lines.extend([row(phase,k,j,s,m,FLEX,group(g,a,b)),row(phase,k,j,s,m,QUINT,group(g,b,a))])
    return lines


def replace_pair(phase,k,j,s,counts, series):
    opp=novel_opponents(k,s) if phase=="generalize" else opponents(k,s,5)
    arms=(FLEX,QUINT)
    if phase=="abl":
        arms=VARIANTS
    if phase=="abl_holdout":
        arms=SMALL_ABL
    if phase=="abl_combo":
        arms=COMBOS
    trace=phase=="e3" and j%16==0
    kind="native" if phase=="native" else "tape"
    setup=(6,60,100,1000)
    if phase=="ood":
        setup=[(4,50,100,900),(8,72,100,1300),(6,80,90,1000)][j%3]
    lines=[]; ss=[]; cs=Counter()
    for arm in arms:
        actual="observe" if arm==QUINT and trace else arm
        g=game([name(actual,s,0)]+opp,s,mode=kind,watched=(0,) if trace else (),rules=setup)
        lines.append(row(phase,k,j,s,False,arm,group(g,[0],[1,2,3,4,5])))
        if trace:
            ss.append(g["series"][0])
            if arm==QUINT:
                trace_summary(g,k,cs)
    if trace:
        counts.update(cs)
        series.append((k,j,s,ss))
    return lines


def make_population(k,seed,n):
    gen=rng(seed,524)
    specs=[]
    pool=POP[k]
    for i in range(n):
        family=pool[int(gen.integers(len(pool)))]
        spec=opponents(family,seed+811*i,1)[0]
        specs.append(spec)
    order=gen.permutation(n).tolist()
    return specs,order


def tournament(k,seed,label,n=30,random_ties=False,memo=None):
    specs,order=make_population(k,seed,n)
    tested={0:FLEX,1:QUINT} if label=="joint" else {0:label}
    for idx,arm in tested.items():
        specs[idx]=name(arm,seed,idx)
    points=[0]*n; games=[0]*n
    stats={i:Counter() for i in tested}
    prior_byes=set()
    rounds={i:[] for i in tested}
    worlds_run=0
    for r in range(5):
        order=sorted(order,key=lambda i:(i not in prior_byes,
             points[i]/games[i] if games[i] else 0,
             rng(seed,834,r,i).random() if random_ties else 0))
        limit=n//6*6
        prior_byes=set(order[limit:])
        start=points.copy(); played=games.copy()
        for tab in range(n//6):
            ids=order[6*tab:6*tab+6]
            for j in range(20):
                # A collision-free map for the physical shoe stream. Round
                # and table strides exceed the largest configured cohort.
                s=seed*1024+r*128+tab*20+j
                key=(s,tuple(ids))
                if memo is not None and 0 not in ids and key in memo:
                    g=memo[key]
                else:
                    local=[replace(specs[i],seed=s*64+i) for i in ids]
                    g=game(local,s)
                    worlds_run+=1
                    if memo is not None and 0 not in ids:
                        memo[key]={k:g[k] for k in ("rank","cash")}
                rank=g["rank"]
                for seat,i in enumerate(ids):
                    score=rank[seat]
                    points[i]+=score
                    games[i]+=1
                    if i in tested:
                        z=stats[i]; nf=rank.count(1)
                        z["first"]+=score==1;z["sole"]+=score==1 and nf==1
                        z["share"]+=(score==1)/nf;z["top2"]+=score<=2
                        z["zero"]+=g["cash"][seat]<=0;z["cash"]+=g["cash"][seat]
                        if tab==0 and r:
                            z["strong"]+=1
                            z["strong_rank"]+=score
        for i in tested:
            rounds[i].append((points[i]-start[i])/(games[i]-played[i]) if played[i]<games[i] else float("nan"))
    scores=[points[i]/games[i] for i in range(n)]
    places=[1+sum(x<r for x in scores) for r in scores]
    result={}
    for i,arm in tested.items():
        z=stats[i]; place=places[i]; winners=places.count(1)
        result[arm]=dict(rank=scores[i],place=place,first=z["first"]/games[i],
          sole=float(place==1 and winners==1),share=(place==1)/winners,
          top2=place<=2,top3=place<=3,top5=place<=5,last=place>=n-4,
          zero=z["zero"]/games[i],cash=z["cash"]/games[i],games=games[i],worlds_run=worlds_run,
          strong=z["strong"],strong_rank=z["strong_rank"]/z["strong"] if z["strong"] else "",
          **{f"r{j+1}":v for j,v in enumerate(rounds[i])})
    if label=="joint":
        f,q=places[:2]
        result[FLEX].update(up=int(f<q),tie=int(f==q),down=int(f>q))
        result[QUINT].update(up=int(q<f),tie=int(f==q),down=int(q>f))
    return result


def swiss(phase,k,j,s):
    if phase=="swiss_joint":
        result=tournament(k,s,"joint")
    else:
        size,tie=(25,True) if phase=="swiss_sens" else (30,False)
        result={}
        memo={}
        for a in (FLEX,QUINT):
            result.update(tournament(k,s,a,size,tie,memo))
    return [row(phase,k,j,s,False,n,g) for n,g in result.items()]


def atomic(path,payload):
    target=path.with_suffix(path.suffix+".tmp")
    with target.open("wb") as f:
        f.write(payload)
        f.flush();os.fsync(f.fileno())
    target.replace(path)


def worker(task):
    phase,k,start,end,sandbox,root=task
    dest=Path(root)/phase
    dest.mkdir(parents=True,exist_ok=True)
    tag=f"{k:02d}_{start:06d}"
    complete=dest/(tag+".done")
    if complete.exists():
        return None
    csv_output=io.StringIO(newline="")
    w=csv.DictWriter(csv_output,fieldnames=FIELDS,lineterminator="\n");w.writeheader()
    counts=Counter();series=[];failed=[];begin=time.perf_counter()
    with open(os.devnull,"w") as quiet,redirect_stdout(quiet):
        for j in range(start,end):
            s=seed_for(phase,k,j)
            try:
                if phase in ("e1","e2"):
                    batch=direct(phase,k,j,s)
                elif phase.startswith("swiss"):
                    batch=swiss(phase,k,j,s)
                else:
                    batch=replace_pair(phase,k,j,s,counts,series)
            except ShoeEmpty:
                failed.append({"index":j,"seed":s,"reason":"official_shoe_empty"})
            else:
                w.writerows(batch)
    payload=csv_output.getvalue().encode()
    atomic(dest/(tag+".csv"),payload)
    if series:
        s=np.asarray([v[3] for v in series],dtype=np.float32)
        buffer=io.BytesIO();np.savez_compressed(buffer,ids=np.asarray([v[:3] for v in series]),series=s)
        atomic(dest/(tag+".npz"),buffer.getvalue())
        atomic(dest/(tag+".routes.json"),json.dumps([[*k,v] for k,v in sorted(counts.items())]).encode())
    info=dict(phase=phase,family=k,start=start,end=end,valid=end-start-len(failed),failed=failed,
              wall_s=time.perf_counter()-begin,sha256=hashlib.sha256(payload).hexdigest())
    atomic(complete,json.dumps(info,indent=2).encode())
    return info


def initializer(sandbox):
    prepare(Path(sandbox))
    os.chdir(sandbox)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("pilot","e1","e2","e3","native","swiss_pair","swiss_joint","swiss_sens",
                                    "abl","abl_holdout","abl_combo","ood","generalize"))
    p.add_argument("--count",type=int,required=True,help="predeclared seed clusters per family")
    p.add_argument("--families",type=int,nargs="+")
    p.add_argument("--jobs",type=int,default=8)
    p.add_argument("--chunk",type=int,default=40)
    p.add_argument("--sandbox",type=Path,required=True)
    p.add_argument("--out",type=Path,default=BASE/"results/shards")
    a=p.parse_args()
    base_families=5 if a.phase=="e1" else 6 if a.phase.startswith("swiss") or a.phase=="generalize" else 24
    families=a.families or list(range(base_families))
    output=a.out.resolve()
    output.mkdir(parents=True,exist_ok=True)
    with (output/f"{a.phase}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        execute(a,output,families)


def execute(a,output,families):
    sig=dict(phase=a.phase,n=a.count,families=families,chunk=a.chunk)
    signature=output/f"{a.phase}.config.json"
    if signature.exists():
        assert json.loads(signature.read_text())==sig, "resume requires the frozen seed layout"
    else:
        atomic(signature,json.dumps(sig,indent=2).encode())
    sandbox=a.sandbox.resolve()
    prepare(sandbox)
    torch.set_num_threads(1)
    # Fork after pre-warming read-only weights; no pool is used inside agents.
    try:
        with open(os.devnull,"w") as quiet,redirect_stdout(quiet):
            make(Spec(FLEX,0),0);make(Spec(QUINT,0),0)
    except Exception:
        raise
    tasks=[(a.phase,k,j,min(j+a.chunk,a.count),str(sandbox),str(output))
           for j in range(0,a.count,a.chunk) for k in families]
    tasks=[t for t in tasks if not (output/t[0]/f"{t[1]:02d}_{t[2]:06d}.done").exists()]
    print("phase",a.phase,"pending",len(tasks),"workers",a.jobs,flush=True)
    with ProcessPoolExecutor(a.jobs,mp_context=mp.get_context("fork"),
             initializer=initializer,initargs=(str(sandbox),)) as pool:
        for f in as_completed([pool.submit(worker,q) for q in tasks]):
            v=f.result()
            if v is not None:
                print(json.dumps({k:x for k,x in v.items() if k!="failed"}),flush=True)


if __name__=="__main__":
    main()

