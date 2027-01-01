"""Merge validated shards and summarize paired W/T/L and empirical risk."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .adapters import ROOT
from .analyze import METRICS,blocks,compare,sample_stat
from .design import FLEX,QUINT

OUT=ROOT/"round6/results"
SHARDS=OUT/"shards"


def derived(phase,data):
    if phase=="abl_holdout":
        filename="cost_tradeoffs.csv"
        groups=[("Cloud versus Flex","Cloud",FLEX,list(data.values())),
                ("Quint-HR versus Cloud",QUINT,"Cloud",list(data.values())),
                ("Quint-HR versus Flex",QUINT,FLEX,list(data.values()))]
    elif phase=="ood":
        filename="ood_rules.csv"
        labels=("4 decks / 50 guard / 100 hands / 900 chips",
                "8 decks / 72 guard / 100 hands / 1300 chips",
                "6 decks / 80 guard / 90 hands / 1000 chips")
        groups=[]
        for j,label in enumerate(labels):
            part=[]
            for family,(names,seeds,x) in data.items():
                mask=(seeds-1720000000-family*100000)%3==j
                part.append((names,seeds[mask],x[mask]))
            groups.append((label,FLEX,QUINT,part))
    else:
        return
    with (OUT/filename).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("test","arm","reference","n","arm_mean","reference_mean","difference","lo95","hi95","se"))
        for label,a,b,part in groups:
            row=compare(part,a,b,10000)[0]
            w.writerow([label,a,b,*row[1:8]])


def combine(phase):
    out=OUT/(phase+"_raw.csv.gz")
    temp=out.with_suffix(".tmp")
    files=sorted((SHARDS/phase).glob("*.done"))
    names=set()
    cached=[]
    worlds=0
    seen=set()
    for file in files:
        info=json.loads(file.read_text())
        data=file.with_suffix(".csv").read_bytes()
        assert hashlib.sha256(data).hexdigest()==info["sha256"],file
        f=csv.DictReader(data.decode().splitlines())
        names.update(f.fieldnames)
        rows=list(f)
        cached.append(rows)
        for row in rows:
            if phase=="swiss_joint":
                key=row["seed"]
                if key in seen:continue
                seen.add(key)
            if row.get("worlds_run"):
                worlds+=int(row["worlds_run"])
    with gzip.open(temp,"wt",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted(names),lineterminator="\n")
        w.writeheader()
        for rows in cached:w.writerows(rows)
    temp.replace(out)
    data,_=blocks(phase,SHARDS)
    if not data:
        return
    rank=[];prob=[];arm_risk={};intervals={}
    for k,(arms,seeds,x) in data.items():
        i,j=arms.index(FLEX),arms.index(QUINT)
        diff=x[:,i,0]-x[:,j,0]
        rank.extend(diff.tolist())
        prob.append([(diff<0).mean(),(diff==0).mean(),(diff>0).mean()])
    for label in (FLEX,QUINT):
        risks=[]
        columns=[METRICS.index(m) for m in ("rank","champion","top3")] if phase.startswith("swiss") else [0]
        measured=[]
        for _,(arms,seeds,x) in data.items():
            n=arms.index(label);r=x[:,n,0]
            # Worst tenth on a rank scale means the largest numerical ranks.
            worst=np.sort(r)[-max(1,round(len(r)*.10)):]
            risks.append([np.var(r),worst.mean(),x[:,n,10].mean(),x[:,n,11].mean()])
            measured.append(x[:,n,columns])
        arm_risk[label]=list(map(float,np.mean(risks,axis=0)))
        boot=sample_stat(measured)
        intervals[label]={METRICS[c]:np.quantile(boot[:,i],[.025,.975]).tolist()
                          for i,c in enumerate(columns)}
    r=dict(n=len(rank),rank_sd=float(np.std(rank,ddof=1)),
           f_t_q_equal_group=list(map(float,np.mean(prob,axis=0))),
           risk_fields=["rank_variance","mean_worst_tenth_rank","bankruptcy","final_cash"],
           arm_risk=arm_risk,intervals=intervals)
    if phase.startswith("swiss"):
        r["executed_valid_worlds"]=worlds
    elif phase in ("e1","e2","e3","native","ood","generalize"):
        r["executed_valid_worlds"]=2*len(rank)
    (OUT/(phase+"_risk.json")).write_text(json.dumps(r,indent=2),encoding="utf-8")
    derived(phase,data)
    print(phase,len(rank),"wrote",out.name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phases",nargs="+")
    for q in p.parse_args().phases:combine(q)

