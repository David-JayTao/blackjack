"""Summarize a fixed every-sixteenth-prefix sample of E3's completed pairs."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .adapters import ROOT
from .design import FLEX,QUINT,FAMILIES

OUT=ROOT/"round6/results"
SHARDS=OUT/"shards/e3"
FIELDS=("cash","rank","bet","fraction","drawdown","zero","double","surrender","hit","stand","gain","active")
PHASES=(("1–64",0,64),("65–80",64,80),("81–92",80,92),("93–96",92,96),
        ("97",96,97),("98",97,98),("99",98,99),("100",99,100))


def csvwrite(name,header,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    fragments=[];indexes=[];routes=Counter()
    for p in sorted(SHARDS.glob("*.done")):
        q=p.with_suffix(".npz")
        if not q.exists():
            continue
        with np.load(q,allow_pickle=False) as a:
            fragments.append(a["series"])
            indexes.extend(a["ids"].tolist())
        for *key,val in json.loads(p.with_suffix(".routes.json").read_text()):
            routes[tuple(key)]+=val
    if not fragments:
        print("No E3 telemetry")
        return
    x=np.concatenate(fragments)
    assert x.shape[1:]==(2,100,len(FIELDS))
    idx=np.array(indexes)
    assert np.unique(idx[:,2]).size==len(idx)
    label=[FLEX,QUINT]
    path=[]
    for a,name in enumerate(label):
        for t in range(100):
            v=x[:,a,t]
            mean=v.mean(axis=0)
            q=np.quantile(v[:,0],[.1,.25,.5,.75,.9])
            path.append((name,t+1,len(x),*mean,*q))
    csvwrite("hands.csv",("arm","hand","pairs",*FIELDS,"cash_p10","cash_p25","cash_p50","cash_p75","cash_p90"),path)
    stage=[]
    for a,name in enumerate(label):
        for phase,l,h in PHASES:
            v=x[:,a,l:h]
            start_rank=x[:,a,l-1,1] if l else np.ones(len(x))
            rank=v[:,-1,1]
            cash=v[:,-1,0]
            q=np.quantile(cash,[.1,.5,.9])
            action=v[:,:,6:10].sum(axis=(0,1))
            active=v[:,:,11].sum()
            stage.append((name,phase,len(x),cash.mean(),*q,rank.mean(),(rank-start_rank).mean(),
                          *np.quantile(v[:,:,2],[.5,.9,.99]),v[:,:,2].mean(),v[:,:,3].mean(),
                          v[:,-1,4].mean(),v[:,-1,5].mean(),
                          *((action/active).tolist() if active else [0.]*4),
                          v[:,:,10].sum(axis=1).mean(),
                          (rank[start_rank==1]==1).mean() if np.any(start_rank==1) else np.nan,
                          (rank[start_rank>=4]<=3).mean() if np.any(start_rank>=4) else np.nan))
    csvwrite("stages.csv",("arm","phase","pairs","cash_mean","cash_p10","cash_p50","cash_p90","rank",
        "rank_change","bet_p50","bet_p90","bet_p99","bet_mean","fraction","drawdown","zero",
        "double","surrender","hit","stand","gain","lead_held","trailing_to_top3"),stage)
    overall=Counter()
    for (table,t,category,choice),count in routes.items():
        overall[(t,category,choice)]+=count
    csvwrite("route_by_family.csv",("table","hand","category","choice","count"),
             ((FAMILIES[k],t,cat,choice,v) for (k,t,cat,choice),v in sorted(routes.items())))
    csvwrite("routes.csv",("hand","category","choice","count"),
             ((*k,v) for k,v in sorted(overall.items())))
    risk=[]
    for a,name in enumerate(label):
        for (family,_,seed),value in zip(idx,x[:,a]):
            risk.append((name,int(family),int(seed),value[-1,4],value[-1,5],value[-1,0],value[-1,1]))
    csvwrite("risk_samples.csv",("arm","family","seed","max_drawdown","zero","cash","rank"),risk)
    print("stage/route telemetry pairs",len(x))


if __name__=="__main__":
    main()

