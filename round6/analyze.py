"""Summarize complete seed clusters and preserve the Flex-minus-Quint rank sign."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from math import ceil, erfc, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .design import FAMILIES,FLEX,HOLDOUT_LABELS,QUINT,SWISS
from .adapters import ROOT

OUT=ROOT/"round6/results"
METRICS=("rank","place","first","champion","sole","share","top2","top3","top5",
         "last","zero","cash","up","tie","down","strong","strong_rank","r1","r2","r3","r4","r5")


def number(value):
    if value in ("True", "False"):
        return float(value == "True")
    return float(value) if value else np.nan


def blocks(phase,root):
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    fails=[]; good=0
    for p in sorted((root/phase).glob("*.done")):
        lock=json.loads(p.read_text())
        data=p.with_suffix(".csv").read_bytes()
        assert hashlib.sha256(data).hexdigest()==lock["sha256"],p
        fails.extend(lock["failed"])
        good+=lock["valid"]
        for r in csv.DictReader(data.decode().splitlines()):
            g,key,n=int(r["family"]),int(r["seed"]),r["arm"]
            lst=[]
            for m in METRICS:
                if m=="champion":
                    x=float(r["place"])==1
                else:
                    x=number(r[m])
                lst.append(x)
            groups[g][key][n].append(lst)
    assert good==sum(map(len,groups.values())),(phase,good)
    ag={}
    for g,clusters in groups.items():
        names=tuple(next(iter(clusters.values())))
        assert all(tuple(v)==names for v in clusters.values()), (phase,g)
        seed=np.array(sorted(clusters))
        arr=np.array([[np.nanmean(clusters[s][a],axis=0) if not np.isnan(clusters[s][a]).any()
                  else masked_mean(clusters[s][a]) for a in names] for s in seed])
        ag[g]=(names,seed,arr)
    return ag,fails


def masked_mean(x,axis=0):
    a=np.array(x)
    n=np.sum(~np.isnan(a),axis=axis)
    num=np.nansum(a,axis=axis)
    return np.divide(num,n,out=np.full_like(num,np.nan,dtype=float),where=n>0)


def normal_p(delta,se):
    return erfc(abs(delta)/(sqrt(2)*se)) if se else float(delta==0)


def sample_stat(ds,reps=10000,replace=True):
    rnd=np.random.default_rng(406072)
    # Each block is a separately weighted population. Rows are independent
    # seeds, including both mirror games or a complete Swiss schedule.
    nmetrics=ds[0].shape[1]
    out=np.zeros((reps,nmetrics))
    clean=[np.nan_to_num(d) for d in ds]
    for start in range(0,reps,200):
        stop=min(start+200,reps)
        r=stop-start
        for d in clean:
            n=len(d)
            if replace:
                k=rnd.integers(n,size=(r,n),dtype=np.int32)
                v=d[k].mean(axis=1)
            else:
                sign=rnd.integers(0,2,size=(r,n),dtype=np.int8)
                v=((2*sign-1).astype(float)@d)/n
            out[start:stop]+=v/len(ds)
    return out


def compare(blocks_,a,b,reps,permutation=False):
    ds=[];as_=[];bs_=[]
    for names,seed,arr in blocks_:
        x=arr[:,names.index(a)]
        y=arr[:,names.index(b)]
        ds.append(x-y)
        as_.append(masked_mean(x))
        bs_.append(masked_mean(y))
    n=sum(map(len,ds))
    f=masked_mean(as_)
    q=masked_mean(bs_)
    diff=f-q
    core=[0,1,2,3,4,5,7,9,10,12,13]
    if n<10000:
        core=list(range(len(METRICS)))
    # Bootstrap defined metrics only. NaN columns from inapplicable metrics
    # are marked as missing, never interpreted as an estimated zero.
    ok=[i for i in core if all(np.isfinite(x[:,i]).all() for x in ds)]
    boot=sample_stat([d[:,ok] for d in ds],reps) if ok else []
    rank=[d[:,0:1] for d in ds]
    pq=float("nan")
    if permutation:
        nul=sample_stat(rank,reps,False)[:,0]
        pq=(1+np.count_nonzero(abs(nul)>=abs(diff[0])))/(1+reps)
    se=np.sqrt(sum(r[:,0].var(ddof=1)/len(r) for r in rank if len(r)>1))/len(rank)
    sd=np.sqrt(np.mean([r[:,0].var(ddof=1) for r in rank if len(r)>1]))
    result=[]
    for i,key in enumerate(METRICS):
        lo,hi=(np.quantile(boot[:,ok.index(i)],[.025,.975]) if i in ok else (np.nan,np.nan))
        result.append((key,n,f[i],q[i],diff[i],lo,hi,se if i==0 else np.nan,
                       normal_p(diff[i],se) if i==0 else np.nan,
                       pq if i==0 else np.nan,diff[i]/sd if i==0 and sd else np.nan))
    return result


def holm(items):
    prev=0.; adj={}
    for j,(key,p) in enumerate(sorted(items,key=lambda x:x[1])):
        prev=max(prev,(len(items)-j)*p)
        adj[key]=min(prev,1.)
    return adj


def analyze(phase,root,reps=10000):
    data,fail=blocks(phase,root)
    if not data:
        return None
    groups=sorted(data)
    all_=list(data.values())
    extra=tuple(x for x in all_[0][0] if x not in (FLEX,QUINT))
    arms=[(FLEX,QUINT)]+([(x,QUINT) for x in extra] if phase.startswith("abl") else [])
    summaries=[]
    scenarios={"e1":[f"{a}F-{6-a}Q" for a in (3,1,5,2,4)],
               "generalize":HOLDOUT_LABELS}.get(phase,SWISS if phase.startswith("swiss") else FAMILIES)
    for scope,group in [("macro",all_)]+[(scenarios[g],[data[g]]) for g in groups]:
        for a,b in arms if scope=="macro" else arms[:1]:
            out=compare(group,a,b,reps,permutation=scope=="macro" and a==FLEX)
            summaries.extend((scope,a,b,*o) for o in out)
    corrected=holm([((s,a,b),p) for s,a,b,m,n,f,q,d,l,u,se,p,pr,e in summaries if m=="rank" and
                    ((phase.startswith("abl") and s=="macro" and a!=FLEX) or
                     (not phase.startswith("abl") and s!="macro"))])
    path=OUT/(phase+"_summary.csv")
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("scope arm reference metric n arm_mean reference_mean difference lo95 hi95 se p_normal p_randomization effect_dz p_holm".split())
        for s,a,b,*fields in summaries:
            w.writerow([s,a,b,*fields,corrected.get((s,a,b),"") if fields[0]=="rank" else ""])
    (OUT/(phase+"_failures.json")).write_text(json.dumps(fail,indent=2),encoding="utf-8")
    main=summaries[0]
    print(phase,"n",main[4],"means",main[5:7],"rank_delta",main[7],"ci",main[8:10],"removed",len(fail))
    return data


def power(root):
    data,_=blocks("pilot",root)
    if not data:
        return
    ranks=[]
    for names,seed,x in data.values():
        ranks.append(x[:,names.index(FLEX),0]-x[:,names.index(QUINT),0])
    sd=float(np.sqrt(np.mean([z.var(ddof=1) for z in ranks])))
    with (OUT/"pilot_power.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["diff","pilot_n","sd","n80","n90"])
        for x in (.1,.05,.03,.02,.01,.005):
            w.writerow([x,sum(map(len,ranks)),sd,*[ceil(((NormalDist().inv_cdf(.975)+NormalDist().inv_cdf(p))*sd/x)**2)
                       for p in (.8,.9)]])
    print("pilot paired SD",sd,"n for 0.01 halfwidth",ceil((1.96*sd/.01)**2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phases",nargs="*")
    p.add_argument("--out",type=Path,default=OUT/"shards")
    p.add_argument("--bootstrap",type=int,default=10000)
    a=p.parse_args()
    for x in a.phases:
        if x=="power":
            power(a.out)
        else:
            analyze(x,a.out,a.bootstrap)

