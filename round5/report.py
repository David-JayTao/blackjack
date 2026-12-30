"""Paired summaries with stratified bootstrap across tables or tournaments."""
import argparse
import csv
from pathlib import Path

import numpy as np

DESKS="TA,constant,one,proportion,early,late,target,varied_target,M4,111,Lite,Flex,FlexMLP,learned,history,aggression,reserve,reactive,other_cash,other_ladder,mixed,early_mixed,synchronized,unseen_mix".split(",")
LEAGUES="mixed,learned,basic,independent,Flex-heavy,synchronized,volatile,unseen".split(",")


def load(path):
    data={}
    order=[]
    with path.open() as f:
        for seed,group,arm,*metrics in csv.reader(f):
            case=data.setdefault(int(group),{}).setdefault(int(seed),{})
            assert arm not in case,(seed,group,arm)
            case[arm]=tuple(map(float,metrics))
            if arm not in order:
                order.append(arm)
    assert order and "Flex" in order
    assert all(set(case)==set(order) for group in data.values() for case in group.values())
    return order,{g:np.array([[case[a] for a in order] for case in cases.values()])
                  for g,cases in sorted(data.items())}


def metrics(array,kind):
    if kind=="league":
        rank,place,sole,first,zero,*rounds=array.transpose(2,0,1)
        return dict(rank=rank,place=place,table_first=first/100,champion=place==1,sole=sole,
                    top3=place<=3,top10pct=place<=3,zero=zero/100,
                    **{f"round{i+1}":r/20 for i,r in enumerate(rounds)})
    rank,cash,*extra=array.transpose(2,0,1)
    result=dict(rank=rank,table_first=rank==1,zero=cash<=0)
    if kind=="native":
        result["game_ms"]=extra[1]
    return result


def report(path,kind,reps=4000):
    arms,blocks=load(path)
    names=LEAGUES if kind=="league" else DESKS
    c=arms.index("Flex")
    rng=np.random.default_rng(817050)
    out=path.with_suffix(".summary.csv")
    delta={};vals={}
    with out.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("scope","metric","arm","n","mean","delta","lo95","hi95"))
        for k, a in blocks.items():
            count=len(a)
            weights=rng.multinomial(count,np.full(count,1/count),size=reps)/count
            vals[k]={};delta[k]={}
            for metric,b in metrics(a,kind).items():
                v=b.astype(float)
                vals[k][metric]=v.mean(axis=0)
                delta[k][metric]=weights@(v-v[:,c,None])
        all_groups=list(blocks)
        sections=[("macro",all_groups)]
        hard=[1,3,4,7] if kind=="league" else [9,10,11,12,13,14,18,19,23]
        target=[5] if kind=="league" else [6,7,22]
        for label,sub in [("strong",hard),("targets",target)]:
            if all(k in blocks for k in sub):
                sections.append((label,sub))
        sections.extend((names[k],[k]) for k in blocks)
        for label,chosen in sections:
            for metric in vals[chosen[0]]:
                mean=np.mean([vals[k][metric] for k in chosen],axis=0)
                ci=np.quantile(np.mean([delta[k][metric] for k in chosen],axis=0),[.025,.975],axis=0)
                for i,arm in enumerate(arms):
                    ns=sum(len(blocks[k]) for k in chosen)
                    values=[mean[i],mean[i]-mean[c],*ci[:,i]]
                    w.writerow([label,metric,arm,ns,*np.round(values,8)])
                    if label=="macro" and metric in ("rank","champion"):
                        print(metric,arm,ns,*np.round(values,6))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("desk","league","native"))
    parser.add_argument("file",type=Path,nargs="+")
    args=parser.parse_args()
    for file in args.file:
        report(file,args.kind)

