"""完整配对与分层 bootstrap，句柄按整桌或整场赛事。"""
import argparse
import csv
from pathlib import Path
import numpy as np


def run(path):
    data={}
    arms=[]
    with path.open() as f:
        for row in csv.reader(f):
            seed,kind,arm,*metrics=row
            group=data.setdefault(int(kind),{})
            pair=group.setdefault(int(seed),{})
            assert arm not in pair
            pair[arm]=tuple(map(float,metrics))
            if arm not in arms:
                arms.append(arm)
    groups=sorted(data)
    blocks={}
    for k in groups:
        pairs=list(data[k].values())
        assert all(set(p)==set(arms) for p in pairs)
        blocks[k]=np.array([[p[a] for a in arms] for p in pairs])
    print("arms",*arms,"counts",*[len(blocks[k]) for k in groups])
    ref=arms.index("Flex")
    rng=np.random.default_rng(20261230)
    b=4000
    ci={}
    rows={}
    with_league=blocks[groups[0]].shape[-1]>3
    for k,v in blocks.items():
        d=v[:,:,0]-v[:,ref,0,None]
        ix=rng.integers(len(v),size=(b,len(v)))
        ci[k]=d[ix].mean(1)
        if with_league:
            rows[k]=np.stack([v[:,:,0],v[:,:,1],v[:,:,1]==1,v[:,:,2],v[:,:,1]<=3,v[:,:,3]/100,
                              v[:,:,4]/100,v[:,:,5]/100,v[:,:,6]/100,v[:,:,7]/100,v[:,:,8]/100,v[:,:,9]/100],axis=-1).mean(0)
        else:
            rows[k]=np.stack([v[:,:,0],v[:,:,0]==1,v[:,:,1]<=0],axis=-1).mean(0)
    with path.with_suffix(".summary.csv").open("w",newline="") as f:
        w=csv.writer(f)
        tail="rank place win sole top3 zero pct_rank1 pct_rank2 pct_rank3 pct_rank4 pct_rank5 pct_rank6" if with_league else "rank first zero"
        w.writerow(("scope arm pairs "+tail+" delta ci_low ci_high").split())
        for scope,selected in [("macro",groups),("targets",[0,1]),("learned",[2,4,5])]+[(k,[k]) for k in groups]:
            mean=np.mean([rows[k] for k in selected],axis=0)
            boot=np.mean([ci[k] for k in selected],axis=0)
            interval=np.quantile(boot,[.025,.975],axis=0)
            for i,a in enumerate(arms):
                values=[scope,a,sum(len(blocks[k]) for k in selected),*mean[i],
                        mean[i,0]-mean[ref,0],*interval[:,i]]
                w.writerow(values[:3]+[round(float(v),7) for v in values[3:]])
                if scope=="macro":
                    print(a,*(round(float(v),5) for v in values[-4:]),"mean",round(mean[i,0],5))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("path",type=Path,nargs="+")
    for p in ap.parse_args().path:
        run(p)

