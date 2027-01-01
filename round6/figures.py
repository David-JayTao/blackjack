"""Round 6 result figures. Reads completed summaries without changing evaluation."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .adapters import ROOT
from .analyze import blocks, METRICS
from .design import FLEX,QUINT

RESULTS=ROOT/"round6/results"
FIG=ROOT/"round6/figures"
COL={FLEX:"#2465a1",QUINT:"#d55735","Cloud":"#677985"}


def read(name):
    p=RESULTS/name
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def subset(rows,**filters):
    return [r for r in rows if all(r[k]==v for k,v in filters.items())]


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
        "axes.spines.top":False,"axes.spines.right":False,
        "axes.titleweight":"semibold","axes.labelcolor":"#273847","text.color":"#152633",
        "axes.edgecolor":"#9daab2","grid.alpha":.19,"figure.dpi":120})
    FIG.mkdir(parents=True,exist_ok=True)


def finish(fig,name,title,n):
    fig.suptitle(f"{title}\n{n}",x=.02,ha="left",fontsize=12)
    for a in fig.axes:
        a.set_axisbelow(True)
    for ext in ("png","pdf"):
        fig.savefig(FIG/f"{name}.{ext}",dpi=185,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


def simple(title=""):
    return plt.subplots(figsize=(7.4,3.8),layout="constrained")


def error(ax,x,y,lo,hi,color,orient="horizontal"):
    if orient=="horizontal":
        ax.plot([lo,hi],[y,y],color=color,lw=1.35)
        ax.scatter([x],[y],color=color,s=24,zorder=3)
    else:
        ax.plot([y,y],[lo,hi],color=color,lw=1.35)
        ax.scatter([y],[x],color=color,s=24,zorder=3)


def forest(rows,name,title):
    if not rows:
        return
    fig,a=plt.subplots(figsize=(8,max(3,len(rows)*.27+1.1)),layout="constrained")
    order=sorted(rows,key=lambda r:float(r["difference"]))
    for j,r in enumerate(order):
        d,l,h=map(float,[r["difference"],r["lo95"],r["hi95"]])
        error(a,d,j,l,h,COL[QUINT] if d>0 else COL[FLEX])
    label="scope" if all(r["arm"]==FLEX for r in order) else "arm"
    a.set_yticks(range(len(order)),[r[label] for r in order])
    a.axvline(0,c="#657584",ls="--",lw=1);a.grid(axis="x")
    a.set_xlabel("Rank difference  |  positive favours the reference")
    finish(fig,name,title,f"{sum(int(r['n']) for r in rows) if label=='scope' else rows[0]['n']} seed clusters in comparison")


def e3():
    rows=read("e3_summary.csv")
    macro=subset(rows,scope="macro",metric="rank")
    if not macro:
        return
    r=macro[0];n=r["n"]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.6,3),layout="constrained")
    a.barh([FLEX,QUINT],[float(r["arm_mean"]),float(r["reference_mean"])],color=[COL[FLEX],COL[QUINT]])
    risk=RESULTS/"e3_risk.json"
    if risk.exists():
        for j,(arm,k) in enumerate(((FLEX,"arm_mean"),(QUINT,"reference_mean"))):
            interval=json.loads(risk.read_text()).get("intervals",{}).get(arm,{}).get("rank")
            if interval:
                error(a,float(r[k]),j,*interval,"#162333")
    a.invert_yaxis();a.set_xlim(0,6);a.set_xlabel("Mean rank (lower is better)")
    b.axvline(0,c="#657584",ls="--",lw=1)
    error(b,float(r["difference"]),0,float(r["lo95"]),float(r["hi95"]),COL[QUINT])
    b.set_yticks([0],["Paired gap"]);b.set_xlabel("Flex − Quint-HR")
    finish(fig,"01_paired_rank","Paired replacement and 95% interval",f"{n} independent seed pairs")
    data,_=blocks("e3",RESULTS/"shards")
    fig,a=simple()
    for i,arm in enumerate((FLEX,QUINT)):
        fractions=[]
        for names,s,v in data.values():
            freq=np.bincount(v[:,names.index(arm),0].astype(int),minlength=7)[1:7]/len(s)
            fractions.append(freq)
        a.bar(np.arange(1,7)+(i-.5)*.33,np.mean(fractions,axis=0)*100,.33,label=arm,color=COL[arm])
    a.set_xticks(range(1,7));a.legend();a.set_ylabel("Share (%)");a.set_xlabel("Finish rank")
    finish(fig,"02_rank_distribution","Finish-rank distribution",f"{n} paired seeds, equal table weights")
    groups=[r for r in rows if r["scope"]!="macro" and r["metric"]=="rank"]
    forest(groups,"04_table_forest","Rank gap by opponent family, 95% paired CI")
    fig,a=plt.subplots(figsize=(6,max(3,len(groups)*.27)),layout="constrained")
    mat=[[float(r[k]) for k in ("arm_mean","reference_mean")] for r in groups]
    im=a.imshow(mat,cmap="Blues",aspect="auto",vmin=1,vmax=6)
    a.set_yticks(range(len(groups)),[r["scope"] for r in groups]);a.set_xticks([0,1],[FLEX,QUINT])
    for j,row in enumerate(mat):
        for i,z in enumerate(row):
            a.text(i,j,f"{z:.2f}",ha="center",va="center",color="white" if z>4 else "#183044")
    fig.colorbar(im,ax=a,label="Mean rank")
    finish(fig,"05_table_heatmap","Ranks across opponent families",f"{n} same-seed replacements")
    fig,a=simple()
    ladder=np.unique(np.geomspace(8,min(len(v[1]) for v in data.values()),25).astype(int))
    means=[];gap=[]
    for k in ladder:
        ds=[v[2][:k,v[0].index(FLEX),0]-v[2][:k,v[0].index(QUINT),0] for v in data.values()]
        means.append(np.mean([z.mean() for z in ds]))
        gap.append(1.96*np.sqrt(sum(z.var(ddof=1)/len(z) for z in ds))/len(ds))
    k=ladder*len(data);a.plot(k,means,c=COL[QUINT])
    a.fill_between(k,np.array(means)-gap,np.array(means)+gap,color=COL[QUINT],alpha=.22)
    a.axhline(0,c="#657584",ls="--",lw=1);a.set_xscale("log");a.grid()
    a.set_xlabel("Complete prefix pairs across all families");a.set_ylabel("Flex − Quint-HR")
    finish(fig,"19_convergence","Rank-difference convergence",f"{n} total paired seeds; pointwise 95% intervals")


def direct():
    rows=read("e2_summary.csv")
    win=[subset(rows,scope="macro",metric=k) for k in ("down","tie","up")]
    if all(win):
        fig,a=simple()
        values=[float(r[0]["arm_mean"])*100 for r in win]
        left=0
        for q,n,c in zip(values,(QUINT+" ahead","Tie",FLEX+" ahead"),(COL[QUINT],"#a7b2be",COL[FLEX])):
            a.barh([0],[q],left=left,label=n,color=c)
            left+=q
        a.set_xlim(0,100);a.set_yticks([]);a.set_xlabel("Same-table comparison (%)");a.legend(ncols=3)
        finish(fig,"03_direct_outcomes","Direct head-to-head outcomes",f"{win[0][0]['n']} mirrored seed clusters")
    rows=read("e1_summary.csv")
    b=[r for r in rows if r["scope"]!="macro" and r["metric"]=="rank"]
    if b:
        forest(b,"20_number_ratios","Strategy density and head-to-head rank gap")


def swiss():
    rows=read("swiss_pair_summary.csv")
    hit=subset(rows,scope="macro",metric="rank")
    if not hit:
        return
    n=hit[0]["n"]
    data,_=blocks("swiss_pair",RESULTS/"shards")
    fig,a=simple()
    for i,arm in enumerate((FLEX,QUINT)):
        fr=[]
        for ns,s,v in data.values():
            fr.append(np.bincount(v[:,ns.index(arm),1].astype(int),minlength=31)[1:31]/len(s))
        a.bar(np.arange(1,31)+(i-.5)*.42,np.mean(fr,axis=0)*100,.42,label=arm,color=COL[arm])
    a.legend();a.set_xlabel("Final Swiss place");a.set_ylabel("Share of tournaments (%)")
    finish(fig,"06_swiss_places","Final places in independent Swiss schedules",f"{n} paired tournaments")
    fig,(a,b)=plt.subplots(1,2,figsize=(8.2,3.3),layout="constrained")
    points=[subset(rows,scope="macro",metric=m)[0] for m in ("champion","top3")]
    risk=RESULTS/"swiss_pair_risk.json"
    intervals=json.loads(risk.read_text()).get("intervals",{}) if risk.exists() else {}
    for i,arm in enumerate((FLEX,QUINT)):
        a.bar(np.arange(2)+(i-.5)*.33,[float(r["arm_mean" if i==0 else "reference_mean"])*100 for r in points],
            .33,label=arm,color=COL[arm])
        for j,r in enumerate(points):
            v=intervals.get(arm,{}).get(r["metric"])
            if v:
                error(a,float(r["arm_mean" if i==0 else "reference_mean"])*100,j+(i-.5)*.33,
                      *[100*x for x in v],"#162333",orient="vertical")
    a.set_xticks(range(2),["First","Top 3"]);a.set_ylim(0,100);a.set_ylabel("Share (%)");a.legend()
    for i,r in enumerate(points):
        d,lo,hi=[100*float(r[x]) for x in ("difference","lo95","hi95")]
        error(b,d,i,lo,hi,COL[QUINT])
    b.axvline(0,c="#657584",ls="--",lw=1);b.set_yticks(range(2),["First","Top 3"])
    b.set_xlabel("Flex − Quint-HR (percentage points)")
    finish(fig,"07_swiss_wins","Swiss title and top-three probabilities",f"{n} paired tournaments, 95% intervals")
    fig,a=simple()
    for i,arm in enumerate((FLEX,QUINT)):
        vals=[float(subset(rows,scope="macro",metric=f"r{k}")[0]["arm_mean" if i==0 else "reference_mean"]) for k in range(1,6)]
        a.plot(range(1,6),np.cumsum(vals)/np.arange(1,6),marker="o",c=COL[arm],label=arm)
    a.set_xticks(range(1,6));a.set_xlabel("Swiss round");a.set_ylabel("Cumulative mean rank");a.legend()
    finish(fig,"08_swiss_rounds","Cumulative performance by Swiss round",f"{n} paired tournaments")


def timeline():
    rows=read("hands.csv")
    if not rows:
        return
    n=rows[0]["pairs"]
    for m,idx,title in [("cash","09","Bankroll"),("bet","10","Base bet")]:
        fig,a=simple()
        for name in (FLEX,QUINT):
            p=subset(rows,arm=name)
            a.plot([int(r["hand"]) for r in p],[float(r[m]) for r in p],c=COL[name],label=name)
        a.axvline(93,c="#a3a6ac",ls=":");a.set_xlabel("Hand");a.set_ylabel(title);a.legend()
        finish(fig,f"{idx}_hand_{m}",title+" through a full game",f"{n} paired trajectories; eliminated bankroll retained")
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,3.5),layout="constrained")
    for n0 in (FLEX,QUINT):
        p=[r for r in subset(rows,arm=n0) if int(r["hand"])>=93]
        for ax,m in ((a,"bet"),(b,"rank")):
            ax.plot([int(z["hand"]) for z in p],[float(z[m]) for z in p],c=COL[n0],marker=".",label=n0)
            ax.set_xlabel("Hand");ax.set_ylabel(m.title())
    a.legend()
    finish(fig,"11_tail_hands","Endgame bets and ranks",f"{n} paired trajectories")
    r=read("risk_samples.csv")
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,3.5),layout="constrained")
    for i,name in enumerate((FLEX,QUINT)):
        vals=subset(r,arm=name)
        d=np.sort([float(x["max_drawdown"])*100 for x in vals])
        a.plot(d,np.arange(1,len(d)+1)/len(d),c=COL[name],label=name)
        b.bar(i,100*np.mean([float(x["zero"]) for x in vals]),color=COL[name])
    a.set_xlabel("Peak drawdown (%)");a.set_ylabel("Cumulative proportion");a.legend()
    b.set_xticks([0,1],[FLEX,QUINT]);b.set_ylabel("Bankruptcy (%)")
    finish(fig,"12_drawdown","Peak drawdown and bankroll failure",f"{n} paired trajectories")


def routes():
    rows=read("routes.csv")
    if not rows:
        return
    hands=np.arange(1,101)
    def counts(cat):
        result={}
        for r in subset(rows,category=cat):
            t=int(r["hand"])
            if t>0:
                result.setdefault(r["choice"],np.zeros(100))[t-1]+=int(r["count"])
        return result
    denom=counts("bet_total")["all"]
    total=int(sum(denom))
    for cat,n in [("route","13_trigger"),("owner","14_owner")]:
        fig,a=simple()
        arr=counts(cat)
        keys=sorted(arr,key=lambda k:-sum(arr[k]))
        values=[100*arr[key]/np.maximum(1,denom) for key in keys]
        a.stackplot(hands,values,labels=keys,alpha=.85)
        a.set_ylim(0,100);a.set_xlabel("Hand");a.set_ylabel("Quint-HR decisions (%)")
        a.legend(fontsize=6,loc="center left",bbox_to_anchor=(1,0.5))
        finish(fig,n,"Accepted modules" if cat=="route" else "Card controller owner",
               f"{total} observed wager callbacks")
    fig,a=simple()
    for cat in ("disagree","diff_cloud","diff_flex"):
        vals=counts(cat).get("any",np.zeros(100))
        a.plot(hands,100*vals/np.maximum(1,denom),label=cat.replace("_"," "))
    a.set_ylim(0,100);a.set_xlabel("Hand");a.set_ylabel("Share (%)");a.legend()
    finish(fig,"15_disagreement","Expert disagreement and changed quotes",f"{total} wager callbacks")


def ablations():
    rows=read("abl_holdout_summary.csv") or read("abl_summary.csv")
    rows=[r for r in subset(rows,scope="macro",metric="rank") if r["arm"]!=FLEX]
    forest(rows,"16_ablation","Ablation rank differences versus full Quint-HR")


def complexity():
    data=read("abl_holdout_summary.csv")
    assets=(RESULTS/"assets.json")
    if not data or not assets.exists():
        return
    a=json.loads(assets.read_text())
    rank={}
    for row in subset(data,scope="macro",metric="rank"):
        rank[row["arm"]]=float(row["arm_mean"]);rank[QUINT]=float(row["reference_mean"])
    items=[]
    for name,key in ((FLEX,"flex"),(QUINT,"quint"),("Cloud","quint")):
        p=RESULTS/f"runtime_{name}.json"
        if name in rank and p.exists():
            q=json.loads(p.read_text())
            if name=="Cloud":
                # The shared archive is required by both entry points; we
                # do not assign all source lines of the archive to Cloud.
                lines=np.nan
            else:
                lines=a[key]["code_lines"]
            items.append((name,lines,a[key]["model_bytes"]/2**20,q["policy_ms_per_game"]["mean"],
                         q["max_rss_kib"]/1024,rank[name]))
    if not items:
        return
    fig,axes=plt.subplots(2,2,figsize=(8.6,5.5),layout="constrained")
    for i,(ax,text) in enumerate(zip(axes.ravel(),["Python lines","Model MiB","Policy ms per game","Peak process MiB"]),1):
        for r in items:
            ax.scatter(r[i],r[-1],color=COL[r[0]],label=r[0])
        ax.set_xlabel(text);ax.set_ylabel("Paired mean rank")
    axes[0,0].legend()
    finish(fig,"17_complexity","Complexity and paired game outcomes",
           f"{data[0]['n']} aligned games; Cloud shares model package")
    fig,ax=simple()
    for row in items:
        ax.scatter(row[3],row[5],color=COL[row[0]],label=row[0])
    frontier=[x for x in items if not any((y[3]<=x[3] and y[5]<=x[5])
             and (y[3]<x[3] or y[5]<x[5]) for y in items)]
    frontier.sort(key=lambda x:x[3])
    ax.step([x[3] for x in frontier],[x[5] for x in frontier],where="post",c="#727e8b",alpha=.5)
    ax.set_xlabel("Average callbacks per game (ms)");ax.set_ylabel("Mean rank");ax.legend()
    finish(fig,"18_pareto","Runtime and rank Pareto frontier",f"{data[0]['n']} aligned game pairs")


if __name__=="__main__":
    style()
    for f in (e3,direct,swiss,timeline,routes,ablations,complexity):
        f()

