"""Render the frozen tournament and training results."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS=Path(__file__).resolve().parent/"results"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def final_plots():
    rows=read(RESULTS/"league_final.summary.csv")
    for metric, title, suffix, lower in [
        ("rank","Mean rank by tournament","rank",True),
        ("champion","Share of tournaments in first place","wins",False),
    ]:
        group=[r for r in rows if r["metric"]==metric and r["scope"]=="macro"]
        vals=sorted(group,key=lambda r:float(r["mean"]),reverse=not lower)
        factor=1 if lower else 100
        means=np.array([float(r["mean"])*factor for r in vals])
        deltas=np.array([float(r["delta"])*factor for r in vals])
        lo=np.array([float(r["lo95"])*factor for r in vals])
        hi=np.array([float(r["hi95"])*factor for r in vals])
        labels=[r["arm"] for r in vals]
        height=max(4,0.32*len(vals)+1.5)
        fig,(absolute,paired)=plt.subplots(1,2,figsize=(10,height),sharey=True,
                                gridspec_kw={"width_ratios":[1,1.15]},layout="constrained")
        ys=np.arange(len(vals))
        colors=["#b64f2f" if r=="Flex" else "#26707f" if r=="FlexMLP" else "#71899d" for r in labels]
        absolute.scatter(means,ys,c=colors,s=35,zorder=3)
        absolute.set_xlabel("Average finishing rank (lower is better)" if lower else "First place (%)")
        absolute.set_yticks(ys,labels,fontsize=9)
        absolute.invert_yaxis()
        paired.axvline(0,color="#8b969f",linewidth=1,linestyle="--")
        for i in ys:
            paired.plot([lo[i],hi[i]],[i,i],color=colors[i],linewidth=1.4)
            paired.scatter(deltas[i],i,c=colors[i],s=24,zorder=3)
        paired.set_xlabel("Difference from Flex (95% paired CI)" if lower else "Change vs Flex (percentage points)")
        for ax in (absolute,paired):
            ax.grid(axis="x",alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
        fig.suptitle(f"{title}  |  {group[0]['n']} paired tournaments",x=.03,ha="left",fontsize=13)
        fig.savefig(RESULTS/f"final_{suffix}.png",dpi=180)
        plt.close(fig)


def curves():
    fig,axes=plt.subplots(1,2,figsize=(9,3.2),layout="constrained")
    for seed,c in [(17,"#26707f"),(43,"#b64f2f")]:
        rows=read(RESULTS/f"fit{seed}.csv")
        x=[int(r["epoch"]) for r in rows]
        axes[0].plot(x,[float(r["loss"]) for r in rows],label=f"Seed {seed}",color=c)
        axes[1].plot(x,[float(r["validation_advantage"]) for r in rows],marker=".",color=c)
    for i,axis in enumerate(axes):
        axis.set_xlabel("Epoch")
        axis.set_ylabel(("Weighted Huber loss","Validation advantage")[i])
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(alpha=.18)
    axes[0].legend(frameon=False)
    fig.savefig(RESULTS/"training.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    final_plots()
    curves()

