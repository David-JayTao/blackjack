"""直接比较续跑及公开信号消融，按同一局种子做配对。"""
from pathlib import Path
import csv
import numpy as np
from collections import defaultdict

rng=np.random.default_rng(65402)
folder=Path("round4/results")
jobs=[
    ("desks_dev","sets17","nosignal_sets17"),
    ("desks_dev","sets17","flat17"),
    ("desk_continuation","sets_control17","sets17"),
]
with (folder/"contrasts.csv").open("w",newline="") as out:
    w=csv.writer(out)
    w.writerow("data new control scope paired delta ci_low ci_high".split())
    for name,new,control in jobs:
        cases=defaultdict(lambda:defaultdict(dict))
        with (folder/(name+".csv")).open() as f:
            for seed,kind,arm,rank,_ in csv.reader(f):
                if arm in (new,control):
                    cases[int(kind)][seed][arm]=int(rank)
        for label,ks in [("macro",range(6)),("targets",(0,1)),("learned",(2,4,5))]:
            diffs=[np.array([p[new]-p[control] for p in cases[k].values()]) for k in ks]
            boots=np.stack([rng.choice(d,(4000,len(d))).mean(1) for d in diffs]).mean(0)
            w.writerow([name,new,control,label,sum(map(len,diffs)),np.mean([d.mean() for d in diffs]),
                        *np.quantile(boots,[.025,.975])])

