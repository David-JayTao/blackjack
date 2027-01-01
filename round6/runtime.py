"""Measure isolated strategy cost on the same official five-opponent table."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
from .adapters import ROOT,make,prepare,modules
from .design import Spec,FLEX,QUINT
from .engine import run,ShoeEmpty


def summarize(ns, div):
    if not len(ns):
        return {}
    return {"mean":float(np.mean(ns)/div),
        "p50":float(np.percentile(ns,50)/div),
        "p95":float(np.percentile(ns,95)/div),"p99":float(np.percentile(ns,99)/div)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=(FLEX,QUINT,"Cloud"))
    parser.add_argument("--sandbox",type=Path,required=True)
    parser.add_argument("--games",type=int,default=40)
    a=parser.parse_args()
    sandbox=a.sandbox.resolve()
    prepare(sandbox);os.chdir(sandbox)
    t=perf_counter()
    mod={"Flex":"flex.player","Quint-HR":"quint.player","Cloud":"quint.cloud"}[a.arm]
    modules(mod)
    imp_ms=1000*(perf_counter()-t)
    t=perf_counter()
    make(Spec(a.arm,0),0)
    cold=(perf_counter()-t)*1000
    t=perf_counter()
    for i in range(10):
        make(Spec(a.arm,i),i)
    warm=(perf_counter()-t)*100
    specs=[Spec(a.arm,7),Spec("one",8),Spec("fixed",9),Spec("target",10),
           Spec("111",11),Spec("risk",12)]
    times={s:[] for s in ("bet","first_act","act")}
    wall=[];agent=[];first=None;fail=[]
    start_cpu=process_time();start_wall=perf_counter()
    with open(os.devnull,"w") as quiet,redirect_stdout(quiet):
        for j in range(a.games):
            t=perf_counter()
            try:
                g=run(specs,1740000000+j,profile=True,mode="native",fast=False)
            except ShoeEmpty:
                fail.append(j);continue
            elapsed=(perf_counter()-t)*1000
            if first is None:first=elapsed
            wall.append(elapsed)
            trace=g["players"][0].times
            agent.append(sum(sum(v) for v in trace.values()))
            for key in times:times[key].extend(trace[key])
    secs=perf_counter()-start_wall
    cpu=(process_time()-start_cpu)/secs
    info=dict(arm=a.arm,count=len(wall),game_ms=summarize(wall,1),policy_ms_per_game=summarize(agent,1e6),
        policy_us_per_hand=summarize(agent,1e5),cpu_fraction=cpu,throughput=len(wall)/secs,
        import_ms=imp_ms,cold_factory_ms=cold,first_game_ms=first,warm_factory_ms=warm,
        act_us={k:summarize(v,1000) for k,v in times.items()},
        total_timed_act_us=summarize([u for v in times.values() for u in v],1000),
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,failed=fail)
    p=ROOT/"round6/results"/("runtime_"+a.arm+".json")
    p.write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(a.arm,info["count"],info["policy_ms_per_game"],info["game_ms"],flush=True)


if __name__=="__main__":
    main()

