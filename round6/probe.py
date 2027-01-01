"""Independent smoke, read-only audit, exact trace and timing checks."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch
from .adapters import make,prepare,review,modules,ROOT
from .design import FLEX,QUINT,Spec,seed_for
from .engine import fast_card,ORIGINAL_CARD,run,trace_hash


def exercise(folder, count):
    end=ROOT/"round6/results"
    end.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    start=time.perf_counter()
    hashes=prepare(folder)
    os.chdir(folder)
    out=review()
    out["hashes"]=hashes
    out["platform"]=platform.platform()
    out["python"]=sys.version
    out["torch"]=str(torch.__version__)
    out["numpy"]=np.__version__
    out["thread_count"]=torch.get_num_threads()
    out["git"]=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    bench={}
    gen=np.random.default_rng(135)
    for c in range(52):
        for d in range(52):
            assert tuple(fast_card([c,d]))==tuple(ORIGINAL_CARD([c,d]))
    for i in range(15000):
        cards=gen.integers(0,52,size=int(gen.integers(1,16))).tolist()
        assert tuple(fast_card(cards))==tuple(ORIGINAL_CARD(cards))

    # Independently identify loaded archives and tensor sizes.
    for v in (FLEX,QUINT,"Cloud"):
        begin=time.perf_counter()
        make(Spec(v,0),0)
        cold=time.perf_counter()-begin
        start2=time.perf_counter()
        for i in range(10):
            make(Spec(v,i),i)
        bench[v]={"first_factory_ms":cold*1000,"warm_factory_ms":(time.perf_counter()-start2)*100}
    params=modules("quint.neural")._networks().state_dict()
    out["torch_parameters"]=sum(v.numel() for v in params.values())
    archives={}
    for p in sorted((folder/"quint").glob("*.npz")):
        with np.load(p,allow_pickle=False) as b:
            shape={key:list(b[key].shape) for key in b.files}
            assert all(np.isfinite(b[key]).all() for key in b.files)
            archives[p.name]={ "shape":shape, "scalar_count":sum(b[k].size for k in b.files),
                               "matrix_and_bias_scalars":sum(b[k].size for k in b.files
                                   if (k.startswith(("W","b","w")) or "weight" in k or "bias" in k) and b[k].size>1)}
    out["checked_archives"]=archives
    (end/"assets.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    lossless=[]
    layouts=[[FLEX]*6,[QUINT]*6,[FLEX]*3+[QUINT]*3,[FLEX,QUINT,"ta","111","random","Blend"]]
    with open(os.devnull,"w") as quiet:
        for k,names in enumerate(layouts):
            durations=[]; per_family={}
            specs=[Spec(n,i,92,1250,11) for i,n in enumerate(names)]
            agents=[make(s,i) for i,s in enumerate(specs)]
            for j in range(count):
                seed=seed_for("smoke",k,j)
                t=time.perf_counter_ns()
                with contextlib.redirect_stdout(quiet):
                    g=run(specs,seed,mode="native",strict=True,profile=True,fast=False,existing=agents)
                durations.append((time.perf_counter_ns()-t)/1e6)
                for name,p in zip(names,g["players"]):
                    a=per_family.setdefault(name,{})
                    for stage,ns in p.times.items():
                        a.setdefault(stage,[]).extend(ns)
                if j<3:
                    with contextlib.redirect_stdout(quiet):
                        h=run(specs,seed,mode="native",strict=True,trace=True,fast=False)
                        t1=run(specs,seed,mode="tape",strict=True,trace=True,fast=False)
                        t2=run(specs,seed,mode="tape",strict=True,trace=True,fast=True)
                        s2=run(specs,seed,mode="tape",strict=True,trace=True,fast=True,existing=agents)
                    assert (g["rank"],g["cash"])==(h["rank"],h["cash"])
                    assert trace_hash(t1)==trace_hash(t2)==trace_hash(s2)
                    lossless.append({"scenario":k,"seed":seed,"trace_sha256":trace_hash(t2)})
            bench[f"layout{k}"]={"layout":names,"games":count,"mean_game_ms":np.mean(durations),
                    "p_game_ms":np.percentile(durations,[50,95,99]).tolist(),
                    "phase_us":{a:{b:{"n":len(v),"mean":np.mean(v)/1000,
                                      "p":(np.percentile(v,[50,95,99])/1000).tolist()} for b,v in s.items()}
                                 for a,s in per_family.items()}}
            print(k,names,count,round(np.mean(durations),1),flush=True)
        settings=[Spec(n,i) for i,n in enumerate([FLEX,QUINT,"one","Blend","target","dp_fixed"])]
        for j in range(12):
            seed=seed_for("smoke",10,j)
            with contextlib.redirect_stdout(quiet):
                a=run(settings,seed,trace=True)
                b=run([settings[0],Spec("observe",1),*settings[2:]],seed,trace=True)
                assert trace_hash(a)==trace_hash(b)
    bench["tested_traces"]=lossless
    bench["instrumented_exact_traces"]=12
    bench["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bench["elapsed_s"]=time.perf_counter()-start
    (end/"smoke.json").write_text(json.dumps(bench,indent=2),encoding="utf-8")
    print("PASS native smoke; equivalent hand scorer, stable mirrored cards, same-game replay and instrumentation",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sandbox",type=Path,required=True)
    p.add_argument("--count",type=int,default=30)
    a=p.parse_args()
    exercise(a.sandbox,a.count)

