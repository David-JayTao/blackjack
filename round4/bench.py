"""仅计我方回调耗时，原版对局仍用原生随机牌。"""
import contextlib
import importlib
from pathlib import Path
import subprocess
from time import perf_counter_ns
import csv
import sys

import numpy as np
from blackjack import BlackJack
rows=subprocess.check_output(["round4/build/exp","roster","1050000000","1200","120","Flex"],text=True).splitlines()
out=Path(f"round4/results/runtime_{sys.argv[1]}.csv")
with out.open("w",newline="") as file:
    w=csv.writer(file)
    w.writerow("arm import_ms first_init_ms callbacks_ms_per_game tail_p95_us tail_p99_us".split())
    for label,path in (("Flex","round3.agents.flex.player"),("tree","round4.agent.player")):
        # Single arm per process allows independent cold import/cache state.
        if label!=sys.argv[1]:
            continue
        t=perf_counter_ns()
        base=importlib.import_module(path).Agent
        import_ms=(perf_counter_ns()-t)/1e6
        from round4.check import seats
        game_ns=[]; tail_ns=[]
        class Timed(base):
            def __init__(self, idx):
                t=perf_counter_ns()
                super().__init__(idx)
                self.init_ns=perf_counter_ns()-t
                self.total_ns=0

            def act(self, o):
                t=perf_counter_ns()
                a=super().act(o)
                delta=perf_counter_ns()-t
                self.total_ns+=delta
                if self.t>=93 and o["stage"] in ("bet","first_act","act"):
                    tail_ns.append(delta)
                return a
        for row in rows:
            seed,pos,params=row.split(",")
            pos=int(pos)
            p=seats(params,pos,Timed)
            if not game_ns:
                init_ms=p[pos].init_ns/1e6
            g=BlackJack(p,6,60,100,1000)
            np.random.seed(int(seed))
            with contextlib.redirect_stdout(None):
                g.run()
            game_ns.append(p[pos].total_ns)
        w.writerow([label, import_ms, init_ms, np.mean(game_ns)/1e6,
                    *(np.percentile(tail_ns,[95,99])/1000)])

