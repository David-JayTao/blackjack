"""Measure isolated imports, first model load, and policy-only latencies."""
import argparse
import importlib
import json
from pathlib import Path
import resource
from time import perf_counter_ns, process_time_ns

import numpy as np
from blackjack import BlackJack


def percentiles(values,units=1000):
    return dict(zip(("p50","p95","p99"),np.percentile(values,[50,95,99])/units))


def benchmark(name,count):
    path=("round3.agents.flex.player" if name=="Flex" else f"round5.agents.{name}.player")
    begin=perf_counter_ns()
    m=importlib.import_module(path)
    import_ms=(perf_counter_ns()-begin)/1e6
    bet_early=[];bet_last=[];game_cost=[];inference=[]
    class Timed(m.Agent):
        def act(self, obs):
            start=perf_counter_ns()
            a=super().act(obs)
            ns=perf_counter_ns()-start
            self.cost+=ns
            if obs["stage"]=="bet":
                if 93<=self.t<100:bet_early.append(ns)
                if self.t==100:bet_last.append(ns)
            return a

    begin=perf_counter_ns()
    hero=Timed(0)
    init_ms=(perf_counter_ns()-begin)/1e6
    mload=0.; model_size=0
    if name!="Flex":
        begin=perf_counter_ns()
        model=m._networks()
        mload=(perf_counter_ns()-begin)/1e6
        model_size=(Path(m.__file__).parent/"model.pt").stat().st_size
        x=m.torch.zeros(56,dtype=m.torch.float32,device="cpu")
        with m.torch.inference_mode():
            for _ in range(2000):
                t=perf_counter_ns();model(x);inference.append(perf_counter_ns()-t)
    players=[hero]+[m.Agent(i) for i in range(1,6)]
    game=BlackJack(players,6,60,100,1000)
    start=perf_counter_ns()
    cpu_start=process_time_ns()
    for j in range(count):
        np.random.seed(1380000000+j)
        hero.cost=0
        game.run()
        game_cost.append(hero.cost)
        assert hero.cash==game.position_chips[hero.pos]
    return dict(arm=name,games=count,import_ms=import_ms,init_ms=init_ms,
          first_weight_load_ms=mload,first_model_available_ms=import_ms+init_ms+mload,
          model_bytes=model_size,cpu_s=(process_time_ns()-cpu_start)/1e9,
          wall_s=(perf_counter_ns()-start)/1e9,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          network_us=percentiles(inference) if inference else None,
          bet93_99_us=percentiles(bet_early),bet100_us=percentiles(bet_last),
          policy_ms_per_game=percentiles(game_cost,1e6),average_policy_ms=np.mean(game_cost)/1e6)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm")
    p.add_argument("--count",type=int,default=120)
    a=p.parse_args()
    print(json.dumps(benchmark(a.arm,a.count),indent=2))

