"""Paired replacement using the upstream engine with its own numpy.random.choice deck."""
import csv
from contextlib import redirect_stdout
from pathlib import Path
import time
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from blackjack import BlackJack
from candidate.player import Agent as U
from .agents.lite.player import Agent as Lite
root=Path('round3')
sys.path.insert(0,str(Path('pilot').resolve()))
from check_official import players, Agent as M4

class Checked(Lite):
    def act(self,o):
        t=time.perf_counter_ns()
        v=super().act(o)
        elapsed=(time.perf_counter_ns()-t)/1000
        st=o['stage']
        if st=='meta':
            self.cost=0.;self.peak=0.;self.final=0.
            assert self.t==0 and self.cash==o['chips'] and not self.prev
        if st=='bet':
            assert type(v)==int and 1<=v<=max(1,self.cash)
            if self.t==100:self.final=elapsed
        if st=='first_act':
            assert v in ['Double','Surrender','Continue']
            if v=='Double': assert 2*self.b<=self.cash
        if st=='act':assert v in ['Hit','Stand']
        self.cost+=elapsed;self.peak=max(self.peak,elapsed)
        return v

groups=['old','111','self','mix','one','same','peers','varied']
def game(k,cls):
    h=cls(0)
    if k in ['old','111','self']:
        other={'old':M4,'111':U,'self':Lite}[k]
        p=[h]+[other(i) for i in range(1,6)]
    else:p=players(k,h)
    return BlackJack(p,6,60,100,1000)

def test(ix):
    k=groups[ix]
    gs=[game(k,U),game(k,Checked)]
    n=140
    folder=root/'results'/'official'
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/f'{k}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('seed pos U Lite base_cash cash agent_us peak_us finalbet_us'.split())
        for i in range(n):
            if i>=n//2:gs=[game(k,U),game(k,Checked)]
            seed=550000000+100000*ix+i
            r=[];pos=[];c=[]
            for g in gs:
                np.random.seed(seed)
                with redirect_stdout(None): rank=g.run()
                h=g.players[0]
                assert 1<=rank[0]<=6 and g.position_chips[h.pos]==h.cash
                pos.append(h.pos)
                c.append(h.cash)
                r.append(rank[0])
            assert pos[0]==pos[1]
            w.writerow([seed,pos[0],*r,*c,round(h.cost,2),round(h.peak,2),round(h.final,2)])
            if i%25==0:f.flush()
    return k

def report():
    mats=[np.loadtxt(root/'results'/'official'/f'{k}.csv',skiprows=1,delimiter=',') for k in groups]
    for a in mats:
        assert a.shape==(140,9) and set(a[:,1])==set(range(6))
    with (root/'results/official.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('group n U Lite diff lo95 hi95 base_first new_first new_zero mean_agent_ms median_finalbet_us p99_finalbet_us'.split())
        for name,m in zip(groups+['macro'],mats+[np.vstack(mats)]):
            dif=m[:,3]-m[:,2]
            hw=1.96*np.sqrt(sum((a[:,3]-a[:,2]).var(ddof=1)/len(a) for a in mats)/len(mats)**2) if name=='macro' else 1.96*dif.std(ddof=1)/np.sqrt(len(m))
            row=[name,len(m),*np.round([m[:,2].mean(),m[:,3].mean(),dif.mean(),dif.mean()-hw,dif.mean()+hw,
                (m[:,2]==1).mean(),(m[:,3]==1).mean(),(m[:,5]<=0).mean(),m[:,6].mean()/1e3,*np.percentile(m[:,8],[50,99])],6)]
            w.writerow(row);print(*row)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        for name in pool.map(test,range(len(groups))):print(name,flush=True)
    report()
