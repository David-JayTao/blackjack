"""Three-way comparison on special lineups using native RNG. The self table has five Lite agents throughout."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import numpy as np
import csv,os
from .official_test import game, groups, U, Checked
from .agents.flex.player import Agent as Flex
root=Path('round3/results/special')
class ValidatedFlex(Flex):
    def act(self,o):
        ans=super().act(o)
        if o['stage']=='meta':assert self.t==0 and not self.prev and self.cash==1000
        if o['stage']=='bet':assert type(ans)==int and 1<=ans<=max(1,self.cash)
        if o['stage']=='first_act':
            assert ans in ['Continue','Double','Surrender']
            if ans=='Double':assert 2*self.b<=self.cash
        if o['stage']=='act':assert ans in ['Hit','Stand']
        return ans
def test(ix):
    key=groups[ix]
    gs=[game(key,c) for c in (U,Checked,ValidatedFlex)]
    f=root/(key+'.csv')
    with f.open('w',newline='') as fp,(root/(key+'.log')).open('w') as log:
        w=csv.writer(fp);w.writerow(['seed','pos','U','Lite','Flex','cU','cLite','cFlex'])
        for j in range(160):
            seed=700000000+100000*ix+j
            if j>=80:gs=[game(key,c) for c in (U,Checked,ValidatedFlex)]
            r=[];pos=[];c=[]
            try:
                for g in gs:
                    np.random.seed(seed)
                    with redirect_stdout(None): rank=g.run()
                    h=g.players[0]
                    assert h.cash==g.position_chips[h.pos]
                    pos.append(h.pos);r.append(rank[0]);c.append(h.cash)
            except ValueError:
                if g.deck.remains!=0:raise
                print('shoe_empty',seed,file=log);continue
            assert len(set(pos))==1
            w.writerow([seed,pos[0],*r,*c])
    return key
def report():
    data=[np.loadtxt(root/(g+'.csv'),skiprows=1,delimiter=',') for g in groups]
    with root.with_suffix('.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('group N U Lite Flex delta_vs_U lo95 hi95 delta_vs_Lite lo95_Lite hi95_Lite'.split())
        for g,x in list(zip(groups,[[d] for d in data]))+[('macro',data)]:
            means=np.mean([a[:,2:5].mean(0) for a in x],0)
            row=[g,sum(map(len,x))]
            z=list(means)
            for j in [0,1]:
                mu=means[2]-means[j]
                h=1.96*np.sqrt(sum((a[:,4]-a[:,2+j]).var(ddof=1)/len(a) for a in x))/len(x)
                z.extend([mu,mu-h,mu+h])
            row.extend(np.round(z,7));w.writerow(row);print(*row)
if __name__=='__main__':
    root.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(int(os.getenv('JOBS',6))) as pool:list(pool.map(test,range(len(groups))))
    report()
