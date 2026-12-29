"""Official environment validation, python 3.12+."""
import os,csv,sys
from contextlib import redirect_stdout
import numpy as np
from blackjack import BlackJack
from demo import ClassicalStradegy
from player import Agent


class Opponent(Agent):
    mode = 0

    def __init__(self,i,kind):
        super().__init__(i)
        self.kind = kind

    def bet(self):
        if isinstance(self.kind,tuple):
            t,g = self.kind
            return 1 if self.t<t else max(1,min(g-self.cash,self.cash-1))
        return max(1,min(self.cash,self.kind if self.kind>0 else self.cash//25))


class Peer(Agent):
    mode = 2

    def __init__(self,i,start):
        super().__init__(i)
        self.start=start

    def bet(self):
        from player import chord
        n=101-self.t
        if self.t<self.start:
            return 1
        return chord(self.cash,n,[self.est[i].forecast(n) for i in self.prev])

    def act(self,o):
        a=super().act(o)
        if o['stage']=='opening':
            self.observe = self.b==1
        return a


def players(table,hero):
    x=[hero]
    for j in range(5):
        i=j+1
        if table=='ta' or table=='mix' and i==5 or table=='varied' and i==4:
            x.append(ClassicalStradegy(i))
        elif table=='peers' or table=='varied' and j<2:
            x.append(Peer(i,90+j*2 if table=='peers' else 89+j*5))
        else:
            kind = dict(one=1,twelve=12,mix=[1,5,25,-25,-1][j],rush=(87,1050),
                        same=(93,1150),wide=(78+5*j,1070+60*j),silent=(98,1070+30*j),
                        varied=(95,1220) if j==2 else 5)[table]
            x.append(Opponent(i,kind))
    return x


if __name__=='__main__':
    tables=['one','ta','mix','same','wide','peers']
    limit=int(sys.argv[1]) if len(sys.argv)>1 else 80
    with open('official.csv','w',newline='') as out, open(os.devnull,'w') as quiet:
        w = csv.writer(out)
        w.writerow(['table','seed','mode','rank','chips'])
        for k,table in enumerate(tables):
            hero=Agent(0)
            game=BlackJack(players(table,hero),6,60,100,1000)
            for j in range(limit):
                seed=861500+k*10000+j
                for m in (0,4):
                    np.random.seed(seed)
                    hero.mode=m
                    with redirect_stdout(quiet):
                        rank=int(game.run()[0])
                    assert 1<=rank<=6 and hero.cash==game.position_chips[hero.pos]
                    w.writerow([table,seed,m,rank,hero.cash])
            out.flush()
            print(table, flush=True)
