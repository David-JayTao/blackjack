"""Test fixture only. Feed the C++ shoe trace through official Python game logic."""
import subprocess, contextlib, os
import numpy as np
from check_official import Agent,BlackJack,players


class TraceDeck:
    card_sets=6
    def reset(self):
        self.remains=312
        self.used=[0]*11

    def deal(self):
        self.remains-=1
        v=ord(next(self.tape))-64
        i=self.used[v]
        self.used[v]+=1
        assert self.used[v] <= (96 if v==10 else 24)
        return v-1+13*((i//6)%4)+(i//24 if v==10 else 0)


if __name__=='__main__':
    lines=subprocess.check_output(['./pilot','4','trace'],text=True).splitlines()
    failures=[]
    with open(os.devnull,'w') as dev:
        for row in lines:
            tab,seed,mode,order,cards,rank,cash=row.split(',')
            hero=Agent(0)
            hero.mode=int(mode)
            group=players(tab,hero)
            np.random.seed(109)
            pos=np.random.RandomState(109).permutation(6)
            byseat=[group[int(i)] for i in order]
            placed=[byseat[i] for i in pos]
            game=BlackJack(placed,6,60,100,1000)
            game.deck=TraceDeck()
            game.deck.tape=iter(cards)
            with contextlib.redirect_stdout(dev):
                result=game.run()[placed.index(hero)]
            if (int(rank),int(cash),None)!=(result,hero.cash,next(game.deck.tape,None)):
                failures.append([tab,seed,mode,rank,cash,result,hero.cash])
    print('Replay count',len(lines),'Failures',len(failures),failures[:10])
    assert not failures
