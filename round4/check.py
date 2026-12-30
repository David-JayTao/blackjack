"""验收冻结候选与原版黑杰克。仅读取外部实验夹具。"""
import argparse
import contextlib
import io
import subprocess
from pathlib import Path
import time

import numpy as np
from blackjack import BlackJack
from demo import ClassicalStradegy
from candidate.player import Agent as U
from round3.agents.flex.player import Agent as Flex
from round3.agents.lite.player import Agent as Lite
from round3.rivals import Rival
from pilot.replay import TraceDeck


class Independent(Flex):
    def __init__(self, idx, name):
        super().__init__(idx)
        self.name=name

    def bet(self):
        if self.t<93:
            return 1
        c,n = self.cash,101-self.t
        if self.name=="selfbet":
            return 1 if self.t<96 else max(1,min(c-2*n,c//3))
        from math import ceil
        lead=max([c]+[self.est[i].forecast(n)[0] for i in self.prev])
        return max(1,min(c-2*n,c//5,ceil(lead-c)+1))


def seats(params, pos, hero):
    byseat=[]
    tokens=params.split()
    assert len(tokens)==30
    for i in range(6):
        k,t,g,b,label= tokens[i*5:i*5+5]
        if i==pos:
            p=hero(0)
        elif label in ("U","lite","Flex"):
            p={"U":U,"lite":Lite,"Flex":Flex}[label](i+1)
        elif label!="-":
            p=Independent(i+1,label)
        elif k=="2":
            p=ClassicalStradegy(i+1)
        else:
            p=Rival(i+1,[int(k),int(t),int(g),int(b),0])
        byseat.append(p)
    return byseat


class ReplayGame(BlackJack):
    def deal_opening(self):
        if hasattr(self,"opening_state"):
            self.verify()
        super().deal_opening()

    def verify(self):
        state=[]
        for i in range(6):
            code=0
            for act,_ in self.history_info.get(i,()):
                if act=="Burst":
                    break
                code=10*code+["Stand","Hit","Double","Surrender"].index(act)+1
                if act=="Double":
                    break
            state.extend((self.opening_state.get(f"bet_{i}",0),code,self.position_chips[i],
                          int(self.pos_alivestate[i])))
        state.append(self.deck.remains)
        expected=list(map(int,next(self.events).split()))
        assert state==expected,(self.tag,self.turn,state,expected)
        self.turn+=1


def replay(name, cls):
    out=subprocess.run(["round4/build/trace","trace","1080000000","0","180",name],
                        capture_output=True,text=True,check=True)
    events=iter(out.stderr.splitlines())
    for row in out.stdout.splitlines():
        seed,pos,params,tape,scores=row.split(",")
        p=seats(params,int(pos),cls)
        perm=np.random.RandomState(109).permutation(6)
        np.random.seed(109)
        g=ReplayGame([p[i] for i in perm],6,60,100,1000)
        g.tag,g.turn,g.events=seed,1,events
        g.deck=TraceDeck()
        g.deck.tape=iter(tape)
        with contextlib.redirect_stdout(None):
            rank=g.run()
        g.verify()
        assert g.turn==101 and next(g.deck.tape,None) is None
        assert list(rank[np.argsort(perm)])==list(map(int,scores.split()))
    assert next(events,None) is None
    print("PASS 180 streams, 18,000 hands, all six seats.")

def native(first,count, cls):
    lines=subprocess.check_output(["round4/build/exp","roster","1050000000",
                                   str(first),str(count),"Flex"],text=True).splitlines()
    for row in lines:
        seed,pos,params=row.split(",")
        seed,pos = int(seed),int(pos)
        results=[]
        try:
            for label,agent in (("Flex",Flex),("lite",Lite),("tree",cls)):
                if label=="tree" and cls is Flex:
                    continue
                p=seats(params,pos,agent)
                np.random.seed(seed)
                start=time.perf_counter_ns()
                game=BlackJack(p,6,60,100,1000)
                with contextlib.redirect_stdout(None):
                    rank=game.run()
                elapsed=(time.perf_counter_ns()-start)/1e6
                hero=game.players[pos]
                assert hero.cash==game.position_chips[hero.pos]
                results.append(f"{seed},{seed%6},{label},{rank[pos]},{hero.cash},{elapsed:.4f}")
        except ValueError as e:
            if game.deck.remains!=0 or "probabilities" not in str(e):
                raise
            import sys
            print(f"shoe_empty,{seed}",file=sys.stderr)
        else:
            print("\n".join(results),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("trace","native"))
    parser.add_argument("name",choices=("Flex","tree"))
    parser.add_argument("first",type=int,nargs="?",default=0)
    parser.add_argument("count",type=int,nargs="?",default=600)
    a=parser.parse_args()
    cls=Flex
    if a.name=="tree":
        from round4.agent.player import Agent as cls
    if a.mode=="trace":
        replay(a.name,cls)
    else:
        native(a.first,a.count,cls)

