"""Compare six-seat same-shoe traces and paired native Python games."""
import argparse
import contextlib
import importlib
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from blackjack import BlackJack
from candidate.player import Agent as Policy111
from demo import ClassicalStradegy
from pilot.player import Agent as M4
from round3.agents.flex.player import Agent as Flex
from round3.agents.lite.player import Agent as Lite
from round3.rivals import Rival
from replay import TraceDeck

NAMES=("RULE","M4","111","Lite","Flex","Seed17","Seed29","Seed43","Ensemble",
       "FlexMLP","Agree","Weighted","Iter","Blend","Bankroll","Ladder","LossCap","LockLead")


def player_class(name):
    known={"M4":M4,"111":Policy111,"Lite":Lite,"Flex":Flex}
    if name in known:
        return known[name]
    return importlib.import_module(f"round5.agents.{name}.player").Agent


class EconomicTA(ClassicalStradegy):
    def __init__(self, idx, kind, start, target):
        super().__init__(idx)
        self.kind,self.start,self.target=kind,start,target

    def act(self, obs):
        stage=obs["stage"]
        if stage=="meta":
            self.t=0
            self.losing=0
            self.high=int(obs["chips"])
        if stage=="finish":
            self.losing=min(4,self.losing+1) if int(obs["chips"]) < 0 else 0
            self.high=max(self.high,int(self.chips)+int(obs["chips"]))
        if stage=="bet":
            self.t+=1
            if self.t<self.start:
                return 1
            c=int(self.chips)
            if self.kind=="Bankroll":
                return min(c,max(1,c//self.target))
            if self.kind=="LossCap":
                return max(1,min(c//4,self.target*(1<<self.losing)))
            if self.kind=="LockLead":
                return 1 if c>=self.target else max(1,min(c//4,self.target-c+2*(self.high-c)))
            return max(1,min(c//3,c-1,self.target-c))
        return super().act(obs)


def seats(spec, index, hero):
    group=[]
    for i,(kind,start,target,cap,arm) in enumerate(np.asarray(spec.split(),int).reshape(6,5).tolist()):
        name=NAMES[arm]
        if i==index:
            p=hero(0)
        elif name in ("Bankroll","Ladder","LossCap","LockLead"):
            p=EconomicTA(i,name,start,target)
        elif arm:
            p=player_class(name)(i)
        elif kind==2:
            p=ClassicalStradegy(i)
        else:
            p=Rival(i,[kind,start,target,cap,0])
        group.append(p)
    return group


class Replay(BlackJack):
    def deal_opening(self):
        if hasattr(self,"opening_state"):
            self.verify()
        super().deal_opening()

    def verify(self):
        record=[]
        for i in range(6):
            code=0
            for act,_ in self.history_info.get(i,()):
                if act=="Burst":
                    break
                code=10*code+["Stand","Hit","Double","Surrender"].index(act)+1
                if act=="Double":
                    break
            record.extend((self.opening_state.get(f"bet_{i}",0),code,self.position_chips[i],
                           int(self.pos_alivestate[i])))
        record.append(self.deck.remains)
        expected=list(map(int,next(self.events).split()))
        assert record==expected,(self.tag,self.turn,record,expected)
        self.turn+=1


def replay(name,count,seed=1270000000):
    cpp=subprocess.run(["round5/build/trace","trace",str(seed),"0",str(count),name],
                          capture_output=True,text=True,check=True)
    events=iter(cpp.stderr.splitlines())
    lines=cpp.stdout.splitlines()
    assert len(lines)==count, (len(lines),count)
    for row in lines:
        seed,hero,config,tape,ranks=row.split(",")
        perm=np.random.RandomState(109).permutation(6)
        np.random.seed(109)
        group=seats(config,int(hero),player_class(name))
        g=Replay([group[i] for i in perm],6,60,100,1000)
        g.tag,g.turn,g.events=seed,1,events
        g.deck=TraceDeck()
        g.deck.tape=iter(tape)
        with contextlib.redirect_stdout(None):
            got=g.run()
        g.verify()
        assert next(g.deck.tape,None) is None and g.turn==101
        assert list(got[np.argsort(perm)])==list(map(int,ranks.split())),seed
    assert next(events,None) is None
    print(f"{name}: {count} paired streams and {100*count} hands passed, all six seats.")


def native(names,first,count,seed=1330000000):
    cpp=subprocess.check_output(["round5/build/sim","roster",str(seed),
                                 str(first),str(count),"Flex"],text=True)
    variants={a:player_class(a) for a in names}
    for j,line in enumerate(cpp.splitlines()):
        s,hero,config=line.split(",")
        hero=int(hero);s=int(s)
        results=[]
        try:
            for name,cls in variants.items():
                group=seats(config,hero,cls)
                np.random.seed(s)
                before=perf_counter_ns()
                game=BlackJack(group,6,60,100,1000)
                with contextlib.redirect_stdout(None):
                    rank=game.run()
                t=(perf_counter_ns()-before)/1e6
                p=group[hero]
                assert p.cash==game.position_chips[p.pos],s
                results.append((s,(j+first)%24,name,rank[hero],p.cash,p.pos,t))
        except ValueError as error:
            if game.deck.remains!=0 or "probabilities" not in str(error):
                raise
            print(f"shoe_empty,{s}",file=sys.stderr)
        else:
            assert len({r[5] for r in results})==1
            for row in results:
                print(*row,sep=",")


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)   # Offline runner only, independent job processes.
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("replay","native"))
    p.add_argument("--arms",nargs="+",default=["Flex","FlexMLP"])
    p.add_argument("--first",type=int,default=0)
    p.add_argument("--count",type=int,default=240)
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.mode=="replay":
        for name in a.arms:
            replay(name,a.count,a.seed or 1270000000)
    else:
        native(a.arms,a.first,a.count,a.seed or 1330000000)

