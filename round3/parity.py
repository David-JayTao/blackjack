import math, contextlib, sys, subprocess
from pathlib import Path
import numpy as np
from blackjack import BlackJack
from demo import ClassicalStradegy
from candidate.player import Agent as U
from .agents.lite.player import Agent as Lite
sys.path.insert(0,str(Path('pilot').resolve()))
from replay import TraceDeck
from .rivals import PrefixU, Rival

class Check(BlackJack):
    def deal_opening(self):
        if hasattr(self,'opening_state'):self.verify()
        super().deal_opening()
    def verify(self):
        row=[]
        for i in range(6):
            code=0
            for act,_ in self.history_info.get(i,()):
                if act=='Burst':break
                code=10*code+['Stand','Hit','Double','Surrender'].index(act)+1
                if act=='Double':break
            row.extend((self.opening_state.get(f'bet_{i}',0),code,self.position_chips[i],int(self.pos_alivestate[i])))
        row.append(self.deck.remains)
        expected=list(map(int,next(events).split()))
        assert row==expected,(seed,self.turn,row,expected)
        self.turn+=1

subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-march=native','round3/trace.cpp','-o','round3/build/trace'],check=True)
proc=subprocess.run(['round3/build/trace'],text=True,capture_output=True,check=True)
events=iter(proc.stderr.splitlines())
assert len(proc.stdout.splitlines())==440
for line in proc.stdout.splitlines():
    seed,seat,params,tape,scores=line.split(',')
    seats=[]
    for i,opt in enumerate(np.asarray(params.split(),int).reshape(6,5).tolist()):
        seats.append(Lite(0) if i==int(seat) else PrefixU(i+1,opt) if opt[-1] else ClassicalStradegy(i+1) if opt[0]==2 else Rival(i+1,opt))
    perm=np.random.RandomState(109).permutation(6)
    np.random.seed(109)
    game=Check([seats[i] for i in perm],6,60,100,1000)
    game.turn=1
    game.deck=TraceDeck();game.deck.tape=iter(tape)
    with contextlib.redirect_stdout(None):
        rank=game.run()
        game.verify()
    assert game.turn==101 and next(game.deck.tape,None) is None
    assert list(rank[np.argsort(perm)])==list(map(int,scores.split()))
assert next(events,None) is None
print("440 streams, 44,000 hands, six seats validated: base bets, effective actions, balance, survival, shoe count, final rank.")
