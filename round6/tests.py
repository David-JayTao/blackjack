"""Official-engine edge cases, plus distribution and seat-mirroring checks."""
import argparse
from contextlib import redirect_stdout
from pathlib import Path
import os

import numpy as np
import blackjack
from .adapters import prepare
from .engine import TapeDeck,run
from .design import Spec,FLEX,QUINT


class Cards:
    card_sets=6
    def __init__(self,faces):
        self.faces=iter(faces)
        self.nreset=0
    def reset(self):
        self.remains=312
        self.nreset+=1
    def deal(self):
        self.remains-=1
        return next(self.faces)


class Stub(blackjack.Player):
    def __init__(self,idx):
        super().__init__(idx)
        self.stakes=[]
        self.fallbacks=0
        self.stage=[]

    def act(self,o):
        stage=o["stage"]
        self.stage.append(stage)
        if stage=="meta":
            self.pos=int(o["position"])
        if stage=="bet":
            return 1
        if stage=="opening":
            self.stakes.append(int(o[f"bet_{self.pos}"]))
        if stage=="first_act":
            return "Double"
        if stage=="act":
            self.fallbacks+=1
            return "Stand"


def edge():
    p=[Stub(i) for i in range(6)]
    game=blackjack.BlackJack(p,6,310,2,1)
    game.deck=Cards([4,9]*6+[0,9]+[4,9]*6+[9,9]+[9]*6)
    g=game.run()
    assert all(x.stakes==[1,0] for x in p)
    # Dealer BJ skipped both wash and knockout, preserving the zero-bid opening.
    assert all(x.stage.count("bet")==2 for x in p) and game.deck.nreset==2
    assert g.tolist()==[1]*6
    p=[Stub(i) for i in range(6)]
    game=blackjack.BlackJack(p,6,60,1,1)
    game.deck=Cards([4,9]*6+[9,9])
    game.run()
    assert all(x.fallbacks==1 for x in p)
    assert blackjack.rank_desc_dense(np.array([13,11,11,9,9,9])).tolist()==[1,2,2,3,3,3]
    tape=TapeDeck(6,112)
    for _ in range(20):
        tape.reset()
        assert np.bincount([tape.deal() for _ in range(312)]).tolist()==[6]*52
    players=[Spec(FLEX,4),Spec(QUINT,3)]+[Spec("one",i) for i in range(4)]
    with open(os.devnull,"w") as f,redirect_stdout(f):
        a=run(players,1728123121)
        b=run(players,1728123121,mirror=True)
    assert all(x+y==5 for x,y in zip(a["pos"],b["pos"]))
    print("PASS shoe multiset, zero chips after dealer BJ, deferred wash, invalid Double fallback, dense ties, mirrored seats")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sandbox",type=Path,required=True)
    a=p.parse_args()
    prepare(a.sandbox);edge()

