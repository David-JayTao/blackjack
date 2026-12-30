"""Reproduce the largest paired native win and loss with public game observations."""
import argparse
import contextlib
import csv
from pathlib import Path
import subprocess
import numpy as np
import torch

from blackjack import BlackJack
from .check import player_class, seats


def make(input_file, challenger, base):
    torch.set_num_threads(1)
    rows={}
    with input_file.open() as f:
        for seed,group,arm,r,cash,*_ in csv.reader(f):
            if arm in ("Flex",challenger):
                rows.setdefault((int(seed),int(group)),{})[arm]=(int(r),int(cash))
    ordered=sorted(rows,key=lambda key:rows[key][challenger][0]-rows[key]["Flex"][0])
    path=input_file.parent/"examples.csv"
    with path.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("case seed group arm final_rank hand balance_before bet visible_previous_bets actions balance_after".split())
        for label,key in [("improvement",ordered[0]),("regression",ordered[-1])]:
            seed,group=key
            raw=subprocess.check_output(["round5/build/sim","roster",str(base),str(seed-base),"1","Flex"],text=True)
            s,hero,config=raw.strip().split(",")
            assert int(s)==seed and group==(seed-base)%24
            hero=int(hero)
            for arm in ("Flex",challenger):
                Parent=player_class(arm)
                class Logged(Parent):
                    def __init__(self, idx):
                        super().__init__(idx)
                        self.log={}

                    def act(self, obs):
                        a=super().act(obs)
                        stage=obs["stage"]
                        if stage=="bet" and self.t>=93:
                            bets=" ".join(str(self.est[i].last) for i in self.prev)
                            self.log[self.t]=[self.cash,a,bets,[],self.cash]
                        if self.t in self.log:
                            row=self.log[self.t]
                            if stage in ("first_act","act"):
                                row[3].append(a)
                            elif stage=="finish":
                                row[-1]=self.cash
                        return a
                players=seats(config,hero,Logged)
                np.random.seed(seed)
                game=BlackJack(players,6,60,100,1000)
                with contextlib.redirect_stdout(None):
                    rank=game.run()[hero]
                p=players[hero]
                assert (rank,p.cash)==rows[key][arm],(seed,arm,rank,p.cash,rows[key][arm])
                for hand,(before,bid,bets,actions,after) in p.log.items():
                    w.writerow((label,seed,group,arm,rank,hand,before,bid,bets," ".join(actions),after))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("challenger")
    p.add_argument("--base",type=int,default=1330000000)
    a=p.parse_args()
    make(a.path,a.challenger,a.base)

