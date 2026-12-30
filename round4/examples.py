"""从原版结果选一胜一负复跑，记录末八手，可追溯到原结果种子。"""
import contextlib
import csv
import subprocess
from pathlib import Path
import numpy as np

from blackjack import BlackJack
from round4.agent.player import Agent as Tree
from round4.check import Flex, seats

path = Path("round4/results/native_tree.csv")
pairs = {}
for seed, kind, arm, rank, cash, _ in csv.reader(path.open()):
    pairs.setdefault((int(seed), int(kind)), {})[arm] = (int(rank), int(cash))
ordered = sorted(pairs, key=lambda k: pairs[k]["tree"][0] - pairs[k]["Flex"][0])
cases = [("improved", ordered[0]), ("worsened", ordered[-1])]

with Path("round4/results/examples.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow("case seed kind variant rank hand cash_before bet visible_previous_bets actions cash_after".split())
    for label, (seed, kind) in cases:
        p, pos, params = subprocess.check_output(["round4/build/exp","roster","1050000000",
            str(seed-1050000000),"1","Flex"], text=True).strip().split(",")
        assert int(p)==seed
        pos=int(pos)
        for name, base in (("Flex", Flex), ("tree", Tree)):
            class Log(base):
                def __init__(self, idx):
                    super().__init__(idx)
                    self.records={}

                def act(self, obs):
                    stage=obs["stage"]
                    result=super().act(obs)
                    if stage=="bet" and self.t>=93:
                        self.records[self.t]=[self.cash,result," ".join(str(self.est[i].last) for i in self.prev),[],None]
                    if self.t in self.records:
                        rec=self.records[self.t]
                        if stage in ("first_act","act"):
                            rec[3].append(result)
                        elif stage=="finish":
                            rec[4]=self.cash
                    return result
            p=seats(params,pos,Log)
            np.random.seed(seed)
            g=BlackJack(p,6,60,100,1000)
            with contextlib.redirect_stdout(None):
                rank=int(g.run()[pos])
            assert (rank,p[pos].cash)==pairs[(seed,kind)][name]
            for hand, (cash, bet, past, actions, after) in p[pos].records.items():
                writer.writerow([label,seed,kind,name,rank,hand,cash,bet,past," ".join(actions),after])

