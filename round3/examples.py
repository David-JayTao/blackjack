"""Illustrations picked to include a win and a loss. Not used as performance estimates."""
from .official_test import game, U, Lite
from .agents.flex.player import Agent as Flex
import numpy as np
from pathlib import Path
import csv
from contextlib import redirect_stdout

def one(cls,table,seed):
    rows=[]
    class Tracked(cls):
        def act(self,o):
            result=super().act(o)
            if o['stage']=='bet' and self.t>=93:
                rows.append([table,seed,'111' if cls==U else 'Flex' if cls==Flex else 'Lite',self.t,self.cash,result,
                        ' '.join(str(self.est[i].last) for i in self.prev),
                        ' '.join(str(round(self.est[i].mu,1)) for i in self.prev)])
            if o['stage']=='finish' and self.t>=93:
                rows[-1].extend([o['state'],self.cash])
            return result
    np.random.seed(seed)
    g=game(table,Tracked)
    with redirect_stdout(None):rank=g.run()
    for r in rows:r.extend([rank[0]])
    return rows
with Path('round3/results/examples.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['table','seed','implementation','hand','cash','bet','others_last_bets','others_estimated_cash','outcome','after','rank'])
    for table,seed in [('111',550100001),('same',550500016),('same',550500006)]:
        for cls in (U,Lite,Flex):
            w.writerows(one(cls,table,seed))
