"""Confirmation test after fixing the export. Original Python RNG, no trace deck."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess, csv, os
from contextlib import redirect_stdout
import numpy as np
from blackjack import BlackJack
from demo import ClassicalStradegy
from .rivals import U, PrefixU, Rival
from .official_test import Checked
from .evaluate import stats
N=220
root=Path('round3/results/native22')

def run(k):
    lines=subprocess.check_output(['round3/build/rosters',str(k),str(N)],text=True).splitlines()
    assert len(lines)==N
    with (root/f'{k}.csv').open('w',newline='') as f, (root/f'{k}.log').open('w') as log:
        w=csv.writer(f)
        w.writerow('seed k pos U_r U_c lite_r lite_c'.split())
        for j,line in enumerate(lines):
            specs=np.array(line.split(),int).reshape(5,5).tolist()
            seed=590000000+100000*k+j
            res=[];pos=[]
            try:
                for cls in (U,Checked):
                    players=[cls(0)]
                    for i,z in enumerate(specs,1):
                        players.append(PrefixU(i,z) if z[4] else ClassicalStradegy(i) if z[0]==2 else Rival(i,z))
                    g=BlackJack(players,6,60,100,1000)
                    np.random.seed(seed)
                    with redirect_stdout(None): rank=g.run()
                    hero=players[0]
                    pos.append(hero.pos)
                    assert hero.cash==g.position_chips[hero.pos]
                    res.extend([rank[0],hero.cash])
                assert pos[0]==pos[1]
                w.writerow([seed,k,pos[0],*res])
            except ValueError:
                if g.deck.remains!=0:raise
                print('shoe_empty',seed,file=log)
            if j%30==0:f.flush()
    return k
if __name__=='__main__':
    root.mkdir(exist_ok=True,parents=True)
    subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','round3/rosters.cpp','-o','round3/build/rosters'],check=True)
    with ProcessPoolExecutor(int(os.environ.get('JOBS',7))) as p:
        for k in p.map(run,range(22)):print('ok',k,flush=True)
    stats('native22')
