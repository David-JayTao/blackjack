"""Replay the case library, count eligible actions and archive selected forks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import argparse
import csv
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path

import torch

from .adapters import make,prepare
from .cases import OUT,Two,trailing_candidates
from .design import FLEX,QUINT,Spec,opponents,seed_for
from .engine import ShoeEmpty,run,snapshot
from .run import atomic

BOARD_FIELDS=("rounds","guard","player_position","position_chips","position_bet","pos_alivestate","need_reset_deck",
              "pos_rank","history_info","opening_state","player_card","dealer_open_card",
              "dealer_hidden_card","player_points","eliminated")


class Audit(Two):
    def __init__(self,first,second,prefix,targets):
        super().__init__(first,second,prefix)
        self.targets=targets
        self.events=[]
        self.actions=Counter()
        self.window=Counter()
        self.saved=[]

    def act(self,obs):
        move=super().act(obs)
        stage=obs["stage"]
        if stage in ("bet","first_act","act"):
            self.actions[stage]+=1
        if ((stage=="bet" and self.t in (65,80,92,93,96,97,98,99,100))
            or (stage=="first_act" and self.t>=97)):
            self.window[stage]+=1
        if self.targets:
            self.events.append(snapshot(obs))
        key=(self.t,stage)
        if key in self.targets:
            public_hash=self.log.hexdigest()
            assert public_hash==self.targets[key]
            state={}
            for field in BOARD_FIELDS:
                if hasattr(self.board,field):
                    v=getattr(self.board,field)
                    state[field]=snapshot(v.tolist() if hasattr(v,"tolist") else v)
            d=self.board.deck
            state["shoe"]={"order":d.order,"remains":d.remains,"resets":d.resets,
                           "rng":d.rng.bit_generator.state}
            self.saved.append(dict(key=key,hash=public_hash,public=list(self.events),state=state))
            del self.targets[key]
        return move


def one(task):
    j,targets=task
    family=j%24
    seed=seed_for("case",family,j)
    specs=[Spec(FLEX,seed)]+opponents(family,seed,5)
    players=[make(v,i) for i,v in enumerate(specs)]
    a=Audit(players[0],make(Spec(QUINT,seed+1),0),j%2,dict(targets))
    try:
        with open(os.devnull,"w") as quiet,redirect_stdout(quiet):
            run(specs,seed,existing=[a,*players[1:]],inspect_board=lambda board:setattr(a,"board",board))
    except ShoeEmpty:
        return None
    assert not a.targets
    if a.saved:
        data=dict(seed=seed,opponents=[v.name for v in specs[1:]],prefix=j%2,snapshots=a.saved)
        atomic(OUT/f"state_{seed}.json.gz",gzip.compress(json.dumps(data).encode(),mtime=0))
    return seed,a.actions,a.window,a.cases,len(a.saved)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sandbox",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=2)
    a=p.parse_args()
    sandbox=a.sandbox.resolve()
    prepare(sandbox)
    os.chdir(sandbox)
    torch.set_num_threads(1)
    make(Spec(QUINT,0),0)
    scan=json.loads((OUT/"scan.json").read_text())
    selected={r["public_hash"] for r in scan["rows"] if r["route"] in
              {"Reach","Protect","Pursuit","Mirror","Budget","CloseRank","Balance","Swerve"}}
    for filename in ("exploratory.csv","confirmed.csv"):
        with (OUT/filename).open(newline="",encoding="utf-8") as f:
            selected.update(r["public_hash"] for r in csv.DictReader(f))
    leaders=sorted((r for r in scan["rows"] if r["hand"]==100 and r["stage"]=="bet" and
                    r["rank"]<=2 and r["second"]>2*r["first"]),key=lambda r:(r["seed"],r["hand"]))[:12]
    selected.update(r["public_hash"] for r in leaders)
    trailers=trailing_candidates(scan["rows"])
    selected.update(r["public_hash"] for r in trailers)
    by={}
    for row in scan["rows"]:
        if row["public_hash"] in selected:
            by.setdefault(row["j"],{})[row["hand"],row["stage"]]=row["public_hash"]
    counts=Counter();windows=Counter();diff=Counter();categories=Counter();snapshots=0;valid=0
    tasks=[(j,by.get(j,{})) for j in range(scan["n"])]
    with ProcessPoolExecutor(a.jobs,mp_context=mp.get_context("fork")) as pool:
        for result in pool.map(one,tasks):
            if result is None:continue
            _,actions,window,rows,n=result
            counts.update(actions);diff.update(r["stage"] for r in rows)
            windows.update(window)
            categories.update(k for r in rows for k in r["categories"])
            snapshots+=n;valid+=1
    assert sum(diff.values())==len(scan["rows"])
    payload=dict(prefixes=valid,all_callbacks=counts,eligible_windows=windows,selected_window_disagreements=diff,
                 categories=categories,snapshots=snapshots,leader_candidates=len(leaders),
                 trailer_candidates=len(trailers))
    atomic(OUT/"audit.json",json.dumps(payload,indent=2).encode())
    print(json.dumps(payload),flush=True)


if __name__=="__main__":
    main()
