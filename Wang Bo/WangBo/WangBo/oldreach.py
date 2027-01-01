"""One shared value function over all prices, only through the public controller."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from . import parent,menu,exposure,score_net,window,pivot,features,watch

@lru_cache(maxsize=2)
def weights(n):
    root=Path(__file__).parent
    if not json.loads((root/'reach.json').read_text())[str(n)]:return None
    with np.load(root/f'r{n}.npz',allow_pickle=False)as f:return dict(f)

class Agent(parent.Agent):
    def bet(self):
        if self.t!=100 or self.cash<=0:return super().bet()
        w=weights(self._size)
        if w is None:return super().bet()
        prior=self.action
        q=watch.Agent.bet(self)
        c,p,b=(np.array([v],np.int32) for v in (self.cash,self.pos,q))
        ledger=self._ledger(prior)
        args=(100,c,p,ledger,self._tape,b)
        old=window.prices(*args,np)
        x=features.encode(*args,old,np)
        base=pivot.select(x,old,parent._weights(self._size,100)) if 100 in self._enabled else b
        bids=menu.prices(100,c,p,ledger,self._tape,base,np)
        e=exposure.encode(c,p,ledger,self._tape,bids,np)
        mu,sd=score_net.infer(x,e,w,np)
        ix=pivot.index(bids,mu,sd,w['penalty'],w['gate'],np)
        return int(bids[0,ix[0]])
