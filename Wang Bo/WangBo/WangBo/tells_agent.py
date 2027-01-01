"""Attach a reaction only after observing the other players' public history."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from . import continuation,base,fingerprint,response,public_count

@lru_cache(maxsize=1)
def active():
    return json.loads(Path(__file__).with_name('tells.json').read_text('utf8'))

class Agent(continuation.Agent):
    def act(self,obs):
        if obs['stage']=='meta':
            self._tracker=fingerprint.Fingerprint(base)
            self._tracker.observe(obs)
            self._counts=public_count.PublicCount(int(obs['cardsets']))
        elif obs['stage']=='deck_reset':
            self._counts.reset()
        elif self.t<92:
            self._tracker.observe(obs)
            self._counts.observe(obs)
        return super().act(obs)

    def bet(self):
        original=super().bet()
        if not 12<=self.t<=92 or self.cash<=0:return original
        arm=active()[str(self._size)]
        if not arm or np.count_nonzero(self._tracker.counts[0,:,1])<2:return original
        c,p=(np.array([q],np.int32)for q in (self.cash,self.pos))
        prices=response.propose(self.t,c,p,self._ledger(self.action),self._tape[:,:self.t-1],
                                 self._counts.counts[None],self._tracker.counts,np)
        return int(prices[0,arm])
