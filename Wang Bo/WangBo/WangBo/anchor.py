"""Reach pricing with optional eight-seat delay and six-seat final action."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

from . import final_policy,public
from .reach import Agent as Reach


@lru_cache(maxsize=1)
def switches():
    root=Path(__file__).parent
    move=json.loads((root/'action.json').read_text('utf8'))['6']
    wait=json.loads((root/'wait.json').read_text('utf8'))['8']
    return move,wait


class Agent(Reach):
    def bet(self):
        # The inherited callback has just settled the prior hand. Capture
        # action memory before the final price selector updates it.
        if self.t==100 and self._size==6 and switches()[0]:
            self._prior=self._ledger(self.action)
        native=super().bet()
        if 93<=self.t<=96 and self._size==8 and switches()[1] and self.cash>0:
            return 1
        return native

    def act(self,obs):
        stage=obs['stage']
        if stage=='meta':
            self._prior=self._draft=self._once=None
        elif stage=='act' and self._once is not None:
            move,self._once=self._once,None
            return move

        # Compute the full Reach continuation first. After one forced hit
        # every later draw is handled by this same continuation.
        native=super().act(obs)
        if stage=='opening':
            self._once=None
            if self.t==100 and self._size==6 and self._prior is not None:
                self._draft=public.opening(6,self.pos,self.cash,obs)
        elif (stage=='first_act' and self.t==100 and self._size==6
              and self._draft is not None and self._draft[0,0]):
            first=self.end[self.hand] if native=='Continue' else native
            frame=public.complete(self._draft,obs['history'],first)
            self._draft=None
            cash=np.array([self.cash],np.int32)
            mode=final_policy.decide(6,frame,self._prior,self._tape.copy(),cash)
            if mode in (9,10):
                self._once='Stand' if mode==9 else 'Hit'
                return 'Continue'
            if mode==11 and 2*self.b<=self.cash:
                return 'Double'
            if mode==12:
                return 'Surrender'
        return native
