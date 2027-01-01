"""Observation variants of the supplied Flex. Public callbacks only."""
from copy import copy
from functools import lru_cache
import json
from math import sqrt
from pathlib import Path

from .base import Agent as Original, Estimate, _f32


@lru_cache(maxsize=1)
def configuration():
    config=json.loads(Path(__file__).with_name('watch.json').read_text(encoding='utf-8'))
    if any(type(config.get(n)) is not int or config[n] not in range(9) for n in ('6','8')):
        raise ValueError('watch.json needs integer modes 0..8 for both table sizes')
    return config


# Index by mode, before and after completion of hand 92. The original
# threshold of 5 still defines ledger age and the price selector's features.
EARLY=(5,None,None,20,50,100,20,50,5)
LATE=(5,5,None,5,5,5,20,50,5)


class Agent(Original):
    def act(self,obs):
        stage=obs['stage']
        if stage=='meta':
            self._mode=None
            self._starting_cash=int(obs['chips'])
        elif stage=='opening' and self._mode is None:
            # Everyone is present on the first opening. Later eliminations must
            # not change the chosen table size. The first bet is always one.
            n=8 if 6 in obs or 7 in obs else 6
            mode=configuration()[str(n)]
            self._mode=0 if n==6 and mode==8 else mode
            if self._mode==8:
                self.est.extend(Estimate(self._starting_cash) for _ in range(2))
        elif stage in ('first_act','act') and self._mode==8 and self.b==0:
            # A dealer natural can leave a zero-balance seat for one more deal.
            return 'Continue' if stage=='first_act' else 'Stand'

        result=super().act(obs)
        if stage=='opening' and self._mode:
            if self._mode==8:
                for q in (6,7):
                    if q!=self.pos and q in obs:
                        self.prev[q]=(tuple(obs[q]),int(obs[f'bet_{q}']))
            threshold=(EARLY if self.t<=92 else LATE)[self._mode]
            self.observe=(self.t<100 and self.b==1 and threshold is not None
                          and any(b>=threshold for _,b in self.prev.values()))
        return result

    def bet(self):
        if self._mode!=8 or self.t<93:
            return super().bet()
        # Arch 197 projects the full ledger into a float32 price view, stably
        # sorted by descending pre-cast mean. Keep hand decisions on the
        # original unrounded ledger and carry back only the selected action.
        view=copy(self)
        view.prev={q:self.prev[q] for q in sorted(self.prev,key=lambda q:-self.est[q].mu)}
        view.est=list(self.est)
        view.smooth=_f32([self.smooth])[0]
        for q in view.prev:
            e=self.est[q]
            mu,rms,sd=_f32([e.mu,sqrt(e.power),sqrt(e.var)])
            projected=Estimate(mu)
            projected.last=e.last
            projected.power=rms*rms
            projected.var=sd*sd
            view.est[q]=projected
        bid=Original.bet(view)
        self.action=view.action
        return bid
