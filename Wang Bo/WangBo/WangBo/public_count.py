"""One seat's public pre-bid shoe estimate, ranks A through 10/J/Q/K."""
import numpy as np


def _rank(card):
    return min(int(card)%13,9)


def _total(values):
    # Keep the same float32 summation order as the public GPU tracker.
    return np.add.accumulate(values,dtype=np.float32)[-1]


def expected_depletion(counts,up):
    """Undisclosed dealer hole and expected draws, given no natural.

    'up' is the zero-based rank of the exposed card, already removed.
    This mirrors dev_expected_dealer_depletion. The expected hole is
    removed before computing the draw probabilities with replacement.
    """
    c=np.maximum(counts,np.float32(0))
    rem=_total(c)
    if rem<=1:
        return np.zeros(10,np.float32)
    hole=c.copy()
    if up==0:
        hole[9]=0
    elif up==9:
        hole[0]=0
    hw=_total(hole)
    hole=hole/hw if hw>1.e-10 else c/rem
    after=np.maximum(c-hole,np.float32(0))
    weight=_total(after)
    draw=after/weight if weight>1.e-10 else c/rem

    hard=np.zeros(22,np.float32)
    soft=np.zeros(22,np.float32)
    one=np.float32(1)
    # Hard 6..16 never need to consult a soft total below 17.
    for p in range(16,5,-1):
        v=one+draw[0]*(soft[p+11] if p<=10 else hard[p+1])
        for k in range(1,min(10,21-p)):
            v+=draw[k]*hard[p+k+1]
        hard[p]=v
    for p in range(16,11,-1):
        v=one
        for k in range(10):
            total=p+k+1
            v+=draw[k]*(soft[total] if total<=21 else hard[total-10])
        soft[p]=v
    for p in (5,4):
        v=one+draw[0]*soft[p+11]
        for k in range(1,10):
            v+=draw[k]*hard[p+k+1]
        hard[p]=v
    extra=np.float32(0)
    for k in range(10):
        if hole[k]>0:
            raw=up+k+2
            extra+=hole[k]*(soft[raw+10] if up==0 or k==0 else hard[raw])
    return hole+extra*draw


class PublicCount:
    """Track visible openings and process completed public history once."""
    def __init__(self,cardsets):
        self.full=np.array([4*cardsets]*9+[16*cardsets],dtype=np.float32)
        self.reset()

    def reset(self):
        self.counts=self.full.copy()
        self.up=None
        self.shown=None

    def _remove(self,card):
        k=_rank(card)
        if self.counts[k]>0:
            # Only the estimated depletion path clips residual fractions.
            self.counts[k]-=np.float32(1)

    def observe(self,obs):
        stage=obs['stage']
        if stage=='deck_reset':
            # The incoming last_round_history will belong to the old shoe.
            self.reset()
        elif stage=='opening':
            self.up=_rank(obs['dealer'])
            self.shown=None
            for q in range(8):
                if q in obs:
                    a,b=obs[q]
                    self._remove(a)
                    self._remove(b)
            self._remove(obs['dealer'])
        elif stage=='dealer_card':
            self.shown=tuple(obs['card'][1:])
        elif stage=='bet' and self.up is not None:
            # Include our own draws and all later seats here. Never count
            # 'deal' or the partial 'first_act.history' a second time.
            history=obs['last_round_history']
            for q in range(8):
                for action,value in history.get(q,()):
                    if action in ('Hit','Double'):
                        self._remove(value)
            if self.shown is None:
                self.counts-=expected_depletion(self.counts,self.up)
                np.maximum(self.counts,0,out=self.counts)
            else:
                for card in self.shown:
                    self._remove(card)
            self.up=None
            self.shown=None
