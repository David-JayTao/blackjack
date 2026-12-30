"""Artificial opponents for replay validation and native Python tests."""
import math, sys
from pathlib import Path
from candidate.player import Agent as U
sys.path.insert(0,str(Path('pilot').resolve()))
from player import Agent as Base, chord

class Rival(Base):
    def __init__(self,idx,opt):
        super().__init__(idx)
        self.kind,self.start,self.target,self.limit,self.role=opt
        self.mode=0 if self.kind in (1,3,6) else 4
    def bet(self):
        c=self.cash
        if self.kind==1:return self.target
        if self.kind==6:return max(1,c//self.target)
        if self.t<self.start:return 1
        if self.kind==3:return max(1,min(self.target-c,c-1,max(1,c*self.limit//100)))
        n=101-self.t
        b=chord(c,n,[self.est[i].forecast(n) for i in self.prev])
        for i in self.prev:
            if self.est[i].last>=5:
                if self.kind==4:b=max(b,self.est[i].last//2)
                if self.kind==5:b=max(b,math.ceil(self.est[i].mu+1-c))
        return max(1,min(b,c-2*n))

class PrefixU(U):
    """Replicate the sampled M4 start during the prefix. The endgame always uses U."""
    def __init__(self, idx, opt):
        super().__init__(idx)
        self.prefix_start=opt[1]
        assert opt[0]==0
    def bet(self):
        if self.prefix_start <= self.t < 93:
            n=101-self.t
            f=[self.est[i].forecast(n) for i in self.prev]
            return max(1,min(chord(self.cash,n,f),self.cash-2*n))
        return super().bet()

