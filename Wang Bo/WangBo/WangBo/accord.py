"""Six-seat refinements of the frozen Tells candidate using public actions."""
import math
from . import tells_agent

VARIANT='Accord'


def reserve(cash,live,t,price):
    # When there are at least two lower protected positions, do not
    # endanger both for a single distant target. Cover low volatility only.
    if t<95 or t==100 or price<=3 or cash<=30:return price
    behind=sorted((cash-e.mu-1.5*math.sqrt(e.var)-max(2,e.last)
                   for e in live if e.mu<cash),reverse=True)
    above={round(e.mu-cash) for e in live if e.mu>cash}
    if len(behind)<2 or behind[1]<20 or len(above)<1:return price
    if any(e.last>60 or e.var>1600 for e in live):return price
    cap=max(1,int((behind[1]-2*(100-t)-1)//2))
    if price>cap and min(above)>max(2*cap,40) and sum(x<=price+3 for x in above)<=1:
        return cap
    return price


def steps(a,live):
    # One isolated price for an attainable group. A subsequent two-turn
    # pause limits the damage even if both wagers were doubled.
    if (not 85<=a.t<=92 or a.cash<900 or len(live)<3 or
        any(e.last>2 or e.power>5 for e in live) or
        max(a._tape[0,a.t-3:a.t-1,a.pos])>1):return 1
    gaps=[e.mu-a.cash for e in live if e.var<=16]
    targets=sorted(x for x in gaps if 0<x<=12)
    if len(targets)<2:return 1
    b=math.ceil(targets[1]+1)
    if b%2==0:b+=1
    if len({round(x) for x in gaps if -2*b<x<=0})>1:return 1
    return int(min(b,a.cash))


def split_bid(a,live,price):
    # Price along the rank frontier when almost all observable wagers
    # have remained small. Avoid chasing a single far-away chip leader.
    if not 93<=a.t<=99 or len(live)<3 or a.cash<24:return price
    if sum(e.last>8 for e in live)>1:return price
    rivals=[(round(e.mu-a.cash),max(1,e.last)) for e in live if e.var<=100 and e.last<=8]
    groups=sorted({gap+stake for gap,stake in rivals if gap>0})
    if not groups or groups[0]>200:return price
    cand=groups[0]
    if len(groups)>1 and groups[1]<=cand*1.6+3:cand=groups[1]
    if cand>a.cash//(2 if a.t>97 else 4):return price
    if price<cand and a.t>=98:return price
    below=sum(1 for gap,stake in rivals if -cand+stake<gap<=0)
    if below>1:return price
    if price>max(3*cand,50) or price==1 and a.t<97 and cand<35 and below==0:
        return int(cand)
    return price


class Agent(tells_agent.Agent):
    def act(self,obs):
        stage=obs['stage']
        if (stage=='first_act' and VARIANT in ('OrbitEnd','Accord') and self.t==100
                and self.b>0 and self.hand[0]!=21):
            from .outcomes import final
            self._draft=self._once=None
            action,self.end=final(self,obs)
            return action
        result=super().act(obs)
        if stage=='opening' and self.observe and VARIANT in ('Merit','Accord'):
            # Keep observing when hidden dealer outcomes could dominate
            # the relative ledger. Otherwise retain the free surrender.
            threshold=28 if self.t<80 else 12 if self.t<93 else 5
            self.observe=any(b>=threshold and abs(self.est[p].mu-self.cash)<=max(100,4*b)
                             for p,(_,b) in self.prev.items())
        return result

    def bet(self):
        native=super().bet()
        if self.t<85 or self.t>=100 or self.cash<1:return native
        live=[self.est[p] for p,(_,b) in self.prev.items() if b>0]
        if self.t<=92 and native==1 and VARIANT in ('Step','Accord'):
            return steps(self,live)
        if VARIANT in ('Ladder','Accord'):
            native=split_bid(self,live,native)
        if VARIANT in ('Buffer','Accord'):
            native=reserve(self.cash,live,self.t,native)
        return int(max(1,min(self.cash,native)))

