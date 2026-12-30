
from math import log1p, copysign
from pathlib import Path
from struct import pack, unpack
import json


@lru_cache(1)
def _rules():
    # Only immutable inference constants are shared within one Python process.
    with (Path(__file__).resolve().parent / 'rank.json').open(encoding='utf8') as f:
        return json.load(f)


def _bounded_log(z):
    return copysign(log1p(abs(z)) * .16, z)


def _f32(values):
    fmt = '<' + str(len(values)) + 'f'
    return unpack(fmt, pack(fmt, *values))


def _leaf(tree, x):
    row = tree[0]
    while row[0] >= 0:
        j, left, right, threshold = row
        row = tree[left if x[j] <= threshold else right]
    return row[1]


def _offers(c, n, forecasts):
    def cap(v):
        return int(max(1, min(v, c-2*n)))
    if not forecasts:
        return [1]*7
    k = len(forecasts)
    base = cap(chord(c, n, forecasts))
    high = sorted(m+.75*s for m, s in forecasts)
    mid = sorted(m+.10*s for m, s in forecasts)
    gap = [ceil(m+.25*s)-c for m,s in forecasts]
    nearest = min((z for z in gap if z>0), default=1)
    # Symmetric one-step utility is one proposal among several.
    def utility(x):
        return sum(.5+.5*tanh(.86*(x-m)/s) for m,s in forecasts)
    best, sym = utility(c)+.014, 1
    for m, s in forecasts:
        for z in (0., .8, 2.):
            b = cap(ceil(m+z*s)-c)
            if b == 1:
                continue
            score = .49*utility(c+b)+.51*utility(c-b)
            if score>best:
                sym,best=b,score
    return [base,1,cap(max(base,ceil(high[(3*k-1)//4])-c)),cap(min(nearest,(c+3)//4)),
            cap(ceil(max(m+.40*s for m,s in forecasts))+2-c),sym,cap(ceil(mid[k//2])+3-c)]


def _public(agent, peers, forecasts, bids):
    # Public information available before the next opening.
    n, c = 101-agent.t, agent.cash
    data = sorted((e.mu-c,e.last,sqrt(e.power),sqrt(e.var),s) for e,(_,s) in zip(peers,forecasts))
    def sat(x):
        return x/(1+abs(x))
    low = min((-v[0] for v in data if v[0]<=0), default=1e5)
    high = min((v[0] for v in data if v[0]>0), default=1e5)
    l = _bounded_log
    x = [(n-1.)/7,n==1,n<=2,(agent.pos-2.5)/2.5,l(c-1000),sat((c-1010.)/20),len(data)*.2,
         sum(v[0]>0 for v in data)*.2,sum(v[1]>=5 for v in data)*.2,sum(v[1]==1 for v in data)*.2,
         l(low),l(high),min(1.,agent.age/8.),l(agent.smooth),l(max((v[2] for v in data),default=0)),
         l(max((v[3] for v in data),default=0))]
    x.extend(l(agent.recent[(agent.t-j)%5]) for j in range(1,5))
    x.extend(agent.action==k for k in range(4))
    x.extend(l(b-1) for b in bids)
    for gap,last,power,sd,scale in data:
        x.extend([l(gap),sat(gap/(1+scale)),l(last),l(power),l(sd)])
    return _f32(x+[0]*(56-len(x)))


def _last_features(c, seat, smooth, age, peers, bids):
    # Compare settlement levels across five plausible distributions of other scores.
    data=[(e.mu-c,e.last,sqrt(1+e.var),sqrt(e.power)) for e in peers]
    lead=max(v[0] for v in data)
    peak=max(v[1] for v in data)
    l=_bounded_log
    common=[1,seat,len(data),sum(d[0]>0 for d in data),sum(e.last==1 for e in peers),
            sum(e.last>=5 for e in peers),l(peak),l(max(d[3] for d in data)),l(max(sqrt(e.var) for e in peers)),
            l(lead),l(smooth),age,l(c-1000)]
    levels=sorted(gap+sd for gap,last,sd,power in data)
    cover=sorted(gap+last+sd for gap,last,sd,power in data)
    new=[ceil(levels[-1]+2),ceil(cover[-1]+2),ceil(cover[(3*len(data)-1)//4]+2),
         ceil(levels[-1]*.55),ceil(1.7*max(0.,lead)+12),ceil(.35*c),ceil(.85*c),
         ceil(max(0.,lead)+max(10.,.15*peak)),ceil(levels[len(data)//2]+max(8.,.08*peak))]
    for b in dict.fromkeys(max(1,min(c-2,int(q))) for q in bids+new):
        if b==1:
            continue
        x=common+[l(b),b/max(1,c),2*b<=c,l(b-lead),l(b-peak),l(b+lead),l(bids[0]),l(bids[2])]
        for h in range(5):
            totals=[0.]*5
            for gap,last,sd,power in data:
                race=max(1.,min(max(1.,c+gap-2),max(0.,lead)-gap+3))
                stake=last if h==2 else race if h==3 else max(1.,1.65*last)
                scale=sqrt(sd*sd+(.72*last+.28*power)**2) if h==0 else sd
                def val(y,sign):
                    if h<=1:
                        return .5+.5*tanh(.86*(y+.5-gap)/scale)
                    up=.5+.5*tanh(.86*(y+.5-gap-stake)/scale)
                    down=.5+.5*tanh(.86*(y+.5-gap+stake)/scale)
                    return (.5+.16*sign)*up+(.5-.16*sign)*down
                u=val(0,0)
                for j,(delta,sign) in enumerate(((b,1),(-b,-1),(2*b,1),(-2*b,-1),(-(b//2),0))):
                    totals[j]+=val(delta,sign)-u
            x.extend(totals+[.49*totals[0]+.51*totals[1]])
        yield b,_f32(x)


class Agent(_Base):
    def __init__(self, id):
        super().__init__(id)
        self.rank_rules = _rules()

    def bet(self):
        if self.t < 93:
            return 1
        n, c = 101-self.t, self.cash
        peers=[self.est[i] for i in self.prev]
        forecasts=[e.forecast(n) for e in peers]
        if self.t in (93,97,100):
            self.action=self.choose(forecasts)
        if not peers or c<=2*n:
            return 1
        bids=_offers(c,n,forecasts)
        if self.t<100:
            tree=self.rank_rules['opening']
            if not tree:
                return bids[self.action]
            x=_public(self,peers,forecasts,bids)
            scores=_leaf(tree,x)
            a=max((i for i,b in enumerate(bids) if bids.index(b)==i),key=lambda i:scores[i])
            return bids[a]
        best,bid=0.,1
        bias,trees=self.rank_rules['final']
        for b,x in _last_features(c,self.pos,self.smooth,self.age,peers,bids):
            q=bias
            for tr in trees:
                q+=_leaf(tr,x)
            if q>best:
                best,bid=q,b
        if 2*bid==c and bid>1:
            bid-=1
        return int(bid)
