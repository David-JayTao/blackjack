"""Last-hand review using the same public stress cases for each proposal."""
from math import sqrt
from . import qh_end


def _cases(peers, rising):
    # These are stress cases, not inferred event probabilities. Move each
    # uncertain stack independently in addition to coordinated shifts.
    center = tuple(max(1,round(e.mu)) for e in peers)
    steps = tuple(round(1.5*sqrt(max(0,e.var))) for e in peers)
    stacks = {center}
    for sign in (-1,1):
        shift = tuple(max(1,v+sign*d) for v,d in zip(center,steps))
        stacks.add(shift)
        for i,d in enumerate(steps):
            if d:
                stacks.add(center[:i]+(shift[i],)+center[i+1:])
    for row in sorted(stacks):
        for scale in ((0,1,2) if rising else (0,1)):
            wagers = [min(v,max(1,round(scale*e.last))) for v,e in zip(row,peers)]
            yield ({v+b for v,b in zip(row,wagers)},
                   {v-b for v,b in zip(row,wagers)},set(row))


def _profile(c, bid, cases):
    def higher(levels, amount):
        return sum(v>amount for v in levels)
    return [(higher(win,c+bid),higher(loss,c-bid),
             higher(win,c-bid),higher(flat,c-bid)) for win,loss,flat in cases]


def _improvement(candidate, incumbent):
    # Fewer distinct higher chip levels is better. Never give up a common
    # win in any tested state, or turn a protected top two into third or
    # worse. A small lead can trade one tier for a shot at first.
    score = 0
    for new, old in zip(candidate,incumbent):
        if new[0]>old[0] or any(x>y and x>=2 for x,y in zip(new[1:],old[1:])):
            return 0
        if new[0]<old[0] and new[0]<=1:
            score += 4*(old[0]-new[0])
        score += 3*(old[1]-new[1]) + old[2]-new[2] + old[3]-new[3]
    return score


def choose(a, quotes, weigh, shock):
    bid, owner, limit, label = qh_end.choose(a,quotes,weigh,shock)
    peers = [a.est[i] for i,(_,stake) in a.prev.items()
             if stake>0 and (a.est[i].mu>0 or a.est[i].var>0)]
    c = int(a.cash)
    if label in ('Unit','Hold'):
        return bid,owner,limit,label
    # A spike which has already retreated to the minimum gives no usable
    # new level. Otherwise stress all prices before accepting any change.
    if shock and max(e.last for e in peers)<=1:
        return bid,owner,limit,label
    cases = list(_cases(peers,shock))
    original = _profile(c,bid,cases)
    best = original
    gain = 0
    seen = {bid}
    for name, price in (('Weigh',weigh),('Accord',quotes['Accord']),('Cloud',quotes['Cloud'])):
        price = int(price)
        if price in seen or not 1<=price<=c:
            continue
        seen.add(price)
        profile = _profile(c,price,cases)
        value = _improvement(profile,original)
        if value>gain:
            gain,bid,label,best = value,price,name,profile
            owner = 'Accord' if name=='Accord' else 'Cloud'
            limit = c
    if 2*bid<=c:
        doubled = _profile(c,2*bid,cases)
        if (all(x[0]==y[0] for x,y in zip(best,doubled)) and
                any(x[1]<y[1] and x[1]<=1 for x,y in zip(best,doubled))):
            limit = bid
    return bid,owner,limit,label
