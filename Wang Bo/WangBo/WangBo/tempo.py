"""Midgame quotes for a quiet six-seat field. Read-only after Tells.bet."""
from bisect import bisect_right
from math import ceil, isfinite, sqrt


def _picture(a, cap):
    # The current opening has not yet been published. Use only accepted
    # stakes on the six most recent *completed* hands.
    t, pos = a.t, a.pos
    tape = a._tape[0,t-7:t-1,:6]
    peers = []
    for i, (_, observed) in a.prev.items():
        if i == pos or not 0 <= i < 6 or observed != tape[-1,i]:
            return None
        if not observed:
            continue
        est = a.est[i]
        if (not isfinite(est.mu) or not isfinite(est.var) or est.var < 0
                or est.last != observed):
            return None
        last = tape[:,i].tolist()
        if len(last) != 6 or min(last) < 1:
            return None
        quiet = max(last) == 1
        gap = round(est.mu)-a.cash
        # A large ambiguous balance near a reachable threshold can reverse
        # both the target and the cushion. Keep the original observer then.
        sigma = sqrt(est.var)
        if sigma > 5 and abs(gap) <= cap+2*sigma:
            return None
        stake = 1 if quiet else max(1, round((observed+sorted(last)[3])*.5))
        margin = ceil(.45*sigma + .20*sqrt(93-t))
        peers.append((gap, stake, margin, quiet))
    if len(peers) < 3 or sum(p[3] for p in peers) < max(3,len(peers)-1):
        return None
    # Do not silently ignore a live seat if the public ledger is incomplete.
    if any(tape[-1,i] > 0 and i != pos and i not in a.prev for i in range(6)):
        return None
    return peers


def _levels(peers, sign, stress=False):
    return sorted({gap+sign*bid+(pad if stress else 0)
                   for gap,bid,pad,_ in peers})


def _ahead(levels, change):
    # Tying an upper tier removes that tier from our dense rank cost.
    return len(levels)-bisect_right(levels,change)


def _cover(peers, targets, cap):
    # Smallest odd bid reaching the top two via at least two higher
    # levels even if the public estimates were optimistic. Keep every
    # current lead on an ordinary loss against stationary competitors.
    adverse = _levels(peers,1,True)
    minimum = max(3,targets[1],adverse[-2] if len(adverse)>=2 else 1)
    bid = minimum | 1
    below = [(gap,b,pad) for gap,b,pad,_ in peers if gap <= 0]
    if bid > cap or not below or any(gap+pad > -bid for gap,_,pad in below):
        return 1
    # Even a doubled loss opposite a winner must leave one protected tier.
    if all(gap+b+pad > -2*bid for gap,b,pad in below):
        return 1
    return bid


def _surge(peers, targets, cap, count):
    wins, losses = _levels(peers,1), _levels(peers,-1)
    flat, stressed = _levels(peers,0), _levels(peers,1,True)
    # Fixed stress weights, not estimated odds. Give common dealer results
    # more weight than opposing outcomes. Include a nonzero price for losing
    # unit-stake free surrender, even on a quiet table.
    shift = .012*max(-2.,min(3.,count))
    cases = ((wins,1,.27+shift),(losses,-1,.27-shift),
             (losses,1,.095),(wins,-1,.105),(flat,0,.12),
             (wins,2,.03),(losses,-2,.03),(stressed,1,.08))
    def loss(bid):
        value = 0.
        for levels, factor, weight in cases:
            delta = factor*bid if factor else -(bid//2)
            higher = _ahead(levels,delta)
            value += weight*(higher+.12*(higher>=2)+.18*(higher>=4))
        return value
    current = _ahead(losses,-1)
    best, selected = loss(1)-.18, 1
    for bid in range(max(targets[1],3)|1,cap+1,2):
        if _ahead(wins,bid)>1:
            continue
        # Accept at most one extra lost place on a normal common loss.
        # Staying exposed to two additional drops for a double is too costly.
        if _ahead(losses,-bid)>current+1 or _ahead(losses,-2*bid)>current+1:
            continue
        cost = loss(bid)+.012*(bid-1)
        if cost < best:
            best, selected = cost, bid
    return selected


def price(a, kind, b):
    """Add an occasional group move without replacing a native Tells signal."""
    native = int(b)
    if native != 1 or kind not in ('Surge','Cover'):
        return native
    try:
        if not 65 <= a.t <= 92 or a._size != 6 or not 0 <= a.pos < 6:
            return native
        if a._tape.shape != (1,99,8):
            return native
        own = a._tape[0,:a.t-1,a.pos]
        rest = 4 if kind=='Surge' else 6
        if any(q != 1 for q in own[-rest:].tolist()):
            return native
        # Accepted stakes include earlier native signals and our own moves.
        # A doubled loss still retains the reserve for hands 93 through 100.
        spent = sum(max(0,q-1) for q in own[64:].tolist())
        budget = 32 if kind=='Surge' else 22
        cap = min(17 if kind=='Surge' else 13, 9+2*((a.t-65)//6),
                  (a.cash-930)//2, 1+budget-spent)
        if cap < 3:
            return native
        weights = a._counts.counts.tolist()
        if len(weights)!=10 or any(not 0<=x<=24 for x in weights[:9]) or not 0<=weights[9]<=96:
            return native
        remaining = sum(weights)
        if remaining < 24:
            return native
        count = (weights[0]+weights[-1]-sum(weights[1:6]))*52/max(52.,remaining)
        if count < -1.5:
            return native
        peers = _picture(a,cap)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return native
    if not peers or not 2 <= _ahead(_levels(peers,0),0) <= 4:
        return native
    # Keep one conservative threshold per *current* score tier, even if
    # estimates at that level have different confidence bounds.
    tiers = {}
    for gap, stake, pad, quiet in peers:
        if gap <= 0:
            continue
        required = gap+stake+pad if quiet else cap+1
        tiers[gap] = max(tiers.get(gap,0), required)
    targets = sorted(v for v in tiers.values() if v <= cap)
    if len(targets) < 2:
        return native
    if kind == 'Cover':
        return int(_cover(peers,targets,cap))
    return int(_surge(peers,targets,cap,count))
