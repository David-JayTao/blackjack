"""Review hands 97–100 using completed openings only."""
from math import ceil, sqrt
from . import qh_budget, qh_adapt, qhr_end


def _crossings(c, levels):
    """Count distinct higher levels reached on a win versus repeated wagers."""
    return {mu+stake-c for mu,stake,_ in levels if mu>c}


def choose(a, quotes, drawdown):
    if a.t < 97:
        return qh_budget.choose(a,quotes,drawdown)
    if a.t == 100:
        shock,_,_ = qh_adapt.analyze(a,quotes)
        return (*qhr_end.choose(a,quotes,quotes["Horizon"],shock),shock)

    original = qh_budget.choose(a,quotes,drawdown)
    price,owner,limit,label,shock = original
    c,t = int(a.cash),a.t
    peers = [a.est[i] for i,(_,amount) in a.prev.items()
             if amount>0 and (a.est[i].mu>0 or a.est[i].var>0)]
    if c<=2*(101-t) or len(peers)<2:
        return original
    levels = [(round(e.mu),max(1,int(e.last)),ceil(1.5*sqrt(max(0,e.var))))
              for e in peers]
    # Never spend a small lead that could be an accounting error.
    if any(abs(mu-c)<=err for mu,_,err in levels):
        return original
    above = _crossings(c,levels)
    behind = [(c-mu-err,stake) for mu,stake,err in levels if mu<c]
    ceiling = qh_budget._loss_budget(a,peers,shock,drawdown)
    if label in ("Buffer","Ladder") and above:
        # A single short step can waste a real chance to reach first or
        # jump two tiers. Recover the original price within the loss budget.
        native = min(int(quotes[owner]),ceiling)
        extra = sum(price<x<=native for x in above)
        if extra and (native>=max(above) or sum(x<=native for x in above)>=2):
            if all(err<=max(2,.08*native) for mu,_,err in levels if mu>c):
                price,limit,label=native,ceiling,"Reach"

    if len(behind)<2:
        return price,owner,limit,label,shock
    cushion = min(gap for gap,_ in behind)
    close = [(gap,b) for gap,b in behind if gap<=.06*c]
    # A trailing player can chase our current balance even after a long
    # series of unit wagers. Bid just enough for a common win under several
    # such attacks. Ordinary losses must still tie or beat stationary peers.
    if len(close)>=2 and price<=max(1,int(.06*c)) and not drawdown:
        margin = ceil(c*{97:.01,98:.015,99:.02}[t])
        targets = [max(margin,stake-gap) for gap,stake in close]
        guard = min(cushion,limit,max(1,int(.04*c)))
        possible = sorted(x for x in targets if x<=guard)
        if len(possible)>=2 and price<possible[1]:
            price = possible[1]
            label = "Pursuit"
    # Preserve near positions if risk cannot buy a higher tier. Leave
    # high bids in place if they reach first/second or can bridge a gap.
    if len(above)<=2 and cushion>=3:
        crossed = any(x<=price for x in above)
        endangered = sum(price>gap for gap,_ in behind)
        if not crossed and endangered>=2 and not any(price<x<=2*price for x in above):
            price = min(price,cushion)
            label = "Protect"
        if (price<=cushion and 2*price>cushion
                and not any(price<x<=2*price for x in above)):
            limit = min(limit,cushion)
    return int(price),owner,int(limit),label,shock

