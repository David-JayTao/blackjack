"""Six-seat public forecasts at hand 100, before any current bid is visible."""
import numpy as np

from . import (exposure, features, forecastnet, menu, oldreach, parent,
               people, pivot, reach, score_net, watch, window)


def _states(ledger, seats, cash, integrate):
    """Center plus paired shifts for up to three uncertain public balances.

    Keep the most relevant large errors. A rival near our own balance can
    reverse the order even if its uncertainty is smaller than a runaway's.
    The original variance stays in the model as a reliability descriptor.
    """
    if integrate:
        ids = np.flatnonzero(seats)
        sigma = np.sqrt(np.maximum(ledger[0,8+ids], 0.))
        gap = np.abs(ledger[0,ids]-cash)
        order = np.argsort(-sigma/(1.+gap/max(50.,cash)), kind='stable')
        slots = [k for k in order if sigma[k] >= max(3.,.008*cash)][:3]
        if slots:
            n = len(slots)*2
            view = np.repeat(ledger,n+1,0)
            for row,k in enumerate(slots):
                seat = ids[k]
                diff = 1.1*sigma[k]
                view[2*row+1,seat] = max(1.,ledger[0,seat]-diff)
                view[2*row+2,seat] = max(1.,ledger[0,seat]+diff)
            return view, np.array([.4]+[.6/n]*n, np.float32)
    return ledger, np.ones(1, np.float32)


def _supplement(prices, anchor, cash, ledger, seats):
    """Use only redundant proposal slots. Keep the learned anchor and unit."""
    bids = prices.copy()
    fixed = {0,1,anchor}
    seen = {int(bids[i]) for i in fixed}
    free = []
    for i, value in enumerate(bids):
        if i in fixed:
            continue
        if value in seen:
            free.append(i)
        seen.add(int(value))
    if not free:
        return bids
    ids = np.flatnonzero(seats)
    sigma = np.sqrt(np.maximum(0.,ledger[0,8+ids]))
    upper = np.ceil(ledger[0,ids]+.4*sigma).astype(np.int64)
    last = ledger[0,24+ids].astype(np.int64)
    # Landing on a rival's terminal balance after a loss already suffices:
    # the judge only counts *strictly* higher distinct chip levels.
    additions = []
    for floor in (upper, upper-last, upper-np.maximum(1,(upper-1)//2)):
        targets = np.unique(floor[(floor>0)&(floor<cash)])
        if len(targets):
            additions.extend(cash-v for v in targets[:2])
            additions.append(2*(cash-targets[-1])+1)  # odd surrender price
    for b in additions:
        if not free:
            break
        if 0 < b < cash and b not in seen:
            bids[free.pop()] = b
            seen.add(int(b))
    return bids


def _downside(encoded):
    """Incremental loss of a protected place under common loss scenarios.

    The exposure columns count distinct levels divided by seven. A score
    drop into fifth or sixth matters only when the one-chip fallback would
    have avoided it. This charges no fixed penalty for having little cash.
    """
    order = [exposure.NAMES.index(k+'_ll') for k in exposure.SCENARIOS]
    higher = np.rint(7*encoded[:,:,order])
    cost = .4*(higher>=4) + .6*(higher>=5)
    # Unit, catch-up, half, twice-last, all-in and observed-style stresses.
    return (cost-cost[:,1:2,:]) @ np.array([.30,.10,.25,.10,.05,.20])


def final_price(agent, kind):
    """Replacement for Tells.bet on hand 100. One action update per call."""
    if kind not in ('Cushion','Cloud','Weigh'):
        raise ValueError('Unknown final price policy')
    if agent.t != 100 or agent._size != 6 or agent.cash <= 0:
        raise ValueError('Expected funded final quote at a six-person table')
    protect = kind != 'Cloud'
    # Anchor's on-card decision needs the original, pre-update public state.
    prior = agent.action
    ledger = agent._ledger(prior)
    agent._prior = ledger
    weights, original = reach._forecast(6), oldreach.weights(6)
    if weights is None or original is None:
        return reach.Agent.bet(agent)
    q = watch.Agent.bet(agent)
    tape = agent._tape
    c, p, b = (np.array([v],np.int32) for v in (agent.cash,agent.pos,q))
    live = ((ledger[0,32:40].astype(np.int32)&1)!=0) & (tape[0,-1]>0)
    live[agent.pos] = False
    if not live.any() or agent.cash == 1:
        return 1

    # Use the exact original proposal chain before changing any ranking.
    args = (100,c,p,ledger,tape,b)
    old = window.prices(*args,np)
    x = features.encode(*args,old,np)
    first = pivot.select(x,old,parent._weights(6,100)) if 100 in agent._enabled else b
    bids = menu.prices(100,c,p,ledger,tape,first,np)
    encoded = exposure.encode(c,p,ledger,tape,bids,np)
    mu, sd = score_net.infer(x,encoded,original,np)
    ix = int(pivot.index(bids,mu,sd,original['penalty'],original['gate'],np)[0])
    prices = bids[0]
    if protect:
        prices = _supplement(prices,ix,agent.cash,ledger,live)
    # Prices are held fixed across states. Reoptimizing the menu separately
    # for each perturbation would compare unrelated stakes at the same index.
    states, mass = _states(ledger,live,agent.cash,kind!='Cushion')
    n = len(states)
    if n > 1:
        c,p,tape,b = (np.repeat(v,n,0) for v in (c,p,tape,b))
        args = (100,c,p,states,tape,b)
        x = features.encode(*args,window.prices(*args,np),np)
    candidates = np.broadcast_to(prices,(n,len(prices)))
    if n > 1 or protect:
        encoded = exposure.encode(c,p,states,tape,candidates,np)
    peers, valid = people.encode(c,p,states,tape,np)
    pred = forecastnet.infer(x,encoded,peers,valid,candidates,weights,np)
    score = pred[...,0] - weights['aversion']*pred[...,3] + weights['podium']*pred[...,2]
    # Compare three paired gains. In the conservative plans use the unit
    # quote as the reference, even when the old selector itself was risky.
    ref = 1 if protect else ix
    paired = score-score[:,:,ref:ref+1]
    gain = (paired*mass[None,:,None]).sum(1)
    mean = gain.mean(0)
    disagreement = np.sqrt(((gain-mean)**2).mean(0))
    value = mean - (.35 if protect else weights['penalty'])*disagreement
    if protect:
        value = value - .125*(mass @ _downside(encoded))
    value = value - weights['gate']*(prices != prices[ix])
    return int(prices[np.argmax(value)])
