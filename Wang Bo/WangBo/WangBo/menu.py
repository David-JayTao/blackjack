"""Last-hand prices using prior public information only.

Amounts on other seats are hypotheses, never their unannounced final bids.
All endpoints are in integer chips, so a matching finish is a rank gain.
"""
import numpy as np


ARMS = (
    'original', 'unit', 'max_double', 'keep_one', 'surrender_odd',
    'unit_top', 'unit_nearest', 'repeat_top', 'repeat_loss', 'recent_peak',
    'half_top', 'half_strict', 'half_loss', 'half_mid', 'half_double',
    'half_second', 'half_nearest', 'half_median', 'half_upper', 'half_exact',
    'near_full_top', 'near_full_nearest', 'near_full_double', 'all_in_top',
    'third35_top', 'high85_top', 'quarter_top', 'third35_nearest', 'high85_nearest',
    'race', 'mean_rank', 'worst_rank',
)
_INF = 1 << 29


def _int(x, xp):
    return x.astype(np.int32,copy=False) if xp is np else x.to(dtype=xp.int32)


def _rank_choices(cash, cap, live, chips, stakes, xp):
    """Exact dense-rank search for a small set of common result scenarios.

    For a fixed table outcome, spending more between inclusive winning
    breakpoints cannot improve either common result (WW or LL). Evaluate
    those breakpoints and the legal minimum. Weight each scenario equally.
    """
    one=xp.ones_like(cash[:,None])
    levels=[(chips+v,chips-v) for v in stakes]
    join=np.concatenate if xp is np else xp.cat
    anchors=join([one]+[xp.where(live,high-cash[:,None],1) for high,_ in levels],1)
    bids=xp.minimum(cap[:,None],xp.maximum(one,anchors))
    up,down=cash[:,None]+bids,cash[:,None]-bids
    total,worst=xp.zeros_like(bids),xp.zeros_like(bids)

    def ahead(finish,mine):
        # Collapse tied competitors into one level before counting those ahead.
        levels=xp.where(live,finish,-1)
        ordered=np.sort(levels,1) if xp is np else xp.sort(levels,dim=1).values
        distinct=join([one>0,ordered[:,1:]!=ordered[:,:-1]],1)
        eligible=xp.where(distinct,ordered,-1)
        return xp.sum(eligible[:,None,:]>mine[:,:,None],2,dtype=xp.int32)

    for high,low in levels:
        w,l=ahead(high,up),ahead(low,down)
        total=total+w+l
        worst=xp.maximum(worst,xp.maximum(w,l))

    def smallest(cost):
        tied=cost==xp.amin(cost,1)[:,None]
        return xp.amin(xp.where(tied,bids,_INF),1)

    # At most seven distinct higher levels on each of the eight outcomes.
    return smallest(total),smallest(worst*(14*len(levels)+1)+total)


def prices(hand,cash,seat,ledger,tape,original,xp):
    """Return [B,32] int32 bids on the input device (NumPy or torch).

    Inputs are cash[B], absolute seat[B], own pre-quote ledger[B,48],
    accepted opening stakes through hand 99 [B,99,8], legal parent bid[B].
    The parent is retained as-is, including a possible all-in. Other bids
    preserve one chip when possible. Zero cash has zero alternatives.
    """
    b=cash.shape[0]
    if (not isinstance(hand,(int,np.integer)) or hand!=100 or cash.shape!=(b,)
            or seat.shape!=(b,) or ledger.shape!=(b,48) or tape.shape!=(b,99,8)
            or original.shape!=(b,)):
        raise ValueError('Need hand 100, own ledger and exactly 99 completed openings')
    c,base=_int(cash,xp),_int(original,xp)
    one=xp.ones_like(c)
    cap=xp.maximum(c-1,one)
    dcap=xp.maximum(cap//2,one)
    ids=np.arange(8) if xp is np else xp.arange(8,device=cash.device)
    seen=(_int(ledger[:,32:40],xp)&1)!=0
    recent=_int(tape[:,-4:],xp)
    live=seen&(ids[None,:]!=seat[:,None])&(recent[:,-1]>0)
    mu=xp.where(live,ledger[:,:8],0.)
    variance=xp.where(live,ledger[:,8:16],0.)
    stack=xp.maximum(one[:,None],_int(xp.round(mu),xp))
    last=xp.minimum(stack,recent[:,-1])
    full=xp.maximum(one[:,None],stack-2)
    half=xp.maximum(one[:,None],(stack-1)//2)
    upper=_int(xp.ceil(mu+xp.sqrt(xp.maximum(variance,xp.zeros_like(variance)))),xp)
    upper=xp.maximum(stack,upper)

    def highest(level):
        return xp.amax(xp.where(live,level,0),1)

    def top(level):
        # If a runaway leader is out of reach, target the highest reachable
        # level. If none is reachable, the caller still has a double option.
        return highest(xp.where(level<=(c+cap)[:,None],level,0))-c

    def nearest(level):
        gaps=level-c[:,None]
        eligible=live&(gaps>0)&(gaps<=cap[:,None])
        low=xp.amin(xp.where(eligible,gaps,_INF),1)
        return xp.where(low==_INF,1,low)

    def twice(level):
        goal=highest(xp.where(level<=(c+2*dcap)[:,None],level,0))-c
        return xp.minimum(dcap,(goal+1)//2)

    u=stack+1
    high=stack+half
    guard=c-highest(stack-half)
    need=top(high)
    lo,hi=xp.maximum(need,one),xp.minimum(guard,cap)
    mid=xp.where(lo<=hi,(lo+hi)//2,lo)
    leader=highest(high)
    second=highest(xp.where(high<leader[:,None],high,0))
    second=xp.where(second>0,second,leader)
    # A seat median deliberately keeps the mass of a tied cluster. The
    # second-place and dense-rank searches above and below collapse ties.
    ordered=xp.where(live,high,_INF)
    ordered=np.sort(ordered,1) if xp is np else xp.sort(ordered,dim=1).values
    pivot=xp.sum(live,1,dtype=xp.int64)//2
    idx=np.arange(b) if xp is np else xp.arange(b,device=c.device)
    median=ordered[idx,pivot]
    odd=xp.minimum(2*(c-highest(stack))+1,cap-(cap+1)%2)
    high85=stack+xp.minimum(full,(85*stack+99)//100)
    third35=stack+xp.minimum(full,(35*stack+99)//100)
    # Simultaneous responses to the publicly estimated top balance.
    frontier=xp.maximum(c,highest(stack))
    race=stack+xp.minimum(full,frontier[:,None]-stack+3)
    mean,worst=_rank_choices(c,cap,live,stack,(one[:,None],last,half,full),xp)
    options=xp.stack((
        one,dcap,cap,odd,top(u),nearest(u),top(stack+last),c-highest(stack-last),
        top(stack+xp.minimum(stack,xp.amax(recent,1))),
        need,need+1,guard,mid,twice(high),second-c,nearest(high),median-c,
        top(upper+xp.maximum(one[:,None],(upper-1)//2)),top(stack+stack//2),
        top(stack+full),nearest(stack+full),twice(stack+full),top(stack*2),
        top(third35),top(high85),top(stack+(stack+3)//4),
        nearest(third35),nearest(high85),top(race),mean,worst,
    ),1)
    options=xp.minimum(cap[:,None],xp.maximum(one[:,None],options))
    options=xp.where(xp.any(live,1)[:,None],options,1)
    options=xp.where(c[:,None]>0,options,0)
    join=np.concatenate if xp is np else xp.cat
    return _int(join((base[:,None],options),1),xp)
