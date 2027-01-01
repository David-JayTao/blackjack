"""Public proposal features immediately before opening 100.

Each row is independent of the other proposed prices, including column zero.
The six scenarios are stress tests using past data only. They are deliberately
unweighted. The model can learn which scenarios matter in a given field.

Columns ending ww or ll count distinct higher projected chip levels divided
by seven, except early_ww and late_ww which count rival seats by visibility.
The other suffixes describe our outcome then the opponent's. In all columns
exact ties cost zero places. The tie and short diagnostics count individual
seats on or one chip above our projected level. Zero-balance outcomes are
chip-level proxies. The judge determines elimination order.
"""
import numpy as np


SCENARIOS=('unit','low','half','twice','all','style')
NAMES=(
    'fraction','price','odd','unit','can_double','lose_all','double_bust',
    'outside_six','quiet','burst','cooldown','relaunched','untracked','levels',
    *(f'{tag}_{outcome}' for tag in SCENARIOS for outcome in ('ww','ll')),
    'tie_win','short_win','tie_loss','short_loss',
    'double_ww','double_ll','natural_ww','surrender_push',
    'mixed_wl','mixed_lw','early_ww','late_ww','uncertain','break_even',
)
DIM=len(NAMES)


def encode(cash,seat,ledger,tape,menu,xp):
    """Return float32[B,32,40] for NumPy or torch.

    Input tape is exactly the 99 completed openings in absolute seat order.
    Only ledger flag bit 0 grants access to a rival's estimated chip level.
    Posting histories can be public even for seats without a tracked balance.
    """
    b=cash.shape[0]
    if (cash.shape!=(b,) or seat.shape!=(b,) or ledger.shape!=(b,48) or
            tape.shape!=(b,99,8) or menu.shape!=(b,32)):
        raise ValueError('Expected one public observer, 99 openings and 32 proposals')

    def cast(x,dtype=xp.float32):
        return x.astype(dtype,copy=False) if xp is np else x.to(dtype=dtype)

    def seats(x):
        return x.sum(-1,dtype=xp.float32)/7.

    ids=np.arange(8) if xp is np else xp.arange(8,device=cash.device)
    me=seat[:,None]
    live=(tape[:,-1,:]>0)&(ids[None,:]!=me)
    valid=live&((cast(ledger[:,32:40],xp.int32)&1)!=0)
    c=cast(cash,xp.int32)[:,None]
    bid=cast(menu,xp.int32)
    one=xp.ones_like(c)
    initial=cast(xp.round(xp.where(valid,ledger[:,:8],0.)),xp.int32)
    balance=xp.maximum(one,initial)
    var=xp.where(valid,ledger[:,8:16],0.)
    sigma=cast(xp.sqrt(xp.maximum(var,xp.zeros_like(var))))
    last=xp.minimum(balance,cast(tape[:,-1,:],xp.int32))
    quiet=live&xp.all(tape[:,:92,:]==1,1)
    tail=tape[:,92:,:]
    loud=tail>=5
    peak=xp.amax(tail,1)
    burst=quiet&(peak>=80)
    first=xp.cumsum(loud,1,dtype=xp.int32)>0
    paused=first&(tail<=3)
    repeated=xp.any(loud&(xp.cumsum(paused,1,dtype=xp.int32)>0),1)
    ticks=ids[1:][None,:,None]
    elapsed=7-xp.amax(xp.where(loud,ticks,0),1)
    rest=live&xp.any(loud,1)&(last<=3)
    cooldown=xp.where(rest,cast(elapsed)/6.,0.)

    # Scenarios apply separately to each seat. A small catch-up reaches
    # the current leader plus one chip. Half reserves one chip after a
    # double when possible. Twice is a legal double of the previous bid,
    # otherwise a repeat. All is an unconditional entire-stack stress.
    leader=xp.amax(xp.where(valid,balance,0),1)[:,None]
    low=xp.minimum(balance,xp.maximum(one,xp.maximum(leader,c)-balance+1))
    half=xp.maximum(one,(balance-1)//2)
    twice=xp.where(2*last<=balance,2*last,last)
    # Under the style scenario a quiet rival that just withdrew after a
    # surge may return at half size. A long retreat is less informative.
    # Other active players repeat their actual price, including unit bids.
    returner=rest&((elapsed<=2)|repeated)
    style=xp.where(burst&returner,half,xp.where(burst&rest,low,last))
    unit=xp.ones_like(balance)
    before=ids[None,:]<ids[:,None]

    def distinct(level):
        equal=level[:,:,None]==level[:,None,:]
        return valid&~xp.any(equal&before&valid[:,None,:],2)

    def ahead(level,ours):
        return seats((level[:,None,:]>ours[:,:,None])&distinct(level)[:,None,:])

    now=seats(distinct(balance)&(balance>c))[:,None]
    win,loss=c+bid,c-bid
    can_double=(bid>0)&(2*bid<=c)
    # Process each scenario separately. The largest comparison tensor
    # holds 32 proposals by eight opponents per observation.
    paired=[]
    for risk in (unit,low,half,twice,balance,style):
        paired.extend((ahead(balance+risk,win),ahead(balance-risk,loss)))

    high=balance+half
    floor=balance-half
    diff=high[:,None,:]-win[:,:,None]
    below=floor[:,None,:]-loss[:,:,None]
    mask=valid[:,None,:]
    tie_w=seats(mask&(diff==0))
    short_w=seats(mask&(diff==1))
    tie_l=seats(mask&(below==0))
    short_l=seats(mask&(below==1))
    early=seats(mask&(diff>0)&(ids<6))
    late=seats(mask&(diff>0)&(ids>=6))
    # Each eligible seat contributes once if uncertainty could change a
    # comparison under a common win, loss, or stationary opponent.
    close=xp.minimum(xp.abs(diff),xp.abs(below))
    close=xp.minimum(close,xp.abs(balance[:,None,:]-win[:,:,None]))
    close=xp.minimum(close,xp.abs(balance[:,None,:]-loss[:,:,None]))
    uncertain=seats(mask&(sigma[:,None,:]>0)&(close<=sigma[:,None,:]))

    # Fraction of common wins required for a projected gain to offset
    # a projected loss under style, ignoring other outcomes. Zero means
    # no downside, one means no upside when losing places is possible.
    gain=xp.maximum(now-paired[-2],xp.zeros_like(now))
    drop=xp.maximum(paired[-1]-now,xp.zeros_like(now))
    threshold=drop/xp.maximum(gain+drop,xp.ones_like(now)/7.)
    own=cast(bid)
    fields=(
        own/cast(xp.maximum(c,one)),own/(own+40.),bid%2,bid==1,
        can_double,bid==c,can_double&(2*bid==c),
        me>=6,seats(quiet)[:,None],seats(burst)[:,None],seats(cooldown)[:,None],
        seats(live&repeated)[:,None],seats(live&~valid)[:,None],now,
        *paired,tie_w,short_w,tie_l,short_l,
        ahead(high,xp.where(can_double,c+2*bid,win)),
        ahead(floor,xp.where(can_double,c-2*bid,loss)),
        ahead(high,c+(3*bid)//2),ahead(balance,c-bid//2),
        ahead(floor,win),ahead(high,loss),early,late,uncertain,threshold,
    )
    # Vector columns are expanded without allocating an all-ones matrix.
    broadcast=np.broadcast_to if xp is np else xp.broadcast_to
    result=xp.stack(tuple(broadcast(cast(v),(b,32)) for v in fields),2)
    return xp.where((c>0)[:,:,None],result,0.)
