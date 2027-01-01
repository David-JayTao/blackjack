"""Public, pre-opening features for the original and wider Flex observers.

Columns 0..46 describe our position and the public betting tape. The next
49 columns contain seven sorted rivals. Columns 96..143 are three vectors
of 16 candidate stake sizes, dense places gained on common wins and places
lost on common losses. Positive pass helps, positive drop hurts. These are
stress scenarios, not forecasts of what cards or prices will be revealed.
"""
import numpy as np


CONTEXT=(
    'hands final refresh cash_gap cash seat eight live visible price fraction small '
    'can_double attempts own_last own_peak units quiet raised major repeated retreat '
    'relaunched matching mismatch other_loud late_volume peak jumped age smooth peak5 '
    'mode ahead levels tied uncertain leader second up cushion target_stake chases '
    'base_pass base_drop lag_bet acting_after'
).split()
PEER=('active','gap','sigma','last','rms','units','peak')
NAMES=(*CONTEXT,*(f'peer{i}_{key}' for i in range(7) for key in PEER),
       *(f'{key}_{i}' for key in ('bid','pass','drop') for i in range(16)))
DIM=len(NAMES)


def encode(hand,cash,seat,ledger,tape,original,menu,xp):
    """Encode public history before one-based hand 93..100 as float32[B,144].

    ledger is the controlled observer's pre-quote state, including its saved
    previous action. Tape contains actual opening prices through hand-1, in
    absolute order. Never reconstruct a rival balance outside its visible mask.
    """
    b=cash.shape[0]
    if (not isinstance(hand,(int,np.integer)) or not 93<=hand<=100 or
            cash.shape!=(b,) or seat.shape!=(b,) or ledger.shape!=(b,48) or
            tape.shape!=(b,hand-1,8) or original.shape!=(b,) or menu.shape!=(b,16)):
        raise ValueError('Expected hand 93..100 and completed [B,hand-1,8] tape, [B,48] ledger, [B,16] menu')
    def cast(x,dtype=xp.float32):
        return x.astype(dtype,copy=False) if xp is np else x.to(dtype=dtype)
    def col(x):
        return x[:,None]
    def take(x,idx):
        return np.take_along_axis(x,idx,1) if xp is np else xp.gather(x,1,idx)
    def sat(x,scale=40.):
        return x/(xp.abs(x)+scale)
    def count(mask):
        return xp.sum(mask,1,dtype=xp.float32)/7.
    def combine(xs,axis):
        return xp.stack(tuple(cast(x) for x in xs),axis)
    ids=np.arange(8) if xp is np else xp.arange(8,device=cash.device)
    me=cast(seat,xp.int64)[:,None]
    left=101-int(hand)
    c=cast(cash)
    q=cast(original)
    one=xp.ones_like(c)
    last=tape[:,-1]
    live=(last>0)&(ids[None,:]!=me)
    mine=ids[None,:]==me
    # Both families can be quiet for 92 hands. Differences from our own
    # public late prices and repeated bursts describe style, not identity.
    clean=live&xp.all(tape[:,:92]==1,1)
    tail=tape[:,92:] if hand>93 else tape[:,91:92]
    clean=clean&xp.all(tail>0,1)
    peak=cast(xp.amax(tail,1))
    large=tail>=5
    total=xp.sum(large,1,dtype=xp.int32)
    past=xp.cumsum(large,1,dtype=xp.int32)
    path=(past>0)&(tail<=3)
    retreat=xp.any(path,1)
    again=xp.any(path&(past<total[:,None,:]),1)
    ours=xp.amax(xp.where(mine[:,None,:],tail,0),2)
    matching=xp.all(tail==ours[:,:,None],1)
    raised=clean&(peak>=5)
    own_last=cast(take(last,me)[:,0])
    own_peak=take(peak,me)[:,0]

    # Flags in 32:40 are independent of the previous stake. Bit 1 can
    # survive a departure. Only bit 0 admits the seat. An original observer
    # never marks positions 6/7 present, a wide observer may mark both.
    flags=cast(ledger[:,32:40],xp.int32)
    valid=live&((flags&1)!=0)
    def visible(start):
        return cast(xp.where(valid,ledger[:,start:start+8],0.),xp.float64)
    mu=visible(0)
    sigma=xp.sqrt(xp.maximum(visible(8),xp.zeros_like(mu)))
    rms=xp.sqrt(xp.maximum(visible(16),xp.zeros_like(mu)))
    prev=visible(24)
    stake=xp.minimum(xp.maximum(.72*prev+.28*rms,xp.ones_like(mu)),xp.maximum(mu,0.*mu))
    level=xp.round(mu)
    gap=level-c[:,None]
    earlier=ids[None,:]<ids[:,None]
    def unique(v):
        same=(v[:,:,None]==v[:,None,:])&earlier
        return valid&~xp.any(same&valid[:,None,:],2)
    def max_gap(mask,values):
        return xp.where(xp.any(mask,1),xp.amax(xp.where(mask,values,-1.e12),1),0.)
    above=valid&(gap>0)
    lead=max_gap(valid,gap)
    second=max_gap(valid&(gap<col(lead)),gap)
    nearest=-max_gap(above,-gap)
    cushion=-max_gap(valid&(gap<=0),gap)
    ahead=count(unique(level)&above)
    # A common win must cover the other player's stake as well as the gap.
    # The direct stake estimate adds one standard deviation. For the chase
    # count assume the required stake doubles after an ordinary loss, keeping
    # one chip. 'attempts' separately budgets doubles of our original stake.
    ask=xp.ceil(gap+stake+sigma)
    target=-max_gap(above,-ask)
    steps=ids[None,:]+1
    chases=xp.sum((steps<=left)&(target[:,None]>0)&
                  (target[:,None]*(2**steps-1)<c[:,None]),1,dtype=xp.float32)/8.
    attempts=xp.floor(xp.maximum(c-1,0.*c)/(2*xp.maximum(q,one)))
    attempts=xp.minimum(attempts,one*left)/8.

    # All 17 prices are evaluated against the same visible rival states.
    # Count distinct predicted chip levels, so tying a cluster buys a single
    # dense place. A tied rival does not count as strictly ahead.
    prices=xp.concatenate((col(q),cast(menu)),1)
    def projected(sign):
        levels=xp.round(mu+sign*stake)
        own=c[:,None]+sign*prices
        higher=(levels[:,None,:]>own[:,:,None])&unique(levels)[:,None,:]
        return xp.sum(higher,2,dtype=xp.float32)/7.
    gain=col(ahead)-projected(1)
    drop=projected(-1)-col(ahead)
    context=combine((
        one*(left/8.),one*(hand==100),one*(hand in (93,97,100)),
        sat(c-1000,100),sat(c,1000),cast(seat)/7.,
        xp.any(tape[:,0,6:]>0,1),count(live),count(valid),
        sat(q),xp.minimum(one,q/xp.maximum(c,one)),q<=3,2*q<=c,attempts,
        sat(own_last),sat(own_peak),count(clean),count(clean&(peak<=3)),
        count(raised),count(clean&(peak>=80)),count(clean&(total>=2)),
        count(clean&retreat),count(clean&again),count(raised&matching),
        count(clean&~matching),count(live&~clean&(last>=5)),
        count(live*total)/tail.shape[1],sat(xp.amax(xp.where(live,peak,0.),1)),
        count(valid&((flags&2)!=0)),sat(ledger[:,40],5.),sat(ledger[:,41]),
        sat(xp.amax(ledger[:,42:47],1)),ledger[:,47]/3.,count(above),ahead,
        count(valid&(gap==0)),count(valid&(sigma>0)&(xp.abs(gap)<=sigma)),
        sat(lead),sat(second),sat(nearest,16.),sat(cushion,16.),sat(target),chases,
        gain[:,0],drop[:,0],sat(q-own_last),count(live&(ids[None,:]>me))
    ),1)
    # Stable mean order matches facet_price, with absolute seat breaking ties.
    key=xp.where(valid,mu,-1.e12)
    order=(np.argsort(-key,axis=1,kind='stable') if xp is np else
           xp.argsort(key,dim=1,descending=True,stable=True))[:,:7]
    index=order[:,:,None]
    slots=combine((valid,sat(mu-c[:,None]),sat(sigma,15.),sat(prev),sat(rms),clean,sat(peak)),2)
    slots=xp.where(valid[:,:,None],slots,0.)
    peers=(np.take_along_axis(slots,index,1) if xp is np else
           xp.gather(slots,1,index.expand(-1,-1,len(PEER))))
    return xp.concatenate((context,peers.reshape(b,49),sat(prices[:,1:]),gain[:,1:],drop[:,1:]),1)
