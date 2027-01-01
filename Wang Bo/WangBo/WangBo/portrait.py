"""Public table portrait immediately before opening 93.

Absolute position is used only to exclude the controlled seat. All opponent
summaries are invariant under seat permutations, including ties. No class is
treated as a player identity. Unknown balance estimates stay masked while
the same seats' public opening histories remain usable.
"""
import numpy as np


_TABLE=(
    'wide live known unknown departed partial cash margin '
    'self_unit self_last self_peak self_activity quiet fixed stable_tail '
    'market_last market_peak market_recent last_hhi recent_hhi all_hhi '
    'top_share peak_gap late_rise'
).split()
_WINDOWS=(('h01_32',0,32),('h33_64',32,64),('h65_80',64,80),
          ('h81_88',80,88),('h89_92',88,92))
_PERIOD='unit active large mean peak switch swing raised_seats'.split()
_LINK=(
    'same_recent same_active sync_rate follow_rate strongest_sync strongest_follow '
    'followers linked_sources follow_peak shared_peak same_as_us later_than_us '
    'jump_rate burst_retreat raised_streak repeated_bursts'
).split()
_RANK=(
    'ahead levels tied duplicates leader runner nearest cushion '
    'ahead_certain ahead_possible around16 around60 ahead80 ahead250 '
    'uncertain mean_sigma high_sigma dense_ww dense_ll dense_half '
    'up_tie down_tie next_ww worst_ww safe_ll mean_gap '
    'top_width lead_quiet lead_raised similar_threat chasing_quiet split_risk'
).split()
_KINDS=('silent','launch','steady','variable')
_STYLE=(
    'size known ahead close gap sigma threat last tail peak switch loud'
).split()
NAMES=(*_TABLE,*(tag+'_'+key for tag,_,_ in _WINDOWS for key in _PERIOD),
       *_LINK,*_RANK,*(tag+'_'+key for tag in _KINDS for key in _STYLE))
DIM=len(NAMES)


def encode(cash,seat,ledger,tape,xp):
    """Return float32[B,160] on the input device for NumPy or torch.

    cash[B] and seat[B] describe us. ledger[B,48] is our pre-bid observer,
    with estimate/variance blocks 0:8 and 8:16 and presence bit 0 in 32:40.
    tape[B,92,8] stores accepted public opening bids, zero for absent seats.
    """
    b=cash.shape[0]
    if cash.shape!=(b,) or seat.shape!=(b,) or ledger.shape!=(b,48) or tape.shape!=(b,92,8):
        raise ValueError('Expected one observer and exactly 92 completed public openings')

    def cast(v,dtype=xp.float32):
        return v.astype(dtype,copy=False) if xp is np else v.to(dtype=dtype)
    def total(v,axis=1):
        return xp.sum(v,axis,dtype=xp.float32)
    def rate(v):
        return total(v)/7.
    def sat(v,k=40.):
        v=cast(v)
        return v/(xp.abs(v)+k)
    def ratio(top,bottom):
        return cast(top)/xp.maximum(cast(bottom),xp.ones_like(bottom,dtype=xp.float32))
    def hhi(amount):
        share=ratio(amount,total(amount)[:,None])
        return total(share*share)
    def average(mask,x):
        return ratio(total(xp.where(mask,x,0.)),total(mask))
    def maximum(mask,x):
        return xp.where(xp.any(mask,1),xp.amax(xp.where(mask,x,-1.e10),1),0.)
    def minimum(mask,x):
        return -maximum(mask,-x)

    ids=np.arange(8) if xp is np else xp.arange(8,device=cash.device)
    self_seat=ids[None,:]==seat[:,None]
    entered=(tape[:,0]>0)&~self_seat
    live=(tape[:,-1]>0)&~self_seat
    known=live&((cast(ledger[:,32:40],xp.int32)&1)!=0)
    c=cast(cash)
    own=xp.amax(xp.where(self_seat[:,None,:],tape,0),2)
    # A departed rival contributes only to the dropout count. Stale chips
    # and historical prices from that seat cannot distort current pressure.
    v=xp.where(live[:,None,:],tape,0)
    active=v>0
    prev=v[:,:-1]
    curr=v[:,1:]
    pairs=(prev>0)&(curr>0)
    changed=pairs&(curr!=prev)
    changes=total(changed)
    swings=xp.where(pairs,xp.abs(curr-prev),0)
    last=cast(v[:,-1])
    peak=cast(xp.amax(v,1))
    tail=v[:,-12:]
    tail_peak=cast(xp.amax(tail,1))
    trailing=total(tail)
    volume=total(v)
    full=xp.all(active,1)
    quiet=full&(peak==1)
    fixed=full&(changes==0)&~quiet
    launch=full&(xp.amax(v[:,:80],1)<5)&(tail_peak>=5)
    steady=full&~(quiet|launch)&(changes<=9)
    variable=live&~(quiet|launch|steady)
    results=[
        total(tape[:,0]>0)>6,rate(live),rate(known),rate(live&~known),
        rate(entered&~live),rate(live&~full),sat(c,1000.),sat(c-1000,80.),
        xp.all(own==1,1),sat(own[:,-1]),sat(xp.amax(own,1)),total(own>=5)/92.,
        rate(quiet),rate(fixed),rate(live&xp.all(tail==tail[:,-1:],1)),
        sat(total(last)),sat(xp.amax(peak,1)),sat(total(trailing)/12.),
        hhi(last),hhi(trailing),hhi(volume),ratio(xp.amax(last,1),total(last)),
        sat(xp.amax(peak,1)-xp.amax(last,1)),rate(launch),
    ]

    # Include the transition into the first round of each later period.
    for _,start,end in _WINDOWS:
        period=v[:,start:end]
        obs=total(total(period>0))
        sl=slice(max(0,start-1),end-1)
        pairs_seen=total(total(pairs[:,sl]))
        results.extend((
            ratio(total(total(period==1)),obs),ratio(total(total(period>=5)),obs),
            ratio(total(total(period>=80)),obs),sat(ratio(total(total(period)),obs)),
            sat(xp.amax(xp.amax(period,1),1)),
            ratio(total(total(changed[:,sl])),pairs_seen),
            sat(ratio(total(total(swings[:,sl])),pairs_seen),12.),
            rate(xp.amax(period,1)>=5),
        ))

    # Require an actual change to a nontrivial price for reaction features.
    # A pair that always bids one must not appear to copy one another.
    notable=changed&(curr>=5)
    different=ids[:,None]!=ids[None,:]
    distinct=live[:,:,None]&live[:,None,:]&different[None]
    pair_n=total(total(distinct))
    same=distinct&xp.all(tail[:,:, :,None]==tail[:,:,None,:],1)
    targets=xp.where(notable[:,-20:],curr[:,-20:],0)
    prior=xp.where(notable[:,-21:-1],prev[:,-20:],0)
    def hits(source):
        agree=targets[:,:,:,None]==source[:,:,None,:]
        return total(agree&(targets[:,:,:,None]>0))*cast(distinct)
    sync=hits(targets)
    follow=hits(prior)
    # The lag is directional. Maxima are shrunk for rare events.
    events=total(targets>0)
    regularizer=events[:,:,None]+2.
    def strength(matches):
        return xp.amax(xp.amax(matches/regularizer,1),1)
    past_peak=xp.amax(prev,2)
    on_peak=notable&(curr==xp.amax(curr,2)[:,:,None])
    after_peak=notable&(curr==past_peak[:,:,None])&(prev!=past_peak[:,:,None])
    jumps=pairs&(prev<=3)&(curr>=20)
    retreats=pairs&(prev>=20)&(curr<=3)
    results.extend((
        ratio(total(total(same)),pair_n),
        ratio(total(total(same&(tail_peak[:,:,None]>=5))),pair_n),
        ratio(total(xp.amax(sync,2)),total(events)),
        ratio(total(xp.amax(follow,2)),total(events)),
        strength(sync),strength(follow),
        rate(xp.amax(follow,2)>=2),rate(xp.amax(follow,1)>=2),
        ratio(total(total(after_peak)),total(total(notable))),
        total(total(on_peak,2)>=2)/91.,
        rate(live&xp.all(v==own[:,:,None],1)),
        ratio(total(total(notable&(curr==own[:,:-1,None]))),total(total(notable))),
        ratio(total(total(jumps)),total(total(pairs))),
        rate(xp.any(retreats,1)),
        rate(xp.all(tail>=5,1)),rate(total(jumps)>=2),
    ))

    mu=xp.where(known,ledger[:,:8],0.)
    var=xp.where(known,ledger[:,8:16],0.)
    sd=xp.sqrt(xp.maximum(var,xp.zeros_like(var)))
    stack=xp.round(mu)
    gap=stack-c[:,None]
    ahead=known&(gap>0)
    best=maximum(known,gap)
    second_mask=known&(gap<best[:,None])
    second=maximum(second_mask,gap)
    close=xp.abs(gap)<=16
    stake=xp.minimum(stack,last)
    up=gap+stake
    down=gap-stake
    half=gap+xp.maximum(xp.floor((stack-1.)/2.),xp.ones_like(stack))
    def separate(x):
        equal=x[:,:,None]==x[:,None,:]
        earlier=ids[None,:]<ids[:,None]
        return known&~xp.any(equal&earlier[None]&known[:,None,:],2)
    unique=separate(gap)
    higher=known&(up>1)
    threat=up+sd
    leaders=known&(gap==best[:,None])
    results.extend((
        rate(ahead),rate(unique&ahead),rate(known&(gap==0)),rate(known&~unique),
        sat(best),sat(second),sat(minimum(ahead,gap),16.),
        sat(minimum(known&(gap<=0),-gap),16.),
        rate(known&(gap>sd)),rate(known&(gap+sd>0)),rate(known&close),
        rate(known&(xp.abs(gap)<=60)),rate(known&(gap>80)),rate(known&(gap>250)),
        rate(known&(sd>0)&(xp.abs(gap)<=sd)),sat(average(known,sd),12.),
        sat(maximum(known,sd),12.),rate(separate(up)&higher),
        rate(separate(down)&(down>-1)),rate(separate(half)&(half>1)),
        rate(known&(up==1)),rate(known&(down==-1)),sat(minimum(higher,up),16.),
        sat(maximum(known,threat)),sat(-maximum(known,down)),sat(average(known,gap)),
        sat(xp.where(xp.any(second_mask,1),best-second,0.),16.),
        rate(leaders&quiet),rate(leaders&(last>=5)),rate(known&close&(threat>1)),
        rate(ahead&quiet),rate(known&(up>1)&(down<=-1)),
    ))
    for group in (quiet,launch,steady,variable):
        measured=known&group
        results.extend((
            rate(group),rate(measured),rate(measured&ahead),rate(measured&close),
            sat(average(measured,gap)),sat(average(measured,sd),12.),
            sat(maximum(measured,threat)),sat(average(group,last)),
            sat(average(group,trailing)/12.),sat(maximum(group,peak)),
            average(group,changes)/91.,rate(group&(tail_peak>=80)),
        ))
    return xp.stack(tuple(cast(x) for x in results),1)
