"""Deep sets over opponent quotes and public, per-price rank boundaries."""
import numpy as np

LAYERS=(('peer',64,64),('peer2',64,48),('prior',48,8),
        ('state',240,96),('offer',40,64),('cond',96,64),
        ('responder',48,24),('margin',16,24),('quote',40,24),
        ('joint',112,64),('finish',64,32),('head',32,4))

def geometry(f,m,xp):
    # Hypothetical current quotes: last, unit, 1/2, 35%, 85%, full.
    # We have no knowledge of the real simultaneous opening amounts here.
    b=m.astype('f') if xp is np else m.float()
    b=b[:,:,None]*.001
    gap,last,stack=[f[:,None,:,q] for q in (0,1,2)]
    values=[]
    for bid in (last,.001,.5*stack,.35*stack,.85*stack,stack):
        values.extend((b-bid-gap,-b+bid-gap))
    values.extend((b+last-gap,-b-last-gap,2*b-last-gap,-.5*b+last-gap))
    diff=xp.stack(values,-1)
    return diff/(.016+xp.abs(diff))

def concat(arr,xp):
    return np.concatenate(arr,-1)if xp is np else xp.cat(arr,-1)

def relu(x,xp):
    return xp.relu(x) if xp is not np else np.maximum(x,0.)

def pooling(z,mask,xp):
    a=z*mask[...,None]
    return concat((a.sum(-2)/7.,xp.amax(a,-2)),xp)

def body(x,e,f,live,m,linear,xp):
    p=relu(linear('peer2',relu(linear('peer',f),xp)),xp)
    forecast=linear('prior',p)
    state=relu(linear('state',concat((x,pooling(p,live,xp)),xp)),xp)
    cond=relu(linear('cond',state)[:,None,:]+linear('offer',e),xp)
    # Keep a separate interaction for every price and every rival; forbid
    # the network from seeing any final hand result before pricing.
    pair=linear('margin',geometry(f,m,xp))+linear('responder',p)[:,None,:,:]
    pair=relu(pair+linear('quote',e)[:,:,None,:],xp)
    joint=concat((cond,pooling(pair,live[:,None,:],xp)),xp)
    z=relu(linear('joint',joint),xp)
    return linear('head',relu(linear('finish',z),xp)),forecast

def targets(r,n,xp):
    return xp.stack((-r,r==1,r<=2,r>=n-1),2)

def infer(x,e,f,live,m,w,xp):
    if x.shape!=(len(m),144) or e.shape!=(len(m),32,40) or f.shape!=(len(m),8,64) or live.shape!=(len(m),8):
        raise ValueError('Missing public context, prices or seat descriptions')
    preds=[]
    for j in range(w['peer_b'].shape[0]):
        def lin(name,a):return a@w[name+'_w'][j]+w[name+'_b'][j]
        batches=[]
        for i in range(0,len(m),1024):
            sl=slice(i,i+1024)
            pred,_=body(x[sl],e[sl],f[sl],live[sl],m[sl],lin,xp)
            batches.append(pred)
        preds.append(np.concatenate(batches) if xp is np else xp.cat(batches))
    return xp.stack(preds,0)

def spreads(scores,ix,xp):
    ids=np.arange(len(ix)) if xp is np else xp.arange(len(ix),device=ix.device)
    gain=scores-scores[:,ids,ix][:,:,None]
    avg=gain.mean(0)
    return avg,xp.sqrt(((gain-avg)**2).mean(0))

def decide(scores,m,ix,cost,gate,xp):
    avg,std=spreads(scores,ix,xp)
    return pick(avg,std,m,ix,cost,gate,xp)

def pick(avg,std,m,ix,cost,gate,xp):
    ids=np.arange(len(ix)) if xp is np else xp.arange(len(ix),device=ix.device)
    old=m[ids,ix]
    v=xp.where(m==old[:,None],xp.zeros_like(avg),avg-cost*std-gate)
    return m[ids,v.argmax(1)]

def choose(x,e,f,live,bids,ix,weights,xp):
    preds=infer(x,e,f,live,bids,weights,xp)
    gain=preds[...,0]-weights['aversion']*preds[...,3]+weights['podium']*preds[...,2]
    return decide(gain,bids,ix,weights['penalty'],weights['gate'],xp)

