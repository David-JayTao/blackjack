"""A shared value function for last-hand offers.

Each member projects the 144 public context features once, then scores the
40 exposures of every offer with the same parameters. No offer index or
opponent identity enters the network. The primary channel estimates negative
dense rank. First and top-two indicators are weak auxiliary tasks at fit time.
"""
import numpy as np


MEMBERS=3
LAYERS=(('state',144,96),('condition',96,64),('offer',40,64),
        ('joint',64,32),('head',32,3))


def _check(context,exposure):
    n=len(context)
    if context.shape!=(n,144) or exposure.shape!=(n,32,40):
        raise ValueError('Expected [N,144] public contexts and [N,32,40] offers')
    return n


def _body(x,e,linear,relu):
    state=linear('condition',relu(linear('state',x)))
    per_offer=relu(linear('offer',e)+state[:,None,:])
    return linear('head',relu(linear('joint',per_offer)))


def infer(context,exposure,weights,xp=np):
    """Return mean and population std of rank gains relative to offer zero.

    Inputs and weights should use the same backend and device. Both outputs
    are float32[N,32]. Only NumPy is required by the submitted player.
    """
    n=_check(context,exposure)
    if xp is np:
        context=np.asarray(context,'f')
        exposure=np.asarray(exposure,'f')
        mean=np.empty((n,32),'f')
        relu=lambda x:np.maximum(x,0.)
    else:
        context=context.float()
        exposure=exposure.float()
        mean=xp.empty((n,32),dtype=xp.float32,device=context.device)
        relu=xp.relu
    spread=xp.empty_like(mean)
    # Bound intermediate memory even if callers pass an entire validation set.
    for start in range(0,n,2048):
        sl=slice(start,start+2048)
        gains=[]
        for member in range(MEMBERS):
            def linear(name,x):
                return x@weights[name+'_w'][member]+weights[name+'_b'][member]
            value=_body(context[sl],exposure[sl],linear,relu)[...,0]
            gains.append(value-value[:,:1])
        a=xp.stack(gains,0)
        center=a.mean(0)
        mean[sl]=center
        spread[sl]=xp.sqrt(((a-center)**2).mean(0))
    return mean,spread


