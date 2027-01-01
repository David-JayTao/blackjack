"""Three estimates of the value of each public price, in rank units."""
import numpy as np

def infer(features,menu,weights,xp=np):
    x=features
    for j in range(3):
        x=(x@weights[f'w{j}'])+weights[f'b{j}'][:,None,:]
        if j!=2:
            x=xp.maximum(x,xp.zeros_like(x))
    # Anchor predictions to the actual no-change policy.
    x=x-x[:,:,:1]
    avg=x.mean(0)
    spread=xp.sqrt(((x-avg)**2).mean(0))
    return avg,spread

def index(menu,avg,spread,penalty,gate,xp=np):
    raw=avg-spread*penalty-gate
    score=xp.where(menu==menu[:,:1],xp.zeros_like(raw),raw)
    if xp is np:
        return np.argmax(score,axis=1)
    return score.argmax(1)

def select(features,menu,weights):
    if not np.isfinite(features).all() or menu.shape!=(len(features),16):
        raise ValueError('Invalid public features or candidate count')
    avg,spread=infer(np.asarray(features,'f'),menu,weights)
    i=index(menu,avg,spread,float(weights['penalty']),float(weights['gate']))
    return np.asarray(menu[np.arange(len(i)),i],np.int32)
