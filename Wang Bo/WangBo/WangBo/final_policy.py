"""Public final decision. Score gains measured from the exact parent continuation."""
import json
import numpy as np
from functools import lru_cache
from pathlib import Path

def choose(frame,value,sigma,cost,cut,xp):
    codes=xp.arange(8,13) if xp is np else xp.arange(8,13,device=frame.device)
    legal=(frame[:,:1]>0)&(codes[None,:]!=frame[:,1:2])&((codes[None,:]!=11)|(frame[:,5:6]>0))
    gain=value-sigma*cost-cut
    score=xp.where(legal&(codes[None,:]!=8)&(gain>0),gain,xp.zeros_like(gain))
    return np.argmax(score,1).astype('i')+8 if xp is np else score.argmax(1).int()+8

@lru_cache(maxsize=2)
def load(n):
    base=Path(__file__).parent
    if not json.loads((base/'action.json').read_text())[str(n)]:return None
    with np.load(base/f'a{n}.npz',allow_pickle=False)as f:return dict(f)

def decide(n,frame,ledger,tape,cash):
    weights=load(n)
    if weights is None:return 8
    from . import pivot,encode
    x=encode.encode(n,frame,ledger,tape,cash,np)
    mu,sd=pivot.infer(x,None,weights)
    return int(choose(frame,mu,sd,weights['penalty'],weights['gate'],np)[0])
