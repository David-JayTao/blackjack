"""On-policy PPO for per-hand decisions 93 to 100. Lambda=gamma=1."""
from net import *
import ctypes as ct
import sys

def pgrad(policy, z, mask, actions, old, adv, entropy=.015,clip=.2):
    p=probs(z,mask)
    n=len(z)
    ar=np.arange(n)
    ratio=p[ar,actions]/old
    keep=(np.where(adv>=0,ratio<1+clip,ratio>1-clip))
    g=p.copy()
    g[ar,actions]-=1
    g*=((adv*ratio*keep)/n)[:,None]
    logp=np.log(np.maximum(p,1e-12))
    h=-(logp*p).sum(1)
    g+=entropy/n*p*(logp+h[:,None])
    return g,(h.mean(),np.mean((ratio-1)-np.log(np.maximum(1e-12,ratio))),np.mean(abs(ratio-1)>.2))

def train(seed,loops=220,n=512):
    rng=np.random.default_rng(seed)
    actor,critic=Net(rng),Net(rng,1)
    env=ct.CDLL(str(ROOT/'build/online.so'))
    buf=np.empty((n,D+A),np.float32)
    env.setup.argtypes=[ct.c_int];env.setup.restype=None
    env.start_batch.argtypes=[ct.c_int,ct.c_void_p]
    env.play_batch.argtypes=[ct.c_void_p]*3
    env.start_batch.restype=env.play_batch.restype=None
    env.setup(n)
    ar=np.arange(n)
    scores=[];dropped=0
    offset={17:410000000,29:411000000,43:412000000}[seed]
    assert loops*n<=1000000
    for it in range(1,loops+1):
        ranks=np.zeros(n,'f')
        env.start_batch(offset+(it-1)*n,buf.ctypes.data)
        obs=[];valid=[];actions=[];old=[]
        for t in range(T):
            x=buf[:,:D].copy()
            m=canonical(buf[:,D:])
            p=probs(actor.forward(x),m)
            a=(p.cumsum(1)<rng.random((n,1))).sum(1).clip(max=A-1).astype('i')
            if not m[ar,a].all():a[~m[ar,a]]=0
            obs.append(x);valid.append(m);actions.append(a);old.append(p[ar,a])
            env.play_batch(a.ctypes.data,buf.ctypes.data,ranks.ctypes.data)
        ok=ranks>0;dropped+=int((~ok).sum())
        for j in np.where(~ok)[0]:print('drop',offset+(it-1)*n+j)
        x,m,a,p0=[np.stack(v)[:,ok].reshape((T*ok.sum(),)+v[0].shape[1:]) for v in (obs,valid,actions,old)]
        ret=np.tile(3.5-ranks[ok],T)
        adv=ret-critic.forward(x).ravel()
        adv=(adv-adv.mean())/(adv.std()+1e-6)
        lr=.0010*(1.-.75*it/loops)
        diagnostics=[]
        for epoch in range(4):
            perm=rng.permutation(len(a))
            for j in range(0,len(a),512):
                ii=perm[j:j+512]
                if len(ii)<32:continue
                grad,info=pgrad(actor,actor.forward(x[ii],True),m[ii],a[ii],p0[ii],adv[ii],entropy=.018*(1-it/loops)+.002)
                actor.update(grad,lr,.5);diagnostics.append(info)
                dy=critic.forward(x[ii],True).ravel()-ret[ii]
                critic.update(dy[:,None]/len(ii),.0014,.8)
        scores.extend(ranks[ok].tolist())
        if it%10==0:
            print(it,len(scores),'mean_last10',np.mean(scores[-10*n:]),'entropy,kl,clip',np.mean(diagnostics,0),'dropped',dropped,flush=True)
        if it in (60,140,loops): actor.save(f'pp{seed}'+('' if it==loops else '_'+str(it)))
if __name__=='__main__':train(int(sys.argv[1]))
