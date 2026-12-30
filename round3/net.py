"""Small CPU training backend. Offline only. No library besides NumPy."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from pathlib import Path
ROOT=Path('round3')
D,A,T=56,7,8
def datasets():
    parts=[]
    for i in range(16):
        f=ROOT/f'data/part_{i}.raw'
        x=np.fromfile(f,np.float32).reshape(-1,T,D+2+2*A)
        assert len(x)+len(f.with_suffix('.log').read_text().splitlines())==5000
        parts.append(x)
    return np.concatenate(parts[:-1]),parts[-1]
def arrays(data):
    obs=data[:,:,:D].copy()
    a=data[:,:,D].astype(int)
    r=data[:,:,D+1:D+1+A].copy()
    price=data[:,:,D+1+A:-1].copy()
    key=data[:,:,-1].astype(int)
    assert np.all((r>=1)&(r<=6)) and np.all(price>=1)
    return obs,a,r,price,key
def canonical(price):
    m=np.ones_like(price,dtype=bool)
    for i in range(1,A):
        m[...,i]=~(price[...,i:i+1]==price[...,:i]).any(axis=-1)
    return m
def maskmax(z,m):
    return np.where(m,z,-1e8).argmax(-1)
def probs(z,m):
    a=np.where(m,z,-1e8)
    p=np.exp(a-a.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)
class Net:
    def __init__(self,rng,out=7,hidden=(64,32)):
        self.p=[]
        prev=D
        for width in (*hidden,out):
            scale=(.05 if width==out else 2.)/prev
            self.p += [(rng.normal(size=(prev,width))*scale**.5).astype('f'),np.zeros(width,'f')]
            prev=width
        self.m=[np.zeros_like(x) for x in self.p]
        self.v=[np.zeros_like(x) for x in self.p];self.it=0
    def forward(self,x,cache=False):
        states=[x]
        for i in range(0,len(self.p),2):
            x=x@self.p[i]+self.p[i+1]
            if i+2<len(self.p): x=np.maximum(x,0)
            states.append(x)
        if cache:self.states=states
        return x
    def gradients(self,dy):
        gr=[None]*len(self.p)
        for i in range(len(self.p)-2,-1,-2):
            x=self.states[i//2]
            gr[i]=x.T@dy;gr[i+1]=dy.sum(0)
            if i>0:dy=(dy@self.p[i].T)*(x>0)
        return gr
    def update(self,dy,lr,clip=1.):
        grad=self.gradients(dy)
        self.it+=1
        norm=sum(float(np.sum(g*g)) for g in grad)**.5
        factor=min(1.,clip/(norm+1e-8))
        for w,m,v,g in zip(self.p,self.m,self.v,grad):
            g=g*factor
            m*=.9;m+=.1*g
            v*=.999;v+=.001*g*g
            w-=lr*(m/(1-.9**self.it))/(np.sqrt(v/(1-.999**self.it))+1e-8)
        return norm
    def save(self,tag):
        with (ROOT/f'models/{tag}.net').open('wb') as f:
            np.array([D,len(self.p)//2,*[len(x) for x in self.p[1::2]]],np.int32).tofile(f)
            for z in self.p:
                assert np.isfinite(z).all()
                z.astype('f').tofile(f)
    def read(self,tag):
        with (ROOT/f'models/{tag}.net').open('rb') as f:
            header=np.fromfile(f,np.int32,2+len(self.p)//2)
            assert header.tolist()==[D,len(self.p)//2,*[len(x) for x in self.p[1::2]]]
            for z in self.p:z[:]=np.fromfile(f,np.float32,z.size).reshape(z.shape)
            assert not f.read()
def gradcheck():
    rng=np.random.default_rng(0)
    net=Net(rng)
    net.p=[w.astype('d') for w in net.p]
    x=rng.normal(size=(16,D))
    y=rng.normal(size=(16,A))
    net.forward(x,True)
    gr=net.gradients(y)
    for w,g in zip(net.p,gr):
        idx=np.unravel_index(abs(g).argmax(),g.shape)
        w[idx]+=1e-6;a=(net.forward(x)*y).sum()
        w[idx]-=2e-6;b=(net.forward(x)*y).sum()
        w[idx]+=1e-6
        assert abs((a-b)/2e-6-g[idx])<1e-5
if __name__=='__main__':gradcheck();print("finite differences OK")
