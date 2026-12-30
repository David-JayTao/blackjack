from net import *
import sys,time,copy

def val(net):
    z=net.forward(xx)
    dec=maskmax(z,mm)
    gains=rr[np.arange(len(xx)),base]-rr[np.arange(len(xx)),dec]
    print('val_1step',round(gains.mean(),6),'late',np.round(gains.reshape(-1,T).mean(0),4),
          'moves',np.bincount(dec,minlength=A),flush=True)
    return gains.mean()

def supervised():
    raw=r.reshape(-1,A)
    y=raw.mean(axis=1,keepdims=True)-raw
    net=Net(rng); best=-10
    for e in range(1,25):
        ix=rng.permutation(len(x))
        lr=.0014 if e<=12 else .00055 if e<=19 else .0002
        total=0
        for start in range(0,len(x),1024):
            sel=ix[start:start+1024]
            diff=net.forward(x[sel],True)-y[sel]
            net.update(diff/len(sel),lr)
            total+=(diff*diff).sum()
        print('MC',e,float(total/y.size))
        score=val(net)
        if score>best:best=score;net.save(tag)
        if e in (5,12,24):net.save(tag+'_'+str(e))
def dqn():
    # Uniform replay from mixed behavior. Data from other actions is not used for TD.
    net=Net(rng);target=copy.deepcopy(net)
    n=len(x);ar=np.arange(512);best=-10
    masks=canonical(price).reshape(-1,A)
    p=price.reshape(-1,A)
    action=(p==p[np.arange(n),a.ravel(),None]).argmax(1)
    rew=3.5-r.reshape(-1,A)[np.arange(n),action]
    for it in range(1,20001):
        i=rng.integers(0,n,len(ar));j=np.minimum(i+1,n-1)
        end=i%T==T-1
        arg=maskmax(net.forward(x[j]),masks[j])
        y=np.where(end,rew[i],target.forward(x[j])[ar,arg])
        z=net.forward(x[i],True)
        diff=z[ar,action[i]]-y
        dy=np.zeros_like(z)
        dy[ar,action[i]]=np.clip(diff,-4,4)/len(i)
        net.update(dy,.0008 if it<14000 else .0003)
        if it%160==0:target.p=[w.copy() for w in net.p]
        if it%2000==0:
            print('DDQN',it,round(float((diff**2).mean()),5),round(float(np.max(abs(z))),3))
            score=val(net)
            if score>best:best=score;net.save(tag)
            if it in [6000,14000,20000]:net.save(tag+'_'+str(it))
def tables():
    states,idx=np.unique(key.ravel(),return_inverse=True)
    idx=idx.reshape(-1,T); q=np.zeros((len(states),A));cnt=np.zeros_like(q)
    for epoch in range(4):
        for j in rng.permutation(len(a)):
            for t in range(T-1,-1,-1):
                k=idx[j,t];m=a[j,t]
                y=3.5-r[j,t,m] if t==T-1 else q[idx[j,t+1]].max()
                cnt[k,m]+=1
                q[k,m]+=(y-q[k,m])*(1+cnt[k,m]/20.)**(-.67)*.16
    qpick=np.where(cnt>=20,q,-1e5).argmax(1)
    np.savetxt(ROOT/'models/tabq.tab',np.c_[states,qpick],fmt='%d')
    d=r[:,:,0,None]-r
    means=np.zeros_like(q);ss=np.zeros_like(q);count=np.bincount(idx.ravel())
    for k in range(A):
        u=d[:,:,k].ravel()
        means[:,k]=np.bincount(idx.ravel(),weights=u)/count
        ss[:,k]=np.bincount(idx.ravel(),weights=u**2)/count
    bonus=means-1.25*np.sqrt(np.maximum(0,ss-means**2)/np.maximum(1,count[:,None]-1))
    pick=np.where(count>=50,bonus.argmax(1),0)
    np.savetxt(ROOT/'models/tabmc.tab',np.c_[states,pick],fmt='%d')
    print('states',len(states),'changes Q',np.bincount(qpick),'MC',np.bincount(pick))
if __name__=='__main__':
    method=sys.argv[1];seed=int(sys.argv[2]);tag=method+str(seed)
    rng=np.random.default_rng(seed)
    train,hold=datasets()
    vx,va,vr,vp,vk=arrays(hold)
    xx=vx.reshape(-1,D);mm=canonical(vp).reshape(-1,A)
    rr=vr.reshape(-1,A);base=xx[:,20:24].argmax(1)
    x,a,r,price,key=arrays(train);x=x.reshape(-1,D)
    del train,hold
    {'mc':supervised,'dd':dqn,'tab':tables}[method]()
