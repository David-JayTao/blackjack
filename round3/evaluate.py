"""Usage: python round3/evaluate.py label offset num_tables seeds_per_table U M4 ..."""
import os, sys, subprocess, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
root=Path("round3")
def stats(tag):
    dst=root/'results'/tag
    with (dst/'0.csv').open() as f:header=next(csv.reader(f))
    arms=[s[:-2] for s in header[3::2]]
    assert arms[0]=='U'
    cnt=len(list(dst.glob('[0-9]*.csv')))
    data=[np.loadtxt(dst/f'{k}.csv',delimiter=',',skiprows=1) for k in range(cnt)]
    assert all(len(d)>1 and np.all(d[:,1]==k) for k,d in enumerate(data))
    groups={'macro':(list(range(10)),[.2/3]*3+[.25/2]*4+[.3/3]*3),'strong':([7,8,9],None),'all':(list(range(cnt)),None)}
    if cnt>10:groups['more']=(list(range(10,cnt)),None)
    if cnt>18:groups['new']=(list(range(18,cnt)),None)
    for k in range(cnt):groups[str(k)]=([k],None)
    with (root/f'results/{tag}.csv').open('w',newline='') as f:
      w=csv.writer(f)
      w.writerow('group policy N rank first zero diff low95 high95'.split())
      for label,(ii,wt) in groups.items():
        v=np.array(wt if wt is not None else [1]*len(ii),float)
        v/=v.sum()
        a=[data[i][:,3::2] for i in ii];b=[data[i][:,4::2] for i in ii]
        assert all(np.all((1<=u)&(u<=6)) for u in a)
        n=sum(map(len,a))
        def agg(values):return v@np.stack([j.mean(axis=0) for j in values])
        ranks,first,zero=agg(a),agg([j==1 for j in a]),agg([j<=0 for j in b])
        diffs=[j-j[:,:1] for j in a];mu=agg(diffs)
        hw=1.96*np.sqrt((v**2)@np.stack([j.var(axis=0,ddof=1)/len(j) for j in diffs]))
        for j in range(len(arms)):
            w.writerow([label,arms[j],n,*np.round([ranks[j],first[j],zero[j],mu[j],mu[j]-hw[j],mu[j]+hw[j]],7)])
        if label in ['macro','all','more','new','strong']:
            print(label,n, ' '.join(f'{arms[j]}:{mu[j]:+.3f}' for j in np.argsort(mu)[:12]),flush=True)
if __name__=='__main__':
    tag,offset,K,N,*arms=sys.argv[1:]
    out=root/'results'/tag;out.mkdir(exist_ok=True)
    def worker(k):
        with (out/f'{k}.csv').open('w') as f,(out/f'{k}.log').open('w') as log:
            subprocess.run([str(root/'build/evaluate'),offset,str(k),N,*arms],stdout=f,stderr=log,check=True)
    with ThreadPoolExecutor(int(os.getenv('JOBS',6))) as pool:list(pool.map(worker,range(int(K))))
    stats(tag)
