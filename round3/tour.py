import sys, os, subprocess, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
root=Path("round3")
def summarize(out,arms,K):
    rng=np.random.default_rng(30651)
    data=[[] for k in range(K)]
    with (out.parent/(out.name+'_paired.csv')).open('w') as f:
        f.write('family,trial,arm,points,place,sole,round1,round2,round3,round4,round5\n')
        for p in sorted(out.glob('part_*.csv')):
            for row in csv.reader(p.open()):
                f.write(','.join(row)+'\n')
                k,j,name=row[:3]
                data[int(k)].append((int(j),arms.index(name),*map(int,row[3:])))
    data=[np.array(sorted(a)).reshape(-1,len(arms),10) for a in data]
    for d in data:
        assert np.all(d[:,:,0]==d[:,0:1,0]) and np.all(d[:,:,1]==np.arange(len(arms)))
        assert np.all(d[:,:,2]==d[:,:,5:].sum(axis=2))
    with (out.parent/(out.name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow("metric group arm N mean diff low95 high95".split())
        for y,name in enumerate(['meanrank','place','top3','first','sole','R1','R2','R3','R4','R5']):
            means=[];boots=[]
            for k,d in enumerate(data):
                x=[d[:,:,2]/100,d[:,:,3],d[:,:,3]<=3,d[:,:,3]==1,d[:,:,4],*[d[:,:,j]/20 for j in range(5,10)]][y].astype(float)
                diff=x-x[:,:1]
                means.append(x.mean(axis=0))
                hist=rng.multinomial(len(d),np.ones(len(d))/len(d),size=5000)
                boots.append(hist@diff/len(d))
            for k,mu,boot,n in [(k,m,b,len(d)) for k,(m,b,d) in enumerate(zip(means,boots,data))]+[('macro',np.mean(means,0),np.mean(boots,0),sum(map(len,data)))]:
                for j,a in enumerate(arms):
                    val=[name,k,a,n,*np.round([mu[j],mu[j]-mu[0],*np.quantile(boot[:,j],[.025,.975])],7)]
                    if name=='meanrank' or k=='macro' and name in ['place','first']:print(*val)
                    w.writerow(val)
if __name__=='__main__':
    tag,offset,K,N,*arms=sys.argv[1:];K=int(K);N=int(N)
    out=root/'results'/tag
    out.mkdir(exist_ok=True)
    def worker(args):
        j,k=args
        with (out/f'part_{k}_{j}.csv').open('w') as f,(out/f'part_{k}_{j}.log').open('w') as log:
            subprocess.run([str(root/'build/league'),offset,str(k),str(j),str(min(8,N-j)),*arms],stdout=f,stderr=log,check=True)
    with ThreadPoolExecutor(int(os.getenv('JOBS',7))) as pool:list(pool.map(worker,[(j,k) for j in range(0,N,8) for k in range(K)]))
    summarize(out,arms,K)
