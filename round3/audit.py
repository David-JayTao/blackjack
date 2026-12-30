"""Audit raw pairs independently. Run from the directory containing round3/."""
from pathlib import Path
import hashlib, csv, numpy as np
root=Path('round3')
out=root/'results'
def check(manifest,base):
    for line in manifest.read_text().splitlines():
        digest,fn=line.split()
        assert hashlib.sha256((base/fn).read_bytes()).hexdigest()==digest,fn
def load(tag,n,k,arms):
    data=[[{} for _ in arms] for _ in range(k)]
    with (out/f'{tag}_paired.csv').open() as f:
        for r in csv.DictReader(f):
            a,t=int(r['family']),int(r['trial'])
            item=data[a][arms.index(r['arm'])]
            assert 0<=t<n and t not in item
            score=int(r['points'])
            assert score==sum(int(r['round'+str(i)]) for i in range(1,6)) and 100<=score<=600
            item[t]=[score/100,int(r['place']),int(r['place'])==1,int(r['sole'])]
    drop=set()
    for p in (out/tag).glob('*.log'):
        for row in csv.reader(p.open()):
            if row:
                assert row[0]=='shoe_empty'
                drop.add(tuple(map(int,row[1:])))
    assert drop=={(a,t) for a,d in enumerate(data) for t in range(n) if t not in d[0]}
    for arm in data:
        assert all(set(x)==set(arm[0]) for x in arm)
    values=[np.asarray([[x[t] for x in d] for t in sorted(d[0])],dtype=float) for d in data]
    stats=np.mean([d.mean(0) for d in values],0)
    saved=list(csv.DictReader((out/f'{tag}.csv').open()))
    for i,name in enumerate(arms):
        for j,m in enumerate(('meanrank','place','first','sole')):
            row=next(r for r in saved if r['group']=='macro' and r['metric']==m and r['arm']==name)
            assert abs(float(row['mean'])-stats[i,j])<1e-6
    print(tag,sum(map(len,values)),'pairs,',len(drop),'paired exclusions, macro average rank',stats[:,0].round(5))
    return values

def contrast(values,dst):
    rng=np.random.default_rng(96001)
    stats=[]
    for v in values:
        d=v[:,2,0]-v[:,1,0]
        b=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(1)
        stats.append((len(d),v.mean(0),b))
    with (out/dst).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['family','N','U','lite','Flex','delta_vs_lite','lo95','hi95','U_first','lite_first','Flex_first'])
        for z in list(range(len(values)))+['primary4','all7']:
            subset=stats[:4] if z=='primary4' else stats if z=='all7' else [stats[z]]
            n,mats,boots=zip(*subset)
            m=np.mean(mats,0)
            ci=np.quantile(np.mean(boots,0),[.025,.975])
            y=[z,sum(n),*np.round([*m[:,0],m[2,0]-m[1,0],*ci,*m[:,2]],7)]
            w.writerow(y);print(*y)
def single(tag,n):
    rows=list(csv.DictReader((out/f'{tag}.csv').open()))
    obs=[np.loadtxt(out/tag/f'{i}.csv',delimiter=',',skiprows=1) for i in range(22)]
    assert len(np.unique(np.concatenate([v[:,0] for v in obs])))==sum(map(len,obs))
    assert all(np.all(v[:,1]==i) and len(v)<=n for i,v in enumerate(obs))
    a=np.mean([v[:,3::2].mean(0) for v in obs],0)
    assert np.max(abs(a-[float(x['rank']) for x in rows if x['group']=='all']))<1e-6
    print(tag,sum(map(len,obs)),'equal-weight average',a.round(5))
    if len(a)>2:
        d=[v[:,7]-v[:,5] for v in obs]
        h=1.96*np.sqrt(sum(u.var(ddof=1)/len(u) for u in d))/len(d)
        m=a[2]-a[1];print('Flex vs Lite',np.round([m,m-h,m+h],5))
if __name__=='__main__':
    check(root/'pinned.sha256',Path('.'))
    check(root/'lite.sha256',root/'agents'/'lite')
    check(root/'flex.sha256',root/'agents'/'flex')
    load('league_test',180,4,['U','lite'])
    load('stress',80,6,['U','lite','Pause','Hybrid'])
    d=load('flexleague',120,7,['U','lite','Flex'])
    contrast(d,'flex_vs_lite.csv')
    for tag,n in [('tables_test',3000),('native22',220),('flextables',1500),('flexnative',160)]:
        single(tag,n)
    print('PASS')

