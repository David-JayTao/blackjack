"""Paired confidence intervals, stratified uniformly by table."""
import csv
from collections import defaultdict
from statistics import mean,variance
from math import sqrt
for file in ('screen','official'):
 g=defaultdict(lambda:defaultdict(dict))
 with open(file+'.csv') as f:
  for r in csv.DictReader(f):
   g[r['table']][r['seed']][int(r['mode'])]=(int(r['rank']),int(r['chips']))
 arms=sorted(next(iter(next(iter(g.values())).values())))
 assert all(sorted(t)==arms for v in g.values() for t in v.values())
 with open(file+'_metrics.csv','w',newline='') as f:
  w=csv.writer(f)
  w.writerow(['table','arm','pairs','rank','chips','first','empty','change_vs_0','CI95lo','CI95hi'])
  for table,cases in g.items():
   print(file,table,len(cases),end=' ')
   for a in arms:
    rows=list(cases.values())
    dif=[t[a][0]-t[0][0] for t in rows]
    mu=mean(dif)
    h=1.96*sqrt(variance(dif)/len(rows))
    r=mean(t[a][0] for t in rows)
    print('%.4f'%r,end=' ')
    w.writerow([table,a,len(rows),r,mean(t[a][1] for t in rows),mean(t[a][0]==1 for t in rows),mean(t[a][1]<=0 for t in rows),mu,mu-h,mu+h])
   print()
  for a in arms:
   for b in sorted(set((0,a-1))&set(arms)):
    if a==b:continue
    data=[[t[a][0]-t[b][0] for t in v.values()] for v in g.values()]
    mu=mean(mean(v) for v in data)
    h=1.96*sqrt(sum(variance(v)/len(v) for v in data))/len(g)
    print(a,'vs',b,'%.4f [%.4f,%.4f]'%(mu,mu-h,mu+h))
   m=[mean(mean(fn(t[a]) for t in v.values()) for v in g.values()) for fn in (lambda t:t[0],lambda t:t[1],lambda t:t[0]==1,lambda t:t[1]<=0)]
   print('mean',a,m)
   if not a:mu,h=0,0
   if a:
    data=[[t[a][0]-t[0][0] for t in v.values()] for v in g.values()]
    mu=mean(mean(v) for v in data)
    h=1.96*sqrt(sum(variance(v)/len(v) for v in data))/len(g)
   w.writerow(['equal_weight',a,sum(map(len,g.values())),*m,mu,mu-h,mu+h])
