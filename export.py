"""从原版生成独立候选，去掉实验模式。"""

from pathlib import Path

p = Path("pilot/player.py").read_text(encoding="utf8")
table = dict(
    tuple(map(int, row.split()))
    for row in Path("train/policy.txt").read_text().splitlines()
)
p = p[: p.index("class Agent")] + "POLICY = " + repr(table) + """

class Agent(Player):
    def __init__(self, id):
        super().__init__(id)

    def settle(self, history):
        peak=0
        for i,(pair,b) in self.prev.items():
            if b:
                self.est[i].record(b, deltas(pair,b,history.get(i,())), self.dealer, self.up)
                peak=max(peak,b)
        if self.t:
            self.recent[self.t%5]=peak
            self.smooth=.95*self.smooth+.05*peak
            self.age=0 if peak>=5 else self.age+1

    def choose(self,forecasts):
        gaps=[self.est[i].mu-self.cash for i in self.prev]
        ahead=[v for v in gaps if v>0]
        distance=min(ahead) if ahead else -max(gaps,default=-1e12)
        scales=sorted(s for _,s in forecasts)
        distance/=max(10,scales[len(scales)//2] if scales else 0)
        rank=0 if not ahead else 1 if len(ahead)<=2 else 2
        band=0 if distance<=1 else 1 if distance<=3 else 2
        style=0 if self.age>=5 else 2 if sum(self.recent)/5>2*self.smooth else 1
        uncertain=any(self.est[i].var>=100 for i in self.prev)
        key=self.t*10000+rank*1000+band*100+style*10+uncertain
        for k in (key,key//100*100+99,key//1000*1000+999):
            if k in POLICY:
                return POLICY[k]
        return 0

    def bet(self):
        if self.t<93:
            return 1
        n=101-self.t
        f=[self.est[i].forecast(n) for i in self.prev]
        if self.t in (93,97,100):
            self.action=self.choose(f)
        if not f or self.action==1:
            return 1
        bid=chord(self.cash,n,f)
        if self.action==2:
            high=sorted(m+.75*s for m,s in f)
            bid=max(bid,ceil(high[(3*len(f)-1)//4])-self.cash)
        elif self.action==3:
            gaps=[ceil(m+.25*s)-self.cash for m,s in f]
            bid=min((self.cash+3)//4,min((x for x in gaps if x>0),default=1))
        return int(max(1,min(bid,self.cash-2*n)))

""" + p[p.index("    def act(self,obs)") :]
p = (
    p.replace(
        "self.t = 0",
        "self.t = self.action = 0\n            self.recent,self.age,self.smooth=[0]*5,100,1.",
    )
    .replace("self.mode>=2 and", "self.t<100 and")
    .replace(" and self.mode>=3", "")
    .replace(" if self.mode>=4 else 0", "")
)
assert "mode" not in p
Path("candidate").mkdir(exist_ok=True)
Path("candidate/player.py").write_text(p, encoding="utf8")
