"""Generate portable decision-tree agents using already trained plain-data parameters."""
from pathlib import Path
import json, hashlib, ast
root=Path("round3")
def readtree(path,student=False):
    def one(n,f):
        out=[]
        for _ in range(n):
            fields=f.readline().split()
            ix,left,right=map(int,fields[:3])
            if ix<0:
                val=list(map(float,fields[4:]))
                out.append([-1,val if student else val[0]])
            else:out.append([ix,left,right,float(fields[3])])
        return out
    with path.open() as f:
        if student:return one(int(f.readline()),f)
        bias,n=f.readline().split()
        return [float(bias),[one(int(f.readline()),f) for i in range(int(n))]]
def build(tag):
    c=Path("candidate/player.py").read_bytes()
    assert hashlib.sha256(c).hexdigest()=="fc0add645343c3af3156c8d99bb152f151fac1b49ca3a0e8b07f35656258efef"
    pre=c.decode("utf8")
    # Reuse the original observable ledger, action lookup, in-hand DP and final-hand play.
    pre=pre.replace("class Agent(Player):","class _Base(Player):")
    pre=pre[:pre.index("    def bet(self):")]+pre[pre.index("    def act(self, obs):"):]
    head='"""六人课程赛。公开账本、手内 DP、蒸馏策略与末手候选金额打分。"""'
    pre=head+pre[pre.index('\n'):]
    # Keep the sum and product order of the simulation. Python 3.12's built-in
    # floating sum can move a predicted amount across an integer ceil boundary.
    pre=pre.replace('rec(*add(t, s, f), w * k / 13)','rec(*add(t, s, f), w * (k / 13))')
    pre=pre.replace('k / (9 if up == 1 else 12 if up == 10 else 13),',
                    '(k / 13) / (1 - (4 / 13 if up == 1 else 1 / 13 if up == 10 else 0)),')
    pre=pre.replace('''        a = sum(x * y for x, y in zip(p, delta))
        self.mu += a
        self.var += max(0.0, sum(x * y * y for x, y in zip(p, delta)) - a * a)''',
        '''        a, second = 0.0, 0.0
        for x, y in zip(p, delta):
            a += x * y
            second += x * y * y
        self.mu += a
        self.var += max(0.0, second - a * a)''')
    assert 'second += x * y * y' in pre
    body=(root/'deploy.py.inc').read_text()
    if tag in ('steady','calm'):
        guard='''            fixed = sum(e.last>=5 and abs(e.last-sqrt(e.power))<.15 for e in peers)
            stopped = sum(e.last==1 and e.mu>1090 for e in peers)
            if fixed>=2 or stopped>=2:
                return bids[self.action]
'''
        if tag=='steady':
            guard=guard.replace(' or stopped>=2','').replace('            stopped = sum(e.last==1 and e.mu>1090 for e in peers)\n','')
        body=body.replace("            x=_public",guard+"            x=_public")
    bundle=root/'agents'/tag
    bundle.mkdir(exist_ok=True,parents=True)
    doc=pre+'\n'+body
    ast.parse(doc)
    (bundle/'player.py').write_text(doc,encoding='utf-8')
    early=[] if tag=='shield' else readtree(root/'models/cl0.student',True)
    final=readtree(root/'models/endbet.tree')
    (bundle/'rank.json').write_text(json.dumps({'opening':early,'final':final},separators=(',',':')))
    (bundle/'requirements.txt').write_text("numpy\n")
    print(tag,len(doc),len(early),len(final[1]))
if __name__=="__main__":
    for tag in ['lite','steady','calm','shield']:build(tag)
