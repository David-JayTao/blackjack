"""逐手核验，运行于 regression 副本。"""
import os, subprocess, contextlib, sys
from pathlib import Path
os.chdir('regression')
sys.path.insert(0,os.getcwd())
from replay import *
src=Path('pilot.cpp').read_text().replace('bool tracing=false;', 'bool tracing=false; int actions[6];')
src=src.replace('int mybet=1;', 'fill(actions,actions+6,0);int mybet=1;').replace('if(a==SU){h.sur','actions[i]=10*actions[i]+a+1;if(a==SU){h.sur')
src=src.replace('if(t==92)', '''if(tracing){
for(int i=0;i<6;i++)fprintf(stderr,"%d %d %d %d ",hand[i].b,actions[i],bal[i],int(live[i]));
fprintf(stderr,"%d\\n",int(d!=6&&shoe.left<=60));}
if(t==92)''').replace('return {r,bal', '''if(tracing){for(int i=0;i<6;i++){
int rank=1;for(int j=0;j<6;j++)if(score[j]>score[i]&&find(score,score+j,score[j])==score+j)rank++;
fprintf(stderr,"%d ",rank);}fprintf(stderr,"\\n");}return {r,bal''')
src=src.replace('if(i!=hero)maxb','if(i!=hero && opp[i].base==-1 && bal[i]<=0)h.b=1;if(i!=hero)maxb')
subprocess.run(['g++','-O3','-std=c++17','-x','c++','-','-o','events'],input=src,text=True,check=True)
proc=subprocess.run(['./events','4','trace'],capture_output=True,text=True,check=True)
expected=iter(proc.stderr.splitlines())
class Audit(BlackJack):
    def verify(self):
        row=[]
        for i in range(6):
            acts=0
            for a,_ in self.history_info.get(i,[]):
                if a=='Burst': break
                acts=10*acts+['Stand','Hit','Double','Surrender'].index(a)+1
                if a=='Double':break
            row.extend([self.opening_state.get(f'bet_{i}',0),acts,self.position_chips[i],int(self.pos_alivestate[i])])
        row.append(int(self.deck.remains==312))
        want=list(map(int,next(expected).split()))
        assert row==want,(tab,j,m,row,want)
    def deal_opening(self):
        if hasattr(self,'opening_state'):self.verify()
        super().deal_opening()
for line in proc.stdout.splitlines():
    tab,j,m,order,cards,*_=line.split(',')
    hero=Agent(0)
    hero.mode=int(m)
    group=players(tab,hero)
    np.random.seed(109)
    pos=np.random.RandomState(109).permutation(6)
    game=Audit([group[int(order[i])] for i in pos],6,60,100,1000)
    game.deck=TraceDeck()
    game.deck.tape=iter(cards)
    with contextlib.redirect_stdout(None): ranks=game.run()
    game.verify()
    assert list(ranks[np.argsort(pos)])==list(map(int,next(expected).split()))
    assert next(game.deck.tape,None) is None
assert next(expected,None) is None
print('280 games, 28000 hands, six seats verified')

