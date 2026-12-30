"""Separate add-on. Generate the challenger and two new tests without changing the locked models."""
from pathlib import Path
import subprocess,sys
from .stress import src as league
root=Path('round3')
def patch(src,a,b):
    assert src.count(a)==1
    return src.replace(a,b)
def emit():
    src=(root/'agents/lite/player.py').read_text()
    src=patch(src,'            self.t = self.action = 0','            self.t = self.action = 0\n            self.jumps = set()')
    src=patch(src,'    def bet(self):','''    def settle(self, history):
        super().settle(history)
        if 92 <= self.t < 99:
            for i in self.prev:
                e = self.est[i]
                # Previous betting power <= 4, then a large opening bid.
                if e.last >= 80 and e.power <= .2*e.last*e.last+3.2000001:
                    self.jumps.add(i)

    def bet(self):''')
    src=patch(src,"            tree=self.rank_rules['opening']",'''            fixed=sum(e.last>=5 and abs(e.last-sqrt(e.power))<.02 for e in peers)
            if len(self.jumps.intersection(self.prev))>=3 or fixed>=2:
                return bids[self.action]
            tree=self.rank_rules['opening']''')
    folder=root/'agents/flex'
    folder.mkdir(exist_ok=True)
    (folder/'player.py').write_text(src)
    for n in ['rank.json','requirements.txt']:(folder/n).write_bytes((root/'agents/lite'/n).read_bytes())
def compile_cpp():
    code=patch(league,'}else if(k==4){','''}else if(k==6){
      if(i<=10)z.s={3,76+rnd(24),1050+rnd(540),35+rnd(64)};
      else if(i<=17)z.s={1,1,4+rnd(45)};
      else if(i<=20)z.learner=7;
      else if(i<=23)z.learner=1;
      else if(i<=27)z.s={4+rnd(2),80+rnd(19)};
      else z.s={2};
    }else if(k==4){''')
    code=patch(code,'k<6&&first+n','k<7&&first+n')
    code=patch(code,'w.prefix();','w.prefix(); FlexGuard detector;')
    code=patch(code,'if(p.name=="Pause"||','if(p.name=="Flex")g.forced[i]=detector.choose(o,agents[6]);\n             else if(p.name=="Pause"||')
    single=(root/'evaluate.cpp').read_text()
    single=patch(single,'World w=base;finish(w,p);','''World w=base;
      if(p.name=="Flex"){
        static PlayerSpec lite("lite");FlexGuard guard;
        while(w.g.t<=100){w.gateset();w.playbet(guard.choose(w.obs(),lite));}
      }else finish(w,p);''')
    for name,src in [('flex',code),('ftable',single)]:
        src=patch(src,'#include "policies.hpp"','#include "policies.hpp"\n#include "flex_guard.hpp"')
        dest=root/f'build/{name}.cpp'
        dest.write_text(src)
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-Iround3',
                        str(dest),'-o','round3/build/'+name],check=True)
def evaluate():
    for module,old,new,args in [('tour','league','flex','flexleague 640000000 7 120'),
                                ('evaluate','evaluate','ftable','flextables 650000000 22 1500')]:
        driver=(root/(module+'.py')).read_text()
        path=root/f'build/run_{new}.py'
        path.write_text(patch(driver,'build/'+old,'build/'+new))
        subprocess.run([sys.executable,str(path),*args.split(),'U','lite','Flex'],check=True)
if __name__=='__main__':
    emit();compile_cpp();evaluate()
