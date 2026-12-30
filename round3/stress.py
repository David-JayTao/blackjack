"""Post-lock stress tests. Fresh populations, no parameter updates."""
from pathlib import Path
import subprocess,sys
root=Path('round3')
src=(root/'league.cpp').read_text()
def change(a,b):
    global src
    assert src.count(a)==1
    src=src.replace(a,b)
change('}else if(k==3){','''}else if(k==4){
      if(i<=6)z.learner=7;            // more Lite
      else if(i<=12)z.learner=8;      // big
      else if(i<=18)z.learner=1;      // U
      else if(i<=22)z.learner=6;      // end
      else if(i<=26)z.learner=2;      // smc
      else z.s={0,start};
    }else if(k==5){
      if(i<=15)z.s={3,93,1150,100};
      else if(i<=22)z.s={3,84+rnd(15),1200+rnd(300),40+rnd(61)};
      else if(i<=27)z.s={1,1,2+rnd(40)};
      else z.s={2};
    }else if(k==3){''')
change('"Sym_100","end"','"Sym_100","end","lite","big"')
change('k<4&&first+n','k<6&&first+n')
change('w.prefix();','''w.prefix();
      bool quiet=g.view[g.hero].age>=12;
      bool pause=false;''')
change('g.forced[i]=p.choose(o);','''if(p.name=="Pause"||p.name=="Hybrid"){
               if(!quiet)g.forced[i]=o.b[p.name=="Pause"?0:o.inc];
               else {
                 if(g.t>93&&g.view[i].age==0)pause=true;
                 g.forced[i]=o.b[g.t==100?2:pause?1:0];
               }
             } else g.forced[i]=p.choose(o);''')
if __name__=='__main__':
    (root/'build/stress.cpp').write_text(src)
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-Iround3',
                    'round3/build/stress.cpp','-o','round3/build/stress'],check=True)
    driver=(root/'tour.py').read_text()
    assert driver.count('build/league')==1
    (root/'build/stress_run.py').write_text(driver.replace('build/league','build/stress'))
    subprocess.run([sys.executable,'round3/build/stress_run.py','stress','610000000','6','80','U','lite','Pause','Hybrid'],check=True)
    
