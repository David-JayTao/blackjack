"""Use the same harness with independently seeded cards and the new guarded export."""
import subprocess,sys
from pathlib import Path
def change(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
r=Path('round3')
def put(name,src):
    p=r/'build'/(name+'.py')
    p.write_text(src)
    return 'round3.build.'+name
def native():
    s=(r/'native22.py').read_text()
    s=change(s,'from .official_test import Checked','from ..agents.flex.player import Agent as Flex\nfrom ..official_test import Checked')
    s=change(s,'from .rivals','from ..rivals').replace('from .evaluate import','from ..evaluate import')
    s=change(s,'N=220','N=160').replace('native22','flexnative').replace('590000000','680000000')
    s=change(s,'U_r U_c lite_r lite_c','U_r U_c lite_r lite_c Flex_r Flex_c')
    s=change(s,'(U,Checked)','(U,Checked,Flex)').replace('pos[0]==pos[1]','pos[0]==pos[1]==pos[2]')
    s=change(s,'round3/rosters.cpp','round3/build/flexrosters.cpp').replace('round3/build/rosters','round3/build/flexrosters')
    (r/'build/flexrosters.cpp').write_text((r/'rosters.cpp').read_text().replace('580000000','670000000').replace('"engine.hpp"','"../engine.hpp"'))
    name=put('flex_native',s)
    subprocess.run([sys.executable,'-m',name],check=True)
def trace():
    s=(r/'trace.cpp').read_text().replace('#include "policies.hpp"','#include "../policies.hpp"\n#include "../flex_guard.hpp"')
    s=change(s,'570000000','690000000')
    s=change(s,'w.prefix();finish(w,policy);','w.prefix();FlexGuard guard;while(w.g.t<=100){w.gateset();w.playbet(guard.choose(w.obs(),policy));}')
    (r/'build/trace_f.cpp').write_text(s)
    s=(r/'parity.py').read_text().replace('from .agents.lite','from ..agents.flex').replace('from .rivals','from ..rivals')
    s=s.replace('round3/build/trace','round3/build/trace_f').replace('round3/trace.cpp','round3/build/trace_f.cpp')
    name=put('parity_f',s)
    with (r/'results/parity_flex.log').open('w') as f:
        subprocess.run([sys.executable,'-m',name],check=True,stdout=f)
if __name__=='__main__':
    if 'native' in sys.argv or len(sys.argv)==1:native()
    if 'trace' in sys.argv or len(sys.argv)==1:trace()
