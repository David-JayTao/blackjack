"""Generate an offline-only simulation extension from a verified upstream source."""
from pathlib import Path
import hashlib
base=Path('round3')
for d in ['build','results','models','data']: (base/d).mkdir(exist_ok=True)
s=Path('research.cpp').read_bytes()
assert hashlib.sha256(s).hexdigest()=='2d51bb2d5580c5198b54605d31c393fc71ab98d81aac30a516abc2cffb1bd3a7'
src=s.decode('utf-8-sig').split('struct Bucket {')[0]
def sub(old,new):
    global src
    assert src.count(old)==1
    src=src.replace(old,new)
sub('  Shoe shoe{};', '''  int forced[6]{}, watchAt[6]{5,5,5,5,5,5};
  int layer[6]{1,1,1,1,1,1};
  Shoe shoe{};''')
sub('seats[i].bet(i, cash[i],','forced[i] ? forced[i] : seats[i].bet(i, cash[i],')
sub('peak[i] >= 5','peak[i] >= watchAt[i]')
sub('int l = i == hero ? lower : 1','int l = i == hero ? lower : layer[i]')
src=src.replace('#include "pilot/pilot.cpp"','#include "../../pilot/pilot.cpp"').replace('#include "terminal.hpp"','#include "../../terminal.hpp"')
(base/'build/env.hpp').write_text(src)
# Optional offline parity trace. Absent from regular evaluations and competition Agent.
src=src.replace('    Hand h[6]{};', '''    Hand h[6]{};
#ifdef R3_TRACE
    long long codes[6]{};
#endif''').replace('            if (log && i == hero)', '''#ifdef R3_TRACE
            codes[i] = codes[i]*10 + a + 1;
#endif
            if (log && i == hero)''')
src=src.replace('    t++;','''#ifdef R3_TRACE
    for(int i=0;i<6;i++)fprintf(stderr,"%d %lld %d %d ",h[i].b,codes[i],cash[i],int(!out[i]));
    fprintf(stderr,"%d\\n",shoe.left);
#endif
    t++;''')
(base/'build/env.hpp').write_text(src)
