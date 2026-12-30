"""Test the user-facing packer in a detached folder and import like the grading harness."""
import tempfile, subprocess, shutil, sys, zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
for variant in ('flex','lite'):
 with tempfile.TemporaryDirectory() as d:
    tmp=Path(d)
    kit=tmp/'kit'
    shutil.copytree(root/'agents'/variant,kit/'agents'/variant,ignore=shutil.ignore_patterns('__pycache__'))
    for file in ['make_entry.py',variant+'.sha256']:shutil.copy(root/file,kit)
    cmd=[sys.executable,'-I',str(kit/'make_entry.py')]
    if variant=='lite':cmd+=['--variant','lite']
    print(variant,flush=True)
    run=subprocess.run(cmd,cwd=tmp,input='YanZheng\n验证\n000123\n',text=True,check=True,capture_output=True)
    archive=tmp/'YanZheng.zip'
    original=archive.read_bytes()
    again=subprocess.run(cmd+['--pinyin','YanZheng','--name','验证','--student','000456'],cwd=tmp,capture_output=True)
    assert again.returncode!=0 and archive.read_bytes()==original
    engine=tmp/'eval'
    players=engine/'players'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert set(z.namelist())=={'YanZheng/'+s for s in ['player.py','rank.json','info.txt','requirements.txt']}
        assert z.read('YanZheng/info.txt').decode('utf8')=='验证\n000123\n'
        z.extractall(players)
    shutil.copy(root.parent/'blackjack.py',engine)
    (players/'__init__.py').write_text('from .YanZheng.player import Agent as YanZhengAgent\n')
    code="""
from pathlib import Path
import sys, inspect
sys.path.insert(0,sys.argv[1])
import numpy as np
from blackjack import BlackJack,Player
from players import YanZhengAgent as Agent
assert issubclass(Agent,Player)
assert list(inspect.signature(Agent.__init__).parameters)==['self','id']
np.random.seed(26305)
p=[Agent(i) for i in range(6)]
g=BlackJack(p,6,60,100,1000)
pos=[set() for _ in p]
for k in range(50):
    r=g.run()
    assert np.all((r>=1)&(r<=6))
    for i,a in enumerate(p):
        assert a.cash==g.position_chips[a.pos] and a.t==100
        pos[i].add(a.pos)
assert all(len(x)==6 for x in pos)
print('PASS 50 complete games, 6 reused instances, 6/6 positions per instance, 0 ledger mismatches.')
"""
    subprocess.run([sys.executable,'-I','-c',code,str(engine)],cwd=tmp,check=True)
    print('PASS relative import, model loading from a foreign cwd, ZIP, leading zeroes, no overwrite.')

