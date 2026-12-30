"""Verify the actual archive with the competition engine and clean sys.path."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from .package import build

CODE = """
import contextlib, importlib, inspect, io, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
from blackjack import BlackJack, Player
Agent=importlib.import_module(sys.argv[2]+".player").Agent
assert issubclass(Agent,Player)
assert list(inspect.signature(Agent.__init__).parameters)==["self","id"]
class Check(Agent):
    def act(self, obs):
        a=super().act(obs)
        stage=obs["stage"]
        if stage=="meta":
            assert self.t==0 and self.cash==1000 and not self.prev and not self.jumps
        if stage=="bet":
            assert type(a)==int and 1<=a<=max(1,self.cash)
        if stage=="first_act":
            assert a in ("Continue","Double","Surrender")
            assert a!="Double" or 2*self.b<=self.cash
        if stage=="act":
            assert a in ("Hit","Stand")
        return a
log=io.StringIO()
with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
    agents=[Check(i) for i in range(6)]
    g=BlackJack(agents,6,60,100,1000)
    positions=[set() for a in agents]
    np.random.seed(58171)
    for _ in range(50):
        result=g.run()
        assert all(1<=r<=6 for r in result)
        for a, slots in zip(agents,positions):
            slots.add(a.pos)
            assert a.cash==g.position_chips[a.pos]
    assert all(len(s)==6 for s in positions)
assert not log.getvalue()
print("50 games passed, legal actions, clean output, all six seats, no balance drift.")
"""


def clean(variant, archive=None):
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        if archive is None:
            archive=build("YanZheng","验证","000123",temp,variant)
        dest=temp/"entry"
        with ZipFile(archive) as z:
            prefix=archive.stem+"/"
            expected={"player.py","rank.json","requirements.txt","info.txt"}
            files={s.removeprefix(prefix) for s in z.namelist() if s.startswith(prefix)}
            assert files in (expected,expected|{"model.pt"}) and len(files)==len(z.namelist())
            assert z.testzip() is None
            z.extractall(dest)
        shutil.copyfile(Path(__file__).resolve().parents[1]/"blackjack.py",dest/"blackjack.py")
        subprocess.run([sys.executable,"-I","-c",CODE,str(dest),archive.stem],cwd=temp,check=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--variant",default="champion")
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    clean(a.variant,a.archive)

