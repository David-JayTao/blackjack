"""Copy the supplied agents into a private runtime directory and load by namespace."""
from functools import lru_cache
import ast
import hashlib
import importlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import types

import numpy as np
from blackjack import Player
from .design import Spec

ROOT=Path(__file__).resolve().parent.parent
ORIGINAL={"flex":ROOT/"LiuYunxiao/Flex","quint":ROOT/"Wang Bo/WangBo/WangBo"}
ASSETS={".py",".json",".pt",".npz"}
SANDBOX=None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(folder):
    global SANDBOX
    SANDBOX=folder.resolve()
    SANDBOX.mkdir(exist_ok=True,parents=True)
    hashes={}
    for key,source in ORIGINAL.items():
        dest=SANDBOX/key
        dest.mkdir(exist_ok=True)
        hashes[key]={p.name:sha(p) for p in sorted(source.iterdir()) if p.suffix in ASSETS or p.name=="requirements.txt"}
        for name in hashes[key]:
            path=dest/name
            if not path.exists():
                shutil.copy2(source/name,path)
            if sha(path)!=hashes[key][name]:
                raise RuntimeError(f"isolated copy mismatch {key}/{name}")
    sys.path.insert(0,str(SANDBOX))
    return hashes


@lru_cache
def modules(name):
    return importlib.import_module(name)


def review():
    result={}
    for key,src in ORIGINAL.items():
        files=[p for p in src.iterdir() if p.is_file()]
        imports=set(); lines=0
        for p in src.glob("*.py"):
            parsed=ast.parse(p.read_text(encoding="utf-8"))
            for node in ast.walk(parsed):
                if isinstance(node,ast.Import):
                    imports.update(n.name.split(".")[0] for n in node.names)
                elif isinstance(node,ast.ImportFrom) and node.level==0:
                    imports.add(node.module.split(".")[0])
            statements={n.lineno for n in ast.walk(parsed) if isinstance(n,(ast.stmt,ast.comprehension)) and hasattr(n,"lineno")}
            lines+=sum(1 for s in p.read_text(encoding="utf-8").splitlines() if s.strip() and not s.lstrip().startswith("#"))
        resources=[p for p in files if p.suffix in (".pt",".npz") or p.name=="rank.json"]
        rules=json.loads((src/"rank.json").read_text(encoding="utf-8"))
        tree_count=(bool(rules["opening"])+len(rules["final"][1]))
        result[key]=dict(py_files=len(list(src.glob("*.py"))),code_lines=lines,files=len(files),
            bytes=sum(p.stat().st_size for p in files), model_files=len(resources),
            model_bytes=sum(p.stat().st_size for p in resources),trees=tree_count,
            tree_nodes=len(rules["opening"])+sum(map(len,rules["final"][1])),
            imports=sorted(imports),assets=sorted(p.name for p in resources))
    result["identity"]={
      "flex_source":sha(ORIGINAL["flex"]/"player.py"), "base_source":sha(ORIGINAL["quint"]/"base.py"),
      "submission_source":sha(ROOT/"submission/player.py"), "flex_tree":sha(ORIGINAL["flex"]/"rank.json"),
      "base_tree":sha(ORIGINAL["quint"]/"rank.json"),"submission_tree":sha(ROOT/"submission/rank.json"),
      "quint_flex5":sha(ORIGINAL["quint"]/"neural.py"),"blend":sha(ROOT/"round5/agents/Blend/player.py"),
      "quint_pt":sha(ORIGINAL["quint"]/"model.pt"),"blend_pt":sha(ROOT/"round5/agents/Blend/model.pt"),
      "engine":sha(ROOT/"blackjack.py")}
    return result


def proposal_key(a, f):
    gaps=[a.est[i].mu-a.cash for i in a.prev]
    ahead=[g for g in gaps if g>0]
    dist=min(ahead) if ahead else -max(gaps,default=-1e12)
    scales=sorted(s for _,s in f)
    dist/=max(10,scales[len(scales)//2] if scales else 0)
    rank=0 if not ahead else (1 if len(ahead)<=2 else 2)
    band=0 if dist<=1 else (1 if dist<=3 else 2)
    style=0 if a.age>=5 else (2 if sum(a.recent)/5>2*a.smooth else 1)
    return a.t*10000+rank*1000+band*100+style*10+any(a.est[i].var>=100 for i in a.prev)


@lru_cache
def learned(name):
    from round3 import net as backend
    if name=="tabq":
        return dict(np.loadtxt(ROOT/"round3/models/tabq.tab",dtype=int))
    backend.ROOT=ROOT/"round3"
    nets=[]
    for s in (17,29,43):
        net=backend.Net(np.random.default_rng(0))
        net.read(f"{name}{s}")
        nets.append(net)
    return nets


def learned_agent(name, idx):
    p=modules("flex.player")
    class Learner(p.Agent):
        def bet(self):
            if self.t<93:
                return 1
            n=101-self.t
            peers=[self.est[i] for i in self.prev]
            f=[p.forecast(n) for p in peers]
            if self.t in (93,97,100):
                self.action=self.choose(f)
            if not peers or self.cash<=2*n:
                return 1
            b=p._offers(self.cash,n,f)
            weights=learned(name)
            if name=="tabq":
                return b[weights.get(proposal_key(self,f),self.action)]
            x=np.asarray(p._public(self,peers,f,b),dtype=np.float32)[None,:]
            z=sum(m.forward(x)[0] for m in weights)
            return b[max((i for i,n in enumerate(b) if b.index(n)==i),key=z.__getitem__)]
    return Learner(idx)


def rule_agent(spec, idx):
    from demo import ClassicalStradegy
    fp=modules("flex.player")
    base=ClassicalStradegy if spec.name=="ta_fixed" else fp.Agent
    class Rule(base):
        def __init__(self,id):
            super().__init__(id)
            self.rng=random.Random(spec.seed)
            self._seed=spec.seed

        def _stake(self,c):
            n=spec.name;t=self._hand
            if n=="one":return 1
            if n=="small":return 2
            if n in ("ta_fixed","dp_fixed","fixed"):return spec.fixed
            if n=="proportion":return max(1,c//max(6,spec.fixed//2))
            if n=="risk":return max(1,c//(3 if t>=spec.start else 10))
            if n=="allin":return c if t>=85 else 1
            if n=="random":return self.rng.randrange(1,max(2,c//5))
            if n=="target":return max(1,min(c//2,spec.target-c)) if t>=spec.start else 1
            if n=="switch":
                return (1 if (t//8+spec.seed)%3 else min(c//3,spec.fixed*3)) if t>=spec.start else 1
            if n=="loss_limit":
                return 1 if c<.7*self._high else max(1,c//13) if t>=spec.start else 1
            raise RuntimeError(n)

        def act(self,obs):
            stage=obs["stage"]
            if stage=="meta":
                self._hand=0
                self._high=int(obs["chips"])
                # Private PRNG reinitialized from the match's declared policy seed.
                self.rng.seed(self._seed)
            if stage=="bet":
                self._hand+=1
                if spec.name=="ta_fixed":
                    return min(int(self.chips),spec.fixed)
            if stage=="finish" and spec.name!="ta_fixed":
                self._high=max(self._high,self.cash+int(obs["chips"]))
            return super().act(obs)

        def bet(self):
            return max(1,int(self._stake(self.cash)))
    return Rule(idx)


def make(spec: Spec, idx):
    n=spec.name
    if n=="Flex":
        return modules("flex.player").Agent(idx)
    if n=="Quint-HR":
        return modules("quint.player").Agent(idx)
    if n in ("Cloud","Accord","Forecast","Horizon","Flex5"):
        mapping={"Cloud":"cloud","Accord":"accord","Forecast":"continuation","Horizon":"horizon","Flex5":"neural"}
        mod=modules("quint."+mapping[n])
        if n=="Horizon":
            class Weigh(mod.Agent):
                def bet(self):
                    if self.t==100 and self.cash>0:
                        return modules("quint.frontier").final_price(self,"Weigh")
                    return super().bet()
            return Weigh(idx)
        return mod.Agent(idx)
    if n in ("M4","111","Lite","Blend","FlexMLP","Ensemble"):
        paths={"M4":"pilot.player","111":"candidate.player","Lite":"round3.agents.lite.player"}
        return modules(paths.get(n,"round5.agents."+n+".player")).Agent(idx)
    if n in ("tabq","dd","pp"):
        return learned_agent(n,idx)
    if n=="ta":
        return modules("demo").ClassicalStradegy(idx)
    if n.startswith("no_") or n in ("cloud_only","quint_upper","flex_upper","observe"):
        from .ablate import variant
        return variant(n,idx)
    return rule_agent(spec,idx)

