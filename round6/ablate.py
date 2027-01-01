"""Independent analysis wrappers. The supplied functions and files stay unchanged."""
from functools import lru_cache
import inspect
import types
from .adapters import modules

VARIANTS=("Flex","Flex5","Cloud","Accord","Forecast","Horizon","Quint-HR",
          "no_Mirror","no_Reach","no_Pursuit","no_Protect","no_CloseRank",
          "no_Hand","no_Budget","no_Final","cloud_only","quint_upper","flex_upper",
          "no_Count","no_Balance","no_Swerve","no_Shock")


def amended(fn, globals_=None, pair=None, *, replacements=()):
    ns=dict(fn.__globals__)
    ns.update(globals_ or {})
    if pair is None and not replacements:
        return types.FunctionType(fn.__code__,ns,fn.__name__,fn.__defaults__,fn.__closure__)
    text=inspect.getsource(fn)
    for old,new in ((pair,) if pair is not None else replacements):
        assert text.count(old)==1,old
        text=text.replace(old,new)
    exec(compile(text,f"<offline {fn.__module__}>","exec"),ns)
    return ns[fn.__name__]


def clone_module(mod, **overrides):
    return types.SimpleNamespace(**{**vars(mod),**overrides})


@lru_cache
def construction(name):
    original=modules("quint.player").Agent
    budget=modules("quint.qh_budget")
    outer=modules("quint.qhr_budget")
    adapt=modules("quint.qh_adapt")
    qhplay=modules("quint.qh_play")
    qhrplay=modules("quint.qhr_play")
    interventions={
        "no_Budget_Final":{"no_Budget","no_Final"},
        "no_Reach_Pursuit":{"no_Reach","no_Pursuit"},
        "no_Protect_CloseRank":{"no_Protect","no_CloseRank"},
        "no_Mirror_Shock":{"no_Mirror","no_Shock"},
    }.get(name,{name})

    def ablate_adapt(a,q):
        s,m,b=adapt.analyze(a,q)
        return (False if "no_Shock" in interventions else s,m,0 if "no_Mirror" in interventions else b)

    ad=clone_module(adapt,analyze=ablate_adapt) if interventions & {"no_Mirror","no_Shock"} else adapt
    ceiling=(lambda a,peers,shock,drawdown:max(1,int(a.cash))) if "no_Budget" in interventions else budget._loss_budget
    inner=amended(budget.choose,{"qh_adapt":ad,"_loss_budget":ceiling})
    bud=clone_module(budget,choose=inner,_loss_budget=ceiling)
    conditions={"no_Reach":("if label in", "if False and label in"),
                "no_Pursuit":("if len(close)>=2", "if False and len(close)>=2"),
                "no_Protect":("if len(above)<=2", "if False and len(above)<=2")}
    choose=amended(outer.choose,{"qh_budget":bud,"qh_adapt":ad},
                   replacements=tuple(v for k,v in conditions.items() if k in interventions))
    replacement={
        "no_Count":("estimate = _count(a, history)","estimate = None"),
        "no_Balance":("if informative or tight:","if False and (informative or tight):"),
        "no_Swerve":("if (t in (98, 99) and b >= max(150, .18*c)) or (t == 100 and blocked):",
                      "if False:"),
    }.get(name)
    p=qhplay
    if replacement is not None:
        p=clone_module(qhplay,first=amended(qhplay.first,pair=replacement))
    play=amended(qhrplay.first,{"qh_play":p})
    if "no_CloseRank" in interventions:
        play=p.first
    if name=="no_Hand":
        play=lambda a,o,n,l,s:(n,None,"Native")

    class Variant(original):
        def __init__(self, idx):
            super().__init__(idx)
            if name=="no_Weigh":
                horizon=modules("quint.horizon")
                self._construct=tuple((key,horizon.Agent if key=="Horizon" else factory)
                                      for key,factory in self._construct)
                self.reset()
            self._choose=self.modified
            self._first=play
            self.telemetry=[]

        def modified(self,a,quotes,drawdown):
            if a.t==1:
                self.telemetry=[]
            decision=choose(a,quotes,False if name=="no_Drawdown" else drawdown)
            b,owner,limit,label,shock=decision
            if "no_Final" in interventions and a.t==100:
                return quotes["Cloud"],"Cloud",a.cash,"Cloud",shock
            if name=="cloud_only":
                return min(limit,quotes["Cloud"]),"Cloud",limit,"Cloud",shock
            if name=="flex_upper":
                return quotes["Flex"],"Flex",a.cash,"Flex",shock
            if name=="observe":
                # Only reads the returned decision and its input snapshot.
                wants_shock, matched, alternative=adapt.analyze(a,quotes) if a.t>=65 else (False,False,0)
                self.telemetry.append((a.t,tuple(quotes.values()),decision,
                    bool(drawdown),bool(wants_shock),bool(matched),int(alternative)))
            return decision

        def act(self,obs):
            if name=="quint_upper" and obs["stage"] in ("first_act","act"):
                if obs["stage"]=="first_act":
                    self.play_route[-1]="Flex"
                return self.experts["Flex"].act(obs)
            return super().act(obs)
    return Variant


def variant(name,idx):
    return construction(name)(idx)

