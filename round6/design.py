"""Frozen public opponent definitions and seed namespaces."""
from dataclasses import dataclass
from zlib import crc32
import numpy as np

FLEX, QUINT = "Flex", "Quint-HR"
RULES = (6, 60, 100, 1000)
FAMILIES = (
 "official", "conservative", "fixed", "random", "aggressive", "all_in",
 "late", "ta_fixed", "dp_fixed", "Q-learning", "DDQN", "PPO",
 "M4", "111", "Lite", "FlexMLP", "Blend", "Ensemble",
 "Cloud", "Flex_dense", "risk_mix", "learning_mix", "course_mix", "held_out")
MIX = (
 ("ta","ta","ta","ta","ta"), ("one","one","one","small","one"),
 ("fixed","fixed","fixed","fixed","fixed"), ("random","random","random","random","random"),
 ("proportion","risk","risk","risk","proportion"), ("allin","allin","allin","allin","allin"),
 ("target","target","target","target","target"), ("ta_fixed","ta_fixed","ta_fixed","ta_fixed","ta_fixed"),
 ("dp_fixed","dp_fixed","dp_fixed","dp_fixed","dp_fixed"), ("tabq","tabq","tabq","tabq","tabq"),
 ("dd","dd","dd","dd","dd"), ("pp","pp","pp","pp","pp"),
 ("M4","M4","M4","M4","M4"), ("111","111","111","111","111"),
 ("Lite","Lite","Lite","Lite","Lite"), ("FlexMLP","FlexMLP","FlexMLP","FlexMLP","FlexMLP"),
 ("Blend","Blend","Blend","Blend","Blend"), ("Ensemble","Ensemble","Ensemble","Ensemble","Ensemble"),
 ("Cloud","Cloud","Cloud","Cloud","Cloud"), (FLEX,FLEX,"111","Lite","Blend"),
 ("one","allin","risk","dp_fixed","proportion"), ("tabq","dd","pp","Blend","FlexMLP"),
 ("ta","one","target","111","Lite"), ("switch","loss_limit","switch","target","loss_limit"))
SWISS = ("course","learning","conservative","aggressive","related","diverse")
POP = (
 (2,0,1,6,12,13,14,16,18,22), (9,10,11,13,14,15,16,17,18,21),
 (1,1,2,2,7,8,12,14,16,22), (3,4,4,5,6,6,8,15,16,20),
 (12,13,13,14,15,16,17,18,19,19), (0,3,5,7,10,14,16,18,22,23))
START = {"smoke": 1600000000, "pilot": 1610000000, "e1": 1620000000,
         "e2": 1630000000, "e3": 1640000000, "native": 1650000000,
         "swiss_pair": 1760000000, "swiss_joint": 1770000000, "swiss_sens": 1780000000,
         "abl":1690000000,"abl_holdout":1700000000,"case":1710000000,"ood":1720000000,
         "abl_combo":1730000000,"generalize":1750000000}


def seed_for(phase, family, index):
    return START[phase]+family*100000+index


def rng(seed, *tags):
    return np.random.default_rng(np.random.SeedSequence([int(seed), *map(int,tags)]))


@dataclass(frozen=True)
class Spec:
    name: str
    seed: int
    start: int = 93
    target: int = 1150
    fixed: int = 10


def opponents(family, seed, count):
    spec = MIX[family]
    gen = rng(seed,991,count)
    order = gen.permutation(len(spec))
    result=[]
    for i in order[:count]:
        name=spec[i]
        start= int(gen.integers(85,101)) if family!=23 else int(gen.integers(71,91))
        target=int(gen.integers(1090,1501)) if family!=23 else int(gen.integers(1040,1690))
        fixed=int(gen.integers(3,41))
        result.append(Spec(name,int(gen.integers(2**31)),start,target,fixed))
    return result


HOLDOUT=(
 ("switch","switch","loss_limit","target","fixed"),
 ("one","small","switch","loss_limit","target"),
 ("risk","risk","target","switch","allin"),
 ("Flex","111","Blend","Lite","switch"),
 ("Flex","Blend","target","loss_limit","risk"),
 ("FlexMLP","dd","pp","switch","target"))
HOLDOUT_LABELS=("switching","small_mix","early_pressure","related_dense","related_mixed","learned_switch")


def novel_opponents(family,seed):
    gen=rng(seed,1773)
    return [Spec(name,int(gen.integers(2**31)),int(gen.integers(51,71)),
                 int(gen.integers(1530,1931)),int(gen.integers(42,77)))
            for name in HOLDOUT[family]]

