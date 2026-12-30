"""Check original NumPy, exact C++ and production Torch decisions on game states."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from round3.net import Net
from .export import MODES


def stats(a,b):
    d=np.abs(a-b)
    return dict(max_abs=float(d.max()),mean_abs=float(d.mean()))


def verify(path,mode):
    torch.set_num_threads(1)  # Offline test process only.
    module=importlib.import_module(f"round5.agents.{mode}.player")
    raw=np.loadtxt(path,delimiter=",",dtype=np.float64)
    assert len(raw)>=5000 and raw.shape[1]==95
    features=raw[:,2:58].astype("float32")
    bets=raw[:,58:65].astype(int)
    cpp=raw[:,65:86].reshape(-1,3,7).astype("float32")
    z_cpp=raw[:,86:93].astype("float32")
    chosen_cpp=raw[:,93].astype(int)
    assert mode=="FlexMLP"
    values=[]
    for tag in MODES[mode][0]:
        model=Net(np.random.default_rng(0))
        model.read(tag)
        values.append(model.forward(features))
    numpy_net=np.stack(values,axis=1)
    net=module._networks()
    with torch.inference_mode():
        exact=np.stack([net(torch.from_numpy(x),ordered=True).numpy() for x in features])
        fast=np.stack([net(torch.from_numpy(x)).numpy() for x in features])
    chosen=[];nx=[];tx=[];close=0;gap=float("inf")
    for bid,x,n,t,z in zip(bets,features,numpy_net,fast,z_cpp):
        bid=bid.tolist()
        allowed=module._canonical(bid)
        chosen.append(module._neural_bet(bid,x.tolist()))
        nx.append(bid[max(allowed,key=n.sum(0).__getitem__)])
        tx.append(bid[max(allowed,key=t.sum(0).__getitem__)])
        if len(allowed)>1:
            a,b=sorted((z[i] for i in allowed),reverse=True)[:2]
            gap=min(gap,float(a-b))
            close+=a-b<2e-5
    manifest=dict(states=len(raw),numpy_cpp=stats(numpy_net,cpp),torch_cpp=stats(fast,cpp),
         ordered_torch_cpp=stats(exact,cpp),numpy_torch=stats(numpy_net,fast),
         numpy_action_agreement=float(np.mean(nx==chosen_cpp)),
         torch_fast_agreement=float(np.mean(tx==chosen_cpp)),
         production_bet_agreement=float(np.mean(chosen==chosen_cpp)),
         near_tie_states=int(close),min_top2_gap=gap)
    print(json.dumps(manifest,indent=2),flush=True)
    assert np.array_equal(exact,cpp)
    assert np.array_equal(chosen,chosen_cpp),np.flatnonzero(chosen!=chosen_cpp)[:10]
    assert manifest["torch_cpp"]["max_abs"]<2e-5


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("round5/data/states.csv"))
    a=p.parse_args();verify(a.input,"FlexMLP")

