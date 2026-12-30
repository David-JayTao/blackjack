"""Warm-start value regression on branches continued by frozen Flex-MLP."""
import argparse
import csv
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn

from .export import read_net

ROOT = Path(__file__).resolve().parent


def load(folder, device):
    shards = sorted(folder.glob("*.bin"))
    if not shards:
        raise FileNotFoundError(folder)
    data = np.concatenate([np.fromfile(p, dtype="<f4").reshape(-1, 80) for p in shards])
    assert np.isfinite(data).all()
    ids, counts = np.unique(data[:, 0], return_counts=True)
    assert np.all(counts == 7), counts
    x, amounts = data[:, 3:59], data[:, 59:66]
    game_hand = data[:, 2].astype(int)
    assert np.all((game_hand >= 93) & (game_hand <= 99))
    assert np.all(amounts >= 1)
    y, square = data[:, 66:73], data[:, 73:]
    assert np.all(square >= y*y-2e-5)
    mask = np.ones(amounts.shape, dtype=bool)
    for i in range(1, 7):
        mask[:, i] = ~np.any(amounts[:, :i] == amounts[:, i:i+1], axis=1)
    # Per-action variance is used only as a training weight.
    noise = np.maximum(0, square-y*y)
    weight = 1 / np.sqrt(1+noise/3)
    return len(ids), [torch.from_numpy(x.copy()).to(device) for x in (x,y,mask,weight)]


class Model(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(56, 64), nn.ReLU(),
                                    nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 7))
        source = ROOT.parent / "round3" / "models" / f"mc{seed}.net"
        with torch.no_grad():
            for layer, (weight, bias) in zip(self.layers[::2], read_net(source)):
                layer.weight.copy_(torch.from_numpy(weight.T))
                layer.bias.copy_(torch.from_numpy(bias))

    def forward(self, x):
        return self.layers(x)

    def save_cpp(self, file):
        with file.open("wb") as f:
            f.write(struct.pack("<5i", 56, 3, 64, 32, 7))
            for layer in self.layers[::2]:
                layer.weight.detach().T.cpu().numpy().astype("<f4").tofile(f)
                layer.bias.detach().cpu().numpy().astype("<f4").tofile(f)


@torch.inference_mode()
def validate(model, rows):
    x,y,mask,_ = rows
    z = model(x)
    pick = z.masked_fill(~mask,-1e6).argmax(1,keepdim=True)
    return y.gather(1,pick).mean().item(), (z-y).square()[mask].mean().item(), pick


def train(seed, epochs, cpu=False):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    device=torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    train_n, train_set = load(ROOT/"data/retrain",device)
    val_n, val = load(ROOT/"data/validate",device)
    model=Model(seed).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.002)
    rng=torch.Generator().manual_seed(seed+11013)
    directory=ROOT/"models"
    directory.mkdir(exist_ok=True)
    file=directory/f"iter{seed}.pt"
    log=ROOT/"results"/f"fit{seed}.csv"
    best=float("-inf")
    start=0
    baseline,_,baseline_pick=validate(model,val)
    if file.exists():
        saved=torch.load(file,map_location="cpu",weights_only=True)
        assert saved["train_n"]==train_n and saved["val_n"]==val_n
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        rng.set_state(saved["rng"])
        start,best=saved["epoch"],saved["best"]
    else:
        model.save_cpp(directory/f"iter{seed}.net")
        best=baseline
    print(json.dumps(dict(seed=seed,train_prefixes=train_n,valid_prefixes=val_n,
          train_states=len(train_set[0]),validation_states=len(val[0]),device=str(device),
          torch=str(torch.__version__),matrix_baseline=baseline,resume=start)),flush=True)
    with log.open("a" if start else "w",newline="") as f:
        w=csv.writer(f)
        if not start:
            w.writerow(("epoch","loss","validation_advantage","validation_mse",
                        "decision_agreement","seconds","max_gpu_mib","best_epoch_score"))
        for epoch in range(start,epochs):
            begin=time.perf_counter()
            loss_sum=0.
            batches=torch.randperm(len(train_set[0]),generator=rng).to(device).split(2048)
            for indices in batches:
                x,y,mask,weight=(a[indices] for a in train_set)
                z=model(x)
                # Center both predictions and labels because selection only needs relative values.
                loss=(nn.functional.smooth_l1_loss(z-z.mean(1,keepdim=True),y,reduction="none")
                      *mask*weight).sum()/(mask*weight).sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                loss_sum+=loss.detach()
            q,mse,pick=validate(model,val)
            agreement=(pick==baseline_pick).float().mean().item()
            if q>best:
                best=q
                model.save_cpp(directory/f"iter{seed}.net")
            seconds=time.perf_counter()-begin
            mb=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else 0.
            w.writerow((epoch+1,float(loss_sum)/len(batches),q,mse,agreement,seconds,mb,best))
            f.flush()
            tmp=file.with_suffix(".tmp")
            torch.save(dict(epoch=epoch+1,best=best,train_n=train_n,val_n=val_n,
                model={k:v.cpu() for k,v in model.state_dict().items()},
                optimizer=opt.state_dict(),rng=rng.get_state()),tmp)
            tmp.replace(file)
            print(seed,epoch+1,round(q,5),round(agreement,4),round(seconds,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(17,43),required=True)
    p.add_argument("--epochs",type=int,default=18)
    p.add_argument("--cpu",action="store_true")
    a=p.parse_args()
    train(a.seed,a.epochs,a.cpu)

