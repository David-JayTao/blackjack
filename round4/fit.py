"""拟合同前缀配对优势。训练和恢复仅在线下执行。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.tree import DecisionTreeRegressor

ROOT = Path("round4")
MODELS = ROOT / "models"
D = 69
A = 9


def inputs(pattern):
    files = sorted((ROOT / "data").glob(pattern))
    if not files:
        raise ValueError(pattern)
    rows = np.concatenate([np.fromfile(p, np.float32).reshape(-1, 89) for p in files])
    assert np.isfinite(rows).all()
    _, count = np.unique(rows[:, 0], return_counts=True)
    assert np.all(count == 7)
    assert (rows[:, 71] == 0).all()
    x = rows[:, 2:71].copy()
    y = rows[:, 71:80].copy()
    duplicate = x[:, 60:, None] == x[:, None, 60:]
    mask = ~np.tril(duplicate, -1).any(axis=2)
    # 目标是各合法金额相对 Flex 的期望终局收益。
    assert ((rows[:, 80:] + 1e-6) >= y**2).all()
    return tuple(torch.from_numpy(a) for a in (x, y, mask))


class ValueModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.sets = kind == "sets"
        self.people = nn.Linear(5, 12) if self.sets else None
        self.layers = nn.Sequential(
            nn.Linear(68 if self.sets else D, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, A),
        )

    def forward(self, x):
        if self.people is not None:
            people = x[:, 31:56].reshape(-1, 5, 5)
            hidden = self.people(people).relu() * (people[..., 2:3] > 0)
            x = torch.cat((x[:, :31], x[:, 56:], hidden.sum(1)/5, hidden.amax(1)), dim=1)
        return self.layers(x)


def export(model, kind, path):
    layers = [module for module in model.modules() if isinstance(module, nn.Linear)]
    with path.open("w") as f:
        print(kind, len(layers), file=f)
        for layer in layers:
            print(layer.in_features, layer.out_features, file=f)
            np.savetxt(f, layer.weight.detach().cpu().numpy(), fmt="%.9g")
            np.savetxt(f, [layer.bias.detach().cpu().numpy()], fmt="%.9g")


@torch.no_grad()
def validate(model, val):
    x, y, mask = val
    p = torch.cat([model(batch) for batch in x.split(8192)])
    p = p - p[:, :1]
    delta = p.masked_fill(~mask, -1e6)
    delta[:, 0] = .06
    chosen = delta.argmax(1, keepdim=True)
    gain = y.gather(1, chosen).mean().item()
    return (p.sub(y).square()[mask].mean().item(), gain), p


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train = tuple(a.to(device) for a in inputs(f"900000000_*_{1-args.control}.bin"))
    val = tuple(a.to(device) for a in inputs("910000000_*_1.bin"))
    if args.no_signal:
        train[0][:,56:60] = 0
        val[0][:,56:60] = 0
    print("rows", len(train[0]), len(val[0]), "torch", torch.__version__, device, flush=True)
    model = ValueModel(args.kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.002)
    gen = torch.Generator().manual_seed(args.seed + 1)
    MODELS.mkdir(exist_ok=True)
    name = ("nosignal_" if args.no_signal else "") + args.kind + ("_control" if args.control else "") + str(args.seed)
    checkpoint = MODELS / (name + ".pt")
    previous = 0
    best = -1
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True,map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        gen.set_state(state["rng"])
        previous, best = state["epoch"], state["best"]
    for epoch in range(previous, args.epochs):
        agg = torch.tensor(0.,device=device)
        for ix in torch.randperm(len(train[0]), generator=gen).to(device).split(2048):
            x, y, mask = (arr[ix] for arr in train)
            z = model(x)
            z = z - z[:, :1]
            loss = ((z-y).square()*mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            agg += loss.detach()
        (mse, gain), _ = validate(model, val)
        print(json.dumps({"epoch":epoch+1,"batches": (len(train[0])+2047)//2048,
            "mean_train_mse":agg.item()/((len(train[0])+2047)//2048),
            "validation_mse":mse,"validation_gain":gain}), flush=True)
        if gain > best:
            best = gain
            export(model,args.kind,MODELS/(name+".txt"))
            torch.save({k:v.cpu() for k,v in model.state_dict().items()},MODELS/(name+".best.pt"))
        tmp = checkpoint.with_suffix(".tmp")
        torch.save({"model":model.state_dict(),"opt":opt.state_dict(),"rng":gen.get_state(),
                    "epoch":epoch+1,"best":best},tmp)
        tmp.replace(checkpoint)


@torch.no_grad()
def distill():
    x, _, _ = inputs("900000000_*_1.bin")
    teachers = []
    torch.set_num_threads(3)
    for seed in (17, 43):
        model = ValueModel("sets")
        model.load_state_dict(torch.load(MODELS/f"sets{seed}.best.pt",weights_only=True))
        teachers.append(torch.cat([model(batch) for batch in x.split(8192)]))
    p = torch.stack(teachers).mean(0)
    tree = DecisionTreeRegressor(max_leaf_nodes=192,min_samples_leaf=420,random_state=17)
    tree.fit(x,p)
    t=tree.tree_
    with (MODELS/"tree.txt").open("w") as f:
        print("tree",t.node_count,file=f)
        for i in range(t.node_count):
            print(t.feature[i],t.children_left[i],t.children_right[i],
                  format(t.threshold[i],".17g"), *(format(z,".17g") for z in t.value[i].ravel()), file=f)
    print("distilled",t.n_leaves,"leaves", "training MSE vs teacher", np.mean((tree.predict(x)-p.numpy())**2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind",choices=("flat","sets","tree"))
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--control",action="store_true")
    parser.add_argument("--epochs",type=int,default=18)
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--no-signal",action="store_true")
    args=parser.parse_args()
    if args.kind=="tree":
        distill()
    else:
        fit(args)

