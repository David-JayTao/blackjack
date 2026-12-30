"""Convert original .net files and emit an isolated competition entry."""
from argparse import ArgumentParser
import hashlib
import shutil
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "round3"
ORIGINAL = ("mc17", "mc29", "mc43")
MODES = {
    "FlexMLP": (ORIGINAL, (1., 1., 1.)),
    "Ensemble": (ORIGINAL, (1., 1., 1.)),
    "Seed17": (ORIGINAL[:1], (1.,)),
    "Seed29": (ORIGINAL[1:2], (1.,)),
    "Seed43": (ORIGINAL[2:3], (1.,)),
    "Agree": (ORIGINAL, (1., 1., 1.)),
    "Weighted": (ORIGINAL, (.2, .3, .5)),
    "Iter": (("iter17", "iter43"), (1., 1.)),
    "Blend": (ORIGINAL + ("iter17", "iter43"), (1., 1., 1., 1.5, 1.5)),
}


def original_path(tag):
    folder = ROOT / "models" if tag.startswith("iter") else BASE / "models"
    return folder / (tag + ".net")


def read_net(path):
    contents = path.read_bytes()
    inputs, n = struct.unpack_from("<ii", contents)
    assert inputs == 56 and n == 3
    widths = struct.unpack_from("<iii", contents, 8)
    assert widths == (64, 32, 7)
    raw = np.frombuffer(contents, dtype="<f4", offset=20)
    layers = []
    for width in widths:
        size = inputs * width
        # The original format stores weights as [in, out] for x @ W.
        layers.append((raw[:size].reshape(inputs, width).copy(), raw[size:size+width].copy()))
        raw = raw[size+width:]
        inputs = width
    assert len(raw) == 0 and all(np.isfinite(a).all() for layer in layers for a in layer)
    return layers


def generate(mode, out=None):
    import torch

    names, weights = MODES[mode]
    layers = [read_net(original_path(n)) for n in names]
    state = {}
    for i in range(3):
        for j, name in enumerate(("w", "b")):
            state[f"{name}{i}"] = torch.from_numpy(np.stack([net[i][j] for net in layers]))
    out = out or ROOT / "agents" / mode
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out / "model.pt")

    flex = (BASE / "agents/flex/player.py").read_text(encoding="utf-8")
    if mode in ("Ensemble", "Seed17", "Seed29", "Seed43"):
        guard = "            if len(self.jumps.intersection(self.prev))>=3 or fixed>=2:\n                return bids[self.action]\n"
        assert flex.count(guard) == 1
        flex = flex.replace(guard, "")
    old = "            scores=_leaf(tree,x)\n            a=max((i for i,b in enumerate(bids) if bids.index(b)==i),key=lambda i:scores[i])\n            return bids[a]"
    assert flex.count(old) == 1
    flex = flex.replace(old, "            return _neural_bet(bids, x, _leaf(tree,x) if NETWORK_MODE == \"Agree\" else None)")
    neural = (ROOT / "neural.py.inc").read_text(encoding="utf-8")
    neural = neural.replace('NETWORK_MODE = "FlexMLP"', f"NETWORK_MODE = {mode!r}")
    neural = neural.replace("WEIGHTS = (1., 1., 1.)", f"WEIGHTS = {weights!r}")
    (out / "player.py").write_text(flex + "\n\n" + neural, encoding="utf-8", newline="\n")
    shutil.copyfile(BASE / "agents/flex/rank.json", out / "rank.json")
    (out / "requirements.txt").write_text("numpy\ntorch>=2.1\n", encoding="utf-8", newline="\n")
    (out / "info.txt.template").write_text("中文姓名\n学号\n", encoding="utf-8", newline="\n")
    resources = ("player.py", "rank.json", "model.pt", "requirements.txt")
    (out / "files.sha256").write_text("".join(
        f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n" for name in resources),
        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="+", choices=tuple(MODES))
    args = parser.parse_args()
    for variant in args.modes:
        generate(variant)

