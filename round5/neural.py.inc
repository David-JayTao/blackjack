# Inference with exported parameters from the frozen offline models.
from functools import lru_cache

import torch

# Values replaced when exporting an experiment or submission.
NETWORK_MODE = "FlexMLP"
WEIGHTS = (1., 1., 1.)


class _Networks(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        for i in range(3):
            self.register_buffer(f"w{i}", state[f"w{i}"].contiguous())
            self.register_buffer(f"b{i}", state[f"b{i}"].contiguous())

    def forward(self, x, ordered=False):
        z = x.reshape(1, 56).expand(self.w0.shape[0], -1)
        for i in range(3):
            w, b = getattr(self, f"w{i}"), getattr(self, f"b{i}")
            if ordered:
                # Match the historical simulator's float32 multiply, then add.
                a = b.clone()
                for j in range(w.shape[1]):
                    a.add_(w[:, j, :] * z[:, j, None])
                z = a
            else:
                # Small elementwise tensors avoid a multithreaded BLAS call.
                z = (z.unsqueeze(2) * w).sum(dim=1) + b
            if i < 2:
                z = z.relu()
        return z


@lru_cache(maxsize=1)
def _networks():
    from pathlib import Path
    path = Path(__file__).resolve().parent / "model.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    return _Networks(state).eval()


def _canonical(bids):
    return [i for i, bid in enumerate(bids) if bid >= 1 and bids.index(bid) == i]


def _choose(scores, allowed):
    return max(allowed, key=scores.__getitem__)


def _sum_scores(values, weights=WEIGHTS):
    # The archived C++ selector aggregates with float32 in seed order.
    out = values[0] * weights[0]
    for row, weight in zip(values[1:], weights[1:]):
        out = out + row * weight
    return out


@torch.inference_mode()
def _neural_bet(bids, features, lite_scores=None):
    net = _networks()
    x = torch.tensor(features, dtype=torch.float32, device="cpu")
    allowed = _canonical(bids)
    if len(allowed) == 1:
        return bids[allowed[0]]
    values = net(x)
    scores = _sum_scores(values).tolist()
    a, b = sorted(allowed, key=scores.__getitem__, reverse=True)[:2]
    if scores[a] - scores[b] < 0.00002:
        values = net(x, ordered=True)
        scores = _sum_scores(values).tolist()
        a = _choose(scores, allowed)
    if NETWORK_MODE == "Agree":
        choices = [_choose(row, allowed) for row in values[:3].tolist()]
        tree = _choose(lite_scores, allowed)
        if len(set(choices)) > 1 and scores[a] - scores[tree] < 0.12 * sum(WEIGHTS):
            a = tree
    return bids[a]

