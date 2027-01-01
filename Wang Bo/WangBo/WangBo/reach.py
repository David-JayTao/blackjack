"""Final price refinement after the original Reach selector."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import oldreach, parent, menu, exposure, score_net, window, pivot, features, watch
from . import people, forecastnet


@lru_cache(maxsize=2)
def _forecast(n):
    root = Path(__file__).parent
    if not json.loads((root/'forecast.json').read_text('utf8'))[str(n)]:
        return None
    with np.load(root/f'forecast{n}.npz', allow_pickle=False) as data:
        return dict(data)


class Agent(oldreach.Agent):
    def bet(self):
        if self.t != 100 or self.cash <= 0:
            return super().bet()
        weights = _forecast(self._size)
        if weights is None:
            return super().bet()
        w = oldreach.weights(self._size)
        if w is None:
            return super().bet()

        # Match the original Reach ordering. watch.bet updates the action
        # memory; all price features use the code from before that update.
        prior = self.action
        q = watch.Agent.bet(self)
        c, p, b = (np.array([v], np.int32) for v in (self.cash, self.pos, q))
        ledger = self._ledger(prior)
        args = (100, c, p, ledger, self._tape, b)
        old = window.prices(*args, np)
        x = features.encode(*args, old, np)
        base = pivot.select(x, old, parent._weights(self._size, 100)) if 100 in self._enabled else b
        bids = menu.prices(100, c, p, ledger, self._tape, base, np)
        e = exposure.encode(c, p, ledger, self._tape, bids, np)
        mu, sd = score_net.infer(x, e, w, np)
        ix = pivot.index(bids, mu, sd, w['penalty'], w['gate'], np)

        f, live = people.encode(c, p, ledger, self._tape, np)
        chosen = forecastnet.choose(x, e, f, live, bids, ix, weights, np)
        return int(chosen[0])
