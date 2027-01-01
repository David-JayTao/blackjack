"""Public-only price override. Pack watch.py with its config renamed watch.json."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import features, pivot, watch, window


@lru_cache(maxsize=1)
def _choices():
    config = json.loads(Path(__file__).with_name('choice.json').read_text(encoding='utf8'))
    return {n: frozenset(config.get(str(n), ())) for n in (6, 8)}


@lru_cache(maxsize=16)
def _weights(n, hand):
    with np.load(Path(__file__).with_name(f'w{n}_{hand}.npz'), allow_pickle=False) as data:
        return dict(data)


class Agent(watch.Agent):
    def act(self, obs):
        if obs['stage'] == 'meta':
            self._size = 0
            self._enabled = ()
            self._tape = np.zeros((1, 99, 8), np.int32)
        result = super().act(obs)
        if obs['stage'] == 'opening':
            if not self._size:
                # The first opening contains all seats. Keep that size after busts.
                self._size = 8 if 6 in obs or 7 in obs else 6
                self._enabled = _choices()[self._size]
            if self.t < 100 and self._enabled:
                # Actual accepted amounts, including ours, in absolute seat order.
                for q in range(self._size):
                    if q in obs:
                        self._tape[0, self.t-1, q] = int(obs[f'bet_{q}'])
        return result

    def _ledger(self, previous_action):
        # Match facet_record in double precision, including padded/self defaults.
        row = np.zeros(48, np.float64)
        row[:8] = self._starting_cash
        row[16:32] = 1
        for q, e in enumerate(self.est):
            row[q], row[q+8], row[q+16], row[q+24] = e.mu, e.var, e.power, e.last
            row[q+32] = int(q in self.prev) + 2 * int(q in self.jumps)
        row[40:42] = self.age, self.smooth
        row[42:47] = [self.recent[(self.t-j) % 5] for j in range(1, 6)]
        row[47] = previous_action
        return row[None, :]

    def bet(self):
        # The parent updates remembered actions on 93, 97 and 100. The price
        # network consumes the old code, while future turns keep the update.
        prior = self.action
        original = super().bet()
        if not 93 <= self.t <= 100 or self.t not in self._enabled or self.cash <= 0:
            return original
        c, p, b = (np.array([x], np.int32) for x in (self.cash, self.pos, original))
        args = (self.t, c, p, self._ledger(prior), self._tape[:, :self.t-1, :], b)
        menu = window.prices(*args, np)
        x = features.encode(*args, menu, np)
        return int(pivot.select(x, menu, _weights(self._size, self.t))[0])
