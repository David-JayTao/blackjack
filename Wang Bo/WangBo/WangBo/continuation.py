"""Select one five-hand opening from the 92 completed public openings."""
from copy import copy
from functools import lru_cache
import json
from math import sqrt
from pathlib import Path

import numpy as np

from . import anchor, base, neural, pivot, portrait, tactics


@lru_cache(maxsize=2)
def weights(n):
    root = Path(__file__).parent
    if not json.loads((root / 'marshal.json').read_text('utf8'))[str(n)]:
        return None
    with np.load(root / f'marshal{n}.npz', allow_pickle=False) as archive:
        return dict(archive)


def _quotes(agent):
    # Project the same full public ledger for both bidders. As in watch,
    # sort before rounding and never overwrite the original estimates.
    view = copy(agent)
    order = sorted(agent.prev, key=lambda q: -agent.est[q].mu)
    view.prev = {q: agent.prev[q] for q in order}
    view.est = list(agent.est)
    view.smooth = base._f32([agent.smooth])[0]
    for q in order:
        e = agent.est[q]
        mu, rms, sd = base._f32([e.mu, sqrt(e.power), sqrt(e.var)])
        projected = base.Estimate(mu)
        projected.last = e.last
        projected.power = rms * rms
        projected.var = sd * sd
        view.est[q] = projected

    tree = base.Agent.bet(view)
    # Both inherited bidders refresh the action code on 93 and 97.
    # Apply this update exactly once and retain it for the continuation.
    shared = view.action
    view.choose = lambda forecasts: shared
    five = neural.Agent.bet(view)
    agent.action = shared
    return np.array([tree], np.int32), np.array([five], np.int32)


class Agent(anchor.Agent):
    def act(self, obs):
        if obs['stage'] == 'meta':
            self._route = None
        return super().act(obs)

    def bet(self):
        if not 93 <= self.t <= 97 or self.cash <= 0:
            return super().bet()
        w = weights(self._size)
        if w is None or (self.t != 93 and self._route is None):
            return super().bet()

        cash, seat = (np.array([v], np.int32) for v in (self.cash, self.pos))
        ledger = self._ledger(self.action)
        tape = self._tape[:, :self.t - 1]
        if self.t == 93:
            features = portrait.encode(cash, seat, ledger, tape, np)
            menu = np.arange(9, dtype=np.int32)[None, :]
            mean, sd = pivot.infer(features, menu, w)
            self._route = int(pivot.index(menu, mean, sd, w['penalty'], w['gate'])[0])

        tree, five = _quotes(self)
        wait8 = self._size == 8 and anchor.switches()[1]
        options = tactics.propose(self.t, cash, seat, ledger, tape, tree, five, wait8, np)
        return int(options[0, self._route])
