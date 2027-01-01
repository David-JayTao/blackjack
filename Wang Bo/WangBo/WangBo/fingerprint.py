"""Public opening and completed-history observer for the first 92 hands."""
import numpy as np


class Fingerprint:
    """Absolute-seat counts of samples, deviations, watch opportunities and stands.

    This compares actions to a reference policy. It does not assert which
    policy a seat uses or try to recover another player's cash.
    """

    def __init__(self, base_module):
        self.base = base_module
        self.counts = np.zeros((1, 8, 4), np.int32)
        self._pending = None
        self._opened = 0

    def observe(self, obs):
        stage = obs['stage']
        if stage == 'meta':
            self.counts.fill(0)
            self._pos = int(obs['position'])
            self._pending = None
            self._opened = 0
        elif stage == 'opening' and self._opened < 92:
            self._opened += 1
            # A sampled player bids one and therefore cannot itself be
            # the high bidder. The observer's own high bid may count.
            watch = any(q in obs and obs[f'bet_{q}'] >= 5 for q in range(6))
            units = [(q, tuple(obs[q])) for q in range(8)
                     if q != self._pos and q in obs and obs[f'bet_{q}'] == 1]
            self._pending = (self.base.face(obs['dealer']), watch, units)
        elif stage == 'bet' and self._pending is not None:
            # A dealer natural bypasses player turns, leaving an empty
            # history. The ordinary history survives deck_reset. Ignore
            # partial first_act.history and consume the complete one once.
            up, watch, units = self._pending
            self._pending = None
            history = obs['last_round_history']
            for q, cards in units:
                moves = history.get(q)
                if not moves:
                    continue
                actual = moves[0][0]
                if actual not in ('Surrender', 'Double', 'Hit', 'Stand'):
                    continue
                total, soft = self.base.starting(cards)
                if total == 21:
                    continue
                expected, forced = self._first(total, soft, up, watch)
                row = self.counts[0, q]
                row[0] += 1
                if actual != expected:
                    row[1] += 1
                if forced:
                    row[2] += 1
                    if actual == 'Stand':
                        row[3] += 1

    def _first(self, total, soft, up, watch):
        # For an original Flex bidding one throughout hands 1..92, even
        # losing every double leaves enough chips to satisfy its guard.
        stand, hit, double = self.base.values(total, soft, up)
        best = max(stand, hit)
        if double > best:
            return 'Double', False
        if best <= 0:
            return ('Stand', True) if watch else ('Surrender', False)
        if watch and total >= 12 and not soft:
            return 'Stand', False
        return ('Hit' if hit > stand else 'Stand'), False
