"""Public endgame bids. Scenarios describe common outcomes, not odds.

The ledger is the controlled seat's own completed observations. A rival is
eligible only if the observer recorded it and the previous opening was live.
The 196 ledger therefore ignores seats 6/7; 197 can include either or both.
Predictions assume repeats of the previous stake capped by estimated cash.
"""
import numpy as np


ARMS = ('original', 'unit', 'ww_min', 'll_max', 'midpoint',
        'jump_or_strict', 'stress', 'nearest_raise', 'half_cover',
        'max_double', 'odd_surrender', 'keep_floor', 'eighty',
        'eighty_one', 'top_two', 'minimax')

_INF = 1 << 29


def _int(x, xp):
    return x.astype(np.int32, copy=False) if xp is np else x.to(dtype=xp.int32)


def _double(x, xp):
    return x.astype(np.float64, copy=False) if xp is np else x.to(dtype=xp.float64)


def _minimax(s, cap, win, loss, live, ids, xp):
    """Minimize worst dense rank, then sum of ranks, then bid, for WW/LL."""
    earlier = ids[None, :] < ids[:, None]

    def distinct(score):
        equal = score[:, :, None] == score[:, None, :]
        return live & ~xp.any(equal & earlier & live[:, None, :], 2)

    # Between winning-score ties, increasing a bid cannot improve either
    # rank. Test the minimum and the (inclusive) legal winning breaks.
    one = xp.ones_like(s)
    asks = xp.where(live, win - s[:, None], 1)
    cuts = xp.maximum(one[:, None], xp.minimum(asks, cap[:, None]))
    bids = (np.concatenate if xp is np else xp.cat)((one[:, None], cuts), 1)

    def ahead(score, ours):
        better = score[:, None, :] > ours[:, :, None]
        return (better & distinct(score)[:, None, :]).sum(2, dtype=xp.int32)

    w = ahead(win, s[:, None] + bids)
    l = ahead(loss, s[:, None] - bids)
    # At most seven other distinct scores in either scenario.
    cost = 15 * xp.maximum(w, l) + w + l
    return xp.amin(xp.where(cost == xp.amin(cost, 1)[:, None], bids, _INF), 1)


def prices(hand, cash, seat, ledger, tape, original, xp):
    """Return int32[B,16] using NumPy or torch and one-based hand 93..100.

    cash, seat and original are [B]. ledger is [B,48] before this opening.
    tape[B,hand-1,8] uses previous pre-double bids at absolute seats, 0 absent.
    Column 0 preserves the actual parent bid, even if above the optional
    survival floor applied to columns 1..15. No outstanding table is read.
    """
    b = cash.shape[0]
    if (not 93 <= hand <= 100 or cash.shape != (b,) or seat.shape != (b,)
            or ledger.shape != (b, 48) or tape.shape != (b, hand - 1, 8)
            or original.shape != (b,)):
        raise ValueError('Need hand 93..100, one observer and exactly the completed openings')

    s, base = _int(cash, xp), _int(original, xp)
    one = xp.ones_like(s)
    spendable = s - (1 + 2 * (100 - hand))
    cap = xp.maximum(one, spendable)
    double_cap = xp.maximum(one, spendable // 2)
    ids = np.arange(8) if xp is np else xp.arange(8, device=cash.device)
    seen = (_int(ledger[:, 32:40], xp) & 1) != 0
    last = _int(tape[:, -4:, :], xp)
    live = seen & (seat[:, None] != ids[None, :]) & (last[:, -1] > 0)
    mu = xp.where(live, _double(ledger[:, :8], xp), 0.)
    var = xp.where(live, _double(ledger[:, 8:16], xp), 0.)
    chips = xp.maximum(one[:, None], _int(xp.round(mu), xp))
    bid = xp.minimum(chips, last[:, -1])

    def highest(x):
        return xp.amax(xp.where(live, x, 0), 1)

    # Win together with the highest projected winner and lose together
    # with the highest projected loser. They need not be different seats.
    win, loss = chips + bid, chips - bid
    u, v = highest(win), highest(loss)
    a, z = u - s, s - v
    lo, hi = xp.maximum(one, a), xp.minimum(cap, z)
    lead = s - highest(chips)
    midpoint = xp.where(lo <= hi, (lo + hi) // 2, xp.where(lead >= 0, 1, a + 1))
    strict = a + 1
    if hand < 100:
        # Tied binding opponents use the highest observed stake. Previous
        # stakes also proxy the intermediate hand's H' and L'. Reject rather
        # than clip an infeasible jump: even a doubled recovery must pass U.
        h = highest(xp.where(win == u[:, None], bid, 0))
        l = highest(xp.where(loss == v[:, None], bid, 0))
        jump = (a - z + h + l) // 2 + 1
        safe = (jump >= 1) & (jump <= cap) & (2 * (s - jump) > u)
        strict = xp.where((lead >= 0) & (a >= z), xp.where(safe, jump, 1), strict)

    # Stress scenario: inflate estimates by one ledger standard deviation
    # and cover the observed four-opening range, excluding absent openings.
    sd = xp.sqrt(xp.maximum(var, xp.zeros_like(var)))
    upper = xp.maximum(chips, _int(xp.ceil(mu + sd), xp))
    peak = xp.minimum(upper, xp.amax(last, 1))
    low = xp.minimum(upper, xp.amin(xp.where(last > 0, last, _INF), 1))
    stressed = highest(upper + peak) - s
    left = xp.maximum(one, stressed)
    right = xp.minimum(cap, s - highest(upper - low))
    stress = xp.where(left <= right, (left + right) // 2, stressed + 1)

    higher = live & (chips > s[:, None])
    nearest = xp.amin(xp.where(higher, chips, _INF), 1)
    raise_one = xp.where(nearest < _INF, nearest - s + 1, 1)
    half = xp.minimum(double_cap, (a + 2) // 2)
    # Losing half an odd bid on surrender costs floor(bid / 2). The
    # dealer-natural exception can still cost the full bid.
    odd = xp.where(lead >= 0, 2 * lead + 1, 2 * (base // 2) + 1)
    odd = xp.minimum(odd, cap - (cap + 1) % 2)
    second = highest(xp.where(win < u[:, None], win, 0))
    top_two = xp.where(second > 0, second, u) - s + 1
    minimax = _minimax(s, cap, win, loss, live, ids, xp)
    options = xp.stack((one, a, z, midpoint, strict, stress, raise_one, half,
                        double_cap, odd, cap, 80 * one, 81 * one, top_two, minimax), 1)
    options = xp.maximum(one[:, None], xp.minimum(options, cap[:, None]))
    options = xp.where(xp.any(live, 1)[:, None], options, 1)
    options = xp.where(s[:, None] > 0, options, 0)
    join = np.concatenate if xp is np else xp.cat
    return _int(join((base[:, None], options), 1), xp)
