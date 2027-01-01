"""Public bids on hands 93..97. The caller keeps one route for five hands."""
import numpy as np


ARMS = ('fusion', 'five', 'wait_five', 'tree', 'wait_tree',
        'jury', 'probe', 'counter', 'tempo')
_INF = 1 << 29


def propose(t, cash, seat, ledger, tape, tree, five, wait8, xp):
    """Return [B,9] integer prices. Both experts quote on the same own ledger.

    Absolute seats are indexed 0..7. Tape holds completed openings only.
    The first five columns preserve the supplied policies and their timing.
    The other four keep a reserve even when the hand policy doubles.
    """
    b = cash.shape[0]
    if (not isinstance(t, (int, np.integer)) or not 93 <= t <= 97 or
            cash.shape != (b,) or seat.shape != (b,) or ledger.shape != (b, 48)
            or tape.shape != (b, t-1, 8) or tree.shape != (b,) or five.shape != (b,)):
        raise ValueError('Expected hand 93..97 and every completed opening')

    def integer(a):
        return a.astype(np.int32, copy=False) if xp is np else a.to(dtype=xp.int32)

    def join(parts):
        return np.concatenate(parts, 1) if xp is np else xp.cat(parts, 1)

    c, tr, nn = integer(cash), integer(tree), integer(five)
    one = xp.ones_like(c)
    base = tr
    if wait8 and t < 97:
        base = xp.where(xp.any(tape[:, 0, 6:] > 0, 1), one, tr)
    literal = xp.stack((base, nn, nn if t == 97 else one,
                        tr, tr if t == 97 else one), 1)

    ids = np.arange(8) if xp is np else xp.arange(8, device=c.device)
    last = integer(tape[:, -1])
    valid = ((ids != seat[:, None]) & (last > 0) &
             ((integer(ledger[:, 32:40]) & 1) != 0))
    means = xp.where(valid, ledger[:, :8], 0.)
    chips = xp.maximum(one[:, None], integer(xp.round(means)))
    stake = xp.minimum(chips, last)
    win, loss = chips + stake, chips - stake
    need = win - c[:, None]
    cap = xp.maximum(one, xp.minimum(c // (7 - (t-93)),
                                     (c - (2*(100-t)+1)) // 2))

    # A place is gained by tying a higher distinct score. Consider the
    # original quotes, the unit bid and every reachable same-win tie.
    prices = join((tr[:, None], nn[:, None], one[:, None], need))
    prices = xp.maximum(one[:, None], xp.minimum(cap[:, None], prices))
    earlier = ids[None, :] < ids[:, None]

    def places(levels, ours):
        equal = levels[:, :, None] == levels[:, None, :]
        first = valid & ~xp.any(equal & earlier & valid[:, None, :], 2)
        above = (levels[:, None, :] > ours[:, :, None]) & first[:, None, :]
        return above.sum(2, dtype=xp.int32)

    # Weighted scenario costs, not claimed probabilities. A shared loss
    # with our own double and a retreat to one both penalize overbidding.
    up, down = c[:, None] + prices, c[:, None] - prices
    cost = (6 * places(win, up) + 4 * places(loss, down)
            + places(loss, down - prices) + places(chips-1, down))

    def best(q, amounts):
        ties = q == xp.amin(q, 1)[:, None]
        return xp.amin(xp.where(ties, amounts, _INF), 1)

    jury = best(cost[:, :2], prices[:, :2])
    counter = best(cost, prices)

    # Post one visible five near a quiet cluster, then give rivals one
    # complete hand to respond. A simultaneous 93rd bid is never a reply.
    if t == 94:
        probe = one
    else:
        quiet = valid & xp.all(tape[:, :92] == 1, 1)
        if t == 93:
            close = quiet & (xp.abs(chips-c[:, None]) <= 40)
            probe = xp.where(close.sum(1) >= 2, one*5, one)
        else:
            posted = xp.any((ids == seat[:, None]) & (tape[:, 92] == 5), 1)
            answering = quiet & (tape[:, 92] == 1) & (last >= 5)
            # Only match a repeat surge when we also stay ahead of
            # that responder on a common loss at the same stake.
            defend = answering & (need <= c[:, None]-loss) & (need <= cap[:, None])
            cover = xp.amax(xp.where(defend, need, 1), 1)
            fallback = jury if t == 97 else one
            probe = xp.where(posted & xp.any(answering, 1), cover, fallback)

    # Chase the nearest reachable higher level. A single spike that
    # subsides needs only a small tie. Sustained pressure invites a
    # half-sized bid whose double can reach the same level.
    persistent = (last >= 5) & (tape[:, -2] >= 5)
    chase = xp.where(persistent | (need > cap[:, None]), (need+1)//2, need)
    can_reach = valid & (chips > c[:, None]) & (chase <= cap[:, None])
    target = xp.amin(xp.where(can_reach, chips, _INF), 1)
    nearest = can_reach & (chips == target[:, None])
    amount = xp.amax(xp.where(nearest, chase, 1), 1)
    tempo = xp.where(target < _INF, amount, counter)

    extra = xp.stack((jury, probe, counter, tempo), 1)
    extra = xp.where(xp.any(valid, 1)[:, None], xp.minimum(extra, cap[:, None]), one[:, None])
    result = join((literal, extra))
    return integer(xp.minimum(c[:, None], xp.maximum(one[:, None], result)))
