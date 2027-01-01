"""Public last-hand features. Shape [B,416], bounded to [-1,1].

Columns 0:40 describe the shared dealer, original action and table. 40:200
are eight absolute rival slots. 200:380 compare six dealer results with six
own terminal balances. 380:416 average scenarios under each first action.
Ranks use one chip precision, not pair counts. Response estimates use a
separate chip-EV continuation model, not knowledge of future rival actions.
"""
from functools import lru_cache

import numpy as np


_DEALERS = ('bust', '17', '18', '19', '20', '21')
_MOVES = ('stand', 'hit', 'double', 'surrender')
_CASH = ('loss', 'push', 'win', 'double_loss', 'double_win', 'surrender')
_COMPARE = ('levels', 'ties', 'duplicates', 'reply', 'quiet')
_VALUE = ('win', 'loss', 'edge', 'first', 'top2', 'levels', 'ties', 'reply', 'quiet')
_CONTEXT = (
    'valid eight seat cash cash_delta bid fraction unit odd can_double '
    'points soft safe dealer ace ten'
).split()
_TABLE = (
    'visible earlier later quiet surge matching near uncertain raised '
    'ahead level_count cash_ties lead cushion'
).split()
_SEAT = (
    'present known before after points soft natural bet odd terminal '
    'burst surrender double estimated_gap sigma quiet surge matching last power'
).split()
NAMES = (*_CONTEXT, *('dealer_'+d for d in _DEALERS), *('base_'+a for a in _MOVES),
         *_TABLE, *(f'seat{i}_{k}' for i in range(8) for k in _SEAT),
         *(f'd{d}_{v}_{k}' for d in _DEALERS for v in _CASH for k in _COMPARE),
         *(f'{a}_{k}' for a in _MOVES for k in _VALUE))
DIM = len(NAMES)


def _constants():
    """Analytic infinite-shoe probabilities conditional on no dealer natural.

    Stand, hit then cash-optimal hit/stand, and double. Each policy uses
    only the upcard, never the eventual shared dealer result. The outcomes
    are indexed by that result to preserve common-dealer correlation.
    """
    faces = [(f, (4 if f == 10 else 1)/13.) for f in range(1, 11)]
    dealer = np.zeros((11, 6))
    odds = np.zeros((11, 44, 3, 6, 3))
    outcomes = np.array([0, 17, 18, 19, 20, 21])
    stand = np.zeros((23, 6, 3))
    for t in range(4, 22):
        stand[t] = np.eye(3)[1+np.sign(t-outcomes)]
    stand[22, :, 0] = 1

    def add(t, soft, f):
        raw = t - 10*soft + f
        ace = raw <= 11 and (soft or f == 1)
        return min(22, raw + 10*ace), ace

    @lru_cache(None)
    def finish(t, soft):
        if t >= 17:
            return np.eye(6)[0 if t > 21 else t-16]
        return sum(p*finish(*add(t, soft, f)) for f, p in faces)

    for up in range(1, 11):
        first = add(0, False, up)
        dealer[up] = sum(p*finish(*add(*first, f)) for f, p in faces if up*f != 10 or up not in (1, 10))
        dealer[up] /= dealer[up].sum()

        @lru_cache(None)
        def best(t, soft):
            if t >= 21:
                return stand[t]
            hit = sum(p*best(*add(t, soft, f)) for f, p in faces)
            return hit if dealer[up] @ (hit-stand[t]) @ [-1., 0., 1.] > 1e-10 else stand[t]

        for t in range(4, 22):
            for soft in (False, True) if t >= 12 else (False,):
                row = odds[up, t+22*soft]
                row[0] = stand[t]
                row[1] = sum(p*best(*add(t, soft, f)) for f, p in faces)
                row[2] = sum(p*stand[add(t, soft, f)[0]] for f, p in faces)
        best.cache_clear()
    ev = (dealer[:, None, None, :] * (odds[..., 2]-odds[..., 0])).sum(3)
    ev[:, :, 2] *= 2.
    return tuple(x.astype(np.float32) for x in (dealer, odds, ev))


@lru_cache(maxsize=4)
def _tables(xp, device):
    if xp is np:
        return _constants()
    return tuple(xp.as_tensor(x, device=device) for x in _tables(np, None))


def encode(n, frame, ledger, tape, cash, xp):
    """One pre-action frame [B,100], own pre-quote ledger [B,48], public
    openings [B,99,8] and own chips [B]. Ineligible frames return all zero.
    """
    b = cash.shape[0]
    if (n not in (6, 8) or frame.shape != (b, 100) or ledger.shape != (b, 48)
            or tape.shape != (b, 99, 8) or cash.shape != (b,)):
        raise ValueError('Need one final frame, one observer and 99 completed openings')

    def cast(x, dtype=xp.float32):
        return x.astype(dtype, copy=False) if xp is np else x.to(dtype=dtype)

    def sat(x, scale=40.):
        return x / (xp.abs(x) + scale)

    def stack(items, dim):
        return xp.stack(tuple(cast(x) for x in items), dim)

    def count(mask):
        return mask.sum(1, dtype=xp.float32)/7.

    def unique(scores, ok):
        # Equal terminal levels occupy a single place. Only the first
        # eligible absolute seat at a given level is its representative.
        same = scores[..., :, None] == scores[..., None, :]
        earlier = ids[None, :] < ids[:, None]
        return ok & ~xp.any(same & earlier & ok[..., None, :], -1)

    device = None if xp is np else cash.device
    dealers, odds, ev = _tables(xp, device)
    ids = np.arange(8) if xp is np else xp.arange(8, device=device)
    f = cast(frame)
    c = cast(cash)
    original, points, soft, stake = (f[:, j] for j in (1, 2, 3, 4))
    up, me = cast(f[:, 6], xp.int64), f[:, 7]
    valid = (f[:, 0] > 0) & (stake > 0) & (points < 21) & (c > 0)
    legal = (f[:, 5] > 0) & (2*stake <= c)
    one = xp.ones_like(c)
    mass = dealers[up]
    rows = f[:, 20:].reshape(b, 8, 10)
    present = (rows[:, :, 0] > 0) & (ids != me[:, None]) & (ids < n)
    before = present & (ids < me[:, None])
    after = present & ~before
    score, ace, natural, bid = (rows[:, :, j] for j in (3, 4, 5, 6))
    status = xp.where(before, rows[:, :, 7], 0.)
    actual = xp.where(before & (status > 0), rows[:, :, 8], score)
    doubled = before & (rows[:, :, 9] > 0)
    flags = cast(ledger[:, 32:40], xp.int32)
    known = present & (bid > 0) & ((flags & 1) != 0)

    def seen(i):
        return xp.where(known, ledger[:, i:i+8], 0.)

    # An accepted double proves the initial stack covered both stakes.
    pay = bid * (1 + cast(doubled))
    level = xp.maximum(cast(xp.round(seen(0))), pay)
    gap = level - c[:, None]
    sigma = cast(xp.sqrt(xp.maximum(seen(8), xp.zeros_like(seen(8)))))
    rms = cast(xp.sqrt(xp.maximum(seen(16), xp.zeros_like(seen(16)))))
    quiet = present & xp.all(tape[:, :92] == 1, 1)
    past = tape[:, 92:]
    mine = xp.amax(xp.where((ids == me[:, None])[:, None, :], past, 0), 2)
    matching = quiet & xp.all(past == mine[:, :, None], 1)
    surge = quiet & (xp.amax(past, 1) >= 80)
    higher = known & (gap > 0)
    below = known & ~higher
    top = xp.amax(xp.where(known, gap, -1.e10), 1)
    floor = xp.amax(xp.where(below, gap, -1.e10), 1)
    ctx = stack((
        valid, one*(n == 8), me/7., sat(c, 1000.), sat(c-1000., 100.), sat(stake),
        stake/xp.maximum(c, one), stake == 1, stake % 2, legal,
        points/21., soft, (points <= 11) | (soft > 0), f[:, 6]/10., up == 1, up == 10,
        *(mass[:, j] for j in range(6)), *(original == k for k in range(9, 13)),
        count(known), count(before), count(after), count(quiet), count(surge),
        count(matching), count(known & (xp.abs(gap) <= stake[:, None])),
        count(known & (sigma > 0) & (xp.abs(gap) <= sigma)), count(known & ((flags & 2) > 0)),
        count(higher), count(unique(level, known) & higher), count(known & (gap == 0)),
        xp.where(xp.any(known, 1), sat(top), 0.), xp.where(xp.any(below, 1), sat(-floor), 0.)
    ), 1)
    slots = stack((
        present, known, before, after, score/21., ace, natural, sat(bid), bid % 2,
        xp.where(before, actual/31., 0.), status == 2, status == 3, doubled,
        xp.where(known, sat(gap), 0.), sat(sigma, 15.), quiet, surge, matching, sat(cast(seen(24))), sat(rms)
    ), 2)
    slots = xp.where(present[:, :, None], slots, 0.).reshape(b, 160)

    # Exact public early results; baseline later players stand on opening.
    dealer_points = (np.asarray([0, 17, 18, 19, 20, 21], np.float32) if xp is np else
                     xp.where(ids[:6] == 0, 0, ids[:6]+16))
    result = xp.sign(actual[:, None, :] - dealer_points[None, :, None])
    result = xp.where((status == 2)[:, None, :], -1., result)
    delta = result * pay[:, None, :]
    delta = xp.where((status == 3)[:, None, :], -(bid//2)[:, None, :], delta)
    delta = xp.where((natural > 0)[:, None, :], ((3*bid)//2)[:, None, :], delta)
    rival = level[:, None, :] + delta
    endpoints = stack((c-stake, c, c+stake, c-2*stake, c+2*stake, c-stake//2), 1)
    greater = (rival[:, :, None, :] > endpoints[:, None, :, None]) & known[:, None, None, :]
    distinct = unique(rival, known[:, None, :])
    levels = (greater & distinct[:, :, None, :]).sum(3, dtype=xp.float32)
    extra = greater.sum(3, dtype=xp.float32) - levels
    equal = rival[:, :, None, :] == endpoints[:, None, :, None]
    ties = (equal & known[:, None, None, :]).sum(3, dtype=xp.float32)

    # Alternative: later seats choose a cash-optimal action on their public
    # opening. Integrate each seat's conditional result per shared dealer,
    # yielding expected counts (not independent-game dense probabilities).
    state = cast(score + 22*ace, xp.int64)
    value = ev[up[:, None], state]
    cont = xp.maximum(value[:, :, 0], value[:, :, 1])
    db = (2*bid <= level) & (value[:, :, 2] > cont + 1.e-7)
    quit_ = -(bid//2) > bid*xp.where(db, value[:, :, 2], cont) + 1.e-6
    move = xp.where(db, 2, cast(value[:, :, 1] > value[:, :, 0]+1.e-7, xp.int64))
    rates = odds[up[:, None], state, move]
    later = after & known & (natural == 0)
    keep = xp.where(quit_, level-bid//2, level)
    risk = xp.where(quit_, 0., bid * (1.+cast(db)))
    reply = cast(greater & ~later[:, None, None, :])
    for j in range(3):
        above = ((keep+(j-1)*risk)[:, None, :] > endpoints[:, :, None]) & later[:, None, :]
        reply += cast(above[:, None, :, :]) * rates[:, :, :, j].swapaxes(1, 2)[:, :, None, :]
    response = reply.sum(3)
    quiet_response = (reply * quiet[:, None, None, :]).sum(3)
    comparisons = stack((levels, ties, extra, response, quiet_response), 3)/7.

    # Evaluate each own first action against the same dealer branches.
    own = odds[up, cast(points + soft*22, xp.int64)]
    zero = xp.zeros_like(mass)
    stand, hit, double = (own[:, j] for j in range(3))

    def ordinary(p):
        return xp.stack((p[:, :, 0], p[:, :, 1], p[:, :, 2], zero, zero, zero), 2)

    twice = xp.stack((zero, double[:, :, 1], zero, double[:, :, 0], double[:, :, 2], zero), 2)
    giveup = xp.stack((zero, zero, zero, zero, zero, xp.ones_like(mass)), 2)
    weights = xp.stack((ordinary(stand), ordinary(hit), twice*legal[:, None, None], giveup), 1)
    weights = weights * mass[:, None, :, None]
    net = (endpoints-c[:, None])/(2*xp.maximum(stake, one)[:, None])
    shared = stack((levels == 0, levels <= 1, levels/7., ties/7., response/7., quiet_response/7.), 3)
    # [B,4,36] times [B,36,6] stays compact even with large training batches.
    total = weights.reshape(b, 4, 36) @ shared.reshape(b, 36, 6)
    chips = weights.sum(2) @ stack((net > 0, net < 0, net), 2)
    join = np.concatenate if xp is np else xp.cat
    values = join((chips, total), 2).reshape(b, 36)
    all_x = join((ctx, slots, comparisons.reshape(b, 180), values), 1)
    return xp.where(valid[:, None], xp.clip(all_x, -1., 1.), 0.)
