"""Per-opponent public observations at the start of hand 100.

Rows use absolute seat order. No current bids, dealt cards, actual
opponent balances, policy labels or player identifiers enter this view.
"""
import numpy as np


NAMES = tuple((
    'gap_k last_k mu_k cash_k seat acts_later outer seats_after '
    'gap fine_gap sigma confidence uncertain rms last_share jump '
    'to_top next_up cushion above levels_above levels_below ties bottom_two '
    'top_two hero_bottom_two shared_win shared_loss double_up double_down pivotal_win pivotal_loss '
    'first92_unit all_unit launch sustained retreat early_peak early_changes early_mean '
    'unit_rate large_rate change_rate surge_rate late_rate late_large late_peak trend '
    'b93 b94 b95 b96 b97 b98 b99 '
    'sync follow followed_by copy_us sync_us raise_after peak_share recent_match unprompted'
).split())
DIM = len(NAMES)


def encode(cash, seat, ledger, tape, xp):
    """Return float32[B,8,64] and bool[B,8] for NumPy or torch.

    The first four columns are linear chip values in thousands, unclipped.
    The remaining columns lie in [-1,1]. Presence requires an accepted
    opening on 99 and the low bit of the observer's presence flag.
    """
    b = cash.shape[0]
    if (cash.shape != (b,) or seat.shape != (b,) or ledger.shape != (b, 48)
            or tape.shape != (b, 99, 8)):
        raise ValueError('Expected one observer and 99 completed public openings')

    def cast(v, dtype=xp.float32):
        return v.astype(dtype, copy=False) if xp is np else v.to(dtype=dtype)

    def total(v, axis=1):
        return xp.sum(v, axis, dtype=xp.float32)

    def sat(v, scale=40.):
        v = cast(v)
        return v / (xp.abs(v) + scale)

    def ratio(x, y):
        y = cast(y)
        return cast(x) / xp.maximum(y, xp.ones_like(y))

    ids = np.arange(8) if xp is np else xp.arange(8, device=cash.device)
    own = ids[None, :] == seat[:, None]
    flags = cast(ledger[:, 32:40], xp.int32)
    live = ~own & (tape[:, -1] > 0) & ((flags & 1) != 0)
    valid = live | own
    earlier = ids[None, :] < ids[:, None]
    different = ids[None, :] != ids[:, None]
    # Subtract before narrowing. Otherwise a near tie can become an exact
    # tie just from rounding an estimate near 1,000 to float32.
    raw = xp.where(live, ledger[:, :8], 0.)
    delta = cast(raw - cast(cash, xp.float64)[:, None])
    mu = cast(raw)
    zero = xp.zeros_like(mu)
    c = cast(cash)[:, None] + zero
    variance = cast(xp.where(live, ledger[:, 8:16], 0.))
    power = cast(xp.where(live, ledger[:, 16:24], 0.))
    sd = xp.sqrt(xp.maximum(variance, zero))
    rms = xp.sqrt(xp.maximum(power, zero))
    last = cast(tape[:, -1])
    values = [
        delta/1000., last/1000., mu/1000., c/1000.,
        cast(ids)[None, :]/7. + zero, ids[None, :] > seat[:, None],
        (ids[None, :] >= 6) & live, total(valid[:, None, :] & earlier.T, 2)/7.,
        sat(delta), sat(delta, 3.), sat(sd, 16.), sat(delta, 1.+sd),
        (sd > 0) & (xp.abs(delta) <= sd), sat(rms),
        xp.minimum(ratio(last, mu), xp.ones_like(last)), (flags & 2) != 0,
    ]

    # Dense places count distinct chip levels, including the observer.
    # The original table size fixes the bottom-two cutoff after departures.
    n = total(tape[:, 0] > 0)[:, None]
    level = xp.where(own, c, xp.maximum(zero, cast(xp.round(raw))))

    def distinct(x, present):
        same = (x[:, :, None] == x[:, None, :]) & present[:, None, :]
        return present & ~xp.any(same & earlier, 2), xp.any(same & different, 2)

    unique, _ = distinct(level, valid)
    distance = level[:, None, :] - level[:, :, None]
    higher = valid[:, None, :] & (distance > 0)
    lower = valid[:, None, :] & (distance < 0)
    above = total(higher & unique[:, None, :], 2)
    below = total(lower & unique[:, None, :], 2)
    peers = total(valid[:, None, :] & different & (distance == 0), 2)

    def nearest(mask, gap):
        v = xp.amin(xp.where(mask, gap, 1.e15), 2)
        return xp.where(xp.any(mask, 2), v, 0.)

    hero_rank = total(unique & (level > c))[:, None]
    stake = xp.minimum(level, last)
    twice = xp.minimum(level, 2*last)
    win, loss = level + stake, level - stake

    def pivotal(x, us):
        # Unit quote for us, repeat for them, common direction of settlement.
        # A unique score is pivotal if removing it moves us out of the bottom
        # two. Shares of tied scores must not each claim a place.
        first, tied = distinct(x, live)
        passed = first & (x > us)
        return passed & ~tied & (total(passed)[:, None] == n-2)

    values.extend((
        sat(xp.amax(level, 1)[:, None]-level), sat(nearest(higher, distance), 16.),
        sat(nearest(lower, -distance), 16.), total(higher, 2)/7.,
        above/7., below/7., peers/7., above >= n-2,
        above < 2, live & (hero_rank >= n-2), sat(win-c-1), sat(loss-c+1),
        sat(level+twice-c-1), sat(level-twice-c+1),
        pivotal(win, c+1), pivotal(loss, c-1),
    ))

    # Full history is reduced per seat. Only the short recent window needs
    # pairwise comparisons. Include the 92 -> 93 transition in launch timing.
    prev, curr = tape[:, :-1], tape[:, 1:]
    changed = (prev > 0) & (curr > 0) & (curr != prev)
    early, late = tape[:, :92], tape[:, 92:]
    early_quiet = xp.all(early == 1, 1)
    late_peak = xp.amax(late, 1)
    values.extend((
        early_quiet, early_quiet & (late_peak == 1),
        early_quiet & (late_peak >= 5), xp.all(tape[:, -8:] >= 80, 1),
        (late_peak >= 5) & (last == 1), sat(xp.amax(early, 1)),
        total(changed[:, :91])/91., sat(total(early)/92.),
        total(tape == 1)/99., total(tape >= 80)/99., total(changed)/98.,
        total((prev == 1) & (curr >= 5))/98.,
        total(late >= 5)/7., total(late >= 80)/7., sat(late_peak),
        sat(last-cast(tape[:, -2]), 16.),
    ))
    values.extend(sat(late[:, j]-1, 25.) for j in range(7))

    # A match requires an actual change to a nontrivial price. Use only
    # completed openings. A match one hand later is directional evidence,
    # never a claim that either seat saw a simultaneous bid.
    events = xp.where(changed[:, -21:] & (curr[:, -21:] >= 5)
                      & valid[:, None, :], curr[:, -21:], 0)
    now, prior = events[:, 1:], events[:, :-1]
    target = now[:, :, :, None]
    pair = live[:, :, None] & live[:, None, :] & different
    sync = (target == now[:, :, None, :]) & (target > 0)
    lag = (target == prior[:, :, None, :]) & (target > 0)
    followed = lag & pair[:, None]
    opportunities = total(now > 0)
    starts = (now > 0) & (prev[:, -20:] == 1)
    triggered = xp.any((prior[:, :, None, :] > 0) & different, 3)
    matching = xp.all(late[:, :, :, None] == late[:, :, None, :], 1)
    values.extend((
        ratio(total(xp.any(sync & pair[:, None], 3)), opportunities),
        ratio(total(xp.any(followed, 3)), opportunities),
        ratio(total(xp.any(followed, 2)), total(prior > 0)),
        ratio(total(xp.any(lag & own[:, None, None, :], 3)), opportunities),
        ratio(total(xp.any(sync & own[:, None, None, :], 3)), opportunities),
        ratio(total(starts & triggered), total(starts)),
        ratio(late_peak, total(xp.where(live, late_peak, 0))[:, None]),
        xp.any(pair & matching, 2) & (late_peak >= 5),
        total(starts & ~triggered)/20.,
    ))
    f = xp.stack(tuple(cast(v) for v in values), 2)
    return xp.where(live[:, :, None], f, 0.), live
