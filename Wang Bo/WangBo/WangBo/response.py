"""Nine early wagering policies using only completed public observations."""
import numpy as np


ARMS = ('base', 'signal', 'confirmed', 'response', 'odd',
        'cluster', 'fade', 'late', 'adapt')


def propose(t, cash, seat, ledger, tape, counts, tells, xp):
    """Return nine int32 prices per state before opening 12 through 92.

    tells counts observed unit first actions, deviations from the expected
    action *under the actual prior pressure*, stand opportunities and stands.
    An unobserved decision provides no evidence in either direction.
    """
    b = cash.shape[0]
    if (not isinstance(t, (int, np.integer)) or not 12 <= t <= 92 or
            cash.shape != (b,) or seat.shape != (b,) or ledger.shape != (b, 48)
            or tape.shape != (b, t-1, 8) or counts.shape != (b, 10)
            or tells.shape != (b, 8, 4)):
        raise ValueError('Expected completed openings, public counts and four action counts per seat')

    def integer(x):
        return x.astype(np.int32, copy=False) if xp is np else x.to(dtype=xp.int32)

    def total(x):
        return x.sum(1, dtype=xp.int32)

    def highest(mask, x):
        return xp.amax(xp.where(mask, x, 0), 1)

    c = integer(cash)
    one = xp.ones_like(c)
    ids = np.arange(8) if xp is np else xp.arange(8, device=c.device)
    own = ids == seat[:, None]
    last, prev, third, fourth = (integer(tape[:, -j]) for j in (1, 2, 3, 4))
    live = ~own & (last > 0)
    valid = live & ((integer(ledger[:, 32:40]) & 1) != 0) & xp.isfinite(ledger[:, :8])
    chips = integer(xp.round(xp.where(valid, ledger[:, :8], 0.)))
    gap = chips - c[:, None]
    peak = xp.amax(tape, 1)
    unit = (peak == 1) & (xp.amin(tape, 1) == 1)
    quiet = xp.all(~live | unit, 1)
    near = valid & unit & (xp.abs(gap) <= 36)
    rested = xp.any(own & (last == 1) & (prev == 1), 1)
    unused = xp.any(own & unit, 1)
    visible = seat < 6

    seen, diff, opp, stands = (integer(tells[:, :, i]) for i in range(4))
    reliable = (valid & (seen > 0) & (seen < t) & (diff >= 0) & (diff <= seen)
                & (opp <= seen) & (stands >= 0) & (stands <= opp))
    different = reliable & (diff > 0)
    repeated = different & near & (seen >= 5) & (diff >= 2) & (14*diff >= seen)
    support = total(repeated) >= 2
    # The acting seat must be in the first six to expect this particular
    # response. A preceding five from a different seat is also evidence.
    tested = reliable & near & (opp > 0)
    responds = xp.any(tested & (3*stands >= 2*opp), 1)
    untested = ~xp.any(tested, 1)
    probe = unused & untested

    # Same composition and affordability screens as the Pace five-chip bid.
    ok = (counts >= 0) & (counts <= 96)
    q = integer(xp.round(xp.where(ok, counts, 0.) * 8))
    rem = total(q)
    raw = (9*(q[:, 0]+q[:, 9]) + 4*(q[:, 8]-q[:, 6]) - 6*q[:, 1]
           - 8*q[:, 2] - 10*q[:, 3] - 13*q[:, 4] - 7*q[:, 5])
    score = 13*raw - rem
    plausible = (xp.all(ok, 1) & (xp.amax(q[:, :9], 1) <= 192)
                 & (rem >= 200) & (rem <= 2496))
    ready = (plausible & rested & (score >= 0) & (total(near) >= 2)
             & (total(different) >= 2))
    favorable = (score >= 5*rem) & (q[:, 0]*17 >= rem)

    def post(mask, amount, floor=945):
        return xp.where(ready & mask & (amount >= 3) & (c-2*amount >= floor), amount, one)

    # 1. Recover Pace's repeated signal only on a quiet, heterogeneous table.
    # 2. Require two nearby repeated deviations and an observable seat.
    # 3. Trial once, then continue only after actual stands in eligible spots.
    five, three = 5*one, 3*one
    signal = post(quiet, five)
    confirmed = post(quiet & visible & support, five)
    response = post(quiet & visible & (probe | responds), five)

    # 4. Three does not fire the five-chip trigger. It can tie a two-chip
    # deficit on a shared win and costs just one chip on surrender.
    target = different & near
    cheap = xp.any(target & (gap >= 0) & (gap <= 2), 1)
    odd = post(quiet & cheap, three, 935)

    # 5. Allow at most one former small bettor. Tie the highest attainable
    # unit target without losing an existing strict lead on a shared loss.
    moved = live & ~unit
    calm = (total(moved) <= 1) & xp.all(~moved | ((peak <= 4) & (last == 1) & (prev == 1)), 1)
    room = c - highest(valid & (gap < 0), chips-1)
    need = gap+1
    reachable = target & (gap >= 2) & (need <= 11) & (need <= room[:, None])
    cluster = post(calm & (favorable | (total(reachable) >= 2)), highest(reachable, need), 930)

    # 6. Probe, then watch for a modest raise after our five, followed by
    # two unit bets. A response is a hypothesis, not a claim of causality.
    after_five = xp.any(own & (fourth == 5), 1)
    cooled = (different & (fourth == 1) & (third >= 2) & (third <= 12)
              & (last == 1) & (prev == 1) & (gap >= 2) & (gap <= 8))
    retreat = after_five & (total(moved) == 1) & (highest(live, peak) <= 12)
    fade = post(visible & ((quiet & probe) | retreat),
                xp.where(quiet, five, highest(cooled, need)))

    # 7. Save variance for the stretch before hand 93. Tie the nearest
    # distinct higher level, ignoring unreachable leaders.
    late = one
    if t >= 74:
        limit = xp.where(favorable, 15*one, 7*one)
        close = target & (gap > 0) & (need <= limit[:, None])
        nearest = xp.amin(xp.where(close, need, 100), 1)
        late = post(quiet & (nearest <= limit), xp.maximum(three, nearest), 920)

    # 8. Use the five only for a supported trial or demonstrated exposure.
    # Switch to a cheap tie when nobody responds. Near the end exploit a
    # reachable cluster only if the public shoe screen also favors it.
    pressure = visible & (responds | (probe & support))
    small = xp.where(pressure, five, xp.where(cheap, three, one))
    adapt = post(calm, small)
    if t >= 74:
        adapt = xp.where(favorable & (cluster > adapt), cluster, adapt)
    return integer(xp.stack((one, signal, confirmed, response, odd,
                             cluster, fade, late, adapt), 1))
