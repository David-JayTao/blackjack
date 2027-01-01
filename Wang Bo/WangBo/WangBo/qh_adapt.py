"""Small departures from Cloud based solely on completed public openings."""
from math import sqrt


def _changed(prices):
    # Preserve a one-hand spike for the next two decisions. Compare a settled
    # new level with the preceding six hands, then let the window roll past it.
    if len(prices) < 6:
        return False
    previous = sorted(prices[-9:-3])
    baseline = previous[len(previous)//2]
    recent = prices[-3:]
    if max(recent[-2:]) >= max(18, 3*baseline):
        return True
    current = sorted(recent)[1]
    return abs(current-baseline) >= 5 and max(current, baseline) >= 4*min(current, baseline)


def _matches(own, peer):
    # Unit bets and a constant fixed stake give little identifying evidence.
    active = [(x, y) for x, y in zip(own, peer) if x > 1 or y > 1]
    same = [x for x, y in active if x == y]
    return (len(same) >= 3 and len(set(same)) >= 2 and 4*len(same) >= 3*len(active)
            and any(x == y and x > 1 for x, y in zip(own[-5:], peer[-5:])))


def _alternative(a, wagers, matched, base):
    # Keep the last-hand controller and all material wagers intact. Restrict
    # the amount at risk even if the small bet is subsequently doubled.
    floor = 930 if a.t <= 92 else 2*(100-a.t)+1
    cap = min(9, base+4, a.cash//24, (a.cash-floor)//2)
    if not 1 <= base <= 9 or cap < 1:
        return 0
    rows = []
    for seat, last in wagers.items():
        est = a.est[seat]
        gap = est.mu-a.cash
        sigma = sqrt(max(0., est.var))
        if sigma > 1 and abs(gap) <= 20+last+2*sigma:
            return 0
        rows.append((seat, round(gap), last))

    # Test both observable persistence and a mirrored Cloud bid. Compare
    # distinct superior balances (the judge awards ties the same place).
    # Stress losing to a winner as well as taking a doubled loss.
    scenarios = []
    for follow in (False, True):
        for own, other in ((1, 1), (-1, -1), (-1, 1), (-2, 1)):
            levels = {i: gap+other*(base if follow and i in matched else last)
                      for i, gap, last in rows}
            higher = {v for v in levels.values() if v > own*base}
            targets = [levels[i] for i in matched if levels[i] > own*base]
            scenarios.append((own, other, higher, targets, set(levels.values())))

    for bid in range(1, cap+1, 2):
        if bid == base:
            continue
        # A departure must protect every stressed scenario and improve a
        # common outcome against an actual matching seat under both forecasts.
        gained = 0
        for us, them, higher, targets, levels in scenarios:
            count = sum(v > us*bid for v in levels)
            if count > len(higher):
                break
            if us == them and count < len(higher) and any(v <= us*bid for v in targets):
                gained += 1
        else:
            if gained >= 2:
                return bid
    return 0


def analyze(a, quotes):
    """Return recent regime change, nearby matching play, and optional bid."""
    if a.t < 7 or not a.prev:
        return False, False, 0
    history = a._tape[0, max(0, a.t-13):a.t-1, :6]
    own = history[:, a.pos].tolist()
    wagers = {}
    matched = set()
    shock = False
    for seat, (_, last) in a.prev.items():
        if not last or seat == a.pos:
            continue
        peer = history[:, seat].tolist()
        if peer[-1] != last or min(peer) <= 0:
            return False, False, 0
        wagers[seat] = last
        shock |= _changed(peer)
        if abs(a.est[seat].mu-a.cash) <= 12 and _matches(own, peer):
            matched.add(seat)
    if shock or not matched or not 65 <= a.t <= 99:
        return shock, bool(matched), 0
    return False, True, _alternative(a, wagers, matched, int(quotes['Cloud']))
