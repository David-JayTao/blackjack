"""After the opening, check whether the accepted stake puts multiple places at risk."""
from math import sqrt
from . import base, cardplay, outcomes, qh_play


def first(a, obs, native, limit, shock):
    t, b, c = a.t, a.b, a.cash
    if (t not in (97, 98, 99) or b <= 0 or a.hand[0] == 21
            or (t >= 98 and b >= max(150, .18*c))):
        return qh_play.first(a, obs, native, limit, shock)

    # Include both possible outcomes of exposed wagers. Ignore isolated or
    # very uncertain crossovers; a mere change of betting style is insufficient.
    allowed = 2*b <= min(limit,c-(2*(100-t)+1))
    reach = 2*b if allowed else b
    close = 0
    for seat, (_, amount) in a.prev.items():
        if amount <= 0:
            continue
        est = a.est[seat]
        if abs(est.mu-c) <= reach+2*amount:
            if sqrt(max(0., est.var)) > max(2, .25*b):
                return qh_play.first(a, obs, native, limit, shock)
            close += 1
    if close < 2:
        return qh_play.first(a, obs, native, limit, shock)

    # Condition on one shared dealer. Identical balances count as one tier.
    levels = {0, b, -b, 2*b, -2*b, -(b//2)}
    costs, uncertainty = outcomes._rank_cost(a, obs, {c+x for x in levels})
    dealer = base.distribution(a.up)
    span = sum(p*(lo-hi) for p,lo,hi in zip(dealer,costs[c-reach],costs[c+reach]))
    if span < 1.5:
        return qh_play.first(a, obs, native, limit, shock)

    # Retain chip value for the remaining hands, particularly when committing
    # a large share of our stack. These are planning weights, not fit odds.
    carry = .12*(101-t) + b/max(1,c)
    values = {}
    for x in levels:
        penalty = .01*uncertainty if abs(x)==2*b else 0.
        values[x] = tuple(carry*x/b - risk - penalty for risk in costs[c+x])
    return qh_play._solve(a, allowed, 'CloseRank', cardplay._PRIOR, dealer, values)
