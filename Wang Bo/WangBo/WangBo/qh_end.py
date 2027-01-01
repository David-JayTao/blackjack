"""Read-only last-hand arbitration on a completed public ledger."""
from math import ceil, sqrt


def choose(a, quotes, weigh, shock):
    """Return wager, card controller, total exposure ceiling and wager source.

    The incumbent is Quint's decision. Switch only for a common-dealer
    improvement across both small and repeated opposing bets. None of these
    projections observes the other players' current bids.
    """
    c = int(a.cash)
    rivals = [a.est[i] for i, (_, b) in a.prev.items()
              if b > 0 and (a.est[i].mu > 0 or a.est[i].var > 0)]
    if c <= 1 or not rivals:
        return 1, 'Cloud', 1, 'Unit'
    # At most a natural on an all-in bet, even if a Double is available.
    if all(e.var == 0 and int(2.5 * e.mu) <= c - 1 for e in rivals):
        return 1, 'Cloud', 1, 'Hold'
    if any(sqrt(max(0, e.var)) >= max(3, .008*c)
           and abs(e.mu-c) <= max(.45*c, 3*e.last) for e in rivals):
        return int(quotes['Cloud']), 'Cloud', c, 'Cloud'
    # A normal endgame raise also trips the style detector. With a clear
    # lead keep the option to protect it, but never increase risk on a jump.
    if shock and any(e.mu+e.last+2*sqrt(max(0,e.var)) >= c for e in rivals):
        return int(quotes['Cloud']), 'Cloud', c, 'Cloud'

    tight = sum(abs(c-e.mu) <= max(30, 2*e.last) for e in rivals)
    near = sum(0 < e.mu-c <= max(20, .20*c) and e.last <= 8 for e in rivals)
    native = 'Accord' if not shock and (tight >= 2 or near >= 2) else 'Cloud'
    price = int(quotes[native])
    owner = source = native
    balances = [max(1, ceil(e.mu+.4*sqrt(max(0, e.var)))) for e in rivals]
    repeated = [min(b, max(1, int(e.last))) for b, e in zip(balances, rivals)]
    # Ties count as one occupied level, and do not beat our own equal stack.
    win = [{b+1 for b in balances}, {b+s for b, s in zip(balances, repeated)}]
    lose = [{b-1 for b in balances}, {b-s for b, s in zip(balances, repeated)}]

    def ahead(levels, chips):
        return tuple(sum(x > chips for x in row) for row in levels)

    def profile(bid):
        # Also check losing against opponents who won or stayed flat.
        return ahead(win, c+bid) + ahead(lose+win+[set(balances)], c-bid)

    best = profile(price)
    for name, bid in (('Weigh', weigh), ('Accord', quotes['Accord']),
                      ('Cloud', quotes['Cloud'])):
        bid = int(bid)
        if bid == price or (shock and (name != 'Weigh' or bid > price)):
            continue
        test = profile(bid)
        # Don't chase a marginal improvement in a distant lower tier.
        if max(test[:2]) > 1 or not all(x <= y for x, y in zip(test, best)):
            continue
        if test != best:
            price, source, best = bid, name, test
            owner = 'Accord' if name == 'Accord' else 'Cloud'

    # If a plain win already reaches first/second and doubling would expose
    # a protected place without improving either win scenario, block Double.
    limit = c
    if (2*price <= c and max(best[:2]) <= 1
            and ahead(win, c+2*price) == best[:2]
            and ahead(lose, c-2*price) != best[2:4]):
        limit = price
    return price, owner, limit, source
