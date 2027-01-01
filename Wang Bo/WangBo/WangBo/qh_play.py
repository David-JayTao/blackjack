"""Select a hand policy once, after seeing the accepted stake and public plays."""
from types import SimpleNamespace

from . import base, cardplay, outcomes


def _solve(a, allowed, label, draw, dealer, values, bonus=0.):
    # _decide installs its follow-up policy on the object it receives. Never
    # overwrite Cloud's own continuation or feed it a second observation.
    plan = SimpleNamespace(hand=a.hand, b=a.b, cash=a.cash if allowed else a.b, t=a.t)
    action = cardplay._decide(plan, draw, dealer, values, bonus)
    return action, getattr(plan, 'end', None), label


def _exposure(a, history):
    # Merit filters trivial stakes. A settled bust, surrender or natural does
    # not reveal anything about that opponent's result through the dealer.
    threshold = 28 if a.t < 80 else 12 if a.t < 93 else 5
    for i, (pair, stake) in a.prev.items():
        if stake >= threshold and abs(a.est[i].mu - a.cash) <= max(100, 4*stake):
            payouts = base.deltas(pair, stake, history.get(i, ()))[:6]
            if min(payouts) != max(payouts):
                return True
    return False


def _count(a, history):
    # Tells no longer records the opening from hand 92 onward. Use the
    # composition adjustment only on a substantial departure from the prior.
    if a.t >= 92:
        return None
    counts = a._counts.counts
    total = sum(counts)
    if total < 20 or sum(abs(n - total*p) for n, p in zip(counts, cardplay._PRIOR)) < .20*total:
        return None
    return cardplay._shoe(a, history)


def first(a, obs, native, limit, shock):
    """Return first action, optional hand-to-action map and decision source."""
    b, c, t = a.b, a.cash, a.t
    allowed = 2*b <= min(c, limit)
    blocked = native == 'Double' and not allowed
    if a.hand[0] == 21:
        return 'Continue', {a.hand: 'Stand'}, 'Natural'
    levels = {0, -b, b, -2*b, 2*b, -(b//2)}
    if (t in (98, 99) and b >= max(150, .18*c)) or (t == 100 and blocked):
        # Swerve's shared-dealer costs value tied positions as one rank.
        # Before the final hand retain some value for the remaining chips.
        # No counterfactual stake is recorded in the player's ledger.
        cost, uncertainty = outcomes._rank_cost(a, obs, {c+x for x in levels})
        carry = (100-t)*.10
        values = {x: tuple(carry*x/b - v for v in cost[c+x]) for x in levels}
        # Discount the irreversible double when public balances are noisy.
        for x in (-2*b, 2*b):
            values[x] = tuple(v-.003*uncertainty for v in values[x])
        return _solve(a, allowed, 'Swerve', cardplay._PRIOR, base.distribution(a.up), values)

    chips = {x: (x,)*6 for x in levels}
    if t < 100 and 1 <= b <= 5:
        history = obs['history']
        informative = a.observe and _exposure(a, history)
        tight = (not shock and t >= 85 and not a.observe and
                 sum(stake > 0 and abs(a.est[i].mu-c) <= 2*b+1 and a.est[i].var <= 16
                     for i, (_, stake) in a.prev.items()) >= 2)
        if informative or tight:
            dealer = base.distribution(a.up)
            values, bonus = cardplay._balance(a, history, dealer, levels)
            return _solve(a, allowed, 'Balance', cardplay._PRIOR, dealer, values, bonus)
        estimate = _count(a, history)
        if estimate is not None:
            return _solve(a, allowed, 'Count', *estimate, chips)
        if a.observe:
            return _solve(a, allowed, 'Merit', cardplay._PRIOR, base.distribution(a.up), chips)
    if blocked:
        return _solve(a, False, 'Reserve', cardplay._PRIOR, base.distribution(a.up), chips)
    return native, None, 'Native'
