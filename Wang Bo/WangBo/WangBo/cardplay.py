"""Small-stake hand decisions. The unmodified final-hand controller takes priority."""
from functools import lru_cache
from math import isfinite, sqrt, tanh
from . import base


_PRIOR = tuple(w / 13 for _, w in base.CARDS)
_TRANSIENT = (tuple((t, False) for t in range(4, 11))
              + tuple((t, True) for t in range(12, 17))
              + tuple((t, False) for t in range(11, 17)))


@lru_cache(maxsize=80)
def _next(total, soft):
    return tuple(base.add(total, soft, f) for f, _ in base.CARDS)


def _shoe(a, history):
    """Known opening cards have already been removed. Subtract only public draws."""
    counts = [float(x) for x in a._counts.counts]
    if (len(counts) != 10 or any(not isfinite(x) or x < -1 or x > w*24
                                 for x, (_, w) in zip(counts, base.CARDS))):
        return None
    for q in range(a.pos):
        for move, value in history.get(q, ()):
            if move in ('Hit', 'Double'):
                counts[base.face(value)-1] -= 1
    if sum(counts) < 20:
        return None
    # Shrink noisy fractional estimates toward one 13-card prior.
    counts = [max(0., v)+w for v, (_, w) in zip(counts, base.CARDS)]
    hole = counts.copy()
    if a.up == 1:
        hole[9] = 0.
    elif a.up == 10:
        hole[0] = 0.
    mass = sum(hole)
    hole = [v/mass for v in hole]
    # With-replacement approximation after reserving the expected hole card.
    left = sum(counts)-1
    draw = tuple((v-h)/left for v,h in zip(counts,hole))
    states = {}
    for hand, p in zip(_next(*base.add(0, False, a.up)), hole):
        states[hand] = states.get(hand, 0.) + p
    # A hard total below 11 can become soft. A soft total can demote only
    # to 12 or above. This order therefore processes each transient state once.
    for hand in _TRANSIENT:
        mass = states.pop(hand, 0.)
        if mass:
            for child, p in zip(_next(*hand), draw):
                states[child] = states.get(child, 0.) + mass*p
    dealer = [0.]*6
    for (points, _), mass in states.items():
        dealer[0 if points > 21 else points-16] += mass
    return draw, tuple(dealer)


def _balance(a, history, dealer, levels):
    """Smooth relative chip changes under a shared dealer. Later seats approximate Stand."""
    left = 100-a.t
    weight = min(.3, 2.5/(left+1))
    value = {x: [float(x)]*6 for x in levels}
    exposure = 0.
    for q, (cards, stake) in a.prev.items():
        if not stake:
            continue
        e = a.est[q]
        delta = base.deltas(cards, stake, history.get(q, ()))[:6]
        gaps = [e.mu-a.cash+x for x in delta]
        sd = sqrt(max(0., e.var))
        spread = sqrt(1+sd*sd + left*(1+min(9., e.power)))
        for j, gap in enumerate(gaps):
            ref = tanh((.5-gap)/spread)
            for x, row in value.items():
                row[j] += weight*spread*(tanh((x+.5-gap)/spread)-ref)
        if a.b == 1 and stake >= 5:
            # Expected error of choosing the wrong side of the current chip
            # gap without seeing the dealer. A fixed payout gives zero credit.
            positive = sum(p*max(g, 0.) for p,g in zip(dealer,gaps))
            negative = sum(p*max(-g, 0.) for p,g in zip(dealer,gaps))
            exposure += min(positive, negative) * stake/(stake+sd)
    # Heuristic information bonus in chip units, paid only on non-bust
    # hands for which the callback actually exposes the dealer cards.
    return value, min(.75, exposure/(8+sqrt(left)))


def _decide(a, draw, dealer, value, bonus):
    b = a.b
    finish = {}
    policy = {}
    scores = {}

    def stay(t, price):
        key = min(22, max(16, t)), price
        if key not in finish:
            if t > 21:
                score = sum(p*x for p,x in zip(dealer, value[-price]))
            else:
                score = bonus
                for j, p in enumerate(dealer):
                    delta = price if not j or t>16+j else 0 if t==16+j else -price
                    score += p*value[delta][j]
            finish[key] = score
        return finish[key]

    def play(hand):
        t, soft = hand
        if t > 21:
            return stay(t,b)
        if hand not in scores:
            hold = stay(t,b)
            hit = (sum(p*play(child) for child,p in zip(_next(t,soft),draw))
                   if t < 21 else float('-inf'))
            policy[hand] = 'Hit' if hit > hold+1.e-10 else 'Stand'
            scores[hand] = max(hold, hit)
        return scores[hand]

    best = play(a.hand)
    if a.cash-2*b >= 2*(100-a.t)+1:
        twice = sum(p*stay(child[0], 2*b) for child,p in zip(_next(*a.hand),draw))
        if twice > best+1.e-10:
            best = twice
            choice = 'Double'
        else:
            choice = 'Continue'
    else:
        choice = 'Continue'
    fold = sum(p*x for p,x in zip(dealer,value[-(b//2)]))
    if fold >= best-1.e-10:
        return 'Surrender'
    if choice == 'Continue':
        # The parent checks end[hand] before the observation heuristic in
        # act(), and clears the map on the next opening and on meta.
        a.end = policy
    return choice


def adjust(a, obs, native, kind):
    """Call after Tells.act. A new policy is installed only at first_act."""
    if (obs['stage'] != 'first_act' or a._size != 6 or not 1 <= a.t < 100
            or not 1 <= a.b <= min(5, a.cash) or a.hand[0] >= 21):
        return native
    levels = {0, -a.b, a.b, -2*a.b, 2*a.b, -(a.b//2)}
    if kind == 'Balance':
        if not a.observe and a.t < 80:
            return native
        dealer = base.distribution(a.up)
        value, bonus = _balance(a, obs['history'], dealer, levels)
        return _decide(a, _PRIOR, dealer, value, bonus)
    if kind == 'Count':
        # Tells stops updating counts *before* the 92nd opening.
        if a.t >= 92:
            return native
        estimate = _shoe(a, obs['history'])
        if estimate is not None:
            draw, dealer = estimate
            return _decide(a, draw, dealer, {x: (x,)*6 for x in levels}, 0.)
    return native
