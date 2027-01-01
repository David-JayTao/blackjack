"""Last-turn six-seat dense rank DP. Only opening, public plays and estimates."""
from functools import lru_cache
from math import erf, sqrt
from . import base


@lru_cache(maxsize=2048)
def _draw(t, soft, up, once):
    # Distribution of terminal player points after a mandatory draw.
    # Collapse 4..16 into 16, and all busts into 22.
    totals = {}
    for f, w in base.CARDS:
        n, a = base.add(t, soft, f)
        if not once and n < 21:
            stay, hit, _ = base.values(n, a, up)
            if hit > stay:
                for v, p in _draw(n, a, up, False):
                    totals[v] = totals.get(v, 0.) + (w / 13) * p
                continue
        v = min(22, max(16, n))
        totals[v] = totals.get(v, 0.) + w / 13
    return tuple(totals.items())


def _net(points, dealer, stake):
    if points > 21:
        return -stake
    if dealer == 0 or points > dealer+16:
        return stake
    return 0 if points == dealer+16 else -stake


def _future(hand, up, b, can_double, weight):
    # Six rows conditional on the *same* dealer (bust, 17..21). A seat's
    # decisions never use that result. Retain Stand mass for model mismatch.
    t, soft = hand
    if t == 21:
        return [{3*b//2: 1.} for _ in range(6)]
    stay, hit, double = base.values(t, soft, up)
    twice = can_double and double > max(stay, hit)
    fold = -(b//2) >= b*(double if twice else max(stay, hit))
    if not fold and not twice and stay >= hit:
        return [{_net(t,j,b): 1.} for j in range(6)]
    outcomes = () if fold else _draw(t, soft, up, twice)
    rows = []
    for j in range(6):
        mass = {_net(t,j,b): 1.-weight}
        if fold:
            d = -(b//2)
            mass[d] = mass.get(d, 0.) + weight
        for points, probability in outcomes:
            d = _net(points, j, 2*b if twice else b)
            mass[d] = mass.get(d, 0.) + weight*probability
        rows.append(mass)
    return rows


def _rank_cost(agent, obs, levels):
    # P(at least one opponent finishes at L | dealer) across seats. For
    # diffuse ledgers use continuous survival probabilities instead of
    # assigning artificial ties to a few arbitrarily sampled point masses.
    mass = [{} for _ in range(6)]
    cost = {x: [-1e-7*x]*6 for x in levels}
    uncertainty = 0.
    for i, (pair, b) in agent.prev.items():
        if not b:
            continue
        est = agent.est[i]
        sd = sqrt(max(0., est.var))
        public = obs['history'].get(i, ())
        floor = 2*b if public and public[0][0] == 'Double' else b
        mu = max(floor, est.mu)
        uncertain = sd / (sd + b)
        uncertainty += uncertain
        if public and public[-1][0] == 'Surrender':
            payouts = [{-(b//2): 1.} for _ in range(6)]
        elif public and public[0][0] in ('Hit', 'Double'):
            # Even an opening natural loses that status after a public draw.
            points = int(public[-1][1])
            payouts = [{_net(points, j, floor): 1.} for j in range(6)]
        elif public or i < agent.pos:
            amounts = base.deltas(pair,b,public)[:6]
            payouts = [{v: 1.} for v in amounts]
        else:
            payouts = _future(base.starting(pair), agent.up, b, mu-sd >= 2*b,
                              .82-.36*uncertain)
        if sd < 1e-4:
            balances = [(round(mu), 1.)]
        else:
            scale = 1. / (sqrt(2.)*sd)
            def cdf(k):
                return .5*(1.+erf((k+.5-mu)*scale))
            if sd > 4:
                for x, row in cost.items():
                    for j, chances in enumerate(payouts):
                        row[j] += sum(p*(1.-cdf(x-d) if x-d >= floor else 1.)
                                      for d,p in chances.items())
                continue
            lower = max(floor, round(mu-4*sd))
            upper = round(mu+4*sd)
            balances, prev = [], 0.
            for k in range(lower, upper+1):
                q = cdf(k) if k != upper else 1.
                balances.append((k, q-prev))
                prev = q
        for j, chances in enumerate(payouts):
            single = {}
            for net, prob in chances.items():
                for start, weight in balances:
                    amount = max(0, start + net)
                    single[amount] = single.get(amount, 0.) + weight*prob
            row = mass[j]
            for amount, prob in single.items():
                row[amount] = prob + (1.-prob)*row.get(amount,0.)
    for x, row in cost.items():
        for j, occupied in enumerate(mass):
            row[j] += sum(prob for amount,prob in occupied.items() if amount > x)
    return cost, uncertainty


def final(agent, obs):
    """Return first action and follow-up choices in base.last_policy format."""
    b, c = agent.b, agent.cash
    if b <= 0 or agent.hand[0] == 21:
        return 'Continue', {agent.hand: 'Stand'}
    can_double = 2*b <= c
    levels = {c-b, c, c+b, c-b//2}
    if can_double:
        levels.update((c-2*b, c+2*b))
    cost, uncertainty = _rank_cost(agent, obs, levels)
    dealer = base.distribution(agent.up)
    decisions = {}

    @lru_cache(None)
    def stand(points, stake):
        return sum(p*cost[c+_net(points,j,stake)][j] for j,p in enumerate(dealer))

    @lru_cache(None)
    def play(t, soft):
        hold = stand(t,b)
        decisions[t,soft] = 'Stand'
        if t < 21:
            hit = sum(w/13*play(*base.add(t,soft,f)) for f,w in base.CARDS)
            if hit < hold-1e-10:
                decisions[t,soft] = 'Hit'
                return hit
        return hold

    best, action = play(*agent.hand), 'Continue'
    if can_double:
        # Require a small rank margin for the irreversible larger exposure
        # when public balances have become uncertain.
        double = sum(w/13*stand(base.add(*agent.hand,f)[0],2*b) for f,w in base.CARDS)
        double += .003*uncertainty
        if double < best-1e-10:
            action, best = 'Double', double
    if sum(x*y for x,y in zip(dealer,cost[c-b//2])) < best-1e-10:
        action = 'Surrender'
    play.cache_clear()
    stand.cache_clear()
    return action, decisions
