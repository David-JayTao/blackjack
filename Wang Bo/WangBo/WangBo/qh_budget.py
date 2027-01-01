"""Public six-seat stake and loss limits. No hypothetical ledger updates."""
from math import ceil, sqrt
from . import accord, qh_adapt, qh_end, tempo


def _middle(a, quotes, peers, near, uncertain, shock, alternative):
    b = quotes["Cloud"]
    if shock:
        # A previous long quiet window is not evidence for a fresh attack.
        return 1, "Cloud", 1, "Recheck"
    if alternative and not uncertain:
        return alternative, "Cloud", 2*alternative, "Mirror"
    if (a.t >= 85 and near >= 2 and not uncertain
            and 1 < quotes["Accord"] <= max(2,a.cash//12)):
        return quotes["Accord"], "Accord", a.cash, "Accord"
    if b == 1 and not uncertain:
        cover = tempo.price(a, "Cover", b)
        surge = tempo.price(a, "Surge", b)
        if cover > 1 or surge > 1:
            # Pay for an extra tier only when at least one more distinct
            # balance can actually be reached after a common win.
            gaps = {round(e.mu)-a.cash+e.last for e in peers if e.mu > a.cash}
            if surge > 1 and (cover == 1 or any(cover < g <= surge for g in gaps)):
                return surge, "Cloud", 2*surge, "Surge"
            return cover, "Cloud", 2*cover, "Cover"
    return b, "Cloud", a.cash, "Cloud"


def _loss_budget(a, peers, shock, drawdown):
    """Maximum loss, including a possible Double. Reprice at every opening."""
    c, t = int(a.cash), a.t
    left = 100-t
    # This is only a projection of recoverability against static balances.
    upper = sorted((max(1,e.mu+.45*sqrt(max(0.,e.var))) for e in peers), reverse=True)
    limit = max(1,c-left)
    if t <= 97:
        # If chasing from far behind, spend more, but retain an actual path
        # to the closest tier on a sequence of ordinary wins.
        nearest = min((v for v in upper if v > c), default=c)
        share = .70 if nearest > 2*c else .50
        if shock or drawdown:
            share = min(share, .40 if nearest <= 2*c else .60)
        limit = min(limit, max(1,int(c*share)))
        reserve = ceil(nearest / (2**left))
        if reserve < c and nearest <= 2*c:
            limit = min(limit, c-reserve)
    elif len(upper) >= 2:
        # Apply the same ceiling even if a non-Horizon specialist supplies
        # the wager, or a favorable opening would normally suggest a double.
        target = upper[1]
        if t == 98 and target <= 1.95*c:
            limit = min(limit, max(1,int(.32*c)))
        if t == 99 and c < target <= 1.85*c:
            limit = min(limit, max(1,c-ceil(.52*target)))
    return max(1,limit)


def choose(a, quotes, drawdown):
    """Return stake, card owner, loss ceiling, source and recent regime flag."""
    c, t = int(a.cash), a.t
    peers = [a.est[i] for i,(_,b) in a.prev.items() if b>0 and
             (a.est[i].mu>0 or a.est[i].var>0)]
    if c <= 1:
        return 1, "Cloud", 1, "Unit", False
    # No previous opening exists on hand one. Its minimum bid can still
    # be doubled after the initial two cards have been revealed.
    if t == 1:
        return quotes["Cloud"], "Cloud", c, "Cloud", False
    if not peers:
        return 1, "Cloud", 1, "Unit", False
    if t < 65:
        return quotes["Cloud"], "Cloud", c, "Cloud", False
    shock, _, alternative = qh_adapt.analyze(a, quotes)
    if t == 100:
        return (*qh_end.choose(a, quotes, quotes["Horizon"], shock), shock)
    uncertain = any(sqrt(max(0.,e.var)) >= max(3,.008*c) and
                    abs(e.mu-c) <= max(.45*c,3*e.last) for e in peers)
    near = sum(0 < e.mu-c <= max(20,.20*c) and e.last<=8 for e in peers)
    if t <= 92:
        return (*_middle(a, quotes, peers, near, uncertain, shock, alternative), shock)
    if c <= 2*(101-t):
        return 1, "Cloud", 1, "Unit", shock

    # Review the full table every hand. Forecast's internal continuation
    # remains intact even when the outer selector changes its decision.
    quiet = sum(e.last <= 8 for e in peers)
    leader = all(c-e.mu > max(12,2*e.last+2*sqrt(max(0.,e.var))) for e in peers)
    if shock or uncertain or drawdown:
        owner = "Cloud"
    elif leader and quotes["Flex"] <= max(1,c//10):
        owner = "Flex"
    elif near>=2 and quiet >= len(peers)-1 and quotes["Accord"]<=c//2:
        owner = "Accord"
    elif quiet*2 < len(peers) and quotes["Flex5"] <= c//2:
        owner = "Flex5"
    else:
        owner = "Forecast" if t<=97 else "Cloud"
    bid, label = quotes[owner], owner
    if alternative and not uncertain and not drawdown and bid == quotes["Cloud"]:
        bid, label = alternative, "Mirror"
    if not (uncertain or shock):
        ladder = accord.split_bid(a,peers,bid)
        if ladder != bid:
            bid, label = ladder, "Ladder"

    limit = _loss_budget(a, peers, shock, drawdown)
    # Evaluate Buffer even when Accord was not chosen. The two protected
    # places must also be protected against a subsequent double.
    if not (shock or uncertain):
        protected = accord.reserve(c,peers,t,bid)
        if protected < bid:
            limit = min(limit,protected)
            label = "Buffer"
    if bid > limit and label != "Buffer":
        if t >= 98 and quotes["Horizon"] == limit:
            owner, label = "Horizon", "Horizon"
        else:
            label = "Budget"
    return min(limit,bid), owner, limit, label, shock

