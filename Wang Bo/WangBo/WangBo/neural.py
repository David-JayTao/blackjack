"""六人课程赛。公开账本、手内 DP、蒸馏策略与末手候选金额打分。"""

from functools import lru_cache
from blackjack import Player

# 1 表示 A。无限牌靴近似，只有在庄家查过 BJ 之后才调用下列策略。
CARDS = (
    (1, 1),
    (2, 1),
    (3, 1),
    (4, 1),
    (5, 1),
    (6, 1),
    (7, 1),
    (8, 1),
    (9, 1),
    (10, 4),
)


def face(card):
    return min(10, int(card) % 13 + 1)


def add(total, soft, card):
    total += card
    if card == 1 and total <= 11:
        return total + 10, True
    if total > 21 and soft:
        return total - 10, False
    return total, soft


@lru_cache(None)
def dealer_value(total, soft, mine):
    if total > 21:
        return 1.0
    if total >= 17:
        return float((mine > total) - (mine < total))
    return sum(w * dealer_value(*add(total, soft, c), mine) for c, w in CARDS) / 13


@lru_cache(None)
def stand(mine, up):
    if mine > 21:
        return -1.0
    # 明牌 A 时排除暗牌10，明牌10时排除暗牌 A，重新归一化。
    allowed = [(c, w) for c, w in CARDS if {up, c} != {1, 10}]
    init = add(0, False, up)
    return sum(w * dealer_value(*add(*init, c), mine) for c, w in allowed) / sum(
        w for _, w in allowed
    )


@lru_cache(None)
def values(total, soft, up):
    """单位注码的 Stand、Hit（以后最优）、Double 期望净收益。BJ 另行处理。"""
    s = stand(total, up)
    if total >= 21:
        return s, -1.0, -2.0
    h = d = 0.0
    for c, w in CARDS:
        t, a = add(total, soft, c)
        frozen, hit, _ = values(t, a, up)
        h += w * max(frozen, hit)
        d += w * 2 * frozen
    return s, h / 13, d / 13


from math import tanh, ceil, sqrt


@lru_cache(None)
def distribution(up):
    # Dealer outcomes: bust,17,...,21. Conditional on not BJ.
    mass = [0.0] * 6

    def rec(t, s, w):
        if t >= 17:
            mass[0 if t > 21 else t - 16] += w
        else:
            for f, k in CARDS:
                rec(*add(t, s, f), w * (k / 13))

    for f, k in CARDS:
        if {up, f} != {1, 10}:
            rec(
                *add(*add(0, False, up), f),
                (k / 13) / (1 - (4 / 13 if up == 1 else 1 / 13 if up == 10 else 0)),
            )
    return tuple(mass)


def starting(pair):
    return add(*add(0, False, face(pair[0])), face(pair[1]))


def deltas(pair, b, history):
    # Openings plus public actions give the five opponents' outcomes
    # for each possible shared dealer result. Last entry = dealer BJ.
    t, _ = starting(pair)
    if t == 21:
        return [3 * b // 2] * 6 + [0]
    if history:
        a, x = history[-1]
        if a == "Surrender":
            return [-(b // 2)] * 6 + [-b]
        t = int(x)
    stake = 2 * b if history and history[0][0] == "Double" else b
    if t > 21:
        return [-stake] * 6 + [-b]
    return [stake] + [stake * ((t > d) - (t < d)) for d in range(17, 22)] + [-b]


class Estimate:
    def __init__(self, chips):
        self.mu, self.var, self.power, self.last = chips, 0.0, 1.0, 1

    def record(self, b, delta, d, up):
        self.last = b
        self.power = 0.8 * self.power + 0.2 * b * b
        if d is not None:
            self.mu += delta[d]
            return
        p = distribution(up)
        a, second = 0.0, 0.0
        for x, y in zip(p, delta):
            a += x * y
            second += x * y * y
        self.mu += a
        self.var += max(0.0, second - a * a)

    def forecast(self, n):
        sigma = 0.72 * self.last + 0.28 * sqrt(self.power)
        m = self.mu + (0.12 * n if self.last == 1 else 0.0)
        return m, sqrt(1 + self.var + n * sigma * sigma)


def chord(chips, n, forecasts):
    if chips < 3 or not forecasts:
        return 1

    def value(x):
        return sum(0.5 + 0.5 * tanh(0.86 * (x - m) / s) for m, s in forecasts)

    points = [2] + [
        ceil(m + z * s)
        for m, s in forecasts
        for z in (-1, 0, 0.5, 1, 1.5, 2, 2.75, 3.5)
    ]
    low, high = [], []
    for x in dict.fromkeys(points):
        if 2 <= x < chips:
            low.append((chips - x, value(x)))
        if chips < x <= chips * (1 << min(n, 4)):
            high.append((x - chips, value(x)))
    best, b = value(chips) + 0.014, 1
    for x, l in low:
        for y, h in high:
            g = (y * l + x * h) / (x + y)
            if g > best:
                best, b = g, min(x, y)
    return b


def last_policy(up, chips, b, hand, others):
    # One shared dealer outcome for whole table. Later players approximated by Stand.
    # Pairwise rank proxy omits opponent ties, use chip EV to break near ties.
    p = distribution(up)
    utilities = {}
    for x in {chips + k * b for k in range(-2, 3)} | {chips - b // 2}:

        def score(j):
            ans = 1e-7 * x
            for est, delta in others:
                diff = x - est.mu - delta[j]
                ans += (
                    float(diff >= 0)
                    if est.var < 1e-7
                    else 0.5 + 0.5 * tanh(0.86 * (diff + 0.5) / sqrt(est.var))
                )
            return ans

        utilities[x] = [score(j) for j in range(6)]

    def freeze(t, m):
        v = 0.0
        for j, weight in enumerate(p):
            r = (
                -1
                if t > 21
                else 1 if j == 0 or t > j + 16 else 0 if t == j + 16 else -1
            )
            v += weight * utilities[chips + r * m * b][j]
        return v

    decisions = {}

    @lru_cache(None)
    def play(t, soft):
        best = freeze(t, 1)
        decisions[t, soft] = "Stand"
        if t < 21:
            hit = sum(k / 13 * play(*add(t, soft, f)) for f, k in CARDS)
            if hit > best + 1e-10:
                decisions[t, soft] = "Hit"
            best = max(best, hit)
        return best

    v, action = play(*hand), "Continue"
    if chips >= 2 * b:
        db = sum(k / 13 * freeze(add(*hand, f)[0], 2) for f, k in CARDS)
        if db > v + 1e-10:
            v, action = db, "Double"
    surrender = sum(w * u for w, u in zip(p, utilities[chips - b // 2]))
    if surrender > v + 1e-10:
        action = "Surrender"
    play.cache_clear()
    return action, decisions


POLICY = {
    1001120: 2,
    1002211: 2,
    970010: 1,
    970100: 2,
    970110: 3,
    971020: 1,
    972000: 2,
    972020: 1,
    972021: 1,
    972121: 3,
    931020: 1,
    931099: 1,
    931210: 3,
    931999: 1,
    932120: 1,
    932210: 1,
    932299: 1,
}


class _Base(Player):
    def __init__(self, id):
        super().__init__(id)

    def settle(self, history):
        peak = 0
        for i, (pair, b) in self.prev.items():
            if b:
                self.est[i].record(
                    b, deltas(pair, b, history.get(i, ())), self.dealer, self.up
                )
                peak = max(peak, b)
        if self.t:
            self.recent[self.t % 5] = peak
            self.smooth = 0.95 * self.smooth + 0.05 * peak
            self.age = 0 if peak >= 5 else self.age + 1

    def choose(self, forecasts):
        gaps = [self.est[i].mu - self.cash for i in self.prev]
        ahead = [v for v in gaps if v > 0]
        distance = min(ahead) if ahead else -max(gaps, default=-1e12)
        scales = sorted(s for _, s in forecasts)
        distance /= max(10, scales[len(scales) // 2] if scales else 0)
        rank = 0 if not ahead else 1 if len(ahead) <= 2 else 2
        band = 0 if distance <= 1 else 1 if distance <= 3 else 2
        style = (
            0 if self.age >= 5 else 2 if sum(self.recent) / 5 > 2 * self.smooth else 1
        )
        uncertain = any(self.est[i].var >= 100 for i in self.prev)
        key = self.t * 10000 + rank * 1000 + band * 100 + style * 10 + uncertain
        for k in (key, key // 100 * 100 + 99, key // 1000 * 1000 + 999):
            if k in POLICY:
                return POLICY[k]
        return 0

    def act(self, obs):
        stage = obs["stage"]
        if stage == "meta":
            self.pos = int(obs["position"])
            self.cash = int(obs["chips"])
            self.t = self.action = 0
            self.jumps = set()
            self.recent, self.age, self.smooth = [0] * 5, 100, 1.0
            self.est = [Estimate(self.cash) for _ in range(6)]
            self.prev, self.end, self.dealer, self.up = {}, {}, None, 0
        elif stage == "bet":
            self.settle(obs["last_round_history"])
            self.t += 1
            return self.bet()
        elif stage == "opening":
            self.up = face(obs["dealer"])
            self.dealer = None
            self.hand = starting(obs[self.pos])
            self.b = int(obs[f"bet_{self.pos}"])
            self.prev = {
                i: (tuple(obs[i]), int(obs[f"bet_{i}"]))
                for i in range(6)
                if i != self.pos and i in obs
            }
            self.observe = (
                self.t < 100
                and self.b == 1
                and any(b >= 5 for _, b in self.prev.values())
            )
            self.end = {}
        elif stage == "first_act":
            if self.hand[0] == 21:
                return "Continue"
            if self.t == 100:
                peers = [
                    (self.est[i], deltas(pair, b, obs["history"].get(i, ())))
                    for i, (pair, b) in self.prev.items()
                    if b
                ]
                a, self.end = last_policy(self.up, self.cash, self.b, self.hand, peers)
                return a
            stand, hit, db = values(*self.hand, self.up)
            guard = 2 * (100 - self.t) + 1
            if self.cash - 2 * self.b >= guard and db > max(stand, hit):
                return "Double"
            if -int(self.b // 2) >= self.b * max(stand, hit):
                if self.observe:
                    self.end[self.hand] = "Stand"
                    return "Continue"
                return "Surrender"
            return "Continue"
        elif stage == "act":
            if self.hand in self.end:
                return self.end[self.hand]
            t, soft = self.hand
            if self.observe and t >= 12 and not soft:
                return "Stand"
            stand, hit, _ = values(t, soft, self.up)
            return "Hit" if hit > stand else "Stand"
        elif stage == "deal":
            self.hand = add(*self.hand, face(obs["card"]))
        elif stage == "dealer_card":
            t, s = 0, False
            for c in obs["card"]:
                t, s = add(t, s, face(c))
            self.dealer = (
                6 if len(obs["card"]) == 2 and t == 21 else 0 if t > 21 else t - 16
            )
        elif stage == "finish":
            self.cash += int(obs["chips"])


from math import log1p, copysign
from pathlib import Path
from struct import pack, unpack
import json


@lru_cache(1)
def _rules():
    # Only immutable inference constants are shared within one Python process.
    with (Path(__file__).resolve().parent / 'rank.json').open(encoding='utf8') as f:
        return json.load(f)


def _bounded_log(z):
    return copysign(log1p(abs(z)) * .16, z)


def _f32(values):
    fmt = '<' + str(len(values)) + 'f'
    return unpack(fmt, pack(fmt, *values))


def _leaf(tree, x):
    row = tree[0]
    while row[0] >= 0:
        j, left, right, threshold = row
        row = tree[left if x[j] <= threshold else right]
    return row[1]


def _offers(c, n, forecasts):
    def cap(v):
        return int(max(1, min(v, c-2*n)))
    if not forecasts:
        return [1]*7
    k = len(forecasts)
    base = cap(chord(c, n, forecasts))
    high = sorted(m+.75*s for m, s in forecasts)
    mid = sorted(m+.10*s for m, s in forecasts)
    gap = [ceil(m+.25*s)-c for m,s in forecasts]
    nearest = min((z for z in gap if z>0), default=1)
    # Symmetric one-step utility is one proposal among several.
    def utility(x):
        return sum(.5+.5*tanh(.86*(x-m)/s) for m,s in forecasts)
    best, sym = utility(c)+.014, 1
    for m, s in forecasts:
        for z in (0., .8, 2.):
            b = cap(ceil(m+z*s)-c)
            if b == 1:
                continue
            score = .49*utility(c+b)+.51*utility(c-b)
            if score>best:
                sym,best=b,score
    return [base,1,cap(max(base,ceil(high[(3*k-1)//4])-c)),cap(min(nearest,(c+3)//4)),
            cap(ceil(max(m+.40*s for m,s in forecasts))+2-c),sym,cap(ceil(mid[k//2])+3-c)]


def _public(agent, peers, forecasts, bids):
    # Public information available before the next opening.
    n, c = 101-agent.t, agent.cash
    data = sorted((e.mu-c,e.last,sqrt(e.power),sqrt(e.var),s) for e,(_,s) in zip(peers,forecasts))
    def sat(x):
        return x/(1+abs(x))
    low = min((-v[0] for v in data if v[0]<=0), default=1e5)
    high = min((v[0] for v in data if v[0]>0), default=1e5)
    l = _bounded_log
    x = [(n-1.)/7,n==1,n<=2,(agent.pos-2.5)/2.5,l(c-1000),sat((c-1010.)/20),len(data)*.2,
         sum(v[0]>0 for v in data)*.2,sum(v[1]>=5 for v in data)*.2,sum(v[1]==1 for v in data)*.2,
         l(low),l(high),min(1.,agent.age/8.),l(agent.smooth),l(max((v[2] for v in data),default=0)),
         l(max((v[3] for v in data),default=0))]
    x.extend(l(agent.recent[(agent.t-j)%5]) for j in range(1,5))
    x.extend(agent.action==k for k in range(4))
    x.extend(l(b-1) for b in bids)
    for gap,last,power,sd,scale in data:
        x.extend([l(gap),sat(gap/(1+scale)),l(last),l(power),l(sd)])
    return _f32(x+[0]*(56-len(x)))


def _last_features(c, seat, smooth, age, peers, bids):
    # Compare settlement levels across five plausible distributions of other scores.
    data=[(e.mu-c,e.last,sqrt(1+e.var),sqrt(e.power)) for e in peers]
    lead=max(v[0] for v in data)
    peak=max(v[1] for v in data)
    l=_bounded_log
    common=[1,seat,len(data),sum(d[0]>0 for d in data),sum(e.last==1 for e in peers),
            sum(e.last>=5 for e in peers),l(peak),l(max(d[3] for d in data)),l(max(sqrt(e.var) for e in peers)),
            l(lead),l(smooth),age,l(c-1000)]
    levels=sorted(gap+sd for gap,last,sd,power in data)
    cover=sorted(gap+last+sd for gap,last,sd,power in data)
    new=[ceil(levels[-1]+2),ceil(cover[-1]+2),ceil(cover[(3*len(data)-1)//4]+2),
         ceil(levels[-1]*.55),ceil(1.7*max(0.,lead)+12),ceil(.35*c),ceil(.85*c),
         ceil(max(0.,lead)+max(10.,.15*peak)),ceil(levels[len(data)//2]+max(8.,.08*peak))]
    for b in dict.fromkeys(max(1,min(c-2,int(q))) for q in bids+new):
        if b==1:
            continue
        x=common+[l(b),b/max(1,c),2*b<=c,l(b-lead),l(b-peak),l(b+lead),l(bids[0]),l(bids[2])]
        for h in range(5):
            totals=[0.]*5
            for gap,last,sd,power in data:
                race=max(1.,min(max(1.,c+gap-2),max(0.,lead)-gap+3))
                stake=last if h==2 else race if h==3 else max(1.,1.65*last)
                scale=sqrt(sd*sd+(.72*last+.28*power)**2) if h==0 else sd
                def val(y,sign):
                    if h<=1:
                        return .5+.5*tanh(.86*(y+.5-gap)/scale)
                    up=.5+.5*tanh(.86*(y+.5-gap-stake)/scale)
                    down=.5+.5*tanh(.86*(y+.5-gap+stake)/scale)
                    return (.5+.16*sign)*up+(.5-.16*sign)*down
                u=val(0,0)
                for j,(delta,sign) in enumerate(((b,1),(-b,-1),(2*b,1),(-2*b,-1),(-(b//2),0))):
                    totals[j]+=val(delta,sign)-u
            x.extend(totals+[.49*totals[0]+.51*totals[1]])
        yield b,_f32(x)


class Agent(_Base):
    def __init__(self, id):
        super().__init__(id)
        self.rank_rules = _rules()

    def settle(self, history):
        super().settle(history)
        if 92 <= self.t < 99:
            for i in self.prev:
                e = self.est[i]
                # Previous betting power <= 4, then a large opening bid.
                if e.last >= 80 and e.power <= .2*e.last*e.last+3.2000001:
                    self.jumps.add(i)

    def bet(self):
        if self.t < 93:
            return 1
        n, c = 101-self.t, self.cash
        peers=[self.est[i] for i in self.prev]
        forecasts=[e.forecast(n) for e in peers]
        if self.t in (93,97,100):
            self.action=self.choose(forecasts)
        if not peers or c<=2*n:
            return 1
        bids=_offers(c,n,forecasts)
        if self.t<100:
            fixed=sum(e.last>=5 and abs(e.last-sqrt(e.power))<.02 for e in peers)
            if len(self.jumps.intersection(self.prev))>=3 or fixed>=2:
                return bids[self.action]
            tree=self.rank_rules['opening']
            if not tree:
                return bids[self.action]
            x=_public(self,peers,forecasts,bids)
            return _neural_bet(bids, x, _leaf(tree,x) if NETWORK_MODE == "Agree" else None)
        best,bid=0.,1
        bias,trees=self.rank_rules['final']
        for b,x in _last_features(c,self.pos,self.smooth,self.age,peers,bids):
            q=bias
            for tr in trees:
                q+=_leaf(tr,x)
            if q>best:
                best,bid=q,b
        if 2*bid==c and bid>1:
            bid-=1
        return int(bid)


# Inference with exported parameters from the frozen offline models.
from functools import lru_cache

import torch

# Values replaced when exporting an experiment or submission.
NETWORK_MODE = 'Blend'
WEIGHTS = (1.0, 1.0, 1.0, 1.5, 1.5)


class _Networks(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        for i in range(3):
            self.register_buffer(f"w{i}", state[f"w{i}"].contiguous())
            self.register_buffer(f"b{i}", state[f"b{i}"].contiguous())

    def forward(self, x, ordered=False):
        if x.numel() > 56:
            x = x[:56]
        z = x.reshape(1, 56).expand(self.w0.shape[0], -1)
        for i in range(3):
            w, b = getattr(self, f"w{i}"), getattr(self, f"b{i}")
            if ordered:
                # Match the historical simulator's float32 multiply, then add.
                a = b.clone()
                for j in range(w.shape[1]):
                    a.add_(w[:, j, :] * z[:, j, None])
                z = a
            else:
                # Small elementwise tensors avoid a multithreaded BLAS call.
                z = (z.unsqueeze(2) * w).sum(dim=1) + b
            if i < 2:
                z = z.relu()
        return z


@lru_cache(maxsize=1)
def _networks():
    from pathlib import Path
    path = Path(__file__).resolve().parent / "model.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    return _Networks(state).eval()


def _canonical(bids):
    return [i for i, bid in enumerate(bids) if bid >= 1 and bids.index(bid) == i]


def _choose(scores, allowed):
    return max(allowed, key=scores.__getitem__)


def _sum_scores(values, weights=WEIGHTS):
    # The archived C++ selector aggregates with float32 in seed order.
    out = values[0] * weights[0]
    for row, weight in zip(values[1:], weights[1:]):
        out = out + row * weight
    return out


@torch.inference_mode()
def _neural_bet(bids, features, lite_scores=None):
    net = _networks()
    x = torch.tensor(features, dtype=torch.float32, device="cpu")
    allowed = _canonical(bids)
    if len(allowed) == 1:
        return bids[allowed[0]]
    values = net(x)
    scores = _sum_scores(values).tolist()
    a, b = sorted(allowed, key=scores.__getitem__, reverse=True)[:2]
    if scores[a] - scores[b] < 0.00002:
        values = net(x, ordered=True)
        scores = _sum_scores(values).tolist()
        a = _choose(scores, allowed)
    if NETWORK_MODE == "Agree":
        choices = [_choose(row, allowed) for row in values[:3].tolist()]
        tree = _choose(lite_scores, allowed)
        if len(set(choices)) > 1 and scores[a] - scores[tree] < 0.12 * sum(WEIGHTS):
            a = tree
    return bids[a]

