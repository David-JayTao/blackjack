"""可单独运行的课堂实验 Agent。只访问 act 回调。"""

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
                rec(*add(t, s, f), w * k / 13)

    for f, k in CARDS:
        if {up, f} != {1, 10}:
            rec(
                *add(*add(0, False, up), f),
                k / (9 if up == 1 else 12 if up == 10 else 13),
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
        a = sum(x * y for x, y in zip(p, delta))
        self.mu += a
        self.var += max(0.0, sum(x * y * y for x, y in zip(p, delta)) - a * a)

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


class Agent(Player):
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

    def bet(self):
        if self.t < 93:
            return 1
        n = 101 - self.t
        f = [self.est[i].forecast(n) for i in self.prev]
        if self.t in (93, 97, 100):
            self.action = self.choose(f)
        if not f or self.action == 1:
            return 1
        bid = chord(self.cash, n, f)
        if self.action == 2:
            high = sorted(m + 0.75 * s for m, s in f)
            bid = max(bid, ceil(high[(3 * len(f) - 1) // 4]) - self.cash)
        elif self.action == 3:
            gaps = [ceil(m + 0.25 * s) - self.cash for m, s in f]
            bid = min((self.cash + 3) // 4, min((x for x in gaps if x > 0), default=1))
        return int(max(1, min(bid, self.cash - 2 * n)))

    def act(self, obs):
        stage = obs["stage"]
        if stage == "meta":
            self.pos = int(obs["position"])
            self.cash = int(obs["chips"])
            self.t = self.action = 0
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
