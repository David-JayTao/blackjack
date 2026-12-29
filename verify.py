from official import *
from replay import TraceDeck
from demo import ClassicalStradegy
from player import chord
import subprocess, copy


class Rival(Base):
    def __init__(self, i, params):
        super().__init__(i)
        self.kind, self.start, self.goal, self.limit = params
        self.mode = 0 if self.kind in (1, 3, 6) else 4

    def bet(self):
        c = self.cash
        if self.kind == 1:
            return self.goal
        if self.kind == 6:
            return max(1, c // self.goal)
        if self.t < self.start:
            return 1
        if self.kind == 3:
            return max(1, min(self.goal - c, c - 1, max(1, c * self.limit // 100)))
        n = 101 - self.t
        b = chord(c, n, [self.est[i].forecast(n) for i in self.prev])
        if self.kind == 4:
            b = max(
                [b]
                + [self.est[i].last // 2 for i in self.prev if self.est[i].last >= 5]
            )
        return max(1, min(b, c - 2 * n))


class Probe(Checked):
    def act(self, o):
        result = super().act(o)
        if o["stage"] == "opening":
            assert self.b == self.bids.get(self.t, self.b)
        if o["stage"] == "finish":
            assert self.cash == self.ends.get(self.t, self.cash)
        return result


def replay():
    traces = subprocess.check_output(["./extra", "trace"], text=True).splitlines()
    assert len(traces) == 200
    for j, line in enumerate(traces):
        seats, hero, cards, r, c, trail = line.split(",")
        group = []
        h = Probe(0)
        info = [list(map(str.strip, s.split(":"))) for s in trail.split(";") if s]
        h.bids = {int(s[0]): int(s[2]) for s in info}
        h.ends = {int(s[0]): int(s[7]) for s in info}
        for i, row in enumerate(np.array(seats.split(), int).reshape(6, 4).tolist()):
            group.append(
                h
                if i == int(hero)
                else ClassicalStradegy(i + 1) if row[0] == 2 else Rival(i + 1, row)
            )
        np.random.seed(109)
        pos = np.random.RandomState(109).permutation(6)
        game = BlackJack([group[i] for i in pos], 6, 60, 100, 1000)
        game.deck = TraceDeck()
        game.deck.tape = iter(cards)
        with contextlib.redirect_stdout(None):
            rank = game.run()[game.players.index(h)]
        assert (rank, h.cash, next(game.deck.tape, None)) == (int(r), int(c), None), j
    print("200 candidate streams passed")


def edge():
    # 两张10对庄家BJ，下注耗尽，第二手实际注0。首手不得触发洗牌。
    g = BlackJack([Checked(i) for i in range(6)], 6, 310, 2, 1)
    g.deck = TraceDeck()
    g.deck.tape = iter("J" * 12 + "AJ" + "J" * 14)
    assert list(g.run()) == [1] * 6
    assert all(h.t == 2 and h.b == 0 and h.cash == 0 for h in g.players)
    assert g.deck.remains == 312 and all(g.pos_rank == -1)
    h = Checked(0)
    h.act(dict(stage="meta", position=3, chips=1000))
    h.t = 92

    # 同样公开前缀，替换外部未发牌及对手资金
    def decision(hidden):
        game = BlackJack([copy.deepcopy(h)], 6, 60, 100, 1000)
        game.dealer_hidden_card = hidden
        game.position_chips = [hidden] * 6
        return game.players[0].act(dict(stage="bet", last_round_history={}))

    assert decision(0) == decision(51)
    print("BJ/zero/hidden checks passed")


edge()
replay()
