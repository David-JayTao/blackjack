"""Quint-H. The six policies share one real public event stream."""
from blackjack import Player


class Agent(Player):
    def __init__(self, id):
        super().__init__(id)
        from . import cloud, accord, continuation, base, neural, horizon
        from . import anchor, watch, parent, oldreach, reach, tells_agent, final_policy
        from . import frontier, qhr_budget as qh_budget, qhr_play as qh_play

        class Horizon(horizon.Agent):
            def bet(self):
                if self.t == 100 and self.cash > 0:
                    return frontier.final_price(self, "Weigh")
                return super().bet()

        self._construct = (("Cloud",cloud.Agent), ("Accord",accord.Agent),
                           ("Forecast",continuation.Agent), ("Flex",base.Agent),
                           ("Flex5",neural.Agent), ("Horizon",Horizon))
        self._choose, self._first = qh_budget.choose, qh_play.first
        base._rules()
        neural._rules()
        neural._networks()
        anchor.switches()
        watch.configuration()
        tells_agent.active()
        continuation.weights(6)
        oldreach.weights(6)
        reach._forecast(6)
        final_policy.load(6)
        for turn in parent._choices()[6]:
            parent._weights(6,turn)
        self.reset()

    def reset(self):
        self.experts = {name:factory(self.id) for name,factory in self._construct}
        self.route, self.play_route = [], []
        self.owner, self.limit = "Cloud", 1
        self._follow = None
        self._shock = False
        self._losses = 0
        self._peak = 0
        self.off_cloud = self.different = self.play_changes = 0

    @property
    def chips(self):
        return self.experts["Cloud"].cash

    def act(self, obs):
        stage = obs["stage"]
        if stage == "meta":
            self.reset()
        a = self.experts["Cloud"]
        if stage == "bet":
            # The six agents each settle the previous hand exactly once.
            quotes = {name:int(e.act(obs)) for name,e in self.experts.items()}
            if a.t == 93:
                self._peak = a.cash
                self._losses = 0
            self._peak = max(self._peak, a.cash)
            drawdown = self._losses >= 2 or a.cash*4 < 3*self._peak
            bid,self.owner,self.limit,label,self._shock = self._choose(a,quotes,drawdown)
            price = max(1,min(int(a.cash),int(bid)))
            self.route.append(label)
            self.play_route.append("NoAction")
            self.off_cloud += int(price != quotes["Cloud"])
            self.different += int(len(set(quotes.values()))>1)
            return price

        if stage == "opening":
            self._follow = None
        if stage in ("first_act","act"):
            if a.b <= 0:
                return "Continue" if stage == "first_act" else "Stand"
            # Only the actual card controller and reference need action
            # requests. All experts still observe every accepted card below.
            reference = a.act(obs)
            native = reference if self.owner=="Cloud" else self.experts[self.owner].act(obs)
            if stage == "first_act":
                move,self._follow,source = self._first(a,obs,native,self.limit,self._shock)
                self.play_route[-1] = self.owner if source=="Native" else source
            else:
                move = self._follow.get(a.hand,native) if self._follow is not None else native
            self.play_changes += int(move != reference)
            return move

        for e in self.experts.values():
            e.act(obs)
        if stage == "finish":
            if obs["chips"] < 0:
                self._losses += 1
            elif obs["chips"] > 0:
                self._losses = 0

