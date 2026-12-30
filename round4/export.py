"""把蒸馏树嵌入独立 Agent，复用冻结 Flex 的公开账本与末手。"""
import shutil
from pathlib import Path

ROOT = Path("round4")
BASE = Path("round3/agents/flex")


def export():
    dest = ROOT / "agent"
    dest.mkdir(exist_ok=True)
    header, *rows = (ROOT / "models/tree.txt").read_text().splitlines()
    kind, count = header.split()
    assert kind=="tree"
    nodes = []
    for row in rows:
        parts = row.split()
        i, left, right = map(int, parts[:3])
        nodes.append([i, left, right, float(parts[3])] if i >= 0 else [i, list(map(float, parts[4:]))])
    assert len(nodes)==int(count)
    src = (BASE/"player.py").read_text()
    (dest/"player.py").write_text(src + "\n\n_Blueprint = Agent\n" + "UPPER_TREE = "+ repr(nodes) + '''

class Agent(_Blueprint):
    def bet(self):
        fallback = super().bet()
        if not 93 <= self.t < 100 or not self.prev or self.cash <= 2*(101-self.t):
            return fallback
        n = 101-self.t
        peers = [self.est[i] for i in self.prev]
        forecasts = [e.forecast(n) for e in peers]
        bids = _offers(self.cash, n, forecasts)
        amounts = [fallback, bids[self.action], *bids]
        if len(set(amounts)) == 1:
            return fallback
        jumps = self.jumps.intersection(self.prev)
        fixed = sum(e.last >= 5 and abs(e.last-sqrt(e.power)) < .02 for e in peers)
        implied = [e.mu+e.last for e in peers if e.last >= 5]
        spread = max(implied)-min(implied) if len(implied) >= 2 else 0
        features = _public(self, peers, forecasts, bids) + _f32([
            len(jumps)>=3 or fixed>=2, len(jumps)/5,
            sum(self.est[i].last==1 for i in jumps)/5, log1p(spread)*.16,
            *(log1p(b-1)*.16 for b in amounts),
        ])
        scores = _leaf(UPPER_TREE, features)
        best, bid = scores[0]+.06, fallback
        for i, amount in enumerate(amounts[1:], start=1):
            if amounts.index(amount)==i and scores[i]>best:
                best, bid = scores[i], amount
        return bid
''',encoding="utf8")
    for name in ("rank.json","requirements.txt"):
        shutil.copyfile(BASE/name, dest/name)


if __name__ == "__main__":
    export()

