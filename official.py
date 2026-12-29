import time
import numpy as np
from blackjack import BlackJack
import sys, csv, contextlib, pathlib

sys.path.insert(0, str(pathlib.Path("pilot").resolve()))
from check_official import players, Agent as Base

start = time.perf_counter()
from candidate.player import Agent

print("import_ms", (time.perf_counter() - start) * 1000, flush=True)
times = []


class Checked(Agent):
    def act(self, o):
        stage = o["stage"]
        begin = time.perf_counter_ns()
        v = super().act(o)
        elapsed = (time.perf_counter_ns() - begin) / 1000
        if stage == "meta":
            self.us = 0
            assert not self.prev and self.t == 0 and self.cash == o["chips"]
        self.us += elapsed
        if stage == "bet":
            assert type(v) == int and 1 <= v <= max(1, self.cash)
        if stage == "first_act":
            assert v in ("Continue", "Surrender", "Double")
            assert v != "Double" or self.cash >= 2 * self.b
        if stage == "act":
            assert v in ("Hit", "Stand")
        if self.t >= 93 and stage in ("bet", "first_act", "act"):
            times.append(elapsed)
        return v


def build(k, cls):
    h = cls(0)
    if k == "clone":
        group = [h] + [Base(i) for i in range(1, 6)]
    elif k == "self":
        group = [h] + [Agent(i) for i in range(1, 6)]
    else:
        group = players(k, h)
    return BlackJack(group, 6, 60, 100, 1000)


def run(k, N):
    games = [build(k, c) for c in (Base, Checked)]
    with open("official/" + k + ".csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow("seed fresh pos M4 candidate cash agent_us game_ms".split())
        for j in range(N):
            fresh = j >= N // 2
            if fresh:
                games = [build(k, c) for c in (Base, Checked)]
            seed = 60000000 + 100000 * groups.index(k) + j
            row = []
            for game in games:
                np.random.seed(seed)
                start = time.perf_counter()
                with contextlib.redirect_stdout(None):
                    r = game.run()
                ms = 1000 * (time.perf_counter() - start)
                h = game.players[0]
                assert h.cash == game.position_chips[h.pos] and 1 <= r[0] <= 6
                row.append(r[0])
                if len(row) == 1:
                    seat = h.pos
                assert seat == h.pos
            w.writerow([seed, int(fresh), seat, *row, h.cash, h.us, ms])
            if j == 0:
                print(k, "cold agent_us", h.us, flush=True)
    print(k, "tail_us p95,p99", np.percentile(times, [95, 99]), flush=True)


groups = ["mix", "clone", "peers", "self"]
if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
