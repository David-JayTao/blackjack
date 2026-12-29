from pathlib import Path
import csv, gzip, numpy as np

rng = np.random.default_rng(2026)


def paired(x, y):
    d = y - x
    return (
        x.mean(),
        y.mean(),
        d.mean(),
        *np.quantile(rng.choice(d, (10000, len(d))).mean(1), [0.025, 0.975]),
    )


with open("official/summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "table M4 candidate delta lo hi first zero avg_agent_ms avg_game_ms".split()
    )
    for name in ("mix", "clone", "peers", "self"):
        x = np.loadtxt("official/" + name + ".csv", skiprows=1, delimiter=",")
        assert len(x) == 300 and set(x[:, 2]) == set(range(6))
        w.writerow(
            [
                name,
                *np.round(
                    [
                        *paired(x[:, 3], x[:, 4]),
                        (x[:, 4] == 1).mean(),
                        (x[:, 5] <= 0).mean(),
                        x[:, 6].mean() / 1000,
                        x[:, 7].mean(),
                    ],
                    6,
                ),
            ]
        )
s = np.loadtxt("blind/swiss.csv", delimiter=",", skiprows=1).reshape(-1, 2, 4)
assert np.all(s[:, 0, 0] == s[:, 1, 0])
with open("blind/league.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("metric M4 candidate delta lo hi".split())
    for label, m in zip(
        ["rank", "place", "top3", "champion"],
        [s[:, :, 2], s[:, :, 3], s[:, :, 3] <= 3, s[:, :, 3] == 1],
    ):
        w.writerow([label, *np.round(paired(*m.astype(float).T), 6)])
with gzip.open("blind/test.csv.gz", "rt") as f, open(
    "blind/examples.csv", "w", newline=""
) as out:
    w = csv.writer(out)
    w.writerow(
        "seed M4 candidate hand before bet points up moves dealer after place cost".split()
    )
    found = set()
    for row in csv.DictReader(f):
        if row["arm"] == "011":
            base = int(row["rank"])
        if row["arm"] != "111" or row["table"] != "8":
            continue
        tail = [
            x.split(":")
            for x in row["trail"].strip(";").split(";")
            if int(x.split(":")[0]) >= 93
        ]
        r = int(row["rank"])
        if r in found:
            continue
        if (r == 1 and base >= 4 and int(tail[-2][8]) >= 4) or (
            r == 6 and base <= 2 and int(tail[0][8]) <= 2
        ):
            found.add(r)
            for t in tail:
                w.writerow([row["seed"], base, r, *t])
        if len(found) == 2:
            break
    assert len(found) == 2
