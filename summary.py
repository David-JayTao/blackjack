import numpy as np, gzip, csv, sys
from collections import defaultdict


def report(file):
    data = defaultdict(lambda: defaultdict(list))
    with gzip.open(file, "rt") as src:
        for r in csv.DictReader(src):
            data[r["arm"]][int(r["table"])].append(
                [float(r[k]) for k in "seed rank cash seen mae cost gates us".split()]
            )
    rng = np.random.default_rng(37)
    groups = [[0, 1, 2], [3, 4], [5, 6], [7, 8, 9]]
    weights = np.array([0.2, 0.25, 0.25, 0.3])
    with open(file[:-7] + ".summary.csv", "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            "arm scope n rank first zero seen mae cost gates us delta lo hi".split()
        )
        ref = None
        for arm, t in data.items():
            arrays = [np.asarray(t[i]) for i in range(10)]
            if ref is None:
                ref = arrays
            means = []
            boots = []
            for i, (x, y) in enumerate(zip(arrays, ref)):
                assert np.array_equal(x[:, 0], y[:, 0])
                diff = x[:, 1] - y[:, 1]
                # 各桌独立抽整局种子，同一局所有动作共享索引
                boot = rng.choice(diff, (2000, len(diff))).mean(axis=1)
                means.append(
                    np.r_[
                        x[:, 1].mean(),
                        (x[:, 1] == 1).mean(),
                        (x[:, 2] <= 0).mean(),
                        x[:, 3:].mean(axis=0),
                        diff.mean(),
                    ]
                )
                boots.append(boot)

            def emit(label, idx, wt=None):
                m = np.average(np.array(means)[idx], axis=0, weights=wt)
                ci = np.quantile(
                    np.average(np.array(boots)[idx], axis=0, weights=wt), [0.025, 0.975]
                )
                row = [
                    arm,
                    label,
                    sum(len(arrays[i]) for i in idx),
                    *np.round(np.r_[m, ci], 6),
                ]
                w.writerow(row)
                if label in ("macro", "strong"):
                    print(",".join(map(str, row)))

            for i in range(10):
                emit(i, [i])
            for name, g in zip(["fixed", "mix", "rush", "strong"], groups):
                emit(name, g)
            for label, ws in [("macro", weights), ("equal", [0.25] * 4)]:
                emit(
                    label,
                    list(range(10)),
                    [v / len(g) for v, g in zip(ws, groups) for _ in g],
                )
            emit("new", [1, 3, 4, 5, 6, 7, 9])


for file in sys.argv[1:]:
    report(file)
