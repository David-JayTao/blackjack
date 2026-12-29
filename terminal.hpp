// 后手的策略按整手混合。缓存补牌后不允许再加倍或投降的终点分布。
using Mass = map<int, double>;
const Mass &finish_mass(int u, int h, bool ta) {
  static Mass cache[11][64][2];
  auto &m = cache[u][h][ta];
  if (m.empty()) {
    if (policy(u, h, 1, 1, false, ta) == ST)
      m[pt(h)] = 1;
    else
      for (int f = 1; f <= 10; f++)
        for (auto [t, w] : finish_mass(u, add(h, f), ta))
          m[t] += cp(f) * w;
  }
  return m;
}
Mass changes(int u, Hand x, int c, int d, bool later) {
  if (!later || x.bj)
    return {{x.delta(d), 1}};
  Mass m;
  for (bool ta : {false, true}) {
    int a = policy(u, x.h, x.b, c, true, ta);
    if (a == SU)
      m[-(x.b / 2)] += .5;
    if (a == ST)
      m[x.delta(d)] += .5;
    if (a == HT)
      for (auto [t, w] : finish_mass(u, x.h, ta)) {
        auto y = x;
        y.h = t;
        m[y.delta(d)] += .5 * w;
      }
    if (a == DB)
      for (int f = 1; f <= 10; f++) {
        auto y = x;
        y.dbl = true;
        y.h = add(x.h, f);
        m[y.delta(d)] += .5 * cp(f);
      }
  }
  return m;
}
struct EV {
  double rank = 0, cash = 0;
  void add_value(EV v, double p) {
    rank += p * v.rank;
    cash += p * v.cash;
  }
  bool beats(EV b) const {
    return rank > b.rank + 1e-12 ||
           (abs(rank - b.rank) <= 1e-12 && cash > b.cash + 1e-10);
  }
};
struct Coupled {
  int u, c, b, act[64];
  EV memo[64];
  Mass occupied[6];
  EV val(int d, int x) {
    double r = 5;
    for (auto [z, w] : occupied[d])
      if (z > (x <= 0 ? -1 : x))
        r -= w;
    return {r, double(x)};
  }
  EV freeze(int t, int factor) {
    EV v;
    for (int d = 0; d < 6; d++) {
      int sign = t > 21 ? -1 : (!d || t > 16 + d) ? 1 : t == 16 + d ? 0 : -1;
      v.add_value(val(d, c + factor * b * sign), p[u][d]);
    }
    return v;
  }
  EV best(int h) {
    if (act[h] >= 0)
      return memo[h];
    EV v = freeze(pt(h), 1);
    act[h] = ST;
    if (pt(h) < 21) {
      EV hit;
      for (int f = 1; f <= 10; f++)
        hit.add_value(best(add(h, f)), cp(f));
      if (hit.beats(v)) {
        act[h] = HT;
        v = hit;
      }
    }
    return memo[h] = v;
  }
  int choose(int up, int cash, int bid, int h, const Hand pub[],
             const Belief es[], int hero) {
    if (natural(h))
      return ST;
    u = up;
    c = cash;
    b = bid;
    fill(act, act + 64, -1);
    for (int i = 0; i < 6; i++)
      if (i != hero && pub[i].b) {
        // 5点离散近似，均值附近权重大，按公开基础注截断
        Mass prior;
        for (int j = -2; j <= 2; j++) {
          int base = max(pub[i].b, int(round(es[i].m + j * sqrt(es[i].var))));
          prior[base] += array<double, 5>{1, 4, 6, 4, 1}[j + 2] / 16.;
        }
        for (int d = 0; d < 6; d++) {
          Mass m;
          for (auto [base, w] : prior)
            for (auto [delta, pv] : changes(u, pub[i], base, d, i > hero)) {
              int z = base + delta;
              m[z <= 0 ? -1 : z] += w * pv;
            }
          for (auto [z, w] : m) {
            auto &a = occupied[d][z];
            a += (1 - a) * w;
          }
        }
      }
    EV v = best(h);
    int a = act[h];
    if (c >= 2 * b) {
      EV dbl;
      for (int f = 1; f <= 10; f++)
        dbl.add_value(freeze(pt(add(h, f)), 2), cp(f));
      if (dbl.beats(v)) {
        a = DB;
        v = dbl;
      }
    }
    EV su;
    for (int d = 0; d < 6; d++)
      su.add_value(val(d, c - b / 2), p[u][d]);
    return su.beats(v) ? SU : a;
  }
};
