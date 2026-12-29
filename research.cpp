#define main original_main
#include "pilot/pilot.cpp"
#undef main
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
using Clock = chrono::steady_clock;
map<int, int> table;
struct View {
  Belief e[6];
  int recent[5]{}, age = 100;
  double longbet = 1;
  // 只接收上手公开行动及自己可见的庄家结果
  void update(int me, const Hand h[], int up, int d, int t) {
    int peak = 0;
    for (int i = 0; i < 6; i++)
      if (i != me && h[i].b) {
        e[i].record(h[i], up, d);
        peak = max(peak, h[i].b);
      }
    recent[t % 5] = peak;
    longbet = .95 * longbet + .05 * peak;
    age = peak >= 5 ? 0 : age + 1;
  }
  Forecast project(int me, int n, const bool seated[]) const {
    Forecast f;
    for (int i = 0; i < 6; i++)
      if (i != me && seated[i])
        f.set(e[i], n);
    return f;
  }
  int key(int me, int c, int t, const bool seated[]) const {
    auto f = project(me, 101 - t, seated);
    double front = 1e12, back = 1e12, unc = 0;
    int ahead = 0;
    for (int i = 0; i < 6; i++)
      if (i != me && seated[i]) {
        double gap = e[i].m - c;
        if (gap > 0) {
          ahead++;
          front = min(front, gap);
        } else
          back = min(back, -gap);
        unc = max(unc, e[i].var);
      }
    vector<double> s(f.s, f.s + f.k);
    sort(s.begin(), s.end());
    double dist =
        (ahead ? front : back) / max(10., s.empty() ? 0. : s[s.size() / 2]);
    double shortbet = 0;
    for (int v : recent)
      shortbet += v / 5.;
    int style = age >= 5 ? 0 : shortbet > 2 * longbet ? 2 : 1;
    return t * 10000 +
           (ahead == 0   ? 0
            : ahead <= 2 ? 1
                         : 2) *
               1000 +
           (dist <= 1   ? 0
            : dist <= 3 ? 1
                        : 2) *
               100 +
           style * 10 + (unc >= 100);
  }
  int bid(int me, int c, int t, const bool seated[], int action) const {
    int n = 101 - t;
    auto f = project(me, n, seated);
    if (!f.k || action == 1)
      return 1;
    int b = f.bet(c, n);
    vector<double> high;
    int near = 1 << 29;
    for (int i = 0; i < f.k; i++) {
      high.push_back(f.m[i] + .75 * f.s[i]);
      int gap = ceil(f.m[i] + .25 * f.s[i]) - c;
      if (gap > 0)
        near = min(near, gap);
    }
    sort(high.begin(), high.end());
    if (action == 2)
      b = max(b, int(ceil(high[(3 * f.k - 1) / 4])) - c);
    if (action == 3)
      b = near == (1 << 29) ? 1 : min(near, (c + 3) / 4);
    return max(1, min(b, c - 2 * n));
  }
};
int lookup(int key) {
  for (int k : {key, key / 100 * 100 + 99, key / 1000 * 1000 + 999})
    if (table.count(k))
      return table.at(k);
  return 0;
}
pair<double, int> safeplay(int u, int h) {
  auto q = V[u][h];
  if (pt(h) >= 21 || (!(h & 32) && pt(h) >= 12))
    return {q.stay, ST};
  static pair<double, int> memo[11][64];
  static bool done[11][64];
  if (!done[u][h]) {
    double hit = 0;
    for (int a = 1; a <= 10; a++)
      hit += cp(a) * safeplay(u, add(h, a)).first;
    memo[u][h] =
        hit > q.stay ? make_pair(hit, int(HT)) : make_pair(q.stay, int(ST));
    done[u][h] = true;
  }
  return memo[u][h];
}
#include "terminal.hpp"
struct Seat {
  int type = 0, start = 93, target = 0, limit = 100;
  // 0 M4, 1 固定, 2 助教, 3 冲刺, 4 跟注, 5 反超, 6 比例
  int bet(int i, int c, int t, const View &v, const bool seated[],
          int action) const {
    if (type == 1)
      return target;
    if (type == 2)
      return min(100, c);
    if (type == 6)
      return max(1, c / target);
    if (t < start)
      return 1;
    if (type == 3)
      return max(1, min({target - c, c - 1, max(1, c * limit / 100)}));
    int b = v.bid(i, c, t, seated, action);
    for (int j = 0; j < 6; j++)
      if (i != j && seated[j] && v.e[j].last >= 5) {
        if (type == 4)
          b = max(b, v.e[j].last / 2);
        if (type == 5)
          b = max(b, int(ceil(v.e[j].m + 1 - c)));
      }
    return max(1, min(b, c - 2 * (101 - t)));
  }
};
Seat opponent(int k, int j, int split, mt19937 &rng) {
  auto draw = [&](int n) { return int(rng() % n); };
  int goal = split == 1 ? 1040 + draw(160) : 1000 + 100 * split + draw(100);
  int start = split == 1   ? 87 + draw(8)
              : split == 2 ? 90 + draw(6)
                           : 96 + draw(3);
  switch (k) {
  case 0:
    return {1, 1, 1};
  case 1:
    return {1, 1, split * 4 + draw(3)};
  case 2:
    return {2};
  case 3:
    if (j == 4)
      return {2};
    if (j == 3)
      return {6, 1, 10 + split * 5};
    return {1, 1, 1 + j * j * (3 + split)};
  case 4:
    if (j < 2)
      return {0, start};
    if (j == 2)
      return {2};
    if (j == 3)
      return {1, 1, 5 * split};
    break;
  case 5:
    break;
  case 6:
    return {3, 97 + draw(3), goal, 30 + draw(71)};
  case 7:
    return {0, start};
  case 8:
    return {};
  case 9:
    return {split == 3 ? 5 : 4, start};
  }
  return {3, 80 + draw(16), goal, 20 + draw(81)};
}
struct Game {
  Shoe shoe{};
  Seat seats[6]{};
  View view[6]{};
  int cash[6], out[6]{}, hero = 0, t = 1, action = 0;
  bool prev[6];
  double mae = 0, cost = 0;
  int count = 0, seen = 0, gates = 0;
  string trail;
  Game(int seed, int k, int split) {
    mt19937 rng(seed + 901);
    shoe.g.seed(seed);
    shoe.reset();
    int ids[] = {0, 1, 2, 3, 4, 5};
    shuffle(ids, ids + 6, shoe.g);
    for (int i = 0; i < 6; i++) {
      cash[i] = 1000;
      prev[i] = true;
      if (ids[i] == 0)
        hero = i;
      else
        seats[i] = opponent(k, ids[i] - 1, split, rng);
    }
  }
  int key() const { return view[hero].key(hero, cash[hero], t, prev); }
  int rank(int a) const {
    int z[6];
    for (int i = 0; i < 6; i++)
      z[i] = cash[i] + out[i];
    int r = 1;
    for (int i = 0; i < 6; i++)
      if (z[i] > z[a] && find(z, z + i, z[i]) == z + i)
        r++;
    return r;
  }
  // 每手先统一下注，再发牌。手内 hand 仅含开局和已经完成的动作。
  void step(int lower = 1, int end = 1, bool log = false) {
    Hand h[6]{};
    int peak[6]{}, n = 101 - t;
    for (int i = 0; i < 6; i++)
      if (!out[i]) {
        int b =
            seats[i].bet(i, cash[i], t, view[i], prev, i == hero ? action : 0);
        h[i].b = b > cash[i] ? cash[i] : max(1, b);
        for (int j = 0; j < 6; j++)
          if (i != j)
            peak[j] = max(peak[j], h[i].b);
      }
    for (int i = 0; i < 6; i++)
      if (!out[i]) {
        int a = shoe.pick();
        h[i].h = add(add(0, a), shoe.pick());
        h[i].bj = natural(h[i].h);
      }
    int u = shoe.pick(), dealer = add(add(0, u), shoe.pick()), d = 6;
    int initial = h[hero].h, before = cash[hero];
    string moves;
    double kcost = -1;
    if (!natural(dealer)) {
      for (int i = 0; i < 6; i++)
        if (!out[i]) {
          auto &x = h[i];
          int c = cash[i], b = x.b, kind = seats[i].type;
          bool dynamic = kind == 0 || kind == 4 || kind == 5;
          int l = i == hero ? lower : 1, terminal = i == hero ? end : 1;
          bool watch = dynamic && b == 1 && peak[i] >= 5 && t < 100;
          bool first = true;
          Last last{};
          Coupled model{};
          while (true) {
            int a = policy(u, x.h, b, c, first, kind == 2);
            bool can = c - 2 * b >= 2 * (n - 1) + 1;
            if (dynamic && t == 100 && terminal) {
              if (terminal == 1)
                a = first ? last.choose(u, c, b, x.h, h, view[i].e, i)
                          : last.act[x.h];
              else
                a = first ? model.choose(u, c, b, x.h, h, view[i].e, i)
                          : model.act[x.h];
            } else if (dynamic) {
              if (first && a == DB && !can)
                a = policy(u, x.h, b, b, true, false);
              if (watch && !x.bj) {
                auto [v, m] = safeplay(u, x.h);
                if (first) {
                  auto q = V[u][x.h];
                  if (can && (pt(x.h) <= 11 || x.h >= 32) && q.db > v) {
                    v = q.db;
                    m = DB;
                  }
                  if (i == hero) {
                    kcost = max({0., q.stay, q.hit, can ? q.db : -2.}) - v;
                    cost += kcost;
                    gates++;
                  }
                }
                if (l == 2)
                  a = m;
                if (l == 1 &&
                    (a == SU || (a == HT && pt(x.h) >= 12 && x.h < 32)))
                  a = ST;
              }
            }
            if (log && i == hero)
              moves += "SHDX"[a];
            if (a == SU) {
              x.sur = true;
              break;
            }
            if (a == ST)
              break;
            x.h = add(x.h, shoe.pick());
            first = false;
            if (a == DB) {
              x.dbl = true;
              break;
            }
            if (pt(x.h) > 21)
              break;
          }
        }
      while (pt(dealer) < 17)
        dealer = add(dealer, shoe.pick());
      d = pt(dealer) > 21 ? 0 : pt(dealer) - 16;
    }
    for (int i = 0; i < 6; i++) {
      prev[i] = !out[i];
      if (out[i])
        continue;
      cash[i] += h[i].delta(d);
      bool visible = d == 6 || (!h[i].sur && pt(h[i].h) <= 21);
      if (seats[i].type == 0 || seats[i].type >= 4)
        view[i].update(i, h, u, visible ? d : -1, t);
      if (i == hero)
        seen += visible;
      if (d != 6 && cash[i] <= 0)
        out[i] = t - 101;
    }
    if (!out[hero] && t < 100)
      for (int j = 0; j < 6; j++)
        if (j != hero && prev[j]) {
          mae += abs(cash[j] - view[hero].e[j].m);
          count++;
        }
    if (log && (t >= 93 || kcost >= 0)) {
      ostringstream s;
      s << t << ':' << before << ':' << h[hero].b << ':' << pt(initial) << ':'
        << u << ':' << moves << ':' << d << ':' << cash[hero] << ':'
        << rank(hero) << ':' << kcost << ';';
      trail += s.str();
    }
    if (d != 6 && shoe.left <= 60)
      shoe.reset();
    t++;
  }
  void play(int until, bool upper, int lower = 1, int end = 1, int force = -1,
            bool log = false) {
    while (t < until) {
      if (t == 93 || t == 97 || t == 100) {
        action = force >= 0 ? force : upper ? lookup(key()) : 0;
        force = -1;
      }
      step(lower, end, log);
    }
  }
};

struct Bucket {
  int n = 0;
  double sum[4]{}, sq[4]{};
  void add(const int r[]) {
    n++;
    for (int a = 0; a < 4; a++) {
      int d = r[0] - r[a];
      sum[a] += d;
      sq[a] += d * d;
    }
  }
};
void train(int N) {
  ofstream raw("train/branches.csv"), q("train/q.csv"),
      policyfile("train/policy.txt");
  raw << "seed,table,key,r0,r1,r2,r3\n";
  q << "key,n,action,gain,se,choice\n";
  for (int gate : {100, 97, 93}) {
    map<int, Bucket> bins;
    for (int j = 0; j < N; j++) {
      int seed = 10000000 + gate * 10000 + j;
      mt19937 rng(seed + 99);
      int k = j % 2 ? 7 + rng() % 3 : rng() % 7;
      try {
        Game g(seed, k, 1);
        g.play(93, false);
        if (gate > 93)
          g.play(97, false, 1, 1, (j / 2) % 2 == 0 ? 0 : rng() % 4);
        if (gate > 97)
          g.play(100, false, 1, 1, (j / 2) % 2 == 0 ? 0 : rng() % 4);
        if (j < 20) {
          Game full(seed, k, 1);
          full.play(101, true);
          Game snap(seed, k, 1);
          snap.play(gate, true);
          auto copy = snap;
          copy.play(101, true);
          assert(full.shoe.g == copy.shoe.g &&
                 equal(full.cash, full.cash + 6, copy.cash));
          copy = snap;
          copy.cash[(copy.hero + 1) % 6] += 400;
          copy.shoe.g.seed(11);
          assert(copy.key() == snap.key());
        }
        int key = g.key(), r[4];
        for (int a = 0; a < 4; a++) {
          Game branch = g;
          branch.play(101, true, 1, 1, a);
          r[a] = branch.rank(g.hero);
        }
        for (int b : {key, key / 100 * 100 + 99, key / 1000 * 1000 + 999})
          bins[b].add(r);
        raw << seed << ',' << k << ',' << key;
        for (int v : r)
          raw << ',' << v;
        raw << '\n';
      } catch (int) {
        cerr << "train," << seed << '\n';
      }
    }
    for (auto &[key, b] : bins) {
      double best = 0;
      int choice = 0;
      for (int a = 0; a < 4; a++) {
        double m = b.sum[a] / b.n,
               se = sqrt(max(0., b.sq[a] / b.n - m * m) / max(1, b.n - 1));
        if (b.n >= 50 && m > se && m > best) {
          best = m;
          choice = a;
        }
        q << key << ',' << b.n << ',' << a << ',' << m << ',' << se << ','
          << choice << '\n';
      }
      if (choice) {
        policyfile << key << " " << choice << "\n";
        table[key] = choice;
      }
    }
  }
}
#ifndef EXTRA
int main(int argc, char **argv) {
  init();
  string phase = argv[1];
  int N = atoi(argv[2]);
  if (phase == "train") {
    train(N);
    return 0;
  }
  ifstream f("train/policy.txt");
  int key, a;
  while (f >> key >> a)
    table[key] = a;
  int split = phase == "blind" ? 3 : 2;
  cout << "table,seed,arm,rank,cash,seen,mae,cost,gates,us,trail\n";
  for (int k = 0; k < 10; k++)
    for (int j = 0; j < N; j++) {
      int seed = split * 10000000 + k * 100000 + j;
      try {
        Game base(seed, k, split);
        ostringstream lines;
        for (int i = 3; i < argc; i++) {
          string arm = argv[i];
          Game g = base;
          auto begin = Clock::now();
          if (arm == "M0")
            g.seats[g.hero] = {3, 93, 1150};
          if (arm == "one")
            g.seats[g.hero] = {1, 1, 1};
          if (arm == "TA")
            g.seats[g.hero] = {2};
          bool custom = arm.size() == 3 && isdigit(arm[0]);
          g.play(101, custom && arm[0] == '1', custom ? arm[1] - 48 : 1,
                 custom ? arm[2] - 48 : 1, -1, true);
          double us =
              chrono::duration<double, micro>(Clock::now() - begin).count();
          lines << k << ',' << seed << ',' << arm << ',' << g.rank(g.hero)
                << ',' << g.cash[g.hero] << ',' << g.seen << ','
                << g.mae / max(1, g.count) << ',' << g.cost << ',' << g.gates
                << ',' << us << ',' << g.trail << '\n';
        }
        cout << lines.str();
      } catch (int) {
        cerr << phase << "," << seed << "\n";
      }
    }
}
#endif
