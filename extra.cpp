#define EXTRA
#include "research.cpp"
#undef main
#include <numeric>
void checks() {
  Hand h[6]{};
  Belief e[6]{};
  for (int low : {1010, 1310}) {
    for (int i = 0; i < 5; i++) {
      h[i] = {1, 19};
      e[i].m = low + 20 * i;
    }
    Coupled m{};
    int a = m.choose(6, 1200, 100, 50, h, e, 5);
    assert(a == (low == 1010 ? ST : DB));
  }
  for (int i = 0; i < 5; i++)
    e[i].m = 1400;
  Coupled ties{};
  ties.choose(6, 1200, 100, 50, h, e, 5);
  assert(ties.val(0, 1000).rank == 4);
  assert(ties.val(0, 1401).rank == 5);
  for (int i = 0; i < 5; i++)
    e[i].m = 1;
  Coupled zero{};
  zero.choose(6, 1, 1, 16, h, e, 5);
  assert(zero.val(5, 0).rank == 5);
  e[1].var = 1e8;
  Coupled wide{};
  wide.choose(6, 1, 1, 16, h, e, 0);
  assert(wide.occupied[0].size() >= 3);
  Hand none[6]{};
  Coupled solo{};
  assert(solo.choose(6, 1200, 100, 50, none, e, 0) == DB);
  assert(policy(6, 16, 1, 1000, true, false) == SU &&
         policy(6, 16, 100, 1000, true, false) == ST);
  assert(abs(V[6][16].stay + .153699016) < 1e-8 &&
         abs(V[6][16].hit + .430926503) < 1e-8);
  for (int u = 1; u <= 10; u++)
    for (int t = 4; t <= 20; t++) {
      auto [v, a] = safeplay(u, t);
      assert(v <= max(V[u][t].stay, V[u][t].hit) + 1e-9);
      if (t >= 12)
        assert(a == ST);
    }
}
void swiss(int seed, bool upper, ostream &out) {
  mt19937 rng(seed);
  Seat population[30]{};
  int ids[30], scores[30]{};
  iota(ids, ids + 30, 0);
  shuffle(ids, ids + 30, rng);
  for (int i = 1; i < 30; i++) {
    int start = 83 + rng() % 17;
    if (i <= 12)
      population[i] = {0, start};
    else if (i <= 19)
      population[i] = {i % 2 ? 4 : 5, start};
    else if (i <= 26)
      population[i] = {3, start, 1020 + int(rng() % 400), 30 + int(rng() % 71)};
    else
      population[i] = {1, 1, 1 + int(rng() % 30)};
  }
  for (int r = 0; r < 5; r++) {
    stable_sort(ids, ids + 30,
                [&](int a, int b) { return scores[a] < scores[b]; });
    for (int k = 0; k < 30; k += 6)
      for (int j = 0; j < 20; j++) {
        Game g(rng(), 0, 1);
        int pos[] = {0, 1, 2, 3, 4, 5};
        shuffle(pos, pos + 6, rng);
        bool has = false;
        for (int i = 0; i < 6; i++) {
          int id = ids[k + pos[i]];
          g.seats[i] = population[id];
          if (id == 0) {
            g.hero = i;
            has = true;
          }
        }
        g.play(101, has && upper);
        for (int i = 0; i < 6; i++)
          scores[ids[k + pos[i]]] += g.rank(i);
      }
  }
  int rank = 1;
  for (int s : scores)
    rank += s < scores[0];
  out << seed << ',' << upper << ',' << scores[0] / 100. << ',' << rank << '\n';
}
int main(int argc, char **argv) {
  init();
  checks();
  ifstream f("train/policy.txt");
  int key, a;
  while (f >> key >> a)
    table[key] = a;
  if (argc == 1) {
    cout << "seed,upper,mean,place\n";
    for (int j = 0; j < 100; j++) {
      int seed = 70000000 + j;
      try {
        ostringstream pair;
        swiss(seed, false, pair);
        swiss(seed, true, pair);
        cout << pair.str();
      } catch (int) {
        cerr << seed << "\n";
      }
    }
  } else {
    tracing = true;
    for (int j = 0; j < 200; j++) {
      Game g(80000000 + j, j % 10, 2);
      for (auto x : g.seats)
        printf("%d %d %d %d ", x.type, x.start, x.target, x.limit);
      printf(",%d,", g.hero);
      g.play(101, true, 1, 1, -1, true);
      printf(",%d,%d,%s\n", g.rank(g.hero), g.cash[g.hero], g.trail.c_str());
    }
  }
}
