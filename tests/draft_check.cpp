// tests/draft_check.cpp - the guessing logic (engine/nc_draft.hpp), no card needed.
//   g++ -std=c++17 -O2 -I engine tests/draft_check.cpp -o tests/build/draft_check && tests/build/draft_check
#include "nc_draft.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
using namespace nc;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); if (++fails > 20) std::exit(1); } } while (0)

int main() {
    std::mt19937 rng(7);
    // 1. the finder against a plain search, through random edits (cut back, go on), small alphabet so repeats are common
    long found = 0, cases = 0;
    for (int run = 0; run < 60; ++run) {
        RepeatFinder f; std::vector<int> v;
        const int alphabet = run % 3 == 0 ? 3 : run % 3 == 1 ? 12 : 60;
        for (int step = 0; step < 120; ++step) {
            if (rng() % 4 == 0 && !v.empty()) v.resize(rng() % v.size());
            for (int n = (int) (rng() % 12); n > 0; --n) v.push_back(rng() % 50 == 0 ? -5 : (int) (rng() % alphabet));
            if (rng() % 5 == 0 && v.size() > 40) for (int i = 0; i < 20; ++i) v.push_back(v[v.size() - 37]);
            f.sync(v.data(), (int) v.size());
            int out[7], m = 0; const int k = f.guess(7, 1000, out, m), last = (int) v.size() - 1;
            int longest = 0;
            for (int c = last - 1; c >= 0; --c) { int l = 0; while (l < 64 && l <= c && v[c - l] == v[last - l]) ++l; longest = std::max(longest, l); }
            ++cases;
            CHECK(m <= longest, "match %d longer than the longest %d", m, longest);
            if (alphabet == 60) CHECK(longest < 4 ? m == 0 : m == longest, "match %d, plain search %d", m, longest);
            if (!m) { CHECK(k == 0, "guesses without a match"); continue; }
            ++found;
            // the guesses follow some place that shares m tokens
            bool ok = false;
            for (int c = last - 1; c >= 0 && !ok; --c) {
                int l = 0; while (l < 64 && l <= c && v[c - l] == v[last - l]) ++l;
                if (l != m) continue;
                std::vector<int> w = v; int n = 0;
                for (; n < 7; ++n) { const int t = w[(size_t) (c + 1 + n)]; if (t < 0) break; w.push_back(t); }
                ok = n == k; for (int j = 0; j < k && ok; ++j) ok = w[v.size() + j] == out[j];
            }
            CHECK(ok, "guesses do not follow a match");
        }
    }
    std::printf("finder: %ld texts, %ld with a match, as a plain search\n", cases, found);
    // 2. the plan on a simulated machine: it should come near the best fixed bar, whatever a row costs
    for (double row : {0.8, 2.5, 6.0}) {
        auto run = [&](double bar) {
            DraftPlan p; p.fixed_bar = bar; std::mt19937 g(5); std::uniform_real_distribution<double> u(0, 1); double ms = 0; long tok = 0;
            for (int s = 0; s < 40000; ++s) {
                double ch = 1; int made = 0, keep = 0; float pr[8]; bool hold[8];
                const double mood = u(g) < 0.6 ? 0.9 : 0.35;   // easy and hard text
                for (int j = 0; j < 4; ++j) {
                    pr[j] = (float) std::clamp(mood + 0.2 * (u(g) - 0.5), 0.01, 0.99); hold[j] = u(g) < pr[j]; made = j + 1;
                    const double a = ch * p.hold(j, pr[j]); if (a < p.bar()) break;
                    ch = a; keep = j + 1; if (a * p.usual(j + 1) <= p.bar()) break;
                }
                int m = 1; for (int j = 0; j < keep && hold[j]; ++j) ++m;
                for (int j = 0; j < made && j < m; ++j) { p.saw(j, pr[j], hold[j]); if (!hold[j]) break; }
                const double t = (11 + row * (keep + 1) + 0.5 * made) * (0.9 + 0.2 * u(g)); ms += t; tok += m; p.step(keep + 1, m, t, true);
            }
            return tok / ms * 1000;
        };
        double best = 0, at = 0; for (double b = 0.1; b < 0.95; b += 0.05) { const double r = run(b); if (r > best) best = r, at = b; }
        const double learned = run(0), always = run(1e-6);
        std::printf("plan: a row costs %.1f ms: learned %.1f tokens/s, best fixed bar (%.2f) %.1f, always 4 guesses %.1f\n", row, learned, at, best, always);
        CHECK(learned > 0.97 * best, "learned bar too far from the best");
    }
    // 3. repeated text: a long match is used, a short one that keeps failing is not
    DraftPlan p; for (int i = 0; i < 200; ++i) p.step(2 + i % 3, 2, 12 + 2 * (i % 3), true);
    CHECK(p.repeat_rows(40, 7) >= 5, "long match: %d", p.repeat_rows(40, 7));
    for (int i = 0; i < 100; ++i) p.saw_repeat(4, false);
    CHECK(p.repeat_rows(4, 7) == 0, "failing short match used");
    std::printf(fails ? "FAILED (%d)\n" : "ALL PASSED\n", fails); return fails ? 1 : 0;
}
