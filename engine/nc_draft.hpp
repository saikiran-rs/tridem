// engine/nc_draft.hpp - what to guess before the next checked step, and how much of it.
//
// Two sources of guesses: the model's MTP head (one token at a time, each with the probability it gave its pick), and text
// the conversation already contains (code being edited, names, quotes).  Every guess is checked by the model, so nothing in
// here can change an answer; it only decides how many rows the next step carries.
//
//   RepeatFinder  finds the longest earlier occurrence of a conversation's last tokens, with hash chains as in LZ77 coders
//   DraftPlan     learns while running how often guesses hold and what a step costs, and picks the number of guesses that
//                 gives the most tokens per second on this machine
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nc {

class RepeatFinder {
public:
    static constexpr int GRAM = 4, LONGEST = 64, TRIES = 24;
    int size() const { return (int) tok_.size(); }
    void clear() { cut(0); }
    // make the text equal to v[0, n): keeps the common start, so a chat that goes on costs only its new part
    void sync(const int* v, int n) {
        int same = 0;
        while (same < n && same < size() && tok_[(size_t) same] == v[same]) ++same;
        cut(same);
        for (int i = same; i < n; ++i) add(v[i]);
    }
    void add(int t) {
        if (head_.empty()) head_.assign((size_t) 1 << BITS, -1);
        tok_.push_back(t);
        const int i = size() - 1;
        if (i < GRAM - 1) { prev_.push_back(-1); return; }
        int& h = head_[key(i)];
        prev_.push_back(h); h = i;
    }
    // guesses for the tokens after the text: up to k into out; matched = how many last tokens the earlier place shares
    int guess(int k, int n_vocab, int* out, int& matched) const {
        matched = 0;
        const int last = size() - 1;
        if (last < GRAM) return 0;
        int best = -1, c = prev_[(size_t) last];
        for (int t = 0; c >= 0 && t < TRIES && matched < LONGEST; ++t, c = prev_[(size_t) c]) {
            int m = 0;
            while (m < LONGEST && m <= c && tok_[(size_t) (c - m)] == tok_[(size_t) (last - m)]) ++m;
            if (m >= GRAM && m > matched) { matched = m; best = c; }
        }
        if (best < 0) return 0;
        int n = 0;
        for (; n < k; ++n) {   // past the end of the text the guesses themselves go on (a repeating pattern)
            const int at = best + 1 + n, t = at <= last ? tok_[(size_t) at] : out[at - last - 1];
            if (t < 0 || t >= n_vocab) break;   // a picture's row is not a token
            out[n] = t;
        }
        return n;
    }

private:
    static constexpr int BITS = 16;
    std::vector<int> tok_, prev_, head_;   // prev_[i]: the place before i with the same key
    size_t key(int i) const {
        uint64_t h = 0;
        for (int j = 0; j < GRAM; ++j) h = (h + (uint32_t) tok_[(size_t) (i - j)] + 1) * 0x9E3779B97F4A7C15ull;
        return (size_t) (h >> (64 - BITS));
    }
    void cut(int n) {   // newest first, so every chain is again what it was at that length
        for (int i = size() - 1; i >= n; --i) if (i >= GRAM - 1) head_[key(i)] = prev_[(size_t) i];
        tok_.resize((size_t) n); prev_.resize((size_t) n);
    }
};

class DraftPlan {
public:
    double fixed_bar = 0;   // > 0: this bar instead of the learned one
    DraftPlan() {
        for (auto& d : head_) for (int b = 0; b < 10; ++b) d[b] = 0.15 + 0.08 * b;
        const double r[5] = {0.45, 0.6, 0.75, 0.88, 0.95};
        std::copy(r, r + 5, rep_);
    }
    // how often a guess of the MTP head holds: number j in a row, picked with probability p
    double hold(int j, float p) const { return head_[depth(j)][bucket(p)]; }
    void saw(int j, float p, bool ok) {
        double& a = head_[depth(j)][bucket(p)]; a += 0.04 * ((ok ? 1 : 0) - a);
        double& m = mean_[depth(j)]; m += 0.02 * ((ok ? 1 : 0) - m);
    }
    double usual(int j) const { return mean_[depth(j)]; }
    double hold_repeat(int matched) const { return rep_[len(matched)]; }
    void saw_repeat(int matched, bool ok) { double& a = rep_[len(matched)]; a += 0.04 * ((ok ? 1 : 0) - a); }

    // one more row is worth its time when the chance that it yields a token is above this
    double bar() const {
        if (fixed_bar > 0) return fixed_bar;
        if (n_ < 40) return 0.45;
        return std::clamp(slope() * rate_, 0.25, 0.7);
    }
    // repeated text: how many of k guesses to check, 0 = let the MTP head guess
    int repeat_rows(int matched, int k) const {
        const double a = hold_repeat(matched), b = bar();
        double p = a, sum = 0; int n = 0;
        while (n < k && p > b) { sum += p; p *= a; ++n; }
        if (n == 0) return 0;
        if (n_ < 40) return a >= 0.75 ? n : 0;
        return (1 + sum) / step_ms(1 + n) > rate_ ? n : 0;
    }
    // one finished step: rows checked, tokens gained, its time
    void step(int rows, int tokens, double ms, bool drafted_by_head) {
        if (n_ > 40 && ms > 4 * step_ms(rows)) return;   // a hiccup, not a step
        ++n_;
        if (!drafted_by_head) return;                    // steps with repeated text skip the head: another cost, another gain
        const double k = 0.99;
        s_ = s_ * k + 1; sx_ = sx_ * k + rows; sxx_ = sxx_ * k + (double) rows * rows; sy_ = sy_ * k + ms; sxy_ = sxy_ * k + rows * ms;
        st_ = st_ * k + tokens;
        rate_ = st_ / sy_;
    }
    double rate() const { return rate_; }                // tokens per ms with the head's guesses
    double slope() const {                               // ms one more row costs
        if (s_ < 5) return 2;
        const double mx = sx_ / s_, my = sy_ / s_, var = sxx_ / s_ - mx * mx, lo = 0.05 * my, hi = 0.35 * my;
        // little spread says little about the slope: pull it towards a typical 15 % of a step
        return std::clamp((sxy_ / s_ - mx * my + 0.1 * 0.15 * my) / (var + 0.1), lo, hi);
    }
    double step_ms(int rows) const { return s_ < 1 ? 15 : sy_ / s_ + slope() * (rows - sx_ / s_); }

private:
    static int depth(int j) { return std::min(j, 3); }
    static int bucket(float p) { return p > 0 ? std::min(9, (int) (p * 10)) : 0; }
    static int len(int m) { return m < 6 ? 0 : m < 9 ? 1 : m < 16 ? 2 : m < 32 ? 3 : 4; }
    double head_[4][10], mean_[4] = {0.7, 0.7, 0.7, 0.7}, rep_[5];
    double s_ = 0, sx_ = 0, sxx_ = 0, sy_ = 0, sxy_ = 0, st_ = 0, rate_ = 0;
    long n_ = 0;
};

}  // namespace nc
