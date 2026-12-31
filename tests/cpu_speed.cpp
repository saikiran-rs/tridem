// tests/cpu_speed.cpp - one core's speed on experts in RAM, per format (ms per expert half, for 1 and 2 token rows)
//   g++ -std=c++17 -O3 -march=x86-64-v3 -fopenmp -I engine -I tests tests/cpu_speed.cpp -o cpu_speed -lpthread
#include <chrono>
#include <cstdio>
#include "nc_cpu.cpp"
#include "random_half.hpp"
int main() {
    std::mt19937 rng(3); const int N = 60, nb = LATENT / 32;   // N copies: far beyond the caches
    for (int f = 0; f < N_EXP_FMT; ++f) {
        const auto h = random_half(f, rng, false); const size_t sz = (size_t) half_bytes(f); std::vector<uint8_t> pool(sz * N + 64);
        uint8_t* base = pool.data() + (64 - (uintptr_t) pool.data() % 64) % 64; for (int i = 0; i < N; ++i) std::memcpy(base + i * sz, h.data(), sz);
        std::vector<int8_t> xq((size_t) nb * 32 * 2, 3); std::vector<float> xd((size_t) nb * 8 * 2, 0.01f); double ms[2]; float sink = 0;
        for (int nt = 1; nt <= 2; ++nt) {
            const int8_t* xp[2] = {xq.data(), xq.data() + nb * 32}; const float* dp[2] = {xd.data(), xd.data() + nb * 8}; double best = 1e9;
            for (int rep = 0; rep < 4; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < N; ++i) for (int64_t r = 0; r < HALF_BLK / nb; ++r) { float acc[2] = {}; row_dot_i8(f, base + i * sz, r, nb, xp, dp, nt, acc); sink += acc[0]; }
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N);
            }
            ms[nt - 1] = best;
        }
        std::printf("%-8s %4.2f MB: %.3f ms, 2 rows %.3f ms, %.1f GB/s%s\n", NAME[f], sz / 1e6, ms[0], ms[1], sz / ms[0] / 1e6, sink == 1.f ? "!" : "");
    }
}
