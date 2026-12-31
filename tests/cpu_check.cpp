// tests/cpu_check.cpp - checks the CPU kernels of whichever SIMD path this binary was built for (avx512 / avx2):
//   1. the engine's sampler against its own scalar branches (exact token ids)
//   2. the int8 block quantizer against a scalar copy of the same rule (bit-exact)
//   3. the int8 row dots of every expert format against a float64 dot with the reference decoder's weights
//   4. whole MoE layers (CpuExperts::run, 1-8 rows, 1/10/11 workers) against a float64 model without quantization
//   5. the experts a prompt leaves to the CPU (CpuExperts::run_prompt), every layout it accepts, against the same float64 model
// `cpu_check dump FILE` also writes the layer outputs, so two builds can be compared (tests/compare_dumps.py).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "nc_cpu.cpp"
#include "random_half.hpp"
#include "sampler_gen.hpp"

using namespace nc;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); if (++fails > 20) std::exit(1); } } while (0)

static double e8m0d(uint8_t e) { return std::ldexp(1.0, (int) e - 128); }
static double relu2cd(double x) { if (x <= 0) return 0; x = RELU_CLAMP * std::tanh(x / RELU_CLAMP); return x > 0 ? x * x : 0; }

int main(int argc, char** argv) {
#ifndef NO_CPU_PATH
    std::printf("CPU path: %s\n", cpu_path());
#else
    std::printf("CPU path: original source\n");
#endif
    std::mt19937 rng(20261219);

    // 1. sampler
    {
        std::vector<float> l(N_VOCAB);
        int n = 0;
        for (int t = 0; t < 256; ++t) {
            simd::Sampler a; ref::Sampler b;
            a.seed = b.seed = rng();
            a.temp = b.temp = (t % 7 == 0 ? 0.f : (t % 13 + 1) / 10.f);
            a.min_p = b.min_p = (t % 3 == 0 ? 0.f : 0.005f);
            if (t % 9 == 0) a.top_p = b.top_p = .95f;
            for (auto& v : l) v = (t % 8 == 0 ? 0.f : (int) (rng() % 100000) / 4096.f);
            if (t % 11 == 0) l[rng() % N_VOCAB] = 1e4f;              // one clear winner
            if (t % 17 == 0) { l[5] = l[N_VOCAB - 3] = 2e4f; }        // a tie: the lower id wins
            const int x = a.sample(l.data(), t), y = b.sample(l.data(), t);
            CHECK(x == y, "sampler case %d: simd %d scalar %d", t, x, y);
            ++n;
        }
        std::printf("sampler: %d full-vocabulary cases compared\n", n);
    }
#if defined(NC_I8)
    // 2. quantizer
    {
        int n = 0;
        for (int t = 0; t < 2000; ++t) {
            float x[LATENT];
            const float scale = std::ldexp(1.f, (int) (rng() % 40) - 20);
            for (auto& v : x) v = (t % 50 == 0) ? 0.f : ((int) (rng() % 200001) - 100000) / 100000.f * scale;
            if (t % 7 == 0) x[rng() % LATENT] = -scale * 3;
            alignas(64) int8_t q[LATENT]; alignas(64) float d[(LATENT / 64) * 16];
            quant_pairs(x, LATENT, q, d);
            for (int b = 0; b < LATENT / 32; ++b) {
                float am = 0; for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(x[b * 32 + j]));
                const float inv = am > 0.f ? 127.f / am : 0.f;
                for (int j = 0; j < 32; ++j) {
                    const int want = (int) std::nearbyint(x[b * 32 + j] * inv);
                    const int pos = (b >> 1) * 64 + (b & 1) * 16 + (j < 16 ? j : 32 + j - 16);
                    CHECK(q[pos] == want, "quant case %d block %d value %d: %d want %d", t, b, j, q[pos], want);
                }
                const float* dp = d + (b >> 1) * 16 + (b & 1) * 4;
                for (int r = 0; r < 4; ++r) CHECK(dp[r] == am / 127.f && dp[8 + r] == am / 127.f, "quant scale case %d block %d", t, b);
            }
            ++n;
        }
        std::printf("quantizer: %d vectors bit-exact\n", n);
    }
    // 3. row dots on the quantized activations, every format
    for (int f = 0; f < N_EXP_FMT; ++f) {
        int n = 0; double worst = 0;
        for (int odd = 0; odd < 2; ++odd) {
            const std::vector<uint8_t> half = random_half(f, rng, odd != 0); const std::vector<float> w = floats(f, half.data());
            for (int nb : {LATENT / 32, FF_EXP / 32}) for (int t = 0; t < 120; ++t) {
                const int64_t r = t == 0 ? HALF_BLK / nb - 1 : rng() % (HALF_BLK / nb);
                const int nt = 1 + t % MAXT_CPU;
                std::vector<std::vector<int8_t>> xq(nt, std::vector<int8_t>(nb * 32));
                std::vector<std::vector<float>> xd(nt, std::vector<float>((nb / 2) * 16)), xf(nt, std::vector<float>(nb * 32));
                const int8_t* xp[MAXT_CPU]; const float* dp[MAXT_CPU];
                for (int k = 0; k < nt; ++k) {
                    for (auto& v : xf[k]) v = ((int) (rng() % 20001) - 10000) / 1000.f;
                    quant_pairs(xf[k].data(), nb * 32, xq[k].data(), xd[k].data());
                    xp[k] = xq[k].data(); dp[k] = xd[k].data();
                }
                float acc[MAXT_CPU] = {}; row_dot_i8(f, half.data(), r, nb, xp, dp, nt, acc);
                for (int k = 0; k < nt; ++k) {
                    double want = 0, mag = 0;
                    for (int b = 0; b < nb; ++b) for (int j = 0; j < 32; ++j) {
                        const int pos = (b >> 1) * 64 + (b & 1) * 16 + (j < 16 ? j : 32 + j - 16);
                        const double v = (double) w[(size_t) (r * nb + b) * 32 + j] * xq[k][pos] * xd[k][(b >> 1) * 16 + (b & 1) * 4]; want += v; mag += std::fabs(v);
                    }
                    const double rel = std::fabs(acc[k] - want) / (mag > 0 ? mag : 1); worst = std::max(worst, rel);
                    CHECK(rel < 2e-6, "%s row dot nb %d case %d row %d: %g want %g", NAME[f], nb, t, k, acc[k], want);
                }
                ++n;
            }
        }
        std::printf("row dot %-8s %d rows of 1-16 vectors, worst rel error %.2e (vs the summed magnitudes)\n", NAME[f], n, worst);
    }
#endif
    // 4. whole layers (own random stream, so every build sees the same inputs whatever it checked above)
    {
        std::mt19937 rng(424242);
        std::vector<float> dump;
        double worst = 0; int n = 0;
        const int LAY[13][2] = {{0, 0}, {0, 2}, {0, 1}, {1, 0}, {1, 2}, {3, 5}, {3, 4}, {1, 5}, {7, 8}, {7, 4}, {6, 7}, {6, 8}, {7, 6}};   // up, down: the pairs the Q8/Q4, Q3_K_XL, IQ3_XXS and IQ2_XXS files use
        for (int li = 0; li < 16; ++li) {   // 13-15: an MXFP4 down half, column-tiled as the engine stores it
            const int NE = li ? 10 : 12, TILED_UP[3] = {EF_MXFP4, EF_IQ3XXS, EF_Q3K};
            ExpLayout lay; lay.up = li < 13 ? LAY[li][0] : TILED_UP[li - 13]; lay.down = li < 13 ? LAY[li][1] : EF_MXFP4;
            lay.mx4c_down = li >= 13;
            std::vector<uint8_t> pool((size_t) NE * lay.units() * UNIT);
            std::vector<std::vector<float>> up(NE), dn(NE);
            for (int i = 0; i < NE; ++i) {
                uint8_t* base = &pool[(size_t) i * lay.units() * UNIT];
                const std::vector<uint8_t> a = random_half(lay.up, rng, false), b = random_half(lay.down, rng, false);
                std::memcpy(base, a.data(), (size_t) half_bytes(lay.up)); std::memcpy(base + lay.dn_off(), b.data(), (size_t) half_bytes(lay.down));
                up[i] = floats(lay.up, base); dn[i] = floats(lay.down, base + lay.dn_off());
                if (lay.mx4c_down) {   // back to the GGUF's blocks (scale, 16 bytes), then as the engine repacks them
                    std::vector<uint8_t> g((size_t) HALF_BLK * MXFP4_BYTES);
                    for (int64_t q = 0; q < HALF_BLK; ++q) { g[(size_t) q * MXFP4_BYTES] = b[(size_t) (MX_SC + q)]; std::memcpy(&g[(size_t) q * MXFP4_BYTES + 1], &b[(size_t) q * 16], 16); }
                    repack_down_mx4c256_gguf(g.data(), base + lay.dn_off());
                }
            }
            int slots[N_EXPERT]; for (int i = 0; i < N_EXPERT; ++i) slots[i] = i < NE ? i * lay.units() : -1;
            for (int threads : {1, 10, 11}) {
                CpuExperts ce(threads, {});
                for (int T = 1; T <= 8; T += li ? 3 : 1) for (int k = 0; k < (li ? 2 : 4); ++k) {
                    std::vector<int> ids(T * N_USED); std::vector<float> w(T * N_USED), x((size_t) T * LATENT), out((size_t) T * LATENT);
                    for (auto& f : x) f = k == 0 && !li ? 0.f : ((int) (rng() % 240) - 120) / 128.f;
                    for (int i = 0; i < T * N_USED; ++i) { ids[i] = (i % 10 + i / 10 * k) % (k % 2 ? 128 : NE); w[i] = (i + 1) / 100.f; }
                    CpuJob job; job.pool = pool.data(); job.hslot = slots; job.ids = ids.data(); job.wts = w.data(); job.latent = x.data(); job.out = out.data(); job.T = T; job.lay = lay;
                    ce.run(job);
                    std::vector<double> rels((size_t) T);
#pragma omp parallel for num_threads(4)
                    for (int t = 0; t < T; ++t) {
                        std::vector<double> want(LATENT, 0.0);
                        for (int u = 0; u < N_USED; ++u) {
                            const int e = ids[t * N_USED + u]; if (slots[e] < 0) continue;
                            std::vector<double> h(FF_EXP);
                            for (int r = 0; r < FF_EXP; ++r) { double s = 0; for (int c = 0; c < LATENT; ++c) s += (double) up[e][(size_t) r * LATENT + c] * x[(size_t) t * LATENT + c]; h[r] = relu2cd(s); }
                            for (int r = 0; r < LATENT; ++r) { double s = 0; for (int c = 0; c < FF_EXP; ++c) s += dn[e][(size_t) r * FF_EXP + c] * h[c]; want[r] += w[t * N_USED + u] * s; }
                        }
                        double num = 0, den = 0;
                        for (int r = 0; r < LATENT; ++r) { const double dd = out[(size_t) t * LATENT + r] - want[r]; num += dd * dd; den += want[r] * want[r]; }
                        rels[(size_t) t] = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
                    }
                    for (int t = 0; t < T; ++t) {
                        const double rel = rels[(size_t) t];
                        worst = std::max(worst, rel);
                        CHECK(rel < 0.03, "layer %s/%s threads %d T %d case %d row %d: rel L2 %g", NAME[lay.up], NAME[lay.down], threads, T, k, t, rel);
                    }
                    dump.insert(dump.end(), out.begin(), out.end());
                    ++n;
                }
            }
        }
        std::printf("MoE layers: %d jobs (1-8 rows, 1/10/11 workers), worst rel L2 vs float64 %.2e\n", n, worst);
        if (argc > 2 && std::string(argv[1]) == "dump") {
            FILE* f = std::fopen(argv[2], "wb"); std::fwrite(dump.data(), sizeof(float), dump.size(), f); std::fclose(f);
            std::printf("wrote %zu floats to %s\n", dump.size(), argv[2]);
        }
    }
    // 5. the prompt path: many rows a pick list, every up / down pair it takes over, against the same float64 model
    {
        std::mt19937 rng(31337);
        double worst = 0; int n = 0;
        for (int fu = 0; fu < N_EXP_FMT; ++fu) for (int fd = 0; fd < N_EXP_FMT; ++fd) for (int tiled = 0; tiled < (fd == EF_MXFP4 ? 2 : 1); ++tiled) {
            ExpLayout lay; lay.up = fu; lay.down = fd; lay.mx4c_down = tiled != 0;
            CpuExperts ce(3, {});
            if (!ce.prompt_ok(lay)) continue;
            const int NE = 3, T = 70;
            std::vector<uint8_t> pool((size_t) NE * lay.units() * UNIT);
            std::vector<std::vector<float>> up(NE), dn(NE); std::vector<PromptExpert> ex; std::vector<int> row; std::vector<float> wt;
            for (int i = 0; i < NE; ++i) {
                uint8_t* base = &pool[(size_t) i * lay.units() * UNIT];
                const std::vector<uint8_t> a = random_half(fu, rng, false), b = random_half(fd, rng, false);
                std::memcpy(base, a.data(), (size_t) half_bytes(fu)); std::memcpy(base + lay.dn_off(), b.data(), (size_t) half_bytes(fd));
                up[i] = floats(fu, base); dn[i] = floats(fd, base + lay.dn_off());
                if (tiled) {
                    std::vector<uint8_t> g((size_t) HALF_BLK * MXFP4_BYTES);
                    for (int64_t q = 0; q < HALF_BLK; ++q) { g[(size_t) q * MXFP4_BYTES] = b[(size_t) (MX_SC + q)]; std::memcpy(&g[(size_t) q * MXFP4_BYTES + 1], &b[(size_t) q * 16], 16); }
                    repack_down_mx4c256_gguf(g.data(), base + lay.dn_off());
                }
                PromptExpert e; e.w = base; e.first = (int) row.size();
                for (int t = i; t < T; t += 1 + i * 2) { row.push_back(t); wt.push_back((float) (1 + rng() % 50) / 50.f); }
                e.n = (int) row.size() - e.first; ex.push_back(e);
            }
            std::vector<float> x((size_t) T * LATENT), out((size_t) T * LATENT);
            for (auto& f : x) f = ((int) (rng() % 240) - 120) / 128.f;
            PromptJob job; job.ex = ex.data(); job.n_ex = NE; job.row = row.data(); job.wt = wt.data(); job.latent = x.data(); job.out = out.data(); job.T = T; job.lay = lay;
            ce.run_prompt(job);
            std::vector<double> want((size_t) T * LATENT, 0.0);
#pragma omp parallel for num_threads(4)
            for (int t = 0; t < T; ++t) for (int i = 0; i < NE; ++i) for (int p = ex[(size_t) i].first; p < ex[(size_t) i].first + ex[(size_t) i].n; ++p) if (row[(size_t) p] == t) {
                std::vector<double> h(FF_EXP);
                for (int r = 0; r < FF_EXP; ++r) { double s = 0; for (int c = 0; c < LATENT; ++c) s += (double) up[(size_t) i][(size_t) r * LATENT + c] * x[(size_t) t * LATENT + c]; h[(size_t) r] = relu2cd(s); }
                for (int r = 0; r < LATENT; ++r) { double s = 0; for (int c = 0; c < FF_EXP; ++c) s += dn[(size_t) i][(size_t) r * FF_EXP + c] * h[(size_t) c]; want[(size_t) t * LATENT + r] += wt[(size_t) p] * s; }
            }
            double num = 0, den = 0;
            for (size_t i = 0; i < want.size(); ++i) { const double d = out[i] - want[i]; num += d * d; den += want[i] * want[i]; }
            const double rel = std::sqrt(num / den); worst = std::max(worst, rel); ++n;
            CHECK(rel < 0.03, "prompt path %s/%s%s: rel L2 %g", NAME[fu], NAME[fd], tiled ? " tiled" : "", rel);
        }
        std::printf("prompt path: %d expert layouts, 70 rows, worst rel L2 vs float64 %.2e\n", n, worst);
    }
    std::printf(fails ? "FAILED (%d)\n" : "ALL PASSED\n", fails);
    return fails ? 1 : 0;
}
