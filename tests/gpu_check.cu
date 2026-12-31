// tests/gpu_check.cu - the expert kernels on a real card, for every expert format:
//   1. every block through both kernel decoders (int8 decode path, bf16 prompt path) against the reference decoder
//   2. whole expert passes, decode (k_exp_up + k_exp_down, all four variants) and prompt (k_moe_gemm; MXFP4 also k_moe_gemm_s8), against a float64 model
//   3. dense matrices kept in the file's 4 to 6 bits: unpacked, the writing products (1-8 rows) and the 8-bit prompt product (200 rows), against float64
//   4. k_fetch: the experts a card takes from RAM while it writes, byte for byte
//   nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler "-O3 -fopenmp" -DNC_MAXT=8 -I engine -I tests tests/gpu_check.cu build/avx2-sm86/nc_weights.o -o gpu_check
// Needs about 300 MiB of free VRAM and about 20 s.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "nc_kernels.cuh"
#include "nc_prefill.cuh"
#include "nc_dense.hpp"
#include "random_half.hpp"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
#define FMT(f, CALL) do { switch (f) { case 0: { constexpr int F = 0; CALL; } break; case 1: { constexpr int F = 1; CALL; } break; case 2: { constexpr int F = 2; CALL; } break; \
    case 3: { constexpr int F = 3; CALL; } break; case 4: { constexpr int F = 4; CALL; } break; case 6: { constexpr int F = 6; CALL; } break; case 7: { constexpr int F = 7; CALL; } break; \
    case 8: { constexpr int F = 8; CALL; } break; default: { constexpr int F = 5; CALL; } } } while (0)
static double relu2cd(double x) { if (x <= 0) return 0; x = RELU_CLAMP * std::tanh(x / RELU_CLAMP); return x > 0 ? x * x : 0; }
template <class T> static T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }

int main() {
    std::mt19937 rng(11);
    long fails = 0;
    {
        std::vector<uint32_t> t(N_GRID); grid_words(t.data());
        uint32_t* d = up(t); k_init_grid<<<1, 256>>>(d); k_init_fp4_bf<<<1, 256>>>(); CK(cudaDeviceSynchronize()); CK(cudaFree(d));
    }
    for (int f = 0; f < N_EXP_FMT; ++f) {
        int bad = 0;
        for (int odd = 0; odd < 2; ++odd) {
            const auto h = random_half(f, rng, odd != 0); const auto w = floats(f, h.data());
            uint8_t* dh = up(h); float* dw = up(w); int* db = dev<int>(1);
            FMT(f, (k_test_half<F><<<(unsigned) (HALF_BLK / 256), 256>>>(dh, dw, db)));
            int n = 0; CK(cudaMemcpy(&n, db, 4, cudaMemcpyDeviceToHost)); bad += n;
            CK(cudaFree(dh)); CK(cudaFree(dw)); CK(cudaFree(db));
        }
        std::printf("%-8s %s: %d of %ld values wrong\n", NAME[f], bad ? "FAIL" : "ok", bad, 4L * HALF_BLK * 32);
        fails += bad;
    }
    const int LAY[14][2] = {{0, 0}, {0, 2}, {0, 1}, {1, 0}, {1, 2}, {3, 5}, {3, 4}, {1, 5}, {2, 3}, {7, 8}, {7, 4}, {6, 7}, {6, 8}, {7, 6}};
    const int NE = 3, T = 5, P = T * N_USED;
    for (const auto& ly : LAY) {
        ExpLayout lay; lay.up = ly[0]; lay.down = ly[1];
        const size_t step = (size_t) lay.units() * UNIT;
        std::vector<uint8_t> pool((size_t) NE * step);
        std::vector<std::vector<float>> wu(NE), wd(NE);
        for (int i = 0; i < NE; ++i) {
            const auto a = random_half(lay.up, rng, false), b = random_half(lay.down, rng, false);
            std::memcpy(&pool[i * step], a.data(), (size_t) half_bytes(lay.up)); std::memcpy(&pool[i * step + (size_t) lay.dn_off()], b.data(), (size_t) half_bytes(lay.down));
            wu[(size_t) i] = floats(lay.up, a.data()); wd[(size_t) i] = floats(lay.down, b.data());
        }
        std::vector<int> slot(N_EXPERT, -1), ids((size_t) P); std::vector<float> wts((size_t) P), x((size_t) T * LATENT);
        for (int i = 0; i < NE; ++i) slot[(size_t) (i * 7 + 2)] = i * lay.units();
        for (int p = 0; p < P; ++p) { ids[(size_t) p] = (p % N_USED) * 7 % 28 + 2; wts[(size_t) p] = (float) (p + 1) / 100.f; }
        for (auto& v : x) v = (float) ((int) (rng() % 240) - 120) / 128.f;
        std::vector<double> want((size_t) T * LATENT, 0.0);
        #pragma omp parallel for
        for (int t = 0; t < T; ++t) for (int u = 0; u < N_USED; ++u) {
            const int p = t * N_USED + u, sl = slot[(size_t) ids[(size_t) p]]; if (sl < 0) continue;
            const auto& U = wu[(size_t) (sl / lay.units())]; const auto& D = wd[(size_t) (sl / lay.units())];
            std::vector<double> h(FF_EXP);
            for (int r = 0; r < FF_EXP; ++r) { double s = 0; for (int c = 0; c < LATENT; ++c) s += (double) U[(size_t) r * LATENT + c] * x[(size_t) t * LATENT + c]; h[(size_t) r] = relu2cd(s); }
            for (int r = 0; r < LATENT; ++r) { double s = 0; for (int c = 0; c < FF_EXP; ++c) s += D[(size_t) r * FF_EXP + c] * h[(size_t) c]; want[(size_t) t * LATENT + r] += wts[(size_t) p] * s; }
        }
        uint8_t* dp = up(pool); int* ds = up(slot); int* di = up(ids); float* dw = up(wts); float* dx = up(x);
        int8_t* hq = dev<int8_t>((size_t) P * FF_EXP); float* hd = dev<float>((size_t) P * (FF_EXP / 32)); float* o1 = dev<float>((size_t) MAXT * LATENT);
        // the decode kernels in their four variants (streamed loads, each expert loaded once): o1[v]
        float* o1v[4];
        for (int v = 0; v < 4; ++v) {
            o1v[v] = dev<float>((size_t) MAXT * LATENT);
#define EXPV(L, D) FMT(lay.up, (k_exp_up<F, L, D><<<FF_EXP / 32, 256>>>(dp, ds, di, T, dx, hq, hd))); \
                   FMT(lay.down, (k_exp_down<F, L, D><<<LATENT / 8, 128>>>(dp, (size_t) lay.dn_off(), ds, di, dw, T, hq, hd, o1v[v], LATENT, 0)))
            if (v == 0) { EXPV(false, false); } else if (v == 1) { EXPV(true, false); } else if (v == 2) { EXPV(false, true); } else { EXPV(true, true); }
#undef EXPV
        }
        CK(cudaMemcpy(o1, o1v[0], sizeof(float) * MAXT * LATENT, cudaMemcpyDeviceToDevice));
        std::vector<int> pl; std::vector<MoeTile> tiles;
        for (int i = 0; i < NE; ++i) {
            MoeTile m{}; m.w = dp + i * step; m.p0 = m.h0 = (int) pl.size();
            for (int p = 0; p < P; ++p) if (slot[(size_t) ids[(size_t) p]] == i * lay.units()) pl.push_back(p);
            m.rows = (int) pl.size() - m.p0; if (m.rows) tiles.push_back(m);
        }
        int* dl = up(pl); MoeTile* dt = up(tiles); __nv_bfloat16* H = dev<__nv_bfloat16>(pl.size() * FF_EXP); float* o2 = dev<float>((size_t) T * LATENT);
        const unsigned nt = (unsigned) tiles.size();
        FMT(lay.up, (k_moe_gemm<0, F><<<dim3(FF_EXP / 64, nt), 256>>>(dt, dl, dx, dw, H, nullptr, 0, 0)));
        FMT(lay.down, (k_moe_gemm<1, F><<<dim3(LATENT / 64, nt), 256>>>(dt, dl, dx, dw, H, o2, LATENT, (size_t) lay.dn_off())));
        // MXFP4 both halves: the int8 tensor-core prompt kernel too (tiles of at most 64 rows), o3
        const bool s8 = lay.up == EF_MXFP4 && lay.down == EF_MXFP4;
        float* o3 = dev<float>((size_t) T * LATENT);
        if (s8) {
            int8_t* lq = dev<int8_t>(((size_t) T * LATENT + 255) & ~(size_t) 255); float* ld = dev<float>((size_t) T * (LATENT / 32));
            int8_t* Hq = dev<int8_t>(pl.size() * FF_EXP); float* Hd = dev<float>(pl.size() * (FF_EXP / 32));
            k_pf_quant_lat_i8<<<(unsigned) ((T * (LATENT / 32) + 7) / 8), 256>>>(dx, lq, ld, T);
            k_moe_gemm_s8<0, false><<<dim3(FF_EXP / 128, nt), 256>>>(dt, dl, lq, ld, dw, Hq, Hd, nullptr, 0, (size_t) lay.dn_off());
            k_moe_gemm_s8<1, false><<<dim3(LATENT / 128, nt), 256>>>(dt, dl, Hq, Hd, dw, nullptr, nullptr, o3, LATENT, (size_t) lay.dn_off());
            CK(cudaDeviceSynchronize());
            for (void* q : {(void*) lq, (void*) ld, (void*) Hq, (void*) Hd}) CK(cudaFree(q));
        }
        CK(cudaDeviceSynchronize());
        auto relto = [&](const float* g) {
            std::vector<float> got((size_t) T * LATENT); CK(cudaMemcpy(got.data(), g, got.size() * 4, cudaMemcpyDeviceToHost));
            double n = 0, d = 0; for (size_t i = 0; i < got.size(); ++i) { n += (got[i] - want[i]) * (got[i] - want[i]); d += want[i] * want[i]; }
            return std::sqrt(n / d);
        };
        double rel[3] = {relto(o1), relto(o2), s8 ? relto(o3) : 0.0}, relv = 0;
        for (int v = 1; v < 4; ++v) relv = std::max(relv, relto(o1v[v]));
        const bool ok = rel[0] < 0.02 && rel[1] < 0.01 && relv < 0.02 && rel[2] < 0.02; fails += !ok;
        std::printf("%-8s / %-8s %s: decode rel L2 %.2e (other variants up to %.2e), prompt rel L2 %.2e", NAME[lay.up], NAME[lay.down], ok ? "ok" : "FAIL", rel[0], relv, rel[1]);
        if (s8) std::printf(", int8 prompt %.2e", rel[2]);
        std::printf("\n");
        for (void* q : {(void*) dp, (void*) ds, (void*) di, (void*) dw, (void*) dx, (void*) hq, (void*) hd, (void*) o1, (void*) dl, (void*) dt, (void*) H, (void*) o2, (void*) o3}) CK(cudaFree(q));
        for (float* q : o1v) CK(cudaFree(q));
    }
    for (const uint32_t type : {GGUF_Q4_K, GGUF_Q5_K, GGUF_Q6_K}) {
        const int f = dense_fmt_of(type), N = 200, K = 1024, TP = 200; const size_t sz = f == DF_4 ? 144 : f == DF_5 ? 176 : 210, rb = (size_t) (K / 256) * sz;
        std::vector<uint8_t> raw((size_t) N * rb); for (auto& b : raw) b = (uint8_t) rng();
        for (size_t o = 0; o < raw.size(); o += sz) { const __half d = __float2half(0.001f * (float) (1 + rng() % 9)), m = __float2half(0.002f * (float) (1 + rng() % 9)); std::memcpy(&raw[o + (f == DF_6 ? 208 : 0)], &d, 2); if (f != DF_6) std::memcpy(&raw[o + 2], &m, 2); }
        std::vector<float> W((size_t) N * K), X((size_t) TP * K); for (size_t i = 0; i < W.size() / 256; ++i) kquant_f32(type, &raw[i * sz], &W[i * 256]);
        for (auto& v : X) v = (float) ((int) (rng() % 2001) - 1000) / 500.f;
        std::vector<uint8_t> cw((size_t) N * df_code_row(f, K)), cs((size_t) N * df_scale_row(f, K));
        for (int r = 0; r < N; ++r) pack_row(f, &raw[(size_t) r * rb], K, &cw[(size_t) r * df_code_row(f, K)], &cs[(size_t) r * df_scale_row(f, K)]);
        std::vector<double> want((size_t) TP * N);
        #pragma omp parallel for
        for (int t = 0; t < TP; ++t) for (int n = 0; n < N; ++n) { double a = 0; for (int k = 0; k < K; ++k) a += (double) W[(size_t) n * K + k] * X[(size_t) t * K + k]; want[(size_t) t * N + n] = a; }
        const auto err = [&](const float* g, int T1) { std::vector<float> got((size_t) T1 * N); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(got.data(), g, got.size() * 4, cudaMemcpyDeviceToHost));
            double n = 0, d = 0; for (size_t i = 0; i < got.size(); ++i) { n += (got[i] - want[i]) * (got[i] - want[i]); d += want[i] * want[i]; } return std::sqrt(n / d); };
        uint8_t *dw = up(cw), *ds = up(cs); float* dx = up(X); int8_t* xq = dev<int8_t>((size_t) TP * K); float* xd = dev<float>((size_t) 256 * (K / 32)); float* y = dev<float>((size_t) TP * N);
        const size_t cr = df_code_row(f, K), sr = df_scale_row(f, K);
        DSegs G{}; G.n = 2; G.s[0] = {0, 72, f, dw, ds}; G.s[1] = {72, N, f, dw + 72 * cr, ds + 72 * sr};   // two ranges, as two tensors in one matrix
        __half* h = dev<__half>((size_t) N * K);
        for (int g = 0; g < 2; ++g) k_dense_unpack<true><<<(unsigned) (((size_t) (G.s[g].r1 - G.s[g].r0) * (K / 128) + 7) / 8), 256>>>(G.s[g], K, nullptr, nullptr, 0, h);
        CK(cudaDeviceSynchronize()); std::vector<__half> hh((size_t) N * K); CK(cudaMemcpy(hh.data(), h, hh.size() * 2, cudaMemcpyDeviceToHost));
        double un = 0, ud = 0; for (size_t i = 0; i < W.size(); ++i) { const double e = (double) __half2float(hh[i]) - W[i]; un += e * e; ud += (double) W[i] * W[i]; }
        double e1 = 0, e2 = 0;
        for (int T1 = 1; T1 <= 8; ++T1) {
            k_quant_x_q8<<<(unsigned) ((T1 * (K / 32) + 7) / 8), 256>>>(dx, K, xq, xd, T1, K);
            if (T1 == 1) k_gemv_packed<1, false, false><<<(N + 1) / 2, 128>>>(G, xq, xd, y, N, N, K); else if (T1 == 2) k_gemv_packed<2, false, false><<<(N + 1) / 2, 128>>>(G, xq, xd, y, N, N, K);
            else if (T1 == 3) k_gemv_packed<3, false, false><<<(N + 1) / 2, 128>>>(G, xq, xd, y, N, N, K); else if (T1 == 4) k_gemv_packed<4, false, false><<<(N + 1) / 2, 128>>>(G, xq, xd, y, N, N, K);
            if (T1 <= 4) e1 = std::max(e1, err(y, T1));
            if (T1 > 1) { k_gemv_packed_mma<false, false><<<(72 + 15) / 16 + (N - 72 + 15) / 16, 128>>>(G, xq, xd, y, N, N, K, T1); e2 = std::max(e2, err(y, T1)); }
        }
        std::vector<__half> Xh(X.size()); for (size_t i = 0; i < X.size(); ++i) Xh[i] = __float2half(X[i]);
        __half* dxh = up(Xh); int8_t* uq = dev<int8_t>((size_t) N * K); __half* ug = dev<__half>((size_t) 256 * (K / 128));
        k_pf_quant_i8<<<(unsigned) ((TP * (K / 128) + 7) / 8), 256>>>(dxh, K, xq, xd, K, TP, 256);
        for (int g = 0; g < 2; ++g) k_dense_unpack<false><<<(unsigned) (((size_t) (G.s[g].r1 - G.s[g].r0) * (K / 128) + 7) / 8), 256>>>(G.s[g], K, uq, ug, 256, nullptr);
        CK(cudaFuncSetAttribute(k_q8_gemm_i8<float, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) QG_SMEM));
        k_q8_gemm_i8<float, false><<<4, 256, QG_SMEM>>>(uq, ug, 256, N, K, xq, xd, 256, TP, y, N);
        const double e0 = std::sqrt(un / ud), e3 = err(y, TP); const bool ok = e0 < 5e-4 && e1 < 0.01 && e2 < 0.01 && e3 < 0.015; fails += !ok;
        std::printf("dense %d bits %s: weights rel L2 %.1e, writing products %.2e (rows) %.2e (tensor cores), prompt product %.2e\n", f, ok ? "ok" : "FAIL", e0, e1, e2, e3);
        for (void* q : {(void*) dw, (void*) ds, (void*) dx, (void*) xq, (void*) xd, (void*) y, (void*) h, (void*) dxh, (void*) uq, (void*) ug}) CK(cudaFree(q));
    }
    {
        const size_t units = 9, bytes = units * UNIT - UNIT / 2 / 4096 * 4096; const int NX = 40, T1 = 4; int bad = 0, total = 0;
        uint8_t* pool; CK(cudaMallocHost(&pool, NX * units * UNIT)); for (size_t i = 0; i + 4 <= NX * units * UNIT; i += 4) { const uint32_t v = rng(); std::memcpy(pool + i, &v, 4); }
        std::vector<int> host(N_EXPERT, -1), ids(T1 * N_USED); for (int i = 0; i < NX; ++i) host[(size_t) (i * 5 + 1)] = (int) (i * units);
        int* dh = up(host); int* df = dev<int>(N_EXPERT); uint8_t* st = dev<uint8_t>((size_t) FETCH_MAX * units * UNIT); std::vector<uint8_t> got((size_t) FETCH_MAX * units * UNIT); std::vector<int> fs(N_EXPERT);
        for (int cards = 1; cards <= 3; ++cards) for (int round = 0; round < 4; ++round) {
            for (auto& v : ids) v = (int) (rng() % 60) * 5 + (int) (rng() % 4 ? 1 : 2);
            FetchCost fc; fc.fetch = 260000; fc.first = 100000; fc.cpu = 160000; fc.busy = 380000; fc.cards = cards;
            int on[MAXT * N_USED], u[MAXT * N_USED], cnt[MAXT * N_USED], pick[FETCH_MAX * MAX_CARDS]; for (int i = 0; i < T1 * N_USED; ++i) on[i] = host[(size_t) ids[(size_t) i]];
            const int k = fetch_pick(ids.data(), on, T1 * N_USED, fc, pick, u, cnt); total += k; int* di = up(ids);
            for (int self = 0; self < cards; ++self) {
                k_fetch<<<8, 256>>>(di, T1, dh, pool, bytes, fc, self, st, units, df); CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(fs.data(), df, N_EXPERT * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(got.data(), st, got.size(), cudaMemcpyDeviceToHost));
                int named = 0, mine = 0; for (int v : fs) named += v >= 0;
                for (int i = self; i < k; i += cards) { ++mine; const int sl = fs[(size_t) pick[i]]; bad += sl < 0 || std::memcmp(&got[(size_t) sl * UNIT], pool + (size_t) host[(size_t) pick[i]] * UNIT, bytes) != 0; }
                bad += named != mine;
            }
            CK(cudaFree(di));
        }
        std::printf("fetch %s: %d experts copied from RAM, %d wrong\n", bad || !total ? "FAIL" : "ok", total, bad); fails += bad + !total;
        CK(cudaFree(dh)); CK(cudaFree(df)); CK(cudaFree(st)); CK(cudaFreeHost(pool));
    }
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    std::printf(fails ? "FAILED\n" : "ALL PASSED\n"); return fails != 0;
}
