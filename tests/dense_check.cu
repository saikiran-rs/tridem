// The dense-weight loader against ggml's reference steps:  nvcc -std=c++17 -O2 -I engine tests/dense_check.cu -o /tmp/dense_check
#include <cstdio>
#include <random>
#include "nc_dense.hpp"
using namespace nc;
int main() {
    std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f); int bad = 0;
    const int R = 400, C = 3072; std::vector<int64_t> rows; for (int i = 0; i < R; ++i) rows.push_back((i * 37) % R);
    std::vector<uint16_t> src(R * C); for (int i = 0; i < R * C; ++i) src[i] = f32_bf16(nd(rng) * std::exp(nd(rng) * 3.f) * (i / 32 % 50 ? 1.f : 0.f));
    HostMat m; m.p = (const uint8_t*) src.data(); m.type = GGUF_BF16; m.cols = C; m.rows = R; m.row_bytes = C * 2;
    for (int part = 0; part < 2; ++part) {   // whole rows, then a column range
        const int c0 = part ? 64 * 5 : 0, nc = part ? 64 * 8 : C; std::vector<float> f; std::vector<int8_t> q; std::vector<__half> d;
        gather(m, rows, c0, nc, f); quant_q8(f, nc, q, d);
        std::vector<uint8_t> file((size_t) R * (nc / 32) * 34);
        for (int r = 0; r < R; ++r) for (int b = 0; b < nc / 32; ++b) {   // quantize_row_q8_0_ref
            const uint16_t* x = &src[(size_t) rows[r] * C + c0 + b * 32]; float amax = 0.f; for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(bf16_f32(x[j])));
            const float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f; const __half h = __float2half(dd); uint8_t* o = &file[((size_t) r * (nc / 32) + b) * 34]; std::memcpy(o, &h, 2);
            bad += std::memcmp(&h, &d[(size_t) r * (nc / 32) + b], 2) != 0;
            for (int j = 0; j < 32; ++j) { const int8_t v = (int8_t) std::lround(bf16_f32(x[j]) * id); o[2 + j] = (uint8_t) v; bad += v != q[((size_t) r * (nc / 32) + b) * 32 + j]; }
        }
        HostMat m8; m8.p = file.data(); m8.type = GGUF_Q8_0; m8.cols = nc; m8.rows = R; m8.row_bytes = (size_t) nc / 32 * 34;   // the same weights stored as Q8_0
        std::vector<int64_t> all; for (int i = 0; i < R; ++i) all.push_back(i);
        std::vector<float> f8; std::vector<int8_t> q8; std::vector<__half> d8; gather(m8, all, 0, nc, f8); quant_q8(f8, nc, q8, d8);
        size_t n = 0; for (size_t i = 0; i < q.size(); ++i) n += q[i] != q8[i];
        bad += n + (std::memcmp(d.data(), d8.data(), d.size() * 2) != 0);
        std::printf("%s: %zu weights, BF16 -> Q8_0 -> loader: %zu differ\n", part ? "column range" : "whole rows", q.size(), n);
    }
    for (uint32_t v = 0; v < 65536; ++v) { const float f = bf16_f32((uint16_t) v); if (f == f) bad += f32_bf16(f) != v; }
    std::printf(bad ? "FAILED: %d\n" : "ok\n", bad); return bad != 0;
}
