// tests/format_check.cpp - every quantized type the engine converts, against llama.cpp's own decoders (libggml-base):
//   g++ -std=c++17 -O2 -march=native -fopenmp -I engine -I $CUDA/include tests/format_check.cpp engine/nc_weights.cpp -o format_check -L $LLAMA/bin -lggml-base
//   ./format_check [model.gguf ...]
// Random blocks first; then, for each file given, real blocks of every expert layer and rows of every dense matrix.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "nc_dense.hpp"
#include "nc_experts.hpp"
using namespace nc;

extern "C" {
#define D(n) void dequantize_row_##n(const void* x, float* y, int64_t k);
D(q2_K) D(q3_K) D(q4_K) D(q5_K) D(q6_K) D(iq3_s) D(iq3_xxs) D(iq2_s) D(iq2_xs) D(iq2_xxs) D(iq1_s) D(iq4_xs)
}
static void ggml_f32(uint32_t t, const uint8_t* x, float* y, int64_t k) {
    switch (t) {
        case GGUF_Q2_K: dequantize_row_q2_K(x, y, k); return; case GGUF_Q3_K: dequantize_row_q3_K(x, y, k); return;
        case GGUF_Q4_K: dequantize_row_q4_K(x, y, k); return; case GGUF_Q5_K: dequantize_row_q5_K(x, y, k); return;
        case GGUF_Q6_K: dequantize_row_q6_K(x, y, k); return; case GGUF_IQ3_S: dequantize_row_iq3_s(x, y, k); return;
        case GGUF_IQ3_XXS: dequantize_row_iq3_xxs(x, y, k); return; case GGUF_IQ2_S: dequantize_row_iq2_s(x, y, k); return;
        case GGUF_IQ2_XS: dequantize_row_iq2_xs(x, y, k); return; case GGUF_IQ2_XXS: dequantize_row_iq2_xxs(x, y, k); return;
        case GGUF_IQ1_S: dequantize_row_iq1_s(x, y, k); return; case GGUF_IQ4_XS: dequantize_row_iq4_xs(x, y, k); return;
    }
}
static long bad = 0;
static bool same(float a, float b) { return a == b || std::fabs(a - b) <= 3e-7f * std::fabs(b) || std::fabs(a - b) < 1e-12f; }
static void check_half(uint32_t type, const uint8_t* src, const char* what) {
    const int f = exp_fmt_of(type, what); std::vector<uint8_t> h((size_t) half_bytes(f)); std::vector<float> want((size_t) HALF_BLK * 32); float got[32];
    repack_half(f, src, h.data()); ggml_f32(type, src, want.data(), HALF_BLK * 32); long n = 0;
    for (int64_t b = 0; b < HALF_BLK; ++b) { half_block_f32(f, h.data(), b, got); for (int j = 0; j < 32; ++j) n += !same(got[j], want[(size_t) b * 32 + j]); }
    if (n) { std::printf("FAIL %s type %u: %ld values differ\n", what, type, n); bad += n; }
}
static void dense(uint32_t type, const uint8_t* src, int64_t rows, int64_t cols, const char* what) {
    HostMat m; m.p = src; m.type = type; m.cols = cols; m.rows = rows; m.row_bytes = packed_size(type, cols);
    std::vector<float> a((size_t) cols), b((size_t) cols); long n = 0;
    for (int64_t r = 0; r < rows; ++r) {
        ggml_f32(type, src + (size_t) r * m.row_bytes, b.data(), cols);
        const int64_t c0 = r % 3 ? 32 * (r % (cols / 64)) : 0, nc = r % 3 ? cols / 2 : cols; row_f32(m, r, c0, nc, a.data());
        for (int64_t c = 0; c < nc; ++c) n += !same(a[(size_t) c], b[(size_t) (c0 + c)]);
    }
    if (n) { std::printf("FAIL %s type %u: %ld values differ\n", what, type, n); bad += n; }
}
int main(int argc, char** argv) {
    std::mt19937 rng(5);
    auto noise = [&](uint32_t t, size_t n) {   // random blocks with finite scales
        std::vector<uint8_t> v(n); for (auto& c : v) c = (uint8_t) rng(); const size_t sz = packed_size(t, 256);
        const size_t at = t == GGUF_Q3_K ? 108 : t == GGUF_Q2_K ? 80 : t == GGUF_Q6_K ? 208 : 0;
        for (size_t i = 0; i < n; i += sz) for (int k = 0; k < (t == GGUF_Q2_K || t == GGUF_Q4_K || t == GGUF_Q5_K ? 2 : 1); ++k) v[i + at + 2 * k + 1] &= 0xBB;
        return v;
    };
    for (uint32_t t : {GGUF_IQ3_XXS, GGUF_IQ3_S, GGUF_Q3_K, GGUF_IQ2_S, GGUF_Q2_K, GGUF_IQ2_XS, GGUF_IQ2_XXS, GGUF_IQ1_S}) { const auto v = noise(t, packed_size(t, 256) * HALF_SB); check_half(t, v.data(), "random"); }
    for (uint32_t t : {GGUF_Q4_K, GGUF_Q5_K, GGUF_Q6_K, GGUF_IQ4_XS}) { const auto v = noise(t, packed_size(t, 3072) * 500); dense(t, v.data(), 500, 3072, "random"); }
    std::printf("random blocks of 12 types: %ld differ\n", bad);
    for (int i = 1; i < argc; ++i) {
        ModelFile g(argv[i]); int nh = 0, nd = 0;
        for (const Weight& t : g.weights()) {
            if (t.packing == GGUF_F32 || t.packing == GGUF_F16 || t.packing == GGUF_BF16 || t.packing == GGUF_Q8_0 || t.packing == GGUF_MXFP4) continue;
            if (t.name.find("_exps") != std::string::npos) { check_half(t.packing, t.data + t.size / 512 * (rng() % 512), t.name.c_str()); ++nh; }
            else { const int64_t n = std::min<int64_t>(t.dim[1], 48), r0 = rng() % (t.dim[1] - n + 1); dense(t.packing, t.data + (size_t) r0 * packed_size(t.packing, t.dim[0]), n, t.dim[0], t.name.c_str()); ++nd; }
        }
        std::printf("%s: %d expert halves, %d dense matrices sampled\n", argv[i], nh, nd);
    }
    std::printf(bad ? "FAILED: %ld\n" : "ok\n", bad); return bad != 0;
}
