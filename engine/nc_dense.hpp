// engine/nc_dense.hpp - dense GGUF matrices on their way to the cards: rows as floats, whatever the file stores, then Q8_0.
#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "nc_weights.hpp"

namespace nc {

struct HostMat {   // a 2-D GGUF tensor: rows of ne0 elements
    const uint8_t* p = nullptr;
    uint32_t type = 0;
    int64_t cols = 0, rows = 0;
    size_t row_bytes = 0;
};

static inline float bf16_f32(uint16_t v) { const uint32_t b = (uint32_t) v << 16; float f; std::memcpy(&f, &b, 4); return f; }
// round to nearest, ties to even; exact for values that were BF16 before
static inline uint16_t f32_bf16(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }

// one super-block (256 values) of Q4_K, Q5_K, Q6_K or IQ4_XS, as llama.cpp's dequantize_row_* compute it
static void kquant_f32(uint32_t type, const uint8_t* x, float* y) {
    auto h = [](const uint8_t* p) { __half v; std::memcpy(&v, p, 2); return __half2float(v); };
    if (type == GGUF_Q6_K) {   // low 4 bits [128], high 2 bits [64], int8 scales [16], d
        const float d = h(x + 208);
        for (int v = 0; v < 256; ++v) {
            const int g = v / 128, i = v % 128, j = i / 32, l = i % 32;
            const int lo = (x[g * 64 + (j & 1) * 32 + l] >> (j < 2 ? 0 : 4)) & 15, hi = (x[128 + g * 32 + l] >> (2 * j)) & 3;
            y[v] = d * (float) (int8_t) x[192 + v / 16] * (float) ((lo | hi << 4) - 32);
        }
        return;
    }
    if (type == GGUF_IQ4_XS) {   // d, 8 x 2 high scale bits, 8 x 4 low scale bits, 4-bit codes of a fixed table
        static const int8_t T[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        uint16_t sh; std::memcpy(&sh, x + 2, 2);
        for (int b = 0; b < 8; ++b) {
            const float dl = h(x) * (float) ((((x[4 + b / 2] >> (4 * (b & 1))) & 15) | ((sh >> (2 * b)) & 3) << 4) - 32);
            for (int j = 0; j < 16; ++j) { const uint8_t q = x[8 + 16 * b + j]; y[32 * b + j] = dl * (float) T[q & 15]; y[32 * b + 16 + j] = dl * (float) T[q >> 4]; }
        }
        return;
    }
    const float d = h(x), dmin = h(x + 2);   // then 12 bytes: 8 six-bit scales and 8 six-bit minimums
    const uint8_t* s = x + 4;
    const bool q5 = type == GGUF_Q5_K;
    const uint8_t *qh = x + 16, *ql = x + (q5 ? 48 : 16);
    for (int b = 0; b < 8; ++b) {
        const int sc = b < 4 ? s[b] & 63 : (s[b + 4] & 15) | ((s[b - 4] >> 6) << 4), mn = b < 4 ? s[b + 4] & 63 : (s[b + 4] >> 4) | ((s[b] >> 6) << 4);
        const float dl = d * (float) sc, ml = dmin * (float) mn;
        for (int l = 0; l < 32; ++l) {
            int q = (ql[(b / 2) * 32 + l] >> (4 * (b & 1))) & 15;
            if (q5) q |= ((qh[l] >> b) & 1) << 4;
            y[b * 32 + l] = dl * (float) q - ml;
        }
    }
}

// one row of a dense GGUF tensor as floats, columns [c0, c0 + nc)
static void row_f32(const HostMat& m, int64_t row, int64_t c0, int64_t nc, float* out) {
    const uint8_t* r = m.p + (size_t) row * m.row_bytes;
    if (m.type == GGUF_BF16) { for (int64_t i = 0; i < nc; ++i) out[i] = bf16_f32(((const uint16_t*) r)[c0 + i]); return; }
    if (m.type == GGUF_F32) { std::memcpy(out, r + c0 * 4, (size_t) nc * 4); return; }
    if (m.type == GGUF_Q4_K || m.type == GGUF_Q5_K || m.type == GGUF_Q6_K || m.type == GGUF_IQ4_XS) {
        const size_t sz = packed_size(m.type, 256);
        float y[256];
        for (int64_t b = c0 / 256; b * 256 < c0 + nc; ++b) {
            kquant_f32(m.type, r + (size_t) b * sz, y);
            for (int64_t i = std::max(c0, b * 256), e = std::min(c0 + nc, b * 256 + 256); i < e; ++i) out[i - c0] = y[i - b * 256];
        }
        return;
    }
    if (m.type != GGUF_Q8_0) throw std::runtime_error("a dense matrix has GGUF type " + std::to_string(m.type) + "; this engine reads BF16, F32, Q8_0, Q6_K, Q5_K, Q4_K and IQ4_XS");
    for (int64_t i = 0; i < nc; ++i) {
        const uint8_t* blk = r + (size_t) ((c0 + i) / 32) * 34;
        __half d; std::memcpy(&d, blk, 2);
        out[i] = __half2float(d) * (float) (int8_t) blk[2 + (c0 + i) % 32];
    }
}

// ggml's quantize_row_q8_0 (reference): d = amax / 127, q = round(x / d), d stored as fp16.  Rows that were Q8_0 in the
// file come back bit for bit: their largest value is 127 d, which floats hold exactly.
static void quant_q8(const std::vector<float>& in, int K, std::vector<int8_t>& q, std::vector<__half>& d) {
    const size_t rows = in.size() / (size_t) K, nb = (size_t) K / 32;
    q.resize(in.size()); d.resize(rows * nb);
#pragma omp parallel for schedule(static)
    for (long long bi = 0; bi < (long long) (rows * nb); ++bi) {
        const float* v = in.data() + (size_t) bi * 32;
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[j]));
        const float dd = amax / 127.f, id = dd != 0.f ? 1.f / dd : 0.f;
        d[(size_t) bi] = __float2half(dd);
        for (int j = 0; j < 32; ++j) q[(size_t) bi * 32 + j] = (int8_t) std::lround(v[j] * id);
    }
}

// gather rows (and optionally a column range) of a dense matrix into a contiguous host buffer, appended to out
static void gather(const HostMat& m, const std::vector<int64_t>& rows, int64_t c0, int64_t nc, std::vector<float>& out) {
    const size_t base = out.size();
    out.resize(base + rows.size() * (size_t) nc);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long) rows.size(); ++i) row_f32(m, rows[(size_t) i], c0, nc, out.data() + base + (size_t) i * (size_t) nc);
}

// Dense matrices that the file stores in 4 to 6 bits stay that small on the cards ("packed"): codes 0..15 / 0..31 with a scale and a
// minimum per 32 values (Q4_K, Q5_K), or -32..31 with a scale per 16 values (Q6_K).  A row is its blocks' low nibbles (16 bytes a block:
// value i and 16 + i share byte i), then the blocks' high bits (4 or 8 bytes a block); a row of scales is 2 bytes a block, then two fp16
// per 256 values.  The values are exactly the file's.
enum DenseFmt : int { DF_Q8 = 0, DF_4 = 4, DF_5 = 5, DF_6 = 6 };
constexpr int df_hi(int f) { return f == DF_5 ? 4 : f == DF_6 ? 8 : 0; }                     // bytes of high bits per block
constexpr size_t df_code_row(int f, int K) { return (size_t) (K / 32) * (f == DF_Q8 ? 32 : 16 + df_hi(f)); }
constexpr size_t df_scale_row(int f, int K) { return f == DF_Q8 ? (size_t) (K / 32) * 2 : (size_t) (K / 32) * 2 + (size_t) (K / 256) * 4; }
inline int dense_fmt_of(uint32_t t) { return t == GGUF_Q4_K ? DF_4 : t == GGUF_Q5_K ? DF_5 : t == GGUF_Q6_K ? DF_6 : DF_Q8; }

struct DensePiece { HostMat m; std::vector<int64_t> rows; int64_t c0, nc; };   // rows and a column range of one tensor

static void pack_row(int f, const uint8_t* r, int K, uint8_t* w, uint8_t* s) {   // r: the row's first super-block
    const int nb = K / 32; uint8_t* hi = w + (size_t) nb * 16;
    std::memset(w, 0, df_code_row(f, K));
    const size_t sz = f == DF_4 ? 144 : f == DF_5 ? 176 : 210;
    for (int sb = 0; sb < K / 256; ++sb, r += sz) {
        uint8_t* d2 = s + (size_t) nb * 2 + (size_t) sb * 4;
        if (f == DF_6) { std::memcpy(d2, r + 208, 2); d2[2] = d2[3] = 0; } else std::memcpy(d2, r, 4);
        for (int b = 0; b < 8; ++b) {
            uint8_t q[32], *sc = s + (size_t) (sb * 8 + b) * 2;
            if (f == DF_6) {
                sc[0] = r[192 + 2 * b]; sc[1] = r[193 + 2 * b];
                for (int l = 0; l < 32; ++l) { const int g = b / 4, j = b % 4; q[l] = (uint8_t) (((r[g * 64 + (j & 1) * 32 + l] >> (j < 2 ? 0 : 4)) & 15) | ((r[128 + g * 32 + l] >> (2 * j)) & 3) << 4); }
            } else {
                const uint8_t *x = r + 4, *qh = r + 16, *ql = r + (f == DF_5 ? 48 : 16);
                sc[0] = b < 4 ? x[b] & 63 : (x[b + 4] & 15) | ((x[b - 4] >> 6) << 4); sc[1] = b < 4 ? x[b + 4] & 63 : (x[b + 4] >> 4) | ((x[b] >> 6) << 4);
                for (int l = 0; l < 32; ++l) { q[l] = (ql[(b / 2) * 32 + l] >> (4 * (b & 1))) & 15; if (f == DF_5) q[l] |= ((qh[l] >> b) & 1) << 4; }
            }
            uint8_t* c = w + (size_t) (sb * 8 + b) * 16; uint8_t* h = hi + (size_t) (sb * 8 + b) * df_hi(f);
            for (int i = 0; i < 16; ++i) c[i] = (uint8_t) ((q[i] & 15) | (q[16 + i] & 15) << 4);
            // word k = values 4 k .. 4 k + 3.  5 bits: bit k of byte v % 4; 6 bits: bits 2 (k % 4) of byte 4 (k / 4) + v % 4
            if (f == DF_5) for (int v = 0; v < 32; ++v) h[v & 3] |= (uint8_t) ((q[v] >> 4) << (v >> 2));
            if (f == DF_6) for (int v = 0; v < 32; ++v) h[4 * (v >> 4) + (v & 3)] |= (uint8_t) ((q[v] >> 4) << (2 * ((v >> 2) & 3)));
        }
    }
}

}  // namespace nc
