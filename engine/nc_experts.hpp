// engine/nc_experts.hpp - how a routed expert's two matrices (up 4096 x 768, down 768 x 4096) are stored on the cards and in
// RAM.  Each half keeps the bits of its GGUF type, regrouped into arrays that the GPU and SIMD kernels read directly:
//   MXFP4    4-bit codes + one e8m0 scale per 32 values                                   (17 B / 32)
//   GRID     IQ3_XXS and IQ3_S: 8 codebook numbers, 32 signs, a 4-bit scale per 32 values (102 and 110 B / 256)
//   CRUMB3   Q3_K: 2-bit codes, a third bit, an 8-bit scale per 16 values                  (114 B / 256)
//   GRID8    IQ2_S, IQ2_XS, IQ2_XXS: 4 codebook numbers of 8 values, 32 signs, 4-bit scales  (82, 78 and 70 B / 256)
//            IQ1_S: 4 codebook numbers of 8 values, a word with a 3-bit scale and a shift    (50 B / 256)
//   CRUMB2   Q2_K: 2-bit codes, 4-bit scale and 4-bit minimum per 16 values                (84 B / 256)
// Every half has 98304 blocks of 32 values (12288 super-blocks of 256), row after row.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "nc_weights.hpp"
#include "nc_grids.hpp"
#include "nc_model.hpp"

namespace nc {

enum ExpFmt : int { EF_MXFP4 = 0, EF_IQ3XXS, EF_IQ3S, EF_Q3K, EF_IQ2S, EF_Q2K, EF_IQ2XS, EF_IQ2XXS, EF_IQ1S, N_EXP_FMT };
constexpr bool fmt_grid8(int f) { return f == EF_IQ2S || f == EF_IQ2XS || f == EF_IQ2XXS || f == EF_IQ1S; }

constexpr int64_t HALF_BLK = (int64_t) FF_EXP * (LATENT / 32);   // 98304 blocks of 32
constexpr int64_t HALF_SB = HALF_BLK / 8;                        // 12288 super-blocks of 256

// array offsets inside a half
constexpr int64_t MX_SC = HALF_BLK * 16;                                                           // codes at 0
constexpr int64_t GR_SGN = HALF_SB * 64, GR_SC = HALF_SB * 96, GR_D = HALF_SB * 100, GR_HI = HALF_SB * 102;   // numbers at 0
constexpr int64_t C3_B2 = HALF_SB * 64, C3_SC = HALF_SB * 96, C3_D = HALF_SB * 112;                           // crumbs at 0
constexpr int64_t C2_SC = HALF_SB * 64, C2_D = HALF_SB * 80;                                                  // crumbs at 0
// GRID8: the numbers' low bytes at 0, then the signs (IQ1_S: its words), the numbers' high bits, the scales, d
constexpr int64_t G8_SGN = HALF_SB * 32;
constexpr int g8_hi_bytes(int f) { return f == EF_IQ2S ? 8 : f == EF_IQ2XS ? 4 : 0; }    // per super-block: 2, 1 or no high bits for each of 32 numbers
constexpr int g8_sc_bytes(int f) { return f == EF_IQ2XXS ? 4 : 8; }                      // 4 bits for each 32 (IQ2_XXS) or 16 values
constexpr int64_t g8_hi(int f) { return HALF_SB * (f == EF_IQ1S ? 48 : 64); }
constexpr int64_t g8_sc(int f) { return g8_hi(f) + HALF_SB * g8_hi_bytes(f); }
constexpr int64_t g8_d(int f) { return f == EF_IQ1S ? g8_hi(f) : g8_sc(f) + HALF_SB * g8_sc_bytes(f); }

constexpr int64_t half_bytes(int f) {
    return f == EF_MXFP4 ? HALF_BLK * 17 : f == EF_IQ3XXS ? HALF_SB * 102 : f == EF_IQ3S ? HALF_SB * 110 : f == EF_Q2K ? HALF_SB * 84 : fmt_grid8(f) ? g8_d(f) + HALF_SB * 2 : HALF_SB * 114;
}

// the pools hand out space in units, so a layer with smaller experts takes less of it
constexpr int64_t UNIT = 16384;
static_assert(2 * half_bytes(EF_MXFP4) == EXP_BYTES && EXP_BYTES % UNIT == 0, "an MXFP4 expert is a whole number of units");

struct ExpLayout {   // one MoE layer
    int up = EF_MXFP4, down = EF_MXFP4;
    bool mx4c_down = false;          // column-tiled MX4C-256 layout for MXFP4 down half (same byte size)
    int64_t dn_off() const { return half_bytes(up); }
    int64_t bytes() const { return half_bytes(up) + half_bytes(down); }
    int units() const { return (int) ((bytes() + UNIT - 1) / UNIT); }
};

// the value of each 4-bit code (codes with bit 3 set: the negative ones of MXFP4 and the codebook types), before the scale
constexpr int8_t EXP_LEVEL[N_EXP_FMT][16] = {
    {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12},
    {4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62},
    {1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15},
    {0, 1, 2, 3, -4, -3, -2, -1, 0, 0, 0, 0, 0, 0, 0, 0},
    {8, 25, 43, 0, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {8, 25, 43, 0, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {8, 25, 43, 0, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {-7, 1, 9, 0, -9, -1, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0},   // IQ1_S: 8 (g + 1/8), or 8 (g - 1/8) when the block's shift is negative
};
// the constant part of the scale: IQ3_XXS d (0.5 + s) 0.5 = d (2 s + 1) / 4, IQ2_* d (0.5 + s) / 4 = d (2 s + 1) / 8, IQ1_S d (2 s + 1)
constexpr float EXP_SCALE_K[N_EXP_FMT] = {1.f, 0.25f, 1.f, 1.f, 0.125f, 1.f, 0.125f, 0.125f, 0.125f};

// Where value v (0..31) of a block keeps a single bit (signs, third bits): bit (v / 4 % 4) + 4 (v / 16) of byte v % 4, so the
// kernels get the bits of code word k as (bits >> k) & 0x11111111, and SIMD gets them from a repeated 32-bit word.
constexpr int bit_pos(int v) { return 8 * (v & 3) + ((v >> 2) & 3) + 4 * (v >> 4); }
// Crumbs: value v of a block sits in byte v % 8, bits 2 (v / 8).

inline int exp_fmt_of(uint32_t ggml_type, const std::string& name) {
    switch (ggml_type) {
        case GGUF_MXFP4: return EF_MXFP4;
        case GGUF_IQ3_XXS: return EF_IQ3XXS;
        case GGUF_IQ3_S: return EF_IQ3S;
        case GGUF_Q3_K: return EF_Q3K;
        case GGUF_IQ2_S: return EF_IQ2S;
        case GGUF_Q2_K: return EF_Q2K;
        case GGUF_IQ2_XS: return EF_IQ2XS;
        case GGUF_IQ2_XXS: return EF_IQ2XXS;
        case GGUF_IQ1_S: return EF_IQ1S;
        default: throw std::runtime_error(name + " has GGUF type " + std::to_string(ggml_type) + "; experts can be MXFP4, IQ3_S, IQ3_XXS, Q3_K, Q2_K, IQ2_S, IQ2_XS, IQ2_XXS or IQ1_S");
    }
}

// Repack an MXFP4 down half (LATENT=768 rows x FF_EXP=4096 cols) directly from GGUF MXFP4 blocks into MX4C-256
// column-tiled layout: 128 k-blocks x 3 row-tiles (256 rows each), each tile = 32 k-cols x 128 B (low nibble = even row,
// high nibble = odd row), followed at MX_SC by 256 UE8M0 scales per tile. Exact same byte size (1,671,168 B).
inline void repack_down_mx4c256_gguf(const uint8_t* src, uint8_t* dst) {
    constexpr int NB = FF_EXP / 32, NT = LATENT / 256;
    for (int b = 0; b < NB; ++b) {
        for (int rt = 0; rt < NT; ++rt) {
            const size_t tile = (size_t) b * NT + rt;
            uint8_t* cd = dst + tile * (32 * 128);
            uint8_t* sc = dst + MX_SC + tile * 256;
            for (int m = 0; m < 128; ++m) {
                const int r0 = rt * 256 + 2 * m, r1 = r0 + 1;
                const uint8_t* g0 = src + ((size_t) r0 * NB + b) * MXFP4_BYTES;
                const uint8_t* g1 = src + ((size_t) r1 * NB + b) * MXFP4_BYTES;
                sc[2 * m]     = g0[0];
                sc[2 * m + 1] = g1[0];
                const uint8_t* p0 = g0 + 1;
                const uint8_t* p1 = g1 + 1;
                for (int j = 0; j < 16; ++j) {
                    cd[j * 128 + m]        = (uint8_t) ((p0[j] & 0x0Fu) | ((p1[j] & 0x0Fu) << 4));
                    cd[(j + 16) * 128 + m] = (uint8_t) ((p0[j] >> 4)    | (p1[j] & 0xF0u));
                }
            }
        }
    }
}

// one half from the GGUF's blocks into the layout above
inline void repack_half(int f, const uint8_t* src, uint8_t* dst) {
    auto put16 = [](uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); };
    auto put32 = [](uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); };
    if (f == EF_MXFP4) {
        for (int64_t b = 0; b < HALF_BLK; ++b) { dst[MX_SC + b] = src[b * MXFP4_BYTES]; std::memcpy(dst + b * 16, src + b * MXFP4_BYTES + 1, 16); }
        return;
    }
    static constexpr int SRC[N_EXP_FMT] = {0, 98, 110, 110, 82, 84, 74, 66, 50};
    for (int64_t s = 0; s < HALF_SB; ++s) {
        const uint8_t* x = src + s * SRC[f];
        if (f == EF_IQ3XXS) {          // d, 64 numbers, 8 x (4 x 7 sign bits, the 8th from parity; 4-bit scale)
            std::memcpy(dst + GR_D + s * 2, x, 2);
            std::memcpy(dst + s * 64, x + 2, 64);
            uint32_t sc = 0;
            for (int b = 0; b < 8; ++b) {
                uint32_t a, g = 0; std::memcpy(&a, x + 66 + 4 * b, 4);
                for (int l = 0; l < 4; ++l) {
                    uint32_t m = (a >> (7 * l)) & 127; m |= (uint32_t) (__builtin_popcount(m) & 1) << 7;
                    for (int j = 0; j < 8; ++j) g |= ((m >> j) & 1u) << bit_pos(8 * l + j);
                }
                put32(dst + GR_SGN + s * 32 + 4 * b, g);
                sc |= (a >> 28) << (4 * b);
            }
            put32(dst + GR_SC + s * 4, sc);
        } else if (f == EF_IQ3S) {     // d, 64 numbers, 8 x 8 ninth bits, 32 sign bytes, 8 x 4-bit scales
            std::memcpy(dst + GR_D + s * 2, x, 2);
            std::memcpy(dst + s * 64, x + 2, 64);
            std::memcpy(dst + GR_HI + s * 8, x + 66, 8);
            for (int b = 0; b < 8; ++b) {
                uint32_t a, g = 0; std::memcpy(&a, x + 74 + 4 * b, 4);
                for (int v = 0; v < 32; ++v) g |= ((a >> v) & 1u) << bit_pos(v);
                put32(dst + GR_SGN + s * 32 + 4 * b, g);
            }
            std::memcpy(dst + GR_SC + s * 4, x + 106, 4);
        } else if (f == EF_IQ1S) {     // d, 32 low bytes, 8 words: 4 x 3 high bits, 3-bit scale, sign of the shift
            std::memcpy(dst + g8_d(f) + s * 2, x, 2);
            std::memcpy(dst + s * 32, x + 2, 32);
            std::memcpy(dst + G8_SGN + s * 16, x + 34, 16);
        } else if (fmt_grid8(f)) {
            std::memcpy(dst + g8_d(f) + s * 2, x, 2);
            uint32_t hi1 = 0, sc4 = 0;
            for (int b = 0; b < 8; ++b) {
                uint32_t sg = 0;       // the block's 32 signs in value order
                if (f == EF_IQ2S) { std::memcpy(dst + s * 32 + 4 * b, x + 2 + 4 * b, 4); std::memcpy(&sg, x + 34 + 4 * b, 4); }
                else for (int l = 0; l < 4; ++l) {
                    uint32_t m;        // 7 signs, the 8th from parity
                    if (f == EF_IQ2XXS) { uint32_t a; std::memcpy(&a, x + 2 + 8 * b + 4, 4); dst[s * 32 + 4 * b + l] = x[2 + 8 * b + l]; m = (a >> (7 * l)) & 127; if (!l) sc4 |= (a >> 28) << (4 * b); }
                    else { uint16_t q; std::memcpy(&q, x + 2 + 2 * (4 * b + l), 2); dst[s * 32 + 4 * b + l] = (uint8_t) q; hi1 |= ((q >> 8) & 1u) << (4 * b + l); m = q >> 9; }
                    sg |= (m | (uint32_t) (__builtin_popcount(m) & 1) << 7) << (8 * l);
                }
                uint32_t g = 0; for (int v = 0; v < 32; ++v) g |= ((sg >> v) & 1u) << bit_pos(v);
                put32(dst + G8_SGN + s * 32 + 4 * b, g);
            }
            if (f == EF_IQ2S) { std::memcpy(dst + g8_hi(f) + s * 8, x + 66, 8); std::memcpy(dst + g8_sc(f) + s * 8, x + 74, 8); }
            else if (f == EF_IQ2XS) { put32(dst + g8_hi(f) + s * 4, hi1); std::memcpy(dst + g8_sc(f) + s * 8, x + 66, 8); }
            else put32(dst + g8_sc(f) + s * 4, sc4);
        } else {                       // crumbs
            uint8_t code[256]; int8_t sc[16]; uint8_t sm[16]; uint16_t d = 0, dmin = 0;
            if (f == EF_Q3K) {
                const uint8_t *hm = x, *q = x + 32, *ps = x + 96;
                std::memcpy(&d, x + 108, 2);
                for (int i = 0; i < 16; ++i) {
                    const int lo = i < 8 ? ps[i] & 15 : ps[i - 8] >> 4;
                    sc[i] = (int8_t) ((lo | (((ps[8 + (i & 3)] >> (2 * (i >> 2))) & 3) << 4)) - 32);
                }
                for (int v = 0; v < 256; ++v) {   // value = low 2 bits - (high bit ? 0 : 4)
                    const int g = v / 128, j = (v % 128) / 32, i = v % 32;
                    code[v] = (uint8_t) (((q[g * 32 + i] >> (2 * j)) & 3) | ((hm[i] >> (4 * g + j) & 1) ? 0 : 4));
                }
            } else {   // Q2_K
                std::memcpy(&d, x + 80, 2); std::memcpy(&dmin, x + 82, 2); std::memcpy(sm, x, 16);
                for (int v = 0; v < 256; ++v) code[v] = (uint8_t) ((x[16 + (v / 128) * 32 + v % 32] >> (2 * ((v % 128) / 32))) & 3);
            }
            std::memset(dst + s * 64, 0, 64);
            for (int v = 0; v < 256; ++v) dst[s * 64 + (v / 32) * 8 + (v % 8)] |= (uint8_t) ((code[v] & 3) << (2 * ((v % 32) / 8)));
            if (f == EF_Q2K) {
                std::memcpy(dst + C2_SC + s * 16, sm, 16);
                put16(dst + C2_D + s * 4, d); put16(dst + C2_D + s * 4 + 2, dmin);
            } else {
                for (int b = 0; b < 8; ++b) {
                    uint32_t g = 0; for (int v = 0; v < 32; ++v) g |= (uint32_t) (code[32 * b + v] >> 2) << bit_pos(v);
                    put32(dst + C3_B2 + s * 32 + 4 * b, g);
                }
                std::memcpy(dst + C3_SC + s * 16, sc, 16);
                put16(dst + C3_D + s * 2, d);
            }
        }
    }
}

#if defined(__CUDACC__)
#define NC_HD __host__ __device__
#else
#define NC_HD
#endif
// Experts in RAM that the cards fetch over PCIe themselves while the CPU computes the step's others: the ones chosen by the most rows
// first, then in the order they were picked, as long as that ends the wait for the CPU earlier.  The cards and the CPU call this with the
// same picks and must get the same answer (integers only).  on[i]: pick i's place in RAM, -1 = in VRAM.  Returns how many; out: experts.
struct FetchCost { int fetch = 0, first = 0, cpu = 0, busy = 0, cards = 1; };   // nanoseconds: one expert over PCIe, on top of the first one, one
                                                                                // expert on the CPU, the cards' own work beside it
constexpr int FETCH_MAX = 6;   // for each card
NC_HD inline int fetch_pick(const int* ids, const int* on, int n, const FetchCost& f, int* out, int* u, int* cnt) {
    int nu = 0;
    for (int i = 0; i < n; ++i) {
        if (on[i] < 0) continue;
        int j = 0;
        while (j < nu && u[j] != ids[i]) ++j;
        if (j == nu) { u[nu] = ids[i]; cnt[nu++] = 0; }
        ++cnt[j];
    }
    int k = 0;
    while (k < nu && k < FETCH_MAX * f.cards && (nu - k) * f.cpu > f.busy && f.first + (k / f.cards + 1) * f.fetch < (nu - k) * f.cpu) ++k;
    for (int i = 0; i < k; ++i) {
        int b = 0;
        for (int j = 1; j < nu; ++j) if (cnt[j] > cnt[b]) b = j;
        out[i] = u[b]; cnt[b] = 0;
    }
    return k;
}

inline float half_f32(uint16_t h) {   // IEEE fp16 -> fp32
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) { const float f = (float) m * 5.9604644775390625e-8f; return s ? -f : f; }
    const uint32_t b = s | (e == 31 ? 0x7f800000u : (e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &b, 4); return f;
}
inline float e8m0_half(uint8_t e) {   // 2^(e - 128)
    const uint32_t b = e < 2 ? (0x00200000u << e) : ((uint32_t) (e - 1) << 23);
    float f; std::memcpy(&f, &b, 4); return f;
}

// block b (of the half) as 32 floats: the plain reference the fast kernels are tested against
inline void half_block_f32(int f, const uint8_t* h, int64_t b, float* out) {
    const int64_t s = b / 8; const int k = (int) (b % 8);
    const int8_t* lev = EXP_LEVEL[f];
    if (f == EF_MXFP4) {
        const float sc = e8m0_half(h[MX_SC + b]);
        for (int j = 0; j < 16; ++j) { const uint8_t q = h[b * 16 + j]; out[j] = (float) lev[q & 15] * sc; out[16 + j] = (float) lev[q >> 4] * sc; }
        return;
    }
    uint16_t d16; uint32_t bits = 0;
    if (f == EF_IQ3XXS || f == EF_IQ3S) {
        uint32_t sc; std::memcpy(&d16, h + GR_D + s * 2, 2); std::memcpy(&sc, h + GR_SC + s * 4, 4); std::memcpy(&bits, h + GR_SGN + b * 4, 4);
        const float w = half_f32(d16) * (float) (2 * ((sc >> (4 * k)) & 15) + 1) * EXP_SCALE_K[f];
        for (int g = 0; g < 8; ++g) {
            const int i = h[b * 8 + g] | (f == EF_IQ3S ? ((h[GR_HI + b] >> g) & 1) << 8 : 0);
            const int lv = f == EF_IQ3S ? GRID_IQ3S[i] : GRID_IQ3XXS[i];
            for (int j = 0; j < 4; ++j) { const int v = 4 * g + j; out[v] = w * (float) lev[((lv >> (3 * j)) & 7) | (((bits >> bit_pos(v)) & 1) << 3)]; }
        }
        return;
    }
    if (fmt_grid8(f)) {
        std::memcpy(&d16, h + g8_d(f) + s * 2, 2);
        uint16_t w1 = 0; if (f == EF_IQ1S) std::memcpy(&w1, h + G8_SGN + b * 2, 2); else std::memcpy(&bits, h + G8_SGN + b * 4, 4);
        const uint16_t* T = f == EF_IQ2S ? GRID_IQ2S : f == EF_IQ2XS ? GRID_IQ2XS : f == EF_IQ2XXS ? GRID_IQ2XXS : GRID_IQ1S;
        for (int l = 0; l < 4; ++l) {
            const int up = f == EF_IQ2S ? (h[g8_hi(f) + b] >> (2 * l)) & 3 : f == EF_IQ2XS ? (h[g8_hi(f) + s * 4 + k / 2] >> (4 * (k & 1) + l)) & 1 : f == EF_IQ1S ? (w1 >> (3 * l)) & 7 : 0;
            const int n = f == EF_IQ2XXS ? (h[g8_sc(f) + s * 4 + k / 2] >> (4 * (k & 1))) & 15 : f == EF_IQ1S ? (w1 >> 12) & 7 : (h[g8_sc(f) + b] >> (4 * (l / 2))) & 15;
            const float w = half_f32(d16) * (float) (2 * n + 1) * EXP_SCALE_K[f];
            const uint16_t gr = T[h[b * 4 + l] | up << 8];
            for (int j = 0; j < 8; ++j) {
                const int v = 8 * l + j, neg = f == EF_IQ1S ? w1 >> 15 : (int) ((bits >> bit_pos(v)) & 1);
                out[v] = w * (float) lev[((gr >> (2 * j)) & 3) | neg << 2];
            }
        }
        return;
    }
    if (f != EF_Q2K) std::memcpy(&bits, h + C3_B2 + b * 4, 4);
    for (int v = 0; v < 32; ++v) {
        const int c = ((h[b * 8 + v % 8] >> (2 * (v / 8))) & 3) | (int) (((bits >> bit_pos(v)) & 1) << 2);
        if (f == EF_Q2K) {
            uint16_t m16; std::memcpy(&d16, h + C2_D + s * 4, 2); std::memcpy(&m16, h + C2_D + s * 4 + 2, 2);
            const uint8_t sm = h[C2_SC + b * 2 + v / 16];
            out[v] = half_f32(d16) * (float) (sm & 15) * (float) c - half_f32(m16) * (float) (sm >> 4);
        } else {
            std::memcpy(&d16, h + C3_D + s * 2, 2);
            out[v] = half_f32(d16) * (float) (int8_t) h[C3_SC + b * 2 + v / 16] * EXP_SCALE_K[f] * (float) lev[c];
        }
    }
}

}  // namespace nc
